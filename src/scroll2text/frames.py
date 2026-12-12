"""Pick a small set of sharp, overlapping, straightened keyframes from a video.

The video is sampled at a modest rate. Each sample is checked first:

* **Text present?** A quick morphological detector counts line-shaped blobs
  of glyphs. Frames with no text (the camera points at the wall, the screen
  went dark, a blank page) are ignored and do not break tracking.
* **Sharp?** Frames much blurrier than their recent neighbours (mid-swipe
  motion blur, focus hunting) are still tracked but never chosen as keyframes.

Text frames are tracked against a *page* coordinate system with ORB features
and a RANSAC homography, so hand shake, small rotations and perspective tilt
are measured instead of being mistaken for scrolling. The first frame of the
page is also deskewed. Each keyframe is warped into page coordinates, which
gives the reader a straight, steady image. Phase correlation is a fallback
for frames too blurred for features.

When a frame cannot be matched to the previous one (the camera moved away and
came back, or the content jumped), the frame is compared with the keyframes
already captured. If it matches one of them, tracking resumes at that place
and nothing already read is sent again. If it matches nothing, a new tracking
segment starts there and the keyframe is flagged ``resync``. The text merger
then places it by matching its text against the document.

A keyframe is emitted every time the view has moved about ``1 - overlap`` of
the frame height past the previous one, choosing the sharpest frame in that
window. Consecutive keyframes therefore share about ``overlap`` of their
content, which lets the merge step stitch the transcriptions together.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Iterator

import cv2
import numpy as np

log = logging.getLogger(__name__)

_ANALYSIS_WIDTH = 480  # smallest px width used for detection and motion estimation
_PROBE_WIDTHS = (480, 960, 1920)  # tried in turn until text lines are big enough to work with
_MIN_LINE_PX = 6.0  # text-line thickness wanted at the analysis scale
_START_TOLERANCE = 0.03  # max movement before the first keyframe of a segment (fraction of frame)
_MAX_CANDIDATES = 12  # bounds memory: 4K frames are ~25 MB each
_LIBRARY_SIZE = 40  # captured keyframes kept for relocalisation
_LIBRARY_SEARCH = 20  # how many of them to try per lost frame
_MIN_INLIERS = 15
_SHARP_HISTORY = 18  # samples of sharpness history (~3 s at 6 fps)
_LAST_RESORT = 0.8  # wait for a sharp frame up to this travel; beyond it, settle for blur
_MAX_BLIND = 4  # samples in a row that may be tracked by phase correlation alone


@dataclass
class Keyframe:
    index: int  # frame number in the source video
    time: float  # seconds
    image: np.ndarray  # BGR, cropped/rotated, and straightened if rectify is on
    sharpness: float
    position: float = 0.0  # scroll position within its segment, in frame heights (or widths)
    segment: int = 0  # changes when tracking restarts on content it could not place
    resync: bool = False  # first keyframe after tracking was lost


@dataclass
class FrameOptions:
    sample_fps: float = 6.0
    overlap: float = 0.5  # target fraction of shared content between keyframes
    direction: str = "vertical"  # or "horizontal"
    crop: tuple[int, int, int, int] | None = None  # x, y, w, h in output orientation
    rotate: int = 0  # extra clockwise rotation: 0, 90, 180, 270
    max_keyframes: int | None = None
    min_response: float = 0.1  # phase-correlation confidence needed for the blur fallback
    min_text_lines: int = 2  # line-shaped blobs needed to count a frame as showing text
    blur_ratio: float = 0.35  # keyframes must be at least this sharp relative to recent frames
    rectify: bool = True  # warp keyframes to undo shake and tilt
    deskew: bool = True  # straighten text that is tilted from the very start


_ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def _prepare(frame: np.ndarray, opts: FrameOptions) -> np.ndarray:
    if opts.rotate:
        frame = cv2.rotate(frame, _ROTATIONS[opts.rotate])
    if opts.crop:
        x, y, w, h = opts.crop
        H, W = frame.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"crop {opts.crop} is outside the {W}x{H} frame")
        frame = frame[y0:y1, x0:x1]
    return frame


def _sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _iter_samples(path: str, opts: FrameOptions) -> Iterator[tuple[int, float, np.ndarray]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    # Honour the rotation flag iPhones write into .MOV/.MP4 metadata.
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / opts.sample_fps)) if opts.sample_fps > 0 else 1
    idx = 0
    try:
        while True:
            if idx % step == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                yield idx, idx / fps, _prepare(frame, opts)
            else:
                if not cap.grab():
                    break
            idx += 1
    finally:
        cap.release()


def video_info(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


# --------------------------------------------------------------------------
# Frame analysis


_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def _glyph_mask(gray: np.ndarray) -> np.ndarray:
    """Binary mask of strong local contrast (glyph strokes), dark or light mode."""
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, _K3)
    t, _ = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # A floor on the threshold keeps sensor noise on blank frames out.
    return (grad > max(t, 30)).astype(np.uint8) * 255


def text_lines(gray: np.ndarray) -> list[tuple[float, float, float]]:
    """Find line-shaped clusters of glyphs: (centre y, length, thickness) each.

    ``gray`` should be about ``_ANALYSIS_WIDTH`` wide. Robust to a few degrees
    of tilt because it measures each blob's rotated bounding box.
    """
    return [(cy, length, thick) for cy, length, thick, _ in _text_blobs(gray)]


def text_region(gray: np.ndarray) -> tuple[int, int, int, int] | None:
    """Bounding box (x, y, w, h) of the text lines in ``gray``, or None."""
    rects = [r for *_, r in _text_blobs(gray)]
    if len(rects) < 2:
        return None
    x0 = min(r[0] for r in rects)
    y0 = min(r[1] for r in rects)
    x1 = max(r[0] + r[2] for r in rects)
    y1 = max(r[1] + r[3] for r in rects)
    return x0, y0, x1 - x0, y1 - y0


def _text_blobs(gray: np.ndarray) -> list[tuple[float, float, float, tuple[int, int, int, int]]]:
    H, W = gray.shape
    mask = _glyph_mask(gray)
    # Long edges (a tablet's bezel, a window border) are not glyphs; left in,
    # they join every line they come near into one big blob. They are tall or
    # wide but sparse, unlike glyphs or even a dense block of text.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        bw, bh, area = stats[1:, 2], stats[1:, 3], stats[1:, 4]
        edge = ((bh > H / 6) | (bw > W / 3)) & (area < 0.12 * bw * bh)
        if edge.any():
            mask = np.where(np.isin(labels, 1 + np.flatnonzero(edge)), 0, mask).astype(np.uint8)
    close_w = max(5, W // 50)
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, 1)))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 40:
            continue
        (cx, cy), (rw, rh), angle = cv2.minAreaRect(c)
        length, thick = max(rw, rh), min(rw, rh)
        if rw < rh:
            angle -= 90
        angle = (angle + 90) % 180 - 90
        if abs(angle) > 20 or thick < 4 or thick > H / 5 or length < 3 * thick or length < W * 0.06:
            continue
        x, y, w, h = cv2.boundingRect(c)
        ink = cv2.countNonZero(mask[y:y + h, x:x + w]) / float(max(1, area))
        # Contour must be well filled (a line of text, not a ring or a stroke)
        # and contain gaps (glyphs, not a solid bar).
        if area < 0.45 * length * thick or not 0.2 < ink < 0.95:
            continue
        out.append((cy, length, thick, (x, y, w, h)))
    return out


def probe_text(gray: np.ndarray) -> tuple[int, list[tuple[float, float, float]]]:
    """Find an analysis width at which text lines are big enough to measure.

    Small text in a wide frame (a 4K video of a tablet showing a terminal)
    vanishes at 480 px; large text doesn't need more. Returns the width and
    the lines found there (empty if no text at any width).
    """
    h, w = gray.shape
    widths = [x for x in _PROBE_WIDTHS if x < w] + [w]
    tried = []
    for x in widths:
        if x > _PROBE_WIDTHS[-1] and tried and max(len(lines) for _, lines in tried) >= 3:
            break  # full resolution only as a last resort: it is slow to track
        small = gray if x == w else cv2.resize(gray, (x, max(16, round(h * x / w))), interpolation=cv2.INTER_AREA)
        tried.append((x, text_lines(small)))
    most = max(len(lines) for _, lines in tried)
    if most < 2:
        return widths[0], []
    # Too small a width merges dense rows into a few thick blobs: take the
    # smallest width that finds (nearly) all the lines, at a measurable size.
    for x, lines in tried:
        if len(lines) >= 0.75 * most and np.median([t for _, _, t in lines]) >= _MIN_LINE_PX:
            return x, lines
    return max(tried, key=lambda e: len(e[1]))


def estimate_skew(gray: np.ndarray, limit: float = 10.0) -> float:
    """Rotation (degrees, OpenCV convention) that makes text lines horizontal.

    Projection-profile search: the right angle makes the row sums of the
    glyph mask most uneven (lines and gaps separate cleanly).
    """
    mask = _glyph_mask(gray)
    h, w = mask.shape
    if cv2.countNonZero(mask) < 0.002 * h * w:
        return 0.0
    centre = (w / 2, h / 2)

    def score(a: float) -> float:
        M = cv2.getRotationMatrix2D(centre, a, 1.0)
        rot = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
        return float(np.var(rot.sum(axis=1, dtype=np.float64)))

    coarse = 1.0 if limit > 4 else 0.5
    best = max(np.arange(-limit, limit + 1e-6, coarse), key=score)
    best = max(np.arange(best - coarse, best + coarse + 1e-6, 0.1), key=score)
    return float(best) if abs(best) >= 0.2 else 0.0


_ORB = cv2.ORB_create(nfeatures=1500, fastThreshold=12)
_BF = cv2.BFMatcher(cv2.NORM_HAMMING)


@dataclass
class _Feats:
    pts: np.ndarray
    des: np.ndarray
    img: np.ndarray  # glyph texture, for verifying matches densely
    pitch: float | None = None  # line spacing in pixels, if the text has a regular one


def _features(gray: np.ndarray, pitch: float | None = None) -> _Feats | None:
    kp, des = _ORB.detectAndCompute(gray, None)
    if des is None or len(kp) < _MIN_INLIERS:
        return None
    # Compare glyphs, not pixels: around a small screen, a static desk would
    # otherwise make a page change look like the same view.
    # And compare what varies along a row: rows of text sit at the same
    # heights on every page, so the row pattern alone would correlate.
    soft = cv2.GaussianBlur(_glyph_mask(gray).astype(np.float32), (0, 0), 2.0)
    texture = soft - cv2.blur(soft, (max(9, gray.shape[1] // 30) | 1, 1))
    return _Feats(np.float32([k.pt for k in kp]), des, texture, pitch)


def line_pitch(lines: list[tuple[float, float, float]]) -> float | None:
    """Typical spacing of text lines (pixels), from ``text_lines`` output."""
    ys = sorted(cy for cy, _, _ in lines)
    gaps = [q - p for p, q in zip(ys, ys[1:]) if q - p > 2]
    if len(gaps) < 3:
        return None
    return float(np.median(gaps))


_MIN_AGREEMENT = 0.45  # normalised correlation of the overlap needed to accept a match
_SURE_AGREEMENT = 0.75  # below this, a match also needs plenty of inliers
_CLEAR_AGREEMENT = 0.85  # pages that merely look alike never agree this well
_MIN_MARGIN = 0.25  # how much better than one line off a match must agree
_PHASE_AGREEMENT = 0.45  # the same check for a translation found by phase correlation


def _agreement(H: np.ndarray, a: _Feats, b: _Feats) -> float:
    """Correlation between frame ``b`` and frame ``a`` warped onto it by ``H``.

    Text repeats words and letters, so a few feature matches can line up by
    coincidence. When the transform is right, the overlapping pixels agree.
    """
    h, w = b.img.shape
    warped = cv2.warpPerspective(a.img, H, (w, h), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full(a.img.shape, 255, np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
    v = (cv2.erode(valid, _K3, iterations=2) > 0).astype(np.float32)
    if v.mean() < 0.08:
        return 0.0  # too little overlap to tell
    # Judge band by band (rows of the frame) and take the median: identical
    # window chrome (a title bar, a status bar) then can't vouch for text
    # that disagrees everywhere else. Sums per row, then per band.
    # Every other row is plenty: text lines are many rows tall.
    v, warped, y = v[::2], warped[::2], b.img[::2]
    h = v.shape[0]
    xv = warped * v
    yv = y * v
    rows = np.stack([v.sum(1), xv.sum(1), yv.sum(1), (xv * warped).sum(1), (yv * y).sum(1), (xv * y).sum(1)])
    n = 8
    edges = [h * k // n for k in range(n + 1)]
    bands = np.add.reduceat(rows, edges[:-1], axis=1).astype(np.float64)

    def ncc(c: np.ndarray) -> float | None:
        cnt, sx, sy, sxx, syy, sxy = c
        if cnt < 1:
            return None
        vx, vy = sxx - sx * sx / cnt, syy - sy * sy / cnt
        if vx < 1e-3 * cnt * 255 or vy < 1e-3 * cnt * 255:
            return None  # blank in one of them
        return float((sxy - sx * sy / cnt) / np.sqrt(vx * vy))

    scores = []
    for k in range(n):
        if bands[0, k] < 0.3 * (edges[k + 1] - edges[k]) * w:
            continue
        r = ncc(bands[:, k])
        if r is not None:
            scores.append(r)
    if len(scores) >= 3:
        return float(np.median(scores))
    r = ncc(bands.sum(axis=1))
    return r if r is not None else 0.0


def _distinct(H: np.ndarray, a: _Feats, b: _Feats, agree: float) -> bool:
    """Does the alignment beat the same alignment one text line off?

    Two pages of the same screen line up on window chrome, and in a
    monospaced font the same letters keep turning up in the same character
    cells. A true alignment beats its neighbour by a clear margin; a
    coincidence doesn't.
    """
    if b.pitch is None or agree >= _CLEAR_AGREEMENT:
        return True
    off = max(_agreement(_translation(0, d) @ H, a, b) for d in (-b.pitch, b.pitch))
    log.debug("one line off: agreement %.2f", off)
    return agree - off >= _MIN_MARGIN


def _plausible(H: np.ndarray, width: int = _ANALYSIS_WIDTH) -> bool:
    """Reject homographies that a hand-held phone filming a screen can't produce."""
    if abs(H[2, 2]) < 1e-9:
        return False
    H = H / H[2, 2]
    A = H[:2, :2]
    det = float(np.linalg.det(A))
    if not 0.8 < det < 1.25:
        return False
    s = np.linalg.svd(A, compute_uv=False)
    if s[0] / max(s[1], 1e-9) > 1.25:
        return False
    k = width / _ANALYSIS_WIDTH  # perspective terms scale with 1 / image size
    return abs(H[2, 0]) * k < 1.5e-3 and abs(H[2, 1]) * k < 1.5e-3


def _match(a: _Feats | None, b: _Feats | None) -> tuple[np.ndarray, int] | None:
    """Homography mapping points of frame ``a`` onto frame ``b``, with its inlier count."""
    if a is None or b is None:
        return None
    pairs = _BF.knnMatch(a.des, b.des, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
    if len(good) < _MIN_INLIERS:
        return None
    src = a.pts[[m.queryIdx for m in good]]
    dst = b.pts[[m.trainIdx for m in good]]
    # Glyphs repeat, so many matches are wrong. A similarity transform needs
    # only two points per RANSAC sample and finds the true motion even when
    # most matches are outliers; the homography is then fitted to its inliers.
    A, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
                                          maxIters=4000, confidence=0.999)
    if A is None:
        return None
    keep = mask.ravel().astype(bool)
    inliers = int(keep.sum())
    if inliers < _MIN_INLIERS:
        return None
    H = np.vstack([A, [0, 0, 1]])
    if inliers >= 2 * _MIN_INLIERS:
        Hp, mask2 = cv2.findHomography(src[keep], dst[keep], cv2.RANSAC, 3.0)
        if Hp is not None and mask2.sum() >= 0.8 * inliers and _plausible(Hp, b.img.shape[1]):
            H = Hp / Hp[2, 2]
    if not _plausible(H, b.img.shape[1]):
        return None
    H = _regularise(H, src[keep], dst[keep], b.img.shape[1])
    agree = _agreement(H, a, b)
    log.debug("match: %d/%d inliers, agreement %.2f", inliers, len(good), agree)
    if agree < _MIN_AGREEMENT or (agree < _SURE_AGREEMENT and inliers < 2 * _MIN_INLIERS):
        return None
    if not _distinct(H, a, b, agree):
        return None
    return H, inliers


def _regularise(H: np.ndarray, src: np.ndarray, dst: np.ndarray, width: int = _ANALYSIS_WIDTH) -> np.ndarray:
    """Snap a nearly rigid transform to an exactly rigid one.

    Transforms are chained from keyframe to keyframe, so tiny estimation
    errors in scale or perspective would compound into a visible distortion
    after a few dozen keyframes. A phone filming a screen rarely zooms or
    tilts much between neighbouring keyframes; only clear changes are kept.
    """
    A = H[:2, :2]
    det = float(np.linalg.det(A))
    p = np.abs(H[2, :2]) * width / _ANALYSIS_WIDTH
    if det <= 0 or abs(np.sqrt(det) - 1) > 0.03 or p.max() > 3e-4:
        return H
    U, _, Vt = np.linalg.svd(A)
    R = U @ Vt
    # Keep the inliers' centroid in place, where the estimate is best supported.
    t = dst.mean(axis=0) - R @ src.mean(axis=0)
    return np.array([[R[0, 0], R[0, 1], t[0]], [R[1, 0], R[1, 1], t[1]], [0, 0, 1]], np.float64)


def _normalise(H: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Remove accumulated scale and shear from a frame-to-page transform.

    The screen does not change size, but chaining many estimates lets small
    scale and shear errors pile up. Keep the rotation and keystone, and the
    position of the frame centre; reset the scale to 1.
    """
    H = H / H[2, 2]
    h, w = shape
    c = np.array([w / 2.0, h / 2.0, 1.0])
    target = H @ c
    target = target[:2] / target[2]
    U, _, Vt = np.linalg.svd(H[:2, :2])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        return H
    p = H[2, :2]
    if np.abs(p).max() * w / _ANALYSIS_WIDTH < 2e-4:
        p = np.zeros(2)  # below a few degrees of keystone: estimation noise
    denom = float(p @ c[:2] + 1.0)
    t = target * denom - R @ c[:2]
    return np.array([[R[0, 0], R[0, 1], t[0]], [R[1, 0], R[1, 1], t[1]], [p[0], p[1], 1.0]], np.float64)


def _translation(dx: float, dy: float) -> np.ndarray:
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64)


# --------------------------------------------------------------------------
# Keyframe selection


@dataclass
class _Sample:
    index: int
    time: float
    image: np.ndarray  # full resolution, prepared
    small: np.ndarray  # analysis-size gray
    feats: _Feats | None
    sharpness: float
    H: np.ndarray | None = None  # small coords -> page coords of its segment
    segment: int = -1
    pos: float = 0.0  # scroll-axis position of the frame's leading edge, page px (analysis scale)


@dataclass
class _Anchor:
    feats: _Feats | None
    H: np.ndarray
    segment: int
    pos: float


@dataclass
class _Segment:
    emitted: bool = False
    lo: float = 0.0  # covered range of frame positions (leading edges)
    hi: float = 0.0


@dataclass
class _Selector:
    opts: FrameOptions
    axis: int  # 0 = x (horizontal scrolling), 1 = y
    advance: float
    anchor: _Anchor | None = None
    ref: _Sample | None = None  # last tracked sample
    prev: _Sample | None = None  # previous text sample, tracked or not
    candidates: list[_Sample] = field(default_factory=list)
    soft: list[_Sample] = field(default_factory=list)  # blurred samples past the window start
    prev_good: _Sample | None = None  # last sharp tracked sample (fallback for jumps)
    library: deque = field(default_factory=lambda: deque(maxlen=_LIBRARY_SIZE))
    segments: dict[int, _Segment] = field(default_factory=dict)
    sharp_hist: deque = field(default_factory=lambda: deque(maxlen=_SHARP_HISTORY))
    next_segment: int = 0
    emitted: int = 0
    scale: float = 1.0  # small / full
    pending_resync: bool = False
    width: int | None = None  # analysis width, chosen from the text size
    extent_px: float | None = None  # height of the text area (scroll axis), analysis px
    width_seen: int | None = None
    blind_run: int = 0  # consecutive samples placed by phase correlation alone
    last_seen: _Sample | None = None  # last placed sample with features

    # -- geometry ---------------------------------------------------------

    def _position(self, H: np.ndarray, shape: tuple[int, int]) -> float:
        h, w = shape
        c = H @ np.array([w / 2.0, h / 2.0, 1.0])
        return float(c[self.axis] / c[2] - (h if self.axis == 1 else w) / 2.0)

    @property
    def extent(self) -> float:
        return self.extent_px or 1.0

    def _measure_text_area(self, lines: list[tuple[float, float, float]], frame_extent: float) -> None:
        """Measure scrolling against the text area, not the whole frame: when
        the screen fills only part of the picture, half a frame would be
        nearly a whole screen of text."""
        if self.axis != 1 or len(lines) < 3:
            self.extent_px = frame_extent
            return
        ys = sorted(cy for cy, _, _ in lines)
        thick = float(np.median([t for _, _, t in lines]))
        span = ys[-1] - ys[0] + 2 * thick
        self.extent_px = float(np.clip(span, 0.3 * frame_extent, frame_extent))
        log.debug("text area is %.0f%% of the frame height", 100 * self.extent_px / frame_extent)

    def _travel(self, s: _Sample) -> float:
        return abs(s.pos - self.anchor.pos) / self.extent

    def _rectified(self, s: _Sample) -> tuple[np.ndarray, np.ndarray]:
        """(warp from the sample's small coords to its own straightened view, full-res image)."""
        shift = [0.0, 0.0]
        shift[self.axis] = -s.pos
        R = _translation(*shift) @ s.H
        if not self.opts.rectify or np.allclose(R, np.eye(3), atol=1e-3):
            return R, s.image
        S = np.diag([self.scale, self.scale, 1.0])
        Rf = np.linalg.inv(S) @ R @ S
        h, w = s.image.shape[:2]
        bg = [float(v) for v in np.median(s.image[::8, ::8].reshape(-1, s.image.shape[2]), axis=0)]
        img = cv2.warpPerspective(s.image, Rf, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
        return R, img

    def _straighten(self, s: _Sample) -> None:
        """Correct residual rotation so text lines are horizontal.

        Chained estimates drift; the page's own text lines are an absolute
        reference, so each keyframe is checked against them."""
        shift = [0.0, 0.0]
        shift[self.axis] = -s.pos
        R = _translation(*shift) @ s.H
        h, w = s.small.shape
        view = cv2.warpPerspective(s.small, R, (w, h), borderMode=cv2.BORDER_REPLICATE)
        angle = estimate_skew(view, limit=8.0)
        if abs(angle) >= 7.5:
            angle = 0.0  # at the edge of the search: not a trustworthy reading
        if angle:
            C = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), [0, 0, 1]])
            s.H = np.linalg.inv(_translation(*shift)) @ C @ R
            log.debug("frame %d: straightened by %.1f°", s.index, angle)

    # -- tracking ---------------------------------------------------------

    def _start_segment(self, s: _Sample) -> None:
        angle = estimate_skew(s.small) if self.opts.deskew else 0.0
        h, w = s.small.shape
        R = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), [0, 0, 1]])
        seg = self.next_segment
        self.next_segment += 1
        self.segments[seg] = _Segment()
        s.H, s.segment = R, seg
        s.pos = self._position(R, s.small.shape)
        self.anchor = _Anchor(s.feats, R, seg, s.pos)
        self.candidates, self.soft = [], []
        self.prev_good = None
        self.pending_resync = seg > 0
        log.debug("frame %d: new tracking segment %d (skew %.1f°)", s.index, seg, angle)

    def _search_library(self, s: _Sample) -> tuple[_Anchor, np.ndarray] | None:
        best = None
        for i, a in enumerate(reversed(self.library)):
            if i >= _LIBRARY_SEARCH:
                break
            m = _match(s.feats, a.feats)
            if m and (best is None or m[1] > best[1]):
                best = (a, m[1], a.H @ m[0])
                if m[1] >= 3 * _MIN_INLIERS:
                    break
        if best is None:
            return None
        log.debug("frame %d: found among captured frames (segment %d, %d inliers)", s.index, best[0].segment, best[1])
        return best[0], best[2]

    def _track(self, s: _Sample, texty: bool) -> tuple[np.ndarray, _Anchor] | None:
        """Place the sample in page coordinates: (homography, anchor it is relative to)."""
        a = self.anchor
        if texty:
            provisional = a is not None and not self.segments[a.segment].emitted
            # A segment that hasn't produced a keyframe yet may be a false
            # start (the camera swinging back); prefer to place the frame on
            # text that was already captured.
            if provisional and self.library:
                found = self._search_library(s)
                if found:
                    return found[1], found[0]
            if a is not None:
                m = _match(s.feats, a.feats)
                if m:
                    return a.H @ m[0], a
        r = self.ref
        if a is not None and r is not None and r.segment == a.segment:
            if texty and r.feats is not None:
                m = _match(s.feats, r.feats)
                if m:
                    return r.H @ m[0], a
            if self.prev is r and self.blind_run < _MAX_BLIND:
                # Too blurred for features: use the translation found by phase
                # correlation, but only between consecutive samples and only
                # briefly (a flick lasts a fraction of a second; a long run
                # means the camera is looking at something else).
                (dx, dy), resp = cv2.phaseCorrelate(r.small.astype(np.float32), s.small.astype(np.float32),
                                                    self._window(s.small.shape))
                step = _translation(-dx, -dy)
                agree, ok = 1.0, True
                if s.feats is not None:
                    # Check the step against the last view with features (the
                    # previous one may have been too blurred to have any).
                    v = r if r.feats is not None else self.last_seen
                    if v is not None and v.segment == r.segment and v.feats is not None:
                        H = np.linalg.inv(v.H) @ r.H @ step
                        agree = _agreement(H, s.feats, v.feats)
                        ok = agree >= _PHASE_AGREEMENT and _distinct(H, s.feats, v.feats, agree)
                log.debug("frame %d: phase shift (%.1f, %.1f), response %.2f, agreement %.2f",
                          s.index, dx, dy, resp, agree)
                if resp >= self.opts.min_response and ok:
                    self.blind_run += 1
                    return r.H @ step, a
        if texty and self.library and not (a is not None and not self.segments[a.segment].emitted):
            found = self._search_library(s)
            if found:
                return found[1], found[0]
        return None

    _win: np.ndarray | None = None

    def _window(self, shape: tuple[int, int]) -> np.ndarray:
        if self._win is None or self._win.shape != shape:
            self._win = cv2.createHanningWindow(shape[::-1], cv2.CV_32F)
        return self._win

    # -- emission ---------------------------------------------------------

    def _covered(self, s: _Sample) -> bool:
        seg = self.segments[s.segment]
        eps = 0.02 * self.extent
        return seg.emitted and seg.lo - eps <= s.pos <= seg.hi + eps

    def _emit(self, pool: list[_Sample]) -> Keyframe | None:
        best = max(pool, key=lambda c: c.sharpness)
        best.H = _normalise(best.H, best.small.shape)
        best.pos = self._position(best.H, best.small.shape)
        if self.opts.deskew:
            self._straighten(best)
        R, img = self._rectified(best)
        seg = self.segments[best.segment]
        silent = self._covered(best)
        # The chosen frame becomes the new anchor; frames after it count
        # toward the next keyframe.
        self.anchor = _Anchor(best.feats, best.H, best.segment, best.pos)
        self.library.append(self.anchor)
        self.candidates = [c for c in self.candidates
                           if c.index > best.index and self._travel(c) >= self.advance * 0.5]
        self.soft = [c for c in self.soft if c.index > best.index and self._travel(c) >= self.advance * 0.5]
        if self.prev_good is not None and self.prev_good.index <= best.index:
            self.prev_good = None
        if silent:
            log.debug("frame %d: already captured, re-anchoring without reading", best.index)
            return None
        if seg.emitted:
            seg.lo, seg.hi = min(seg.lo, best.pos), max(seg.hi, best.pos)
        else:
            seg.emitted, seg.lo, seg.hi = True, best.pos, best.pos
        self.emitted += 1
        resync, self.pending_resync = self.pending_resync, False
        log.debug("keyframe %d at %.2fs (sharpness %.0f, segment %d, position %.2f%s)", best.index,
                  best.time, best.sharpness, best.segment, best.pos / self.extent, ", resync" if resync else "")
        return Keyframe(best.index, best.time, img, best.sharpness, best.pos / self.extent, best.segment, resync)

    def _flush_pending(self) -> Iterator[Keyframe]:
        """Tracking broke: capture the furthest sharp view not read yet, so the
        stretch before the break isn't lost."""
        if self.anchor is None:
            return
        first = not self.segments[self.anchor.segment].emitted
        pool = list(self.candidates)
        if self.prev_good is not None and self.prev_good not in pool:
            pool.append(self.prev_good)
        if not first:
            pool = [c for c in pool if self._travel(c) >= 0.05]
        if not pool:
            return
        furthest = max(self._travel(c) for c in pool)
        pool = [c for c in pool if self._travel(c) >= furthest - 0.1]
        kf = self._emit(pool)
        self.candidates, self.soft, self.prev_good = [], [], None
        if kf is not None:
            yield kf

    def feed(self, idx: int, t: float, frame: np.ndarray) -> Iterator[Keyframe]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape
        if self.width is None:
            # Settle the analysis scale on the first frames that show text.
            width, lines = probe_text(gray)
            if lines:
                self.width = width
                log.debug("analysing at %d px wide", width)
        else:
            width, lines = self.width, None
        self.scale = width / w
        small = gray if width == w else cv2.resize(gray, (width, max(16, round(h * self.scale))),
                                                  interpolation=cv2.INTER_AREA)
        frame_extent = float(small.shape[0] if self.axis == 1 else small.shape[1])
        if self.extent_px is None or self.width_seen != width:
            self.extent_px, self.width_seen = frame_extent, width
        found = lines if lines is not None else text_lines(small)
        n_lines = len(found)
        texty = n_lines >= self.opts.min_text_lines
        s = _Sample(idx, t, frame, small, _features(small, line_pitch(found)) if texty else None, _sharpness(small))
        if texty:
            self.sharp_hist.append(s.sharpness)
        sharp = texty and s.sharpness >= self.opts.blur_ratio * max(self.sharp_hist)

        blind = self.blind_run
        placed = self._track(s, texty)
        # Placed by phase correlation alone: good enough to keep following the
        # page, too uncertain (and usually too blurred) to read.
        guessed = placed is not None and self.blind_run > blind
        if placed is None or self.blind_run == blind:
            self.blind_run = 0  # placed by features, or not at all
        if placed is not None and placed[1] is not self.anchor:
            yield from self._flush_pending()  # relocated elsewhere
            self.anchor = placed[1]
            self.candidates, self.soft, self.prev_good, self.pending_resync = [], [], None, False
        if placed is None:
            if texty or self.prev is not None:
                yield from self._flush_pending()
            if not texty:
                log.debug("frame %d: no text", idx)
                self.prev = None
                return
            # Unplaceable text: start over here, but only on a clear view.
            if n_lines < max(3, self.opts.min_text_lines) or not sharp or s.feats is None:
                log.debug("frame %d: lost and not clear enough to restart", idx)
                self.prev = s
                return
            self._start_segment(s)
            self._measure_text_area(found, frame_extent)
        else:
            s.H, s.segment = placed[0], placed[1].segment
            s.pos = self._position(s.H, small.shape)
        self.ref = self.prev = s
        if s.feats is not None:
            self.last_seen = s
        if not texty or guessed:
            return  # tracked through blur, but never a keyframe
        first = not self.segments[s.segment].emitted
        lower = 0.0 if first else self.advance * 0.5
        upper = _START_TOLERANCE if first else self.advance
        if sharp and self._travel(s) >= lower:
            self.candidates.append(s)
            if len(self.candidates) > _MAX_CANDIDATES:
                # Drop the blurriest older candidate (never the newest).
                worst = min(self.candidates[:-1], key=lambda c: c.sharpness)
                self.candidates.remove(worst)
        elif self._travel(s) >= lower:
            self.soft = (self.soft + [s])[-6:]

        while self._travel(s) >= upper:
            pool = [c for c in self.candidates if lower <= self._travel(c) <= upper]
            if not pool:
                # The view jumped past the window: the last sharp frame before
                # the jump keeps the most overlap with what was read.
                pg = self.prev_good
                if pg is not None and self._travel(pg) >= max(lower, 0.1):
                    pool = [pg]
                elif self._travel(s) < _LAST_RESORT:
                    if not sharp:
                        break  # wait for a sharper view while there is still overlap
                    pool = [s]
                else:
                    # Overshot without a sharp frame: the least blurred view
                    # that still overlaps what was read beats a gap.
                    pool = [c for c in self.soft + [s] if max(lower, 0.1) <= self._travel(c) <= _LAST_RESORT]
                    pool = pool or [s]
            kf = self._emit(pool)
            if kf is not None:
                yield kf
            first, lower, upper = False, self.advance * 0.5, self.advance
        if sharp:
            self.prev_good = s

    def flush(self) -> Iterator[Keyframe]:
        """Capture the last screenful, unless it has barely moved since the last keyframe."""
        r = self.ref
        if r is None:
            return
        first = not self.segments[r.segment].emitted
        if first or self._travel(r) > 0.02:
            pool = self.candidates or [r]
            kf = self._emit(pool)
            if kf is not None:
                yield kf


def select_keyframes(path: str, opts: FrameOptions | None = None) -> Iterator[Keyframe]:
    """Yield keyframes in video order."""
    opts = opts or FrameOptions()
    if not 0.0 <= opts.overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")
    sel = _Selector(opts, axis=1 if opts.direction == "vertical" else 0, advance=1.0 - opts.overlap)
    for idx, t, frame in _iter_samples(path, opts):
        for kf in sel.feed(idx, t, frame):
            yield kf
            if opts.max_keyframes and sel.emitted >= opts.max_keyframes:
                return
    yield from sel.flush()
