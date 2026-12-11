"""Pick a small set of sharp, overlapping keyframes from a scrolling-text video.

The idea: sample the video at a modest rate, measure how far the content has
scrolled between consecutive samples (phase correlation on a downscaled
grayscale image), and emit a keyframe every time the content has moved by
roughly ``1 - overlap`` of the frame height. Within each window we keep the
sharpest frame, so motion-blurred frames mid-scroll are avoided.

Consecutive keyframes therefore share about ``overlap`` of their content,
which is what lets the merge step stitch the transcriptions together.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterator

import cv2
import numpy as np

log = logging.getLogger(__name__)

_ANALYSIS_WIDTH = 320  # px width used for motion estimation
_START_TOLERANCE = 0.03  # max scroll before the first keyframe (fraction of frame)
_MAX_CANDIDATES = 12  # bounds memory: 4K frames are ~25 MB each


@dataclass
class Keyframe:
    index: int  # frame number in the source video
    time: float  # seconds
    image: np.ndarray  # BGR, cropped/rotated
    sharpness: float


@dataclass
class FrameOptions:
    sample_fps: float = 6.0
    overlap: float = 0.5  # target fraction of shared content between keyframes
    direction: str = "vertical"  # or "horizontal"
    crop: tuple[int, int, int, int] | None = None  # x, y, w, h in output orientation
    rotate: int = 0  # extra clockwise rotation: 0, 90, 180, 270
    max_keyframes: int | None = None
    min_response: float = 0.03  # phase-correlation confidence below this = "big jump"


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


@dataclass
class _Candidate:
    index: int
    time: float
    image: np.ndarray
    sharpness: float
    travel: float  # scroll travel since last keyframe at this sample (fraction of frame)


@dataclass
class _State:
    since_key: float = 0.0
    candidates: list[_Candidate] = field(default_factory=list)
    emitted: int = 0


def select_keyframes(path: str, opts: FrameOptions | None = None) -> Iterator[Keyframe]:
    """Yield keyframes in video order."""
    opts = opts or FrameOptions()
    if not 0.0 <= opts.overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")
    advance = 1.0 - opts.overlap  # how far content moves between keyframes
    axis = 1 if opts.direction == "vertical" else 0  # index into (dx, dy)

    prev_small: np.ndarray | None = None
    window: np.ndarray | None = None
    st = _State()
    first = True
    last: _Candidate | None = None

    def emit(pool: list[_Candidate]) -> Keyframe:
        best = max(pool, key=lambda c: c.sharpness)
        # Re-base on the chosen frame: travel after it counts toward the next keyframe.
        st.since_key = max(0.0, st.since_key - best.travel)
        st.candidates = [
            _Candidate(c.index, c.time, c.image, c.sharpness, c.travel - best.travel)
            for c in st.candidates
            if c.index > best.index and c.travel - best.travel >= advance * 0.5
        ]
        st.emitted += 1
        log.debug("keyframe %d at %.2fs (sharpness %.0f)", best.index, best.time, best.sharpness)
        return Keyframe(best.index, best.time, best.image, best.sharpness)

    for idx, t, frame in _iter_samples(path, opts):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        scale = _ANALYSIS_WIDTH / w
        small = cv2.resize(gray, (_ANALYSIS_WIDTH, max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
        small = small.astype(np.float32)
        if window is None or window.shape != small.shape:
            window = cv2.createHanningWindow(small.shape[::-1], cv2.CV_32F)

        if prev_small is not None:
            (dx, dy), response = cv2.phaseCorrelate(prev_small, small, window)
            extent = small.shape[0] if axis == 1 else small.shape[1]
            shift = abs((dx, dy)[axis]) / extent
            if response < opts.min_response:
                # Frames barely correlate: the content jumped further than we can
                # measure. Treat it as a full advance so no text is skipped.
                shift = max(shift, advance)
            st.since_key += shift
        prev_small = small

        # Candidates come from the back half of each window. The first keyframe
        # must show the very top, so it is taken before any real scrolling.
        lower = 0.0 if first else advance * 0.5
        upper = _START_TOLERANCE if first else advance
        if st.since_key >= lower:
            st.candidates.append(_Candidate(idx, t, frame, _sharpness(gray), st.since_key))
            if len(st.candidates) > _MAX_CANDIDATES:
                # Drop the blurriest older candidate (never the newest).
                worst = min(st.candidates[:-1], key=lambda c: c.sharpness)
                st.candidates.remove(worst)
        last = _Candidate(idx, t, frame, 0.0, st.since_key)

        if st.since_key >= upper:
            pool = [c for c in st.candidates if c.travel <= upper] or st.candidates[:1]
            first = False
            yield emit(pool)
            if opts.max_keyframes and st.emitted >= opts.max_keyframes:
                return

    # Flush the tail of the video so the last screenful is captured, unless it
    # has barely moved since the previous keyframe.
    if first or st.since_key > 0.05:
        if st.candidates:
            yield emit(st.candidates)
        elif last is not None:
            yield emit([last])
