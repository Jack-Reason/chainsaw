"""Cheap whole-video pass: sharpness, motion and content changes for every frame."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .video import frames, probe

ANALYSIS_WIDTH = 960


@dataclass
class FrameStats:
    sharp: np.ndarray    # high-frequency energy per frame
    dx: np.ndarray       # shift from previous frame (analysis pixels)
    dy: np.ndarray
    resp: np.ndarray     # phase-correlation response (1 = same picture moved, ~0 = new picture)
    scale: float         # analysis pixels -> full-resolution pixels
    fps: float
    w: int = 960         # analysis frame size
    h: int = 540


def analyze(path: str) -> FrameStats:
    info = probe(path)
    W = ANALYSIS_WIDTH if info.width >= info.height else int(ANALYSIS_WIDTH * info.width / info.height) // 2 * 2
    H = int(round(W * info.height / info.width)) // 2 * 2
    win = cv2.createHanningWindow((W, H), cv2.CV_32F)
    sharp, dx, dy, resp = [], [], [], []
    prev = None
    for _, g in frames(path, W, H):
        f = g.astype(np.float32)
        lap = cv2.Laplacian(f, cv2.CV_32F, ksize=3)
        sharp.append(float(np.mean(lap * lap)))
        if prev is None:
            dx.append(0.0); dy.append(0.0); resp.append(1.0)
        else:
            (sx, sy), r = cv2.phaseCorrelate(prev, f, win)
            dx.append(sx); dy.append(sy); resp.append(r)
        prev = f
    return FrameStats(np.array(sharp), np.array(dx), np.array(dy), np.array(resp),
                      info.width / W, info.fps, W, H)


def change_events(st: FrameStats) -> np.ndarray:
    """Frames where the content changed in place (a page turned) while the camera was steady."""
    n = len(st.sharp)
    mot = np.hypot(st.dx, st.dy)
    change = np.zeros(n, bool)
    for i in range(1, n):
        if st.resp[i] < 0.25:
            nb = np.r_[mot[max(1, i - 4):i], mot[i + 1:i + 5]]
            rn = np.r_[st.resp[max(1, i - 4):i], st.resp[i + 1:i + 5]]
            if len(nb) and np.median(nb) < 4 and np.median(rn) > 0.6:
                change[i] = True
    return change


def frame_quality(st: FrameStats) -> np.ndarray:
    """Sharpness discounted by motion: a frame taken mid-scroll is smeared even when its
    edges look strong."""
    # Sharpness is the signal that counts: phone video of a scrolling screen alternates
    # smeared frames with the odd crisp one, and a repeated (duplicated) frame shows no
    # motion while being just as smeared. Motion only breaks near-ties.
    mot = np.hypot(st.dx, st.dy)
    vm = np.maximum(mot, np.r_[mot[1:], 0.0])        # motion into and out of the frame
    return st.sharp / (1.0 + (vm / 25.0) ** 2)


def select_frames(st: FrameStats, move_frac: float = 0.4, static_picks: int = 3,
                  min_gap_s: float = 0.5, max_gap_s: float = 4.0, settle: int = 3) -> list[int]:
    """Choose the frames to read: steady, sharp frames that together cover all the text.

    The video is first cut into views at in-place content changes (a page turned). Within a
    view, each next frame is chosen among those that still overlap the last one (the
    picture moved less than `move_frac` of the frame height since), preferring steady,
    sharp frames that get furthest; a steady view is read `static_picks` times. Frames
    just after a change are skipped: the screen may still be redrawing.
    """
    n = len(st.sharp)
    dmax = move_frac
    q = frame_quality(st)
    pos = np.cumsum(np.c_[st.dx / st.w, st.dy / st.h], axis=0)   # in frame extents
    change = change_events(st)
    cuts = [0] + [int(i) for i in np.where(change)[0]] + [n]
    usable = np.ones(n, bool)
    for v0, v1 in zip(cuts[1:], cuts[2:]):
        # after a page turn the screen may be redrawn piecemeal (remote desktops, slow
        # terminals): read the later part of the view
        usable[v0:v0 + max(settle, int(0.3 * (v1 - v0)))] = False
    picks = []
    for v0, v1 in zip(cuts, cuts[1:]):
        idx = np.arange(v0, v1)
        idx = idx[usable[idx]]
        if len(idx) == 0:
            continue
        vlen = (v1 - v0) / st.fps
        gapf = st.fps * min(max_gap_s, max(min_gap_s, vlen / static_picks))

        def reach(p, js):
            d = np.hypot(*(pos[js] - pos[p]).T)
            return np.maximum(d / dmax, (js - p) / gapf)

        # first pick: best frame among those overlapping the view's first frame
        r = reach(idx[0], idx)
        win = idx[r <= 1.0]
        p = int(win[np.argmax(q[win])])
        picks.append(p)
        while True:
            js = idx[idx > p]
            if len(js) == 0:
                break
            r = reach(p, js)
            if r[-1] <= 0.5:
                break                     # the rest of the view is already covered
            ok = r <= 1.0
            if not ok.any():
                p = int(js[0])            # nothing overlaps: take the next frame
            else:
                cand, rc = js[ok], r[ok]
                p = int(cand[np.argmax(q[cand] * (0.5 + rc))])
            picks.append(p)
    return picks


def frame_weights(st: FrameStats, picks: list, span_s: float = 2.0) -> list:
    """Sharpness of each picked frame relative to the sharpest frames nearby showing the same view."""
    n = len(st.sharp)
    change = change_events(st)
    view = np.cumsum(change)
    span = int(span_s * st.fps)
    out = []
    for f in picks:
        lo, hi = max(0, f - span), min(n, f + span + 1)
        idx = np.arange(lo, hi)
        idx = idx[view[idx] == view[f]]
        ref = np.percentile(st.sharp[idx], 90) if len(idx) else st.sharp[f]
        out.append(float(min(1.0, st.sharp[f] / ref)) if ref > 0 else 0.0)
    return out
