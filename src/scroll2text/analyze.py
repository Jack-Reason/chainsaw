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
                      info.width / W, info.fps)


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


def select_frames(st: FrameStats, move_frac: float = 0.2, static_picks: int = 3,
                  min_gap_s: float = 0.5, max_gap_s: float = 4.0, settle: int = 3) -> list[int]:
    """Split the video into short stretches and keep the sharpest frame of each.

    The video is first cut into views at in-place content changes (a page turned). Within
    a view, a stretch ends when the picture has moved by `move_frac` of the frame height;
    a steady view is read `static_picks` times. Frames just after a change are skipped:
    the screen may still be redrawing.
    """
    n = len(st.sharp)
    H = ANALYSIS_WIDTH * 9 / 16
    limit = move_frac * H
    mot = np.hypot(st.dx, st.dy)
    change = change_events(st)
    cuts = [0] + [int(i) for i in np.where(change)[0]] + [n]
    usable = np.ones(n, bool)
    for v0, v1 in zip(cuts[1:], cuts[2:]):
        # after a page turn the screen may be redrawn piecemeal (remote desktops, slow
        # terminals): read the later part of the view
        usable[v0:v0 + max(settle, int(0.3 * (v1 - v0)))] = False
    picks = []
    for v0, v1 in zip(cuts, cuts[1:]):
        if v1 - v0 < 1:
            continue
        vlen = (v1 - v0) / st.fps
        gap = int(round(st.fps * min(max_gap_s, max(min_gap_s, vlen / static_picks))))
        start, acc = v0, np.zeros(2)
        for i in range(v0 + 1, v1 + 1):
            end = i == v1
            if not end:
                acc += (st.dx[i], st.dy[i])   # net movement: hand shake cancels out, scrolling adds up
                end = (np.hypot(*acc) > limit and i - start >= 3) or i - start >= gap
            if end:
                seg = np.arange(start, i)
                seg = seg[usable[seg]] if usable[seg].any() else seg
                picks.append(int(seg[np.argmax(st.sharp[seg])]))
                start, acc = i, np.zeros(2)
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
