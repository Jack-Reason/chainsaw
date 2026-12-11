"""Synthetic scrolling-text videos with known ground truth, for tests."""

from __future__ import annotations

import random

import cv2
import numpy as np

LINE_H = 34
MARGIN = 20
FONT = cv2.FONT_HERSHEY_SIMPLEX


def make_lines(n: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
             "mike november oscar papa quebec romeo sierra tango uniform victor whiskey").split()
    return [f"{i + 1:03d} " + " ".join(rng.choice(words) for _ in range(rng.randint(3, 6))) for i in range(n)]


def render_page(lines: list[str], width: int = 640) -> np.ndarray:
    h = MARGIN * 2 + LINE_H * len(lines)
    page = np.full((h, width, 3), 245, np.uint8)
    for i, line in enumerate(lines):
        y = MARGIN + LINE_H * (i + 1) - 10
        cv2.putText(page, line, (16, y), FONT, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    return page


def visible_lines(lines: list[str], offset: float, view_h: int) -> list[str]:
    """Lines entirely inside the viewport whose top is at page y=offset."""
    out = []
    for i, line in enumerate(lines):
        top = MARGIN + LINE_H * i
        if top >= offset and top + LINE_H <= offset + view_h:
            out.append(line)
    return out


def write_video(path: str, page: np.ndarray, offsets: list[float], view_h: int, fps: float = 30,
                noise: float = 4.0, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    w = page.shape[1]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, view_h))
    assert vw.isOpened()
    for k, off in enumerate(offsets):
        o = int(round(off))
        frame = page[o:o + view_h].copy()
        # Camera-ish: motion blur proportional to speed, sensor noise.
        speed = abs(offsets[k] - offsets[k - 1]) if k else 0
        if speed > 2:
            ksize = int(min(speed, 25)) | 1
            kern = np.zeros((ksize, 1), np.float32)
            kern[:, 0] = 1.0 / ksize
            frame = cv2.filter2D(frame, -1, kern)
        frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
        vw.write(frame)
    vw.release()


def scroll_offsets(total: float, fps: float = 30, seed: int = 0) -> list[float]:
    """Flick-and-pause scrolling, like a person swiping through text."""
    rng = random.Random(seed)
    offs = [0.0] * int(fps * 0.7)
    pos = 0.0
    while pos < total:
        flick = min(total - pos, rng.uniform(120, 260))
        n = rng.randint(8, 16)
        for i in range(1, n + 1):
            # ease-out
            t = i / n
            offs.append(pos + flick * (1 - (1 - t) ** 2))
        pos += flick
        offs += [pos] * rng.randint(4, 14)
    offs += [pos] * int(fps * 0.5)
    return offs
