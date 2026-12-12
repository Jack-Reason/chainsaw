"""A synthetic stand-in for a hard real clip: a phone filming a tablet that
shows a terminal of small, dense, light-on-dark text. First the text scrolls
like `cat` output, then `more` jumps a page at a time. Hand shake and a
perspective view of the tablet, with a desk around it and a fixed window
title bar and status line on screen."""

from __future__ import annotations

import random

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
ROW = 15  # px per terminal row on the tablet screen
ROWS = 46  # rows visible
SCREEN_W = 900
TITLE = 28


def terminal_lines(n: int = 211, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    words = ("the a model said you file run error output value config server request token page line "
             "number system user input check update build test result data list start stop path").split()
    out = []
    for i in range(n):
        r = rng.random()
        if r < 0.08:
            out.append("You said:")
        elif r < 0.12:
            out.append(rng.choice(["ok", "done", "---", "Exit 0"]))
        else:
            out.append(" ".join(rng.choice(words) for _ in range(rng.randint(4, 12))) + rng.choice(["", ".", ":", ","]))
    return out


def _screen(lines: list[str], top: float, status: str | None) -> np.ndarray:
    """The tablet screen: title bar, rows starting at row ``top`` (fractional = mid-scroll)."""
    h = TITLE + ROW * ROWS + 8
    img = np.full((h, SCREEN_W, 3), 30, np.uint8)
    cv2.rectangle(img, (0, 0), (SCREEN_W, TITLE), (70, 70, 70), -1)
    cv2.putText(img, "Terminal - bash - 120x46", (330, 19), FONT, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
    first = int(np.floor(top))
    frac = top - first
    body = np.full((ROW * (ROWS + 1), SCREEN_W, 3), 30, np.uint8)
    for k in range(ROWS + 1):
        i = first + k
        if 0 <= i < len(lines):
            cv2.putText(body, lines[i], (8, ROW * k + 11), FONT, 0.4, (225, 225, 225), 1, cv2.LINE_AA)
    off = int(round(frac * ROW))
    n_rows = ROWS - (1 if status else 0)
    img[TITLE:TITLE + ROW * n_rows] = body[off:off + ROW * n_rows]
    if status:
        y = TITLE + ROW * n_rows
        cv2.rectangle(img, (0, y), (110, y + ROW), (225, 225, 225), -1)
        cv2.putText(img, status, (4, y + 11), FONT, 0.4, (30, 30, 30), 1, cv2.LINE_AA)
    return img


def timeline(n_lines: int, fps: float, seed: int = 0) -> list[tuple[float, str | None]]:
    """(top row, status) per frame: cat-like scroll, then `more` pages."""
    rng = random.Random(seed)
    t: list[tuple[float, str | None]] = [(0.0, None)] * int(fps * 1.0)
    top = 0.0
    while top < 40:  # cat: lines stream in, in bursts
        burst = rng.uniform(6, 14)
        n = int(fps * 0.4)
        t += [(top + burst * (i + 1) / n, None) for i in range(n)]
        top += burst
        t += [(top, None)] * int(fps * rng.uniform(0.3, 0.8))
    page = ROWS - 2
    while top + ROWS - 1 < n_lines:
        top = min(top + page, n_lines - ROWS + 1)
        pct = int(100 * min(1.0, (top + ROWS - 1) / n_lines))
        t += [(top, f"--More--({pct}%)")] * int(fps * rng.uniform(1.6, 2.4))
    return t


def timeline_more(n_lines: int, fps: float, seed: int = 0) -> list[tuple[float, str | None]]:
    """Like Jack's clip: `cat` leaves the END of the file on screen, then `more`
    pages through from the top; every screen is held steady for a few seconds."""
    rng = random.Random(seed)
    t: list[tuple[float, str | None]] = [(float(n_lines - ROWS), None)] * int(fps * rng.uniform(4, 5))
    top = 0.0
    while True:
        pct = int(100 * min(1.0, (top + ROWS - 1) / n_lines))
        t += [(top, f"--More--({pct}%)")] * int(fps * rng.uniform(3.5, 5.5))
        if top + ROWS - 1 >= n_lines:
            break
        top = min(top + ROWS - 2, n_lines - ROWS + 1)
    return t


def _tablet(scr: np.ndarray) -> np.ndarray:
    """The terminal window on a tablet: black bezel and a status bar with its own text."""
    h, w = scr.shape[:2]
    bar, bez = 26, 22
    out = np.full((h + bar + 2 * bez, w + 2 * bez, 3), 8, np.uint8)
    cv2.putText(out, "10:17am Sat 12 Dec", (bez + 10, bez + 18), FONT, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(out, "Terminal  100%", (bez + w - 140, bez + 18), FONT, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    out[bez + bar : bez + bar + h, bez : bez + w] = scr
    return out


def write_terminal_video(path: str, lines: list[str], size=(2560, 1440), fps: float = 24, seed: int = 0,
                         jack: bool = False) -> None:
    """``jack``: mimic the real clip: smaller tablet, `cat` tail then `more`
    pages held steady, and one fast camera move in the middle."""
    rng = np.random.default_rng(seed)
    W, H = size
    desk = np.zeros((H, W, 3), np.uint8)
    desk[:] = (150, 170, 190) if jack else (60, 75, 95)  # jack: a bright room around the tablet
    desk = np.clip(desk + cv2.GaussianBlur(rng.normal(0, 18, (H, W)), (0, 0), 6)[..., None], 0, 255).astype(np.uint8)
    tl = timeline_more(len(lines), fps, seed) if jack else timeline(len(lines), fps, seed)
    move_at = len(tl) // 2  # the camera swings away and back over about a second
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    screen = (lambda top, status: _tablet(_screen(lines, top, status))) if jack else \
        (lambda top, status: _screen(lines, top, status))
    sh, sw = screen(0, None).shape[:2]
    # Tablet corners in the camera frame (seen slightly from below and the side).
    base = np.float32([[W * 0.16, H * 0.06], [W * 0.86, H * 0.10], [W * 0.84, H * 0.95], [W * 0.18, H * 0.92]])
    if jack:  # tablet smaller in the frame
        c0 = base.mean(axis=0)
        base = ((base - c0) * 0.78 + c0).astype(np.float32)
    src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    ph = rng.uniform(0, 6.28, 6)
    prev = None
    for k, (top, status) in enumerate(tl):
        s = k / fps
        dx = 9 * np.sin(2 * np.pi * 0.7 * s + ph[0]) + 5 * np.sin(2 * np.pi * 1.9 * s + ph[1])
        dy = 9 * np.sin(2 * np.pi * 0.5 * s + ph[2]) + 5 * np.sin(2 * np.pi * 2.3 * s + ph[3])
        ang = np.deg2rad(0.8 * np.sin(2 * np.pi * 0.4 * s + ph[4]))
        if jack and move_at <= k < move_at + int(2 * fps):
            u = (k - move_at) / (2 * fps)  # 0..1: swing right and back over two seconds
            dx += 700 * np.sin(np.pi * u)
            dy += 150 * np.sin(np.pi * u)
        c = base.mean(axis=0)
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        dst = ((base - c) @ R.T + c + [dx, dy]).astype(np.float32)
        M = cv2.getPerspectiveTransform(src, dst)
        frame = desk.copy()
        scr = screen(top, status)
        cv2.warpPerspective(scr, M, (W, H), dst=frame, borderMode=cv2.BORDER_TRANSPARENT)
        if prev is not None:
            v = float(np.hypot(dx - prev[0], dy - prev[1]))
            if v > 1.5:
                ks = int(min(v * 1.5, 61)) | 1
                frame = cv2.blur(frame, (ks, 1)) if abs(dx - prev[0]) > abs(dy - prev[1]) else cv2.blur(frame, (1, ks))
        prev = (dx, dy)
        frame = np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
        vw.write(frame)
    vw.release()
