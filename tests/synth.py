"""Synthetic scrolling-text videos with known ground truth, for tests."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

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


# ---------------------------------------------------------------------------
# Harder footage: hand shake, jumps, blank stretches, camera looking away.


@dataclass
class Shot:
    """One video frame: where the camera looks and what it sees."""

    offset: float  # page y at the top of the view
    scene: str = "page"  # "page", "blank" (screen off / wall) or "away" (an unrelated scene)
    pan: float = 0.0  # 0..1: how far the view has panned off the page toward the "away" scene
    dx: float = 0.0  # camera shake in px
    dy: float = 0.0
    angle: float = 0.0  # degrees
    persp: float = 0.0  # keystone from tilting the phone


def make_scene(w: int, h: int, seed: int = 0) -> np.ndarray:
    """An unrelated, text-free view (a desk, a wall with things on it)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        img[..., c] = 90 + 60 * np.sin(xx / w * 3 + c) + 40 * np.cos(yy / h * 2 + 2 * c)
    img = img.astype(np.uint8)
    for _ in range(14):
        color = tuple(int(v) for v in rng.integers(20, 235, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(30, 200)), y + int(rng.integers(30, 200))), color, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(15, 90)), color, -1)
    blot = cv2.GaussianBlur(rng.normal(0, 25, (h, w, 1)).astype(np.float32), (0, 0), 3)
    return np.clip(img + blot[..., None], 0, 255).astype(np.uint8)


def _page_view(page: np.ndarray, s: Shot, view_h: int) -> np.ndarray:
    w = page.shape[1]
    cx, cy = w / 2, view_h / 2
    a = np.deg2rad(s.angle)
    # View -> page: rotate about the view centre, shake, scroll, keystone.
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    C = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    T = np.array([[1, 0, cx + s.dx], [0, 1, cy + s.offset + s.dy], [0, 0, 1]])
    P = np.array([[1, 0, 0], [0, 1, 0], [s.persp, 0, 1]])
    M = T @ R @ P @ C
    return cv2.warpPerspective(page, M, (w, view_h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(40, 40, 40))


def render_shots(path: str, page: np.ndarray, shots: list[Shot], view_h: int, fps: float = 30,
                 noise: float = 4.0, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    w = page.shape[1]
    scene = make_scene(w, view_h, seed + 100)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, view_h))
    assert vw.isOpened()
    prev = None
    for s in shots:
        if s.scene == "blank":
            frame = np.full((view_h, w, 3), 28, np.uint8)
        elif s.scene == "away" or s.pan >= 1:
            frame = scene.copy()
        else:
            frame = _page_view(page, s, view_h)
            if s.pan > 0:
                k = int(round(s.pan * w))
                frame = np.hstack([frame[:, k:], scene[:, :k]])
        # Motion blur along the dominant motion since the previous frame.
        if prev is not None and s.scene == "page" and prev.scene == "page":
            vy = s.offset + s.dy - prev.offset - prev.dy
            vx = s.dx - prev.dx + (s.pan - prev.pan) * w
            speed = float(np.hypot(vx, vy))
            if speed > 2:
                ksize = int(min(speed, 25)) | 1
                kern = np.zeros((ksize, ksize), np.float32)
                c = ksize // 2
                ux, uy = vx / speed, vy / speed
                for t in np.linspace(-c, c, ksize * 2):
                    kern[int(round(c + t * uy)), int(round(c + t * ux))] = 1
                frame = cv2.filter2D(frame, -1, kern / kern.sum())
        frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
        vw.write(frame)
        prev = s
    vw.release()


def add_shake(shots: list[Shot], fps: float = 30, amp: float = 6.0, angle: float = 1.2,
              persp: float = 4e-5, tilt: float = 0.0, seed: int = 0) -> list[Shot]:
    """Hand tremor: smooth random wobble in position, rotation and keystone.
    ``tilt`` adds a constant rotation, as when the phone is held crooked."""
    rng = np.random.default_rng(seed)
    t = np.arange(len(shots)) / fps

    def wobble(scale: float) -> np.ndarray:
        out = np.zeros_like(t)
        for f in rng.uniform(0.3, 3.0, 4):
            out += np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        return out / 2 * scale

    dx, dy, da, dp = wobble(amp), wobble(amp), wobble(angle), wobble(persp)
    return [Shot(s.offset, s.scene, s.pan, s.dx + dx[i], s.dy + dy[i], s.angle + da[i] + tilt, s.persp + dp[i])
            for i, s in enumerate(shots)]


def jumpy_offsets(total: float, view_h: int, fps: float = 30, seed: int = 0) -> list[float]:
    """Scrolling with sudden jumps (dropped frames, a stuttering app): the view
    moves up to two thirds of a screen from one frame to the next."""
    rng = random.Random(seed)
    offs = [0.0] * int(fps * 0.7)
    pos = 0.0
    while pos < total:
        if rng.random() < 0.5:
            step = min(total - pos, rng.uniform(0.4, 0.65) * view_h)
            pos += step
            offs += [pos] * rng.randint(6, 12)
        else:
            flick = min(total - pos, rng.uniform(120, 220))
            n = rng.randint(8, 14)
            offs += [pos + flick * (1 - (1 - i / n) ** 2) for i in range(1, n + 1)]
            pos += flick
            offs += [pos] * rng.randint(4, 10)
    offs += [pos] * int(fps * 0.5)
    return offs


def with_blanks(shots: list[Shot], fps: float = 30, every: float = 3.0, length: float = 0.8,
                drift: float = 120.0) -> list[Shot]:
    """Insert stretches with no text (screen off, camera on the wall) during
    pauses, every ``every`` seconds. The page scrolls ``drift`` px while
    nothing is visible, so tracking must pick up where it is afterwards."""
    end = max(s.offset for s in shots)
    out: list[Shot] = []
    extra = 0.0
    next_at = every * fps
    for k, s in enumerate(shots):
        p = shots[k - 1] if k else None
        paused = (p is not None and s.scene == p.scene == "page" and s.pan == p.pan == 0
                  and s.offset == p.offset)
        if len(out) >= next_at and paused and k < len(shots) - fps:
            out += [replace(s, offset=min(s.offset + extra, end), scene="blank") for _ in range(int(length * fps))]
            extra += drift
            next_at = len(out) + every * fps
        out.append(replace(s, offset=min(s.offset + extra, end)))
    return out


def away_and_back(shots: list[Shot], view_h: int, at: float = 0.45, fps: float = 30,
                  back_by: float = 0.0, pan_time: float = 0.5, stay: float = 1.0) -> list[Shot]:
    """The camera pans off the screen at fraction ``at`` of the video, stays away,
    then pans back. Meanwhile the page has scrolled back up by ``back_by``
    screens (0: it comes back to the same place), so on return the text being
    shown was already read and scrolling resumes over it."""
    k = int(len(shots) * at)
    while k < len(shots) - 1 and shots[k].offset != shots[k + 1].offset:
        k += 1  # leave during a pause
    here = shots[k].offset
    there = max(0.0, here - back_by * view_h)
    n_pan, n_stay = int(pan_time * fps), int(stay * fps)
    out = list(shots[:k])
    out += [Shot(here, pan=(i + 1) / n_pan) for i in range(n_pan)]
    out += [Shot(here, "away") for _ in range(n_stay)]
    out += [Shot(there, pan=1 - (i + 1) / n_pan) for i in range(n_pan)]
    out += [Shot(there) for _ in range(int(0.3 * fps))]
    if there < here:
        n = max(1, int((here - there) / 6))
        out += [Shot(there + (here - there) * (i + 1) / n) for i in range(n)]
        out += [Shot(here) for _ in range(int(0.3 * fps))]
    return out + list(shots[k:])
