"""Read a frame with the Tesseract OCR engine.

An alternative to the vision model: no model server and no GPU, and much
faster per frame. It needs the ``tesseract`` program (``brew install
tesseract``, ``apt install tesseract-ocr``, or the Windows installer from the
Tesseract project) and is called as a subprocess, so no Python bindings are
needed.

The frame is scaled so text lines are a size Tesseract reads well, inverted
if the screen is in dark mode, then read with word positions and confidences
(TSV output). Lines cut by the top or bottom edge and low-confidence lines
(glare, bits of the room) are dropped, and a wider vertical gap becomes a
blank line between paragraphs, as the vision prompt asks of the model.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np

from .frames import probe_text, text_region
from .ocr import ReaderError


@dataclass
class TesseractConfig:
    lang: str = "eng"  # e.g. "eng+deu"; the language packs must be installed
    psm: int = 4  # page segmentation mode: 4 = one column of text, 6 = one uniform block, 3 = automatic
    min_conf: float = 25.0  # drop lines whose mean word confidence (0-100) is lower
    line_height: float = 48.0  # scale frames so a line of text is about this many pixels
    binary: str = "tesseract"
    timeout: float = 120.0


class TesseractReader:
    def __init__(self, cfg: TesseractConfig | None = None):
        self.last_input: np.ndarray | None = None
        self.cfg = cfg or TesseractConfig()

    def check(self) -> None:
        exe = shutil.which(self.cfg.binary)
        if exe is None:
            raise ReaderError(
                f"'{self.cfg.binary}' was not found. Install Tesseract (macOS: `brew install tesseract`; "
                "Debian/Ubuntu: `sudo apt install tesseract-ocr`) or use --engine vision."
            )
        try:
            out = subprocess.run([exe, "--list-langs"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as e:
            raise ReaderError(f"could not run {exe}: {e}") from e
        have = {ln.strip() for ln in (out.stdout + out.stderr).splitlines()[1:]}
        missing = [lang for lang in self.cfg.lang.split("+") if lang and lang not in have]
        if have and missing:
            raise ReaderError(
                f"Tesseract has no language data for {', '.join(missing)} (installed: "
                f"{', '.join(sorted(have)) or 'none'}). Install it, e.g. `brew install tesseract-lang` "
                f"or `sudo apt install tesseract-ocr-{missing[0]}`."
            )

    # -- image preparation --------------------------------------------------

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        width, found = probe_text(gray)
        k = gray.shape[1] / width  # analysis px -> image px
        if found:
            # Read only the text area: the room around a tablet is no help, and
            # whether it is dark mode is a question about the screen, not the room.
            h, w = gray.shape
            small = gray if width == w else cv2.resize(gray, (width, max(16, round(h * width / w))),
                                                      interpolation=cv2.INTER_AREA)
            box = text_region(small)
            if box is not None:
                pad = 2.0 * float(np.median([t for _, _, t in found]))
                x0 = max(0, int((box[0] - pad) * k))
                y0 = max(0, int((box[1] - pad) * k))
                x1 = min(w, int((box[0] + box[2] + pad) * k))
                y1 = min(h, int((box[1] + box[3] + pad) * k))
                gray = gray[y0:y1, x0:x1]
                found = [(cy - y0 / k, length, thick) for cy, length, thick in found]
        h, w = gray.shape
        if np.median(gray) < 110:
            gray = 255 - gray  # dark mode: Tesseract wants dark text on light
        if found:
            # Blob thickness ~ the height of a line of glyphs, at analysis scale.
            thick = float(np.median([t for _, _, t in found]))
            # Dense rows can merge into one blob; line spacing caps the estimate.
            ys = sorted(cy for cy, _, _ in found)
            gaps = [b - a for a, b in zip(ys, ys[1:]) if b - a > 2]
            if len(gaps) >= 3:
                thick = min(thick, float(np.percentile(gaps, 25)))
            thick *= k
            scale = self.cfg.line_height / max(thick, 1.0)
            # Shrinking only helps with really big text; too small is far worse.
            scale = float(np.clip(scale, 1.0 if scale > 0.5 else 0.4, 4.0))
        else:
            scale = 1.0
        if abs(scale - 1.0) > 0.1:
            interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
            gray = cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=interp)
        return _remove_rules(_clear_border(gray, self.cfg.line_height), self.cfg.line_height)

    # -- reading ------------------------------------------------------------

    def read(self, image: np.ndarray) -> tuple[str, list[float | None]]:
        """Text, and a confidence (0-100) for each output line (None for blank lines)."""
        gray = self._prepare(image)
        self.last_input = gray  # for --save-frames
        return read_tsv(self._run(gray), gray.shape, self.cfg.min_conf)

    def _run(self, gray: np.ndarray) -> str:
        ok, buf = cv2.imencode(".png", gray)
        if not ok:
            raise ReaderError("failed to encode frame as PNG")
        cmd = [self.cfg.binary, "stdin", "stdout", "-l", self.cfg.lang, "--psm", str(self.cfg.psm), "tsv"]
        try:
            # Tesseract's own threading gains nothing on one page and slows to a
            # crawl when the machine is busy; one thread unless told otherwise.
            env = {**os.environ, "OMP_THREAD_LIMIT": os.environ.get("OMP_THREAD_LIMIT", "1")}
            r = subprocess.run(cmd, input=buf.tobytes(), capture_output=True, timeout=self.cfg.timeout, env=env)
        except FileNotFoundError as e:
            raise ReaderError(f"'{self.cfg.binary}' was not found; install Tesseract") from e
        except subprocess.TimeoutExpired as e:
            raise ReaderError(f"tesseract took longer than {self.cfg.timeout:.0f}s on one frame") from e
        if r.returncode != 0:
            raise ReaderError(f"tesseract failed: {r.stderr.decode(errors='replace').strip()[:500]}")
        return r.stdout.decode("utf-8", errors="replace")

    def transcribe(self, image: np.ndarray) -> str:
        return self.read(image)[0]


def _remove_rules(gray: np.ndarray, line_height: float) -> np.ndarray:
    """Erase long straight lines: bezel edges, seams left by straightening,
    table borders and separators. Tesseract reads vertical ones as "|"."""
    block = int(line_height) | 1
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 8)
    tall = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(2.5 * line_height))))
    wide = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(8 * line_height), 1)))
    rules = cv2.dilate(cv2.bitwise_or(tall, wide), cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    if not cv2.countNonZero(rules):
        return gray
    out = gray.copy()
    out[rules > 0] = int(np.median(gray))
    return out


def _clear_border(gray: np.ndarray, line_height: float) -> np.ndarray:
    """Paint over large dark regions touching the frame edge.

    A shaky or straightened frame can show a strip of the phone or monitor
    bezel at its edges, which Tesseract reads as "|" or "I". Text is never
    taller than a couple of lines, so anything bigger that touches the border
    is not text.
    """
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    h, w = gray.shape
    bad = []
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        touches = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        if touches and (bh > 2.5 * line_height or bw > 0.5 * w and bh > 0.6 * line_height):
            bad.append(i)
    if not bad:
        return gray
    out = gray.copy()
    out[np.isin(labels, bad)] = int(np.median(gray))
    return out


_STRAY = set("|!lI1[](){}_-—–=~'\".,:;/\\")


def _trim_stray(ws: list, lh: float) -> list:
    """Drop a lone punctuation-like token at either end of a line when a wide
    gap separates it from the text: the edge of a bezel, a scroll bar or a
    border read as "|", "l" or "_"."""
    def stray(w, neighbour) -> bool:
        gap = neighbour[4] - (w[4] + w[5]) if neighbour[4] > w[4] else w[4] - (neighbour[4] + neighbour[5])
        return set(w[3]) <= _STRAY and len(w[3]) <= 2 and gap > 0.6 * lh
    ws = sorted(ws, key=lambda w: w[4])
    while len(ws) > 1 and stray(ws[0], ws[1]):
        ws = ws[1:]
    while len(ws) > 1 and stray(ws[-1], ws[-2]):
        ws = ws[:-1]
    return ws


@dataclass
class _Line:
    top: float
    bottom: float
    words: list[str]
    conf: float


def read_tsv(tsv: str, shape: tuple[int, int], min_conf: float) -> tuple[str, list[float | None]]:
    """Turn Tesseract TSV output into text, one output line per line on screen,
    with each line's mean word confidence."""
    height = shape[0]
    groups: dict[tuple[int, int, int], list[tuple[int, int, float, str]]] = {}
    order: list[tuple[int, int, int]] = []
    for row in tsv.splitlines()[1:]:
        f = row.split("\t")
        if len(f) < 12 or f[0] != "5":
            continue
        text = f[11].strip()
        try:
            conf = float(f[10])
            top, h = int(f[7]), int(f[9])
        except ValueError:
            continue
        if not text or conf < 0:
            continue
        key = (int(f[2]), int(f[3]), int(f[4]))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append((top, top + h, conf, text, int(f[6]), int(f[8])))

    # Typical line height, for judging gaps and edges.
    heights = sorted(w[1] - w[0] for ws in groups.values() for w in ws if not set(w[3]) <= _STRAY)
    lh = heights[len(heights) // 2] if heights else 0

    lines: list[_Line] = []
    for key in order:
        ws = _trim_stray(groups[key], lh)
        if not ws:
            continue
        n = sum(len(w[3]) for w in ws)
        conf = sum(w[2] * len(w[3]) for w in ws) / max(n, 1)
        lines.append(_Line(min(w[0] for w in ws), max(w[1] for w in ws), [w[3] for w in ws], conf))
    if not lines:
        return "", []

    edge = max(2.0, 0.12 * lh)
    # Paragraph breaks come from the spacing of every line found, including
    # ones dropped below (they still take up room on screen).
    pitches = [b.top - a.top for a, b in zip(lines, lines[1:]) if b.top > a.top]
    pitch = sorted(pitches)[len(pitches) // 2] if pitches else 0.0

    out: list[str] = []
    confs: list[float | None] = []
    prev: _Line | None = None
    para = False
    for ln in lines:
        if prev is not None and pitch and ln.top - prev.top > 1.7 * pitch:
            para = True
        prev = ln
        if ln.conf < min_conf or ln.top <= edge or ln.bottom >= height - edge:
            continue  # unsure, or cut by the frame edge
        if para and out:
            out.append("")
            confs.append(None)
        para = False
        words = list(ln.words)
        # A capital I at the start of a sentence is often read as "|".
        if len(words) > 1 and words[0] == "|" and words[1][:1].isalpha():
            words[0] = "I"
        out.append(" ".join(words))
        confs.append(ln.conf)
    return "\n".join(out), confs
