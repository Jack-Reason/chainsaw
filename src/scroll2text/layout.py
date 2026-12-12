"""Turn OCR segments of one frame into ordered text lines of the main column (+ the rest)."""
from __future__ import annotations

from dataclasses import dataclass, field

import re

import numpy as np


@dataclass
class Seg:
    box: np.ndarray   # 4x2, upright frame coords (tl, tr, br, bl)
    text: str
    score: float
    punct: list = field(default_factory=list)

    @property
    def x0(self): return float(min(self.box[0, 0], self.box[3, 0]))
    @property
    def x1(self): return float(max(self.box[1, 0], self.box[2, 0]))
    @property
    def cy(self): return float(self.box[:, 1].mean())
    @property
    def cx(self): return float(self.box[:, 0].mean())
    @property
    def h(self):
        return float((np.linalg.norm(self.box[3] - self.box[0]) + np.linalg.norm(self.box[2] - self.box[1])) / 2)
    tilt: float | None = None   # slope to extend along, when the segment's own is unreliable

    @property
    def slope(self):
        d = (self.box[1] - self.box[0]) + (self.box[2] - self.box[3])
        return float(d[1] / d[0]) if abs(d[0]) > 1e-6 else 0.0

    def y_at(self, x):
        k = self.slope if self.tilt is None else self.tilt
        return self.cy + k * (x - self.cx)


@dataclass
class Line:
    segs: list
    main: list = field(default_factory=list)    # segments in the main column
    other: list = field(default_factory=list)   # the rest (side panels, floats)
    join: str = "\n"                             # what joins this line to the next one

    @property
    def x0(self): return self.segs[0].x0
    @property
    def h(self): return float(np.median([s.h for s in self.segs]))
    @property
    def cy(self): return float(np.mean([s.cy for s in self.segs]))

    def text(self, segs=None):
        segs = self.main if segs is None else segs
        return " ".join(s.text.strip() for s in segs if s.text.strip())


def to_segs(read: dict) -> list:
    out = []
    for s in read["segs"]:
        t = s["text"].strip()
        if t:
            seg = Seg(np.asarray(s["box"], float), s["text"], float(s["score"]), s.get("punct", []))
            out.append(seg)
    return out


def group_lines(segs: list) -> list:
    """Group segments lying on the same visual text line (allowing for tilt).

    A short segment's own slope is unreliable, so lines are extended along the slope of
    the long segments (the page's tilt)."""
    segs = sorted(segs, key=lambda s: s.x0)
    longs = [s for s in segs if s.x1 - s.x0 > 12 * s.h]
    if longs:
        tilt = float(np.median([s.slope for s in longs]))
        for s in segs:
            if s.x1 - s.x0 <= 12 * s.h:
                s.tilt = tilt
    lines: list[list] = []
    for s in segs:
        best, bd = None, None
        for ln in lines:
            last = ln[-1]
            if s.x0 < last.x1 - 0.5 * last.h:   # overlapping horizontally: not the same line
                continue
            d = abs(last.y_at(s.cx) - s.cy)
            if d < 0.45 * min(last.h, s.h) and (bd is None or d < bd):
                best, bd = ln, d
        if best is None:
            lines.append([s])
        else:
            best.append(s)
    out = [Line(sorted(l, key=lambda s: s.x0)) for l in lines]
    return out


def _fit_margin(lines, min_chars=15):
    """Robust left-margin line x = a*y + b through the starts of the main column's lines."""
    pts = [(ln.segs[0].x0, ln.segs[0].cy, ln.h, len(ln.text(ln.segs))) for ln in lines]
    cand = [(x, y, h) for x, y, h, n in pts if n >= min_chars]
    if len(cand) < 3:
        cand = [(x, y, h) for x, y, h, n in pts]
    if not cand:
        return None
    xs = np.array([c[0] for c in cand]); ys = np.array([c[1] for c in cand]); hs = np.array([c[2] for c in cand])
    hmed = float(np.median(hs))
    best = None
    n = len(xs)
    rng = np.random.default_rng(0)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if len(pairs) > 400:
        pairs = [tuple(rng.choice(n, 2, replace=False)) for _ in range(400)]
    pairs += [(i, i) for i in range(n)]
    for i, j in pairs:
        if i == j:
            a = 0.0
        else:
            if abs(ys[j] - ys[i]) < 1e-3:
                continue
            a = (xs[j] - xs[i]) / (ys[j] - ys[i])
            if abs(a) > 0.15:
                continue
        b = xs[i] - a * ys[i]
        res = xs - (a * ys + b)
        inl = np.abs(res) < 0.6 * hmed
        # weight by text amount so the long prose lines decide
        sc = float(inl.sum())
        if best is None or sc > best[0]:
            best = (sc, a, b, inl)
    sc, a, b, inl = best
    if inl.sum() >= 3:
        A = np.vstack([ys[inl], np.ones(inl.sum())]).T
        a, b = np.linalg.lstsq(A, xs[inl], rcond=None)[0]
    return float(a), float(b), hmed


def layout(read: dict, fixed: set | None = None) -> tuple:
    """Return (lines, noise_segments): the frame's visual lines with main-column segments marked."""
    segs = to_segs(read)
    noise = [s for i, s in enumerate(segs) if fixed and i in fixed]
    segs = [s for i, s in enumerate(segs) if not (fixed and i in fixed)]
    lines = group_lines(segs)
    fit = _fit_margin(lines)
    if fit is None:
        return [], noise
    a, b, hmed = fit
    main_h = []
    for ln in lines:
        m = a * ln.cy + b
        tol = 0.8 * hmed
        start = None
        for k, s in enumerate(ln.segs):
            if s.x0 >= m - tol and s.x0 <= m + 6 * hmed:
                start = k
                break
        if start is None:
            ln.other = list(ln.segs)
            continue
        ln.main = ln.segs[start:]
        ln.other = ln.segs[:start]
        main_h.append(ln.main[0].h)
    # right edge of the column: where the long lines end
    hm = float(np.median(main_h)) if main_h else hmed
    for ln in lines:
        if not ln.main:
            continue
        keep = [ln.main[0]]
        for s in ln.main[1:]:
            gap = s.x0 - keep[-1].x1
            small = s.h < 0.86 * hm and ln.main[0].h >= 0.92 * hm
            if gap > 2.0 * hm and small:
                break
            keep.append(s)
        ln.other += ln.main[len(keep):]
        ln.main = keep
    lines.sort(key=lambda ln: ln.cy)
    _prune_main(lines, hm)
    mono = _is_mono([ln for ln in lines if ln.main])
    for ln in lines:
        for sg in ln.main:
            sg.text = fix_punct(sg.text, sg.punct, mono)
    for ln in lines:
        noise.extend(ln.other)
    _mark_wraps([ln for ln in lines if ln.main], a, b)
    return lines, noise


PAGER = re.compile(r"^[-\s]*(more|--more--|\(end\)|lines \d+-\d+.*)[-\s]*(\(\d+%\))?\s*$", re.I)
PROMPT = re.compile(r"\S+@[\w.-]+:[~/][^\s]*[$#]\s*(.*)$")


def _prune_main(lines, hm):
    """Drop main-column lines that are not body text: much smaller/larger type (window
    titles, menu bars), short isolated bits far above or below the text block (buttons,
    dock icons) and terminal furniture (pager prompts, shell prompts)."""
    ml = [ln for ln in lines if ln.main]
    for ln in ml:
        h = float(np.median([s.h for s in ln.main]))
        if h < 0.8 * hm or h > 2.2 * hm:
            ln.other += ln.main; ln.main = []
    ml = [ln for ln in lines if ln.main]
    cw = _mono_advance(ml)
    if cw:
        # monospace text: a line set in another (smaller) font is not part of it
        for ln in ml:
            t = ln.text()
            if len(t) >= 12 and (ln.main[-1].x1 - ln.main[0].x0) < 0.88 * cw * len(t):
                ln.other += ln.main; ln.main = []
    ml = [ln for ln in lines if ln.main]
    if len(ml) >= 4:
        pitch = float(np.median(np.diff([ln.cy for ln in ml])))
        runs, cur = [], [ml[0]]
        for a, b in zip(ml, ml[1:]):
            if b.cy - a.cy > 2.5 * pitch:
                runs.append(cur); cur = []
            cur.append(b)
        runs.append(cur)
        biggest = max(len(r) for r in runs)
        for r in runs:
            chars = sum(len(ln.text()) for ln in r)
            if len(r) < biggest and len(r) <= 2 and chars < 25:
                for ln in r:
                    ln.other += ln.main; ln.main = []
    ml = [ln for ln in lines if ln.main]
    if ml and PAGER.match(ml[-1].text()):
        ml[-1].other += ml[-1].main; ml[-1].main = []
    for ln in ml:
        for k, sg in enumerate(ln.main):
            m = PROMPT.search(sg.text)
            if m and not m.group(1):
                head = sg.text[:m.start()].rstrip()
                if head:
                    sg.text = head
                else:
                    ln.other.append(sg); ln.main = ln.main[:k] + ln.main[k + 1:]
                break


def _mono_advance(lines):
    """Character advance if the column is set in a monospaced font, else None."""
    cw = []
    for ln in lines:
        t = ln.text()
        if len(t) >= 40:
            cw.append((ln.main[-1].x1 - ln.main[0].x0) / len(t))
    if len(cw) >= 6 and float(np.std(cw) / np.mean(cw)) <= 0.04:
        return float(np.median(cw))
    return None


def _is_mono(lines) -> bool:
    return _mono_advance(lines) is not None


def fix_punct(text: str, punct: list, mono: bool) -> str:
    """Restore typographic dashes and quotes from glyph measurements (see punct.py)."""
    if not punct:
        return text
    t = list(text)
    for i, c, f in punct:
        if i >= len(t) or t[i] != c:
            continue
        if c == "-":
            run = f.get("run", 0)
            if mono:
                if run >= 1.0:
                    t[i] = "\u2014"
            elif run >= 1.6:
                t[i] = "\u2014"
            elif run >= 0.95:
                t[i] = "\u2013"
        elif f.get("slant", 0) < -0.09:
            before = text[i - 1] if i > 0 else " "
            after = text[i + 1] if i + 1 < len(text) else " "
            opening = before in " ([{" and after != " "
            if c == "'":
                t[i] = "\u2018" if opening else "\u2019"
            else:
                t[i] = "\u201c" if opening else "\u201d"
    return "".join(t)


def _mark_wraps(lines, a, b):
    """Monospace text (terminals, code): a row that fills the full width continues on the next row.

    Such a hard wrap can split a word, so the rows are joined without a space, unless the
    next row starts one cell in (the space went there) or this row stops one cell short.
    """
    rows = []
    for ln in lines:
        t = ln.text()
        x0, x1 = ln.main[0].x0, ln.main[-1].x1
        rows.append((len(t), x0, x1, ln.cy))
    long_rows = [(n, x0, x1, y) for n, x0, x1, y in rows if n >= 40]
    if len(long_rows) < 6:
        return
    cw = np.array([(x1 - x0) / n for n, x0, x1, _ in long_rows])
    if np.std(cw) / np.mean(cw) > 0.04:
        return          # proportional font: soft wraps at spaces, newline is fine
    cwm = float(np.median(cw))
    ys = np.array([y for *_, y in long_rows]); x1s = np.array([x1 for _, _, x1, _ in long_rows])
    # right edge: upper envelope of row ends
    best = None
    for i in range(len(ys)):
        for j in range(len(ys)):
            if i != j and abs(ys[j] - ys[i]) < 1e-3:
                continue
            ar = 0.0 if i == j else (x1s[j] - x1s[i]) / (ys[j] - ys[i])
            if abs(ar) > 0.15:
                continue
            br = x1s[i] - ar * ys[i]
            res = x1s - (ar * ys + br)
            if (res > 1.0 * cwm).any():
                continue
            k = int((np.abs(res) < 0.8 * cwm).sum())
            if best is None or k > best[0]:
                best = (k, ar, br)
    if best is None or best[0] < 2:
        return
    _, ar, br = best
    # terminal width in cells: the commonest length of the longest rows
    lens = [r[0] for r in rows]
    top = [n for n in lens if n >= 0.9 * max(lens)]
    W = max(set(top), key=top.count) if top else None
    if W is not None and top.count(W) < 3:
        W = None
    pitch = float(np.median(np.diff([r[3] for r in rows]))) if len(rows) > 2 else 2 * lines[0].h
    for k, ln in enumerate(lines[:-1]):
        n, x0, x1, y = rows[k]
        edge = ar * y + br
        short = (edge - x1) / cwm            # empty cells at the end of the row
        if W is not None and n in (W, W - 1) and short < 2.5:
            short = W - n                  # counting characters beats measuring pixels
        elif short > 1.6:
            continue
        nxt = rows[k + 1]
        if nxt[3] - y > 1.6 * pitch:
            continue                     # a gap: not a continuation
        start_off = (nxt[1] - (a * nxt[3] + b)) / cwm
        space = start_off > 0.6 or short > 0.6
        ln.join = " " if space else ""
