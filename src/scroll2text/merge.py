"""Stitch per-frame transcriptions into one document.

Consecutive keyframes overlap, so the start of each new transcription repeats
the end of what we already have. Model output for the same line can differ
slightly between frames, so the overlap is found with a fuzzy local alignment
(Smith-Waterman over lines, scoring line pairs by string similarity) rather
than exact matching.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

log = logging.getLogger(__name__)

_WS = re.compile(r"\s+")
_DIGITS = re.compile(r"\d+")


def _norm(line: str) -> str:
    return _WS.sub(" ", line).strip().lower()


@dataclass
class MergeOptions:
    tail_window: int = 200  # how many trailing lines of the document to align against
    weak: float = 65.0  # line similarity (0-100) below which lines count as different
    confident: float = 85.0  # similarity at which a matched line counts as evidence of overlap
    max_dangling: int = 2  # trailing unmatched lines we may treat as partial junk
    gap_marker: str | None = "[…]"  # inserted where no overlap was found; None = nothing


@dataclass
class _Alignment:
    score: float
    pairs: list[tuple[int, int]]  # (tail index, new index), increasing


def _line_score(a: str, b: str, opts: MergeOptions) -> float:
    if not a and not b:
        return 0.2  # blank lines agree, but say little
    if not a or not b:
        return -1.0
    sim = fuzz.ratio(a, b)
    if sim < opts.weak:
        return -1.0
    # Steep curve: an exact match is worth far more than a near-match, so that
    # similar-looking lines ("item 1" / "item 10") don't out-vote the true
    # overlap, while OCR noise of a character or two still scores positive.
    score = 3.0 * ((sim - opts.weak) / (100.0 - opts.weak)) ** 10
    # Numbers rarely get misread by modern VLMs but often distinguish otherwise
    # identical lines (list items, line numbers, table rows).
    if sim < 100 and _DIGITS.findall(a) != _DIGITS.findall(b):
        score *= 0.3
    # Short lines ("}", "1.", "OK") match by accident; trust them less.
    if min(len(a), len(b)) < 6:
        score *= 0.4
    return max(score, 0.25)


def align(tail: list[str], new: list[str], opts: MergeOptions) -> _Alignment | None:
    """Best local alignment of ``tail`` (end of document) against ``new``."""
    a = [_norm(x) for x in tail]
    b = [_norm(x) for x in new]
    n, m = len(a), len(b)
    if not n or not m:
        return None
    gap = -0.6
    H = [[0.0] * (m + 1) for _ in range(n + 1)]
    T = [[0] * (m + 1) for _ in range(n + 1)]  # 0 stop, 1 diag, 2 up, 3 left
    best, bi, bj = 0.0, 0, 0
    for i in range(1, n + 1):
        Hi, Hp, Ti = H[i], H[i - 1], T[i]
        for j in range(1, m + 1):
            d = Hp[j - 1] + _line_score(a[i - 1], b[j - 1], opts)
            u = Hp[j] + gap
            left = Hi[j - 1] + gap
            v, t = 0.0, 0
            if d > v:
                v, t = d, 1
            if u > v:
                v, t = u, 2
            if left > v:
                v, t = left, 3
            Hi[j], Ti[j] = v, t
            # ">=" prefers later positions in the document on ties.
            if v >= best and v > 0:
                best, bi, bj = v, i, j
    if best <= 0:
        return None
    pairs: list[tuple[int, int]] = []
    i, j = bi, bj
    while i > 0 and j > 0 and T[i][j] != 0:
        t = T[i][j]
        if t == 1:
            if _line_score(a[i - 1], b[j - 1], opts) > 0:
                pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif t == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    if not pairs or not _convincing(pairs, a, b, opts):
        return None
    return _Alignment(best, pairs)


def _convincing(pairs: list[tuple[int, int]], a: list[str], b: list[str], opts: MergeOptions) -> bool:
    """Is this alignment real evidence of overlap, rather than a coincidence?"""
    good = [(i, j) for i, j in pairs if len(a[i]) >= 6 and fuzz.ratio(a[i], b[j]) >= opts.confident]
    if len(good) >= 2:
        return True
    # A single line only counts if it is long and (nearly) identical, or if the
    # new frame has hardly any lines at all.
    return any(len(a[i]) >= 15 and fuzz.ratio(a[i], b[j]) >= 97 for i, j in good) or (
        len(good) == 1 and len(b) <= 2
    )


@dataclass
class Document:
    opts: MergeOptions = field(default_factory=MergeOptions)
    lines: list[str] = field(default_factory=list)
    gaps: int = 0

    def add(self, text: str) -> int:
        """Merge one frame's transcription. Returns the number of lines appended."""
        new = text.splitlines()
        # Trim blank lines at the edges: they carry no alignment signal.
        while new and not new[0].strip():
            new.pop(0)
        while new and not new[-1].strip():
            new.pop()
        if not new:
            return 0
        if not self.lines:
            self.lines = list(new)
            return len(new)

        start = max(0, len(self.lines) - self.opts.tail_window)
        tail = self.lines[start:]
        al = align(tail, new, self.opts)
        if al is None:
            self.gaps += 1
            log.warning("no overlap with previous frame; text may be missing here")
            if self.opts.gap_marker is not None:
                self.lines += ["", self.opts.gap_marker, ""]
            self.lines += new
            return len(new)

        # Where the same line was read twice, keep the longer reading: the
        # earlier one may have been clipped at the frame edge.
        for ti, nj in al.pairs:
            old = self.lines[start + ti]
            if len(new[nj].strip()) > len(old.strip()):
                self.lines[start + ti] = new[nj]

        last_t, last_n = al.pairs[-1]
        rest = new[last_n + 1 :]
        dangling = len(tail) - 1 - last_t
        if not rest:
            return 0  # nothing new (no movement, or scrolled back up)
        if dangling > 0:
            if dangling <= self.opts.max_dangling:
                # A line or two after the overlap that the new frame doesn't
                # have: almost always a half-visible line misread last time.
                del self.lines[start + last_t + 1 :]
            else:
                log.info("frame diverges %d lines before the end; appending after", dangling)
        self.lines += rest
        return len(rest)

    def text(self) -> str:
        out = "\n".join(self.lines).strip("\n")
        return re.sub(r"\n{3,}", "\n\n", out) + "\n" if out else ""
