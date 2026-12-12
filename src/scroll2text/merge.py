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
    # Short lines ("}", "1.", "OK", "You said:") match by accident; trust them less.
    if min(len(a), len(b)) < 6:
        score *= 0.2
    elif min(len(a), len(b)) < _LONG:
        score *= 0.5
    return max(score, 0.25)


def align(tail: list[str], new: list[str], opts: MergeOptions, adjacent: bool = False) -> _Alignment | None:
    """Best local alignment of ``tail`` (end of document) against ``new``.

    ``adjacent``: the frames are known to overlap (from tracking), so a single
    confident line at the end of the tail is enough evidence."""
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
    if not pairs:
        return None
    if not _convincing(pairs, a, b, opts):
        at_end = pairs[-1][0] >= n - 1 - opts.max_dangling
        if not (adjacent and at_end and any(
                len(a[i]) >= 6 and fuzz.ratio(a[i], b[j]) >= opts.confident for i, j in pairs)):
            return None
    return _Alignment(best, pairs)


_LONG = 12  # lines shorter than this ("You said:", "OK", "}") prove little


def _convincing(pairs: list[tuple[int, int]], a: list[str], b: list[str], opts: MergeOptions) -> bool:
    """Is this alignment real evidence of overlap, rather than a coincidence?

    Only long lines that occur once in the tail count: short or repeated
    lines (prompts, separators, "You said:") match all over the place.
    """
    counts: dict[str, int] = {}
    for x in a:
        counts[x] = counts.get(x, 0) + 1
    good = [(i, j) for i, j in pairs
            if len(a[i]) >= _LONG and counts[a[i]] == 1 and fuzz.ratio(a[i], b[j]) >= opts.confident]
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
    quality: list[float | None] = field(default_factory=list)  # per line, if the reader gives one
    breaks: list[int] = field(default_factory=list)  # where each block after a gap starts in ``lines``
    edges: list[list[str]] = field(default_factory=list)  # each frame's first and last lines
    middles: list[list[str]] = field(default_factory=list)  # and the rest

    # -- screen chrome --------------------------------------------------------

    _EDGE = 3  # lines at each end of a frame that may be chrome

    def _is_chrome(self, line: str) -> bool:
        """A line that turns up at the edge of most frames: a status bar, a
        title bar, a pager prompt. It belongs to the screen, not the text."""
        n = _norm(line)
        if not n or len(self.edges) < 3:
            return False
        hits = sum(any(fuzz.ratio(n, e) >= 85 for e in frame) for frame in self.edges)
        if hits < max(3, 0.5 * len(self.edges)):
            return False
        # Look-alike lines all through the text (a log) are content.
        inside = sum(any(fuzz.ratio(n, e) >= 85 for e in frame) for frame in self.middles)
        return inside <= 0.1 * len(self.middles)

    def _strip_chrome(self, lines: list[str], q: list) -> tuple[list[str], list]:
        lines, q = list(lines), list(q)
        for _ in range(self._EDGE):
            while lines and not lines[0].strip():
                lines.pop(0), q.pop(0)
            if lines and self._is_chrome(lines[0]):
                lines.pop(0), q.pop(0)
            while lines and not lines[-1].strip():
                lines.pop(), q.pop()
            if lines and self._is_chrome(lines[-1]):
                lines.pop(), q.pop()
        return lines, q

    def add(self, text: str, quality: list[float | None] | None = None, adjacent: bool = False) -> int:
        """Merge one frame's transcription. Returns the number of lines appended.

        ``quality`` optionally gives a confidence for each line of ``text``
        (as Tesseract does); where a line was read twice, the more confident
        reading wins. Without it, the longer reading wins. ``adjacent`` says
        the frame is known to overlap the previous one (see ``align``).
        """
        new = text.splitlines()
        q = list(quality) if quality is not None and len(quality) == len(new) else [None] * len(new)
        # Trim blank lines at the edges: they carry no alignment signal.
        while new and not new[0].strip():
            new.pop(0)
            q.pop(0)
        while new and not new[-1].strip():
            new.pop()
            q.pop()
        if not new:
            return 0
        body = [_norm(x) for x in new if x.strip()]
        if len(body) > 4 * self._EDGE:  # only frames with a middle tell chrome from text
            self.edges.append(body[: self._EDGE] + body[-self._EDGE :])
            self.middles.append(body[self._EDGE : -self._EDGE])
        new, q = self._strip_chrome(new, q)
        if not new:
            return 0
        if len(self.quality) != len(self.lines):
            self.quality = [None] * len(self.lines)
        if not self.lines:
            self.lines, self.quality = list(new), q
            return len(new)

        start = max(0, len(self.lines) - self.opts.tail_window)
        tail = self.lines[start:]
        al = align(tail, new, self.opts, adjacent)
        if al is None and start > 0:
            # After an interruption the camera may come back to text read
            # long ago: look for it in the whole document.
            start, tail = 0, self.lines
            al = align(tail, new, self.opts)
        if al is not None:
            last_t, last_n = al.pairs[-1]
            first_n = al.pairs[0][1]
            dangling = len(tail) - 1 - last_t
            # Text already read reappears as a whole screenful; a line or two
            # matching far back (a repeated heading) is coincidence.
            if dangling > self.opts.max_dangling and (last_n - first_n + 1) < 0.5 * len(new):
                log.info("only %d of %d lines match text far back; treating as new text",
                         len(al.pairs), len(new))
                al = None
        if al is None:
            self.gaps += 1
            log.warning("no overlap with previous frame; text may be missing here")
            if self.opts.gap_marker is not None:
                self.lines += ["", self.opts.gap_marker, ""]
                self.quality += [None, None, None]
            self.breaks.append(len(self.lines))
            self.lines += new
            self.quality += q
            return len(new)

        # Where the same line was read twice, keep the more confident
        # reading if the reader says, else the longer one: the earlier one may
        # have been clipped at the frame edge.
        for ti, nj in al.pairs:
            k = start + ti
            old, oq = self.lines[k], self.quality[k]
            if oq is not None and q[nj] is not None:
                better = q[nj] > oq
            else:
                better = len(new[nj].strip()) > len(old.strip())
            if better:
                self.lines[k], self.quality[k] = new[nj], q[nj]

        last_t, last_n = al.pairs[-1]
        rest = new[last_n + 1 :]
        dangling = len(tail) - 1 - last_t
        if not rest:
            return 0  # nothing new (no movement, or scrolled back up)
        if dangling > self.opts.max_dangling and dangling >= len(rest):
            # The frame lies inside text already read (the camera came back to
            # an earlier place); what doesn't match there is misreading, not
            # new text.
            log.info("frame matches text read %d lines before the end; nothing new", dangling)
            return 0
        if dangling > 0:
            if dangling <= self.opts.max_dangling:
                # A line or two after the overlap that the new frame doesn't
                # have: almost always a half-visible line misread last time.
                del self.lines[start + last_t + 1 :]
                del self.quality[start + last_t + 1 :]
            else:
                log.info("frame diverges %d lines before the end; appending after", dangling)
        self.lines += rest
        self.quality += q[last_n + 1 :]
        return len(rest)

    # -- blocks -----------------------------------------------------------

    def _blocks(self) -> list[tuple[list[str], list[float | None]]]:
        marker = 0 if self.opts.gap_marker is None else 3
        if len(self.quality) != len(self.lines):
            self.quality = [None] * len(self.lines)
        self.breaks = [b for b in self.breaks if b <= len(self.lines)]
        starts = [0] + self.breaks
        ends = [b - marker for b in self.breaks] + [len(self.lines)]
        return [(self.lines[a:b], self.quality[a:b]) for a, b in zip(starts, ends)]

    def _set_blocks(self, blocks: list[tuple[list[str], list[float | None]]]) -> None:
        self.lines, self.quality, self.breaks = [], [], []
        for i, (lines, q) in enumerate(blocks):
            if i:
                if self.opts.gap_marker is not None:
                    self.lines += ["", self.opts.gap_marker, ""]
                    self.quality += [None, None, None]
                self.breaks.append(len(self.lines))
            self.lines += lines
            self.quality += q
        self.gaps = len(self.breaks)

    def stitch(self) -> None:
        """Reorder blocks that were read out of order.

        A block that couldn't be placed when it was read (say a file's end,
        shown before the reader paged through it from the top) may turn out
        to continue where the text now ends: move it there. A block that the
        last one turns out to contain entirely is a repeat: drop it.
        """
        blocks = [self._strip_chrome(lines, q) for lines, q in self._blocks()]
        self._set_blocks([b for b in blocks if b[0]] or blocks[:1])
        changed = True
        while changed and self.breaks:
            changed = False
            blocks = self._blocks()
            last, lq = blocks[-1]
            for b, (lines, q) in enumerate(blocks[:-1]):
                if not any(x.strip() for x in lines):
                    continue
                al = align(last, lines, self.opts)
                if al is None:
                    continue
                first_t, first_n = al.pairs[0]
                last_t, last_n = al.pairs[-1]
                if first_n > self.opts.max_dangling:
                    continue
                if len(last) - 1 - last_t <= self.opts.max_dangling:
                    log.info("text read earlier continues the end; moving %d lines there", len(lines))
                    last = last[: last_t + 1] + lines[last_n + 1 :]
                    lq = lq[: last_t + 1] + q[last_n + 1 :]
                elif last_n < len(lines) - 1 - self.opts.max_dangling:
                    continue  # partial overlap in the middle: leave it alone
                else:
                    log.info("dropping %d lines read again later", len(lines))
                blocks = blocks[:b] + blocks[b + 1 : -1] + [(last, lq)]
                self._set_blocks(blocks)
                changed = True
                break
            if changed:
                continue
            # Neighbours whose junction overlaps after all (a frame that also
            # matched text far back was set apart): join them.
            for b in range(len(blocks) - 1):
                (x, xq), (y, yq) = blocks[b], blocks[b + 1]
                al = align(x, y, self.opts)
                if al is None:
                    continue
                last_t, last_n = al.pairs[-1]
                if al.pairs[0][1] <= self.opts.max_dangling and len(x) - 1 - last_t <= self.opts.max_dangling:
                    log.info("joining blocks that overlap after all")
                    joined = (x[: last_t + 1] + y[last_n + 1 :], xq[: last_t + 1] + yq[last_n + 1 :])
                    self._set_blocks(blocks[:b] + [joined] + blocks[b + 2 :])
                    changed = True
                    break

    def text(self) -> str:
        self.stitch()
        out = "\n".join(self.lines).strip("\n")
        return re.sub(r"\n{3,}", "\n\n", out) + "\n" if out else ""
