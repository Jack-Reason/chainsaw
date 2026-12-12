"""Stitch the line lists read from many frames into one document, fusing repeated readings."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.process import cdist


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


# Punctuation the recogniser reads as plain ASCII; layout refines it from glyph shapes and
# marks the ones it could not measure with these placeholders, which abstain in the vote.
UNMEASURED = {"'": "\ue000", '"': "\ue001", "-": "\ue002"}
_FOLD = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-",
                       "\u2014": "-", "\ue000": "'", "\ue001": '"', "\ue002": "-"})
_PLAIN = str.maketrans({v: k for k, v in UNMEASURED.items()})
_PLACEHOLDERS = frozenset(UNMEASURED.values())


def fold(t: str) -> str:
    return t.translate(_FOLD)


def plain(t: str) -> str:
    """Placeholders back to the recogniser's reading."""
    return t.translate(_PLAIN)


def sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return fuzz.ratio(fold(a), fold(b)) / 100.0


@dataclass
class Reading:
    text: str
    weight: float
    frame: int
    join: str = "\n"       # how this line attaches to the next one ("" for a hard wrap)
    conf: float = 1.0      # recogniser confidence for this line (0..1)


@dataclass
class Pos:
    readings: list = field(default_factory=list)

    def best(self) -> Reading:
        rs = self.readings
        if len(rs) == 1:
            return rs[0]
        # weighted medoid: the reading closest to all others, favouring sharp frames
        best, bs = None, -1.0
        for r in rs:
            s = r.weight * (0.5 + sum(o.weight * sim(r.text, o.text) for o in rs if o is not r))
            if s > bs:
                best, bs = r, s
        # typographic punctuation: vote per character among readings of the same text
        f = fold(best.text)
        same = [r for r in rs if len(r.text) == len(best.text) and fold(r.text) == f]
        t = list(best.text)
        for i, c in enumerate(f):
            if c not in UNMEASURED:
                continue
            votes = {}
            for r in same:
                ch = r.text[i]
                if ch not in _PLACEHOLDERS:
                    votes[ch] = votes.get(ch, 0.0) + r.weight
            if votes:
                t[i] = max(votes, key=votes.get)
        return Reading("".join(t), best.weight, best.frame, best.join, best.conf)

    @property
    def text(self):
        return self.best().text

    @property
    def join(self):
        votes = {}
        for r in self.readings:
            votes[r.join] = votes.get(r.join, 0) + r.weight
        return max(votes, key=votes.get)


@dataclass
class Contig:
    pos: list
    first_frame: int


def _weight(t: str) -> float:
    """How much a line can prove or disprove an overlap: long lines count most."""
    n = len(t.replace(" ", ""))
    return float(np.clip((n - 4) / 30.0, 0.05, 1.0))


GAP = 0.6


def align(frag: list, contig: list):
    """Overlap alignment of fragment lines to contig lines.

    The two must overlap end to end (fragment and contig are windows onto one document), so
    lines inside the overlap that do not match count against it. A repeated passage that
    matches but sits among different lines is therefore rejected.

    Returns (score, pairs) where pairs are (i_frag, j_contig)."""
    n, m = len(frag), len(contig)
    if n == 0 or m == 0:
        return 0.0, []
    S = cdist([fold(t) for t in frag], [fold(t) for t in contig], scorer=fuzz.ratio, workers=1) / 100.0
    wf = np.array([_weight(t) for t in frag]); wc = np.array([_weight(t) for t in contig])
    W = np.minimum(wf[:, None], wc[None, :])
    V = W * np.clip((S - 0.72) / 0.13, -1.0, 1.0)
    D = np.zeros((n + 1, m + 1))
    P = np.zeros((n + 1, m + 1), np.int8)
    for i in range(1, n + 1):
        gi = GAP * wf[i - 1]
        for j in range(1, m + 1):
            d = D[i - 1, j - 1] + V[i - 1, j - 1]
            u = D[i - 1, j] - gi
            l = D[i, j - 1] - GAP * wc[j - 1]
            if d >= u and d >= l:
                D[i, j] = d; P[i, j] = 1
            elif u >= l:
                D[i, j] = u; P[i, j] = 2
            else:
                D[i, j] = l; P[i, j] = 3
    # end on the last fragment line or the last contig line
    ib = int(np.argmax(D[n, 1:])) + 1
    jb = int(np.argmax(D[1:, m])) + 1
    if D[n, ib] >= D[jb, m]:
        i, j = n, ib
    else:
        i, j = jb, m
    score = float(D[i, j])
    pairs = []
    while i > 0 and j > 0:
        if P[i, j] == 1:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif P[i, j] == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    # leading/trailing mismatched pairs carry no information
    while pairs and V[pairs[0]] <= 0:
        pairs.pop(0)
    while pairs and V[pairs[-1]] <= 0:
        pairs.pop()
    good = sum(1 for p in pairs if S[p] >= 0.85 and W[p] > 0.3)
    if good < 2:
        score = min(score, 0.99)
    return score, pairs


class Assembler:
    def __init__(self, min_evidence: float = 2.0):
        self.contigs: list[Contig] = []
        self.min_ev = min_evidence

    def _texts(self, c: Contig):
        return [p.text for p in c.pos]

    def add(self, lines: list, weight, frame: int, joins=None, confs=None):
        """lines: texts of the main column, top to bottom; weight: one per frame or per line."""
        lines = [norm(t) for t in lines]
        ws = list(weight) if isinstance(weight, (list, tuple, np.ndarray)) else [weight] * len(lines)
        keep = [k for k, t in enumerate(lines) if t]
        lines = [lines[k] for k in keep]
        ws = [ws[k] for k in keep]
        cf = [confs[k] for k in keep] if confs else [1.0] * len(lines)
        joins = [joins[k] for k in keep] if joins else ["\n"] * len(lines)
        if not lines:
            return
        hits = []
        for ci, c in enumerate(self.contigs):
            ev, pairs = align(lines, self._texts(c))
            if ev >= self.min_ev and pairs:
                hits.append((ev, ci, pairs))
        if not hits:
            self.contigs.append(Contig([Pos([Reading(t, w, frame, jn, c)]) for t, w, jn, c in zip(lines, ws, joins, cf)], frame))
            return
        hits.sort(key=lambda h: -h[0])
        ev, ci, pairs = hits[0]
        c = self.contigs[ci]
        self._integrate(c, lines, joins, ws, frame, pairs, cf)
        # does the fragment also bridge to other contigs? merge them through the updated contig
        others = [h[1] for h in hits[1:]]
        for oi in sorted(others, reverse=True):
            o = self.contigs[oi]
            ev2, p2 = align(self._texts(o), self._texts(c))
            if ev2 >= self.min_ev and p2:
                self._merge(c, o, p2)
                self.contigs.pop(oi)

    def _integrate(self, c: Contig, lines, joins, ws, frame, pairs, cf):
        new = [Pos([Reading(t, w, frame, jn, c_)]) for t, w, jn, c_ in zip(lines, ws, joins, cf)]
        self._merge_pos(c, new, pairs)

    def _merge(self, c: Contig, o: Contig, pairs):
        """Merge contig o into c given alignment pairs (o index, c index)."""
        self._merge_pos(c, o.pos, pairs)
        c.first_frame = min(c.first_frame, o.first_frame)

    @staticmethod
    def _merge_pos(c: Contig, new: list, pairs):
        out = []
        cpos = c.pos
        (fi0, cj0) = pairs[0]
        # lines of the fragment before its first match: go before the matched contig line
        # (only those not already covered by contig lines before it)
        pre_c = cpos[:cj0]
        pre_f = new[:fi0]
        k0 = min(len(pre_f), len(pre_c))
        if len(pre_f) > len(pre_c):
            out.extend(pre_f[:len(pre_f) - len(pre_c)])
        out.extend(pre_c)
        for a, b in zip(pre_c[len(pre_c) - k0:], pre_f[len(pre_f) - k0:]):
            if sim(a.text, b.readings[0].text) >= 0.5:
                a.readings.extend(b.readings)
        for k, (fi, cj) in enumerate(pairs):
            p = cpos[cj]
            p.readings.extend(new[fi].readings)
            out.append(p)
            if k + 1 < len(pairs):
                fn, cn = pairs[k + 1]
                mid_c = cpos[cj + 1:cn]
                mid_f = new[fi + 1:fn]
                if len(mid_c) == len(mid_f):
                    for a, b in zip(mid_c, mid_f):
                        a.readings.extend(b.readings)
                    out.extend(mid_c)
                elif not mid_c:
                    out.extend(mid_f)
                elif not mid_f:
                    out.extend(mid_c)
                else:
                    # different counts: keep the contig's lines; fragment lines that resemble
                    # none of them are inserted at their relative place
                    merged = [(k / len(mid_c), a) for k, a in enumerate(mid_c)]
                    for k, b in enumerate(mid_f):
                        bt = b.readings[0].text
                        best = max(mid_c, key=lambda a: sim(bt, a.text))
                        if sim(bt, best.text) >= 0.6:
                            best.readings.extend(b.readings)
                        else:
                            merged.append(((k + 0.5) / len(mid_f), b))
                    merged.sort(key=lambda t: t[0])
                    out.extend(p for _, p in merged)
        fl, cl = pairs[-1]
        post_c = cpos[cl + 1:]
        post_f = new[fl + 1:]
        out.extend(post_c)
        for a, b in zip(post_c, post_f):
            if sim(a.text, b.readings[0].text) >= 0.5:
                a.readings.extend(b.readings)
        if len(post_f) > len(post_c):
            out.extend(post_f[len(post_c):])
        c.pos = out

    @staticmethod
    def _prune(c: Contig):
        """Drop positions that most frames covering them did not see: stray lines left by
        a frame that aligned slightly differently from the rest."""
        span = {}
        for k, p in enumerate(c.pos):
            for r in p.readings:
                a, b = span.get(r.frame, (k, k))
                span[r.frame] = (min(a, k), max(b, k))
        keep = []
        for k, p in enumerate(c.pos):
            seen = {r.frame for r in p.readings}
            cover = sum(1 for f, (a, b) in span.items() if a < k < b)
            if cover >= 3 and len(seen) < 0.35 * cover:
                continue
            keep.append(p)
        c.pos = keep

    def text_lines(self):
        def start(c):
            fr = [min(r.frame for r in p.readings) for p in c.pos[:3]]
            return float(np.median(fr))
        for c in self.contigs:
            self._prune(c)
        cs = sorted(self.contigs, key=start)
        out = []
        for c in cs:
            out.append([Reading(plain(b.text), 1.0, b.frame, p.join, max(r.conf for r in p.readings))
                        for p in c.pos for b in [p.best()]])
        return out


_HYPH = re.compile(r"[A-Za-z]-$")
_BULLET = re.compile(r"^\s*[\u2022\u25cf\u25e6\u2023\u2043\u00b7]\s+")
# headings that open a document's back matter: what follows is apparatus, not the text
BACKMATTER = re.compile(r"^(notes|references|footnotes|citations|sources|bibliography|works cited|"
                        r"further reading|external links|notes and references)$", re.I)


def split_noise(blocks: list, prose: bool, min_conf: float = 0.3):
    """Separate the document from leftovers: lines nobody could read with confidence,
    and (in prose) the back matter after a heading such as "References"."""
    keep, noise = [], []
    for b in blocks:
        kb = [r for r in b if r.conf >= min_conf]
        noise.extend(r.text for r in b if r.conf < min_conf)
        if kb:
            keep.append(kb)
    if prose:
        total = sum(len(b) for b in keep)
        seen = 0
        for bi, b in enumerate(keep):
            for li, r in enumerate(b):
                if seen >= 0.5 * total and BACKMATTER.match(r.text.strip()):
                    noise.extend(x.text for x in b[li:])
                    for bb in keep[bi + 1:]:
                        noise.extend(x.text for x in bb)
                    keep = keep[:bi] + ([b[:li]] if li else [])
                    return keep, noise
                seen += 1
    return keep, noise


def render(blocks: list, prose: bool) -> str:
    """Assembled blocks to text. In prose, a line broken after a hyphen ("west-" /
    "southwest") is one word: the browser broke it at the hyphen; list bullets go."""
    out = []
    for b in blocks:
        parts = []
        for k, r in enumerate(b):
            j = r.join
            t = _BULLET.sub("", r.text) if prose else r.text
            nxt = b[k + 1].text if k + 1 < len(b) else ""
            if prose and j == "\n" and _HYPH.search(t) and nxt[:1].islower():
                j = ""
            parts.append(t + j)
        out.append("".join(parts).rstrip())
    return "\n".join(out) + "\n"
