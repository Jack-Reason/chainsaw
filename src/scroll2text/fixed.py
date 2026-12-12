"""Find text that stays put on the screen while the content moves or changes.

Status bars, browser bars, window titles, side panels and docks do not scroll with the
text. Between two frames where the content has scrolled or been replaced, such text is
the part that is still in the same place. It is moved to the noise output.
"""
from __future__ import annotations

import numpy as np
from rapidfuzz import fuzz

from .layout import to_segs


def _chars(t):
    return len(t.replace(" ", ""))


def _match(A, B):
    """Unique near-identical text matches between two frames' segments."""
    out = []
    tb = [s.text for s in B]
    for i, a in enumerate(A):
        if _chars(a.text) < 4:
            continue
        cands = [j for j, t in enumerate(tb) if fuzz.ratio(a.text, t) >= 90 and 0.7 < B[j].h / a.h < 1.4]
        if len(cands) != 1:
            continue
        twins = [k for k, s in enumerate(A) if k != i and fuzz.ratio(s.text, a.text) >= 90]
        if twins:
            continue
        j = cands[0]
        d = np.array([B[j].cx - a.cx, B[j].cy - a.cy])
        out.append((i, j, d))
    return out


def find_fixed(reads: list, weights: list) -> list:
    """Return, for every read, the set of segment indices that are fixed on screen."""
    segs = [to_segs(r) for r in reads]
    flagged = [set() for _ in reads]
    vocab = []   # (text, x_rel, y_rel)
    good = [k for k, w in enumerate(weights) if w >= 0.6 and segs[k]]
    for a, b in zip(good, good[1:]):
        A, B = segs[a], segs[b]
        ms = _match(A, B)
        if not ms:
            continue
        h = float(np.median([s.h for s in A]))
        chars = np.array([_chars(A[i].text) for i, _, _ in ms], float)
        ds = np.array([d for _, _, d in ms])
        # cluster displacements
        left = np.ones(len(ms), bool)
        clusters = []
        while left.any():
            idx = np.where(left)[0]
            best = None
            for k in idx:
                near = idx[np.linalg.norm(ds[idx] - ds[k], axis=1) < 0.6 * h]
                w = chars[near].sum()
                if best is None or w > best[0]:
                    best = (w, near)
            w, near = best
            clusters.append((w, near, ds[near].mean(0)))
            left[near] = False
        clusters.sort(key=lambda c: -c[0])
        total = sum(_chars(s.text) for s in A)
        fixed_idx = []
        if len(clusters) >= 2:
            w1, n1, d1 = clusters[0]
            for w2, n2, d2 in clusters[1:]:
                if np.linalg.norm(d2 - d1) > 1.5 * h and w2 < 0.5 * w1 and np.linalg.norm(d2) < np.linalg.norm(d1):
                    fixed_idx.extend(n2)
        else:
            w1, n1, d1 = clusters[0]
            if np.linalg.norm(d1) < 0.6 * h and total - w1 > max(300, 1.5 * w1):
                fixed_idx.extend(n1)
        W, H = reads[a]["size"]
        # fixed text sits beside the content (bars above/below, panels left/right), never inside it
        fset = {ms[k][0] for k in fixed_idx}
        content = [s for i, s in enumerate(A) if i not in fset and _chars(s.text) >= 4]
        if content:
            cx0 = np.percentile([s.x0 for s in content], 5); cx1 = np.percentile([s.x1 for s in content], 95)
            cy0 = np.percentile([s.cy for s in content], 3); cy1 = np.percentile([s.cy for s in content], 97)
            fixed_idx = [k for k in fixed_idx
                         if not (cx0 < A[ms[k][0]].cx < cx1 and cy0 < A[ms[k][0]].cy < cy1)]
        for k in fixed_idx:
            i, j, _ = ms[k]
            flagged[a].add(i); flagged[b].add(j)
            s = A[i]
            vocab.append((s.text, s.cx / W, s.cy / H, reads[a]["rot"]))
    # spread to all frames: same text near the same place
    for r, S, fl in zip(reads, segs, flagged):
        W, H = r["size"]
        for i, s in enumerate(S):
            if i in fl:
                continue
            for t, x, y, rot in vocab:
                if rot == r["rot"] and abs(s.cx / W - x) < 0.06 and abs(s.cy / H - y) < 0.06 \
                        and fuzz.ratio(s.text, t) >= 85:
                    fl.add(i)
                    break
    return flagged
