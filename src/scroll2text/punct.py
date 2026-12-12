"""Tell typographic punctuation apart: OCR models read ’ “ ” — as ' " - .

The recogniser locates each candidate character; its glyph is then measured in the
image: a dash's length, and a quote's slant (curly quotes lean, straight ones stand up).
The measurements are kept with the reading; layout decides once it knows the font.
"""
from __future__ import annotations

import cv2
import numpy as np

TARGETS = "'\"-"


def rectify(img: np.ndarray, box) -> np.ndarray:
    box = np.asarray(box, np.float32)
    w = int(round(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3]))))
    h = int(round(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2]))))
    if w < 4 or h < 4:
        return None
    M = cv2.getPerspectiveTransform(box, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)


def char_centres(session, chars, crop, text):
    """x centre (crop pixels) of each character of text, from the recogniser's CTC peaks."""
    h, w = crop.shape[:2]
    nw = max(48, int(np.ceil(48 * w / h)))
    x = cv2.resize(crop, (nw, 48)).astype(np.float32).transpose(2, 0, 1) / 255.0
    x = (x - 0.5) / 0.5
    p = session.run(None, {"x": x[None]})[0][0]
    T = p.shape[0]
    am = p.argmax(1)
    out, prev = [], 0
    for k, a in enumerate(am):
        if a != prev and a != 0:
            out.append((chars[a], (k + 0.5) * w / T))
        prev = a
    dec = "".join(c for c, _ in out)
    if dec.replace(" ", "") != text.replace(" ", ""):
        return None
    it = iter(out)
    pos = []
    for c in text:
        if c == " ":
            pos.append(None)
            continue
        while True:
            cc, xx = next(it)
            if cc != " ":
                break
        pos.append(xx)
    return pos


def _binarize(gray):
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # text is the minority colour
    if (b > 0).mean() > 0.5:
        b = 255 - b
    return b


def measure(session, chars, img, seg_box, text):
    """Return [(index, char, features)] for the ambiguous punctuation in one text segment."""
    idx = [i for i, c in enumerate(text) if c in TARGETS]
    if not idx:
        return []
    crop = rectify(img, seg_box)
    if crop is None:
        return []
    pos = char_centres(session, chars, crop, text)
    if pos is None:
        return []
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    b = _binarize(gray)
    h, w = b.shape
    n, lab, stats, cent = cv2.connectedComponentsWithStats(b, connectivity=8)
    xs = [p for p in pos if p is not None]
    nch = len(text)
    adv = (xs[-1] - xs[0]) / max(1, nch - 1) if len(xs) > 1 else h * 0.5   # mean advance
    # text body: rows covered by letter components
    out = []
    fg = b > 0
    for i in idx:
        x = pos[i]
        if x is None:
            continue
        c = text[i]
        xa, xb = int(round(x - 0.5 * adv)), int(round(x + 0.5 * adv))
        xa, xb = max(0, xa), min(w, xb)
        if xb - xa < 2:
            continue
        if c == "-":
            # the dash's row: the most filled row in the middle band of the cell
            band = fg[int(0.3 * h):int(0.8 * h), xa:xb]
            if band.size == 0:
                continue
            cnt = band.sum(1)
            r = int(np.argmax(cnt))
            row = fg[int(0.3 * h) + r]
            # run through the centre of the cell, measured across the cell window only
            fill = float(row[xa:xb].mean())
            # how far the run extends beyond the cell on each side
            k = int(round(x))
            if not row[min(max(k, 0), w - 1)]:
                hits = np.nonzero(row[xa:xb])[0]
                if len(hits) == 0:
                    continue
                k = xa + int(hits[len(hits) // 2])
            l = k
            while l > 0 and row[l - 1]:
                l -= 1
            rr = k
            while rr < w - 1 and row[rr + 1]:
                rr += 1
            out.append((i, c, {"fill": fill, "run": float((rr - l + 1) / adv)}))
            continue
        best, bd = None, None
        for k in range(1, n):
            cx, cy = cent[k]
            x0, y0, ww, hh, area = stats[k]
            if area < 3 or y0 == 0 or y0 + hh >= h or hh > 0.45 * h:
                continue
            if not (0.1 * h < cy < 0.65 * h):
                continue
            d = abs(cx - x)
            if d < 0.6 * adv and (bd is None or d < bd):
                best, bd = k, d
        if best is None:
            continue
        x0, y0, ww, hh, area = stats[best]
        m = lab[y0:y0 + hh, x0:x0 + ww] == best
        ys, xs_ = np.nonzero(m)
        if len(ys) < 4 or ys.std() == 0:
            continue
        f = {"w": float(ww / adv), "h": float(hh / h),
             "slant": float(np.cov(xs_, ys)[0, 1] / ys.var()),
             "mass": float((ys.mean() - ys.min()) / max(1, ys.max() - ys.min()))}
        out.append((i, c, f))
    return out
