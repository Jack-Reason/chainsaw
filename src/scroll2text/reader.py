"""Read text on a frame with PP-OCR (via RapidOCR, models ship inside the wheel)."""
from __future__ import annotations

import logging
import os

import cv2
import numpy as np

from .punct import TARGETS, measure

_ENGINE = None
_MAX_SIDE = int(os.environ.get("SCROLL2TEXT_MAX_SIDE", "2000"))


def _engine():
    global _ENGINE
    if _ENGINE is None:
        from rapidocr import RapidOCR
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        threads = int(os.environ.get("SCROLL2TEXT_OCR_THREADS", "1"))
        _ENGINE = RapidOCR(params={
            "Global.log_level": "error",
            "Global.max_side_len": _MAX_SIDE,
            "EngineConfig.onnxruntime.intra_op_num_threads": threads,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        })
    return _ENGINE


_REC = None


def _rec_model():
    """The recogniser as a bare ONNX session, for per-character positions."""
    global _REC
    if _REC is None:
        import onnxruntime as ort
        import rapidocr
        path = os.path.join(os.path.dirname(rapidocr.__file__), "models", "PP-OCRv6_rec_small.onnx")
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.environ.get("SCROLL2TEXT_OCR_THREADS", "1"))
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        chars = ["blank"] + sess.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
        _REC = (sess, chars)
    return _REC


ROTATIONS = {0: None, 90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}


def _rec_score(eng, img, boxes):
    """Mean recognition score of a few text boxes cut from img (axis-aligned crops)."""
    crops = []
    for b in boxes:
        x0, y0 = np.floor(b.min(0)).astype(int)
        x1, y1 = np.ceil(b.max(0)).astype(int)
        c = img[max(0, y0):y1, max(0, x0):x1]
        if c.size:
            crops.append(c)
    if not crops:
        return 0.0
    scores = []
    for c in crops:
        r = eng(c, use_det=False, use_cls=False, use_rec=True)
        if r.scores:
            scores.append(float(r.scores[0]))
    return float(np.mean(scores)) if scores else 0.0


def orientation(img: np.ndarray) -> int:
    """Clockwise rotation (0/90/180/270) that makes the text upright. Cheap: low-res detection."""
    eng = _engine()
    h, w = img.shape[:2]
    s = 1280 / max(h, w)
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    det = eng(small, use_det=True, use_cls=False, use_rec=False)
    if det.boxes is None or len(det.boxes) == 0:
        return 0
    horiz = vert = 0.0
    long_v = []
    for b in det.boxes:
        v1, v2 = b[1] - b[0], b[2] - b[1]
        e = v1 if np.linalg.norm(v1) >= np.linalg.norm(v2) else v2   # the box's long side
        L = float(np.linalg.norm(e))
        if abs(e[0]) >= abs(e[1]):
            horiz += L
        else:
            vert += L
            long_v.append((L, b))
    if vert <= 1.5 * horiz:
        return 0
    long_v.sort(key=lambda t: -t[0])
    boxes = [b for _, b in long_v[:10]]
    best, best_s = 90, -1.0
    for rot in (90, 270):
        r = cv2.rotate(small, ROTATIONS[rot])
        hh, ww = small.shape[:2]
        rb = []
        for b in boxes:
            x, y = b[:, 0], b[:, 1]
            if rot == 90:      # counter-clockwise: (x, y) -> (y, w-1-x)
                rb.append(np.stack([y, ww - 1 - x], 1))
            else:              # clockwise: (x, y) -> (h-1-y, x)
                rb.append(np.stack([hh - 1 - y, x], 1))
        sc = _rec_score(eng, r, rb)
        if sc > best_s:
            best, best_s = rot, sc
    return best


def read_frame(img: np.ndarray, rot: int | None = None) -> dict:
    """OCR one frame. Returns the rotation used and text segments in upright coordinates."""
    eng = _engine()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if rot is None:
        rot = orientation(img)
    up = cv2.rotate(img, ROTATIONS[rot]) if ROTATIONS[rot] is not None else img
    r = eng(up, use_det=True, use_cls=False, use_rec=True)
    segs = []
    if r.boxes is not None:
        for b, t, s in zip(r.boxes, r.txts, r.scores):
            seg = {"box": np.asarray(b, float).round(1).tolist(), "text": t, "score": round(float(s), 4)}
            if any(c in t for c in TARGETS):
                try:
                    sess, chars = _rec_model()
                    m = measure(sess, chars, up, b, t)
                except Exception:      # measurement is a refinement; never lose the reading
                    m = []
                if m:
                    seg["punct"] = [[i, c, {k: round(v, 3) for k, v in f.items()}] for i, c, f in m]
            segs.append(seg)
    return {"rot": rot, "size": [up.shape[1], up.shape[0]], "segs": segs}
