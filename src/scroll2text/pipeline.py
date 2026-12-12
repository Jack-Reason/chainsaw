"""Glue: analyse the video, pick frames, read them in parallel."""
from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .analyze import analyze, select_frames
from .video import frames

log = logging.getLogger("scroll2text")


def _init_worker():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from . import reader
    reader._engine()


def _read(args):
    idx, img, rot = args
    from . import reader
    t = time.time()
    res = reader.read_frame(img, rot)
    res["frame"] = idx
    res["secs"] = round(time.time() - t, 2)
    return res


def read_video(path: str, workers: int | None = None, cache: str | None = None) -> dict:
    if cache and os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)
    t0 = time.time()
    st = analyze(path)
    t1 = time.time()
    picks = select_frames(st)
    log.info("analysed %d frames in %.1fs; reading %d", len(st.sharp), t1 - t0, len(picks))
    want = set(picks)
    workers = workers or max(1, (os.cpu_count() or 2))
    results = []
    with ProcessPoolExecutor(workers, initializer=_init_worker) as ex:
        futs = []
        for i, img in frames(path, gray=False):
            if i in want:
                futs.append(ex.submit(_read, (i, img, None)))
            if i >= max(picks):
                break
        for f in futs:
            results.append(f.result())
    results.sort(key=lambda r: r["frame"])
    out = {"fps": st.fps, "n": len(st.sharp), "scale": st.scale,
           "sharp": np.round(st.sharp, 2).tolist(), "dx": np.round(st.dx, 2).tolist(),
           "dy": np.round(st.dy, 2).tolist(), "resp": np.round(st.resp, 3).tolist(),
           "picks": picks, "reads": results,
           "timing": {"analyse": round(t1 - t0, 1), "read": round(time.time() - t1, 1)}}
    if cache:
        with open(cache, "w") as f:
            json.dump(out, f)
    return out
