"""Glue: analyse the video, pick frames, read them in parallel."""
from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .analyze import ANALYSIS_WIDTH, analyze, change_events, frame_quality, select_frames
from .video import frames_at, probe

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


def read_quality(res: dict) -> float:
    """Character-weighted recognition score of a frame's longer segments."""
    w = s = 0.0
    for g in res["segs"]:
        n = len(g["text"])
        if n >= 5:
            w += n
            s += n * g["score"]
    return s / w if w else 0.0


def alternates(st, picks: list, bad: list, near_frac: float = 0.12) -> dict:
    """For each poorly read pick, the best unread frame showing nearly the same view."""
    n = len(st.sharp)
    q = frame_quality(st)
    pos = np.cumsum(np.c_[st.dx / st.w, st.dy / st.h], axis=0)
    view = np.cumsum(change_events(st))
    dnear = near_frac
    taken = set(picks)
    out = {}
    for p in bad:
        lo, hi = max(0, p - int(2 * st.fps)), min(n, p + int(2 * st.fps) + 1)
        js = np.arange(lo, hi)
        js = js[(view[js] == view[p]) & (np.hypot(*(pos[js] - pos[p]).T) <= dnear)]
        js = np.array([j for j in js if j not in taken], int)
        if len(js) == 0:
            continue
        j = int(js[np.argmax(q[js])])
        out[p] = j
        taken.add(j)
    return out


def _read_many(path, idxs, workers):
    results = []
    with ProcessPoolExecutor(workers, initializer=_init_worker) as ex:
        futs = [ex.submit(_read, (i, img, None)) for i, img in frames_at(path, idxs)]
        for f in futs:
            results.append(f.result())
    return results


def read_video(path: str, workers: int | None = None, cache: str | None = None,
               budget: float = 3.5, min_quality: float = 0.965) -> dict:
    """Analyse, pick frames, read them; re-read poorly read frames from neighbours while
    the time spent stays under `budget` times the clip length."""
    if cache and os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)
    t0 = time.time()
    dur = probe(path).duration or 60.0
    st = analyze(path)
    t1 = time.time()
    picks = select_frames(st)
    log.info("analysed %d frames in %.1fs; reading %d", len(st.sharp), t1 - t0, len(picks))
    workers = workers or max(1, (os.cpu_count() or 2))
    results = _read_many(path, picks, workers)
    t2 = time.time()
    retries = {}
    per = (t2 - t1) / max(1, len(picks))

    def room():
        left = budget * dur - (time.time() - t0)
        return int(left / max(per, 0.05))

    # 1. frames that read poorly (motion blur, focus hunting): read a steadier neighbour
    for rnd in range(2):
        bad = [r["frame"] for r in results if r["frame"] not in retries.values()
               and r["frame"] not in retries and read_quality(r) < min_quality and r["segs"]]
        alt = alternates(st, [r["frame"] for r in results], bad) if bad else {}
        cap = room()
        if cap <= 0 or not alt:
            break
        alt = dict(sorted(alt.items())[:cap])
        log.info("re-reading %d poorly read frames", len(alt))
        results += _read_many(path, list(alt.values()), workers)
        retries.update(alt)
    # 2. time to spare: a second look at every view, so that each line is read at least
    #    twice more and single-frame misreadings are outvoted
    cap = room()
    if cap > 0:
        done = [r["frame"] for r in results]
        alt = alternates(st, done, [p for p in picks if p not in retries], near_frac=0.25)
        alt = dict(sorted(alt.items(), key=lambda kv: -frame_quality(st)[kv[1]])[:cap])
        if alt:
            log.info("extra reads: %d", len(alt))
            results += _read_many(path, list(alt.values()), workers)
            retries.update({-1 - k: v for k, v in alt.items()})
    results.sort(key=lambda r: r["frame"])
    for r in results:
        r["quality"] = round(read_quality(r), 4)
    out = {"fps": st.fps, "n": len(st.sharp), "scale": st.scale,
           "sharp": np.round(st.sharp, 2).tolist(), "dx": np.round(st.dx, 2).tolist(),
           "dy": np.round(st.dy, 2).tolist(), "resp": np.round(st.resp, 3).tolist(),
           "picks": picks, "retries": {str(k): v for k, v in retries.items()}, "reads": results,
           "timing": {"analyse": round(t1 - t0, 1), "read": round(t2 - t1, 1),
                      "reread": round(time.time() - t2, 1), "total": round(time.time() - t0, 1)}}
    if cache:
        with open(cache, "w") as f:
            json.dump(out, f)
    return out
