"""Video -> document: read frames (pipeline.py), lay out each frame (layout.py), stitch the
frames together (assemble.py), and separate the leftovers (noise)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from .analyze import FrameStats, frame_weights
from .assemble import Assembler, render, split_noise
from .fixed import find_fixed
from .layout import confidence, frame_is_mono, layout
from .pipeline import read_video

log = logging.getLogger("scroll2text")


@dataclass
class Result:
    text: str
    noise: str
    mono: bool
    frames_read: int
    timing: dict = field(default_factory=dict)


def assemble_reads(o: dict) -> Result:
    """Turn the frame readings of read_video() into the document and the noise."""
    st = FrameStats(np.array(o["sharp"]), np.array(o["dx"]), np.array(o["dy"]),
                    np.array(o["resp"]), o["scale"], o["fps"])
    reads = o["reads"]
    ws = frame_weights(st, [r["frame"] for r in reads])
    fixed = find_fixed(reads, ws)
    votes = [frame_is_mono(r) for r in reads if len(r["segs"]) >= 10]
    mono = bool(votes) and sum(votes) > len(votes) / 2
    asm = Assembler()
    noise_frames = []
    for r, w, fx in zip(reads, ws, fixed):
        if w < 0.3:                # far blurrier than its neighbours showing the same view
            continue
        lines, nz = layout(r, fx, mono)
        noise_frames.append([s.text for s in nz])
        main = [ln for ln in lines if ln.main]
        conf = [confidence(ln.score) for ln in main]
        asm.add([ln.text() for ln in main], [w * c for c in conf], r["frame"],
                joins=[ln.join for ln in main], confs=conf)
    keep, leftovers = split_noise(asm.text_lines(), prose=not mono)
    text = render(keep, prose=not mono)
    noise = _noise_text(noise_frames, leftovers)
    return Result(text, noise, mono, len(reads), o.get("timing", {}))


def _noise_text(frames: list, leftovers: list) -> str:
    """Everything that was on screen but is not the document, each distinct line once, in
    order of first appearance (status bars, sidebars, menus, captions, back matter...)."""
    from .assemble import norm, plain, sim
    seen: list[str] = []
    for t in [t for f in frames for t in f] + list(leftovers):
        t = plain(norm(t))
        if len(t) < 2 or any(sim(t, s) >= 0.85 for s in seen[-400:]):
            continue
        seen.append(t)
    return "\n".join(seen) + ("\n" if seen else "")


def convert(path: str, workers: int | None = None, budget: float = 3.5, cache: str | None = None) -> Result:
    o = read_video(path, workers=workers, cache=cache, budget=budget)
    return assemble_reads(o)
