"""Video decoding through ffmpeg pipes (fast, handles iPhone HEVC/H.264 and rotation tags)."""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int
    duration: float


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found on PATH; install it (apt install ffmpeg / brew install ffmpeg)")
    return exe


def probe(path: str) -> VideoInfo:
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError("ffprobe not found on PATH; install ffmpeg")
    out = subprocess.run([exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,avg_frame_rate,nb_frames,duration:stream_side_data=rotation",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    rot = 0
    for sd in s.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if rot % 180:
        w, h = h, w  # ffmpeg autorotates on decode
    num, den = (s.get("avg_frame_rate") or "30/1").split("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 30.0
    dur = float(s.get("duration") or 0)
    n = int(s.get("nb_frames") or round(dur * fps))
    return VideoInfo(w, h, fps, n, dur)


def frames(path: str, width: int | None = None, height: int | None = None, gray: bool = True):
    """Yield (index, frame) for every frame, optionally scaled to width x height."""
    info = probe(path)
    W, H = width or info.width, height or info.height
    vf = []
    if (W, H) != (info.width, info.height):
        vf.append(f"scale={W}:{H}:flags=area")
    vf.append("format=gray" if gray else "format=bgr24")
    ch = 1 if gray else 3
    cmd = [_ffmpeg(), "-v", "error", "-nostdin", "-threads", "0", "-i", path, "-vf", ",".join(vf),
           "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * ch * 2)
    n = W * H * ch
    i = 0
    try:
        while True:
            b = p.stdout.read(n)
            if len(b) < n:
                break
            a = np.frombuffer(b, np.uint8)
            yield i, (a.reshape(H, W) if gray else a.reshape(H, W, 3))
            i += 1
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def frames_at(path: str, indices, gray: bool = False):
    """Yield (index, frame) at full resolution for the given frame indices only."""
    want = sorted(set(int(i) for i in indices))
    if not want:
        return
    info = probe(path)
    W, H = info.width, info.height
    expr = "+".join(f"eq(n\\,{i})" for i in want)
    vf = f"select='{expr}'," + ("format=gray" if gray else "format=bgr24")
    ch = 1 if gray else 3
    cmd = [_ffmpeg(), "-v", "error", "-nostdin", "-threads", "0", "-i", path, "-vf", vf,
           "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * ch * 2)
    n = W * H * ch
    try:
        for i in want:
            b = p.stdout.read(n)
            if len(b) < n:
                break
            a = np.frombuffer(b, np.uint8)
            yield i, (a.reshape(H, W) if gray else a.reshape(H, W, 3))
    finally:
        p.stdout.close()
        p.kill()
        p.wait()
