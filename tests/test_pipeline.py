"""End-to-end tests on synthetic videos, with a fake vision model.

The fake model finds where the received frame sits on the known page (template
matching) and "reads" the lines fully visible there, optionally with OCR-like
typos. That exercises frame selection, the HTTP client and merging together.
"""

from __future__ import annotations

import base64
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import pytest

from scroll2text.cli import main
from scroll2text.frames import FrameOptions, select_keyframes

from synth import make_lines, render_page, scroll_offsets, visible_lines, write_video

VIEW_H = 480


def locate(page: np.ndarray, frame: np.ndarray) -> float:
    """Page y-offset of the frame (frames may have been downscaled)."""
    scale = page.shape[1] / frame.shape[1]
    if scale != 1:
        frame = cv2.resize(frame, (page.shape[1], round(frame.shape[0] * scale)))
    return _locate(page, frame)[0]


def _locate(page: np.ndarray, frame: np.ndarray) -> tuple[float, float]:
    """(y offset, match score). Keyframes are straightened by tracking that can
    drift sideways by a few pixels, so allow some horizontal slack."""
    pad = 24
    t = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    t = t[:, pad:-pad] if t.shape[1] == page.shape[1] else t
    # Shaky views can show the dark bezel beyond the ends of the page.
    v = t.shape[0]
    g = cv2.copyMakeBorder(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY), 0, 0, pad, pad, cv2.BORDER_REPLICATE)
    g = cv2.copyMakeBorder(g, v // 4, v // 4, 0, 0, cv2.BORDER_CONSTANT, value=40)
    res = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    return float(loc[1] - v // 4), float(score)


def typo(line: str, rng: random.Random, p: float) -> str:
    if rng.random() > p or len(line) < 10:
        return line
    swaps = {"o": "0", "l": "1", "e": "c", "i": "l", "a": "o"}
    idx = [k for k, ch in enumerate(line) if ch in swaps and k > 4]
    if not idx:
        return line
    k = rng.choice(idx)
    return line[:k] + swaps[line[k]] + line[k + 1 :]


class FakeModel:
    def __init__(self, page, lines, typo_rate=0.0, seed=0):
        self.page, self.lines, self.typo_rate = page, lines, typo_rate
        self.rng = random.Random(seed)
        self.calls = 0

    def read(self, frame: np.ndarray) -> str:
        self.calls += 1
        off = locate(self.page, frame)
        vis = visible_lines(self.lines, off, frame.shape[0] * self.page.shape[1] / frame.shape[1])
        return "\n".join(typo(x, self.rng, self.typo_rate) for x in vis)


@pytest.fixture
def server():
    state = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._json({"data": [{"id": "fake-vl:latest"}]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            parts = req["messages"][0]["content"]
            url = next(p["image_url"]["url"] for p in parts if p["type"] == "image_url")
            img = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
            text = state["model"].read(img)
            self._json({"choices": [{"message": {"role": "assistant", "content": "```\n" + text + "\n```"}}]})

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield state, f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()


def _make(tmp_path, n_lines=80, seed=0):
    lines = make_lines(n_lines, seed)
    page = render_page(lines)
    offsets = scroll_offsets(page.shape[0] - VIEW_H, seed=seed)
    path = tmp_path / "scroll.mp4"
    write_video(str(path), page, offsets, VIEW_H, seed=seed)
    return lines, page, path


def test_keyframes_cover_whole_page(tmp_path):
    lines, page, path = _make(tmp_path)
    kfs = list(select_keyframes(str(path), FrameOptions()))
    offs = [locate(page, k.image) for k in kfs]
    assert offs[0] < 5, "first keyframe should show the top"
    assert offs[-1] > page.shape[0] - VIEW_H - 5, "last keyframe should show the bottom"
    steps = np.diff(offs)
    assert (steps <= VIEW_H * 0.8).all(), f"keyframes too far apart: {steps}"
    # Not wildly more frames than needed (~50% overlap => ~2 per screen).
    assert len(kfs) <= 2.5 * page.shape[0] / VIEW_H + 3


@pytest.mark.parametrize("seed,typo_rate", [(0, 0.0), (1, 0.0), (2, 0.15), (3, 0.3)])
def test_end_to_end(tmp_path, server, seed, typo_rate):
    state, url = server
    lines, page, path = _make(tmp_path, seed=seed)
    state["model"] = FakeModel(page, lines, typo_rate, seed)
    out = tmp_path / "out.txt"
    rc = main([str(path), "-o", str(out), "--base-url", url, "-m", "fake-vl", "-q"])
    assert rc == 0
    got = out.read_text().splitlines()
    if typo_rate == 0:
        assert got == lines
    else:
        # Every line present exactly once, in order (modulo typos).
        nums = [int(g[:3]) for g in got]
        assert nums == list(range(1, len(lines) + 1))


def test_missing_model_is_reported(tmp_path, server, caplog):
    _, url = server
    _, _, path = _make(tmp_path, n_lines=20)
    rc = main([str(path), "--base-url", url, "-m", "nope"])
    assert rc == 3
    assert "not available" in caplog.text


def test_no_server(tmp_path, caplog):
    _, _, path = _make(tmp_path, n_lines=20)
    rc = main([str(path), "--base-url", "http://127.0.0.1:9/v1"])
    assert rc == 3
    assert "cannot reach" in caplog.text
