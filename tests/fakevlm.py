"""A fake vision model for tests: it "reads" a frame by finding where it sits
on the known page (template matching) and returning the lines fully visible
there, optionally with OCR-like typos. Served over the same OpenAI-compatible
HTTP API as a real local model server."""

from __future__ import annotations

import base64
import json
import random
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np

from synth import visible_lines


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
    def __init__(self, page, lines, typo_rate=0.0, seed=0, min_score=0.3):
        self.page, self.lines, self.typo_rate, self.min_score = page, lines, typo_rate, min_score
        self.rng = random.Random(seed)
        self.calls = 0

    def read(self, frame: np.ndarray) -> str:
        self.calls += 1
        off, score = _locate(self.page, frame)
        if score < self.min_score:
            return ""  # not a view of the page: nothing to read
        vis = visible_lines(self.lines, off, frame.shape[0] * self.page.shape[1] / frame.shape[1])
        return "\n".join(typo(x, self.rng, self.typo_rate) for x in vis)


@contextmanager
def serve():
    """Run an OpenAI-compatible fake server. Yields (state, base_url); put a FakeModel in state['model']."""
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
    try:
        yield state, f"http://127.0.0.1:{httpd.server_port}/v1"
    finally:
        httpd.shutdown()
