"""Transcribe a frame with a local vision-language model.

Talks to any server that speaks the OpenAI-compatible chat-completions API
with image inputs. That covers Ollama (default), LM Studio, llama.cpp's
``llama-server``, ``mlx_vlm.server`` / mlx-lm on Apple Silicon, and vLLM, so
nothing is tied to one runtime and everything stays on your machine.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass

import cv2
import numpy as np
import requests

DEFAULT_PROMPT = """\
This image is a photo of a screen that shows text. Transcribe the main text \
content exactly as written, from top to bottom.

Rules:
- Keep the original line breaks: one output line per line of text on screen. \
Keep blank lines between paragraphs.
- Copy the text exactly: same spelling, punctuation, capitalisation, numbers \
and symbols. Do not correct, summarise, translate or complete anything.
- Leave out any line that is cut off by the top or bottom edge of the image.
- Leave out interface elements that are not part of the content, such as \
status bars, clocks, battery icons, toolbars, buttons, tabs and scroll bars.
- If there is no readable text, output nothing.
- Output only the transcribed text: no introduction, no comments, no markdown \
code fences."""


@dataclass
class ModelConfig:
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5vl:7b"
    api_key: str | None = None
    prompt: str = DEFAULT_PROMPT
    max_side: int = 1600  # resize so the longest image side is at most this
    max_tokens: int = 4096
    timeout: float = 600.0
    temperature: float = 0.0


class ReaderError(RuntimeError):
    """A frame reader (vision model or Tesseract) is missing or failed."""


ModelError = ReaderError  # older name


def encode_image(image: np.ndarray, max_side: int) -> str:
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ModelError("failed to encode frame as JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n(.*?)\n?```\s*$", re.S)


def clean_output(text: str) -> str:
    text = text.strip("\n")
    m = _FENCE.match(text.strip())
    if m:
        text = m.group(1)
    # Some models wrap reasoning in <think> tags; drop it.
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.S)
    return "\n".join(line.rstrip() for line in text.splitlines()).strip("\n")


class VisionModel:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.session = requests.Session()
        if cfg.api_key:
            self.session.headers["Authorization"] = f"Bearer {cfg.api_key}"

    @property
    def _root(self) -> str:
        return self.cfg.base_url.rstrip("/")

    def check(self) -> None:
        """Fail early with a helpful message if the server or model is missing."""
        try:
            r = self.session.get(f"{self._root}/models", timeout=10)
        except requests.ConnectionError as e:
            raise ModelError(
                f"cannot reach a model server at {self.cfg.base_url}.\n"
                "Start one first, e.g. `ollama serve` (and `ollama pull "
                f"{self.cfg.model}`), or pass --base-url for LM Studio / llama.cpp."
            ) from e
        if r.status_code != 200:
            return  # some servers don't implement /models; try anyway
        try:
            ids = {m.get("id") for m in r.json().get("data", [])}
        except ValueError:
            return
        if ids and self.cfg.model not in ids:
            # Ollama lists "name:tag"; accept an implicit ":latest".
            if f"{self.cfg.model}:latest" not in ids:
                avail = ", ".join(sorted(i for i in ids if i)) or "none"
                raise ModelError(
                    f"model '{self.cfg.model}' is not available on the server "
                    f"(available: {avail}).\nWith Ollama: `ollama pull {self.cfg.model}`."
                )

    def transcribe(self, image: np.ndarray) -> str:
        payload = {
            "model": self.cfg.model,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.cfg.prompt},
                        {"type": "image_url", "image_url": {"url": encode_image(image, self.cfg.max_side)}},
                    ],
                }
            ],
        }
        try:
            r = self.session.post(f"{self._root}/chat/completions", json=payload, timeout=self.cfg.timeout)
        except requests.RequestException as e:
            raise ModelError(f"request to model server failed: {e}") from e
        if r.status_code != 200:
            raise ModelError(f"model server returned HTTP {r.status_code}: {r.text[:500]}")
        try:
            content = r.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError) as e:
            raise ModelError(f"unexpected response from model server: {r.text[:500]}") from e
        if isinstance(content, list):  # some servers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return clean_output(content or "")
