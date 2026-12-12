"""End-to-end tests on synthetic videos, with a fake vision model.

The fake model (fakevlm.py) finds where the received frame sits on the known
page and "reads" the lines fully visible there, optionally with OCR-like typos.
That exercises frame selection, the HTTP client and merging together.
"""

from __future__ import annotations

import numpy as np
import pytest

from scroll2text.cli import main
from scroll2text.frames import FrameOptions, select_keyframes

from fakevlm import FakeModel, locate, serve
from synth import make_lines, render_page, scroll_offsets, write_video

VIEW_H = 480


@pytest.fixture
def server():
    with serve() as s:
        yield s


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
    rc = main([str(path), "-o", str(out), "-e", "vision", "--base-url", url, "-m", "fake-vl", "-q"])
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
    rc = main([str(path), "-e", "vision", "--base-url", url, "-m", "nope"])
    assert rc == 3
    assert "not available" in caplog.text


def test_no_server(tmp_path, caplog):
    _, _, path = _make(tmp_path, n_lines=20)
    rc = main([str(path), "-e", "vision", "--base-url", "http://127.0.0.1:9/v1"])
    assert rc == 3
    assert "cannot reach" in caplog.text
