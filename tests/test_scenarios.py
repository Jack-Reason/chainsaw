"""Hard recording conditions, end to end: hand shake and tilt, jumps, stretches
with no text, and the camera looking away and coming back (to the same place,
or after scrolling back up).

Each scenario runs with the fake vision model (it reads visible lines
perfectly, so any error is the pipeline's own) and, if installed, with real
Tesseract OCR. tests/bench_engines.py prints the full comparison.
"""

from __future__ import annotations

import shutil

import pytest

from bench_engines import score
from fakevlm import FakeModel, serve
from scenarios import SCENARIOS, make_video
from scroll2text.cli import main
from scroll2text.frames import select_keyframes

has_tesseract = shutil.which("tesseract") is not None


@pytest.fixture(scope="module")
def server():
    with serve() as s:
        yield s


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    d = tmp_path_factory.mktemp("scenarios")
    out = {}
    for name in SCENARIOS:
        path = d / f"{name}.mp4"
        lines, page = make_video(str(path), name)
        out[name] = (path, lines, page)
    return out


@pytest.mark.parametrize("name", SCENARIOS)
def test_vision_reads_everything_exactly(name, videos, server, tmp_path):
    state, url = server
    path, lines, page = videos[name]
    state["model"] = FakeModel(page, lines)
    out = tmp_path / "out.txt"
    rc = main([str(path), "-o", str(out), "--base-url", url, "-m", "fake-vl", "-q"])
    assert rc == 0
    assert out.read_text().splitlines() == lines


@pytest.mark.parametrize("name", SCENARIOS)
def test_frames_are_not_wasted(name, videos):
    """Interruptions and revisits must not multiply the frames sent for reading."""
    path, lines, page = videos[name]
    n = len(list(select_keyframes(str(path))))
    screens = page.shape[0] / 480
    assert n <= 2.5 * screens + 3


def test_scrolling_back_while_away_rereads_nothing(videos):
    steady = len(list(select_keyframes(str(videos["steady"][0]))))
    back = list(select_keyframes(str(videos["away_back"][0])))
    assert len(back) <= steady + 1
    assert not any(k.resync for k in back), "should relocate on captured text, not restart"


@pytest.mark.skipif(not has_tesseract, reason="tesseract not installed")
@pytest.mark.parametrize("name", SCENARIOS)
def test_tesseract_is_accurate(name, videos, tmp_path):
    path, lines, _ = videos[name]
    out = tmp_path / "out.txt"
    rc = main([str(path), "-o", str(out), "--engine", "tesseract", "-q"])
    assert rc == 0
    got = out.read_text().splitlines()
    assert "[…]" not in got
    s = score(got, lines)
    assert s["missing"] == 0 and s["extra"] == 0, s
    assert s["cer"] < 0.01, s
