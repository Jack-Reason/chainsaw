"""Hard recording conditions, end to end: hand shake and tilt, jumps, stretches
with no text, and the camera looking away and coming back (to the same place,
or after scrolling back up).

Each scenario runs with the fake vision model (it reads visible lines
perfectly, so any error is the pipeline's own) and, if installed, with real
Tesseract OCR. tests/bench_engines.py prints the full comparison.
"""

from __future__ import annotations

import os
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


@pytest.mark.skipif(not has_tesseract or not os.environ.get("SCROLL2TEXT_SLOW"),
                    reason="slow (renders a 2.5K video); set SCROLL2TEXT_SLOW=1")
def test_terminal_small_text_and_page_jumps(tmp_path):
    """Small light-on-dark text filling part of a wide frame, `cat` scrolling then
    `more` page jumps, with repeated short lines ("You said:") that must not be
    taken as overlap."""
    from terminal import terminal_lines, write_terminal_video
    lines = terminal_lines()
    path = tmp_path / "terminal.mp4"
    write_terminal_video(str(path), lines)
    out = tmp_path / "out.txt"
    assert main([str(path), "-o", str(out), "--engine", "tesseract", "-q"]) == 0
    s = score(out.read_text().splitlines(), lines)
    assert s["cer"] < 0.03 and s["missing"] <= 3, s


@pytest.mark.skipif(not has_tesseract or not os.environ.get("SCROLL2TEXT_SLOW"),
                    reason="slow (renders a 2.5K video); set SCROLL2TEXT_SLOW=1")
def test_tablet_in_bright_room_paged_with_more(tmp_path):
    """A hand-held tablet in a bright room: the file's end shown by `cat`, then
    `more` pages turned in place (same window, new text), a status bar, and a
    camera swing away and back. Every page must be read, in order, without the
    tablet's own status bar."""
    from terminal import terminal_lines, write_terminal_video
    lines = terminal_lines(170, seed=3)
    path = tmp_path / "tablet.mp4"
    write_terminal_video(str(path), lines, jack=True)
    out = tmp_path / "out.txt"
    assert main([str(path), "-o", str(out), "--engine", "tesseract", "-q"]) == 0
    got = out.read_text().splitlines()
    s = score(got, lines)
    assert s["cer"] < 0.03 and s["missing"] <= 8, s
    assert not any("10:17am" in x for x in got)
