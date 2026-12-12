"""Tests for the default (PP-OCR) pipeline: frame choice, page layout, stitching, noise.

Everything here is synthetic. The end-to-end test renders a short scrolling video."""

from __future__ import annotations

import importlib.util
import shutil

import numpy as np
import pytest

from scroll2text.analyze import FrameStats, select_frames
from scroll2text.assemble import UNMEASURED, Assembler, Reading, Pos, render, split_noise
from scroll2text.layout import CITE, CITE_LOOSE, confidence, fix_punct, frame_is_mono, layout

HAVE_OCR = importlib.util.find_spec("rapidocr") is not None and shutil.which("ffmpeg") is not None


# ---------------------------------------------------------------- frame selection

def _stats(sharp, dx, dy=None, fps=24.0):
    n = len(sharp)
    dy = np.zeros(n) if dy is None else np.asarray(dy, float)
    return FrameStats(np.asarray(sharp, float), np.asarray(dx, float), dy, np.ones(n), 4.0, fps)


def test_selection_prefers_crisp_frames_over_still_looking_ones():
    # steady scroll with the odd crisp frame; frames 30 and 31 are repeats (no motion) but smeared
    n = 120
    sharp = np.full(n, 8000.0)
    crisp = [5, 19, 33, 47, 61, 75, 89, 103, 117]
    sharp[crisp] = 16000.0
    dx = np.full(n, 15.0)
    dx[[30, 31]] = 0.0
    picks = select_frames(_stats(sharp, dx))
    assert 30 not in picks and 31 not in picks
    assert sum(p in crisp for p in picks) >= len(picks) - 1


def test_selection_covers_the_whole_scroll():
    n = 200
    rng = np.random.default_rng(1)
    sharp = 10000 + rng.normal(0, 500, n)
    dx = np.full(n, 6.0)                 # 6 px/frame on a 960 px wide frame
    picks = select_frames(_stats(sharp, dx))
    pos = np.cumsum(dx) / 960
    gaps = np.diff(pos[picks])
    assert gaps.max() <= 0.41             # consecutive picks overlap
    assert pos[-1] - pos[picks[-1]] <= 0.41


# ---------------------------------------------------------------- layout helpers

def _seg(x0, y, text, h=40, score=0.99, adv=22):
    w = adv * len(text)
    return {"box": [[x0, y], [x0 + w, y], [x0 + w, y + h], [x0, y + h]], "text": text, "score": score}


def _read(segs, size=(1920, 1080)):
    return {"rot": 0, "size": list(size), "segs": segs}


def test_monospace_detection():
    rows = ["x" * 60] * 6 + ["y" * 59, "short"]
    mono = _read([_seg(100, 60 * i, t) for i, t in enumerate(rows)])
    assert frame_is_mono(mono)
    prose = _read([_seg(100, 60 * i, "w" * n, adv=18 + (i % 3)) for i, n in enumerate([50, 47, 55, 41, 52, 49])])
    assert not frame_is_mono(prose)


def test_prose_layout_sets_aside_sidebar_and_table():
    body = ["The storm moved slowly across the islands, and the",
            "people there took shelter as the winds rose quickly.",
            "Damage was heavy along the coast, where many roads",
            "and bridges were washed away by the high waves.",
            "Confirmed storms by rating",
            "Later the system weakened over land and turned north."]
    segs = []
    y = 100
    for k, t in enumerate(body):
        segs.append(_seg(600, y, t, adv=19))
        if k < 4:
            segs.append(_seg(40, y + 10, ["Contents", "History", "Impact", "Aftermath"][k], adv=19))
        y += 60
        if k == 4:          # a table under its caption
            cells = ["F0", "F1", "F2", "F3", "Total"]
            segs += [_seg(600 + 120 * i, y, c, adv=19) for i, c in enumerate(cells)]
            y += 60
            segs += [_seg(600 + 120 * i, y, c, adv=19) for i, c in enumerate(["1", "7", "3", "0", "11"])]
            y += 60
    lines, noise = layout(_read(segs), None, False)
    main = [ln.text() for ln in lines if ln.main]
    assert main == [body[0], body[1], body[2], body[3], body[5]]
    nz = " ".join(s.text for s in noise)
    assert "Contents" in nz and "Total" in nz and "Confirmed storms" in nz


def test_footnote_markers_removed():
    for raw, clean in [("in Oslo.[12] Then", "in Oslo. Then"), ("town.[@)", "town."),
                       ("built,[7ā]", "built,"), ("a[nb 2] b", "a b")]:
        assert CITE_LOOSE.sub("", CITE.sub("", raw)) == clean
    assert CITE_LOOSE.sub("", CITE.sub("", "List [show] here")) == "List [show] here"


def test_punctuation_from_glyph_measurements():
    t = fix_punct("isn't it - no", [[3, "'", {"slant": -0.2}], [9, "-", {"run": 1.9}]], mono=False)
    assert t == "isn’t it — no"
    # nothing measured: the characters are left for the vote between frames
    assert fix_punct("isn't", [], mono=True) == "isn" + UNMEASURED["'"] + "t"


def test_confidence_weights():
    assert confidence(0.99) == 1.0
    assert confidence(0.93) < 0.4
    assert confidence(0.80) <= 0.02


# ---------------------------------------------------------------- stitching

def _doc(n=40):
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike".split()
    rng = np.random.default_rng(3)
    return [f"{k:02d} " + " ".join(rng.choice(words, 6)) for k in range(n)]


def test_assembler_stitches_overlapping_windows_and_outvotes_a_misreading():
    doc = _doc()
    asm = Assembler()
    for k, start in enumerate(range(0, 31, 6)):
        win = list(doc[start:start + 12])
        if k == 2:
            win[3] = win[3].replace("a", "e")      # one frame misreads a line
        asm.add(win, 1.0, k)
    blocks = asm.text_lines()
    assert len(blocks) == 1
    assert [r.text for r in blocks[0]] == doc[:42][:len(blocks[0])] == doc[:len(blocks[0])]
    assert len(blocks[0]) == 40


def test_low_confidence_reading_loses_to_a_crisp_one():
    p = Pos([Reading("the cyelone eeast", 0.05, 1), Reading("the cyelone eeast", 0.05, 2),
             Reading("the cyclone coast", 1.0, 3)])
    assert p.text == "the cyclone coast"


def test_punctuation_vote_ignores_unmeasured_readings():
    u = UNMEASURED["'"]
    p = Pos([Reading(f"don{u}t", 1.0, 1), Reading("don’t", 0.8, 2), Reading(f"don{u}t", 1.0, 3)])
    assert p.text == "don’t"


def test_back_matter_and_unreadable_lines_go_to_noise():
    lines = [Reading(f"Body line {k}.", 1, 0) for k in range(10)]
    lines += [Reading("References", 1, 0), Reading("1. Smith, J. (2004).", 1, 0)]
    lines.insert(3, Reading("e eee ae se", 1, 0, conf=0.05))
    keep, noise = split_noise([lines], prose=True)
    text = render(keep, prose=True)
    assert "References" not in text and "Smith" not in text and "eee" not in text
    assert "References" in noise and "e eee ae se" in noise
    assert text.count("\n") == 10


def test_render_joins_words_broken_at_a_hyphen_and_drops_bullets():
    b = [Reading("moved west-", 1, 0), Reading("southwest today", 1, 0), Reading("• See also item", 1, 0)]
    assert render([b], prose=True) == "moved west-southwest today\nSee also item\n"
    assert render([b], prose=False).startswith("moved west-\nsouthwest")


# ---------------------------------------------------------------- end to end

@pytest.mark.skipif(not HAVE_OCR, reason="rapidocr or ffmpeg not installed")
def test_end_to_end_synthetic_scroll(tmp_path):
    import cv2
    from synth import make_lines, render_page, scroll_offsets, write_video
    from scroll2text.convert import convert

    lines = make_lines(40, seed=5)
    page = render_page(lines, width=960)
    page = cv2.resize(page, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    view_h = 540 * 2
    offs = scroll_offsets(page.shape[0] - view_h, fps=30, seed=2)
    path = str(tmp_path / "scroll.mp4")
    write_video(path, page, offs, view_h, fps=30)
    res = convert(path, workers=2, budget=6.0)
    from rapidfuzz import fuzz
    got = res.text.strip().splitlines()
    assert fuzz.ratio("\n".join(lines), "\n".join(got)) >= 95
