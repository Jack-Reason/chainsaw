"""Unit tests for frame analysis, the Tesseract output parser and merging with confidences."""

from __future__ import annotations

import shutil

import cv2
import numpy as np
import pytest

from scroll2text.cli import main
from scroll2text.frames import _features, _match, estimate_skew, line_pitch, text_lines
from scroll2text.merge import Document
from scroll2text.tesseract import read_tsv
from synth import make_lines, make_scene, render_page


def _small(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (480, round(g.shape[0] * 480 / g.shape[1])), interpolation=cv2.INTER_AREA)


def test_text_detector():
    page = render_page(make_lines(14))[:480]
    assert len(text_lines(_small(page))) >= 10
    rng = np.random.default_rng(0)
    blank = np.clip(np.full((480, 640, 3), 28.0) + rng.normal(0, 4, (480, 640, 3)), 0, 255).astype(np.uint8)
    assert len(text_lines(_small(blank))) == 0
    assert len(text_lines(_small(make_scene(640, 480, 3)))) < 2


def test_text_detector_dark_mode():
    page = 255 - render_page(make_lines(14))[:480]
    assert len(text_lines(_small(page))) >= 10


@pytest.mark.parametrize("angle", [-6.0, -2.5, 0.0, 1.5, 4.0])
def test_skew_estimate(angle):
    page = render_page(make_lines(14))[:480]
    M = cv2.getRotationMatrix2D((320, 240), angle, 1.0)
    tilted = cv2.warpAffine(page, M, (640, 480), borderValue=(245, 245, 245))
    assert abs(estimate_skew(_small(tilted)) + angle) <= 0.3


def _tsv(words):
    """words: (line_no, left, top, width, height, conf, text)"""
    rows = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"]
    for i, (ln, left, top, w, h, conf, text) in enumerate(words):
        rows.append(f"5\t1\t1\t1\t{ln}\t{i}\t{left}\t{top}\t{w}\t{h}\t{conf}\t{text}")
    return "\n".join(rows)


def test_tsv_drops_cut_lines_low_confidence_and_stray_bars():
    tsv = _tsv([
        (1, 40, 0, 200, 30, 60, "cut"),  # touches the top edge
        (2, 5, 50, 2, 60, 95, "|"), (2, 60, 50, 80, 30, 92, "hello"), (2, 150, 50, 90, 30, 90, "world"),
        (3, 60, 90, 80, 30, 20, "~~#"),  # garbage from glare
        (4, 60, 130, 120, 30, 88, "second"),
        (5, 60, 230, 120, 30, 91, "after"),  # wider gap: new paragraph
        (6, 60, 382, 120, 30, 80, "cut"),  # touches the bottom edge
    ])
    text, conf = read_tsv(tsv, (400, 600), 45)
    assert text == "hello world\nsecond\n\nafter"
    assert conf[2] is None and conf[0] > 90


def test_merge_prefers_confident_reading():
    d = Document()
    d.add("line one is here\nline twa is here\nline three is here", [90, 40, 90])
    d.add("line two is here\nline three is here\nline four is here", [95, 90, 90])
    assert d.lines == ["line one is here", "line two is here", "line three is here", "line four is here"]
    # A less confident later reading doesn't replace a good one.
    d.add("line threo is here\nline four is here\nline five is here", [30, 90, 90])
    assert d.lines[2] == "line three is here"


def test_missing_tesseract_is_reported(tmp_path, monkeypatch, caplog):
    from synth import scroll_offsets, write_video
    lines = make_lines(20)
    page = render_page(lines)
    path = tmp_path / "v.mp4"
    write_video(str(path), page, scroll_offsets(page.shape[0] - 480)[:40], 480)
    monkeypatch.setattr(shutil, "which", lambda *_: None)
    assert main([str(path), "--engine", "tesseract"]) == 3
    assert "not found" in caplog.text


def test_page_turned_in_place_is_not_the_same_view():
    # `more` replaces the text without moving the window: matching only the
    # title bar and a few repeated glyphs must not count as the same view.
    from terminal import _screen, terminal_lines

    lines = terminal_lines(120, seed=1)
    a = cv2.cvtColor(_screen(lines, 0, "--More--(10%)"), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(_screen(lines, 44, "--More--(40%)"), cv2.COLOR_BGR2GRAY)
    shifted = np.roll(a, 5, axis=1)

    def feats(g):
        return _features(g, line_pitch(text_lines(g)))

    assert _match(feats(a), feats(shifted)) is not None
    assert _match(feats(a), feats(b)) is None
