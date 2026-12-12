from scroll2text.merge import Document, MergeOptions


def L(*idx):
    return "\n".join(f"line number {i} with some words" for i in idx)


def test_simple_overlap():
    d = Document()
    d.add(L(1, 2, 3, 4, 5))
    assert d.add(L(3, 4, 5, 6, 7)) == 2
    assert d.lines == L(1, 2, 3, 4, 5, 6, 7).splitlines()
    assert d.gaps == 0


def test_no_movement_adds_nothing():
    d = Document()
    d.add(L(1, 2, 3))
    assert d.add(L(1, 2, 3)) == 0
    assert d.add(L(2, 3)) == 0
    assert d.lines == L(1, 2, 3).splitlines()


def test_fuzzy_ocr_differences():
    d = Document()
    d.add("The quick brown fox jumps\nover the lazy dog and runs\naway into the dark forest")
    d.add("over the 1azy dog and runs\naway int0 the dark forest\nwhere nobody can find it")
    assert d.lines[-1] == "where nobody can find it"
    assert len(d.lines) == 4


def test_partial_last_line_replaced():
    d = Document()
    # Previous frame misread a half-visible last line.
    d.add(L(1, 2, 3) + "\nl1ne nvmb")
    d.add(L(3, 4, 5))
    assert d.lines == L(1, 2, 3, 4, 5).splitlines()


def test_header_noise_at_top_of_new_frame():
    d = Document()
    d.add(L(1, 2, 3, 4))
    d.add("My App  12:41\n" + L(3, 4, 5, 6))
    assert d.lines == L(1, 2, 3, 4, 5, 6).splitlines()


def test_gap_marker_when_no_overlap():
    d = Document()
    d.add("roses are red\nviolets are blue")
    d.add("completely different words\nnothing in common at all")
    assert d.gaps == 1
    assert "[…]" in d.text()
    d2 = Document(MergeOptions(gap_marker=None))
    d2.add("roses are red\nviolets are blue")
    d2.add("completely different words\nnothing in common at all")
    assert "[…]" not in d2.text()


def test_repeated_lines_prefer_latest_position():
    d = Document()
    d.add("chapter heading text here\naaaa bbbb cccc dddd\nchapter heading text here\neeee ffff gggg hhhh")
    d.add("chapter heading text here\neeee ffff gggg hhhh\niiii jjjj kkkk llll")
    assert d.lines[-1] == "iiii jjjj kkkk llll"
    assert len(d.lines) == 5


def test_blank_lines_kept_between_paragraphs():
    d = Document()
    d.add("para one line a is here\npara one line b is here\n\npara two line a is here")
    d.add("para one line b is here\n\npara two line a is here\npara two line b is here")
    assert d.text() == ("para one line a is here\npara one line b is here\n\n"
                        "para two line a is here\npara two line b is here\n")


def test_revisit_far_back_adds_nothing():
    d = Document(MergeOptions(tail_window=10))
    for k in range(1, 40, 3):
        d.add(L(*range(k, k + 6)))
    n = len(d.lines)
    # The camera returns to lines read long ago (outside the tail window).
    assert d.add(L(5, 6, 7, 8, 9)) == 0
    assert d.gaps == 0 and len(d.lines) == n
    # Then scrolling resumes and new lines continue at the end.
    d.add(L(*range(40, 47)))
    assert d.lines == L(*range(1, 47)).splitlines()


def test_revisit_with_misreads_inside_document():
    d = Document()
    d.add(L(*range(1, 30)))
    # Re-reading the middle, with one line misread differently.
    assert d.add(L(10, 11, 12) + "\ngarbled reading here\n" + L(14, 15)) == 0
    assert d.lines == L(*range(1, 30)).splitlines()


def test_thin_overlap_trusted_when_tracking_says_adjacent():
    from synth import make_lines
    lines = make_lines(25, seed=4)
    a = "\n".join(lines[:13])
    # Only one line overlaps, and it was misread slightly.
    b = "\n".join([lines[12].replace("o", "0", 2)] + lines[13:])
    d = Document()
    d.add(a)
    d.add(b)
    assert d.gaps == 1  # without tracking information: not enough evidence
    d = Document()
    d.add(a)
    d.add(b, adjacent=True)
    assert d.gaps == 0 and len(d.lines) == 25


_WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar".split()


def _numbered(a, b):
    import random

    rng = random.Random(7)
    lines = [" ".join(rng.choice(_WORDS) for _ in range(6)) for _ in range(b)]
    return lines[a:b]


def test_end_shown_first_moves_to_the_end():
    # `cat` shows the file's end first; paging with `more` then starts at the top.
    d = Document(MergeOptions())
    d.add("\n".join(_numbered(40, 60)))
    d.add("\n".join(_numbered(0, 20)))  # no overlap: a gap
    d.add("\n".join(_numbered(18, 38)))
    d.add("\n".join(_numbered(30, 45)))  # reaches the block read first
    assert d.text().splitlines() == _numbered(0, 60)
    assert d.gaps == 0


def test_block_read_again_later_is_dropped():
    d = Document(MergeOptions())
    d.add("\n".join(_numbered(20, 30)))
    d.add("\n".join(_numbered(0, 15)))
    d.add("\n".join(_numbered(13, 40)))
    assert d.text().splitlines() == _numbered(0, 40)


def test_screen_chrome_is_stripped():
    # A status bar on top and a pager prompt at the bottom of every frame.
    body = _numbered(0, 60)
    d = Document(MergeOptions())
    for k in range(0, 50, 10):
        frame = ["10:17am Sat 12 Dec        100%", ""] + body[k:k + 14] + ["", f"--More--({k + 14}%)"]
        d.add("\n".join(frame))
    assert d.text().splitlines() == body[:54]
