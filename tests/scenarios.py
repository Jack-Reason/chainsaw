"""Named synthetic recording conditions, shared by the tests and the engine benchmark."""

from __future__ import annotations

from synth import (Shot, add_shake, away_and_back, jumpy_offsets, make_lines, render_page, render_shots,
                   scroll_offsets, with_blanks)

VIEW_H = 480


def _steady(total, seed):
    return [Shot(o) for o in scroll_offsets(total, seed=seed)]


def build(name: str, total: float, seed: int) -> list[Shot]:
    if name == "steady":
        return _steady(total, seed)
    if name == "shaky":  # hand tremor, plus the phone held 3° crooked
        return add_shake(_steady(total, seed), tilt=3.0, seed=seed)
    if name == "jumpy":
        return [Shot(o) for o in jumpy_offsets(total, VIEW_H, seed=seed)]
    if name == "blanks":
        return with_blanks(_steady(total, seed))
    if name == "away":  # look away, come back to the same place
        return away_and_back(_steady(total, seed), VIEW_H)
    if name == "away_back":  # look away, scroll back up meanwhile, re-read and continue
        return away_and_back(_steady(total, seed), VIEW_H, back_by=1.5)
    if name == "everything":
        shots = [Shot(o) for o in jumpy_offsets(total, VIEW_H, seed=seed)]
        shots = away_and_back(with_blanks(shots, every=4.0), VIEW_H, at=0.6, back_by=1.2)
        return add_shake(shots, tilt=-2.0, seed=seed)
    raise KeyError(name)


SCENARIOS = ["steady", "shaky", "jumpy", "blanks", "away", "away_back", "everything"]


def make_video(path: str, name: str, n_lines: int = 80, seed: int = 0):
    """Write the scenario's video; return (lines, page)."""
    lines = make_lines(n_lines, seed)
    page = render_page(lines)
    shots = build(name, page.shape[0] - VIEW_H, seed)
    render_shots(path, page, shots, VIEW_H, seed=seed)
    return lines, page
