"""Compare the reading engines on the synthetic scenarios.

    python tests/bench_engines.py [--seeds 3] [--scenarios shaky,away]

For each scenario, a video is rendered with known text and run through the
whole pipeline (frame selection, reading, merging) with:

* ``vision``: the fake vision model from fakevlm.py. It reads the visible
  lines perfectly, so it shows what frame selection and merging alone achieve,
  the best a real vision model could do.
* ``vision+typos``: the same, with an OCR-like typo in 15% of lines, a rough
  stand-in for a small local model's misreadings.
* ``tesseract``: real Tesseract OCR on the actual frames.

Prints a Markdown table: character error rate (CER) of the whole text,
the share of lines recovered exactly, lines missing or added, keyframes read,
and seconds per run.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rapidfuzz import fuzz  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

from fakevlm import FakeModel, serve  # noqa: E402
from scenarios import SCENARIOS, make_video  # noqa: E402
from scroll2text.cli import main  # noqa: E402


def score(got: list[str], want: list[str]) -> dict:
    g = [x for x in got if x.strip()]
    gt, ot = "\n".join(want), "\n".join(g)
    matched = 0
    used = [False] * len(g)
    for line in want:
        best = max(range(len(g)), key=lambda j: (not used[j]) * fuzz.ratio(line, g[j]), default=None)
        if best is not None and not used[best] and fuzz.ratio(line, g[best]) >= 80:
            used[best] = True
            matched += 1
    return {
        "cer": Levenshtein.distance(gt, ot) / max(1, len(gt)),
        "exact": sum(1 for x in set(want) & set(g)) / len(want),
        "missing": len(want) - matched,
        "extra": used.count(False),
    }


def run(video: Path, engine: str, url: str | None) -> tuple[list[str], int, float]:
    out = video.with_suffix(f".{engine}.txt")
    args = [str(video), "-o", str(out), "-q", "--save-raw", str(out) + ".jsonl"]
    args += ["--engine", "tesseract"] if engine == "tesseract" else ["--base-url", url, "-m", "fake-vl"]
    t = time.monotonic()
    rc = main(args)
    dt = time.monotonic() - t
    if rc not in (0, 1):
        raise SystemExit(f"{engine} failed on {video.name} (exit {rc})")
    n = sum(1 for _ in open(str(out) + ".jsonl"))
    return out.read_text().splitlines(), n, dt


def main_(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--scenarios", default=",".join(SCENARIOS))
    p.add_argument("--engines", default="vision,vision+typos,tesseract")
    p.add_argument("--terminal", action="store_true",
                   help="also run Tesseract on the terminal stand-in (2.5K video of small dark-mode text "
                   "with page jumps; slow to render)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.ERROR)
    engines = a.engines.split(",")
    if "tesseract" in engines and not shutil.which("tesseract"):
        print("tesseract not installed; skipping it", file=sys.stderr)
        engines.remove("tesseract")

    rows = []
    with tempfile.TemporaryDirectory() as tmp, serve() as (state, url):
        for name in a.scenarios.split(","):
            for seed in range(a.seeds):
                video = Path(tmp) / f"{name}-{seed}.mp4"
                lines, page = make_video(str(video), name, seed=seed)
                for eng in engines:
                    state["model"] = FakeModel(page, lines, 0.15 if eng == "vision+typos" else 0.0, seed)
                    got, n, dt = run(video, eng.split("+")[0], url)
                    rows.append((name, seed, eng, score(got, lines), n, dt))

    if a.terminal and shutil.which("tesseract"):
        from terminal import terminal_lines, write_terminal_video
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "terminal.mp4"
            lines = terminal_lines()
            write_terminal_video(str(video), lines)
            got, n, dt = run(video, "tesseract", None)
            rows.append(("terminal", 0, "tesseract", score(got, lines), n, dt))
        names = a.scenarios.split(",") + ["terminal"]
    else:
        names = a.scenarios.split(",")

    print("| scenario | engine | CER | lines exact | missing | extra | keyframes | seconds |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for name in names:
        for eng in engines:
            rs = [r for r in rows if r[0] == name and r[2] == eng]
            k = len(rs)
            if not k:
                continue
            avg = lambda key: sum(r[3][key] for r in rs) / k  # noqa: E731
            print(f"| {name} | {eng} | {avg('cer'):.2%} | {avg('exact'):.1%} | {avg('missing'):.1f} | "
                  f"{avg('extra'):.1f} | {sum(r[4] for r in rs) / k:.1f} | {sum(r[5] for r in rs) / k:.1f} |")
    print()
    for eng in engines:
        rs = [r for r in rows if r[2] == eng and r[0] != "terminal"]
        print(f"overall {eng}: CER {sum(r[3]['cer'] for r in rs) / len(rs):.2%}, "
              f"lines exact {sum(r[3]['exact'] for r in rs) / len(rs):.1%}")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main_()
