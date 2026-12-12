"""scroll2text: phone video of scrolling text -> text file.

The default engine reads frames with PP-OCR (RapidOCR, models bundled with the package, runs
on the CPU, no server or internet needed). The older engines (a local vision model server,
or Tesseract) remain available with --engine."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import cv2

from . import __version__
from .frames import FrameOptions, select_keyframes, video_info
from .merge import Document, MergeOptions
from .ocr import DEFAULT_PROMPT, ModelConfig, ReaderError, VisionModel
from .tesseract import TesseractConfig, TesseractReader

log = logging.getLogger("scroll2text")


def _crop(value: str) -> tuple[int, int, int, int]:
    try:
        x, y, w, h = (int(v) for v in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("crop must be X,Y,W,H in pixels, e.g. 0,200,1080,1500")
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("crop width and height must be positive")
    return x, y, w, h


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="scroll2text",
        description="Extract the text from a phone video of text scrolling on a screen. "
        "Text that is not part of the scrolling document (status bars, sidebars, menus, captions, "
        "references) goes to a separate noise file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("video", help="input video (.MOV/.MP4 from an iPhone, or anything OpenCV can read)")
    p.add_argument("-o", "--output", help="output text file (default: <video name>.txt next to the video; '-' for stdout)")

    p.add_argument("--noise", metavar="FILE",
                   help="where to write the text judged not part of the document "
                   "(default: <output name>.noise.txt; 'none' to skip)")
    p.add_argument("-e", "--engine", choices=["ocr", "vision", "tesseract"],
                   default=os.environ.get("SCROLL2TEXT_ENGINE", "ocr"),
                   help="ocr: built-in PP-OCR pipeline (default, needs nothing else). "
                   "vision: a local vision model server. tesseract: the Tesseract OCR engine "
                   "(env SCROLL2TEXT_ENGINE)")
    p.add_argument("-j", "--workers", type=int, help="parallel OCR processes (default: all CPU cores)")
    p.add_argument("--time-budget", type=float, default=3.5,
                   help="ocr engine: spend at most about this many times the clip's length on "
                   "re-reading blurred frames and second looks")

    m = p.add_argument_group("vision model (--engine vision)")
    m.add_argument("-m", "--model", default=os.environ.get("SCROLL2TEXT_MODEL", "qwen2.5vl:7b"),
                   help="vision model name as known to the server (env SCROLL2TEXT_MODEL)")
    m.add_argument("--base-url", default=os.environ.get("SCROLL2TEXT_BASE_URL", "http://localhost:11434/v1"),
                   help="OpenAI-compatible endpoint. Ollama: http://localhost:11434/v1, "
                   "LM Studio: http://localhost:1234/v1, llama-server: http://localhost:8080/v1 "
                   "(env SCROLL2TEXT_BASE_URL)")
    m.add_argument("--api-key", default=os.environ.get("SCROLL2TEXT_API_KEY"), help=argparse.SUPPRESS)
    m.add_argument("--max-side", type=int, default=1600,
                   help="downscale frames so their longest side is at most this many pixels before sending to the model")
    m.add_argument("--prompt-file", type=Path, help="use a custom transcription prompt from this file")
    m.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for each model response")

    t = p.add_argument_group("tesseract (--engine tesseract)")
    t.add_argument("--lang", default="eng", help="Tesseract language(s), e.g. eng or eng+deu")
    t.add_argument("--psm", type=int, default=4,
                   help="Tesseract page segmentation mode: 4 = a column of text, 6 = a single uniform block, "
                   "3 = automatic layout (several columns)")
    t.add_argument("--min-conf", type=float, default=25.0,
                   help="drop lines Tesseract reads with lower mean confidence (0-100)")

    f = p.add_argument_group("frame selection")
    f.add_argument("--sample-fps", type=float, default=6.0,
                   help="how many frames per second to analyse for motion (raise for fast scrolling)")
    f.add_argument("--overlap", type=float, default=0.5,
                   help="fraction of the screen consecutive keyframes should share (higher = more frames, safer)")
    f.add_argument("--direction", choices=["vertical", "horizontal"], default="vertical", help="scroll direction")
    f.add_argument("--crop", type=_crop, metavar="X,Y,W,H",
                   help="only use this region of each frame (after rotation), e.g. the screen area")
    f.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0,
                   help="extra clockwise rotation if the video is sideways")
    f.add_argument("--max-frames", type=int, help="stop after this many keyframes")
    f.add_argument("--no-rectify", action="store_true",
                   help="don't straighten keyframes (shake and tilt correction)")

    o = p.add_argument_group("output and debugging")
    o.add_argument("--no-gap-marker", action="store_true",
                   help="don't insert '[…]' where consecutive frames didn't overlap")
    o.add_argument("--save-frames", type=Path, metavar="DIR", help="save the chosen keyframes as JPEGs here")
    o.add_argument("--save-raw", type=Path, metavar="FILE",
                   help="save each frame's raw reading (ocr engine: JSON, reused on the next run "
                   "if present; others: JSON lines). Useful for tuning")
    o.add_argument("--frames-only", action="store_true",
                   help="just select (and with --save-frames, save) keyframes; don't call the model")
    o.add_argument("-q", "--quiet", action="store_true", help="only print errors")
    o.add_argument("-v", "--verbose", action="store_true", help="print debugging detail")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def run_ocr(args: argparse.Namespace, video: Path) -> int:
    from .convert import convert
    t0 = time.monotonic()
    try:
        res = convert(str(video), workers=args.workers, budget=args.time_budget,
                      cache=str(args.save_raw) if args.save_raw else None)
    except RuntimeError as e:
        log.error("%s", e)
        return 2
    if args.output == "-":
        sys.stdout.write(res.text)
        out = None
    else:
        out = Path(args.output) if args.output else video.with_suffix(".txt")
        out.write_text(res.text, encoding="utf-8")
    noise = args.noise
    if noise is None and out is not None:
        noise = str(out.with_name(out.stem + ".noise.txt"))
    if noise and noise.lower() != "none":
        Path(noise).write_text(res.noise, encoding="utf-8")
    log.info("%s text from %d frames%s in %.0fs%s",
             "terminal/monospace" if res.mono else "document", res.frames_read,
             f" -> {out}" if out else "", time.monotonic() - t0,
             f" (noise -> {noise})" if noise and noise.lower() != "none" else "")
    if not res.text.strip():
        log.warning("no text was recognised")
        return 1
    return 0


def run(args: argparse.Namespace) -> int:
    video = Path(args.video)
    if not video.is_file():
        log.error("no such file: %s", video)
        return 2
    if args.engine == "ocr":
        return run_ocr(args, video)

    try:
        info = video_info(str(video))
    except RuntimeError as e:
        log.error("%s", e)
        return 2
    dur = info["frames"] / info["fps"] if info["fps"] else 0
    log.info("%s: %dx%d, %.1f fps, %.1f s", video.name, info["width"], info["height"], info["fps"], dur)

    fopts = FrameOptions(
        sample_fps=args.sample_fps,
        overlap=args.overlap,
        direction=args.direction,
        crop=args.crop,
        rotate=args.rotate,
        max_keyframes=args.max_frames,
        rectify=not args.no_rectify,
        deskew=not args.no_rectify,
    )

    model = None
    if not args.frames_only:
        if args.engine == "tesseract":
            model = TesseractReader(TesseractConfig(lang=args.lang, psm=args.psm, min_conf=args.min_conf))
        else:
            prompt = args.prompt_file.read_text() if args.prompt_file else DEFAULT_PROMPT
            model = VisionModel(ModelConfig(
                base_url=args.base_url, model=args.model, api_key=args.api_key,
                prompt=prompt, max_side=args.max_side, timeout=args.timeout,
            ))
        try:
            model.check()
        except ReaderError as e:
            log.error("%s", e)
            return 3

    if args.save_frames:
        args.save_frames.mkdir(parents=True, exist_ok=True)
    raw = args.save_raw.open("w", encoding="utf-8") if args.save_raw else None
    doc = Document(MergeOptions(gap_marker=None if args.no_gap_marker else "[…]"))

    t0 = time.monotonic()
    n = 0
    last = None  # previous keyframe that was read
    try:
        for kf in select_keyframes(str(video), fopts):
            n += 1
            if args.save_frames:
                cv2.imwrite(str(args.save_frames / f"frame_{n:04d}_{kf.time:07.2f}s.jpg"), kf.image,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
            if kf.resync:
                log.info("lost track of the page before %.2fs; placing the next frame by its text", kf.time)
            if model is None:
                log.info("keyframe %d at %.2fs", n, kf.time)
                continue
            t1 = time.monotonic()
            if isinstance(model, TesseractReader):
                text, quality = model.read(kf.image)
            else:
                text, quality = model.transcribe(kf.image), None
            # Tracking says this frame overlaps the previous one: the merge may
            # trust a thinner overlap.
            adjacent = (last is not None and kf.segment == last.segment and not kf.resync
                        and 0 < abs(kf.position - last.position) < 0.95)
            added = doc.add(text, quality, adjacent)
            last = kf
            log.info("frame %d at %6.2fs: %3d lines read, %3d new (%.1fs)",
                     n, kf.time, len(text.splitlines()), added, time.monotonic() - t1)
            if raw:
                raw.write(json.dumps({"frame": n, "video_frame": kf.index, "time": round(kf.time, 3),
                                      "segment": kf.segment, "position": round(kf.position, 3),
                                      "text": text}, ensure_ascii=False) + "\n")
                raw.flush()
    except ReaderError as e:
        log.error("%s", e)
        return 3
    except KeyboardInterrupt:
        log.error("interrupted; writing what was read so far")
    finally:
        if raw:
            raw.close()

    if model is None:
        log.info("selected %d keyframes in %.1fs", n, time.monotonic() - t0)
        return 0

    out_text = doc.text()
    if args.output == "-":
        sys.stdout.write(out_text)
    else:
        out = Path(args.output) if args.output else video.with_suffix(".txt")
        out.write_text(out_text, encoding="utf-8")
        log.info("wrote %d lines from %d frames to %s (%.0fs)",
                 len(doc.lines), n, out, time.monotonic() - t0)
    if doc.gaps:
        log.warning("%d place(s) had no overlap between frames; try a higher --sample-fps or --overlap, "
                    "or scroll more slowly", doc.gaps)
    if not out_text:
        log.warning("no text was recognised")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    level = logging.ERROR if args.quiet else logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(message)s", stream=sys.stderr)
    if not args.verbose:
        logging.getLogger("urllib3").setLevel(logging.WARNING)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
