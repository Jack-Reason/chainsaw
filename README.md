# scroll2text

Turn a phone video of text scrolling on a screen into a plain text file. Every
frame is read **on your computer**: the default engine is PP-OCR (through
RapidOCR, models bundled with the package, CPU only). Nothing goes to the
cloud, and no model server, GPU or internet connection is needed.

```
pip install .                                 # needs ffmpeg on PATH
scroll2text IMG_4821.MOV -o IMG_4821.txt      # text; the rest goes to IMG_4821.noise.txt
```

Real recordings are fine: a shaking hand, a camera turned sideways, smooth or
jerky scrolling, brief scrolling back, pages turned in place (`more`,
page-down), moments with no text, and motion blur. What isn't the scrolling
document (status bar, browser chrome, sidebars, menus, tables, captions,
collapsed-section rows, references, shell prompts) is written to a separate
noise file (`--noise FILE`, or `--noise none`).

The default engine spends at most about 3.5 times the clip's length
(`--time-budget`); a 4-core laptop CPU is plenty.

## How the default engine works

1. **Analyse every frame** at 960 px: sharpness, and motion by phase
   correlation. Cuts where the page changes in place (a page turned) split the
   video into views.
2. **Pick frames to read.** Within a view, each next frame must still overlap
   the last one by more than half a screen; among those, the crispest wins.
   Phone video of a scrolling screen alternates smeared frames with the odd
   crisp one, and repeated (duplicated) frames look still while being just as
   smeared, so sharpness decides, not apparent stillness. The first frames
   after a page turn are skipped (a remote screen may still be redrawing).
3. **Read** the chosen frames at full resolution in parallel, after finding
   which way up the text is. Quotes and dashes, which the recogniser always
   reads as plain ASCII, are measured on the glyphs (curly quotes slant; an em
   dash fills its cell).
4. **Re-read** frames that read poorly (low recogniser confidence: motion blur,
   focus hunting) from a crisper neighbour, then use spare time for a second
   look at every view, so that one frame's misreading is outvoted.
5. **Lay out each frame.** Text fixed on screen across the video (status bar,
   window title) is noise. Terminal/monospace text is told apart from documents
   (rows of exactly equal length end at the same column). For documents, the
   body column is the margin where the most text starts, set at one line pitch;
   sidebars, panels, floats, captions and tables are set aside. Terminal rows
   that fill the width are hard wraps and are joined back.
6. **Stitch** the frames' lines into one document with an overlap alignment
   that must hold end to end, so repeated passages can't place a frame wrongly.
   Each line is the reading closest to all the others, weighted by sharpness and
   the recogniser's confidence. Back matter after a heading such as
   "References", and lines nobody read with confidence, go to the noise file.

## The other engines (`--engine vision`, `--engine tesseract`)

The original pipeline remains available: a local vision model through an
OpenAI-compatible API (Ollama, LM Studio, llama.cpp, MLX-VLM, vLLM), or
Tesseract. It has its own keyframe tracking, described below.

### How the other engines work

1. **Check each frame.** The video is sampled (6 fps by default). A quick
   detector looks for lines of text. The analysis resolution adapts to the
   text size, so small text in a 4K frame (a tablet across the desk) is
   found too. Frames without text (the camera points
   at the desk, the screen dims, a blank page) are skipped. Frames much
   blurrier than their neighbours (mid-swipe, refocusing) are still used to
   follow the motion, but are never read.
2. **Follow the page.** Each frame is matched to the page with ORB features
   and a RANSAC homography, and each match is checked by comparing the
   overlapping pixels. This measures scrolling separately from hand shake,
   rotation and keystone tilt. Fast, blurred swipes fall back to phase
   correlation. A page turned in place (`more`, `less`, a page-down key) keeps
   the window frame but changes the text, so it fails that check and starts
   a new keyframe rather than passing for the same view.
3. **Pick keyframes.** Every time the content has moved about half a screen,
   the sharpest frame from that stretch is kept. Keyframes are **straightened**:
   warped into page coordinates, and deskewed against their own text lines so
   no tilt builds up. Around two frames per screenful are read.
4. **Recover from interruptions.** When a frame can't be matched to the
   previous one (the camera left and came back, or the content jumped), it is
   matched against the keyframes already captured. If it shows text already
   read, tracking resumes there, and that text is not sent to be read again
   until new text appears. If it matches nothing, tracking restarts there, and
   step 6 places the frame by its text.
5. **Read each keyframe**, with either engine:
   - `vision`: a local vision model through an OpenAI-compatible API. This works
     with Ollama (the default), LM Studio, llama.cpp's `llama-server`, MLX-VLM
     and vLLM.
   - `tesseract`: the Tesseract OCR engine. Frames are scaled to a good text
     size, dark mode is inverted, and bezel edges and ruled lines are erased.
     Lines cut off at the frame edge and low-confidence lines are dropped.
6. **Stitch** the transcriptions together. Consecutive keyframes overlap, so
   the end of one transcription is lined up against the start of the next with
   a fuzzy line alignment. Small reading differences are tolerated, and no line
   is duplicated. Only long lines that occur once count as evidence of
   overlap. Short or repeated lines such as prompts, separators and
   "You said:" match by coincidence. When tracking shows that two frames
   overlap, a single long matching line is enough. Where a line was read twice, the more confident reading wins
   (Tesseract gives confidences); otherwise the longer reading wins. A frame
   that doesn't continue the text is looked for in the whole document. That
   covers coming back to an earlier place: nothing is appended until the view
   moves past the end. If a frame matches nothing at all (for example, you
   scrolled too fast), a `[…]` marker is inserted and you get a warning.
   At the end, blocks read out of order are put right. Say `cat` showed the
   end of a file before you paged through it from the top: when the text
   reaches that end, the block read first moves there. A block that later
   text turns out to contain is dropped.

## Which engine?

Both engines get the same frame selection, straightening and stitching, so
they differ only in reading.

- **Tesseract** is fast (a fraction of a second per frame on a CPU), needs
  no model server, and is very accurate on clean screen text: ordinary
  fonts, dark or light mode, one column. On the synthetic tests below it gets
  0.03% of characters wrong.
- **A vision model** copes better with unusual layouts and fonts, small or
  low-contrast text, and photos with glare. It also leaves out interface
  elements (toolbars, buttons) because the prompt asks it to. It needs a
  model server and is much slower (seconds per frame).

If the text is ordinary screen text, start with `--engine tesseract`. Switch
to the vision model if the result has too many misreadings or interface
clutter.

### Accuracy on the synthetic tests

`python tests/bench_engines.py --seeds 3` renders 80-line test documents as
scrolling videos under seven conditions and runs the whole pipeline on each.
Each row averages three videos.

* `vision` is a *simulated* vision model that reads every fully visible line
  perfectly. Any error in this row comes from frame selection and stitching,
  so it shows the best a real vision model could do.
* `vision+typos` is the same with a typo in 15% of lines, a rough stand-in for
  a small model's misreadings.
* `tesseract` is real Tesseract 5 on the actual frames.

A real local vision model was not measured. Its accuracy depends on the model
and your hardware.

| scenario | engine | CER | lines exact | missing | extra | keyframes | seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| steady | vision | 0.00% | 100.0% | 0.0 | 0.0 | 13.7 | 2.5 |
| steady | vision+typos | 0.46% | 85.0% | 0.0 | 0.0 | 13.7 | 2.5 |
| steady | tesseract | 0.03% | 99.2% | 0.0 | 0.0 | 13.7 | 8.3 |
| shaky | vision | 0.00% | 100.0% | 0.0 | 0.0 | 13.7 | 2.5 |
| shaky | vision+typos | 0.48% | 84.6% | 0.0 | 0.0 | 13.7 | 2.5 |
| shaky | tesseract | 0.07% | 97.9% | 0.0 | 0.0 | 13.7 | 8.2 |
| jumpy | vision | 0.00% | 100.0% | 0.0 | 0.0 | 11.7 | 2.1 |
| jumpy | vision+typos | 0.43% | 86.2% | 0.0 | 0.0 | 11.7 | 2.1 |
| jumpy | tesseract | 0.03% | 99.2% | 0.0 | 0.0 | 11.7 | 7.2 |
| blanks | vision | 0.00% | 100.0% | 0.0 | 0.0 | 13.0 | 2.5 |
| blanks | vision+typos | 0.44% | 85.8% | 0.0 | 0.0 | 13.0 | 2.5 |
| blanks | tesseract | 0.03% | 99.2% | 0.0 | 0.0 | 13.0 | 7.8 |
| away | vision | 0.00% | 100.0% | 0.0 | 0.0 | 13.7 | 2.5 |
| away | vision+typos | 0.46% | 85.0% | 0.0 | 0.0 | 13.7 | 2.6 |
| away | tesseract | 0.01% | 99.6% | 0.0 | 0.0 | 13.7 | 8.4 |
| away_back | vision | 0.00% | 100.0% | 0.0 | 0.0 | 13.7 | 3.1 |
| away_back | vision+typos | 0.46% | 85.0% | 0.0 | 0.0 | 13.7 | 3.1 |
| away_back | tesseract | 0.01% | 99.6% | 0.0 | 0.0 | 13.7 | 9.1 |
| everything | vision | 0.00% | 100.0% | 0.0 | 0.0 | 11.7 | 2.4 |
| everything | vision+typos | 0.42% | 86.7% | 0.0 | 0.0 | 11.7 | 2.3 |
| everything | tesseract | 0.04% | 98.8% | 0.0 | 0.0 | 11.7 | 7.2 |

Overall: `vision`: CER 0.00%, lines exact 100.0%; `vision+typos`: CER 0.45%, lines exact 85.5%; `tesseract`: CER 0.03%, lines exact 99.0%.

CER is the character error rate of the whole text. "Missing" and "extra"
count lines lost or added (duplicates, junk). "Seconds" is the whole run on a
cloud CPU. For the simulated vision rows it leaves out the model's own
reading time, which with a real model is several seconds per keyframe.

The conditions are:

* `steady`: flick-and-pause scrolling, sensor noise and motion blur.
* `shaky`: hand tremor (±6 px, ±1–2° rotation, slight keystone) with the phone
  held 3° crooked.
* `jumpy`: the view jumps up to two thirds of a screen between two frames.
* `blanks`: about a second with no text every 3 s, and the page scrolls on while
  nothing is visible.
* `away`: the camera pans off to an unrelated scene and comes back.
* `away_back`: the same, but the page was scrolled back 1.5 screens meanwhile,
  so the camera returns to text already read.
* `everything`: jumps, shake, a crooked phone, blank stretches and an
  away-and-back, all in one video.

## Setup

You need Python 3.10+, plus Tesseract or a local model server (or both).

```bash
# 1. Install the tool
pip install .            # or: pipx install .

# 2a. Tesseract
brew install tesseract              # macOS
sudo apt install tesseract-ocr      # Debian/Ubuntu
# Windows: the installer linked from https://github.com/tesseract-ocr/tesseract
# Other languages: brew install tesseract-lang / apt install tesseract-ocr-deu, then --lang deu

# 2b. Or a vision model: install Ollama (https://ollama.com) and pull one
ollama pull qwen2.5vl:7b
```

Model suggestions:

| Laptop                         | Model                                      |
|--------------------------------|--------------------------------------------|
| 16 GB RAM / Apple M-series     | `qwen2.5vl:7b` (default; good OCR)         |
| 32–64 GB+ RAM or a big GPU     | `qwen2.5vl:32b` (more accurate, slower)    |
| Low memory                     | `qwen2.5vl:3b`                             |

You can use any vision model your server offers: pass `-m <name>`. Qwen-VL
models are particularly strong at reading text. Newer Qwen-VL releases also
work if your server has them.

> **Ollama context size:** a large frame uses a couple of thousand image
> tokens. If transcriptions come back cut short or empty, start Ollama with a
> larger context, for example `OLLAMA_CONTEXT_LENGTH=8192 ollama serve`, or
> lower `--max-side`.

### Other runtimes

```bash
# LM Studio (load a vision model in the app, enable the local server)
scroll2text video.mov --base-url http://localhost:1234/v1 -m qwen2.5-vl-7b-instruct

# llama.cpp
llama-server -hf ggml-org/Qwen2.5-VL-7B-Instruct-GGUF --port 8080
scroll2text video.mov --base-url http://localhost:8080/v1 -m any

# MLX on Apple Silicon
python -m mlx_vlm.server --port 8080
scroll2text video.mov --base-url http://localhost:8080/v1 -m mlx-community/Qwen2.5-VL-7B-Instruct-4bit
```

You can also set defaults with the `SCROLL2TEXT_ENGINE`, `SCROLL2TEXT_MODEL` and
`SCROLL2TEXT_BASE_URL` environment variables.

## Usage

```
scroll2text VIDEO [-o OUT.txt | -o -] [options]
```

Useful options:

| Option | What it does |
|---|---|
| `-o FILE` | Output path. The default is the video name with `.txt`. Use `-o -` for stdout. |
| `-e tesseract` | Read with Tesseract instead of a vision model. |
| `--lang eng+deu` | Tesseract language(s). |
| `--psm 3` | Tesseract layout mode: 4 (default) = one column, 6 = one uniform block, 3 = automatic, for several columns. |
| `--min-conf 25` | Drop lines Tesseract reads with a lower mean confidence (0–100). Raise it if junk gets through. |
| `-m MODEL` | Model name on the vision model server. |
| `--crop X,Y,W,H` | Only read this part of the frame, such as the screen area. This gives better accuracy and faster runs. |
| `--overlap 0.6` | Share more content between keyframes. This is safer for fast or jerky scrolling, but uses more frames. |
| `--sample-fps 10` | Analyse motion more often. Use this for fast scrolling. |
| `--rotate 90` | Fix a sideways video if the metadata is wrong. |
| `--direction horizontal` | For text that scrolls sideways. |
| `--no-rectify` | Don't straighten keyframes. The originals are read as filmed. |
| `--frames-only --save-frames DIR` | Preview which frames would be read (straightened), without reading them. |
| `--save-raw raw.jsonl` | Save each frame's raw transcription, for debugging. |
| `--prompt-file FILE` | Use your own transcription instructions. |
| `--no-gap-marker` | Don't insert `[…]` where frames failed to overlap. |

### Tips for recording

- Fill the frame with the screen. Use `--crop` to cut out everything else.
  A steady hand helps but isn't required: shake and tilt are corrected.
- Scroll at a steady, moderate pace. Pauses are fine. A flick that moves more
  than one screen between frames leaves a gap (marked `[…]`).
- Looking away, the screen going dark, or scrolling back to re-check something
  is fine. Text already captured is recognised and not repeated.
- Avoid glare and keep the text in focus. Tap to focus on the screen before
  recording.
- With a vision model, speed depends mostly on the model: with a 7B model,
  expect a few seconds to about 20 seconds per keyframe, depending on your
  hardware. Tesseract takes well under a second per keyframe.

## Development

```bash
pip install -e '.[dev]'
pytest                              # the Tesseract tests are skipped if it isn't installed
python tests/bench_engines.py       # engine comparison table (--terminal adds the small-text stand-in)
SCROLL2TEXT_SLOW=1 pytest           # also the slow small-text / page-jump test
```

The tests build synthetic scrolling videos with known text (`tests/synth.py`,
`tests/scenarios.py`): motion blur, noise, hand shake and tilt, jumps, blank
stretches, and the camera panning away and back. A fake model server
(`tests/fakevlm.py`) "reads" the lines actually visible in each frame,
optionally with OCR-style typos. This checks frame selection, straightening,
the HTTP client and stitching end to end without a GPU. The same videos are
also read with real Tesseract.
