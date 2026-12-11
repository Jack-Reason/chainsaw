# scroll2text

Turn a phone video of text scrolling on a screen into a plain text file, using a
vision-language model that runs **locally** on your laptop. No cloud.

```
scroll2text IMG_4821.MOV            # writes IMG_4821.txt
```

## How it works

1. **Pick keyframes.** The video is sampled (6 fps by default) and the scroll
   distance between samples is measured with phase correlation. Every time the
   content has moved about half a screen, the sharpest frame from that stretch
   is kept. Motion-blurred frames from mid-swipe are skipped, and only around
   two frames per screenful go to the model. iPhone rotation metadata and HEVC
   video are handled.
2. **Read each keyframe** with a local vision model through an
   OpenAI-compatible API. This works with Ollama (the default), LM Studio,
   llama.cpp's `llama-server`, MLX-VLM and vLLM.
3. **Stitch** the transcriptions together. Consecutive keyframes overlap, so
   the end of one transcription is lined up against the start of the next with
   a fuzzy line alignment. Small reading differences between frames are
   tolerated, half-visible lines at the frame edges are dropped, and no line is
   duplicated. If two frames don't overlap at all (for example, you scrolled
   too fast), a `[…]` marker is inserted at that point and you get a warning.

## Setup

You need Python 3.10+ and a local model server.

```bash
# 1. Install the tool
pip install .            # or: pipx install .

# 2. Install Ollama (https://ollama.com) and pull a vision model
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

You can also set defaults with the `SCROLL2TEXT_MODEL` and
`SCROLL2TEXT_BASE_URL` environment variables.

## Usage

```
scroll2text VIDEO [-o OUT.txt | -o -] [options]
```

Useful options:

| Option | What it does |
|---|---|
| `-o FILE` | Output path. The default is the video name with `.txt`. Use `-o -` for stdout. |
| `-m MODEL` | Model name on the server. |
| `--crop X,Y,W,H` | Only read this part of the frame, such as the screen area. This gives better accuracy and faster runs. |
| `--overlap 0.6` | Share more content between keyframes. This is safer for fast or jerky scrolling, but uses more frames. |
| `--sample-fps 10` | Analyse motion more often. Use this for fast scrolling. |
| `--rotate 90` | Fix a sideways video if the metadata is wrong. |
| `--direction horizontal` | For text that scrolls sideways. |
| `--frames-only --save-frames DIR` | Preview which frames would be read, without calling the model. |
| `--save-raw raw.jsonl` | Save each frame's raw transcription, for debugging. |
| `--prompt-file FILE` | Use your own transcription instructions. |
| `--no-gap-marker` | Don't insert `[…]` where frames failed to overlap. |

### Tips for recording

- Hold the phone steady and fill the frame with the screen. Use `--crop` to
  cut out everything else.
- Scroll at a steady, moderate pace. Pauses are fine. A flick that moves more
  than one screen between frames will leave a gap.
- Avoid glare and keep the text in focus. Tap to focus on the screen before
  recording.
- Speed depends mostly on the model: with a 7B model, expect a few seconds
  to about 20 seconds per keyframe, depending on your hardware.

## Development

```bash
pip install -e '.[dev]'
pytest
```

The tests build synthetic scrolling videos with motion blur and noise, and use a
fake model server that "reads" the lines actually visible in each frame
(optionally with OCR-style typos). This checks frame selection, the HTTP client
and stitching end to end without needing a GPU.
