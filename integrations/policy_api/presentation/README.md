# Presentation of the Policy API

## Overview

This folder builds a 24-slide deck about the policy API project, in [Marp](https://github.com/marp-team/marp) Markdown.
The deck is a technical talk for a computer vision audience.
It states the purpose first: the predicted actions guide a robot that drives a construction machine.
Then it shows four skills, each with its method and its results. The last part names the limits and the next stage.
A tag above each title names the skill and the tools of that slide.

| Skill | Slides | Main tools |
|---|---|---|
| Computer vision | 6 to 10 | Florence-2 with LoRA, IoU and average precision, pinhole camera model |
| From vision to action | 11 to 15 | Qwen3-VL-2B with LoRA, FLUX 3 Action |
| PyTorch model: deployment and optimization | 16, 17 | ONNX, TensorRT |
| From model to product | 18 to 21 | Ray Serve, vLLM |

Each slide explains its own terms in everyday words. A caption says how to read the picture.
The speaker notes give the computer vision intuition behind each slide and the answers to likely questions.

`build.py` reads each measured number from the executed notebook [`../demo.ipynb`](../demo.ipynb) and from the result files.
It writes the numbers into the deck, so the deck and the notebook cannot differ.

| File | Content |
|---|---|
| [`deck.md.in`](deck.md.in) | The text, the style and the speaker notes of the deck, with `{{name}}` placeholders. Edit this file. |
| [`build.py`](build.py) | Copies the images, reads the numbers, draws the nine figures, cuts the video stills, fills the deck. It also holds the text of the nine figures. |
| `presentation.md` | The deck. `build.py` writes it. |
| `assets/` | Output images of the notebook, the serving figures of [`../figures/`](../figures), nine drawn figures, two video stills and `metrics.json`. |

Git ignores `presentation.md`, the rendered files and `assets/`. They are outputs, and an image can hold frames of the site videos.

| Slide | Content |
|---|---|
| 1 | Title on a frame of the site video, with the goal, the two main methods and the four skills |
| 2 | The site video plays from its public address (HTML). The PDF shows a still frame |
| 3 | The purpose: why the system predicts actions, as a flow chart from the camera to the robot |
| 4 | The problem: input, output, time limit, and what the system solves |
| 5 | Flow chart: six steps from video to action |
| 6 | Flow chart: the LoRA recipe of the detector in five steps, with the settings |
| 7 | Picture: training and validation curves, and the rule that stops the training |
| 8, 9 | Pictures: detections of the fine-tuned detector on two scenes, with the weak point |
| 10 | Picture: from a pixel to a point on the ground, with the assumed camera as the limit |
| 11 | Picture: answers of the served model |
| 12 | Bar chart: the small model before and after LoRA, and the large model |
| 13 | Picture: a third machine |
| 14 | Flow chart: the mission of the action model FLUX 3 Action behind its API |
| 15 | Picture: the action model at work |
| 16 | Flow chart: the four steps of the optimization, from PyTorch to a TensorRT engine |
| 17 | Bar chart: the time of the picture encoder in four forms, and the check of the boxes |
| 18 | Picture: serving architecture |
| 19, 20, 21 | Pictures: capacity with 1, 2 and 4 GPUs, a replica crash, overload |
| 22 | Back to the purpose: what works today, and the limits |
| 23 | Next stage: a simulation that closes the loop, and the state of the pilot loop |
| 24 | Background of the presenter |

## Quickstart

Run all commands from the repository root.
`build.py` needs Python 3.9 or newer and no package. `rsvg-convert` writes the PNG copy of each figure.

1. Build the assets and the deck from the stored notebook. Its figures show the boxes on a gray canvas.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
JOB=26279759
python3 integrations/policy_api/presentation/build.py --run-dir "$IMV_DATA/policy_api/runs/notebook_$JOB"
```

2. Build the deck with the video frames in the pictures. The numbers and the plots still come from the stored notebook.
   `--video-file` needs `ffmpeg` on the path. It cuts the frame of the title slide and the still of the video slide.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
JOB=26279759
export PATH="$PWD/.pixi/envs/media/bin:$PATH"
python3 integrations/policy_api/presentation/build.py \
  --run-dir "$IMV_DATA/policy_api/runs/notebook_$JOB" \
  --image-notebook integrations/policy_api/demo_with_frames.ipynb \
  --bulldozer-run "$IMV_DATA/policy_api/runs/26245057" \
  --bulldozer-frames "$IMV_DATA/policy_api/frames_bulldozer" \
  --video-file "$IMV_DATA/policy_api/videos/loader.mp4"
```

3. Render the deck as HTML. The option `--html` keeps the video element of slide 2. Present this file: it plays the video.

```bash
npx --yes @marp-team/marp-cli@4 --no-stdin --html --allow-local-files integrations/policy_api/presentation/presentation.md \
  -o integrations/policy_api/presentation/presentation.html
```

4. Render the deck as PDF with the speaker notes. This step needs Chrome, Edge or Firefox. A PDF cannot play the video.

```bash
npx --yes @marp-team/marp-cli@4 --no-stdin --html --pdf --pdf-notes --allow-local-files \
  integrations/policy_api/presentation/presentation.md -o integrations/policy_api/presentation/presentation.pdf
```

## API/Interface

| Option of `build.py` | Default | Meaning |
|---|---|---|
| `--notebook` | `../demo.ipynb` | The executed notebook that gives the numbers. |
| `--image-notebook` | `--notebook` | An executed copy of the notebook that gives the pictures. |
| `--run-dir` | none | Run folder of the notebook job with `live/`, `gpu.csv` and `frames.pkl`. |
| `--bulldozer-run` | none | Run folder with the stored answers for the bulldozer video. |
| `--bulldozer-frames` | none | Frame folder of the bulldozer video. With both options, slide 13 shows the bulldozer. |
| `--employer` | `Current research role` | Name of the current employer on the last slide. |
| `--profile-title` | `About the author` | Title of the last slide. |
| `--video-file` | none | Local copy of the loader video. It gives the frame of the title slide and the still of the video slide. |
| `--title-second` | `67.4` | Time of the title frame in the video, in seconds. |
| `--out` | this folder | Folder for `presentation.md` and `assets/`. |
| `--deck` | none | Deck variant NAME: fills `deck_NAME.md.in` into `presentation_NAME.md`. |
| `--from-metrics` | off | Fills the deck from `assets/metrics.json` of `--out`, without building the assets again. |

Without `--run-dir`, the build keeps the `telemetry.*` values of `assets/metrics.json` if the Slurm job is the same.

| Prefix in `metrics.json` | Source |
|---|---|
| `run`, `data`, `geo`, `flux`, `lora`, `eval`, `lat`, `deploy`, `served`, `live` | Outputs of `../demo.ipynb` |
| `serving`, `single`, `scale`, `kill`, `netem`, `overload` | `../results/serving.json` |
| `quality`, `bulldozer` | `../results/quality.json`, `../results/bulldozer_site.json` |
| `edge`, `ros2` | `../edge/results/latency.json`, `../edge/results/e2e.json`, `../ros2/results/qos.json` |
| `loop` | `../../../vla/flux3_action/results/training.json` and `sim.json`: the pilot of the simulation loop |
| `telemetry` | Run folder of the notebook job: answers, GPU samples each second, frame cache |
| `derived` | Differences and ratios of the values above, computed in `build.py` |
| `video` | `../pins.py`: the public address of the loader video. The stills come from `--video-file` |

## Verification

- The build stops when a placeholder of `deck.md.in` has no value.
- The build stops when the run folder and the notebook give different results for the live run.
- Marp renders 24 slides. Check each slide after a change of `deck.md.in`:

```bash
npx --yes @marp-team/marp-cli@4 --no-stdin --html --images png --allow-local-files \
  integrations/policy_api/presentation/presentation.md -o /tmp/policy_api_deck/slide.png
```
