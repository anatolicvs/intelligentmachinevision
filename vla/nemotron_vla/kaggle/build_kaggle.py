"""Build the Kaggle notebook that runs the public Nemotron-VLA SO-101 model again (ours).

    python vla/nemotron_vla/kaggle/build_kaggle.py                     # write notebooks/ (notebook, metadata)
    python vla/nemotron_vla/kaggle/build_kaggle.py --check             # exit 1 when notebooks/ is old
    python vla/nemotron_vla/kaggle/build_kaggle.py --stage DIR         # also write DIR/<slug>/ for `kaggle kernels push`
    python vla/nemotron_vla/kaggle/build_kaggle.py --markdown FILE     # the text cells, for the STE linter
    python vla/nemotron_vla/kaggle/build_kaggle.py --collect RUN ...   # proof/proof.json from executed runs

Run it from the repository root with Python 3.11 or newer and `packaging` (the pora environment has both).

The notebook is a guided demo: the task, the model, the published weights, the left-right problem of the text vectors,
the closed loop, the camera views, an animation, the cube tracks and the success rate with Wilson intervals. The
comparison with the reference run and our test runs sit in an appendix. It carries the lesson files of vla/nemotron_vla/
unchanged in hidden `%%writefile` cells, so it runs without a clone of this repository. It does not carry third-party code: MuJoCo Playground, the SO-101 model of MuJoCo Menagerie,
the RADIO code and the upstream models.py come from GitHub at pinned commits, each with a check.
The server environment gets the exact wheels of vla/nemotron_vla/env/uv.lock, each with its SHA-256 (serve_requirements).
The reference table is the per-episode outcome of the cluster run (reference/cluster_deploy_so101_state_centered.json).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import tomllib

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
NOTEBOOKS = HERE / "notebooks"
SLUG = "nemotron-vla-so101-reproduce"
TITLE = "Nemotron-VLA SO101 Reproduce"  # Kaggle makes the slug from the title: it must give the id
KAGGLE_USER = "aytacozkan"
SOURCE_FOLDER = "lesson_src"
LOCK = REPO / "vla/nemotron_vla/env/uv.lock"
REFERENCE = HERE / "reference/cluster_deploy_so101_state_centered.json"
PROOF = HERE / "proof/proof.json"

# The files that the notebook writes, unchanged, in this order. Only what the evaluation needs:
# the server (serve.py, policy.py and its imports) and the client (so101_sim.py with sim2sim_eval.py).
CARRIED = (
    "vla/nemotron_vla/__init__.py",
    "vla/nemotron_vla/pins.py",
    "vla/nemotron_vla/data.py",
    "vla/nemotron_vla/wire.py",
    "vla/nemotron_vla/fetch.py",
    "vla/nemotron_vla/upstream.py",
    "vla/nemotron_vla/hub.py",
    "vla/nemotron_vla/encoders.py",
    "vla/nemotron_vla/policy.py",
    "vla/nemotron_vla/serve.py",
    "tools/playground_compat.py",
    "tools/sim2sim_eval.py",
    "vla/nemotron_vla/so101_sim.py",
    "vla/nemotron_vla/kaggle/deploy_subset.py",
)

# Pins that the notebook checks. The lesson pins (RADIO, Playground, upstream commit) stay in the carried pins.py.
HUB = {
    "repo": "anatolicvs/nemotron-vla-so101-metaworld",
    "revision": "b5c5c6ade1ddf2b870e3676f34035a20e9c4a4de",
    "folder": "so101_state_centered",
    # model.safetensors: the SHA-256 table of the model card (README.md) at this revision.
    # config.json: not in the model card; SHA-256 of the file at this revision (sha256sum, 2026-12-08).
    "sha256": {"so101_state_centered/model.safetensors":
               "efe65b3d7fda37c7c97c7e600d49828700b9e69627f53d3f4d9453eb2e6cec95",
               "so101_state_centered/config.json":
               "4c8b3e64008d8457a0549d6d70b7976c2c56fa319733ff1ad5c07b68b375cacd"},
}
UPSTREAM = {"url": "https://github.com/keivalya/nemotron-vla.git",
            # SHA-256 of models.py at the commit of pins.py; config.json of the model stores the same value.
            "models_sha256": "4e6e2d63e1a83057d732fdc6987e05b6437147901f87cf8e316a8f4e969981f8"}
PLAYGROUND = {"url": "https://github.com/google-deepmind/mujoco_playground.git", "extra": "rl"}
# The menagerie commit that the notebook clones. Its robotstudio_so101/ is the same git tree as at the commit that
# this repository records for third_party/mujoco_menagerie (test_pins_agree_with_the_lesson).
MENAGERIE = {"url": "https://github.com/google-deepmind/mujoco_menagerie.git",
             "commit": "526cc497b73413ecd990200b926be9357c6e6b26", "folder": "robotstudio_so101",
             # fetch.tree_digest of robotstudio_so101/ (26 files) of the lesson install at this commit
             "tree_sha256": "157f2e4f819664f1ea648b4c8a1be04600315d5c67a2d864a9e1abdf15d02a84"}
UV_VERSION = "0.13.7"           # the uv of the lesson install (pixi exec uv --version)
PYTHON = "3.12.16"              # the Python of both lesson environments (ENV_MANIFEST of the lesson install)

# ---------------------------------------------------------------------------------------------------- serve wheels
# The server needs these packages and their dependencies. The versions and wheels come from the lesson uv.lock.
SERVE_ROOTS = ("torch", "torchvision", "numpy", "safetensors", "timm", "einops", "huggingface-hub", "pillow")
TARGET_ENV = {"sys_platform": "linux", "platform_system": "Linux", "platform_machine": "x86_64", "os_name": "posix",
              "implementation_name": "cpython", "platform_python_implementation": "CPython",
              "python_version": "3.12", "python_full_version": PYTHON, "platform_release": "", "platform_version": "",
              "implementation_version": PYTHON, "extra": ""}


def _supported_tags() -> list[str]:
    """Wheel tags for CPython 3.12 on x86-64 Linux with glibc 2.34 or newer, the most specific first."""
    from packaging import tags

    platforms = [f"manylinux_2_{minor}_x86_64" for minor in range(34, 4, -1)]
    platforms += ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
    out = list(tags.cpython_tags((3, 12), abis=["cp312", "abi3", "none"], platforms=platforms))
    out += list(tags.compatible_tags((3, 12), "cp312", platforms))
    return [str(t) for t in out]


def serve_requirements() -> list[tuple[str, str, str, str]]:
    """(name, version, wheel URL, sha256) for each package that the server needs, from the lesson uv.lock."""
    from packaging.markers import Marker
    from packaging.utils import canonicalize_name, parse_wheel_filename

    lock = tomllib.loads(LOCK.read_text())
    by_name: dict[str, list[dict]] = {}
    for pkg in lock["package"]:
        by_name.setdefault(canonicalize_name(pkg["name"]), []).append(pkg)

    def applies(marker: str | None) -> bool:
        return marker is None or Marker(marker).evaluate(TARGET_ENV)

    def entry(name: str, version: str | None) -> dict:
        found = [p for p in by_name[name] if version is None or p["version"] == version]
        found = [p for p in found if all(applies(m) for m in p.get("resolution-markers", [])[:1])] or found
        if len(found) != 1:
            raise SystemExit(f"[build] {name}: {len(found)} entries in uv.lock")
        return found[0]

    rank = {tag: i for i, tag in enumerate(_supported_tags())}
    chosen: dict[str, dict] = {}
    todo = [(canonicalize_name(n), None, ()) for n in SERVE_ROOTS]
    while todo:
        name, version, extras = todo.pop()
        pkg = entry(name, version)
        if name not in chosen:
            chosen[name] = pkg
        deps = list(pkg.get("dependencies", []))
        for extra in extras:
            deps += pkg.get("optional-dependencies", {}).get(extra, [])
        for dep in deps:
            if applies(dep.get("marker")):
                todo.append((canonicalize_name(dep["name"]), dep.get("version"), tuple(dep.get("extra", []))))
    out = []
    for name in sorted(chosen):
        pkg = chosen[name]
        best = None
        for wheel in pkg.get("wheels", []):
            filename = wheel["url"].rsplit("/", 1)[-1].replace("%2B", "+")
            score = min((rank.get(str(t), 10**9) for t in parse_wheel_filename(filename)[3]), default=10**9)
            if score < 10**9 and (best is None or score < best[0]):
                best = (score, wheel)
        if best is None:
            raise SystemExit(f"[build] {name} {pkg['version']}: no wheel for CPython 3.12 on x86-64 Linux")
        url, digest = best[1]["url"], best[1]["hash"]
        if not digest.startswith("sha256:"):
            raise SystemExit(f"[build] {name}: hash {digest!r} is not SHA-256")
        out.append((pkg["name"], pkg["version"], url, digest.split(":", 1)[1]))
    return out


def requirements_text() -> str:
    lines = ["# Server environment of the Nemotron-VLA notebook: the wheels of vla/nemotron_vla/env/uv.lock that the",
             "# server needs (build_kaggle.serve_requirements). Install with: uv pip install --no-deps --require-hashes",
             f"# CPython {PYTHON}, x86-64 Linux, glibc 2.34 or newer."]
    lines += [f"{name} @ {url} --hash=sha256:{digest}" for name, _version, url, digest in serve_requirements()]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------------- the cells
INTRO = r"""
# Nemotron-VLA on the SO-101 Arm: A Robot Policy That Has to Read

A pick-and-place policy usually sees its goal: a marker on the table, a target in the camera image. This one does
not. A simulated SO-101 arm has to lift a cube and hold it at one of two places 18 cm apart, and the only thing that
says which place is meant is a sentence: "lift the cube and hold it on the left", or "... on the right". The goal
marker is invisible to the cameras. A policy that does not read the instruction can only guess the side.

The policy is a small vision-language-action model (VLA) built on two frozen NVIDIA models, the RADIO image encoder
and the Nemotron Nano 9B v2 language model, with a trainable fusion network and a diffusion head on top. We trained it
on demonstrations of a reinforcement-learning expert and published it on the Hugging Face Hub. In this notebook you
download it, see why telling "left" from "right" is surprisingly hard for it, let it drive the arm in MuJoCo for a
dozen episodes, watch them, follow the cube through each one, and measure the success rate with a confidence
interval. Everything happens in simulation: no physical robot ran this policy.

The notebook needs the "GPU T4" accelerator and the internet. The policy's PyTorch build needs a GPU of compute
capability 7.0 or higher, so the P100 does not work; without a usable GPU the notebook falls back to the CPU and runs
fewer episodes. In our tests on data-centre GPUs a complete run took __RUN_MINUTES__; most of that time goes into
building two Python environments and simulating the episodes.
"""

SETUP_TEXT = r"""
## Setup

The simulator and the policy need two different PyTorch versions, so the notebook builds two Python environments from
lock files, just as the lesson does: one for MuJoCo Playground, which simulates the arm on the CPU, and one for the
policy, which runs on the GPU. The two talk over a local socket, the way a robot talks to a policy server. The hidden
cells below build both environments (two to three and a half minutes in our tests), write our lesson code to the folder
`lesson_src` (each file unchanged from the repository), and check every download against a pinned hash. You can
change the run with three environment variables: `NVLA_DEVICE` (`auto`, `cuda` or `cpu`), `NVLA_TRAIN_PER_GOAL`
(5 on a GPU, 1 on the CPU; 20 runs the lesson's full plan) and `NVLA_PARAPHRASE_PER_GOAL` (1).
"""

TASK_TEXT = r"""
## The task and the training data

The scene is the `SO101PickCube` task of MuJoCo Playground with the SO-101 arm of MuJoCo Menagerie. The seed of an
episode sets its start state. The two goals hang 15 cm above the table, at (0.25, 0.09, 0.15) m on the left and
(0.25, -0.09, 0.15) m on the right. An episode lasts 300 control steps, 6 seconds at 50 Hz, and it counts as a success
when the centre of the cube ends within 5 cm of the goal that the instruction named.

At every step the policy gets two camera images of 224 by 224 pixels, one from the side and one from the wrist, the
joint positions and velocities of the arm, its last action, the offset from the gripper to the cube, and the
instruction. It answers with the next targets for the 6 joints.

The demonstrations came from a PPO expert that does see the goal: its observation holds the offset from the cube to
the goal, which the VLA never gets. The expert recorded 50 episodes for each goal, 25,000 steps in all, and succeeded
in 39 of 40 test episodes on its own.

## The model in a few lines

Each camera image goes through RADIO v2.5-B, a frozen vision encoder that returns one summary vector of 2304 numbers.
The instruction went through Nemotron Nano 9B v2 once, ahead of time: the mean of its last hidden states over the
tokens is a text vector of 4480 numbers, and the published model file stores these vectors. Small projections map the
image vectors, the text vector and the robot state to 256 numbers each, a self-attention layer mixes the three tokens
into one condition vector, and a diffusion head turns random noise into an action in 20 denoising steps, conditioned
on that vector. Only the projections, the fusion and the head are trained: 3,372,038 weights.

This notebook does not train the model. Training needs the demonstrations, the RADIO features of every frame and the
language model for the text vectors. The 9-billion-parameter language model alone takes about 18 GB in 16-bit
precision, more than the 15 GB of a T4, and the lesson's whole pipeline, from the expert to the evaluation, took 57
minutes on one NVIDIA H200 NVL.

## Download the published policy

The model repository on the Hub holds one folder per variant. The next cell downloads the folder
`so101_state_centered` at a fixed revision and checks its files against the SHA-256 values of the model card. It also
fetches the RADIO code and weights from NVIDIA's own repositories and the network definition `models.py` from the
original nemotron-vla repository, each checked against a pinned hash.
"""

TEXT_PROBLEM = r"""
## Why "left" and "right" are hard to tell apart

Here is the catch. The two training instructions differ in a single word, and the text vector is an average over all
tokens, so the vectors of "... on the left" and "... on the right" are almost identical. Our first version of this
policy used them as they came and picked the side by chance: 22 successes in 40 episodes. The published variant
subtracts the mean of the two training vectors before training. What remains of the left vector is $+d/2$ and of the
right vector $-d/2$: the difference and nothing else. The policy's text projection, a linear layer followed by a
LayerNorm, then scales that difference up to full size.

The next cell reads the stored vectors from the downloaded file and measures them: their cosine before centering, and
for each instruction its length, its component along the left-right direction, and the part across it.
"""

TEXT_RESULT = r"""
The raw vectors of the two training instructions point in almost the same direction, with a cosine near 1, while two
wordings of "left" are further apart than "left" and "right" are. After centering, the two training instructions sit
at the same distance on opposite sides of the left-right direction, which is exactly the signal the policy needs. The
two new wordings at the bottom are a warning for later: their vectors are long, almost all of their length points
across the left-right direction, and along it both are positive. To this policy, both of them say "left".

## Let the policy drive

Now the policy takes over. The next cell starts the policy server on the GPU and the simulator, then runs the first
episodes of the lesson's evaluation plan in the same order and with the same seeds: 5 episodes per goal with the
training instructions (seeds 10000 to 10009, the goals alternating left, right, left, ...), then 1 episode per goal
with the new wordings "pick up the block and move it to the left side" and "... to the right side". At every step the
simulator renders both cameras, sends the images and the state to the server, gets one action back and steps MuJoCo.
Each line below is one finished episode: the goal, the seed, whether it succeeded, the distance of the cube from that
goal in metres, and the goal the cube ended nearer to.
"""

FRAMES_TEXT = r"""
## What the policy sees

Before judging the outcome, look through the policy's eyes. These are the two camera images of the first episode at
five moments. The side camera shows the whole arm and the green cube, and the wrist camera looks down past the
gripper. No image shows where the goal is.
"""

VIDEO_TEXT = r"""
The arm reaches the cube within about half a second, grips it and lifts it, and by 0.8 seconds the cube is near the
goal height. The rest of the episode is about holding it in the right place.

## Watch three episodes

The animation plays the side camera of three episodes in real time: the training instruction for the left goal, the
training instruction for the right goal, and a new wording that asks for the right goal. Compare where the arm ends
up in each panel.
"""

TRACKS_TEXT = r"""
In the right-goal episode the arm holds the cube lower in the picture than in the left-goal episode. The third arm, told
in new words to go right, ends in the pose of the left-goal episode.

## Where the cube goes

The camera view hides depth, so here is the cube itself. The plot follows the centre of the cube through every
episode of this run: its sideways position on the left, where the left goal is at +0.09 m and the right goal at
-0.09 m, and its height on the right, where both goals are at 0.15 m. Solid lines are the training instructions and
dashed lines the new wordings; the colour is the goal that the instruction asked for.
"""

SUCCESS_TEXT = r"""
With the training instructions, each line rises to the goal of its own colour and stays there. The dashed lines rise
just as cleanly, but both go to the left: the dashed red line asked for the right goal.

## How often does it succeed?

A dozen episodes is a small sample, so the next cell reports each success rate with a 95 % Wilson interval, the usual
interval for a proportion from few trials, next to the repository's run of all 40 episodes of each set.
"""

WHAT_TEXT = r"""
With the training instructions every episode succeeds, in agreement with the repository's 40 of 40; ten episodes
alone can only show that the rate is above about 0.72, which is why the interval is wide. With the new wordings the
policy lifts the cube every time but carries it to the left whatever the sentence says, so it succeeds only when the
sentence asked for the left goal; in the repository's run the cube ended at the left goal in all 40 such episodes.

## What this shows and what it does not

A small diffusion head on two frozen encoders learns to lift the cube and to follow a one-word goal once the text
vectors are centred, and the published weights reproduce the repository's episodes. The run also shows the limit of
that fix. Centering removes what the two training sentences share, but a new wording moves the text vector much
further than the side word does, so the policy reads it by its overall shape, and both new wordings land on "left". A
text encoder whose vectors keep the side word, or training with many wordings per goal, would be needed. All of this
is simulation with one robot model, one table and one cube: no physical arm ran this policy.
"""

RESULT_TEXT = r"""
## Appendix: checks

The first check compares every episode of this run with the same episode of the repository's reference run, which ran
the lesson's full plan on one NVIDIA H200 NVL GPU. "same outcome" means the same success and the same nearer goal;
"cube difference" is the largest difference of the three cube coordinates at the last step. The reference stored the
cube position with 4 decimals, so 0.0 mm means equal to within 0.1 mm.
"""

DIFF_TEXT = r"""
A closed loop amplifies small numerical differences: a slightly different action moves the arm, which changes the
next images, which changes the next action. An exact match therefore needs the same arithmetic. The next cell writes
the facts of this run that decide it, among them the GPU, the OpenGL renderer and a SHA-256 of the first noise draws
of the diffusion head, to `nvla_out/run_summary.json`. Our test runs of this notebook found the following.

| Source of a difference | What our test runs found |
|---|---|
| GPU type | On an H200 NVL GPU, all 80 cube positions of the full plan were equal to the reference run. On V100 and A100 GPUs they differed by a few millimetres. In the full plan, 80 of 80 outcomes were equal on an A100 with 80 GB and 79 of 80 on an A100 with 40 GB, where the cube of one episode ended on the table instead of at the goal. |
| Noise generator | The diffusion head draws its noise from the PyTorch generator of the device. The SHA-256 of the first draws was equal on V100, A100 and H200 GPUs, and different on the CPU. |
| No GPU | RADIO and the policy run on the CPU, which rounds differently and has its own noise generator. The outcomes of the few CPU episodes were equal to the reference. |
| CPU type | MKL and the vectorized ATen kernels pick a code path for each instruction set, and the physics then differs. The client sets `MKL_CBWR=COMPATIBLE` and `ATEN_CPU_CAPABILITY=default`, as the lesson does. |
| Renderer | EGL on a GPU and Mesa on a CPU draw slightly different pixels, so RADIO sees other images. On A100 GPUs, EGL did not repeat the wrist camera image bit for bit, and some episodes changed from run to run. On the H200 NVL, and with Mesa on the CPU, all runs repeated bit for bit. |
| Packages | Another version of PyTorch or MuJoCo can change the numbers. The notebook installs the versions of the two lock files. |
"""

CLOSING = r"""
## Sources and licenses

| Part | Source | License |
|---|---|---|
| The lesson code in this notebook | `anatolicvs/intelligentmachinevision`, `vla/nemotron_vla/` and `tools/` | Apache-2.0 |
| The VLA weights `so101_state_centered/` | `anatolicvs/nemotron-vla-so101-metaworld` | Research or evaluation only: they need RADIO (`LICENSE.md` of the model) |
| The text vectors in the model file | NVIDIA Nemotron Nano 9B v2 | NVIDIA Open Model License |
| RADIO v2.5-B code and weights | `NVlabs/RADIO` `4ffaf15`, `nvidia/RADIO` `10f0448` | NVIDIA Source Code License for RADIO: non-commercial use |
| `models.py`: the `NemotronVLA` network | `keivalya/nemotron-vla` `2221539` | MIT |
| MuJoCo Playground | `google-deepmind/mujoco_playground` `997cf26` | Apache-2.0 |
| SO-101 model files | `google-deepmind/mujoco_menagerie` `526cc49`, `robotstudio_so101` | Apache-2.0 |

The notebook downloads each third-party part from its own source and holds no copy of third-party code. All results
come from simulation.
"""

FRAMES = r'''
import base64

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, Image as ShowImage, display

sys.path.insert(0, str(SRC))
from vla.nemotron_vla import pins  # goals, seconds per episode, success radius

THIS = json.loads((RUN_DIR / "deploy.json").read_text())
DT = pins.SO101_EVAL_SECONDS / THIS["steps_per_episode"]  # seconds per control step
FRAMES = np.load(RUN_DIR / "frames.npz")
first = THIS["instruction_sets"]["train"]["episodes"][0]
moments = [0, 20, 40, 75, THIS["steps_per_episode"] - 1]  # control steps
fig, axes = plt.subplots(2, len(moments), figsize=(2.0 * len(moments), 4.5), dpi=100)
for row, (key, name) in enumerate(((f"train_{first['goal']}_side", "side camera"),
                                   (f"train_{first['goal']}_wrist_cam", "wrist camera"))):
    for col, step in enumerate(moments):
        ax = axes[row, col]
        ax.imshow(FRAMES[key][step])
        ax.set_xticks([])
        ax.set_yticks([])
        if row == 0:
            ax.set_title(f"t = {step * DT:.1f} s", fontsize=9)
        if col == 0:
            ax.set_ylabel(name, fontsize=9)
fig.suptitle(f'episode 1, seed {first["seed"]}: "{first["instruction"]}"', fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "what_the_policy_sees.png")
plt.close(fig)
display(ShowImage(filename=str(OUT / "what_the_policy_sees.png")))
'''

VIDEO = r'''
from PIL import Image, ImageDraw

panels = [(key, label) for key, label in (("train_left_side", "train: left"), ("train_right_side", "train: right"),
                                         ("paraphrase_right_side", "new wording: right"))
          if key in FRAMES.files]
clips = [FRAMES[key][::3] for key, _ in panels]  # every third frame: 0.06 s apart, played back in real time
n = min(len(c) for c in clips)
pictures = []
for i in range(n):
    canvas = Image.new("RGB", (224 * len(clips), 244), "white")
    draw = ImageDraw.Draw(canvas)
    for j, ((_, label), clip) in enumerate(zip(panels, clips)):
        canvas.paste(Image.fromarray(clip[i]), (224 * j, 20))
        draw.text((224 * j + 6, 4), f"{label}   t = {3 * i * DT:.1f} s", fill="black")
    pictures.append(canvas)
gif = OUT / "so101_state_centered.gif"
pictures[0].save(gif, save_all=True, append_images=pictures[1:], duration=round(3000 * DT), loop=0, optimize=True)
print(f"{n} pictures, {gif.stat().st_size / 1e6:.1f} MB")
display(HTML(f'<img src="data:image/gif;base64,{base64.b64encode(gif.read_bytes()).decode()}">'))
'''

TRACKS = r'''
TRACKS = np.load(RUN_DIR / "cube_tracks.npz")
colors = {"left": "#2563eb", "right": "#dc2626"}
fig, (ax_y, ax_z) = plt.subplots(1, 2, figsize=(11.0, 3.9), dpi=100)
for set_name, block in THIS["instruction_sets"].items():
    for e in block["episodes"]:
        track = TRACKS[f"{set_name}_{e['episode']}"]
        t = np.arange(len(track)) * DT
        dashed = set_name == "paraphrase"
        style = dict(color=colors[e["goal"]], linestyle="--" if dashed else "-", linewidth=2.2 if dashed else 1.0,
                     alpha=0.9 if dashed else 0.7)
        ax_y.plot(t, track[:, 1], **style)
        ax_z.plot(t, track[:, 2], **style)
for goal, (x, y, z) in pins.SO101_GOALS.items():
    ax_y.axhline(y, color=colors[goal], linestyle=":", linewidth=1)
    ax_y.text(5.95, y + 0.012, f"{goal} goal", color=colors[goal], fontsize=8, ha="right")
ax_z.axhline(pins.SO101_GOALS["left"][2], color="gray", linestyle=":", linewidth=1)
ax_z.text(5.95, pins.SO101_GOALS["left"][2] + 0.012, "goal height", color="gray", fontsize=8, ha="right")
ax_y.set(xlabel="time (s)", ylabel="cube y (m)", title="sideways: left is positive")
ax_z.set(xlabel="time (s)", ylabel="cube height z (m)", title="height")
handles = [matplotlib.lines.Line2D([], [], color=colors["left"], label="training instruction: left"),
           matplotlib.lines.Line2D([], [], color=colors["right"], label="training instruction: right"),
           matplotlib.lines.Line2D([], [], color="black", linestyle="--", linewidth=2, label="new wording (colour: goal asked for)")]
ax_z.legend(handles=handles, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "cube_tracks.png")
plt.close(fig)
display(ShowImage(filename=str(OUT / "cube_tracks.png")))
for set_name, block in THIS["instruction_sets"].items():
    for e in block["episodes"]:
        track = TRACKS[f"{set_name}_{e['episode']}"]
        lifted = np.flatnonzero(track[:, 2] > track[0, 2] + 0.05)
        print(f"{set_name:10s} episode {e['episode']}: goal asked {e['goal']:5s}, cube ends nearer {e['nearest']:5s}, "
              f"final y {track[-1, 1]:+.3f} m, z {track[-1, 2]:.3f} m, lifted 5 cm after "
              + (f"{lifted[0] * DT:.2f} s" if len(lifted) else "never"))
'''

SUCCESS = r'''
def wilson(k, n, z=1.959964):
    """95 % Wilson score interval of k successes in n trials."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


for set_name, label in (("train", "training instructions"), ("paraphrase", "new wordings")):
    if set_name not in THIS["instruction_sets"]:
        continue
    mine = THIS["instruction_sets"][set_name]["episodes"]
    full = REFERENCE["instruction_sets"][set_name]["episodes"]
    k, n = sum(e["success"] for e in mine), len(mine)
    k_ref, n_ref = sum(e["success"] for e in full), len(full)
    print(f"{label}:")
    print(f"  this run:          {k}/{n} successes, 95 % interval {wilson(k, n)[0]:.2f} to {wilson(k, n)[1]:.2f}; "
          f"cube nearer the left goal in {sum(e['nearest'] == 'left' for e in mine)}/{n}")
    print(f"  repository, all {n_ref}: {k_ref}/{n_ref} successes, 95 % interval {wilson(k_ref, n_ref)[0]:.2f} to "
          f"{wilson(k_ref, n_ref)[1]:.2f}; cube nearer the left goal in {sum(e['nearest'] == 'left' for e in full)}/{n_ref}")
'''

SETTINGS = r'''
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import time

T0 = time.time()
TIMES = {}
ON_KAGGLE = pathlib.Path("/kaggle/working").is_dir()
WORK = pathlib.Path(os.environ.get("NVLA_WORK") or ("/tmp/nvla" if ON_KAGGLE else "nvla_work")).resolve()
OUT = pathlib.Path(os.environ.get("NVLA_OUT") or "nvla_out").resolve()
SRC = pathlib.Path("__SOURCE__").resolve()          # the %%writefile cells write the lesson files here
DATA = WORK / "data"                                # NEMOTRON_VLA_ROOT of the lesson code: models and hub files
DEVICE = os.environ.get("NVLA_DEVICE", "auto")
TRAIN_PER_GOAL = os.environ.get("NVLA_TRAIN_PER_GOAL")
PARAPHRASE_PER_GOAL = int(os.environ.get("NVLA_PARAPHRASE_PER_GOAL", "1"))

PINS = __PINS__

for folder in (WORK, OUT, DATA):
    folder.mkdir(parents=True, exist_ok=True)
free_gb = shutil.disk_usage(WORK).free / 1e9
print(f"Python {platform.python_version()} on {platform.machine()}, {os.cpu_count()} cores; Kaggle: {ON_KAGGLE}")
print(f"work folder: {WORK} ({free_gb:.0f} GB free); output folder: {OUT}")
if free_gb < 25:
    print("WARNING: less than 25 GB free in the work folder. Set NVLA_WORK to a larger disk.")
'''

INSTALL = r'''
ENV = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
ENV.update(PYTHONNOUSERSITE="1", UV_PYTHON_INSTALL_DIR=str(WORK / "uv_python"), UV_NO_PROGRESS="1", NO_COLOR="1",
           UV_CACHE_DIR=os.environ.get("UV_CACHE_DIR") or str(WORK / "uv_cache"))


SHOW_COMMANDS = True  # the setup cells print each command; the story cells below switch this off


def run(args, cwd=None, env=None, capture=False, show=None):
    """Run one command and return its standard output. Print the end of its output when it fails."""
    if show if show is not None else SHOW_COMMANDS:
        shown = ["<script>" if "\n" in str(a) else str(a).replace(str(WORK), "$WORK").replace(str(SRC), "lesson_src")
                 for a in args]
        print("$", " ".join(shown)[:300], flush=True)
    done = subprocess.run([str(a) for a in args], cwd=cwd, env=env or ENV, text=True, capture_output=True)
    if done.returncode != 0:
        print(done.stdout[-4000:], done.stderr[-4000:])
        raise RuntimeError(f"exit status {done.returncode}: {args[0]} {args[1] if len(args) > 1 else ''}")
    if not capture:
        lines = [line for line in done.stdout.splitlines() if line.strip()]
        print("\n".join(lines[-12:]) if lines else "", end="\n" if lines else "", flush=True)
    return done.stdout


def git_at(url, commit, dest, sparse=None, checkout=True):
    """Fetch one commit of a GitHub repository (depth 1). `sparse`: check out only this folder."""
    dest = pathlib.Path(dest)
    if (dest / ".git").is_dir() and run(["git", "-C", dest, "rev-parse", "FETCH_HEAD"], capture=True, show=False).strip() == commit:
        return
    shutil.rmtree(dest, ignore_errors=True)
    run(["git", "init", "-q", dest])
    run(["git", "-C", dest, "remote", "add", "origin", url])
    if sparse:
        run(["git", "-C", dest, "sparse-checkout", "set", sparse])
    extra = [] if checkout else ["--filter=blob:none"]
    run(["git", "-C", dest, "fetch", "-q", "--depth", "1", *extra, "origin", commit])
    if checkout:
        run(["git", "-C", dest, "checkout", "-q", "FETCH_HEAD"])


t = time.time()
UV = WORK / "uv" / "bin" / "uv"
if not UV.exists():
    run([sys.executable, "-m", "pip", "install", "-q", "--no-warn-script-location", "--target", WORK / "uv",
         f"uv=={PINS['uv']}"], env=dict(ENV, PIP_DISABLE_PIP_VERSION_CHECK="1"))
print(run([UV, "--version"], capture=True).strip())

# Client: MuJoCo Playground at the commit of the lesson, with its own lock file.
PG = WORK / "playground_src"
git_at(PINS["playground"]["url"], PINS["playground"]["commit"], PG)
run([UV, "sync", "--frozen", "--managed-python", "--python", PINS["python"], "--extra", PINS["playground"]["extra"]],
    cwd=PG)
PG_PY = PG / ".venv" / "bin" / "python"

# The SO-101 model files. Playground reads them from <playground_src>/../mujoco_menagerie.
git_at(PINS["menagerie"]["url"], PINS["menagerie"]["commit"], WORK / "mujoco_menagerie", sparse=PINS["menagerie"]["folder"])

# Server: the exact wheels of the lesson lock file, each with its SHA-256.
SERVE_ENV = WORK / "serve_venv"
SERVE_PY = SERVE_ENV / "bin" / "python"
requirements = WORK / "serve-requirements.txt"
requirements.write_text(SERVE_REQUIREMENTS)
if not SERVE_PY.exists():
    run([UV, "venv", "-q", "--managed-python", "--python", PINS["python"], SERVE_ENV])
run([UV, "pip", "install", "-q", "--python", SERVE_PY, "--no-deps", "--require-hashes", "-r", requirements])
TIMES["install_s"] = round(time.time() - t, 1)
print(f"environments ready in {TIMES['install_s']} s")
SHOW_COMMANDS = False
'''

VERSIONS = r'''
versions = {}
for name, python in (("client", PG_PY), ("server", SERVE_PY)):
    listed = json.loads(run([UV, "pip", "list", "--format", "json", "--python", python], capture=True, show=False))
    versions[name] = {"python": run([python, "-c", "import platform; print(platform.python_version())"],
                                    capture=True, show=False).strip(), "packages": {p["name"]: p["version"] for p in listed}}
(OUT / "versions.json").write_text(json.dumps(versions, indent=1) + "\n")
KEY = ("torch", "torchvision", "mujoco", "mujoco-warp", "warp-lang", "numpy", "rsl-rl-lib", "timm", "safetensors",
       "huggingface-hub", "einops", "pillow", "pyopengl")
for name, record in versions.items():
    found = {k: v for k, v in record["packages"].items() if k.lower() in KEY}
    print(f"{name}: Python {record['python']}, {len(record['packages'])} packages:",
          ", ".join(f"{k} {v}" for k, v in sorted(found.items())))
'''

MAKEDIRS = r'''
for path in __FILES__:
    (SRC / path).parent.mkdir(parents=True, exist_ok=True)
for path in __EMPTY__:          # empty files of the repository: a %%writefile cell cannot write an empty file
    (SRC / path).write_text("")
print("folders for the lesson code: ready")
'''

DOWNLOAD = r'''
t = time.time()
LESSON_ENV = dict(ENV, PYTHONPATH=str(SRC), NEMOTRON_VLA_ROOT=str(DATA), PYTHONDONTWRITEBYTECODE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", HF_HOME=os.environ.get("HF_HOME") or str(WORK / "hf_home"))
FETCH = """
import hashlib, json, sys
from huggingface_hub import snapshot_download
from vla.nemotron_vla import fetch, pins
hub = json.loads(sys.argv[1])
folder = snapshot_download(hub["repo"], revision=hub["revision"], allow_patterns=[hub["folder"] + "/*"],
                           local_dir=str(pins.path("hub")))
for name, want in hub["sha256"].items():
    got = fetch.sha256_file(pins.path("hub", name))
    assert got == want, f"{name}: sha256 {got} != {want}"
    print(f"{name}: sha256 {got[:16]}... OK")
manifest = {"radio_code": fetch.fetch_radio_code(), "radio_weights": fetch.fetch_radio_weights(),
            # serve.py calls fetch.verify(). The text vectors are in the model file, so the list of Nemotron files is empty.
            "nemotron": {"path": "models/nemotron", "revision": pins.NEMOTRON["revision"], "files": {},
                         "note": "not downloaded: the model file holds the text vectors"}}
fetch.MANIFEST.write_text(json.dumps(manifest, indent=1) + "\\n")
fetch.verify()
print("RADIO code", manifest["radio_code"]["commit"][:12], "tree sha256", manifest["radio_code"]["tree_sha256"][:16], "OK")
print("RADIO weights", manifest["radio_weights"]["size"], "bytes, sha256", manifest["radio_weights"]["sha256"][:16], "OK")
"""
run([SERVE_PY, "-c", FETCH, json.dumps(PINS["hub"])], env=LESSON_ENV)

# models.py of upstream: one commit of GitHub, read with `git show` by upstream.py.
UPSTREAM_DIR = SRC / "third_party" / "nemotron-vla"
git_at(PINS["upstream"]["url"], PINS["upstream"]["commit"], UPSTREAM_DIR, checkout=False)
CHECK_UPSTREAM = """
import json, sys
from vla.nemotron_vla import upstream
want = sys.argv[1]
got = upstream.models().SOURCE_SHA256
config = json.load(open(sys.argv[2]))
assert got == want == config["upstream_models_sha256"], (got, want, config["upstream_models_sha256"])
print("upstream models.py sha256", got[:16], "... OK, equal to config.json")
"""
run([SERVE_PY, "-c", CHECK_UPSTREAM, PINS["upstream"]["models_sha256"],
     DATA / "hub" / PINS["hub"]["folder"] / "config.json"], env=LESSON_ENV)
tree = run([PG_PY, "-c", "import sys, pathlib; sys.path.insert(0, sys.argv[1]); from vla.nemotron_vla import fetch; "
            "print(fetch.tree_digest(pathlib.Path(sys.argv[2])))", SRC, WORK / "mujoco_menagerie" /
            PINS["menagerie"]["folder"]], env=dict(ENV, PYTHONDONTWRITEBYTECODE="1"), capture=True).strip()
assert tree == PINS["menagerie"]["tree_sha256"], f"menagerie tree {tree} != {PINS['menagerie']['tree_sha256']}"
print("menagerie", PINS["menagerie"]["folder"], "tree sha256", tree[:16], "... OK")
TIMES["download_s"] = round(time.time() - t, 1)
print(f"downloads and checks: {TIMES['download_s']} s")
'''

TEXT_CHECK = r'''
VECTORS = """
import json, sys
import numpy as np
from safetensors.numpy import load_file
folder = sys.argv[1]
config = json.load(open(folder + "/config.json"))
arrays = load_file(folder + "/model.safetensors")
centered, center = arrays["text_emb"], arrays["text_center"]
raw = centered + center
cosine = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
side = (centered[0] - centered[1]) / np.linalg.norm(centered[0] - centered[1])   # unit vector: right -> left
rows = []
for i, text in enumerate(config["texts"]):
    length = float(np.linalg.norm(centered[i]))
    along = float(centered[i] @ side)
    rows.append({"text": text, "length": length, "along_left": along, "across": float(np.sqrt(max(length**2 - along**2, 0)))})
print(json.dumps({"cosine_raw_left_right": cosine(raw[0], raw[1]), "cosine_raw_left_paraphrase_left": cosine(raw[0], raw[2]),
                  "rows": rows}))
"""
stats = json.loads(run([SERVE_PY, "-c", VECTORS, DATA / "hub" / PINS["hub"]["folder"]], env=LESSON_ENV,
                       capture=True).strip().splitlines()[-1])
print(f"cosine of the raw text vectors, left and right training instruction: {stats['cosine_raw_left_right']:.4f}")
print(f"cosine of the raw text vectors, two wordings of 'left':            {stats['cosine_raw_left_paraphrase_left']:.4f}")
print(f"\n{'instruction':50s} {'length':>8s} {'along left':>11s} {'across':>8s}")
for row in stats["rows"]:
    print(f"{row['text']:50s} {row['length']:8.3f} {row['along_left']:+11.3f} {row['across']:8.3f}")
'''

REFERENCE_CELL = r'''
REFERENCE = json.loads(__REFERENCE__)
RUN_ON_GPU = None


def plan(train_per_goal, paraphrase_per_goal):
    """(set, episode index) of the episodes that the client runs, in its order."""
    return ([("train", i) for i in range(2 * train_per_goal)] +
            [("paraphrase", i) for i in range(2 * paraphrase_per_goal)])


def reference_row(set_name, index):
    return REFERENCE["instruction_sets"][set_name]["episodes"][index]


print(REFERENCE["source"])
print(f"\n{'set':10s} {'ep':>3s} {'goal':5s} {'seed':>5s} {'cube x, y, z (m)':>24s} {'dist':>6s} {'nearest':7s} success")
for set_name, index in plan(5, 1):
    r = reference_row(set_name, index)
    cube = ", ".join(f"{v:.4f}" for v in r["cube"])
    print(f"{set_name:10s} {index:3d} {r['goal']:5s} {r['seed']:5d} {cube:>24s} {r['dist'][r['goal']]:6.3f} "
          f"{r['nearest']:7s} {r['success']}")
'''

RUN = r'''
# 1. The device of the server. A GPU counts only when this PyTorch build can run a kernel on it.
PROBE = """
import hashlib, json, os, platform, torch
usable, name = False, None
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    try:
        usable = bool((torch.zeros(2, device="cuda") + 1).sum().item() == 2)
    except Exception:
        usable = False
device = os.environ["WANT"] if os.environ["WANT"] != "auto" else ("cuda" if usable else "cpu")
torch.manual_seed(10000)   # the first draws of the diffusion head in the first episode (models.py, sample)
noise = torch.cat([torch.randn(1, 6, device=device) for _ in range(21)]).cpu().numpy().tobytes()
cpu = next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), platform.processor())
print(json.dumps({"torch": torch.__version__, "cuda_usable": usable, "gpu": name, "device": device, "cpu": cpu,
                  "noise_sha256": hashlib.sha256(noise).hexdigest()}))
"""
server_info = json.loads(run([SERVE_PY, "-c", PROBE], env=dict(LESSON_ENV, WANT=DEVICE), capture=True).splitlines()[-1])
RUN_ON_GPU = server_info["device"] == "cuda"
train_per_goal = int(TRAIN_PER_GOAL) if TRAIN_PER_GOAL else (5 if RUN_ON_GPU else 1)
print(f"policy server: PyTorch {server_info['torch']} on {server_info['device']}"
      + (f" ({server_info['gpu']})" if server_info["device"] == "cuda" else f" ({server_info['cpu']})"))

# 2. The renderer of the client: EGL first; OSMesa when EGL fails (a machine without a GPU).
RENDER = """
import json, mujoco
model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 1"/><geom size=".1"/></worldbody></mujoco>')
renderer = mujoco.Renderer(model, 64, 64)
renderer.update_scene(mujoco.MjData(model))
image = renderer.render()
from OpenGL import GL
print(json.dumps({"renderer": GL.glGetString(GL.GL_RENDERER).decode(), "gl": GL.glGetString(GL.GL_VERSION).decode()}))
"""
render_info = None
for backend in ("egl", "osmesa"):
    probe_env = dict(ENV, MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend)
    done = subprocess.run([str(PG_PY), "-c", RENDER], env=probe_env, capture_output=True, text=True)
    if done.returncode != 0 and backend == "osmesa" and os.geteuid() == 0 and shutil.which("apt-get"):
        print("OSMesa is missing: install libosmesa6 with apt-get")
        subprocess.run("apt-get -qq update && apt-get -qq install -y libosmesa6", shell=True, check=False)
        done = subprocess.run([str(PG_PY), "-c", RENDER], env=probe_env, capture_output=True, text=True)
    if done.returncode == 0:
        render_info = dict(json.loads(done.stdout.strip().splitlines()[-1]), backend=backend)
        break
    print(f"MUJOCO_GL={backend} does not work here:", done.stderr.strip().splitlines()[-1:])
if render_info is None:
    raise RuntimeError("No renderer works: neither EGL nor OSMesa.")
print(f"camera renderer: {render_info['backend']}, {render_info['renderer']}")

# 3. The server and the client, as the lesson pipeline runs them.
RUN_DIR = OUT / "deploy"
shutil.rmtree(RUN_DIR, ignore_errors=True)
RUN_DIR.mkdir(parents=True)
port_file = RUN_DIR / "serve.port"
CPU_SETTINGS = {"MKL_CBWR": "COMPATIBLE", "ATEN_CPU_CAPABILITY": "default"}   # as slurms/nemotron_vla.sh sets them
client_env = dict(LESSON_ENV, MUJOCO_GL=render_info["backend"], PYOPENGL_PLATFORM=render_info["backend"], **CPU_SETTINGS)
# On the GPU the server gets the settings of the lesson pipeline. On the CPU they would make RADIO very slow, so the
# CPU server runs without them: its numbers then depend on the CPU type (section 7).
server_env = dict(LESSON_ENV, CUBLAS_WORKSPACE_CONFIG=":4096:8", HF_HUB_OFFLINE="1",
                  **(CPU_SETTINGS if RUN_ON_GPU else {}))
t = time.time()
with open(RUN_DIR / "serve.log", "w") as serve_log:
    server = subprocess.Popen([str(SERVE_PY), "-m", "vla.nemotron_vla.serve", "--checkpoint",
                               str(DATA / "hub" / PINS["hub"]["folder"]), "--port-file", str(port_file),
                               "--device", server_info["device"]], cwd=WORK, env=server_env,
                              stdout=serve_log, stderr=subprocess.STDOUT)
client = subprocess.Popen([str(PG_PY), "-m", "vla.nemotron_vla.kaggle.deploy_subset", "--port-file", str(port_file),
                           "--out", str(RUN_DIR), "--train", str(train_per_goal),
                           "--paraphrase", str(PARAPHRASE_PER_GOAL), "--wait", "900"],
                          cwd=WORK, env=client_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
with open(RUN_DIR / "client.log", "w") as client_log:
    for line in client.stdout:
        client_log.write(line)
        client_log.flush()
        if line.startswith("[deploy]") and " -> " not in line:  # the last line names a file: no news for the reader
            print(line, end="", flush=True)
client_status = client.wait()
try:
    server_status = server.wait(timeout=120)
except subprocess.TimeoutExpired:
    server.kill()
    server_status = "killed"
TIMES["episodes_s"] = round(time.time() - t, 1)
print((RUN_DIR / "serve.log").read_text().strip().splitlines()[-1])
if client_status != 0 or server_status != 0:
    print((RUN_DIR / "client.log").read_text()[-3000:], (RUN_DIR / "serve.log").read_text()[-3000:])
    raise RuntimeError(f"client exit status {client_status}, server exit status {server_status}")
print(f"server and client: {TIMES['episodes_s']} s")
'''

RESULT = r'''
from IPython.display import Markdown, display

THIS = json.loads((RUN_DIR / "deploy.json").read_text())
rows, compared = [], []
for set_name, block in THIS["instruction_sets"].items():
    for r in block["episodes"]:
        ref = reference_row(set_name, r["episode"])
        assert (ref["goal"], ref["seed"], ref["instruction"]) == (r["goal"], r["seed"], r["instruction"])
        same = (r["success"], r["nearest"]) == (ref["success"], ref["nearest"])
        delta_mm = 1000 * max(abs(a - b) for a, b in zip(r["cube"], ref["cube"]))
        compared.append({"set": set_name, "episode": r["episode"], "goal": r["goal"], "seed": r["seed"],
                         "success": r["success"], "nearest": r["nearest"], "cube": r["cube"],
                         "reference_success": ref["success"], "reference_nearest": ref["nearest"],
                         "reference_cube": ref["cube"], "same_outcome": same, "cube_difference_mm": round(delta_mm, 1),
                         "physics_digest": r["physics_digest"], "seconds": r["seconds"]})
        rows.append(f"| {set_name} | {r['episode']} | {r['goal']} | {r['seed']} | {r['dist'][r['goal']]:.3f} | "
                    f"{r['nearest']} | {r['success']} | {ref['dist'][ref['goal']]:.3f} | {ref['nearest']} | "
                    f"{ref['success']} | {'yes' if same else '**no**'} | {delta_mm:.1f} |")
head = ("| set | episode | goal | seed | distance (m) | nearest | success | reference: distance | reference: nearest | "
        "reference: success | same outcome | cube difference (mm) |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
display(Markdown(head + "\n".join(rows)))

summary = {}
for set_name, block in THIS["instruction_sets"].items():
    mine = [c for c in compared if c["set"] == set_name]
    summary[set_name] = {"episodes": len(mine), "success": sum(c["success"] for c in mine),
                         "cluster_success": sum(c["reference_success"] for c in mine),
                         "same_outcome": sum(c["same_outcome"] for c in mine),
                         "cube_equal_to_0.1_mm": sum(c["cube_difference_mm"] == 0.0 for c in mine),
                         "largest_cube_difference_mm": max(c["cube_difference_mm"] for c in mine),
                         "cube_at_left_goal": sum(c["nearest"] == "left" for c in mine)}
for set_name, s in summary.items():
    print(f"{set_name:10s} success {s['success']}/{s['episodes']} (reference {s['cluster_success']}/{s['episodes']}); "
          f"same outcome {s['same_outcome']}/{s['episodes']}; cube equal to 0.1 mm {s['cube_equal_to_0.1_mm']}/"
          f"{s['episodes']}; largest cube difference {s['largest_cube_difference_mm']} mm; "
          f"cube at the left goal {s['cube_at_left_goal']}/{s['episodes']}")
_ = (OUT / "comparison.json").write_text(json.dumps({"summary": summary, "episodes": compared}, indent=1) + "\n")
'''

SUMMARY = r'''
TIMES["total_s"] = round(time.time() - T0, 1)
run_summary = {"device": server_info["device"], "gpu": server_info["gpu"], "cpu": server_info["cpu"],
               "cores": os.cpu_count(), "renderer": render_info["renderer"], "render_backend": render_info["backend"],
               "server_torch": server_info["torch"], "noise_sha256": server_info["noise_sha256"],
               "kaggle": ON_KAGGLE, "user_is_root": os.geteuid() == 0, "python_kernel": platform.python_version(),
               "plan": {"train_per_goal": train_per_goal, "paraphrase_per_goal": PARAPHRASE_PER_GOAL},
               "times_s": TIMES, "summary": summary,
               "server_ms_per_action": (RUN_DIR / "serve.log").read_text().strip().splitlines()[-1]}
(OUT / "run_summary.json").write_text(json.dumps(run_summary, indent=1) + "\n")
print(json.dumps(run_summary, indent=1))
print("\nthis run reproduces the outcomes of the reference run:",
      all(s["same_outcome"] == s["episodes"] for s in summary.values()))
'''


def pins_literal() -> str:
    pins = {"uv": UV_VERSION, "python": PYTHON, "hub": HUB,
            "upstream": dict(UPSTREAM, commit=_lesson_pin("UPSTREAM_COMMIT")),
            "playground": dict(PLAYGROUND, commit=_lesson_pin("PLAYGROUND_COMMIT")), "menagerie": MENAGERIE}
    return json.dumps(pins, indent=1)


def _lesson_pin(name: str) -> str:
    match = re.search(rf'^{name} = "([0-9a-f]{{40}})"', (REPO / "vla/nemotron_vla/pins.py").read_text(), re.M)
    if not match:
        raise SystemExit(f"[build] {name} not found in vla/nemotron_vla/pins.py")
    return match.group(1)


RUN_LABELS = {"gpu_user": "GPU plan", "gpu_root": "GPU plan, USER=root", "gpu_repeat": "GPU plan again",
              "gpu_full": "full plan", "gpu_dev_warm_cache": "GPU plan, environments already installed",
              "cpu_user": "CPU plan", "cpu_root": "CPU plan, USER=root"}


def local_test_text() -> str:
    """The table of our local test runs, from proof/proof.json (empty before the first --collect)."""
    if not PROOF.exists():
        return ""
    proof = json.loads(PROOF.read_text())
    lines = ["", "Our test runs, each with `jupyter nbconvert --execute` in an empty folder (source: `proof/proof.json`). "
             "Runs before this revision of the notebook ran the same evaluation code with the older text. Runs of one "
             "test job ran at the same time on one machine and shared its CPU cores and GPUs, so their minutes are "
             "longer than for one run alone.", "",
             "| Device | Run | Episodes (training, new wording) | Same outcome as the reference | Cube equal to 0.1 mm | "
             "Minutes |", "|---|---|---|---|---|---|"]
    for run in proof["runs"]:
        s = run["summary"]
        same = " + ".join(f"{s[k]['same_outcome']}/{s[k]['episodes']}" for k in ("train", "paraphrase") if k in s)
        equal = " + ".join(f"{s[k]['cube_equal_to_0.1_mm']}/{s[k]['episodes']}" for k in ("train", "paraphrase") if k in s)
        device = run["device_label"].replace("CPU: ", "CPU, ")
        kind = run["name"].split(" (")[0]
        label = RUN_LABELS.get(kind, kind)
        lines.append(f"| {device} | {label} | {2 * run['plan']['train_per_goal']}, {2 * run['plan']['paraphrase_per_goal']} | "
                     f"{same} | {equal} | {run['minutes']} |")
    lines += ["", "The physics digest of an episode is the SHA-256 of all its observations and actions. Runs on the "
              "same device and renderer repeated these episodes bit for bit:", ""]
    for group in proof.get("repeat_groups", []):
        differing = f" (differ: {', '.join(group['differing'])})" if group["differing"] else ""
        lines.append(f"- {group['device']}: {len(group['runs'])} runs, {group['equal_in_all_runs']} of "
                     f"{group['common_episodes']} shared episodes equal{differing}")
    return "\n".join(lines)


def empty_files() -> list[str]:
    return [path for path in CARRIED if not (REPO / path).read_text()]


def writefile(path: str) -> tuple[str, str]:
    return "code", f"%%writefile {SOURCE_FOLDER}/{path}\n" + (REPO / path).read_text()


def reference_literal() -> str:
    reference = json.loads(REFERENCE.read_text())
    reference["what"] = ("Per-episode outcomes of the SO-101 deployment of so101_state_centered in the lesson run: "
                         "so101_sim.py deploy, 20 episodes for each goal and each instruction set, 300 steps each.")
    reference["source"] = ("deploy.json of the lesson run (README section 10), one NVIDIA H200 NVL GPU, AMD EPYC 9555 "
                           "CPU, MUJOCO_GL=egl, MKL_CBWR=COMPATIBLE, ATEN_CPU_CAPABILITY=default")
    return repr(json.dumps(reference, separators=(",", ":")))


HIDE_ALL = {"_kg_hide-input": True, "_kg_hide-output": True, "jupyter": {"source_hidden": True, "outputs_hidden": True}}
HIDE_INPUT = {"_kg_hide-input": True, "jupyter": {"source_hidden": True}}


def run_minutes() -> str:
    """The run time of the GPU plan in our test runs, from proof/proof.json, for the intro."""
    if not PROOF.exists():
        return "about 10 to 15 minutes"
    minutes = [run["minutes"] for run in json.loads(PROOF.read_text())["runs"]
               if run["name"].startswith(("gpu_user", "gpu_root", "gpu_repeat"))]
    return f"{min(minutes):.0f} to {max(minutes):.0f} minutes" if minutes else "about 10 to 15 minutes"


def cells() -> list[tuple[str, str, dict]]:
    """(kind, text, metadata) of each cell. Plumbing is hidden on Kaggle; the story cells are visible."""
    settings = SETTINGS.replace("__SOURCE__", SOURCE_FOLDER).replace("__PINS__", pins_literal())
    install = "SERVE_REQUIREMENTS = " + repr(requirements_text()) + "\n" + INSTALL
    makedirs = MAKEDIRS.replace("__FILES__", json.dumps(list(CARRIED))).replace("__EMPTY__", json.dumps(empty_files()))
    out = [("markdown", INTRO.replace("__RUN_MINUTES__", run_minutes()), {}), ("markdown", SETUP_TEXT, {}),
           ("code", settings, HIDE_INPUT), ("code", install, HIDE_ALL), ("code", VERSIONS, HIDE_ALL),
           ("code", makedirs, HIDE_ALL),
           *[(*writefile(path), HIDE_ALL) for path in CARRIED if path not in empty_files()],
           ("code", REFERENCE_CELL.replace("__REFERENCE__", reference_literal()), HIDE_ALL),
           ("markdown", TASK_TEXT, {}), ("code", DOWNLOAD, HIDE_INPUT),
           ("markdown", TEXT_PROBLEM, {}), ("code", TEXT_CHECK, {}), ("markdown", TEXT_RESULT, {}),
           ("code", RUN, HIDE_INPUT), ("markdown", FRAMES_TEXT, {}), ("code", FRAMES, {}),
           ("markdown", VIDEO_TEXT, {}), ("code", VIDEO, {}), ("markdown", TRACKS_TEXT, {}), ("code", TRACKS, {}),
           ("markdown", SUCCESS_TEXT, {}), ("code", SUCCESS, {}), ("markdown", WHAT_TEXT, {}),
           ("markdown", RESULT_TEXT, {}), ("code", RESULT, {}), ("markdown", DIFF_TEXT + local_test_text(), {}),
           ("code", SUMMARY, {}), ("markdown", CLOSING, {})]
    return [(kind, text.strip("\n") + ("\n" if text.startswith("%%writefile") else ""), meta)
            for kind, text, meta in out]


def build() -> dict:
    """The notebook as a dict in the nbformat 4 form, without outputs."""
    notebook_cells = []
    for index, (kind, text, meta) in enumerate(cells()):
        cell = {"cell_type": kind, "id": f"cell-{index:02d}", "metadata": dict(meta),
                "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        notebook_cells.append(cell)
    return {"cells": notebook_cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def kernel_metadata() -> dict:
    """kernel-metadata.json of the Kaggle CLI: a public GPU notebook of the account, with internet."""
    return {"id": f"{KAGGLE_USER}/{SLUG}", "title": TITLE, "code_file": f"{SLUG}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": "false", "enable_gpu": "true", "enable_tpu": "false",
            "enable_internet": "true", "machine_shape": "NvidiaTeslaT4", "dataset_sources": [],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}


def outputs() -> dict[str, str]:
    """{file name in notebooks/: text}."""
    return {f"{SLUG}.ipynb": json.dumps(build(), indent=1, ensure_ascii=False) + "\n",
            "kernel-metadata.json": json.dumps(kernel_metadata(), indent=2) + "\n"}


def carried_files(path: pathlib.Path, empty: bool = False) -> dict[str, str]:
    """{repository path: text} of the %%writefile cells of a notebook file; with `empty`, also the empty files."""
    carried = {}
    for cell in json.loads(path.read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith("%%writefile"):
            first, _, body = source.partition("\n")
            carried[first.split(f"{SOURCE_FOLDER}/", 1)[1].strip()] = body
        elif empty and cell["cell_type"] == "code" and "for path in" in source and "write_text(\"\")" in source:
            listed = re.search(r"^for path in (\[.*?\]):  +# empty files", source, re.M)
            carried.update({file: "" for file in json.loads(listed.group(1))} if listed else {})
    return carried


def stale_files(path: pathlib.Path | None = None) -> list[str]:
    """The carried files whose text in the notebook differs from the repository file. Empty: up to date."""
    path = path or NOTEBOOKS / f"{SLUG}.ipynb"
    if not path.exists():
        return ["(no notebook)"]
    carried = carried_files(path, empty=True)
    return [file for file in CARRIED if carried.get(file) != (REPO / file).read_text()]


def markdown() -> str:
    return "\n\n".join(text for kind, text, _ in cells() if kind == "markdown") + "\n"


def collect(runs: list[str]) -> dict:
    """proof.json from executed runs: each RUN folder holds run.ipynb (executed) and nvla_out/."""
    out = {"what": "Local runs of the notebook with jupyter nbconvert --execute; numbers from nvla_out/ of each run.",
           "runs": []}
    for folder in map(pathlib.Path, runs):
        summary = json.loads((folder / "nvla_out/run_summary.json").read_text())
        comparison = json.loads((folder / "nvla_out/comparison.json").read_text())
        meta = json.loads((folder / "run_meta.json").read_text())
        out["runs"].append({
            "name": meta["name"], "slurm_job": meta.get("slurm_job"), "user_is_root": summary["user_is_root"],
            "device_label": summary["gpu"] if summary["device"] == "cuda" else f"CPU: {summary['cpu']}",
            "renderer_label": summary["renderer"], "render_backend": summary["render_backend"],
            "server_torch": summary["server_torch"], "noise_sha256": summary["noise_sha256"], "cpu": summary["cpu"],
            "cores": summary["cores"], "plan": summary["plan"], "times_s": summary["times_s"],
            "minutes": round(meta["wall_s"] / 60, 1), "wall_s": meta["wall_s"], "summary": summary["summary"],
            "server_ms_per_action": summary["server_ms_per_action"],
            "episodes": [{k: e[k] for k in ("set", "episode", "goal", "seed", "success", "nearest", "cube",
                                             "reference_cube", "same_outcome", "cube_difference_mm", "physics_digest",
                                             "seconds")} for e in comparison["episodes"]]})
    names = [run["name"] for run in out["runs"]]
    for run in out["runs"]:                      # the same run name in two jobs: add the job
        if names.count(run["name"]) > 1:
            run["name"] = f"{run['name']} (job {run['slurm_job']})"
    # Bit-for-bit repeat: runs on the same device and renderer, episodes (set, index) that all of them ran.
    groups = {}
    for run in out["runs"]:
        groups.setdefault((run["device_label"], run["renderer_label"]), []).append(run)
    out["repeat_groups"] = []
    for (device, renderer), runs_of_group in groups.items():
        if len(runs_of_group) < 2:
            continue
        digests = [{(e["set"], e["episode"]): e["physics_digest"] for e in run["episodes"]} for run in runs_of_group]
        common = sorted(set.intersection(*(set(d) for d in digests)))
        equal = [k for k in common if len({d[k] for d in digests}) == 1]
        out["repeat_groups"].append({"device": device, "renderer": renderer,
                                     "runs": [run["name"] for run in runs_of_group], "common_episodes": len(common),
                                     "equal_in_all_runs": len(equal),
                                     "differing": [f"{s} {i}" for s, i in common if (s, i) not in equal]})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 when notebooks/ differs from a new build")
    parser.add_argument("--stage", metavar="DIR", help="also write DIR/<slug>/ with the notebook and its metadata")
    parser.add_argument("--markdown", metavar="FILE", help="write the text cells to FILE and stop")
    parser.add_argument("--collect", nargs="+", metavar="RUN", help="write proof/proof.json from executed runs")
    args = parser.parse_args()
    if args.markdown:
        pathlib.Path(args.markdown).write_text(markdown())
        print(f"[build] text cells -> {args.markdown}")
        return 0
    if args.collect:
        PROOF.parent.mkdir(parents=True, exist_ok=True)
        PROOF.write_text(json.dumps(collect(args.collect), indent=1) + "\n")
        print(f"[build] {len(args.collect)} runs -> {PROOF}")
        return 0
    files = outputs()
    if args.check:
        old = [name for name, text in files.items()
               if not (NOTEBOOKS / name).exists() or (NOTEBOOKS / name).read_text() != text]
        print("[build] notebooks/ is up to date" if not old else f"[build] old: {old}; stale files: {stale_files()}")
        return 1 if old else 0
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (NOTEBOOKS / name).write_text(text)
    print(f"[build] {SLUG}.ipynb: {len(build()['cells'])} cells, {len(files[SLUG + '.ipynb']) / 1e3:.0f} kB")
    if args.stage:
        folder = pathlib.Path(args.stage) / SLUG
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (folder / name).write_text(text)
        print(f"[build] staged {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
