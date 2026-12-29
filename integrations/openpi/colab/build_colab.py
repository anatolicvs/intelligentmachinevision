"""Build the Colab notebook that trains small versions of pi0, pi0-FAST and pi0.5 and lets them act (ours).

    python integrations/openpi/colab/build_colab.py                    # write the notebook
    python integrations/openpi/colab/build_colab.py --check            # exit 1 when the notebook is old
    python integrations/openpi/colab/build_colab.py --markdown FILE    # the text cells, for a read-through
    python integrations/openpi/colab/build_colab.py --collect RUN ...  # proof/proof.json from executed runs

Run it from the repository root with Python 3.11 or newer. It needs the standard library only.

The notebook is an end-to-end demonstration: the task, the data, the three models, a live training run, the trained
models acting, the evaluation with intervals, and the real fine-tuning runs. Its first code cell clones the folders of
the lesson from GitHub, so the notebook carries no copy of the code. The checks sit in an appendix.

Each number in the text comes from integrations/openpi/results/tiny_family.json or from proof/proof.json. A row of the
findings states a direction (for example "pi0-FAST starts later than pi0"); the build stops if the results no longer
support it. The section about the real models needs results/finetune_<config>.json of all three models, each with the
training curve and every trial of the evaluation plan. Until then the section says that the runs are not finished.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import statistics

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = HERE.parent / "results"
PROOF = HERE / "proof" / "proof.json"
NOTEBOOK = "openpi_three_models.ipynb"
REPOSITORY = "https://github.com/anatolicvs/intelligentmachinevision"
COLAB = REPOSITORY.replace("https://github.com", "https://colab.research.google.com/github") + "/blob/main/integrations/openpi/colab/" + NOTEBOOK
REAL_MODELS = ("pi0_libero", "pi0_fast_libero", "pi05_libero")
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
TRIALS_PER_SUITE = 500  # slurms/openpi_finetune.sh: 50 trials for each of the 10 tasks of a suite
CPU_UPDATES = 2000      # without a GPU: a run of all cells stays under 20 minutes on 4 slow CPU threads
LIVE = ("pi0", "pi0_fast", "pi05_joint")  # pi0.5 as its paper trains it: token loss and flow loss, no gradient stop
UPSTREAM = "https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models"
HIDDEN = {"cellView": "form"}  # Colab shows the title of such a cell and hides its code

FOLDERS = ("fundamentals/flow_matching", "vla/vla_lab", "integrations/openpi")  # what the first cell clones
CODE = (
    ("integrations/openpi/toy_task.py", "the toy world: scenes, demonstrations, inputs of the models"),
    ("integrations/openpi/tiny_pi.py", "pi0"),
    ("integrations/openpi/tiny_family.py", "pi0-FAST and pi0.5"),
    ("integrations/openpi/train_family.py", "training and evaluation"),
    ("vla/vla_lab/action_chunk_tokenizers.py", "the action tokenizer"),
    ("fundamentals/flow_matching/paths.py", "the path from noise to data"),
    ("integrations/openpi/tests/test_tiny_family.py", "the tests of appendix A"),
)


def link(file: str, first: int, last: int) -> str:
    return f"[`{file}:{first}-{last}`]({UPSTREAM}/{file}#L{first}-L{last})"


# ------------------------------------------------------------------------------------------------------------ text

INTRO = r"""
# Three Robot Policies, Small Enough to Train: pi0, pi0-FAST and pi0.5

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](__COLAB__)

A vision-language-action model looks at a camera picture, reads an instruction such as "go to the red block", and answers with the next few movements of a robot.
Physical Intelligence published three such models in their open repository [openpi](https://github.com/Physical-Intelligence/openpi).
They share a large vision-language backbone, but each one turns what it sees into movement in its own way.
pi0 starts from random noise and refines it into a movement in ten small steps.
pi0-FAST writes the movement down as a short text, one token at a time, the way a language model writes a sentence.
pi0.5 learns both ways during training and then answers like pi0.

The real models have billions of weights and need a large GPU. In this notebook we build versions with __WEIGHTS__ weights.
They keep the parts that make each model what it is: the same inputs, the same losses and the same way of answering.
We train all three live on a small toy world, watch them act, measure how often they succeed, and compare what we see with the claims of the papers.

The notebook follows one path from start to end:

1. The task, and what a good answer looks like.
2. The data exactly as the models receive it: a picture, a sentence, the hand position and a chunk of eight movements.
3. The three models, each in a few lines.
4. Training all three side by side.
5. The trained models in action, with their predicted movements next to the demonstrations and a short rollout.
6. How often they succeed, with intervals that say how sure we can be.
7. How the real, fine-tuned models compare on a robot benchmark.
8. What the small models do and do not tell us about the big ones.

Choose Runtime, then Run all. A free T4 GPU is enough, and you need no account or token besides Colab.
With a GPU, the notebook trains each model for __UPDATES_GPU__ updates. Without one, it trains __UPDATES_CPU__ updates, so that the run stays short. That is too short for pi0-FAST and pi0.5 to learn what the color words mean, so choose a GPU if you can. __RUNTIME__
"""

SETUP_TEXT = r"""
The first code cell does the housekeeping. It clones the code of the lesson from GitHub: the toy world, the three models and the training script.
It then checks whether PyTorch can use a GPU and prints the plan. Appendix B links each file, if you want to read the code.
"""

SETUP = r'''
# @title Setup: get the code of the lesson and check the GPU
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread for each training process. Set it before NumPy starts.
os.environ.setdefault("MPLBACKEND", "Agg")
import importlib.util
import json
import pathlib
import subprocess
import sys
import time

START = time.time()
NEEDED = {"numpy": "numpy", "scipy": "scipy", "matplotlib": "matplotlib", "torch": "torch", "pytest": "pytest", "PIL": "pillow"}
missing = [package for module, package in NEEDED.items() if importlib.util.find_spec(module) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)

import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import Image, display

SOURCE = pathlib.Path("intelligentmachinevision").resolve()
if not SOURCE.exists():  # only the folders of this lesson, without the history
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", "__REPOSITORY__", str(SOURCE)], check=True)
    subprocess.run(["git", "-C", str(SOURCE), "sparse-checkout", "set", *"__FOLDERS__".split()], check=True)
sys.path.insert(0, str(SOURCE))
from integrations.openpi import tiny_family, tiny_pi, toy_task
from integrations.openpi import train_family as lab

# The stored runs: 8 seeds of 6 training recipes, from integrations/openpi/results/tiny_family.json of the repository.
STORED = json.loads(r"""__STORED__""")

OUT = pathlib.Path(os.environ.get("FAMILY_OUT", "family_out")).resolve()
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
tools = lab.kit()  # the spread of the actions and the action tokenizer, both learned from demonstrations


def gpu_works():
    """A GPU can be visible and still have no kernels in this PyTorch. So we try one multiplication."""
    try:
        return bool((torch.ones(2, 2, device="cuda") @ torch.ones(2, 2, device="cuda")).sum().item() == 8)
    except Exception:
        return False


DEVICE = os.environ.get("FAMILY_DEVICE", "auto")
if DEVICE == "auto":
    DEVICE = "cuda" if gpu_works() else "cpu"
UPDATES = int(os.environ.get("FAMILY_UPDATES") or (__UPDATES_GPU__ if DEVICE == "cuda" else __UPDATES_CPU__))
LIVE = __LIVE__
NAMES = {"pi0": "pi0", "pi0_fast": "pi0-FAST", "pi05_joint": "pi0.5"}
COLORS = {"pi0": "#246bce", "pi0_fast": "#b45b1b", "pi05_joint": "#147a68"}
THREADS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
WORKERS = min(len(LIVE), THREADS)


def show(figure, name):
    figure.savefig(OUT / name, dpi=110)
    plt.close(figure)
    display(Image(str(OUT / name)))


def picture(axis, scene, k, color=None):
    """The picture of scene k as the model sees it, stretched over the table."""
    image = toy_task.model_inputs({key: value[k:k + 1] for key, value in scene.items()})["image"][0]
    axis.imshow(image.transpose(1, 2, 0) * 0.5 + 0.5, origin="lower", extent=(0, 1, 0, 1), interpolation="nearest")
    axis.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))


gpu = f", {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""
print(f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, {THREADS} CPU threads, device: {DEVICE}{gpu}")
print(f"plan: {UPDATES} training updates for each of the three models, {WORKERS} at the same time")
'''

TASK_TEXT = r"""
## 1. The task: one sentence, two good answers

Our world is a square table with a red block, a green block and the hand of a robot.
A sentence names one of the blocks, and the job is to bring the hand there.
The answer is not a single target point but a chunk of eight small movements.
The real openpi models answer the same way: they predict a chunk of future actions, and the robot executes several of them before it asks again.

The demonstrations have one twist that matters a lot for the choice of model.
Each demonstrated path bends either to the left or to the right, with equal chance, the way a person might pass a cup on either side.
So one picture and one sentence have two equally good answers.
A model that learns the average answer would draw the straight line between the two bends, and no demonstration ever takes that path.
The next cell draws four scenes, each with its two good answers and their average.
"""

TASK = r'''
scene = toy_task.scenes(4, np.random.default_rng(21))
figure, axes = plt.subplots(1, 4, figsize=(13, 3.6), layout="constrained")
for k, axis in enumerate(axes):
    picture(axis, scene, k)
    for side, style in ((1.0, "-"), (-1.0, "-"), (0.0, ":")):
        path = toy_task.path_points(scene["hand"][k:k + 1], scene["goal"][k:k + 1], np.array([side]))[0]
        axis.plot(*path.T, style, color="white", lw=1.8 if side else 1.4)
    words = " ".join(toy_task.prompt_for(toy_task.COLORS[scene["color"][k]], scene["template"][k]))
    axis.set_title(f'"{words}"')
figure.suptitle("Blue: the hand. Solid: the two good answers. Dotted: their average, which no demonstration takes.", fontsize=10)
show(figure, "1_task.png")
'''

TASK_AFTER = r"""
Each panel is one scene. The blue spot is the hand, and the two solid curves are the two ways a demonstrator goes to the named block.
The dotted line is their average. It still ends at the block, but its shape is wrong.
On a real table, the straight line between two ways around a cup runs through the cup.
A good policy should produce both curves, each in about half of its answers, and never the line in between.
"""

DATA_TEXT = r"""
## 2. A look at the data

Before we build models, let us look at one training example exactly as a model receives it.
The picture is tiny, 16 by 16 pixels, with one color channel for each object.
The sentence becomes a short list of word ids.
The hand position is the state of the robot. pi0 reads it as two numbers, while pi0-FAST and pi0.5 read it as two extra words, each one of 256 bins.
That is how openpi feeds the state to these two models.
Finally, the action chunk is eight steps of (dx, dy), the target of the training.
The next cell prints all of this for the first scene and plots its chunk.
"""

DATA = r'''
k = 0
inputs = toy_task.model_inputs({key: value[k:k + 1] for key, value in scene.items()})
words = toy_task.prompt_for(toy_task.COLORS[scene["color"][k]], scene["template"][k])
print(f"sentence        {' '.join(words)!r} -> word ids {inputs['prompt'][0][inputs['prompt_mask'][0]].tolist()}")
print(f"hand position   {scene['hand'][k].round(3).tolist()} on the table")
print(f"  pi0 reads     {inputs['state'][0].astype(float).round(3).tolist()} (the position scaled to -1 ... 1)")
print(f"  pi0-FAST and pi0.5 read two more words: bins {tiny_family.state_bins(inputs['state'][0]).tolist()} of 256")
print("action chunk    8 steps, in thousandths of the table side:")
print("  dx", (1000 * scene["actions"][k, :, 0]).round().astype(int).tolist())
print("  dy", (1000 * scene["actions"][k, :, 1]).round().astype(int).tolist())

other = np.diff(toy_task.path_points(scene["hand"][k:k + 1], scene["goal"][k:k + 1], -scene["side"][k:k + 1]), axis=1)[0]
figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained", gridspec_kw={"width_ratios": [1, 1.6, 1]})
axes[0].imshow(inputs["image"][0].transpose(1, 2, 0) * 0.5 + 0.5, origin="lower", interpolation="nearest")
axes[0].set(title="the 16 x 16 picture", xticks=[], yticks=[])
steps = np.arange(1, 9)
for chunk, style, label in ((scene["actions"][k], "-o", "this demonstration"), (other, "--o", "the other good answer")):
    axes[1].plot(steps, 1000 * chunk[:, 0], style, color="#246bce", ms=4, label=f"dx, {label}")
    axes[1].plot(steps, 1000 * chunk[:, 1], style, color="#b45b1b", ms=4, label=f"dy, {label}")
axes[1].axhline(0, color="#999999", lw=0.8)
axes[1].set(title="the action chunk, step by step", xlabel="step", ylabel="movement (thousandths of the table)")
axes[1].legend(frameon=False, fontsize=8)
picture(axes[2], scene, k)
for chunk, style in ((scene["actions"][k], "-o"), (other, "--o")):
    points = scene["hand"][k] + np.concatenate([[[0.0, 0.0]], np.cumsum(chunk, axis=0)])
    axes[2].plot(*points.T, style, color="white", ms=3, lw=1.5)
axes[2].set_title("the same chunks as paths")
show(figure, "2_data.png")
'''

DATA_AFTER = r"""
Notice how smooth the chunk is. Each curve looks like a slow wave without jumps, and the movement starts and ends with small steps.
The FAST tokenizer in the next section is built on exactly this smoothness.
Notice also how the two good answers relate. The dashed curves start and end like the solid ones, but in between they swing to the other side.
A model has to pick one side and stay with it for all eight steps.
"""

MODELS_TEXT = r"""
## 3. The three models in a few lines

All three models begin the same way. A small transformer reads the picture, cut into four patches of 8 by 8 pixels, together with the words.
We call it the VLM part, because in the real models this part is a pretrained vision-language model.
What differs is the way from there to the movements.

pi0 adds a second, smaller transformer, the action expert.
To answer, it starts from pure random noise in the shape of a chunk and asks the expert for a direction, ten times, each time moving a tenth of the way.
The training uses the flow-matching loss: mix a true chunk $`a`$ with noise $`\epsilon`$ at a random time $`t`$, and ask the model for the direction $`\epsilon - a`$.

```math
x_t = t\,\epsilon + (1 - t)\,a, \qquad L_{\text{flow}} = \lVert v_\theta(x_t, t, o) - (\epsilon - a) \rVert^2
```

Here $`o`$ is the observation. openpi counts the time so that $`t = 1`$ is pure noise, while the papers count it the other way round.

pi0-FAST has no expert at all. It turns the chunk into a short text and lets the VLM part write that text, one token after the other.
Its training uses the ordinary next-token loss of a language model, applied only to the action tokens.

pi0.5 keeps the expert of pi0 with two changes. The state enters as text, as in pi0-FAST.
And the time of the flow enters through the normalization layers of the expert, which it scales, shifts and gates, instead of being mixed into the action tokens.
The pi0.5 paper trains with both losses at the same time, $`L = L_{\text{token}} + \alpha\,L_{\text{flow}}`$ (equation 1 of that paper).
The token loss trains the VLM part, and the flow loss trains the expert and, through it, the VLM part as well. To answer, pi0.5 uses only the expert, like pi0.

The next cell shows how pi0-FAST turns one chunk into text, step by step, with the FAST recipe (Pertsch et al. 2025, algorithm 1).
It scales each action dimension to about -1 ... 1, takes the cosine transform along the time, multiplies by 10 and rounds.
Then it writes the integers slowest wave first, and lets byte-pair encoding merge frequent neighbors into single tokens.
"""

TOKENS = r'''
text = tools.text
chunk = scene["actions"][0]
scaled = 2 * (chunk - text.low) / (text.high - text.low) - 1
integers = text.fast.coefficients(scaled)
print("wave      ", "".join(f"{h:5d}" for h in range(len(integers))), "  (0 is the slowest)")
for name, row in zip(("dx waves", "dy waves"), integers.T):
    print(f"{name:10}", "".join(f"{value:5d}" for value in row))
ids, mask = text.encode(scene["actions"][:1])
table = [[s + text.fast.min_symbol] for s in range(text.fast.bpe.alphabet)]
for a, b in text.fast.bpe.merges:
    table.append(table[a] + table[b])
print("\nthe action text, each token with the integers that it stands for:")
print("  ".join(f"{tuple(table[t - text.first])}" for t in ids[0][mask[0]][:-1]), " <end>")
back, good = text.decode(ids)
print(f"\n16 numbers became {int(mask[0].sum()) - 1} tokens and an end token.")
print(f"largest error of one step after the way there and back: {1000 * np.abs(back[0] - chunk).max():.1f} thousandths of the table")

many = toy_task.scenes(1000, np.random.default_rng(22))["actions"]
print("\nsize of the token list   tokens for one chunk (mean, with the end token)")
for size in (text.fast.bpe.alphabet, lab.VOCABULARY, 256):
    print(f"{size:22d}   {lab.kit(size).text.encode(many)[1].sum(axis=1).mean():.1f}")
'''

TOKENS_AFTER = r"""
The table holds the rounded cosine coefficients. Most of the fast waves round to zero, and the merges exploit that.
In this example one single token stands for the eight zeros at the end, so sixteen numbers become about ten tokens.
The way back to movements loses less than a hundredth of the table, which is the price of the rounding.
The last lines show a trade-off we will meet again in the results. A larger list of tokens gives shorter texts, but each token appears less often in the training data.
The models here use 48 tokens. The real FAST tokenizer uses 1,024 tokens for many robots and much more data.
"""

TRAIN_TEXT = r"""
## 4. Training all three side by side

Now the real work. The next cell trains pi0, pi0-FAST and pi0.5 at the same time, each in its own process.
They see exactly the same scenes in the same order, with the same batch size of 128 and the same learning-rate schedule.
So any difference between them comes from the models themselves.
Every 250 updates, each model is tested on 250 fixed scenes, and every 1,000 updates the cell prints one line for each model.
A chunk counts as a success when it ends within 0.08 of the named block, on a table with a side of 1.

This is the longest cell of the notebook. Without a GPU it stops after __UPDATES_CPU__ updates.
pi0 has then usually learned the task, while pi0-FAST and pi0.5 may still wait for their jump. The stored curves in the next plot show how they continue.
"""

TRAIN = r'''
command = [sys.executable, "-u", "-m", "integrations.openpi.train_family", "--arms", *LIVE, "--seeds", "1",
           "--steps", str(UPDATES), "--vocabularies", "--workers", str(WORKERS), "--device", DEVICE, "--progress",
           "--out", str(OUT / "live.json"), "--save", str(OUT / "weights")]
environment = {k: v for k, v in os.environ.items() if k != "TENSORBOARD_ROOT"}
tick = time.time()
process = subprocess.Popen(command, cwd=SOURCE, env=environment, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
log = []
for line in process.stdout:
    log.append(line)
    if line.startswith("[train_family]") and "update " in line:
        step = int(line.split("update ")[1].split(" of ")[0])
        if step % 1000 and step != UPDATES:
            continue
        for arm in LIVE:
            line = line.replace(lab.ARMS[arm].label + ",", NAMES[arm] + ",")
        print(f"{time.time() - tick:5.0f} s  {line.removeprefix('[train_family] ').split(', seed 0')[0]:9}"
              f"{line.split(', seed 0,')[1].strip()}", flush=True)
if process.wait():
    print("".join(log[-30:]))
    raise RuntimeError("the training stopped with an error")
live = json.loads((OUT / "live.json").read_text())
runs = live["budgets"][str(UPDATES)]["arms"]
TRAIN_MINUTES = (time.time() - tick) / 60
print(f"\ntraining and the final tests: {TRAIN_MINUTES:.1f} min")
'''

TRAIN_AFTER = r"""
Look at the last number of each line, the share of chunks that reach the named block.
Each model sits near 4 % for a while. In that phase it has learned to move the hand, but not yet which block the color word names, so its chunks end near neither block.
Then it jumps, within several hundred updates. In the stored runs with __SEEDS__ seeds, the median jump came after __START_PI0__ updates for pi0,
__START_FAST__ for pi0-FAST and __START_JOINT__ for pi0.5. The next plot puts your run on top of those seeds.
"""

CURVE = r'''
figure, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True, layout="constrained")
for axis, arm in zip(axes, LIVE):
    stored = STORED["arms"][arm]
    for seed in stored["curve_of_each_seed"]:
        axis.plot([p[0] for p in stored["curve"]], [100 * v for v in seed], color="#9aa0a6", lw=1, alpha=0.8)
    points = runs[arm]["curve"]
    axis.plot([p["updates"] for p in points], [100 * p["success"]["mean"] for p in points], color=COLORS[arm], lw=2.5)
    axis.set(title=NAMES[arm], xlabel="updates", ylim=(0, 103))
    axis.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("chunks that reach the named block (%)")
figure.suptitle(f"Thick: your run. Gray: the {STORED['seeds']} stored seeds, {STORED['updates']:,} updates each.", fontsize=10)
show(figure, "3_training.png")
'''

CURVE_AFTER = r"""
The thick line is your run, and the gray lines are the stored seeds of the same model.
The spread of the gray lines is the main lesson of this plot. Between seeds of the same model, the jump moves by as much as __SPREAD__ updates.
So one training run says little about which model learns faster. Across the seeds, pi0 tends to jump first, and pi0-FAST and pi0.5 follow later.
"""

ACT_TEXT = r"""
## 5. The trained models in action

Numbers are easier to trust after you have seen the behavior. The next cell loads the three trained models and gives them one new scene.
First they get the sentence of the scene, then the same picture with the other color in the sentence.
Each model answers eight times with different random draws. The dashed white curves are the two demonstrations for the named block.
"""

ACT = r'''
models = {arm: lab.load_model(arm, dict(np.load(OUT / "weights" / f"{arm}.npz"))) for arm in LIVE}
demo = toy_task.scenes(1, np.random.default_rng(5))
answers = {}
figure, axes = plt.subplots(2, 3, figsize=(11, 7.6), layout="constrained")
for row, color in zip(axes, (demo["color"], 1 - demo["color"])):
    target = demo if color[0] == demo["color"][0] else {**demo, "goal": demo["other"], "other": demo["goal"]}
    words = " ".join(toy_task.prompt_for(toy_task.COLORS[color[0]], demo["template"][0]))
    for axis, arm in zip(row, LIVE):
        chunks, _ = lab.answer(models[arm], tools, demo, 8, np.random.default_rng(1), color=color)
        answers.setdefault(arm, chunks[:, 0])
        picture(axis, demo, 0)
        for side in (-1.0, 1.0):
            path = toy_task.path_points(target["hand"], target["goal"], np.array([side]))[0]
            axis.plot(*path.T, "--", color="white", lw=1.6)
        for chunk in chunks[:, 0]:
            points = demo["hand"][0] + np.concatenate([[[0.0, 0.0]], np.cumsum(chunk, axis=0)])
            axis.plot(*points.T, "-", color=COLORS[arm], lw=1.6, alpha=0.85)
        axis.set_title(f'{NAMES[arm]}: "{words}"', fontsize=10)
show(figure, "4_act.png")
'''

ACT_AFTER = r"""
Look for two things. First, the sentence matters. With the same picture, one changed word sends the hand to the other block.
Second, the answers split between the two bends instead of running down the middle.
pi0 and pi0.5 get this from the random noise they start from. pi0-FAST gets it from drawing its tokens at random, because the first few tokens already decide the side.
openpi itself runs pi0-FAST at temperature 0, always taking the most probable token. That would give the same bend in every draw.
If your run had no GPU and stopped at __UPDATES_CPU__ updates, pi0-FAST and pi0.5 may still sit on the plateau of section 4.
Their paths then fan out and end near neither block, and only pi0 shows the behavior described here and in the next plot.

The paths hide the timing, so the next plot shows the answers to the first sentence as numbers: the step in x and the step in y, for each of the eight steps.
The black curves are the two demonstrations, and the colored curves are the eight answers of each model.
"""

STEPS = r'''
good = [np.diff(toy_task.path_points(demo["hand"], demo["goal"], np.array([side])), axis=1)[0] for side in (-1.0, 1.0)]
figure, axes = plt.subplots(2, 3, figsize=(13, 5.6), sharex=True, sharey="row", layout="constrained")
steps = np.arange(1, 9)
for column, arm in enumerate(LIVE):
    for row, (axis_name, d) in enumerate((("dx", 0), ("dy", 1))):
        axis = axes[row, column]
        for chunk in answers[arm]:
            axis.plot(steps, 1000 * chunk[:, d], color=COLORS[arm], lw=1.2, alpha=0.7)
        for chunk in good:
            axis.plot(steps, 1000 * chunk[:, d], color="black", lw=2, ls="--")
        axis.axhline(0, color="#bbbbbb", lw=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set(title=NAMES[arm] if row == 0 else "", ylabel=f"{axis_name} (thousandths)" if column == 0 else "")
    axes[1, column].set_xlabel("step of the chunk")
show(figure, "5_steps.png")
'''

STEPS_AFTER = r"""
The colored curves lie on top of one black curve or the other, not between them. This is the two-answer behavior of section 1, now in numbers.
A model trained with a plain squared error would predict the average of the two black curves, a chunk that matches neither demonstration.

Finally, a short rollout. The hand executes one chunk of each model, step by step, without looking again.
The faint dashed curves are the two demonstrations.
"""

ROLLOUT = r'''
from matplotlib import animation

paths = {arm: demo["hand"][0] + np.concatenate([[[0.0, 0.0]], np.cumsum(answers[arm][0], axis=0)]) for arm in LIVE}
figure, axes = plt.subplots(1, 3, figsize=(9, 3.4), dpi=80, layout="constrained")
trails, hands = {}, {}
for axis, arm in zip(axes, LIVE):
    picture(axis, demo, 0)
    for side in (-1.0, 1.0):
        axis.plot(*toy_task.path_points(demo["hand"], demo["goal"], np.array([side]))[0].T, "--", color="white", lw=1, alpha=0.6)
    trails[arm], = axis.plot([], [], "-", color=COLORS[arm], lw=2.5)
    hands[arm], = axis.plot([], [], "o", color="white", mec="black", ms=9)
    axis.set_title(NAMES[arm])


def frame(i):
    for arm in LIVE:
        trails[arm].set_data(paths[arm][:i + 1, 0], paths[arm][:i + 1, 1])
        hands[arm].set_data([paths[arm][i, 0]], [paths[arm][i, 1]])
    return [*trails.values(), *hands.values()]


movie = animation.FuncAnimation(figure, frame, frames=[0, 0, *range(9), 8, 8, 8], interval=350, blit=True)
movie.save(OUT / "6_rollout.gif", writer=animation.PillowWriter(fps=3))
plt.close(figure)
display(Image(filename=str(OUT / "6_rollout.gif")))
'''

ROLLOUT_AFTER = r"""
Each model executes its first answer from the plot above. The chunk is played open loop: the model does not see the picture again until the chunk ends.
Real robots with these models run the same way, except that they ask for a new chunk after a few steps.
"""

EVAL_TEXT = r"""
## 6. How often do they succeed? Success with an interval

A handful of pictures can mislead, so now we count.
The next cell gives each trained model 500 new scenes with four draws for each scene, and counts how often the chunk ends at the named block.
The four draws of one scene are not independent, so the 95 % interval is computed over scenes.
We first average the four draws within each scene, then take the interval of the mean over the 500 scenes.
We also swap the color word in every sentence and check that the hand now goes to the other block.
"""

EVAL = r'''
test = toy_task.scenes(500, np.random.default_rng(4321))
swapped = {**test, "goal": test["other"], "other": test["goal"]}


def rate(scenes, chunks):
    """Mean success and its 95 % interval over scenes. chunks: [draws, scenes, 8, 2]."""
    per_scene = np.mean([toy_task.judge(scenes, c)["error"] < toy_task.SUCCESS_RADIUS for c in chunks], axis=0)
    half = 1.96 * per_scene.std(ddof=1) / np.sqrt(len(per_scene))
    return 100 * per_scene.mean(), 100 * max(per_scene.mean() - half, 0), 100 * min(per_scene.mean() + half, 1)


LIVE_RESULT = {}
print(f"{'':9} {'named block':>26} {'after the color swap':>28}    stored seeds ({STORED['updates']:,} updates)")
for arm in LIVE:
    rng = np.random.default_rng(7)
    named = rate(test, lab.answer(models[arm], tools, test, 4, rng)[0])
    other = rate(swapped, lab.answer(models[arm], tools, test, 4, rng, color=1 - test["color"])[0])
    s = STORED["arms"][arm]["success"]
    LIVE_RESULT[arm] = {"named": named, "swapped": other}
    print(f"{NAMES[arm]:9} {named[0]:8.1f} % [{named[1]:5.1f}, {named[2]:5.1f}]   {other[0]:8.1f} % [{other[1]:5.1f}, {other[2]:5.1f}]"
          f"    {100 * s['mean']:5.1f} % [{100 * s['ci95'][0]:5.1f}, {100 * s['ci95'][1]:5.1f}]")
'''

EVAL_AFTER = r"""
The first two columns describe your three trained models. With 500 scenes the intervals are narrow, but they only cover the luck of the test scenes.
They say nothing about the luck of the training run, and the curves of section 4 showed that this luck is large.
The last column covers it. It is the mean over __SEEDS__ seeds that we trained before, with the 95 % interval of that mean.

The stored runs hold more than the three models you trained. They also hold three other forms of pi0.5 that the papers discuss.
The first is the form that the openpi code trains, with the flow loss only.
The second adds knowledge insulation, which stops the gradient of the flow loss at the border between the expert and the VLM part (Driess et al. 2025).
The third is a control that has the stop but no token loss, so that nothing trains the VLM part.
The next cell draws all six recipes.
"""

STORED_PLOT = r'''
recipes = {"pi0": "pi0", "pi0_fast": "pi0-FAST", "pi05_joint": "pi0.5: token and flow loss",
           "pi05": "pi0.5: flow loss only (open code)", "pi05_insulated": "pi0.5: insulated",
           "pi05_stop_only": "pi0.5: stop, no token loss"}
style = {"pi0": ("#246bce", "-"), "pi0_fast": ("#b45b1b", "-"), "pi05_joint": ("#147a68", "-"),
         "pi05": ("#7d6cc4", "--"), "pi05_insulated": ("#c0392b", "--"), "pi05_stop_only": ("#8a8f98", ":")}
figure, (left, right) = plt.subplots(1, 2, figsize=(14, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1]})
for arm, label in recipes.items():
    curve = np.array(STORED["arms"][arm]["curve"])
    color, dash = style[arm]
    left.plot(curve[:, 0], 100 * curve[:, 1], dash, color=color, lw=2, label=label)
    left.fill_between(curve[:, 0], 100 * curve[:, 2], 100 * curve[:, 3], color=color, alpha=0.1, lw=0)
left.set(xlabel="updates", ylabel="chunks that reach the named block (%)", ylim=(0, 103),
         title=f"Mean of {STORED['seeds']} seeds with its 95 % interval")
left.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
never = STORED["updates"] * 1.12
for row, arm in enumerate(recipes):
    starts = [never if v is None else v for v in STORED["arms"][arm]["updates_to_half_of_each_seed"]]
    for place in sorted(set(starts)):
        count = starts.count(place)
        right.plot([place] * count, row + (np.arange(count) - (count - 1) / 2) * 0.15, "o", color=style[arm][0], mec="white")
ticks = list(range(0, STORED["updates"] + 1, 1000))
right.set_xticks([*ticks, never], [*(f"{t:,}" for t in ticks), "never"])
right.set_yticks(range(len(recipes)), list(recipes.values()))
right.axvline(STORED["updates"] * 1.05, color="#bbbbbb", lw=1)
right.set(xlim=(0, STORED["updates"] * 1.2), ylim=(len(recipes) - 0.5, -0.5), xlabel="updates",
          title="When half of the chunks first reach the block, each seed")
for axis in (left, right):
    axis.spines[["top", "right"]].set_visible(False)
show(figure, "7_six_recipes.png")
'''

STORED_AFTER = r"""
The left panel shows the mean of the seeds with its interval, the right panel shows each seed on its own.
Notice three things. pi0 rises first, and pi0-FAST and pi0.5 with both losses follow close together, and all three reach the top.
pi0.5 with the flow loss alone rises later, and some of its seeds never rise at all, which is why its band is so wide.
The insulated pi0.5 lags behind its twin without the stop, and the control without the token loss stays flat.
Section 8 puts these curves next to the claims of the papers.
"""

TIME_TEXT = r"""
One more property matters on a robot: how long one answer takes.
Every model first reads the picture and the sentence once, the prefix pass, and keeps the keys and values in a cache.
Then pi0 and pi0.5 run the small expert ten times, while pi0-FAST runs the whole VLM part once for each token.
The training script measured this on one CPU thread, one scene at a time, on the machine that runs this notebook.
"""

TIME = r'''
figure, axis = plt.subplots(figsize=(8, 2.4), layout="constrained")
for i, arm in enumerate(LIVE):
    t = live["answer_time"][arm]
    axis.barh(i, t["prefix_ms"], height=0.5, color=COLORS[arm], alpha=0.4)
    axis.barh(i, t["answer_ms"] - t["prefix_ms"], left=t["prefix_ms"], height=0.5, color=COLORS[arm])
    what = "token passes" if arm == "pi0_fast" else "flow steps"
    axis.text(t["answer_ms"], i, f"  {t['answer_ms']:.1f} ms, {t['passes_after_prefix']:.0f} {what}", va="center", fontsize=9)
axis.set_yticks(range(len(LIVE)), [NAMES[arm] for arm in LIVE])
axis.invert_yaxis()
axis.set_xlim(0, 1.5 * max(live["answer_time"][arm]["answer_ms"] for arm in LIVE))
axis.set(xlabel="milliseconds for one answer on one CPU thread (light part: the prefix pass)")
axis.spines[["top", "right"]].set_visible(False)
show(figure, "8_time.png")
'''

TIME_AFTER = r"""
Here pi0-FAST answers fastest, which is the opposite of the real models. Section 8 explains why.
"""

REAL_TEXT = r"""
## 7. The real models on a robot benchmark

Everything above used small models. This section is about the real ones, and nothing in it ran in this notebook.
We fine-tuned the three published base models of openpi on the LIBERO demonstrations, with the training script and the configurations of openpi.
LIBERO is a simulated robot arm that moves objects on a table, in four suites of ten tasks each.
Then each fine-tuned model drove the simulated arm in all four suites. Where Physical Intelligence published a checkpoint for the same task, that checkpoint drove the arm through the same trials.
The next cell holds the facts of these runs as data and draws them.
The interval is the 95 % Wilson interval over the trials. It covers the luck of the trials, but not the luck of the training, because each model has one training run.
"""

REAL_PENDING = r"""
## 7. The real models on a robot benchmark

The same three models are being fine-tuned on the LIBERO robot benchmark right now, with the training script and the configurations of openpi.
Their numbers are not in this version of the notebook, because the runs and their evaluations are not finished yet.
A later version of the notebook will show the success of each fine-tuned model next to the checkpoint that Physical Intelligence published.
"""

REAL = r'''
REAL = json.loads(r"""__REAL__""")
names = {"libero_spatial": "spatial", "libero_object": "object", "libero_goal": "goal", "libero_10": "long", "all": "all"}
for facts in REAL:
    training = facts["training"]
    print(f"{facts['model']}: {training['hours']:.1f} h of training, loss logged up to step {training['steps']:,}")
    for who, label in (("ours", "our fine-tune"), ("official", "published checkpoint")):
        if who in facts["success"]:
            cells = "  ".join(f"{names[k]} {v['rate']:.1f}" for k, v in facts["success"][who].items())
            total = facts["success"][who]["all"]
            print(f"  {label:21} success in %: {cells}  (all: {total['successes']} of {total['trials']} trials, "
                  f"{total['wilson_95'][0]:.1f} to {total['wilson_95'][1]:.1f})")

colors = {"pi0": "#246bce", "pi0-FAST": "#b45b1b", "pi0.5": "#147a68"}
figure, (left, right) = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained")
for i, facts in enumerate(REAL):
    curve = np.array(facts["training"]["curve"])
    left.plot(curve[:, 0] + 1, curve[:, 1], color=colors[facts["model"]], lw=2, label=facts["model"])
    for j, who in enumerate(("ours", "official")):
        if who in facts["success"]:
            total = facts["success"][who]["all"]
            right.bar(i + (j - 0.5) * 0.36, total["rate"], 0.33, color=colors[facts["model"]], alpha=1.0 if who == "ours" else 0.4)
            right.errorbar(i + (j - 0.5) * 0.36, total["rate"], [[max(total["rate"] - total["wilson_95"][0], 0)],
                           [max(total["wilson_95"][1] - total["rate"], 0)]], color="#333333", lw=1)
            right.text(i + (j - 0.5) * 0.36, 2, f"{total['rate']:.1f}", ha="center", color="white" if who == "ours" else "black")
left.set(xscale="log", yscale="log", xlabel="training step", ylabel="training loss", title="Each model has its own loss: compare shapes, not heights")
left.legend(frameon=False)
right.set_xticks(range(len(REAL)), [facts["model"] for facts in REAL])
right.set(ylim=(0, 105), ylabel="success in all four suites (%)", title="Dark: our fine-tune. Light: the published checkpoint.")
for axis in (left, right):
    axis.spines[["top", "right"]].set_visible(False)
show(figure, "9_real_models.png")
'''

REAL_AFTER = r"""
The loss curves cannot be compared across models, because pi0-FAST measures a token loss and the other two a flow loss.
The success bars can, and their intervals show which differences are larger than the luck of the trials.
"""

CHECK_TEXT = r"""
## Appendix A: checks

The checks below test the parts that a plot cannot show. The first one looks at knowledge insulation from the inside.
It takes a pi0.5 with the gradient stop and one batch, and measures how much gradient each loss sends to each part of the model.
With the stop, the flow loss must send exactly nothing to the VLM part, and its gradient for the expert must not change.
"""

GRADIENT = r'''
torch.manual_seed(0)
model = lab.make_model("pi05_insulated", tools)
for module in model.modules():  # at the start of a training all gates are 0, and the expert reads nothing yet
    if isinstance(module, tiny_family.AdaptiveRMSNorm):
        torch.nn.init.normal_(module.modulation.weight, std=0.3)
        torch.nn.init.normal_(module.modulation.bias, std=0.3)
rng = np.random.default_rng(3)
batch = toy_task.scenes(128, rng)
obs = lab.observations(model, batch)
ids, mask = (torch.as_tensor(x) for x in tools.text.encode(batch["actions"]))
actions = torch.as_tensor(tools.stats.normalize(batch["actions"]), dtype=torch.float32)
noise = torch.as_tensor(rng.standard_normal(actions.shape), dtype=torch.float32)
t = tiny_pi.sample_time(len(actions), rng)


def size_of_gradient(which, stop):
    model.zero_grad(set_to_none=True)
    model.losses(obs, actions, noise, t, ids, mask, stop_gradient=stop)[which].mean().backward()
    parts = (model.vlm_parameters(), model.action_parameters())
    return [sum(float(p.grad.pow(2).sum()) for p in part if p.grad is not None) ** 0.5 for part in parts]


rows = {"token loss": size_of_gradient("token", False), "flow loss, no stop": size_of_gradient("flow", False),
        "flow loss, with the stop": size_of_gradient("flow", True)}
print(f"{'size of the gradient':28} {'VLM part':>10} {'action expert':>14}")
for name, (vlm, expert) in rows.items():
    print(f"{name:28} {vlm:10.4f} {expert:14.4f}")
assert rows["flow loss, with the stop"][0] == 0.0
assert abs(rows["flow loss, with the stop"][1] - rows["flow loss, no stop"][1]) < 1e-5
'''

TEST_TEXT = r"""
The token loss trains only the VLM part, and the stop really cuts the flow gradient at the border. That is all that insulation does.

The second check runs the tests of the lesson. They compare each model with a second, independent computation.
For example, the cache of pi0-FAST must give the same tokens as a full pass, and the norm layer must match the formula of openpi.
Two of the tests need the openpi package, and they skip here.
"""

TESTS = r'''
result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-W", "ignore", "--color", "no", "-p", "no:cacheprovider",
                         "integrations/openpi/tests/test_tiny_family.py"],
                        cwd=SOURCE, env=environment, text=True, capture_output=True)
print(result.stdout.strip().splitlines()[-1])
assert result.returncode == 0, result.stdout + result.stderr
summary = {"user_is_root": os.environ.get("USER") == "root", "python": sys.version.split()[0], "torch": torch.__version__,
           "device": DEVICE, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None, "cpu_threads": THREADS,
           "updates": UPDATES, "train_minutes": round(TRAIN_MINUTES, 2), "total_minutes": round((time.time() - START) / 60, 2),
           "success": {arm: runs[arm]["summary"]["success"]["mean"] for arm in LIVE},
           "success_500_scenes": {arm: round(LIVE_RESULT[arm]["named"][0], 2) for arm in LIVE},
           "both_sides": {arm: runs[arm]["summary"]["both_sides"]["mean"] for arm in LIVE},
           "answer_ms": {arm: live["answer_time"][arm]["answer_ms"] for arm in LIVE},
           "tests": result.stdout.strip().splitlines()[-1], "real_models_section": __REAL_SECTION__}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(f"total time of the notebook: {summary['total_minutes']:.1f} min")
'''

ABOUT = r"""
## Appendix B: about this notebook

| Item | Value |
|---|---|
| Code | Our lesson `integrations/openpi/` of [`anatolicvs/intelligentmachinevision`](https://github.com/anatolicvs/intelligentmachinevision). The first cell clones it. |
| License of the code | Apache-2.0 |
| Upstream models | [openpi](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479), commit `215abfb`, Apache-2.0. The notebook links its lines and carries none of its files. |
| Run it elsewhere | In an empty folder: `jupyter nbconvert --to notebook --execute openpi_three_models.ipynb --output run.ipynb` |
| Settings | `FAMILY_UPDATES` (updates of each model), `FAMILY_DEVICE` (`auto`, `cpu` or `cuda`), `FAMILY_OUT` (output folder) |

The code of the lesson:

| File | What it holds |
|---|---|
__CODE__

Each part of the small models mirrors a few lines of openpi:

| Part | openpi lines |
|---|---|
| The state as one token of pi0 | __PI0_STATE__ |
| The state as 256 bins in the prompt | __FAST_STATE__ and __PI05_STATE__ |
| The time mixed into the action tokens of pi0 | __PI0_TIME__ |
| The time in the norm layers of pi0.5 | __PI05_TIME__ and __PI05_NORM__ |
| The flow loss | __FLOW_LOSS__ |
| The next-token loss of pi0-FAST | __TOKEN_LOSS__ |

The papers behind the notebook, and what we took from each:

| Source | What we took from it |
|---|---|
| Black et al. 2024, [pi0](https://arxiv.org/abs/2410.24164) | Flow matching, the action expert, 10 integration steps, flow matching for more than one answer (section IV) |
| Pertsch et al. 2025, [FAST](https://arxiv.org/abs/2501.09747) | Algorithm 1, the scale 10, the time of one answer and the training speed of pi0-FAST (sections VI-E and VI-F) |
| Physical Intelligence 2025, [pi0.5](https://arxiv.org/abs/2504.16054) | Equation 1, the state as text, the adaptive norm for the time (appendix E) |
| Driess et al. 2025, [knowledge insulation](https://arxiv.org/abs/2505.23705) | The gradient stop (equations 4 to 6) and the claims about training speed (sections 5.1 and 5.2) |
| S. Yun, [Flow matching: from noise to robot actions](https://www.devsangho.com/posts/research/flow-matching) | The equations behind `paths.py` |

"""

# -------------------------------------------------------------------------------------------------- stored results


def tiny() -> dict:
    return json.loads((RESULTS / "tiny_family.json").read_text())


def stored_literal() -> str:
    """The numbers of results/tiny_family.json that the notebook shows: the longest runs of each recipe."""
    data = tiny()
    budget = max(data["budgets"], key=int)
    r3 = lambda value: round(value, 3)  # noqa: E731
    arms = {}
    for arm, block in data["budgets"][budget]["arms"].items():
        arms[arm] = {"success": {k: block["summary"]["success"][k] for k in ("mean", "ci95", "min", "max")},
                     "curve": [[p["updates"], r3(p["success"]["mean"]), r3(p["success"]["ci95"][0]), r3(p["success"]["ci95"][1])]
                               for p in block["curve"]],
                     "curve_of_each_seed": [[r3(v) for v in seed] for seed in block["curve_of_each_seed"]],
                     "updates_to_half_of_each_seed": block["updates_to_half_of_each_seed"]}
    return json.dumps({"seeds": len(data["meta"]["seeds"]), "updates": int(budget), "arms": arms,
                       "answer_time": data["answer_time"]}, separators=(",", ":"))


def starts(block: dict) -> tuple[int, float]:
    """How many seeds reached half of the chunks, and the median update at which they did. Infinite: most seeds never did."""
    values = [math.inf if v is None else v for v in block["updates_to_half_of_each_seed"]]
    return sum(v < math.inf for v in values), statistics.median(values)


def numbers() -> dict:
    """The numbers of the text, from the longest stored runs. It stops the build when a stated direction no longer holds."""
    data = tiny()
    updates = max(data["budgets"], key=int)
    many = data["budgets"][updates]["arms"]
    success = {arm: many[arm]["summary"]["success"]["mean"] for arm in many}
    start = {arm: starts(many[arm]) for arm in many}
    spread = max(max(v) - min(v) for v in (many[a]["updates_to_half_of_each_seed"] for a in LIVE) if None not in v)
    vocab = {int(v): (block["tokens_of_a_demonstration"], block["summary"]["success"]["mean"])
             for v, block in data["vocabularies"]["sizes"].items()}
    n = {"data": data, "updates": int(updates), "success": success, "start": start, "spread": spread, "vocab": vocab,
         "time": data["answer_time"], "head": many["pi05_insulated"]["summary"]["token_head_success"]["mean"],
         "both": {arm: many[arm]["summary"]["both_sides"]["mean"] for arm in many},
         "greedy": many["pi0_fast"]["summary"]["greedy_both_sides"]["mean"]}
    small, large = min(vocab), max(vocab)
    directions = {
        "pi0 starts first, pi0-FAST and pi0.5 later": start["pi0"][1] < min(start["pi0_fast"][1], start["pi05_joint"][1]),
        "all seeds of the three live models start": all(start[a][0] == len(data["meta"]["seeds"]) for a in LIVE),
        "pi0-FAST answers faster than pi0": n["time"]["pi0_fast"]["answer_ms"] < n["time"]["pi0"]["answer_ms"],
        "a token pass is cheaper than a flow step": all(
            (n["time"][a]["answer_ms"] - n["time"][a]["prefix_ms"]) / n["time"][a]["passes_after_prefix"] < (
                n["time"]["pi0"]["answer_ms"] - n["time"]["pi0"]["prefix_ms"]) / 10 for a in ("pi0_fast",)),
        "the token loss helps the flow model": success["pi05_joint"] > success["pi05"] + 0.2,
        "the stop costs success here": success["pi05_insulated"] < success["pi05_joint"] - 0.2,
        "the insulated VLM part knows the answer": n["head"] > success["pi05_insulated"] + 0.2,
        "the stop alone fails": success["pi05_stop_only"] < 0.1,
        "some flow-only seeds never rise": start["pi05"][0] < len(data["meta"]["seeds"]),
        "pi0, pi0-FAST and pi0.5 with both losses reach the top": min(success[a] for a in LIVE) > 0.95,
        "sampling gives both sides": min(n["both"][a] for a in LIVE) > 0.9 and n["greedy"] == 0.0,
        "the large vocabulary fails": vocab[large][1] < 0.1 < vocab[small][1],
    }
    flipped = [name for name, holds in directions.items() if not holds]
    if flipped:
        raise SystemExit(f"[build] the stored results no longer support these statements of the text: {flipped}")
    return n


def findings_text() -> str:
    """Section 8: the claims of the papers against the stored runs, in prose."""
    n = numbers()
    data, success, start, time, vocab = n["data"], n["success"], n["start"], n["time"], n["vocab"]
    small, large = min(vocab), max(vocab)
    pct = lambda arm: f"{100 * success[arm]:.1f} %"  # noqa: E731
    seeds = len(data["meta"]["seeds"])
    per_pass = {arm: (time[arm]["answer_ms"] - time[arm]["prefix_ms"]) / time[arm]["passes_after_prefix"] for arm in ("pi0", "pi0_fast")}
    when = lambda arm: f"{start[arm][1]:,.0f}"  # noqa: E731
    return f"""
## 8. What the small models tell us about the big ones

The small models keep the structure of the real ones, so it is fair to ask which claims of the papers show up at this size.
The numbers below come from the stored runs: {len(data["meta"]["seeds"])} seeds of each recipe, {n["updates"]:,} updates each.

Three claims hold up well. Flow matching can represent more than one good answer, as the pi0 paper says (section IV).
pi0 put both bends into its eight draws in {100 * n["both"]["pi0"]:.1f} % of the scenes.
pi0-FAST does the same when it draws its tokens at random ({100 * n["both"]["pi0_fast"]:.1f} %), and never at temperature 0, as openpi runs it.
Next, the action tokens speed up the training of a model with an expert, the core idea of pi0.5 and of the knowledge insulation paper (section 5.1).
pi0.5 with both losses reached the block in {pct("pi05_joint")} of the draws, but with the flow loss alone only in {pct("pi05")}.
With the flow loss alone, {seeds - start["pi05"][0]} of the {seeds} seeds never reached the block in half of their draws.
Finally, a gradient stop only makes sense next to the token loss, as the knowledge insulation paper states (section 5.2).
With the stop and without the token loss, nothing trains the VLM part, and the model stays at {pct("pi05_stop_only")}.

Three other claims do not show up, and each has a clear reason.
The FAST paper reports that pi0-FAST trains about five times faster than pi0 (section VI-F).
Here pi0 jumps first, after a median of {when("pi0")} updates against {when("pi0_fast")} for pi0-FAST.
But the five-fold gain comes from large datasets. On small datasets such as LIBERO, the same paper finds the two models about equal (section VI-E), and our toy world is very small.
The FAST paper also reports that pi0-FAST answers much more slowly, about 750 ms against 100 ms for one chunk (section VI-E).
Here it is faster, {time["pi0_fast"]["answer_ms"]:.1f} ms against {time["pi0"]["answer_ms"]:.1f} ms in the stored runs.
A real chunk needs 30 to 60 tokens, our chunk only about {data["references"]["tokens_of_a_demonstration"]:.0f}.
And each token pass of pi0-FAST handles only the one new token and reads the rest from its cache, while each flow step of pi0 handles all eight action tokens again.
With weights this small, that work counts for more than the size of the VLM part: one token pass took about {per_pass["pi0_fast"]:.1f} ms here, one flow step about {per_pass["pi0"]:.1f} ms.
Last, knowledge insulation is meant to keep training fast while it protects what a pretrained VLM part knows.
Our VLM part starts from random weights, so there is nothing to protect.
With the stop, pi0.5 reached only {pct("pi05_insulated")}, against {pct("pi05_joint")} without it.
Its VLM part did learn the task: written as text, its chunks reach the block in {100 * n["head"]:.1f} % of the draws.
But with the stop, the expert has to use the features of the VLM part as they are, and here that made it slower.

The size of the token list matters as well. After {data["vocabularies"]["updates"]:,} updates, pi0-FAST with {small} tokens needed {vocab[small][0]:.1f} tokens for each chunk and reached {100 * vocab[small][1]:.1f} %.
With {large} tokens the texts were shorter ({vocab[large][0]:.1f} tokens), but it reached only {100 * vocab[large][1]:.1f} %.
One likely reason is that each token then appears less often in the training data.

Keep the limits of this toy world in mind. The models start from random weights, so the protection of pretrained knowledge cannot be tested here.
The task has two action dimensions and eight steps, while a robot arm has seven or more dimensions and chunks of 10 to 50 steps.
The pi0.5 paper weighs the flow loss with $`\\alpha = 10`$, and we use 1.
The times are those of tiny models on one CPU thread, and they say nothing about a robot computer.
"""


def complete(block: dict, trials: int) -> bool:
    """True when one evaluation has all four suites, each with all its trials."""
    return all(block.get(suite, {}).get("trials") == trials for suite in SUITES) and block["all"]["trials"] == 4 * trials


def real_facts(folder: pathlib.Path = RESULTS, trials: int = TRIALS_PER_SUITE) -> tuple[list[dict], list[str]]:
    """The facts of the three real fine-tuning runs, and the names of the files that are missing or not complete.

    A file is complete when the training has its loss curve and each evaluation in it has all trials of all four suites.
    An evaluation that a full disk or a stopped job cut short has fewer trials: then the file counts as missing.
    """
    facts, missing = [], []
    for config in REAL_MODELS:
        path = folder / f"finetune_{config}.json"
        try:
            data = json.loads(path.read_text()) if path.exists() else {}
        except json.JSONDecodeError:  # a file that is being written
            data = {}
        evaluations = {who: block for who, block in data.get("success", {}).items() if isinstance(block, dict) and "all" in block}
        if (not data.get("training", {}).get("curve") or "ours" not in evaluations
                or not all(complete(block, trials) for block in evaluations.values())):
            missing.append(path.name)
            continue
        success = {who: {k: v for k, v in block.items() if isinstance(v, dict)} for who, block in evaluations.items()}
        facts.append({"model": data["model"], "training": {"steps": data["training"]["steps"], "hours": data["training"]["hours"],
                                                           "curve": [row[:2] for row in data["training"]["curve"]]}, "success": success})
    return facts, missing


def weights_text(data: dict) -> str:
    totals = [sum(arm["parameters"].values()) for arm in data["arms"].values()]
    return f"{round(min(totals), -4):,.0f} to {round(max(totals), -4):,.0f}"


def runtime_text() -> str:
    if not PROOF.exists():
        return "The first code cell prints the plan."
    runs = json.loads(PROOF.read_text())["runs"]
    parts = []
    for device, label in (("cuda", "with a {gpu} GPU and {threads} CPU threads"), ("cpu", "without a GPU on {threads} CPU threads")):
        chosen = [r for r in runs if r["device"] == device]
        if chosen:
            slowest = max(chosen, key=lambda r: r["minutes"])
            parts.append(f"{slowest['minutes']:.0f} minutes {label.format(gpu=slowest['gpu'], threads=slowest['cpu_threads'])}")
    return "Our test runs of all cells took " + ", and ".join(parts) + ". A slower machine takes longer."


# ----------------------------------------------------------------------------------------------------- the notebook


def cells() -> list[tuple[str, str]]:
    data = tiny()
    n = numbers()
    facts, missing = real_facts()
    real = [("markdown", REAL_TEXT), ("code", REAL.replace("__REAL__", json.dumps(facts, separators=(",", ":")))),
            ("markdown", REAL_AFTER)] if not missing else [("markdown", REAL_PENDING)]
    words = {
        "__REPOSITORY__": REPOSITORY, "__COLAB__": COLAB, "__FOLDERS__": " ".join(FOLDERS),
        "__CODE__": "\n".join(f"| [`{path}`]({REPOSITORY}/blob/main/{path}) | {what} |" for path, what in CODE),
        "__UPDATES_CPU__": f"{CPU_UPDATES:,}", "__UPDATES_GPU__": f"{n['updates']:,}",
        "__SEEDS__": str(len(data["meta"]["seeds"])), "__RUNTIME__": runtime_text(), "__WEIGHTS__": weights_text(data),
        "__LIVE__": repr(LIVE), "__STORED__": stored_literal(), "__REAL_SECTION__": str(not missing),
        "__START_PI0__": f"{n['start']['pi0'][1]:,.0f}", "__START_FAST__": f"{n['start']['pi0_fast'][1]:,.0f}",
        "__START_JOINT__": f"{n['start']['pi05_joint'][1]:,.0f}", "__SPREAD__": f"{n['spread']:,}",
        "__PI0_STATE__": link("pi0.py", 151, 157), "__FAST_STATE__": link("tokenizer.py", 69, 70),
        "__PI05_STATE__": link("tokenizer.py", 24, 29), "__PI0_TIME__": link("pi0.py", 170, 179),
        "__PI05_TIME__": link("pi0.py", 162, 169), "__PI05_NORM__": link("gemma.py", 127, 131),
        "__FLOW_LOSS__": link("pi0.py", 197, 214), "__TOKEN_LOSS__": link("pi0_fast.py", 224, 233),
    }
    setup = SETUP.replace("__UPDATES_GPU__", str(n["updates"])).replace("__UPDATES_CPU__", str(CPU_UPDATES))
    out = [("markdown", INTRO), ("markdown", SETUP_TEXT), ("code", setup),
           ("markdown", TASK_TEXT), ("code", TASK), ("markdown", TASK_AFTER),
           ("markdown", DATA_TEXT), ("code", DATA), ("markdown", DATA_AFTER),
           ("markdown", MODELS_TEXT), ("code", TOKENS), ("markdown", TOKENS_AFTER),
           ("markdown", TRAIN_TEXT), ("code", TRAIN), ("markdown", TRAIN_AFTER), ("code", CURVE), ("markdown", CURVE_AFTER),
           ("markdown", ACT_TEXT), ("code", ACT), ("markdown", ACT_AFTER), ("code", STEPS), ("markdown", STEPS_AFTER),
           ("code", ROLLOUT), ("markdown", ROLLOUT_AFTER),
           ("markdown", EVAL_TEXT), ("code", EVAL), ("markdown", EVAL_AFTER), ("code", STORED_PLOT), ("markdown", STORED_AFTER),
           ("markdown", TIME_TEXT), ("code", TIME), ("markdown", TIME_AFTER),
           *real, ("markdown", findings_text()),
           ("markdown", CHECK_TEXT), ("code", GRADIENT), ("markdown", TEST_TEXT), ("code", TESTS),
           ("markdown", ABOUT)]
    done = []
    for kind, text in out:
        for old, new in words.items():
            text = text.replace(old, new)
        done.append((kind, text.strip("\n")))
    return done


def to_jupyter(text: str) -> str:
    """The math form of the repository documents -> the math form that a notebook renders."""
    text = re.sub(r"```math\n(.*?)\n```", lambda match: "$$\n" + match.group(1) + "\n$$", text, flags=re.S)
    return re.sub(r"\$`([^`\n]+)`\$", r"$\1$", text)


def build() -> dict:
    """The notebook as a dict in the nbformat 4 form, without outputs."""
    notebook_cells = []
    for index, (kind, text) in enumerate(cells()):
        source = to_jupyter(text) if kind == "markdown" else text
        cell = {"cell_type": kind, "id": f"cell-{index:02d}", "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            if "# @title" in text:
                cell["metadata"] = dict(HIDDEN)
        notebook_cells.append(cell)
    return {"cells": notebook_cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}, "accelerator": "GPU",
                         "colab": {"name": NOTEBOOK, "provenance": [], "gpuType": "T4"}},
            "nbformat": 4, "nbformat_minor": 5}


def text_of_notebook() -> str:
    return json.dumps(build(), indent=1, ensure_ascii=False) + "\n"


def markdown() -> str:
    return "\n\n".join(text for kind, text in cells() if kind == "markdown") + "\n"


def collect(folders: list[str]) -> dict:
    """proof.json from executed runs: each folder holds run.ipynb (executed), run_meta.json and family_out/summary.json."""
    runs = []
    for folder in map(pathlib.Path, folders):
        meta, summary = (json.loads((folder / name).read_text()) for name in ("run_meta.json", "family_out/summary.json"))
        executed = json.loads((folder / "run.ipynb").read_text())
        code = [c for c in executed["cells"] if c["cell_type"] == "code"]
        errors = sum(o["output_type"] == "error" for c in code for o in c["outputs"])
        runs.append({"name": meta["name"], "exit_status": meta["status"], "minutes": round(meta["wall_s"] / 60, 1),
                     "code_cells": len(code), "code_cells_that_ran": sum(c["execution_count"] is not None for c in code),
                     "errors": errors, **summary})
    return {"what": "Local runs of the notebook with jupyter nbconvert --execute in an empty folder", "runs": runs}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 when the notebook differs from a new build")
    parser.add_argument("--markdown", metavar="FILE", help="write the text cells to FILE and stop")
    parser.add_argument("--collect", nargs="+", metavar="RUN", help="write proof/proof.json from executed runs")
    args = parser.parse_args()
    if args.markdown:
        pathlib.Path(args.markdown).write_text(markdown())
        return 0
    if args.collect:
        PROOF.parent.mkdir(parents=True, exist_ok=True)
        PROOF.write_text(json.dumps(collect(args.collect), indent=1) + "\n")
        print(f"[build] {len(args.collect)} runs -> proof/{PROOF.name}")
        return 0
    text, path = text_of_notebook(), HERE / NOTEBOOK
    if args.check:
        old = not path.exists() or path.read_text() != text
        print("[build] the notebook is old" if old else "[build] the notebook is up to date")
        return int(old)
    path.write_text(text)
    print(f"[build] {NOTEBOOK}: {len(json.loads(text)['cells'])} cells, {len(text) / 1e3:.0f} kB")
    missing = real_facts()[1]
    print(f"[build] the real models are not complete yet: {missing}" if missing else "[build] with the facts of the real models")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
