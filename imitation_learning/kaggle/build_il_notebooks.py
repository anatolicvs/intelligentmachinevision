"""Build the two Kaggle notebooks of imitation_learning/kaggle/ from the files of the repository (ours).

    python imitation_learning/kaggle/build_il_notebooks.py              # write both notebooks
    python imitation_learning/kaggle/build_il_notebooks.py --check      # exit 1 when a notebook is old
    python imitation_learning/kaggle/build_il_notebooks.py --stage DIR  # write DIR/<slug>/ with kernel-metadata.json
    python imitation_learning/kaggle/build_il_notebooks.py --markdown FILE   # the text cells, for the linters

A notebook carries each lesson file unchanged in a `%%writefile` cell, so it runs without a clone of this repository.
Those cells sit right after the introduction and are folded on Kaggle (cell metadata `_kg_hide-input`); the story
cells follow, and the parity checks and tests sit in an appendix at the end.
`stale_files` names each carried file that differs from the file of the repository. The test of this folder calls it.
Pattern: fundamentals/mppi/build_notebook.py.

| Notebook | Experiment | Kaggle accelerator |
|---|---|---|
| bc_dagger_compounding_error.ipynb | BC against DAgger on a toy lane (tutorials/icml2018_il/) | none |
| compvla_hub_inference.ipynb | our CompVLA fine-tune of pi0 from the Hub, replayed on the held-out episodes | GPU T4 x2 |
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE_FOLDER = "lesson_src"
KAGGLE_USER = "aytacozkan"
COMPVLA_COMMIT = "8393e22e01ee90cd884c8198a4151c9166aca34e"

BC_RESULTS = REPO / "imitation_learning/tutorials/icml2018_il/figures/compounding_error.json"
VLA_RESULTS = REPO / "integrations/compvla/results"

# ------------------------------------------------------------------ notebook 1: BC against DAgger

BC_TITLE = r"""
# Behavioral Cloning vs DAgger: Watch a Small Mistake Snowball

Imitation learning looks easy. You record an expert, you train a model to copy it, and you are done.
Behavioral cloning (BC) does exactly that, and on a robot it often works for a few seconds before it quietly falls
apart. The learner only ever saw the states the expert visited. The first small slip puts it somewhere the expert
never went, it has no idea what to do there, and the error stays with it for the rest of the episode.
Ross and Bagnell (2010) turned this into a bound: the expected cost of BC can grow with the square of the episode
length $`T`$. DAgger (Ross, Gordon and Bagnell, 2011) lets the learner drive and asks the expert what it should
have done in the states the learner actually reached. Its cost grows only linearly in $`T`$.

This notebook makes both claims visible on the smallest task that still shows the effect: a car on a lane.
You will look at the data each learner is trained on, train DAgger live and watch its cost fall round by round,
watch both learners drive after the same slip, and finally measure the cost at five horizons, with intervals
over seeds, and fit the growth rate on a log-log plot.

Everything runs on one CPU core and took about a minute in our tests (40 to 64 s). No accelerator is needed.
"""

BC_SETUP_TEXT = """
## Setup

The cells below are folded away on Kaggle. They install NumPy and Matplotlib if they are missing and write the
two files of the lesson to the working folder: `compounding_error_lab.py`, about 140 lines with the lane, the
expert, the learner, BC and DAgger, and its three tests. Unfold them if you want to read the lab itself.
Set `QUICK = True` in the first cell for a shorter run with three horizons and two seeds.
"""

BC_SETTINGS = '''
import os
import time

T_START = time.time()
QUICK = os.environ.get("IL_QUICK", "0") == "1"  # True: 3 horizons and 2 seeds instead of 5 and 5
OUT = os.environ.get("IL_OUT", "il_out")  # folder for the figures and the results file

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # the experiment uses one core
os.environ.setdefault("MPLBACKEND", "Agg")
os.makedirs(OUT, exist_ok=True)
'''

BC_INSTALL = '''
import importlib.util
import subprocess
import sys

NEEDED = {"numpy": "numpy", "matplotlib": "matplotlib", "PIL": "pillow", "pytest": "pytest"}


def install_missing(needed):
    """Installs a package only when the import fails. A complete environment gets no change."""
    missing = [package for module, package in needed.items() if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    return missing


print("installed:", install_missing(NEEDED) or "nothing, each package is present")
'''

BC_IMPORTS = f'''
import base64
import io
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import HTML, Image, Markdown, display
from PIL import Image as PILImage

LESSON = "{SOURCE_FOLDER}/imitation_learning/tutorials/icml2018_il"
sys.path.insert(0, os.path.abspath(LESSON))
import compounding_error_lab as lab

BC_COLOR, DAGGER_COLOR = "#dc2626", "#2563eb"


def show(fig, name):
    """Saves a figure to OUT and shows it below the cell."""
    fig.savefig(f"{{OUT}}/{{name}}.png", bbox_inches="tight")
    plt.close(fig)
    display(Image(f"{{OUT}}/{{name}}.png"))


def show_gif(frames, name, milliseconds):
    """Saves RGB frames as an animated GIF in OUT and shows it below the cell."""
    images = [PILImage.fromarray(frame) for frame in frames]
    palette = PILImage.fromarray(np.concatenate(frames[:: max(1, len(frames) // 8)], axis=0)).quantize(colors=64)
    images = [image.quantize(palette=palette, dither=PILImage.Dither.NONE) for image in images]
    buffer = io.BytesIO()
    images[0].save(buffer, format="GIF", save_all=True, append_images=images[1:], duration=milliseconds, loop=0)
    with open(f"{{OUT}}/{{name}}.gif", "wb") as handle:
        handle.write(buffer.getvalue())
    display(HTML(f'<img src="data:image/gif;base64,{{base64.b64encode(buffer.getvalue()).decode()}}">'))


def canvas_rgb(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
'''

BC_LANE_TEXT = r"""
## The lane, the expert and what BC learns from it

The lane has 101 positions, from -50 to 50, with the centre at 0. At each step the car can steer left, keep
straight or steer right, which moves it by -1, 0 or +1. The expert always steers back towards the centre.
The cost of an episode is the number of steps the car spends away from the centre.

The learner is deliberately simple: a lookup table from position to action, filled with the majority expert label
of every position it has data for. To model an imperfect learner, it picks a wrong action with probability
$`\varepsilon = 0.01`$ in a position it knows. In a position it has never seen, it falls back on its most common
training label, much as a classifier extrapolates.

The next cell records 20 expert demonstrations of 40 steps and trains BC on them. Look at where the data lies.
"""

BC_LANE = '''
demo_rng = np.random.default_rng(0)
demonstrations = [lab.rollout(lab.expert, 40, demo_rng)[0] for _ in range(20)]
bc_states = [state for drive in demonstrations for state in drive]
bc = lab.train_bc(eps=0.01, T=40, n_demos=20, rng=np.random.default_rng(0))

print(f"expert demonstrations: {len(demonstrations)} drives, {len(bc_states)} recorded states")
print(f"distinct positions in the data: {sorted(set(bc_states))}")
print(f"positions in the BC table: {sorted(bc.table)}")
print(f"BC action in a position it never saw: {lab.ACTIONS[bc.default]} (0 = keep straight)")
'''

BC_LANE_AFTER = """
Every single recorded state is the centre of the lane. The expert never makes a mistake, so it never shows how to
recover from one, and BC learns exactly one row: "at the centre, keep straight". Anywhere else it keeps straight
too, because that is its most common label. More demonstrations would not help: each one adds more copies of the
same state.

## DAgger: let the learner drive, let the expert correct

DAgger starts like BC, from the expert demonstrations. Then it runs rounds. In each round the current learner
drives 20 episodes, slips included, and the expert labels every state the learner visited with the action it would
have taken. The new pairs join the data set and the table is refit on all of it.

The next cell trains DAgger live for 10 rounds and, after every round, measures the expected cost of the current
learner on 500 fresh episodes. The training loop is written out here so you can follow it; the last line checks
that it gives the same table as `lab.train_dagger` of the lesson.
"""

BC_LIVE = '''
def dagger_rounds(eps=0.01, T=40, iterations=10, rollouts_per_iter=20, seed=0, eval_episodes=500):
    """lab.train_dagger, step by step, with the expected cost after each round. Evaluation uses its own stream."""
    rng = np.random.default_rng(seed)
    judge = np.random.default_rng(1000 + seed)
    states = [s for _ in range(rollouts_per_iter) for s in lab.rollout(lab.expert, T, rng)[0]]
    learner = lab.TabularLearner(eps)
    learner.fit(states, [lab.expert(s) for s in states])
    history = [{"round": 0, "states": len(states), "positions": len(learner.table),
                "cost": lab.expected_cost(learner, T, eval_episodes, judge)}]
    for round_number in range(1, iterations + 1):
        for _ in range(rollouts_per_iter):
            states += lab.rollout(lambda x: learner.act(x, rng), T, rng)[0]  # the learner drives
        learner.fit(states, [lab.expert(s) for s in states])  # the expert labels what the learner saw
        history.append({"round": round_number, "states": len(states), "positions": len(learner.table),
                        "cost": lab.expected_cost(learner, T, eval_episodes, judge)})
    return learner, states, history


start = time.time()
dagger, dagger_states, history = dagger_rounds()
bc_cost = lab.expected_cost(bc, 40, 500, np.random.default_rng(1000))
for row in history:
    print(f"round {row['round']:2d}: {row['states']:5d} labelled states, {row['positions']:2d} positions known, "
          f"expected cost at T = 40: {row['cost']:.2f}")
print(f"BC, measured the same way: {bc_cost:.2f}    time for training and evaluation: {time.time() - start:.1f} s")
same = dagger.table == lab.train_dagger(eps=0.01, T=40, iterations=10, rollouts_per_iter=20,
                                        rng=np.random.default_rng(0)).table
print("the loop above gives the same table as lab.train_dagger:", same)
assert same

fig, (left, right) = plt.subplots(1, 2, figsize=(11.0, 3.6), dpi=110)
left.plot([row["round"] for row in history], [row["cost"] for row in history], "-o", color=DAGGER_COLOR,
          label="DAgger after each round")
left.axhline(bc_cost, color=BC_COLOR, linestyle="--", label="behavioral cloning")
left.set_xlabel("DAgger round")
left.set_ylabel("expected cost per episode, T = 40")
left.set_ylim(bottom=0)
left.grid(alpha=0.3)
left.legend(fontsize=8)
positions = np.arange(-3, 4)
right.bar(positions - 0.2, [bc_states.count(int(p)) for p in positions], width=0.4, color=BC_COLOR, label="BC data")
right.bar(positions + 0.2, [dagger_states.count(int(p)) for p in positions], width=0.4, color=DAGGER_COLOR,
          label="DAgger data after 10 rounds")
right.set_yscale("log")
right.set_xlabel("lane position (0 = centre)")
right.set_ylabel("labelled states")
right.legend(fontsize=8)
fig.suptitle("DAgger trains on the states its own mistakes lead to", fontsize=10)
fig.tight_layout()
show(fig, "dagger_training")
'''

BC_LIVE_AFTER = """
On the left, round 0 is plain BC: the same 20 demonstrations. A single round of letting the learner drive is enough
to cut the expected cost by more than a factor of ten. The later rounds only add more copies of the same few
positions, and their small ups and downs are the noise of 500 evaluation episodes. The right panel shows why one
round suffices. BC's data is a single bar at the centre. DAgger's data also holds the two positions next to the
centre, each labelled "steer back", which is exactly what a learner needs after a slip. With $`\\varepsilon = 0.01`$
a second slip in the same direction is rare, so in this run the table never grows beyond these three positions. Note the
log scale on the right: the centre still dominates, because a good learner spends most of its time there.

## Same slip, two outcomes

Now let both learners drive. To make the comparison fair, both are pushed off the centre by the same forced slip at
step 5. The animation shows the centre of the lane from above, with time running to the right.
"""

BC_DRIVE = '''
def drive(learner, T=40, slip_at=5, seed=1):
    """One drive with a forced slip to the right at step slip_at. Returns the positions after each step."""
    rng = np.random.default_rng(seed)
    x, path = 0, []
    for t in range(T):
        action = 2 if t == slip_at else learner.act(x, rng)  # index 2 = steer right
        x = int(np.clip(x + lab.ACTIONS[action], -lab.LANE_HALF_WIDTH, lab.LANE_HALF_WIDTH))
        path.append(x)
    return path


paths = {"Behavioral cloning": (drive(bc), BC_COLOR), "DAgger": (drive(dagger), DAGGER_COLOR)}
for name, (path, _) in paths.items():
    print(f"{name:19s} positions after the slip: {path[5:13]} ...   steps off the centre: {sum(x != 0 for x in path)} of 40")

fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.4), dpi=90, sharex=True)
artists = []
for ax, (name, (path, color)) in zip(axes, paths.items()):
    ax.axhspan(-0.5, 0.5, color="#e5e7eb")
    ax.axhline(2.5, color="#6b7280", linewidth=2)
    ax.axhline(-2.5, color="#6b7280", linewidth=2)
    ax.set_ylim(-3, 3)
    ax.set_xlim(-1, 41)
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_ylabel("position", fontsize=8)
    ax.set_title(name, fontsize=9, loc="left")
    trail, = ax.plot([], [], "-", color=color, linewidth=2)
    car, = ax.plot([], [], "s", color=color, markersize=9)
    note = ax.text(40.5, -2.2, "", ha="right", fontsize=8)
    artists.append((trail, car, note, path))
axes[-1].set_xlabel("step")
fig.tight_layout()
frames = []
for t in range(41):
    for trail, car, note, path in artists:
        shown = [0] + path[:t]
        trail.set_data(range(len(shown)), shown)
        car.set_data([len(shown) - 1], [shown[-1]])
        off = sum(x != 0 for x in path[:t])
        note.set_text(f"off the centre: {off} step" + ("" if off == 1 else "s"))
    frames.append(canvas_rgb(fig))
frames += [frames[-1]] * 8  # hold the last frame
plt.close(fig)
show_gif(frames, "same_slip", 150)
'''

BC_DRIVE_AFTER = """
Both cars slip to position 1 at step 5. DAgger has seen position 1 in its data, so it steers back at once and loses
a single step. BC has never seen position 1, falls back on "keep straight" and drives off the centre for the rest
of the episode. That is the whole mechanism of compounding error in one picture: the cost of a slip is not one step,
it is every remaining step, so a slip early in a long episode is very expensive.

## How the cost grows with the horizon

A slip happens with probability $`\\varepsilon`$ at each step the learner spends at the centre, and for BC it costs
up to all remaining steps. Summed over an episode of $`T`$ steps that gives roughly $`\\varepsilon T^2/2`$.
For DAgger each slip costs about one step, so roughly $`\\varepsilon T`$. On a log-log plot a power law is a
straight line whose slope is the exponent, so we expect a slope near 2 for BC and near 1 for DAgger.

The next cell trains fresh BC and DAgger learners for five horizons and five seeds and measures each on 2000
episodes, the setting of the repository. It took 32 to 45 s in our tests.
"""

BC_RUN = '''
T_QUANTILE = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def interval(values):
    """Mean and 95 % t-interval over seeds."""
    values = np.asarray(values, dtype=float)
    half = T_QUANTILE[len(values) - 1] * values.std(ddof=1) / np.sqrt(len(values))
    return values.mean(), values.mean() - half, values.mean() + half


start = time.time()
if QUICK:
    results = lab.run(eps=0.01, horizons=(10, 20, 40), seeds=(0, 1), episodes=1500)
else:
    results = lab.run()
seconds = time.time() - start

horizons, seeds = results["horizons"], sorted({row["seed"] for row in results["rows"]})
per_seed = {name: np.array([[next(r[name] for r in results["rows"] if r["T"] == T and r["seed"] == s) for s in seeds]
                            for T in horizons]) for name in ("bc_cost", "dagger_cost")}
print(f"{len(horizons)} horizons x {len(seeds)} seeds in {seconds:.0f} s. Mean cost per episode, 95 % interval over seeds:")
print(f"{'T':>5s} {'behavioral cloning':>26s} {'DAgger':>24s}")
for i, T in enumerate(horizons):
    row = [interval(per_seed[name][i]) for name in ("bc_cost", "dagger_cost")]
    print(f"{T:5d} {row[0][0]:9.3f} [{row[0][1]:7.3f}, {row[0][2]:7.3f}] {row[1][0]:7.3f} [{row[1][1]:6.3f}, {row[1][2]:6.3f}]")

slopes = {name: results["summary"][name]["loglog_slope"] for name in ("bc_cost", "dagger_cost")}
seed_slopes = {name: [np.polyfit(np.log(horizons), np.log(per_seed[name][:, j]), 1)[0] for j in range(len(seeds))]
               for name in ("bc_cost", "dagger_cost")}
for name, label in (("bc_cost", "behavioral cloning"), ("dagger_cost", "DAgger")):
    mean, low, high = interval(seed_slopes[name])
    print(f"log-log slope of {label}: {slopes[name]:.3f} for the mean curve; one fit per seed gives {mean:.2f} [{low:.2f}, {high:.2f}]")
'''

BC_FIGURE_INTRO = """
The figure puts the same numbers on log-log axes, with the intervals as error bars and the two rough predictions
dotted.
"""

BC_FIGURE = '''
Ts = np.array(horizons)
fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=120)
for name, color, label in (("bc_cost", BC_COLOR, "Behavioral cloning"), ("dagger_cost", DAGGER_COLOR, "DAgger")):
    rows = np.array([interval(per_seed[name][i]) for i in range(len(Ts))])
    ax.errorbar(Ts, rows[:, 0], yerr=[rows[:, 0] - rows[:, 1], rows[:, 2] - rows[:, 0]], fmt="-o", color=color,
                capsize=3, label=f"{label} (slope {slopes[name]:.2f})")
ax.loglog(Ts, results["eps"] * Ts**2 / 2, ":", color=BC_COLOR, alpha=0.6, label="eps T^2 / 2")
ax.loglog(Ts, results["eps"] * Ts, ":", color=DAGGER_COLOR, alpha=0.6, label="eps T")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("horizon T (steps)")
ax.set_ylabel("expected cost per episode")
ax.set_title(f"Compounding error, eps = {results['eps']}", fontsize=10)
ax.legend(fontsize=8)
ax.grid(True, which="both", alpha=0.25)
fig.tight_layout()
show(fig, "compounding_error")

EXPECTED = json.loads(r"""__EXPECTED__""")  # imitation_learning/tutorials/icml2018_il/figures/compounding_error.json
repo = {name: EXPECTED["summary"][name]["loglog_slope"] for name in ("bc_cost", "dagger_cost")}
display(Markdown(
    f"The repository ran the same experiment with the same seeds and stored slopes of {repo['bc_cost']} for BC and "
    f"{repo['dagger_cost']} for DAgger. This run gives {slopes['bc_cost']} and {slopes['dagger_cost']}"
    + (", the same numbers, as fixed seeds should." if slopes == repo else
       " with fewer horizons and seeds, so small differences are expected.")))
'''

BC_FIGURE_TEXT = """
The two curves separate by a factor that itself grows with $`T`$: at the longest horizon of the full run, 160
steps, BC pays about 81 steps off the centre per episode while DAgger pays about 2. The intervals are narrow
because every point averages thousands of episodes.

Notice also that BC falls below the dotted $`\\varepsilon T^2/2`$ line from about 40 steps on, and the gap widens
with $`T`$. In a long episode a slip becomes likely (at 160 steps the chance of at least one is about 80 %), and the
cost of an episode cannot exceed $`T`$, so the growth flattens and the measured slope stays a little under the
theoretical 2.
"""

BC_TAKEAWAY = """
## What to take away

More demonstrations would not rescue BC here, because every demonstration covers the same states. What helps is
data from the states the learner itself reaches, labelled by the expert. That is the price of DAgger: the expert
has to stay available and answer questions about states it would never have visited on its own. On a real system
that means an operator who can label, or a scripted or privileged expert in simulation.

The lane is a toy on purpose. The learner is a lookup table with a fixed error rate, so it cannot generalise between
positions the way a neural network does, and an unknown state always gets the worst-case action. The theorems are in
the two papers; this notebook shows the two growth rates they predict on one small, fully transparent example.
"""

BC_APPENDIX_TEXT = """
## Appendix: checks

The first cell compares every number of this run with the results file of the repository. With fixed seeds the
full run must match exactly; the quick run checks the slopes against the limits of the lesson's test instead.
The second cell runs the three tests of the lesson: BC data holds only expert states, DAgger data covers learner
states, and the two growth rates.
"""

BC_COMPARE = '''
def numbers(value, prefix=""):
    """All numbers of a nested result as {path: number}."""
    if isinstance(value, dict):
        return {k2: v2 for key, item in value.items() for k2, v2 in numbers(item, f"{prefix}/{key}").items()}
    if isinstance(value, list):
        return {k2: v2 for index, item in enumerate(value) for k2, v2 in numbers(item, f"{prefix}/{index}").items()}
    return {prefix: float(value)}


if QUICK:
    comparison = {"mode": "reduced", "bc_slope_over_1.7": slopes["bc_cost"] > 1.7,
                  "dagger_slope_0.8_to_1.2": 0.8 < slopes["dagger_cost"] < 1.2}
    ok = comparison["bc_slope_over_1.7"] and comparison["dagger_slope_0.8_to_1.2"]
else:
    ours, theirs = numbers(results), numbers(EXPECTED)
    largest = max(abs(ours[key] - theirs[key]) for key in theirs)
    comparison = {"mode": "full", "numbers_compared": len(theirs), "same_keys": sorted(ours) == sorted(theirs),
                  "numbers_equal": sum(ours[key] == theirs[key] for key in theirs), "largest_difference": largest}
    ok = comparison["same_keys"] and comparison["numbers_equal"] == len(theirs)
print(comparison)
print("this run reproduces the repository:" if not QUICK else "the reduced run passes the limits of the test:", ok)

with open(f"{OUT}/bc_dagger_results.json", "w") as handle:
    json.dump({"meta": {"quick": QUICK, "numpy": np.__version__, "python": sys.version.split()[0],
                        "experiment_seconds": round(seconds, 1)},
               "results": results, "comparison": comparison, "reproduced": bool(ok)}, handle, indent=1)
assert ok, "the numbers differ from the repository"
'''

BC_TESTS = '''
test = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", LESSON],
                      capture_output=True, text=True)
print("tests of the lesson:", test.stdout.strip().splitlines()[-1] if test.stdout.strip() else "no output")
assert test.returncode == 0, test.stdout[-1500:] + test.stderr[-600:]
print(f"total time of the notebook: {time.time() - T_START:.0f} s")
'''

BC_SOURCES = r"""
## Sources and licenses

| Part | Source |
|---|---|
| BC bound $`O(T^2\varepsilon)`$ | Ross and Bagnell, "Efficient Reductions for Imitation Learning", AISTATS 2010 |
| DAgger | Ross, Gordon and Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning", AISTATS 2011 |
| Teaching form | Yue and Le, imitation learning tutorial, ICML 2018, slides 19, 28 and 32 |
| Code | Our own lesson `imitation_learning/tutorials/icml2018_il/` (lab and tests). License of the code: Apache-2.0 |

The notebook holds no slide and no file of the tutorial.
"""

# ------------------------------------------------------------------ notebook 2: CompVLA from the Hub

VLA_TITLE = r"""
# CompVLA: A Robot Policy That Decides How Hard to Push

Most vision-language-action models (VLAs) answer one question: where should the hand go next? That is enough to
pick up a cube, but not to press a stiff button, wipe a whiteboard or tip a box onto its side. Those tasks are about
force. Push too softly and nothing happens; push too hard and something gives way.

CompVLA (Kim et al., 2026) gives a VLA a second kind of output. Next to the motion, every action also says how stiff
the arm should be and how far behind the surface its target should sit. A compliance controller turns the two into a
force. We fine-tuned the open $`\pi_0`$ model with the CompVLA recipe on the four tasks of the CompVLA data set and
published the four policies on the Hugging Face Hub.

In this notebook you take the policy for one task, pressing the button of a cup dispenser, and confront it with
demonstrations it never saw during training. You will look at a held-out demonstration through the robot's three
cameras, download the published weights, replay every held-out episode through the policy, watch the force it asks
for next to the force the demonstrator applied, and measure the error with a confidence interval across episodes.

Everything here is open loop: the policy looks at recorded frames, and we compare its answer with what the
demonstrator did next. No robot moves. The robot in the videos is the Franka Research 3 of the data set authors,
recorded while a person guided it.

The notebook needs the "GPU T4 x2" accelerator (it uses one GPU) and the internet. Most of its run time goes into
building the pinned Python environment and downloading 8.2 GB of weights.
"""

VLA_SETUP_TEXT = """
## Setup

The policy class lives in the CompVLA code, and our weights need the exact package versions we trained with:
LeRobot 0.4.3 and PyTorch 2.7.1 on Python 3.11. The hidden cells below build that environment in the temporary
folder, clone the CompVLA code at the commit of our training, and write our small helper tool to disk. The policy runs
in that environment as a separate process, so this notebook's own kernel keeps its packages. The first cell holds the
options you may want to change.
"""

VLA_SETTINGS = '''
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

T_START = time.time()
TASK = os.environ.get("COMPVLA_TASK", "Dispense")  # Dispense, Erase, Pivot or PnP
EPISODE = int(os.environ.get("COMPVLA_EPISODE", "0"))  # the held-out episode that the figures show
STRIDE = int(os.environ.get("COMPVLA_STRIDE", "25"))  # one prediction every STRIDE frames; 25 puts the chunks end to end
MODE = os.environ.get("COMPVLA_MODE", "demo")  # "heldout" adds the full held-out test of the repository to the appendix
'''

VLA_PLUMBING = '''
MODEL_REPO = os.environ.get("COMPVLA_SOURCE", "anatolicvs/compvla-pi0-finetune")  # or a folder with its layout
DATA_REPO = os.environ.get("COMPVLA_DATA", "anatolicvs/compvla-heldout-lerobot")  # or a folder with its layout
CAP_GB = float(os.environ.get("COMPVLA_CAP_GB", "0"))  # more than 0: PyTorch gets at most this much GPU memory
WORKERS = int(os.environ.get("COMPVLA_WORKERS", "2"))  # processes that decode the videos
OUT = Path(os.environ.get("COMPVLA_OUT", "vla_out"))  # small results and figures: the output of the notebook
WORK = Path(tempfile.gettempdir()) / "compvla_work"  # large intermediate files stay out of the output
OUT.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)

GPUS = []
if shutil.which("nvidia-smi"):
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True)
    GPUS = gpu.stdout.strip().splitlines() if gpu.returncode == 0 else []
print(f"task {TASK}, GPU: {GPUS[0] if GPUS else 'none'}")
assert GPUS, "this notebook needs a GPU with 16 GB: on Kaggle select the accelerator GPU T4 x2"


def hub_token():
    """The Hugging Face token from the Kaggle secret store, or None. A public repository needs no token."""
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


ENV = dict(os.environ, TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
ENV.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one GPU is sufficient
ENV.pop("PYTHONPATH", None)
token = hub_token()
if token:
    ENV["HF_TOKEN"] = token  # only the child processes that download files get the token
del token
'''

VLA_ENV = f'''
def run(command, **kwargs):
    """Runs a command quietly and shows its output only when it fails."""
    done = subprocess.run(command, capture_output=True, text=True, **kwargs)
    if done.returncode != 0:
        print(done.stdout[-2000:], done.stderr[-2000:])
        raise RuntimeError(f"failed: {{' '.join(str(part) for part in command)}}")


LOCK = "{SOURCE_FOLDER}/integrations/compvla/requirements-compvla.lock.txt"
TOOL = "{SOURCE_FOLDER}/imitation_learning/kaggle/compvla_hub_check.py"
PYTHON = os.environ.get("COMPVLA_PYTHON")  # an interpreter that has the versions of the lock file already
start = time.time()
if not PYTHON:
    if shutil.which("uv") is None:
        run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    venv = Path(tempfile.gettempdir()) / "compvla_venv"
    shutil.rmtree(venv, ignore_errors=True)
    run(["uv", "venv", "--python", "3.11", str(venv)])
    # No cache: the disk holds each package one time only.
    run(["uv", "pip", "sync", "--quiet", "--no-cache", "--python", str(venv / "bin" / "python"), LOCK])
    PYTHON = str(venv / "bin" / "python")

CODE = os.environ.get("COMPVLA_CODE")  # a folder with the CompVLA code at the commit below
if not CODE:
    CODE = "{SOURCE_FOLDER}/third_party/CompVLA"
    if not Path(CODE, "models", "compvla").is_dir():
        run(["git", "clone", "--quiet", "https://github.com/compvla/CompVLA.git", CODE])
        run(["git", "-C", CODE, "checkout", "--quiet", "{COMPVLA_COMMIT}"])


def tool(mode, *options, source=None):
    """Runs the helper tool in the policy environment and returns its results file as a dict."""
    out = WORK / f"{{mode}}.json"
    command = [PYTHON, TOOL, "--mode", mode, "--task", TASK, "--source", str(source or MODEL_REPO), "--data", DATA_REPO,
               "--code", CODE, "--workers", str(WORKERS), "--out", str(out), *options]
    if CAP_GB > 0:
        command += ["--cap-gb", str(CAP_GB)]
    run(command, env=ENV)
    return json.loads(out.read_text())


versions = subprocess.run([PYTHON, "-c", "import lerobot, torch; print(lerobot.__version__, torch.__version__)"],
                          capture_output=True, text=True, env=ENV).stdout.split()
print(f"policy environment ready in {{time.time() - start:.0f}} s: LeRobot {{versions[0]}}, PyTorch {{versions[1]}}")
'''

VLA_KERNEL = f'''
import base64
import io

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import HTML, Image, Markdown, display
from PIL import Image as PILImage

sys.path.insert(0, os.path.abspath("{SOURCE_FOLDER}/integrations/compvla"))
import open_loop_metrics as om  # NumPy only: the names of the 26 action numbers and the errors in physical units

POLICY_COLOR, DEMO_COLOR = "#2563eb", "#111827"


def show(fig, name):
    """Saves a figure to OUT and shows it below the cell."""
    fig.savefig(OUT / f"{{name}}.png", bbox_inches="tight")
    plt.close(fig)
    display(Image(str(OUT / f"{{name}}.png")))


def force_of(actions):
    """Size of the commanded force in N: contact stiffness times the virtual displacement."""
    return np.linalg.norm(om.commanded_force(actions), axis=-1)


def speed_of(actions):
    """Speed of the hand in mm/s."""
    return 1000 * np.linalg.norm(actions[..., om.LINEAR], axis=-1)
'''

VLA_EPISODE_TEXT = """
## A demonstration the policy never saw

The CompVLA data set holds demonstrations of four contact tasks, recorded at 10 frames per second with three
cameras: one on the wrist and two in front of the robot. We trained on the first 100 demonstrations of each task and
kept the rest aside. The next cell downloads the held-out part of the dispenser task, about 70 MB, and decodes one
episode at a small size so we can look at it.
"""

VLA_EPISODE = '''
episode_info = tool("episode", "--episode", str(EPISODE))
episode = np.load(WORK / "episode.npz")
fps, lengths = episode_info["fps"], episode_info["episode_lengths"]
print(f'instruction of the task: "{episode_info["instruction"]}"')
print(f"held-out episodes: {len(lengths)}, from {min(lengths) / fps:.1f} s to {max(lengths) / fps:.1f} s long, "
      f"{sum(lengths)} frames in total")
print(f"episode {EPISODE}: {episode_info['frames']} frames, {episode_info['frames'] / fps:.1f} s")

actions = episode["action"]
seconds = np.arange(len(actions)) / fps
force = force_of(actions)
moments = np.linspace(0, len(actions) - 1, 6).round().astype(int)
cameras = (("front", "front camera"), ("front_right", "front right camera"), ("end_effector", "wrist camera"))
fig = plt.figure(figsize=(12.0, 7.6), dpi=90)
grid = fig.add_gridspec(4, 6, height_ratios=[1, 1, 1, 1.25], hspace=0.08, wspace=0.03)
for row, (camera, label) in enumerate(cameras):
    for column, frame in enumerate(moments):
        ax = fig.add_subplot(grid[row, column])
        ax.imshow(episode[f"frames_{camera}"][frame])
        ax.set_xticks([])
        ax.set_yticks([])
        if column == 0:
            ax.set_ylabel(label, fontsize=8)
        if row == 0:
            ax.set_title(f"t = {seconds[frame]:.1f} s", fontsize=8)
ax = fig.add_subplot(grid[3, :])
ax.plot(seconds, force, color=DEMO_COLOR, label="force the demonstration applied (N)")
ax.plot(seconds, speed_of(actions) / 10, color="#9ca3af", label="hand speed (cm/s)")
for frame in moments:
    ax.axvline(seconds[frame], color="#d1d5db", linewidth=0.8, zorder=0)
ax.set_xlabel("time (s)")
ax.set_xlim(0, seconds[-1])
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="upper left")
fig.subplots_adjust(top=0.95, bottom=0.07, left=0.05, right=0.99)
show(fig, "held_out_episode")
'''

VLA_EPISODE_AFTER = """
Read the strip from left to right. The arm approaches the dispenser, lines the gripper up with the button and pushes.
The plot below shows what the demonstration asked of the controller at every frame. While the hand moves through
free space the force is near zero; when the gripper meets the button it climbs sharply to well over 10 N, then falls
back as the arm withdraws. Getting that peak right, at the right moment and with the right size, is the whole
point of CompVLA.

## What the policy predicts

The policy sees the three camera images, resized to 224 by 224 pixels, the hand pose and gripper state (13 numbers),
and the instruction. It answers with a chunk of 25 actions, 2.5 seconds at 10 Hz. Each action has 26 numbers: the
hand's angular and linear velocity (6), the gripper command (1), a stiffness for rotation and for translation (6), a
virtual displacement of the target (6), and the 7 joint angles, which only serve as an extra training target.

The stiffness $`k`$ and the virtual displacement $`d`$ carry the force. The controller pulls the hand towards a
target that sits a distance $`d`$ behind the reference pose, like a spring of stiffness $`k`$. At the reference pose
the commanded force is therefore

```math
f = k \\, d .
```

The labels came from a force sensor: for each demonstrated force, a fixed rule picked a softer spring for a larger
force and set $`d`$ so that $`k\\,d`$ equals the measured force. That is why the black curve above is the force of
the demonstration.

Under the hood, $`\\pi_0`$ is a PaliGemma vision-language backbone with a Gemma 2B language model, plus a smaller
action expert that turns random noise into an action chunk with 10 steps of flow matching. CompVLA adds a third
part of the same shape, the compliance expert, which produces the stiffness and displacement. Together they hold about
4.08 billion parameters.

## Download the published policy

The model repository holds one folder per task with the weights, the configuration, the input and output
processing, and the results files of our training and evaluation. The next cell downloads the folder of the
dispenser task and reads two of those files.
"""

VLA_FETCH = '''
fetched = tool("fetch")
MODEL = Path(fetched["folder"])  # the local copy of the model repository
files = fetched["files"]
config = json.loads((MODEL / TASK / "config.json").read_text())
training = json.loads((MODEL / TASK / f"train_full_{TASK}.json").read_text())
print(f"{len(files)} files of {TASK}/ in {fetched['seconds']:.0f} s; the weights take {files['model.safetensors'] / 1e9:.2f} GB")
print(f"backbone {config['paligemma_variant']}, action expert {config['action_expert_variant']}, "
      f"compliance expert: {config['use_compliance_expert']}, number format {config['dtype']}")
print(f"chunk of {config['chunk_size']} actions, {config['num_inference_steps']} flow-matching steps, "
      f"images at {config['image_resolution'][0]} x {config['image_resolution'][1]}")
print(f"training: {training['last_step']:,} steps in {training['train_hours_logged']:.0f} hours on one GPU, "
      f"peak GPU memory {training['gpu']['memory_peak_mib_one_gpu'] / 1024:.0f} GiB, "
      f"loss {training['loss_first_10_lines']:.2f} at the start and {training['loss_last_10_lines']:.3f} at the end")
'''

VLA_FETCH_AFTER = """
The last line is the reason this notebook trains nothing. One training step of the full model needs more than 40
GiB of GPU memory, almost three times the 15 GB of a T4, and our run took about four days on one NVIDIA H200.
What a free GPU can do is run the trained model: in bfloat16 the weights take 8.2 GB, which fits.

## Replay the held-out episodes through the policy

Now the policy gets to act, in the only way it can here: on recorded frames. The policy predicts 25 steps at a
time. If we ask it once every 25 frames, its chunks sit end to end and cover every episode completely, as if the
controller executed each chunk to the end before it looked again. A real controller would ask more often; this
spacing keeps the run short and gives a prediction for every moment of every held-out episode. The next cell loads the
weights onto the GPU and runs the replay. It also runs the quick consistency check of the appendix while the model
is in memory.
"""

VLA_REPLAY = '''
replay = tool("replay", "--stride", str(STRIDE), "--batch", "16", source=MODEL)
info = replay["replay"]
print(f"GPU: {replay['gpu']} with {replay['gpu_memory_gb']} GB, weights in {replay['dtype']}, "
      f"loaded in {replay['load_seconds']:.0f} s")
print(f"{info['tested_frames']} chunks for {info['episodes']} held-out episodes ({info['frames']} frames) "
      f"in {info['seconds']:.0f} s, {info['seconds_per_chunk']:.2f} s per chunk")
print(f"peak GPU memory: {replay['peak_reserved_gb']:.1f} GB reserved by PyTorch")
data = np.load(WORK / "replay.npz")
'''

VLA_WATCH_TEXT = """
## Watch the policy on one episode

The animation plays the held-out episode from the first section in real time, showing every second frame. Next to the front and wrist cameras, the plot shows the force the demonstration applied in black
and the force the policy asked for in blue. Each blue segment is one chunk, predicted from the single frame at its
start and never corrected afterwards.
"""

VLA_WATCH = '''
def stitched(values, episode_index, length):
    """The predicted chunks of one episode, laid end to end on the frame axis. NaN where no chunk covers a frame."""
    out = np.full((length,) + values.shape[2:], np.nan)
    for k in np.flatnonzero(data["episode"] == episode_index):
        start = int(data["frame"][k])
        steps = min(values.shape[1], length - start)
        out[start:start + steps] = values[k, :steps]
    return out


predicted = stitched(data["predicted"], EPISODE, len(actions))
predicted_force, predicted_speed = force_of(predicted), speed_of(predicted)
chunk_starts = data["frame"][data["episode"] == EPISODE] / fps

fig = plt.figure(figsize=(9.6, 2.6), dpi=80)
ax_front, ax_wrist = fig.add_axes([0.0, 0.02, 0.25, 0.96]), fig.add_axes([0.255, 0.02, 0.25, 0.96])
ax = fig.add_axes([0.58, 0.2, 0.40, 0.72])
for image_ax in (ax_front, ax_wrist):
    image_ax.axis("off")
front_image = ax_front.imshow(episode["frames_front"][0])
wrist_image = ax_wrist.imshow(episode["frames_end_effector"][0])
ax.plot(seconds, force, color=DEMO_COLOR, linewidth=1.4, label="demonstration")
ax.plot(seconds, predicted_force, color=POLICY_COLOR, linewidth=1.4, label="policy")
for start in chunk_starts:
    ax.axvline(start, color="#e5e7eb", linewidth=0.8, zorder=0)
cursor = ax.axvline(0, color="#dc2626", linewidth=1.2)
ax.set_xlim(0, seconds[-1])
ax.set_xlabel("time (s)", fontsize=8)
ax.set_ylabel("force (N)", fontsize=8)
ax.tick_params(labelsize=7)
ax.legend(fontsize=7, loc="upper left")
frames = []
for frame in range(0, len(actions), 2):
    front_image.set_data(episode["frames_front"][frame])
    wrist_image.set_data(episode["frames_end_effector"][frame])
    cursor.set_xdata([seconds[frame], seconds[frame]])
    fig.canvas.draw()
    frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
plt.close(fig)
palette = PILImage.fromarray(np.concatenate(frames[::12], axis=0)).quantize(colors=128)
images = [PILImage.fromarray(frame).quantize(palette=palette, dither=PILImage.Dither.NONE) for frame in frames]
buffer = io.BytesIO()
images[0].save(buffer, format="GIF", save_all=True, append_images=images[1:], duration=200, loop=0)
(OUT / "replay_episode.gif").write_bytes(buffer.getvalue())
display(HTML(f'<img src="data:image/gif;base64,{base64.b64encode(buffer.getvalue()).decode()}">'))

peak = int(np.argmax(force))
predicted_peak = int(np.nanargmax(predicted_force))
print(f"peak force of the demonstration: {force[peak]:.1f} N at {seconds[peak]:.1f} s")
print(f"peak force of the policy:        {predicted_force[predicted_peak]:.1f} N at {seconds[predicted_peak]:.1f} s")
'''

VLA_WATCH_AFTER_TEXT = """
The static view below shows the same episode at full length, with the hand speed added. Gray lines mark where a
new chunk starts.
"""

VLA_WATCH_STATIC = '''
fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.0, 4.6), dpi=100, sharex=True)
top.plot(seconds, force, color=DEMO_COLOR, label="demonstration")
top.plot(seconds, predicted_force, color=POLICY_COLOR, label="policy")
top.set_ylabel("force (N)")
bottom.plot(seconds, speed_of(actions), color=DEMO_COLOR, label="demonstration")
bottom.plot(seconds, predicted_speed, color=POLICY_COLOR, label="policy")
bottom.set_ylabel("hand speed (mm/s)")
bottom.set_xlabel("time (s)")
for ax in (top, bottom):
    for start in chunk_starts:
        ax.axvline(start, color="#e5e7eb", linewidth=0.8, zorder=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
top.set_title(f"Held-out episode {EPISODE} of {TASK}: one chunk every {STRIDE} frames, never corrected", fontsize=10)
fig.tight_layout()
show(fig, "replay_episode")
'''

VLA_WATCH_AFTER = """
Look at the press. The policy has never seen this episode, yet from single frames it predicts when the contact
begins and that the force must rise steeply there. Where the two curves part, notice which chunk does it: a chunk
that starts just before the contact has to guess the timing of the whole press from one image, and a small timing
error shows up as a large force error in a steep curve. That is also why a real controller replans more often than
once every 2.5 seconds.

## How close is it across all held-out episodes

One episode is an anecdote. The next cell scores every chunk of every held-out episode against the demonstration
in physical units, averages within each episode, and reports the mean over episodes with a 95 % bootstrap interval
over episodes. Two baselines put the numbers in context. "No contact" is what a position-only policy with a
perfect motion would command: it copies the demonstrated motion exactly, with a stiff arm and no target shift, so its
motion errors are zero by construction and its force error equals the demonstrated force. "Mean action" always outputs
the average action of the training data, which is what a policy that ignores its inputs would do.
"""

VLA_SCORE = '''
EXPECTED = json.loads(r"""__EXPECTED__""")  # held-out errors of integrations/compvla/results/open_loop_full_<Task>.json

rows = (("force", "force", 3), ("torque", "torque", 3), ("stiffness_translation", "translation stiffness", 1),
        ("displacement", "virtual displacement", 4), ("linear_velocity", "hand speed", 4),
        ("angular_velocity", "turn rate", 3))
MOTION = ("linear_velocity", "angular_velocity")  # the no-contact baseline copies the demonstrated motion
columns = (("policy", replay["policy"]), ("no contact", replay["baselines"]["no_contact"]),
           ("mean action", replay["baselines"]["mean_action"]))
lines = ["| Error against the demonstration | Policy | No contact | Mean action | Unit |", "|---|---|---|---|---|"]
for key, label, digits in rows:
    cells = ["copied" if name == "no contact" and key in MOTION else
             f"{block[key]['mean']:.{digits}f} [{block[key]['low']:.{digits}f}, {block[key]['high']:.{digits}f}]"
             for name, block in columns]
    lines.append(f"| {label} | " + " | ".join(cells) + f" | {replay['policy'][key]['unit']} |")
display(Markdown("\\n".join(lines)))

fig, ax = plt.subplots(figsize=(6.0, 3.2), dpi=110)
names = [name for name, _ in columns]
means = [block["force"]["mean"] for _, block in columns]
errors = [[block["force"]["mean"] - block["force"]["low"] for _, block in columns],
          [block["force"]["high"] - block["force"]["mean"] for _, block in columns]]
ax.bar(names, means, yerr=errors, capsize=4, color=[POLICY_COLOR, "#9ca3af", "#d1d5db"])
ax.set_ylabel("force error (N)")
ax.set_title(f"{TASK}: force error over {info['episodes']} held-out episodes, 95 % interval", fontsize=10)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
show(fig, "force_error")

ours, repo = replay["policy"]["force"], EXPECTED[TASK]["heldout"]["force"]
inside = repo["low"] <= ours["mean"] <= repo["high"]
display(Markdown(
    f"The repository scored every fifth frame of the same {EXPECTED[TASK]['episodes']} episodes and measured a force "
    f"error of {repo['mean']:.2f} N [{repo['low']:.2f}, {repo['high']:.2f}]. This run, with one chunk every "
    f"{STRIDE} frames and its own noise draw, gives {ours['mean']:.2f} N [{ours['low']:.2f}, {ours['high']:.2f}], "
    + ("inside the interval of the repository." if inside else "outside the interval of the repository.")))
'''

VLA_LIMITS = """
## What this shows and what it does not

The policy reproduces the timing and the size of the contact force on demonstrations it never saw, and its force
error sits far below that of an arm that ignores contact. That is evidence that the stiffness and displacement
outputs carry real information. It is not a success rate. In open loop every chunk starts from a recorded frame, so
an early mistake never pushes the robot into an unfamiliar state, which is exactly what happens on hardware. Only a
closed-loop test on a robot with a compliance controller can say whether the cup comes out. The held-out episodes
also come from the same lab, objects and cameras as the training data, and each task has one training seed.

To try another task, set `TASK` in the first setup cell to `Erase`, `Pivot` or `PnP` and run all cells again.
"""

VLA_APPENDIX_TEXT = """
## Appendix: checks

When we published the weights we stored 8 held-out frames per task in the model repository, together with the
random noise the sampler started from and the action chunks the same weights gave on our own GPU. The replay above
re-predicted those 8 chunks with the stored noise. If the download were incomplete or the inputs were processed
differently, the chunks would differ. Two GPU types never agree bit for bit in bfloat16, so the check uses the mean
difference in standard deviations of each action number, with a limit of 0.02. The weights of another task scored
0.63 in this check.

With `MODE = "heldout"` the cell after it also repeats the full held-out test of the repository (every fifth frame,
with the training loss), which takes about 20 minutes on a 16 GB GPU, and compares each of its 9 errors with the
interval of the results file.
"""

VLA_CHECK = '''
check = replay["samples_check"]
diff, limit = check["difference_to_reference"], check["tolerance"]
print(f"reference: {check['reference']['gpu']}, PyTorch {check['reference']['torch']}, {check['reference']['dtype']}")
print(f"mean difference {diff['mean']:.4f} (limit {limit['mean']}), 99 % of the numbers below {diff['percentile_99']:.3f}, "
      f"largest {diff['max']:.3f} in the {diff['largest_in']}")
print(f"numbers over {limit['large']}: {100 * diff['share_over_large']:.2f} % (limit {100 * limit['share_over_large']:.0f} %)")
print(f"same chunks when run twice on this GPU: largest difference {diff['same_run_twice_max']:.2e}")
print("check passed:", check["pass"])
ok = check["pass"]
assert not replay.get("out_of_memory"), "the policy did not fit the GPU memory"
'''

VLA_HELDOUT = '''
if MODE == "heldout":
    full = tool("heldout", "--batch", "16", source=MODEL)
    comparison = full["comparison"]
    print(f"held-out test: {full['heldout']['tested_frames']} frames in {full['test_seconds'] / 60:.1f} min")
    print(f"{'held-out error':24s} {'this run':>10s} {'repository':>11s} {'95 % interval':>20s}  inside  unit")
    for name, row in comparison["errors"].items():
        interval = f"[{row['repository_low']:.4f}, {row['repository_high']:.4f}]"
        print(f"{name:24s} {row['this_run']:10.4f} {row['repository']:11.4f} {interval:>20s}  {str(row['inside_interval']):6s}  {row['unit']}")
    for name in EXPECTED[TASK]["heldout"]:
        assert abs(EXPECTED[TASK]["heldout"][name]["mean"] - comparison["errors"][name]["repository"]) < 1e-12, name
    ok = ok and comparison["all_inside_interval"] and comparison["tested_frames_equal"]
else:
    full = None
    print('MODE is "demo": the full held-out test is skipped')

summary = {key: replay[key] for key in ("task", "source", "data", "device", "gpu", "gpu_memory_gb", "cap_gb", "torch",
                                        "dtype", "denoising_steps", "load_seconds", "replay", "policy", "baselines",
                                        "peak_allocated_gb", "peak_reserved_gb", "peak_ram_gb") if key in replay}
summary.update(mode="demo" if full is None else "heldout", episode=episode_info, samples_check=check, heldout=full,
               total_seconds=round(time.time() - T_START, 1), check_passed=bool(ok))
summary["episode"] = {key: value for key, value in episode_info.items() if key != "data"}
(OUT / "vla_results.json").write_text(json.dumps(summary, indent=1) + "\\n")
print(f"total time of the notebook: {time.time() - T_START:.0f} s")
assert ok, "the check failed"
'''

VLA_SOURCES = r"""
## Sources and licenses

| Part | Source | License |
|---|---|---|
| Method and policy code | Kim et al., 2026, "CompVLA: Stiffness as a Learnable Action", <https://compvla.github.io>; code `compvla/CompVLA`, commit `8393e22`, cloned by the setup | Apache-2.0 |
| Weights | Our fine-tunes of `lerobot/pi0_base` (Black et al., 2024, $`\pi_0`$), `anatolicvs/compvla-pi0-finetune` | Gemma Terms of Use, <https://ai.google.dev/gemma/terms> |
| Demonstrations | CompVLA data set, Kim et al., 2026; held-out split in `anatolicvs/compvla-heldout-lerobot` | CC BY 4.0 |
| Code of this notebook | Our own helper tool and metrics | Apache-2.0 |
"""

NOTEBOOKS = {
    "bc_dagger_compounding_error": {
        "slug": "bc-vs-dagger-compounding-error", "title": "BC vs DAgger Compounding Error",
        "gpu": False, "internet": True,
        "files": ("imitation_learning/tutorials/icml2018_il/compounding_error_lab.py",
                  "imitation_learning/tutorials/icml2018_il/test_compounding_error.py"),
    },
    "compvla_hub_inference": {
        "slug": "compvla-hub-inference", "title": "CompVLA Hub Inference",
        "gpu": True, "internet": True,
        "files": ("imitation_learning/kaggle/compvla_hub_check.py", "integrations/compvla/open_loop_eval.py",
                  "integrations/compvla/open_loop_metrics.py", "vla/vla_lab/open_loop_eval.py",
                  "integrations/compvla/requirements-compvla.lock.txt"),
    },
}


def bc_expected() -> str:
    return json.dumps(json.loads(BC_RESULTS.read_text()), separators=(",", ":"))


def vla_expected() -> str:
    """The held-out errors of the last checkpoint of each task, from the results files of the repository."""
    out = {}
    for task in ("Dispense", "Erase", "Pivot", "PnP"):
        results = json.loads((VLA_RESULTS / f"open_loop_full_{task}.json").read_text())
        row = results["checkpoints"]["100000"]["heldout"]
        out[task] = {"gpu": results["gpu"], "tested_frames": results["heldout"]["tested_frames"],
                     "episodes": results["heldout"]["episodes"],
                     "heldout": {name: {key: row[name][key] for key in ("mean", "low", "high")}
                                 for name in row if isinstance(row[name], dict) and "mean" in row[name]}}
    return json.dumps(out, separators=(",", ":"))


def writefile(path: str) -> tuple[str, str]:
    return "code", f"%%writefile {SOURCE_FOLDER}/{path}\n" + (REPO / path).read_text()


def cells(name: str) -> list[tuple[str, str, str]]:
    """The cells of one notebook in order, as (kind, text, hidden). hidden: "" shown, "input" code folded, "all" both.

    Markdown has the form of the repository documents. The plumbing cells come right after the introduction, folded:
    Kaggle runs the cells in order, so the code they write must exist before the story uses it.
    """
    folders = sorted({f"{SOURCE_FOLDER}/{Path(path).parent}" for path in NOTEBOOKS[name]["files"]})
    make = ("import os\n\n" + f"for folder in {json.dumps(folders)}:\n" + "    os.makedirs(folder, exist_ok=True)\n"
            + 'print("folders for the lesson code: ready")')
    files = [("code", make, "all")] + [(*writefile(path), "all") for path in NOTEBOOKS[name]["files"]]
    if name == "bc_dagger_compounding_error":
        out = [("markdown", BC_TITLE, ""), ("markdown", BC_SETUP_TEXT, ""), ("code", BC_SETTINGS, ""),
               ("code", BC_INSTALL, "all"), *files, ("code", BC_IMPORTS, "all"),
               ("markdown", BC_LANE_TEXT, ""), ("code", BC_LANE, ""), ("markdown", BC_LANE_AFTER, ""),
               ("code", BC_LIVE, ""), ("markdown", BC_LIVE_AFTER, ""), ("code", BC_DRIVE, ""),
               ("markdown", BC_DRIVE_AFTER, ""), ("code", BC_RUN, ""), ("markdown", BC_FIGURE_INTRO, ""),
               ("code", BC_FIGURE.replace("__EXPECTED__", bc_expected()), ""), ("markdown", BC_FIGURE_TEXT, ""),
               ("markdown", BC_TAKEAWAY, ""), ("markdown", BC_APPENDIX_TEXT, ""), ("code", BC_COMPARE, ""),
               ("code", BC_TESTS, ""), ("markdown", BC_SOURCES, "")]
    else:
        out = [("markdown", VLA_TITLE, ""), ("markdown", VLA_SETUP_TEXT, ""), ("code", VLA_SETTINGS, ""),
               ("code", VLA_PLUMBING, "input"), *files, ("code", VLA_ENV, "input"), ("code", VLA_KERNEL, "all"),
               ("markdown", VLA_EPISODE_TEXT, ""), ("code", VLA_EPISODE, ""), ("markdown", VLA_EPISODE_AFTER, ""),
               ("code", VLA_FETCH, ""), ("markdown", VLA_FETCH_AFTER, ""), ("code", VLA_REPLAY, ""),
               ("markdown", VLA_WATCH_TEXT, ""), ("code", VLA_WATCH, ""), ("markdown", VLA_WATCH_AFTER_TEXT, ""),
               ("code", VLA_WATCH_STATIC, ""), ("markdown", VLA_WATCH_AFTER, ""),
               ("code", VLA_SCORE.replace("__EXPECTED__", vla_expected()), ""), ("markdown", VLA_LIMITS, ""),
               ("markdown", VLA_APPENDIX_TEXT, ""), ("code", VLA_CHECK, ""), ("code", VLA_HELDOUT, ""),
               ("markdown", VLA_SOURCES, "")]
    return [(kind, text.strip("\n") + ("\n" if text.lstrip().startswith("%%writefile") else ""), hidden)
            for kind, text, hidden in out]


HIDDEN = {"": {}, "input": {"_kg_hide-input": True, "jupyter": {"source_hidden": True}},
          "all": {"_kg_hide-input": True, "_kg_hide-output": True,
                  "jupyter": {"source_hidden": True, "outputs_hidden": True}}}


def to_jupyter(text: str) -> str:
    """The math form of the repository documents -> the math form that a notebook renders."""
    text = re.sub(r"```math\n(.*?)\n```", lambda match: "$$\n" + match.group(1) + "\n$$", text, flags=re.S)
    return re.sub(r"\$`([^`\n]+)`\$", r"$\1$", text)


def build(name: str) -> dict:
    """One notebook as a dict in the nbformat 4 form, without outputs."""
    notebook_cells = []
    for index, (kind, text, hidden) in enumerate(cells(name)):
        cell = {"cell_type": kind, "metadata": json.loads(json.dumps(HIDDEN[hidden])), "id": f"cell-{index:02d}",
                "source": (to_jupyter(text) if kind == "markdown" else text).splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        notebook_cells.append(cell)
    return {"cells": notebook_cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def text_of(notebook: dict) -> str:
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def carried_files(path: Path) -> dict[str, str]:
    """The files that a notebook writes, as {repository path: text}."""
    carried = {}
    for cell in json.loads(Path(path).read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith("%%writefile"):
            first, _, body = source.partition("\n")
            carried[first.split(f"{SOURCE_FOLDER}/", 1)[1].strip()] = body
    return carried


def stale_files(name: str, path: Path | None = None) -> list[str]:
    """The carried files whose text in the notebook differs from the file of the repository. Empty: up to date."""
    path = path or HERE / f"{name}.ipynb"
    if not Path(path).exists():
        return ["(no notebook)"]
    carried = carried_files(path)
    return [file for file in NOTEBOOKS[name]["files"] if carried.get(file) != (REPO / file).read_text()]


def kernel_metadata(name: str) -> dict:
    """kernel-metadata.json of the Kaggle CLI for one notebook: a public notebook of the account."""
    spec = NOTEBOOKS[name]
    return {"id": f"{KAGGLE_USER}/{spec['slug']}", "title": spec["title"], "code_file": f"{name}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": "false",
            "enable_gpu": "true" if spec["gpu"] else "false", "enable_tpu": "false",
            "enable_internet": "true" if spec["internet"] else "false",
            "machine_shape": "NvidiaTeslaT4" if spec["gpu"] else "",
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}


def markdown() -> str:
    """The text cells of both notebooks in the form of the repository documents, for the linters."""
    return "\n\n".join(text.strip("\n") for name in NOTEBOOKS for kind, text, _ in cells(name) if kind == "markdown") + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 when a notebook differs from a new build")
    parser.add_argument("--stage", metavar="DIR", help="write DIR/<slug>/ with the notebook and kernel-metadata.json")
    parser.add_argument("--markdown", metavar="FILE", help="write the text cells to this file and stop")
    args = parser.parse_args()
    if args.markdown:
        Path(args.markdown).write_text(markdown())
        print(f"[il_notebooks] text cells: {args.markdown}")
        return
    old = []
    for name, spec in NOTEBOOKS.items():
        text, path = text_of(build(name)), HERE / f"{name}.ipynb"
        if args.check:
            if not path.exists() or path.read_text() != text:
                old.append(f"{name}: {stale_files(name) or 'text or expected numbers'}")
            continue
        path.write_text(text)
        print(f"[il_notebooks] wrote {path.name}: {len(json.loads(text)['cells'])} cells, {len(text) / 1e3:.0f} kB")
        if args.stage:
            folder = Path(args.stage) / spec["slug"]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{name}.ipynb").write_text(text)
            (folder / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(name), indent=2) + "\n")
            print(f"[il_notebooks] staged {spec['slug']}/")
    if args.check:
        print("[il_notebooks] the notebooks are up to date" if not old else f"[il_notebooks] old: {old}")
        raise SystemExit(1 if old else 0)


if __name__ == "__main__":
    main()
