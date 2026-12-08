"""Build the two Kaggle notebooks of imitation_learning/kaggle/ from the files of the repository (ours).

    python imitation_learning/kaggle/build_il_notebooks.py              # write both notebooks
    python imitation_learning/kaggle/build_il_notebooks.py --check      # exit 1 when a notebook is old
    python imitation_learning/kaggle/build_il_notebooks.py --stage DIR  # write DIR/<slug>/ with kernel-metadata.json
    python imitation_learning/kaggle/build_il_notebooks.py --markdown FILE   # the text cells, for the linters

A notebook carries each lesson file unchanged in a `%%writefile` cell, so it runs without a clone of this repository.
`stale_files` names each carried file that differs from the file of the repository. The test of this folder calls it.
Pattern: fundamentals/mppi/build_notebook.py.

| Notebook | Experiment | Kaggle accelerator |
|---|---|---|
| bc_dagger_compounding_error.ipynb | BC against DAgger on a toy lane (tutorials/icml2018_il/) | none |
| compvla_hub_inference.ipynb | our CompVLA fine-tune of pi0 from the Hugging Face Hub | GPU T4 x2 |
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
# Behavioral Cloning Against DAgger: Why Small Errors Compound

A learner copies an expert driver and makes a mistake in 1 of 100 steps.
With behavioral cloning (BC) the cost of a drive grows with the square of its length.
With DAgger the cost grows in proportion to its length. This notebook measures both growth rates.

**Analogy.** A first student learns to drive from videos of a perfect driver.
The videos never show a car at the edge of the road. Thus the student does not know how to come back from there.
A second student drives, and the teacher names the correct action at each moment.
That student sees the edge of the road during training and learns to recover.
The first student is BC. The second student is DAgger.

| Item | Value |
|---|---|
| Source of the code | Our lesson `imitation_learning/tutorials/icml2018_il/`. This notebook carries its two files. |
| Theory | Ross and Bagnell, "Efficient Reductions for Imitation Learning", AISTATS 2010: BC, error $`O(T^2\varepsilon)`$ |
| Theory | Ross, Gordon and Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning", AISTATS 2011: DAgger |
| Slides | Yue and Le, imitation learning tutorial, ICML 2018, slides 28 and 32 |
| Code | Our own: `compounding_error_lab.py` and its test. The notebook carries both files unchanged. |
| License of the code | Apache-2.0 |
| Machine | One CPU core is sufficient. An accelerator changes nothing. |
| Run time | About 1 minute. We measured 57 s on one core. |
| Reduced mode | Set `QUICK = True` in the first code cell, or set the environment variable `IL_QUICK=1`. |

## How to run it

| Place | Steps |
|---|---|
| Kaggle | Open the notebook and select "Run All". It needs no accelerator. |
| Colab or a laptop | Open the notebook and run all cells. The second code cell installs a package only when it is missing. |
| Cluster node | `jupyter nbconvert --to notebook --execute bc_dagger_compounding_error.ipynb --output run.ipynb` |

Section 4 compares each number of this run with the results file of the repository.
The notebook writes all numbers to `il_out/bc_dagger_results.json`.
"""

BC_SETTINGS = '''
import os
import time

T_START = time.time()
QUICK = os.environ.get("IL_QUICK", "0") == "1"  # True: 3 horizons, 2 seeds, 1500 episodes
OUT = os.environ.get("IL_OUT", "il_out")  # folder for the figure and the results file

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # the experiment uses one core
os.environ.setdefault("MPLBACKEND", "Agg")
os.makedirs(OUT, exist_ok=True)
print(f"reduced mode: {QUICK}   output folder: {OUT}")
'''

BC_INSTALL = '''
import importlib.util
import subprocess
import sys

NEEDED = {"numpy": "numpy", "matplotlib": "matplotlib", "pytest": "pytest"}


def install_missing(needed):
    """Installs a package only when the import fails. A complete environment gets no change."""
    missing = [package for module, package in needed.items() if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    return missing


print("installed:", install_missing(NEEDED) or "nothing, each package is present")
'''

BC_CODE_INTRO = """
## The code of the lesson

The next two cells write the lesson files to `lesson_src/`. Each file is the file of the repository, unchanged.
`compounding_error_lab.py` holds the lane, the expert, the lookup-table learner, BC and DAgger.
`test_compounding_error.py` holds three tests. Each test checks one statement of the tutorial slides.
"""

BC_IMPORTS = f'''
import json
import sys

import numpy as np

LESSON = "{SOURCE_FOLDER}/imitation_learning/tutorials/icml2018_il"
sys.path.insert(0, os.path.abspath(LESSON))
import compounding_error_lab as lab

print("NumPy", np.__version__, "  Python", sys.version.split()[0])
print("lane offsets:", -lab.LANE_HALF_WIDTH, "to", lab.LANE_HALF_WIDTH, "  actions:", lab.ACTIONS)
'''

BC_IDEA = r"""
## 1. The rule that the experiment tests

The task is a lane with the offsets -50 to 50. The expert steers back to the centre, offset 0.
The learner is a lookup table. In a state with training data it picks a wrong action with probability
$`\varepsilon = 0.01`$. In a state without data it repeats its most common label.

The first formula links two losses: the training error on expert states and the loss on the learner's own states.

```math
L(a^*,a^*)=0,\quad \textcolor{#bd601c}{\varepsilon}=\mathbb E_{(s,a^*)\sim \textcolor{#168874}{P^*}}\,L(a^*,\textcolor{#3078db}{\pi_\theta}(s))\ \Rightarrow\ \mathbb E_{s\sim \textcolor{#3078db}{P(s\mid\theta)}}\,L(a^*(s),\pi_\theta(s))=O(\textcolor{#7d6cc4}{T}\textcolor{#bd601c}{\varepsilon})
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\varepsilon} &\quad \textcolor{#bd601c}{\textbf{training error}\text{: mean loss on expert states}}
\\ \textcolor{#168874}{P^*} &\quad \textcolor{#168874}{\textbf{expert state distribution}\text{: states in the demonstrations}}
\\ \textcolor{#3078db}{\pi_\theta} &\quad \textcolor{#3078db}{\textbf{learner policy}\text{: maps a state to an action}}
\\ \textcolor{#3078db}{P(s\mid\theta)} &\quad \textcolor{#3078db}{\textbf{learner state distribution}\text{: states the learner itself visits}}
\\ \textcolor{#7d6cc4}{T} &\quad \textcolor{#7d6cc4}{\textbf{horizon}\text{: number of steps in one episode}}
\end{aligned}
```

The second formula gives the cost of one episode. One mistake at step $`t`$ can cost each remaining step.

```math
\textcolor{#3078db}{J(\pi_\theta)}\le \textcolor{#3078db}{J(\pi^*)}+O(\textcolor{#7d6cc4}{T^2}\textcolor{#bd601c}{\varepsilon})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{J(\pi_\theta)} &\quad \textcolor{#3078db}{\textbf{learner cost}\text{: summed step cost of BC over T steps}}
\\ \textcolor{#3078db}{J(\pi^*)} &\quad \textcolor{#3078db}{\textbf{expert cost}\text{: the same sum for the expert}}
\\ \textcolor{#7d6cc4}{T^2} &\quad \textcolor{#7d6cc4}{\textbf{horizon squared}\text{: T slip chances, each costs up to T}}
\\ \textcolor{#bd601c}{\varepsilon} &\quad \textcolor{#bd601c}{\textbf{training error}\text{: chance of a wrong action}}
\end{aligned}
```

Source: slide 28 of the tutorial, which states the theorem of Ross and Bagnell (2010) in other words.
DAgger replaces $`T^2`$ with $`T`$ (Ross, Gordon and Bagnell, 2011).

**Do.** Train one BC learner and one DAgger learner. Then look at the states that each table holds.
"""

BC_TABLES = '''
rng = np.random.default_rng(0)
bc = lab.train_bc(eps=0.01, T=40, n_demos=20, rng=rng)
dagger = lab.train_dagger(eps=0.01, T=40, iterations=10, rollouts_per_iter=20, rng=rng)
print("states in the BC table:    ", sorted(bc.table))
print("states in the DAgger table:", sorted(dagger.table))
print("label of BC in an unknown state:", lab.ACTIONS[bc.default], "(0 = keep straight)")

# One drive of 40 steps. The first wrong action is forced at step 5, so both learners leave the centre.
def drive(learner, T=40, slip_at=5, seed=1):
    rng = np.random.default_rng(seed)
    x, path = 0, []
    for t in range(T):
        action = 2 if t == slip_at else learner.act(x, rng)  # index 2 = steer right
        x = int(np.clip(x + lab.ACTIONS[action], -lab.LANE_HALF_WIDTH, lab.LANE_HALF_WIDTH))
        path.append(x)
    return path

for name, learner in (("BC", bc), ("DAgger", dagger)):
    path = drive(learner)
    print(f"{name:7s} offsets after the slip: {path[5:13]} ...   steps off the centre: {sum(x != 0 for x in path)}")
'''

BC_OBSERVE = """
**Observe.** The BC table holds only the state 0, because the expert never leaves the centre.
After one slip the BC learner is in a state without data. It keeps straight and stays off the centre to the end.
The DAgger table holds the states next to the centre with the label of the expert. Its learner steers back in one step.

## 2. The experiment

**Do.** Measure the mean cost of one episode for each horizon $`T`$. The cost is 1 for each step off the centre.
The full mode uses 5 horizons, 5 seeds and 2000 episodes for each learner. That takes about 1 minute.
"""

BC_RUN = '''
start = time.time()
if QUICK:
    results = lab.run(eps=0.01, horizons=(10, 20, 40), seeds=(0, 1), episodes=1500)
else:
    results = lab.run()
seconds = time.time() - start

horizons = results["horizons"]
print(f"{'horizon T':>10s} {'BC cost':>9s} {'DAgger cost':>12s} {'eps T^2 / 2':>12s} {'eps T':>7s}")
for T in horizons:
    row = [results["summary"][name]["mean_by_T"][str(T)] for name in ("bc_cost", "dagger_cost")]
    print(f"{T:10d} {row[0]:9.3f} {row[1]:12.3f} {results['eps'] * T * T / 2:12.2f} {results['eps'] * T:7.2f}")
slopes = {name: results["summary"][name]["loglog_slope"] for name in ("bc_cost", "dagger_cost")}
print(f"log-log slope: BC {slopes['bc_cost']:.3f} (theory 2), DAgger {slopes['dagger_cost']:.3f} (theory 1)")
print(f"time: {seconds:.1f} s")
'''

BC_FIGURE_TEXT = """
**Observe.** The cost of BC grows about 4 times when the horizon doubles. The cost of DAgger grows about 2 times.
At the longest horizon BC bends below the line of the theory. A first mistake is then almost certain,
and the cost cannot exceed $`T`$.

## 3. The figure

Both axes have a logarithmic scale. On such axes a power law is a straight line, and its slope is the exponent.
"""

BC_FIGURE = '''
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display

Ts = np.array(horizons)
fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=140)
for name, color, label in (("bc_cost", "#dc2626", "Behavioral cloning"), ("dagger_cost", "#2563eb", "DAgger")):
    means = [results["summary"][name]["mean_by_T"][str(T)] for T in Ts]
    ax.loglog(Ts, means, "-o", color=color, label=f"{label} (slope {slopes[name]:.2f})")
ax.loglog(Ts, results["eps"] * Ts**2 / 2, ":", color="#dc2626", alpha=0.6, label="eps T^2 / 2")
ax.loglog(Ts, results["eps"] * Ts, ":", color="#2563eb", alpha=0.6, label="eps T")
ax.set_xlabel("horizon T (steps)")
ax.set_ylabel("expected cost per episode")
ax.set_title(f"Compounding error, eps = {results['eps']}", fontsize=10)
ax.legend(fontsize=8)
ax.grid(True, which="both", alpha=0.25)
fig.tight_layout()
fig.savefig(f"{OUT}/compounding_error.png")
plt.close(fig)
display(Image(f"{OUT}/compounding_error.png"))
'''

BC_COMPARE_TEXT = """
## 4. The numbers of the repository

The cell below holds `imitation_learning/tutorials/icml2018_il/figures/compounding_error.json` of the repository.
In the full mode each number of this run must be equal to that file: the experiment has fixed seeds.
In the reduced mode the cell checks the slopes against the limits of the test.
"""

BC_COMPARE = '''
EXPECTED = json.loads(r"""__EXPECTED__""")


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
    print(f"{'horizon T':>10s} {'BC, repository':>15s} {'BC, this run':>13s} {'DAgger, repository':>19s} {'DAgger, this run':>17s}")
    for T in horizons:
        row = [source["summary"][name]["mean_by_T"][str(T)]
               for name in ("bc_cost", "dagger_cost") for source in (EXPECTED, results)]
        print(f"{T:10d} {row[0]:15.3f} {row[1]:13.3f} {row[2]:19.3f} {row[3]:17.3f}")
print(comparison)
print("this run reproduces the repository:" if not QUICK else "the reduced run passes the limits of the test:", ok)

with open(f"{OUT}/bc_dagger_results.json", "w") as handle:
    json.dump({"meta": {"quick": QUICK, "numpy": np.__version__, "python": sys.version.split()[0],
                        "experiment_seconds": round(seconds, 1)},
               "results": results, "comparison": comparison, "reproduced": bool(ok)}, handle, indent=1)
assert ok, "the numbers differ from the repository"
'''

BC_TESTS_TEXT = """
## 5. The tests of the lesson

The first test checks the data of BC (slide 19). The second test checks the data of DAgger (slide 32).
The third test checks the two growth rates (slide 28).
"""

BC_TESTS = '''
test = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", LESSON],
                      capture_output=True, text=True)
print(test.stdout[-600:])
assert test.returncode == 0, test.stderr[-600:]
print(f"total time of the notebook: {time.time() - T_START:.0f} s")
'''

BC_CLOSING = r"""
## 6. Check your understanding

**Teach back.** Explain to a colleague why 1000 more expert demonstrations do not help BC on this lane.
Then explain what DAgger needs from the expert that BC does not need.

**Gap check.**

| Statement | Correct? |
|---|---|
| "More expert data fixes BC here." | No. The expert never leaves the centre, so each new demonstration adds only the state 0. |
| "DAgger makes fewer mistakes in one step." | No. Both learners have the same $`\varepsilon`$. DAgger recovers after a mistake. |
| "DAgger needs no expert after the first demonstrations." | No. The expert must label each state that the learner visits. That is the price of DAgger. |
| "The slope of BC is exactly 2." | No. We measured 1.82. The cost cannot exceed $`T`$, so the curve bends at long horizons. |
| "The experiment proves the theorem." | No. It shows the two rates on one toy task with a lookup table. The theorems are in the two papers. |

## Limits

| Limit | Fact |
|---|---|
| Task | One toy lane with 101 states and 3 actions. No robot and no simulator. |
| Learner | A lookup table with a fixed error rate. A neural network generalizes between states. |
| Unknown states | The learner repeats its most common label. This is the worst case of slide 28. |
| DAgger bound | The slides give no $`O(\varepsilon T)`$ bound for DAgger. The linear growth is our measurement. Ross, Gordon and Bagnell (2011) state it as a theorem. |
| Other labs of the folder | The SO-101 labs of `imitation_learning/` use course files without a license. They are not in this notebook. |

The code of this notebook has the Apache-2.0 license. It holds no slide and no file of the tutorial.
"""

# ------------------------------------------------------------------ notebook 2: CompVLA from the Hub

VLA_TITLE = r"""
# CompVLA From the Hugging Face Hub: Load Our Fine-Tuned VLA and Check Its Actions

A vision-language-action model (VLA) reads camera images and an instruction and gives the next robot actions.
We fine-tuned the VLA $`\pi_0`$ with the CompVLA method on four contact tasks and released the weights.
This notebook downloads one of these policies and predicts action chunks on a free Kaggle GPU.
Then it compares the chunks with the chunks that the same weights gave on our cluster GPU.

**Analogy.** A laboratory sends you a calibrated instrument and a sheet with 8 test readings.
You unpack the instrument, measure the same 8 samples and compare your readings with the sheet.
Equal readings prove that the instrument arrived complete and that you use it correctly.
They do not prove that the instrument is good for your own task.

| Item | Value |
|---|---|
| Weights | `anatolicvs/compvla-pi0-finetune` on the Hugging Face Hub: one policy for each task, 8.17 GB each |
| Start weights | `lerobot/pi0_base`. The Gemma Terms of Use apply to these weights and to our fine-tunes. |
| Method and policy code | Kim et al., 2026, CompVLA, <https://compvla.github.io>. Code `compvla/CompVLA`, commit `8393e22`, Apache-2.0. |
| Frames | 8 held-out frames of the CompVLA data set of Kim et al., 2026, CC BY 4.0 |
| Code of this notebook | Our own: `compvla_hub_check.py` and the test code of `integrations/compvla/`, carried unchanged. |
| License of the code | Apache-2.0 |
| Machine | One GPU with 16 GB of memory. On Kaggle: the accelerator "GPU T4 x2". The notebook uses one of the two GPUs. |
| Run time | 109 s on a Tesla P100 with local files (measured). On Kaggle add the environment and the download of 8.2 GB. |
| Full mode | Set `MODE = "heldout"` in the first code cell: the held-out test of the repository for one task. The test of 523 frames took 18 to 21 minutes on a Tesla P100. |

## How to run it

| Place | Steps |
|---|---|
| Kaggle | Select the accelerator "GPU T4 x2" and switch the internet on. Then select "Run All". |
| Kaggle, private repository | Add the secret `HF_TOKEN` in "Add-ons", "Secrets". A public repository needs no secret. |
| Cluster node | Set `COMPVLA_PYTHON`, `COMPVLA_CODE` and `COMPVLA_SOURCE` to local folders. Then run `jupyter nbconvert --to notebook --execute compvla_hub_inference.ipynb --output run.ipynb`. |

## What the notebook proves

| It proves | It does not prove |
|---|---|
| The open weights load completely on a GPU with 16 GB. | That a robot does the task. No robot ran a policy. |
| The policy gives the action chunks of our cluster to a stated tolerance. | That the policy is good on new scenes. The frames come from the same data set. |
| In the full mode: the held-out errors of the repository come out again. | A success rate. The test is open loop: it compares actions with demonstrations. |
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
MODE = os.environ.get("COMPVLA_MODE", "samples")  # "samples": 8 recorded frames. "heldout": the full held-out test.
MODEL_REPO = os.environ.get("COMPVLA_SOURCE", "anatolicvs/compvla-pi0-finetune")
DATA_REPO = os.environ.get("COMPVLA_DATA", "anatolicvs/compvla-heldout-lerobot")  # for the mode "heldout" only
CAP_GB = float(os.environ.get("COMPVLA_CAP_GB", "0"))  # more than 0: PyTorch gets at most this much GPU memory
WORKERS = int(os.environ.get("COMPVLA_WORKERS", "2"))  # processes that decode the videos in the mode "heldout"
OUT = os.environ.get("COMPVLA_OUT", "vla_out")  # folder for the results file and the figures

os.makedirs(OUT, exist_ok=True)
GPUS = []
if shutil.which("nvidia-smi"):
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True)
    GPUS = gpu.stdout.strip().splitlines() if gpu.returncode == 0 else []
print(f"task: {TASK}   mode: {MODE}   GPUs: {GPUS or 'none'}")
assert GPUS, "this notebook needs a GPU with 16 GB: on Kaggle select the accelerator GPU T4 x2"
'''

VLA_TOKEN = '''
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
    ENV["HF_TOKEN"] = token  # only the child process that downloads the files gets the token
print("token from the Kaggle secret store:", "yes" if token else "no, and a public repository needs none")
del token
'''

VLA_CODE_INTRO = """
## 1. The code that the notebook carries

The next cells write five files of the repository to `lesson_src/`, unchanged.

| File | Content |
|---|---|
| `imitation_learning/kaggle/compvla_hub_check.py` | Download, load, predict and compare. This is the tool of this notebook. |
| `integrations/compvla/open_loop_eval.py`, `open_loop_metrics.py` | The held-out test of the repository and its errors in physical units. |
| `vla/vla_lab/open_loop_eval.py` | The mean over episodes and its bootstrap interval. |
| `integrations/compvla/requirements-compvla.lock.txt` | Each package version of the training environment. |
"""

VLA_ENV_TEXT = """
## 2. The environment and the policy code

The policy class is in the CompVLA code, not in the `lerobot` release. Thus the notebook needs two things:

1. A Python 3.11 environment with the package versions of the lock file: LeRobot v0.4.3 and PyTorch 2.7.1.
2. The CompVLA code at the commit of the training.

The environment goes to the temporary folder of the machine, so the output of the notebook stays small.
The tool runs in that environment as a child process. The kernel of the notebook keeps its own packages.
"""

VLA_ENV = f'''
def run(command, **kwargs):
    print("$", " ".join(str(part) for part in command))
    subprocess.run(command, check=True, **kwargs)


LOCK = "{SOURCE_FOLDER}/integrations/compvla/requirements-compvla.lock.txt"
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
print(f"environment ready in {{time.time() - start:.0f}} s")

CODE = os.environ.get("COMPVLA_CODE")  # a folder with the CompVLA code at the commit below
if not CODE:
    CODE = "{SOURCE_FOLDER}/third_party/CompVLA"
    if not Path(CODE, "models", "compvla").is_dir():
        run(["git", "clone", "--quiet", "https://github.com/compvla/CompVLA.git", CODE])
        run(["git", "-C", CODE, "checkout", "--quiet", "{COMPVLA_COMMIT}"])
versions = subprocess.run([PYTHON, "-c", "import lerobot, torch; print('LeRobot', lerobot.__version__, ' PyTorch', torch.__version__)"],
                          capture_output=True, text=True, env=ENV)
print(versions.stdout.strip() or versions.stderr[-400:])
'''

VLA_RUN_TEXT = """
## 3. Download, load and predict

**Do.** Run the tool. It does these steps in the mode `samples`:

1. It downloads the folder of the task and the samples file from the model repository.
2. It loads the weights in the number format of the training, bfloat16. In float32 the weights need 16.3 GB.
3. It builds the policy inputs of 8 recorded held-out frames. Each input has 3 images, the state and the token ids.
4. It predicts 8 action chunks. Each chunk has 25 actions with 26 numbers.
5. It compares the chunks with the reference chunks of our cluster GPU.

The sampler of the policy starts from noise. The samples file holds this noise, so both machines start equal.
Two GPU types still give different chunks. Each type rounds the bfloat16 sums in its own order.
The two samplers do 20 steps, and these steps enlarge a rounding difference in some numbers.
Thus the test uses the mean difference: it must be at most 0.02 standard deviations of each action number.
With the weights of another task the mean difference was 0.63, and the test failed.
The samples file also holds the token ids, because the tokenizer repository `google/paligemma-3b-pt-224` has an access gate.
In the mode `heldout` the tool also downloads the held-out episodes and tests each 5th frame.
"""

VLA_RUN = f'''
command = [PYTHON, "{SOURCE_FOLDER}/imitation_learning/kaggle/compvla_hub_check.py", "--task", TASK, "--mode", MODE,
           "--source", MODEL_REPO, "--data", DATA_REPO, "--code", CODE, "--workers", str(WORKERS),
           "--out", f"{{OUT}}/vla_results.json"]
if CAP_GB > 0:
    command += ["--cap-gb", str(CAP_GB)]
start = time.time()
done = subprocess.run(command, env=ENV, capture_output=True, text=True)
print(done.stdout[-3000:])
assert done.returncode == 0, done.stderr[-3000:]
print(f"time of the tool: {{time.time() - start:.0f}} s")
RESULTS = json.load(open(f"{{OUT}}/vla_results.json"))
'''

VLA_RESULT_TEXT = """
## 4. The result

**Observe.** The first table gives the cost of the policy on this GPU.
The second table gives the check: the difference to the reference, or the errors against the repository.
"""

VLA_RESULT = '''
EXPECTED = json.loads(r"""__EXPECTED__""")  # held-out errors of integrations/compvla/results/open_loop_full_<Task>.json

print(f"GPU: {RESULTS['gpu']} with {RESULTS['gpu_memory_gb']} GB   number format: {RESULTS.get('dtype')}")
assert not RESULTS.get("out_of_memory"), "the policy did not fit the GPU memory"
print(f"{'load the weights':32s} {RESULTS['load_seconds']:8.1f} s")
print(f"{'peak GPU memory (allocated)':32s} {RESULTS['peak_allocated_gb']:8.2f} GB")
print(f"{'peak GPU memory (reserved)':32s} {RESULTS['peak_reserved_gb']:8.2f} GB")
print(f"{'peak main memory of the tool':32s} {RESULTS['peak_ram_gb']:8.2f} GB")
if MODE == "samples":
    diff = RESULTS["difference_to_reference"]
    print(f"{'first batch of 8 chunks':32s} {RESULTS['first_chunk_seconds']:8.1f} s")
    print(f"{'next batch of 8 chunks':32s} {RESULTS['chunk_seconds']:8.1f} s")
    print()
    print(f"reference: {RESULTS['reference']['gpu']}, PyTorch {RESULTS['reference']['torch']}, {RESULTS['reference']['dtype']}")
    limit = RESULTS["tolerance"]
    print("difference to the reference, in standard deviations of each action number:")
    print(f"  mean {diff['mean']:.4f} (limit {limit['mean']})   median {diff['median']:.4f}   99 % of the numbers below {diff['percentile_99']:.3f}")
    print(f"  largest {diff['max']:.3f}, in the {diff['largest_in']}")
    print(f"  numbers over {limit['large']}: {100 * diff['share_over_large']:.2f} % (limit {100 * limit['share_over_large']:.0f} %)")
    print(f"test passed: {RESULTS['pass']}")
    print()
    print(f"{'error against the demonstration':34s} {'this run':>10s} {'reference':>10s}  unit")
    for name, row in RESULTS["errors_against_demonstration"].items():
        print(f"{name:34s} {row['this_run']:10.4f} {row['reference']:10.4f}  {row['unit']}")
    repo = EXPECTED[TASK]["heldout"]["force"]
    print()
    print(f"8 frames are a spot check. On all held-out frames the repository measured a force error of "
          f"{repo['mean']:.3f} N [{repo['low']:.3f}, {repo['high']:.3f}].")
    ok = RESULTS["pass"]
else:
    comparison = RESULTS["comparison"]
    print(f"{'held-out test':32s} {RESULTS['test_seconds']:8.1f} s for {RESULTS['heldout']['tested_frames']} frames")
    print()
    print(f"{'held-out error':24s} {'this run':>10s} {'repository':>11s} {'95 % interval':>20s}  inside  unit")
    for name, row in comparison["errors"].items():
        interval = f"[{row['repository_low']:.4f}, {row['repository_high']:.4f}]"
        print(f"{name:24s} {row['this_run']:10.4f} {row['repository']:11.4f} {interval:>20s}  {str(row['inside_interval']):6s}  {row['unit']}")
    for name in EXPECTED[TASK]["heldout"]:
        assert abs(EXPECTED[TASK]["heldout"][name]["mean"] - comparison["errors"][name]["repository"]) < 1e-12, name
    print()
    print(f"largest relative difference: {100 * comparison['largest_relative_difference']:.2f} %")
    print(f"baselines, largest difference: {comparison['baselines_largest_difference']:.2e}")
    ok = comparison["all_inside_interval"] and comparison["tested_frames_equal"]
print()
print("check passed:", ok)
'''

VLA_FIGURE_TEXT = """
## 5. One frame and its chunk

The figure shows what the policy sees in one frame and what it answers.
The frame is the one of the 8 frames with the largest force in the demonstration.
The commanded force is the stiffness times the shift of the target. It is the output that CompVLA adds to a VLA.
"""

VLA_FIGURE = f'''
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display

sys.path.insert(0, os.path.abspath("{SOURCE_FOLDER}/integrations/compvla"))
import open_loop_metrics as om

if MODE == "samples":
    chunks = np.load(f"{{OUT}}/chunks.npz")
    k = int(chunks["frame"])  # the frame with the largest demonstrated force
    steps = np.arange(chunks["predicted"].shape[1]) / 10.0  # the data set has 10 frames per second
    fig, axes = plt.subplots(1, 5, figsize=(16.0, 3.2), dpi=110, gridspec_kw={{"width_ratios": [1, 1, 1, 1.25, 1.25]}})
    for ax, camera in zip(axes[:3], ("end_effector", "front", "front_right")):
        ax.imshow(chunks[f"image_{{camera}}"].transpose(1, 2, 0))
        ax.set_title(camera, fontsize=9)
        ax.axis("off")
    series = (("this GPU", "predicted", "#2563eb", "-"), ("reference", "reference", "#f59e0b", "--"),
              ("demonstration", "recorded", "#111827", ":"))
    for label, key, color, style in series:
        chunk = chunks[key][k:k + 1]
        axes[3].plot(steps, 1000 * np.linalg.norm(chunk[0, :, 3:6], axis=-1), style, color=color, label=label)
        axes[4].plot(steps, np.linalg.norm(om.commanded_force(chunk)[0], axis=-1), style, color=color, label=label)
    axes[3].set_ylabel("linear speed (mm/s)")
    axes[4].set_ylabel("commanded force (N)")
    for ax in axes[3:]:
        ax.set_xlabel("time in the chunk (s)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(f"CompVLA, task {{TASK}}: held-out frame {{k + 1}} of 8 and its action chunk", fontsize=10)
else:
    names = list(RESULTS["comparison"]["errors"])
    fig, ax = plt.subplots(figsize=(9.0, 3.6), dpi=110)
    ratio = [RESULTS["comparison"]["errors"][n]["this_run"] / RESULTS["comparison"]["errors"][n]["repository"] for n in names]
    ax.bar(range(len(names)), ratio, color="#2563eb")
    ax.axhline(1.0, color="#111827", linewidth=1.0)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("this run / repository")
    ax.set_title(f"CompVLA, task {{TASK}}: held-out errors of this run against the repository", fontsize=10)
fig.tight_layout()
fig.savefig(f"{{OUT}}/vla_check.png")
plt.close(fig)
display(Image(f"{{OUT}}/vla_check.png"))
assert ok, "the check failed: see the tables of section 4"
print(f"total time of the notebook: {{time.time() - T_START:.0f}} s")
'''

VLA_CLOSING = r"""
## 6. Check your understanding

**Teach back.** Explain to a colleague why the notebook stores the noise of the sampler in the samples file.
Then explain why equal chunks on two machines say nothing about the success of the robot.

**Gap check.**

| Statement | Correct? |
|---|---|
| "The policy loads in float32 on a T4." | No. The 4.08 billion weights need 16.3 GB in float32. In bfloat16 they need 8.2 GB. |
| "Two GPUs give the same numbers bit for bit." | No. Each GPU type rounds bfloat16 sums in its own order. Between two of our GPU types one number differed by 1.8 standard deviations. The mean difference was at most 0.010. |
| "A small difference to the reference means a good policy." | No. It means the same policy. The quality is the error against the demonstration. |
| "A small open-loop error means the robot succeeds." | No. On a robot each small error changes the next image. Only a closed-loop test gives a success rate. |
| "The loader stops when the weights are missing." | No. The CompVLA loader prints a message and returns random weights. `load_policy` makes an error of it. |

## Limits

| Limit | Fact |
|---|---|
| Test | Open loop. No robot and no compliance controller ran a policy. |
| Frames | 8 frames of each task in the mode `samples`. The mode `heldout` tests each 5th frame of all held-out episodes. |
| Instruction | One fixed instruction for each task. A new instruction needs the tokenizer `google/paligemma-3b-pt-224`, which has an access gate. |
| Seeds | One training seed for each task. |
| Speed | 8 chunks took 7.1 s on a Tesla P100 and 0.6 s on an A100. The time on a robot computer is a different number. |
| Kaggle | Kaggle gives a Tesla T4. Our cluster has no T4. We tested a Tesla P100, which also has 16 GB. |

## Licenses and attribution

| Part | License | Note |
|---|---|---|
| Code of this notebook | Apache-2.0 | Our own. |
| CompVLA code | Apache-2.0 | `compvla/CompVLA`, commit `8393e22`. The notebook clones it and does not carry it. |
| Weights | Gemma Terms of Use | Fine-tunes of `lerobot/pi0_base`, which starts from PaliGemma. See <https://ai.google.dev/gemma/terms>. |
| Frames and demonstrations | CC BY 4.0 | CompVLA data set, Kim et al., 2026, <https://compvla.github.io>. We converted and cropped nothing but the format. |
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
                     "heldout": {name: {key: row[name][key] for key in ("mean", "low", "high")}
                                 for name in row if isinstance(row[name], dict) and "mean" in row[name]}}
    return json.dumps(out, separators=(",", ":"))


def writefile(path: str) -> tuple[str, str]:
    return "code", f"%%writefile {SOURCE_FOLDER}/{path}\n" + (REPO / path).read_text()


def cells(name: str) -> list[tuple[str, str]]:
    """The cells of one notebook in order, as (kind, text). Markdown has the form of the repository documents."""
    folders = sorted({f"{SOURCE_FOLDER}/{Path(path).parent}" for path in NOTEBOOKS[name]["files"]})
    make = ("import os\n\n" + f"for folder in {json.dumps(folders)}:\n" + "    os.makedirs(folder, exist_ok=True)\n"
            + 'print("folders for the lesson code: ready")')
    files = [("code", make)] + [writefile(path) for path in NOTEBOOKS[name]["files"]]
    if name == "bc_dagger_compounding_error":
        out = [("markdown", BC_TITLE), ("code", BC_SETTINGS), ("code", BC_INSTALL), ("markdown", BC_CODE_INTRO), *files,
               ("code", BC_IMPORTS), ("markdown", BC_IDEA), ("code", BC_TABLES), ("markdown", BC_OBSERVE),
               ("code", BC_RUN), ("markdown", BC_FIGURE_TEXT), ("code", BC_FIGURE), ("markdown", BC_COMPARE_TEXT),
               ("code", BC_COMPARE.replace("__EXPECTED__", bc_expected())), ("markdown", BC_TESTS_TEXT),
               ("code", BC_TESTS), ("markdown", BC_CLOSING)]
    else:
        out = [("markdown", VLA_TITLE), ("code", VLA_SETTINGS), ("code", VLA_TOKEN), ("markdown", VLA_CODE_INTRO),
               *files, ("markdown", VLA_ENV_TEXT), ("code", VLA_ENV), ("markdown", VLA_RUN_TEXT), ("code", VLA_RUN),
               ("markdown", VLA_RESULT_TEXT), ("code", VLA_RESULT.replace("__EXPECTED__", vla_expected())),
               ("markdown", VLA_FIGURE_TEXT), ("code", VLA_FIGURE), ("markdown", VLA_CLOSING)]
    return [(kind, text.strip("\n") + ("\n" if text.lstrip().startswith("%%writefile") else "")) for kind, text in out]


def to_jupyter(text: str) -> str:
    """The math form of the repository documents -> the math form that a notebook renders."""
    text = re.sub(r"```math\n(.*?)\n```", lambda match: "$$\n" + match.group(1) + "\n$$", text, flags=re.S)
    return re.sub(r"\$`([^`\n]+)`\$", r"$\1$", text)


def build(name: str) -> dict:
    """One notebook as a dict in the nbformat 4 form, without outputs."""
    notebook_cells = []
    for index, (kind, text) in enumerate(cells(name)):
        cell = {"cell_type": kind, "metadata": {}, "id": f"cell-{index:02d}",
                "source": (to_jupyter(text) if kind == "markdown" else text).splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            if text.startswith("%%writefile"):
                cell["metadata"] = {"jupyter": {"source_hidden": True}, "_kg_hide-input": True}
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
    return "\n\n".join(text.strip("\n") for name in NOTEBOOKS for kind, text in cells(name) if kind == "markdown") + "\n"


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
