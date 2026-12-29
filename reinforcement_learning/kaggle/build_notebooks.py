"""Builds the public notebooks of reinforcement_learning/ from the files of the repository.

Each notebook carries its code in `%%writefile` cells. Thus it runs on Kaggle, on Colab and on a
cluster node without a clone of this repository. A cell path is `lesson_src/` plus the path of the
file in the repository. A notebook carries only files of this repository: the test
tests/test_kaggle_notebooks.py reads the list of course files in NOTICE and fails for each of them.

Run from the repository root:

    python reinforcement_learning/kaggle/build_notebooks.py                 # writes the notebooks
    python reinforcement_learning/kaggle/build_notebooks.py --check         # exit 1: a notebook is old
    python reinforcement_learning/kaggle/build_notebooks.py --markdown DIR  # the text cells, for the linter
    python reinforcement_learning/kaggle/build_notebooks.py --stage DIR --user KAGGLE_USER
                                                                            # one Kaggle kernel folder each
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = "lesson_src"
RL = "reinforcement_learning"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def carry(repo_path: str) -> dict:
    """One `%%writefile` cell with one file of the repository, unchanged."""
    text = (REPO / repo_path).read_text(encoding="utf-8")
    return code(f"%%writefile {SRC}/{repo_path}\n" + text.rstrip("\n"))


def folders_cell(files, empty_files) -> dict:
    """Makes the folders of the carried files, and the empty package files."""
    folders = sorted({str(Path(SRC) / Path(f).parent) for f in list(files) + list(empty_files)})
    return code(
        "import os\n\n"
        f"FOLDERS = {json.dumps(folders, indent=4)}\n"
        f"EMPTY_FILES = {json.dumps([f'{SRC}/{f}' for f in empty_files], indent=4)}\n"
        "for folder in FOLDERS:\n"
        "    os.makedirs(folder, exist_ok=True)\n"
        "for path in EMPTY_FILES:\n"
        "    open(path, \"a\").close()\n"
        "print(len(FOLDERS), \"folders,\", len(EMPTY_FILES), \"empty package files\")"
    )


INSTALL = '''
import importlib.util
import subprocess
import sys


def install_missing(packages):
    """Installs a package only when the import name is not there. PACKAGES: {import name: pip name}."""
    missing = [pip for name, pip in packages.items() if importlib.util.find_spec(name) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    return missing


print("installed:", install_missing(PACKAGES) or "nothing, all packages are there")
'''

MIT_NOTICE = '''
## Licenses

The code of this notebook has the Apache-2.0 license. Parts of the maze code come from
`justinjfu/diagnosing_qlearning` through the Colab of the tutorial. That project has the MIT license:

```text
MIT License

Copyright (c) 2018 Justin Fu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
'''

# ============================================================== notebook 1: offline RL

OFFLINE_FILES = (
    f"{RL}/kaggle/compare_results.py",
    f"{RL}/offline_rl/gridworld.py",
    f"{RL}/offline_rl/algorithms.py",
    f"{RL}/offline_rl/plotting.py",
    f"{RL}/offline_rl/experiments.py",
    f"{RL}/offline_rl/tests/test_offline_rl.py",
    f"{RL}/offline_rl/figures/offline_rl_results.json",
)
OFFLINE_EMPTY = (f"{RL}/offline_rl/__init__.py", f"{RL}/offline_rl/tests/__init__.py")

OFFLINE_TITLE = '''
# Offline RL: Why Fitted Q-Iteration Overestimates and How CQL Repairs It

Offline reinforcement learning (RL) learns a policy from a fixed dataset. The agent never tries a new action.
The danger is in the Q-function. It guesses a value for each action that the dataset does not show.
The `max` of the Bellman backup then takes the most optimistic guess, and the policy follows it.
Conservative Q-learning (CQL) pushes these guesses down.

This notebook trains 175 small Q-networks on a maze: 3 experiments, 5 seeds for each setting.
Then it compares each number with the results file of the repository.

**Analogy.** A student learns chess only from the recorded games of one strong player.
A move that the player never made has no record. A naive student thinks that an unknown move is a brilliant move.
A conservative student thinks that an unknown move is probably bad.

| Item | Value |
|---|---|
| Lesson | `reinforcement_learning/offline_rl/` of the repository |
| Method | The Colab exercise of the NeurIPS 2020 tutorial on offline RL by Kumar and Levine |
| Algorithms | Q-iteration, fitted Q-iteration (FQI), CQL in two variants (Kumar et al., arXiv 2006.04779) |
| Code | Our port of the Colab cells to Python modules. Ours: the seeds, the tests and the exact policy evaluation. |
| License of the code | Apache-2.0 |
| Attribution | Parts of the maze code come from `justinjfu/diagnosing_qlearning` (MIT). The last cell holds its notice. |
| Accelerator | None. Each network has 2 layers of 20 units, thus a GPU gives no gain. |
| Run time | About 5 minutes with 4 CPU cores |

## 1. Choose the mode

`full` runs all 175 runs. These are the numbers of the repository. `quick` runs 8 runs with 1 seed as a smoke test.
'''

OFFLINE_CONFIG = '''
import json
import os
import shutil
import subprocess
import sys
import time

MODE = os.environ.get("RL_KAGGLE_MODE", "full")  # "full" or "quick"
WORKERS = int(os.environ.get("RL_KAGGLE_WORKERS", str(min(8, os.cpu_count() or 1))))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"  # one thread for each process: the processes give the speed
OUT = "results"
LESSON = os.path.join("lesson_src", "reinforcement_learning")
os.makedirs(OUT, exist_ok=True)
START = time.time()
print("mode:", MODE, "| processes:", WORKERS)
'''

OFFLINE_RUN_TESTS = '''
REFERENCE = json.load(open(os.path.join(LESSON, "offline_rl", "figures", "offline_rl_results.json")))
print("results file of the repository:", REFERENCE["runs"], "runs")

tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "offline_rl/tests"],
                       cwd=LESSON, capture_output=True, text=True)
print(tests.stdout[-600:])
assert tests.returncode == 0, tests.stderr[-2000:]
TESTS_LINE = tests.stdout.strip().splitlines()[-1]
'''

OFFLINE_RUN = '''
command = [sys.executable, "-m", "offline_rl.experiments", "--workers", str(WORKERS)]
if MODE == "quick":
    command.append("--quick")
run = subprocess.run(command, cwd=LESSON, env=dict(os.environ, MPLBACKEND="Agg"), capture_output=True, text=True)
print(run.stdout[-600:])
assert run.returncode == 0, run.stderr[-2000:]

name = "offline_rl_results_quick.json" if MODE == "quick" else "offline_rl_results.json"
RESULTS = json.load(open(os.path.join(LESSON, "offline_rl", "figures", name)))
shutil.copyfile(os.path.join(LESSON, "offline_rl", "figures", name), os.path.join(OUT, name))
print(RESULTS["runs"], "runs in", RESULTS["seconds"], "s")
'''

OFFLINE_COMPARE = '''
sys.path.insert(0, os.path.join(LESSON, "kaggle"))
import compare_results

COMPARISON = compare_results.compare_offline(RESULTS, REFERENCE)
print("runs compared with the repository:", COMPARISON["rows_compared"], "of", COMPARISON["rows_in_reference"])
print("runs with an equal return:        ", COMPARISON["rows_with_equal_return"])
print("runs with all numbers equal:      ", COMPARISON["rows_equal"])
print("numbers compared:                 ", COMPARISON["numbers_compared"])
print("numbers equal in each digit:      ", COMPARISON["numbers_equal"])
print("numbers within 1e-6, relative:    ", COMPARISON["numbers_within_1e-6_relative"])
print("median relative difference of the other numbers:", COMPARISON["median_relative_difference_of_the_unequal_numbers"])
print("largest difference:               ", COMPARISON["largest_abs_difference"], "at", COMPARISON["largest_difference_at"])
'''

OFFLINE_TABLES = '''
def table(group, metric="normalized_return"):
    """One line for each setting: the mean and the standard deviation of 5 seeds, here and in the repository."""
    print(f"{group}: {metric}")
    print(f"  {'setting':28s} {'this run':>18s} {'repository':>18s}")
    for setting, row in RESULTS["summary"][group].items():
        ours, ref = row[metric], REFERENCE["summary"][group][setting][metric]
        print(f"  {setting:28s} {ours['mean']:9.3f} +- {ours['std']:5.3f} {ref['mean']:9.3f} +- {ref['std']:5.3f}")


if MODE == "full":
    for group in RESULTS["summary"]:
        table(group)
        print()
    table("exp1_fqi_by_composition", "mean_overestimation")
else:
    print("The quick mode has 1 seed. It makes no table. Set MODE to full for the tables.")
'''

OFFLINE_FIGURES = '''
from IPython.display import Image, display

if MODE == "full":
    for figure in ("01_gridworld_q_errors_and_visitation.png", "02_offline_rl_experiments_5_seeds.png",
                   "03_return_over_training.png"):
        shutil.copyfile(os.path.join(LESSON, "offline_rl", "figures", figure), os.path.join(OUT, figure))
        display(Image(filename=os.path.join(OUT, figure)))
'''

OFFLINE_SUMMARY = '''
SUMMARY = {
    "notebook": "offline_rl_fqi_cql_gridworld",
    "mode": MODE,
    "host": compare_results.host_info(("torch", "numpy", "matplotlib")),
    "tests": TESTS_LINE,
    "runs": RESULTS["runs"],
    "seconds_of_the_runs": RESULTS["seconds"],
    "seconds_of_the_notebook": round(time.time() - START, 1),
    "comparison_with_the_repository": COMPARISON,
}
with open(os.path.join(OUT, "offline_rl_kaggle_summary.json"), "w") as handle:
    json.dump(SUMMARY, handle, indent=1)
print(json.dumps({k: v for k, v in SUMMARY.items() if k != "comparison_with_the_repository"}, indent=1))
'''

OFFLINE_READ = '''
## 6. Read the result

| Finding | Where you see it |
|---|---|
| FQI is accurate on the data and wrong for the policy. | Experiment 1: the error of all actions is larger than the error on the data. |
| Uniform data gives the best return. | Experiment 1: no action is outside the data. |
| CQL finds the optimal policy where FQI fails. | Experiment 2: CQL v1 with alpha 0.3 to 3 has a return of 1.0 in 5 of 5 seeds. |
| A large alpha makes CQL too careful. | Experiment 2: at alpha 10 the return of v1 drops. |
| With few samples the values of FQI explode. | Experiment 3: compare `mean_overestimation` of FQI and of CQL. |

**Teach back.** Why can FQI be accurate on the data and still give a bad policy?

**Gap check.** The policy takes the action with the largest Q-value. That action can be outside the data.
There the network has no target, thus its value is a guess. The `max` prefers a guess that is too high.

## 7. Limits

| Limit | Detail |
|---|---|
| Size | One maze of 4 by 8 cells and 5 seeds. The lesson has no continuous actions and no D4RL dataset. |
| Policy selection | Fitted Q-evaluation is not in the lesson. |
| AMD CPU | The results file of the repository comes from an AMD EPYC 9554 node. An AMD EPYC 7402 node gave the same 3650 numbers. |
| Intel CPU | On an Intel Xeon node, 8 of 175 runs got another return. 2 of 35 settings got another mean return. |
| Diverged runs | Some FQI runs diverge. Their values are large, thus a small change of the last digit grows there. |
'''


def offline_cells() -> list:
    cells = [md(OFFLINE_TITLE), code(OFFLINE_CONFIG)]
    cells.append(code('PACKAGES = {"torch": "torch", "numpy": "numpy", "matplotlib": "matplotlib", "pytest": "pytest"}\n'
                      + INSTALL))
    cells.append(md('''
## 2. Write the lesson code

Each cell below writes one file of the repository, unchanged.
The last file is the results file of the repository: 175 runs from a cluster node.

| File | Content |
|---|---|
| `kaggle/compare_results.py` | Compares two results files number by number. |
| `offline_rl/gridworld.py` | The maze: tiles, transition noise, observations. |
| `offline_rl/algorithms.py` | Q-iteration, FQI, CQL, the dataset tools and the exact policy evaluation. |
| `offline_rl/plotting.py` | Draws Q-values on the maze. |
| `offline_rl/experiments.py` | The 3 experiments over 5 seeds. |
| `offline_rl/tests/test_offline_rl.py` | 8 tests. |
'''))
    cells.append(folders_cell(OFFLINE_FILES, OFFLINE_EMPTY))
    cells += [carry(f) for f in OFFLINE_FILES]
    cells.append(md('''
## 3. Run the tests

The cell first reads the results file of the repository into memory. The run of step 4 writes a new file with the same name.
'''))
    cells.append(code(OFFLINE_RUN_TESTS))
    cells.append(md('''
## 4. Run the experiments

| Experiment | Question | Runs |
|---|---|---|
| 1 | How wrong is FQI for 5 compositions of the data? | 25 |
| 2 | Which strength `alpha` does CQL need? Two variants. | 40 |
| 3 | What changes with a finite dataset of 20 to 2000 transitions? | 110 |
'''))
    cells.append(code(OFFLINE_RUN))
    cells.append(md('''
## 5. Compare with the repository

The comparison takes each run by its key: experiment, algorithm, setting and seed.
It counts the numbers that are equal in each digit. The run time is no result, thus the comparison leaves it out.
'''))
    cells += [code(OFFLINE_COMPARE), code(OFFLINE_TABLES), code(OFFLINE_FIGURES), code(OFFLINE_SUMMARY)]
    cells += [md(OFFLINE_READ), md(MIT_NOTICE)]
    return cells


# ============================================================== notebook 2: PPO on the SO-100 arm

PPO_FILES = (
    f"{RL}/kaggle/course_fill.py",
    f"{RL}/kaggle/course_fills.json",
    f"{RL}/kaggle/grid_pool.py",
    f"{RL}/kaggle/compare_results.py",
    f"{RL}/kaggle/reference/ppo_so100_runs.json",
    f"{RL}/rl/ppo_reference.py",
    f"{RL}/algorithms/ppo_kl_stop.py",
    f"{RL}/algorithms/kl_brakes_report.py",
    f"{RL}/algorithms/figures/kl_brakes.json",
    f"{RL}/experiments/__init__.py",
    f"{RL}/experiments/user_config.py",
    f"{RL}/experiments/logx.py",
    f"{RL}/experiments/run_utils.py",
    f"{RL}/experiments/run.py",
    f"{RL}/experiments/run_entrypoint.py",
    f"{RL}/experiments/algos.py",
    f"{RL}/experiments/plot.py",
    f"{RL}/experiments/bench_dqn_cartpole.py",
    f"{RL}/experiments/figures/ppo_so100_clip_2m_summary.csv",
    f"{RL}/experiments/figures/ppo_so100_clip_fixedlr_summary.csv",
    f"{RL}/experiments/tests/test_experiments.py",
    f"{RL}/tests/test_ppo_paper.py",
    f"{RL}/tests/test_ppo_kl_stop.py",
    "slurms/rl_experiment_grid.sh",
)
PPO_EMPTY = (f"{RL}/algorithms/__init__.py", f"{RL}/experiments/tests/__init__.py")

PPO_TITLE = '''
# PPO on the SO-100 Arm: the Clip Sweep and the KL Brakes

Proximal policy optimization (PPO) limits each policy update with a clip range.
The PPO paper compares three clip ranges on 7 MuJoCo tasks. This notebook repeats the sweep on a robot arm.
The result is a surprise: with clip 0.3 the agent learns almost nothing.
Then the notebook finds the cause with two more experiments and one new variant of the agent.

**Analogy.** A car has two brakes on one wheel. The clip range is the first brake. A rule on the
Kullback-Leibler (KL) divergence is the second brake. When you loosen the first brake, the second brake does all the work.
The car then moves slower than before.

| Item | Value |
|---|---|
| Lessons | `reinforcement_learning/experiments/`, `algorithms/`, `tests/` and `rl/ppo_reference.py` of the repository |
| Task | The SO-100 arm in MuJoCo moves its end-effector to a target. One episode has 30 steps. |
| Paper | Schulman et al., "Proximal Policy Optimization Algorithms", arXiv 1707.06347, Table 1 |
| Launcher | Our implementation of the method on the Spinning Up page "Running Experiments" |
| KL stop rule | The rule `target_kl` of Stable-Baselines3 PPO, written again for this agent |
| Code | Ours: the launcher, the tests, the variant, the report and the comparison |
| License of the code | Apache-2.0 |
| Course code | The exercise files, the environment and the arm model belong to the ETH Zurich robot learning course 2026. That repository has no license. This notebook does not contain these files. It downloads them at run time. |
| Accelerator | None. One MuJoCo step and one policy call for each step run on one CPU core. A GPU gives no gain. |
| Run time | `quick`: about 7 minutes with 4 CPU cores. `full`: about 4 hours for the clip sweep. |

## 1. Choose the mode and the grids

`quick` runs each grid with 1 seed and 16 iterations. It proves that each step works.
`full` runs 3 seeds and all iterations. These are the numbers of the repository.

| Grid | Runs in `full` | Iterations | Question |
|---|---|---|---|
| `clip_2m` | 9 | 1000 | Which clip range is the best on this task? |
| `clip_fixedlr` | 9 | 489 | Does a fixed learning rate remove the failure of clip 0.3? |
| `kl_stop_vs_ppo` | 12 | 489 | Does a KL stop in place of the learning-rate rule remove it? |
| `ppo_c03_kl0225` | 3 | 489 | Does a KL target at the scale of the clip range remove it? |
| `klstop_c03_kl03` | 3 | 489 | The same question for the variant, clip 0.3. |
| `klstop_c02_kl0133` | 3 | 489 | The same question for the variant, clip 0.2. |

One iteration is 2048 environment steps. It takes about 6 seconds on one core of an Intel Xeon E5-2640 v4.
With 4 cores, `clip_2m` takes about 4 hours, and the 5 other grids take about 6 hours.
A Kaggle session ends after 12 hours. Set `GRIDS` to the names of the grids that you need.
'''

PPO_CONFIG = '''
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

MODE = os.environ.get("RL_KAGGLE_MODE", "quick")  # "quick" or "full"
GRIDS = os.environ.get("RL_KAGGLE_GRIDS", "all" if MODE == "quick" else "clip_2m").split(",")
WORKERS = int(os.environ.get("RL_KAGGLE_WORKERS", str(os.cpu_count() or 1)))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"  # one thread for each process, as one Slurm array task of the repository
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the runs of the repository used the CPU

# name: (arguments of experiments.run, iterations of the repository run)
GRID_ARGS = {
    "clip_2m": ("ppo --exp_name ppo_so100_clip_2m --clip_ratio 0.1 0.2 0.3", 1000),
    "clip_fixedlr": ("ppo --exp_name ppo_so100_clip_fixedlr --clip_ratio 0.1 0.2 0.3 "
                     "--learning_rate 1e-3 --target_kl 1e9", 489),
    "kl_stop_vs_ppo": ("ppo --exp_name ppo_kl_stop_vs_ppo --agent ppo ppo_kl_stop --clip_ratio 0.2 0.3", 489),
    "ppo_c03_kl0225": ("ppo --exp_name ppo_c03_kl0225 --agent ppo --clip_ratio 0.3 --target_kl 0.0225", 489),
    "klstop_c03_kl03": ("ppo --exp_name klstop_c03_kl03 --agent ppo_kl_stop --clip_ratio 0.3 --target_kl 0.03", 489),
    "klstop_c02_kl0133": ("ppo --exp_name klstop_c02_kl0133 --agent ppo_kl_stop --clip_ratio 0.2 --target_kl 0.0133",
                          489),
}
if GRIDS == ["all"]:
    GRIDS = list(GRID_ARGS)
SEEDS = "0" if MODE == "quick" else "0 10 20"
QUICK_ITERATIONS = 16  # the report script smooths over 15 iterations
STAMP = "2026-11-28_00-00-00"  # the report script of the repository reads the folders of this date

OUT = os.path.abspath("results")
SRC = os.path.abspath("lesson_src")
os.makedirs(OUT, exist_ok=True)
START = time.time()
print("mode:", MODE, "| grids:", GRIDS, "| processes:", WORKERS)
'''

PPO_BUILD_LAB = '''
sys.path.insert(0, os.path.join(SRC, "reinforcement_learning", "kaggle"))
import compare_results
import course_fill

LAB_ROOT = os.path.join(tempfile.gettempdir(), "rl_lab")  # outside the output folder of the notebook
LAB = os.path.join(LAB_ROOT, "reinforcement_learning")
SPEC = course_fill.load_fills()
print("course repository:", SPEC["repository"], "at commit", SPEC["commit"][:12])
COURSE = os.environ.get("RL_KAGGLE_COURSE")  # a local copy of the course RL folder, for a machine without internet
for row in course_fill.build_lab(LAB_ROOT, overlay=SRC, course=COURSE):
    print(f"  {row['file']}: {row['course_lines']} course lines, {row['replacements']} replacements, "
          f"{row['our_lines']} lines of ours, both hashes correct")
print("laboratory folder:", sorted(os.listdir(LAB)))


def lab_run(arguments, **options):
    """Runs Python in the laboratory folder. Prints the end of the output. Stops on an error."""
    done = subprocess.run([sys.executable, *arguments], cwd=LAB, capture_output=True, text=True,
                          env=dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=LAB), **options)
    print(done.stdout[-1500:])
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout
'''

PPO_TESTS = '''
output = lab_run(["-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "tests", "experiments/tests"])
TESTS_LINE = output.strip().splitlines()[-1]
'''

PPO_DQN = '''
dqn_dir = os.path.join(OUT, "dqn_grid")
shutil.rmtree(dqn_dir, ignore_errors=True)
epochs, runs = ("1", "1") if MODE == "quick" else ("10", "3")
dqn_start = time.time()
lab_run(["-m", "experiments.bench_dqn_cartpole", "--num_runs", runs, "--epochs", epochs, "--data_dir", dqn_dir])
DQN = {"seconds": round(time.time() - dqn_start, 1), "runs": {}}
for name, data in compare_results.collect_runs(dqn_dir).items():
    DQN["runs"][name] = {"epochs": len(data["Epoch"]), "last_test_return": float(data["AverageTestEpRet"][-1])}
    print(f"{name:45s} epochs {len(data['Epoch'])}  test return of the last epoch {data['AverageTestEpRet'][-1]}")
'''

PPO_SAC = '''
SAC_SNIPPET = """
import runpy
import exercises.ex4_sac_config as config
config.SAC_PARAMETERS.update(total_iterations=4, replay_size=20000)
runpy.run_path("scripts/train_sac.py", run_name="__main__")
"""
sac_start = time.time()
output = lab_run(["-c", SAC_SNIPPET])
SAC = {"seconds": round(time.time() - sac_start, 1), "last_line": output.strip().splitlines()[-1]}
'''

PPO_GRIDS = '''
command = [os.path.join(SRC, "reinforcement_learning", "kaggle", "grid_pool.py"),
           "--workers", str(WORKERS), "--stamp", STAMP, "--keep-finished"]
for grid in GRIDS:
    arguments, iterations = GRID_ARGS[grid]
    if MODE == "quick":
        iterations = QUICK_ITERATIONS
    text = f"{arguments} --seed {SEEDS} --total_iterations {iterations} --cpu 1 --dt"
    print("grid", grid, "->", text)
    command += ["--grid", text]
grid_start = time.time()
lab_run(command)  # all experiments of all grids share the processes
GRID_SECONDS = round(time.time() - grid_start, 1)
'''

PPO_COMPARE = '''
LOGS = os.path.join(LAB, "logs", "experiments")
RUNS = compare_results.collect_runs(LOGS)
REFERENCE = json.load(open(os.path.join(SRC, "reinforcement_learning", "kaggle", "reference", "ppo_so100_runs.json")))
COMPARISON = compare_results.compare_runs(RUNS, REFERENCE)

print(f"{'run':42s} {'rows':>5s} {'equal rows from the start':>26s} {'all rows equal':>15s} {'largest difference':>19s}")
for name, row in COMPARISON["runs"].items():
    print(f"{name:42s} {row['rows']:5d} {row['equal_rows_from_start']:14d} of {row['rows_compared_one_by_one']:<8d} "
          f"{str(row['all_rows_equal']):>15s} {row['largest_abs_difference_in_compared_rows']:19.3g}")
print()
print("runs with all compared rows equal:", COMPARISON["runs_with_all_compared_rows_equal"], "of", COMPARISON["runs_compared"])
print("runs of full length, equal in all rows:", COMPARISON["runs_of_full_length_equal_in_all_rows"],
      "of", COMPARISON["runs_of_full_length"])
'''

PPO_TABLES = '''
# Source of the repository values: experiments/README.md, section 13 (clip sweep and ablation, 1.0 million steps).
README_RETURN_AT_1M = {
    "ppo_so100_clip_2m_cli0-1": 41.8, "ppo_so100_clip_2m_cli0-2": 33.4, "ppo_so100_clip_2m_cli0-3": 8.5,
    "ppo_so100_clip_fixedlr_cli0-1": 42.7, "ppo_so100_clip_fixedlr_cli0-2": 44.8, "ppo_so100_clip_fixedlr_cli0-3": 43.3,
}
TABLES = {}
experiments = sorted({name.rsplit("_s", 1)[0] for name in RUNS})
rows = min(len(data["Epoch"]) for data in RUNS.values())
print(f"{'experiment':42s} {'seeds':>5s} {'rows':>9s} {'return':>16s} {'error in mm':>16s} {'README':>7s}")
for experiment in experiments:
    length = min(len(d["Epoch"]) for n, d in RUNS.items() if n.rsplit("_s", 1)[0] == experiment)
    last = min(length, 489)  # 489 iterations are 1,001,472 steps, the budget of the paper
    first = max(1, last - 9)
    ret = compare_results.window_stats(RUNS, experiment, "AverageEpRet", first, last)
    err = compare_results.window_stats(RUNS, experiment, "TestEETrackingError", first, last, 1000.0)
    TABLES[experiment] = {"rows": [first, last], "return": ret, "ee_error_mm": err}
    readme = README_RETURN_AT_1M.get(experiment) if last == 489 else None
    print(f"{experiment:42s} {ret['n_seeds']:5d} {first:4d}-{last:<4d} {ret['mean']:8.2f} +- {ret['std']:4.2f} "
          f"{err['mean']:8.1f} +- {err['std']:4.1f} {'' if readme is None else readme:>7}")
'''

PPO_REPORTS = '''
from IPython.display import Image, display

REPORTS = {}
figures = os.path.join(OUT, "figures")
os.makedirs(figures, exist_ok=True)

# The plot command of experiments/README.md, section 12. In the full mode it gives the summary file of the repository.
for grid, reference_csv in (("clip_2m", "ppo_so100_clip_2m_summary.csv"), ("clip_fixedlr", "ppo_so100_clip_fixedlr_summary.csv")):
    if grid not in GRIDS:
        continue
    name = GRID_ARGS[grid][0].split()[2]
    summary = os.path.join(figures, name + "_summary.csv")
    lab_run(["-m", "experiments.plot", os.path.join(LOGS, "2026-11-28_" + name),
             "--value", "AverageEpRet", "TestEETrackingError", "--smooth", "10", "--last", "10",
             "--legend", "clip 0.1", "clip 0.2", "clip 0.3",
             "--out", os.path.join(figures, name + ".png"), "--summary", summary])
    display(Image(filename=os.path.join(figures, name + ".png")))
    if MODE == "full":
        reference = compare_results.read_summary_csv(
            os.path.join(SRC, "reinforcement_learning", "experiments", "figures", reference_csv))
        REPORTS[grid] = compare_results.compare_numbers(compare_results.read_summary_csv(summary), reference)
        print(grid, "summary file against the repository:", REPORTS[grid])

# The report of the worked example "develop a new algorithm". It needs all 6 grids.
if set(GRID_ARGS) <= set(GRIDS):
    lab_run(["-m", "algorithms.kl_brakes_report", "--out", os.path.join(figures, "kl_brakes.png")])
    display(Image(filename=os.path.join(figures, "kl_brakes.png")))
    if MODE == "full":
        new = json.load(open(os.path.join(figures, "kl_brakes.json")))
        reference = json.load(open(os.path.join(SRC, "reinforcement_learning", "algorithms", "figures", "kl_brakes.json")))
        REPORTS["kl_brakes"] = compare_results.compare_numbers(
            compare_results.kl_rows(new), compare_results.kl_rows(reference))
        print("kl_brakes.json against the repository:", REPORTS["kl_brakes"])
else:
    print("The KL report needs all 6 grids. This run has:", GRIDS)
'''

PPO_SUMMARY = '''
runs_out = os.path.join(OUT, "runs")
for path in sorted(os.listdir(LOGS)):
    if path.startswith("2026-11-28_"):
        for run in sorted(os.listdir(os.path.join(LOGS, path))):
            target = os.path.join(runs_out, path, run)
            os.makedirs(target, exist_ok=True)
            for name in ("progress.txt", "config.json"):
                source = os.path.join(LOGS, path, run, name)
                if os.path.isfile(source):
                    shutil.copyfile(source, os.path.join(target, name))

SUMMARY = {
    "notebook": "ppo_so100_clip_and_kl_lab",
    "mode": MODE,
    "grids": GRIDS,
    "host": compare_results.host_info(("torch", "numpy", "mujoco", "gymnasium")),
    "course_commit": SPEC["commit"],
    "tests": TESTS_LINE,
    "dqn_grid": DQN,
    "sac_short_run": SAC,
    "seconds_of_the_grids": GRID_SECONDS,
    "seconds_of_the_notebook": round(time.time() - START, 1),
    "tables": TABLES,
    "comparison_with_the_repository_runs": COMPARISON,
    "comparison_with_the_repository_tables": REPORTS,
}
with open(os.path.join(OUT, "ppo_so100_kaggle_summary.json"), "w") as handle:
    json.dump(SUMMARY, handle, indent=1)
short = {k: v for k, v in SUMMARY.items() if k not in ("comparison_with_the_repository_runs", "tables")}
print(json.dumps(short, indent=1))
'''

PPO_READ = '''
## 9. Read the result

The numbers below come from the repository: `experiments/README.md` section 13 and `algorithms/figures/kl_brakes.json`.
The `full` mode of this notebook makes them again. All values are at 1.0 million steps, 3 seeds.

| Setting | Training return | Tracking error |
|---|---|---|
| Clip 0.1, KL target 0.01 | 41.8 ± 0.8 | 11.5 ± 3.1 mm |
| Clip 0.2, KL target 0.01 | 33.4 ± 0.8 | 10.9 ± 2.6 mm |
| Clip 0.3, KL target 0.01 | 8.5 ± 0.4 | 60.5 ± 7.6 mm |
| Clip 0.3, fixed learning rate | 43.3 ± 4.4 | 20.8 ± 9.3 mm |
| Clip 0.3, KL target 0.0225 | 39.7 ± 0.7 | 9.3 ± 0.7 mm |
| Clip 0.3, KL stop in place of the learning-rate rule | 6.4 ± 0.1 | 74.1 ± 3.3 mm |

| Finding | Evidence |
|---|---|
| Clip 0.3 fails with the default KL target. | 8.5 against 33.4 and 41.8. |
| The learning-rate rule causes the failure. | With a fixed rate, clip 0.3 reaches 43.3. |
| A KL stop does not repair it. | 6.4 against 8.5. |
| The two brakes must match. | A KL target of 0.0225 lifts clip 0.3 from 8.5 to 39.7. |

**Teach back.** You change `clip_ratio` from 0.2 to 0.3. Which second setting must you change, and why?

**Gap check.** Change `target_kl` too. The learning-rate rule divides the step by 1.5 when the KL divergence is above 2 times `target_kl`.
A wide clip range gives a large KL divergence. Then the rule holds the step at its floor of 1e-5, and the policy stops to learn.

## 10. What repeats exactly

| Item | Result |
|---|---|
| The same seed on the same CPU type | The rows of `progress.txt` are equal in each of their 6 digits. |
| The same seed on another CPU type | Row 1 is near. Then the runs drift. The repository measured up to 3.6 return between Intel and AMD nodes. |
| The mean of 3 seeds | Stable. The standard deviation of the return is below 1.4 for the default learning-rate rule. |

A CPU type rounds a floating-point sum in its own way. RL feeds each small difference back into the data that it collects.
Thus compare the seed means on another machine, not the rows.

## 11. Limits

| Limit | Detail |
|---|---|
| One task | The SO-100 reach task, 3 seeds, 1.0 or 2.05 million steps, one network size. |
| DQN and SAC | The notebook runs them for a short time. The repository has no result file for them. |
| Exercise 1 | Policy iteration and value iteration are open exercises in the repository. This notebook does not run them. |
| Course code | The course repository must stay public at the fixed commit. If not, step 3 stops with an error. |
| Trained weights | The notebook trains from zero. It loads no weights. |
'''


def ppo_cells() -> list:
    cells = [md(PPO_TITLE), code(PPO_CONFIG)]
    cells.append(code('# import name: pip name. MuJoCo and Gymnasium get the versions of the repository runs.\n'
                      'PACKAGES = {"torch": "torch", "numpy": "numpy", "matplotlib": "matplotlib", "pytest": "pytest",\n'
                      '            "gymnasium": "gymnasium==1.2.3", "mujoco": "mujoco==3.5.0", "tensorboard": "tensorboard"}\n'
                      + INSTALL))
    cells.append(md('''
## 2. Write our code

Each cell below writes one file of the repository, unchanged.

| Files | Content |
|---|---|
| `kaggle/course_fill.py`, `course_fills.json` | Download the course code and complete 3 exercise files with our lines. |
| `kaggle/grid_pool.py` | Runs the experiments of one grid at the same time. |
| `kaggle/compare_results.py`, `reference/ppo_so100_runs.json` | Compare each run with the run of the repository. |
| `rl/ppo_reference.py` | Each equation of the PPO paper as one small function. |
| `algorithms/ppo_kl_stop.py`, `kl_brakes_report.py` | The variant with a KL stop, and its report. |
| `experiments/*.py` | The launcher: grids over settings and seeds, one folder for each run, plots with a seed band. |
| `tests/`, `experiments/tests/` | 61 tests: the agent against the paper, the variant against the baseline, the launcher. |
| `experiments/figures/*.csv`, `algorithms/figures/kl_brakes.json` | The result tables of the repository. |
| `slurms/rl_experiment_grid.sh` | The Slurm script of the launcher. One test reads it. |
'''))
    cells.append(folders_cell(PPO_FILES, PPO_EMPTY))
    cells += [carry(f) for f in PPO_FILES]
    cells.append(md('''
## 3. Build the laboratory folder

The cell downloads the course repository at one fixed commit. Then it completes 3 exercise files:
each entry of `course_fills.json` replaces some lines of the course file with our lines.
Two SHA-256 values for each file prove the result. A test of the repository proves more.
Each completed file has the same syntax tree as the file behind the numbers of the repository.

The laboratory folder is in the temporary folder of the machine. Thus the output of this notebook holds no course file.
'''))
    cells.append(code(PPO_BUILD_LAB))
    cells.append(md('''
## 4. Run the tests

The tests compare the agent with the equations of the PPO paper. They also prove one property of the variant.
Without a KL limit, the variant and the baseline give the same network weights.
'''))
    cells.append(code(PPO_TESTS))
    cells.append(md('''
## 5. Run a small grid: DQN on CartPole

The launcher makes one run for each combination of the settings and the seeds. Each run gets its own folder.
This grid has 2 network sizes and 2 activation functions for the deep Q-network (DQN) of exercise 2.
'''))
    cells.append(code(PPO_DQN))
    cells.append(md('''
## 6. Run the SAC agent for a short time

The soft actor-critic (SAC) agent of exercise 4 has no grid in the repository.
This cell runs the training script of the course for 4 update rounds. It proves that the completed agent trains.
'''))
    cells.append(code(PPO_SAC))
    cells.append(md('''
## 7. Run the PPO grids

Each run is one process with one thread. This is the work of one Slurm array task in the repository.
The grid runner starts as many processes as the machine has cores.
'''))
    cells.append(code(PPO_GRIDS))
    cells.append(md('''
## 8. Compare with the repository

The repository keeps the first 20 rows of each of its 48 runs and one hash for each column.
The cell counts the rows from the start that are equal in each digit. The cell also compares a run of full length by its hashes.
'''))
    cells += [code(PPO_COMPARE), code(PPO_TABLES), code(PPO_REPORTS), code(PPO_SUMMARY)]
    cells.append(md(PPO_READ))
    return cells


# ============================================================== build, check, stage

NOTEBOOKS = {
    "offline_rl_fqi_cql_gridworld": {
        "cells": offline_cells, "files": OFFLINE_FILES, "empty": OFFLINE_EMPTY,
        "slug": "offline-rl-fqi-cql-gridworld", "title": "Offline RL FQI CQL Gridworld",
    },
    "ppo_so100_clip_and_kl_lab": {
        "cells": ppo_cells, "files": PPO_FILES, "empty": PPO_EMPTY,
        "slug": "ppo-so100-clip-and-kl-lab", "title": "PPO SO100 Clip and KL Lab",
    },
}


def build(name: str) -> str:
    """The notebook as text. The same input gives the same text."""
    cells = NOTEBOOKS[name]["cells"]()
    for index, cell in enumerate(cells):
        cell["id"] = f"cell-{index:03d}"
        cell["source"] = cell["source"].splitlines(keepends=True)
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def markdown(name: str) -> str:
    """The text cells of one notebook as one markdown document, for the linter."""
    return "\n\n".join(cell["source"] for cell in NOTEBOOKS[name]["cells"]() if cell["cell_type"] == "markdown") + "\n"


def kernel_metadata(name: str, user: str) -> dict:
    """The file kernel-metadata.json of the Kaggle command line tool. No accelerator: the code runs on the CPU."""
    spec = NOTEBOOKS[name]
    return {
        "id": f"{user}/{spec['slug']}", "title": spec["title"], "code_file": f"{spec['slug']}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": "false",
        "enable_gpu": "false", "enable_tpu": "false", "enable_internet": "true", "machine_shape": "",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 when a notebook differs from a new build")
    parser.add_argument("--markdown", metavar="DIR", help="write the text cells of each notebook to DIR/NAME.md")
    parser.add_argument("--stage", metavar="DIR", help="write DIR/SLUG/ with the notebook and kernel-metadata.json")
    parser.add_argument("--user", default="KAGGLE_USER", help="the Kaggle user name for --stage")
    args = parser.parse_args(argv)
    old = 0
    for name, spec in NOTEBOOKS.items():
        text, path = build(name), HERE / f"{name}.ipynb"
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                print(f"{path.name}: differs from a new build")
                old += 1
            continue
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.name}: {len(json.loads(text)['cells'])} cells, {len(text) // 1024} KiB")
        if args.markdown:
            Path(args.markdown).mkdir(parents=True, exist_ok=True)
            (Path(args.markdown) / f"{name}.md").write_text(markdown(name), encoding="utf-8")
        if args.stage:
            folder = Path(args.stage) / spec["slug"]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{spec['slug']}.ipynb").write_text(text, encoding="utf-8")
            (folder / "kernel-metadata.json").write_text(
                json.dumps(kernel_metadata(name, args.user), indent=2) + "\n", encoding="utf-8")
            print(f"staged {folder}")
    return 1 if old else 0


if __name__ == "__main__":
    sys.exit(main())
