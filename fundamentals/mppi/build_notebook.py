"""Builds the notebook mppi_path_tracking.ipynb from the files of this lesson.

The notebook carries the lesson code in `%%writefile` cells. So it runs on Kaggle, on Colab and on a
cluster node without a clone of this repository. Run from the repository root:

    pixi run --frozen -e pora python -m fundamentals.mppi.build_notebook                 # writes the notebook
    pixi run --frozen -e pora python -m fundamentals.mppi.build_notebook --check         # exit 1: the notebook is old
    pixi run --frozen -e pora python -m fundamentals.mppi.build_notebook --markdown F.md # the text cells, for the linters

The text cells below use the math form of the repository documents (a `math` fence, and a code span
between dollars). `to_jupyter` turns them into the form that a notebook renders.
"""

import argparse
import json
import re
from pathlib import Path as FilePath

HERE = FilePath(__file__).resolve().parent
FUNDAMENTALS = HERE.parent
NOTEBOOK = HERE / "mppi_path_tracking.ipynb"
SOURCE_FOLDER = "lesson_src"

# The files that the notebook carries, relative to fundamentals/. The order is the reading order.
PACKAGES = ("__init__.py", "closed_loop/__init__.py", "iterative_mpc/__init__.py", "mppi/__init__.py")
MODULES = (
    "mppi/core.py",
    "mppi/car.py",
    "mppi/core_jax.py",
    "mppi/controller.py",
    "mppi/simulate.py",
    "mppi/viz.py",
    "mppi/experiments.py",
    "iterative_mpc/model.py",
    "iterative_mpc/path.py",
    "iterative_mpc/scene.py",
    "iterative_mpc/controller.py",
    "iterative_mpc/simulate.py",
    "closed_loop/lqr.py",
)

TITLE = """
# MPPI: Steer a Car With 1000 Random Tries

A model predictive controller (MPC) with a solver asks one hard question: which input sequence is the best?
Model predictive path integral control (MPPI) asks 1000 easy questions: how good is this random input sequence?
Then it takes the mean of the random sequences. A sequence with a low cost counts more.

This notebook builds MPPI from five small functions and tests it against an exact answer.
Then it races MPPI against an iterative MPC on the same car, the same track and the same cost.

**Analogy.** A darts player aims at one point and throws 1000 darts with a shaky hand.
A judge gives each dart a score. Then the player moves the aim to the mean position of the darts.
A dart with a good score pulls the aim more. The next round starts at the new aim.
The aim is the plan, the shaky hand is the noise, and the judge is the cost function.

| Item | Value |
|---|---|
| Algorithm | Williams et al., "Information Theoretic MPC for Model-Based Reinforcement Learning", arXiv 1707.02342, Algorithms 1 and 2 |
| Teaching form | The four steps and the animation of the sampled paths of `MizuhoAOKI/python_simple_mppi` (MIT), commit `ee3e3bf` |
| Code | Our own, written from the equations. The notebook holds no code of that repository. |
| License of the code | Apache-2.0 |
| Machine | A CPU is sufficient. Section 9 tells you what a GPU or a TPU changes. |
| Reduced mode | Set `QUICK = True` in the first code cell, or set the environment variable `MPPI_QUICK=1`. |

## How to run it

| Place | Steps |
|---|---|
| Kaggle | Upload the notebook and switch the internet on. Select an accelerator if you want one. Then select "Run All". |
| Colab or a laptop | Open the notebook and run all cells. The second code cell installs a package only when it is missing. |
| Cluster node | `jupyter nbconvert --to notebook --execute mppi_path_tracking.ipynb --output run.ipynb` |

Each experiment cell prints its numbers and shows its figure.
Section 11 prints the headline numbers again and writes all numbers to `mppi_out/mppi_results.json`.
"""

SETTINGS = '''
import os
import sys
import time

T_START = time.time()
QUICK = os.environ.get("MPPI_QUICK", "0") == "1"  # True: fewer samples, seeds and scenes
OUT = os.environ.get("MPPI_OUT", "mppi_out")  # folder for the figures and the results file
HOST = os.environ.get("MPPI_HOST", "notebook")  # label of this machine in the results file

# One thread for each process: the experiments start one process for each closed-loop run.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # JAX takes GPU memory only when it needs it
if os.environ.get("MPPI_DEVICE", "auto") == "cpu":  # MPPI_DEVICE=cpu keeps JAX off the accelerator
    os.environ["JAX_PLATFORMS"] = "cpu"

CORES = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
WORKERS = int(os.environ.get("MPPI_WORKERS", max(1, min(16, CORES))))
print(f"quick mode: {QUICK}; cores for this process: {CORES}; worker processes: {WORKERS}; output folder: {OUT}")
'''

INSTALL = '''
import importlib.util
import subprocess

NEEDED = {"numpy": "numpy", "scipy": "scipy", "matplotlib": "matplotlib", "PIL": "pillow", "cvxpy": "cvxpy",
          "osqp": "osqp"}
OPTIONAL = {"jax": "jax"}  # the fast engine of section 9; the lesson runs without it


def install_missing(packages, needed):
    missing = [package for module, package in packages.items() if importlib.util.find_spec(module) is None]
    if not missing:
        return []
    print("installing:", " ".join(missing))
    result = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing])
    if result.returncode != 0 and needed:
        raise RuntimeError(f"pip could not install {missing}")
    return missing


installed = install_missing(NEEDED, True) + install_missing(OPTIONAL, False)
importlib.invalidate_caches()
print("installed now:", installed if installed else "nothing; each package was present")
'''

DEVICE = '''
def pick_device():
    """The device that JAX selects by itself: "tpu", "gpu", "cpu", or "none" without JAX."""
    try:
        import jax
    except ImportError:
        return "none", "JAX is not installed. The NumPy engine runs all experiments."
    kinds = {device.platform.lower() for device in jax.devices()}
    kind = "tpu" if "tpu" in kinds else "gpu" if kinds & {"gpu", "cuda"} else "cpu"
    return kind, f"JAX {jax.__version__}, devices: {jax.devices()}"


DEVICE, device_text = pick_device()
print(f"device for the JAX engine: {DEVICE}")
print(device_text)
'''

CODE_INTRO = """
## 1. The lesson code

The next cells write the code of the lesson to the folder `lesson_src`. Thus the notebook needs no other file.
Read `mppi/core.py` first. It holds the five stages of one cycle.

| File | Content |
|---|---|
| `mppi/core.py` | One MPPI cycle in NumPy: sample, roll out, cost, weights, update |
| `mppi/car.py` | The car model, the input limits and the cost, written once for NumPy and for JAX |
| `mppi/core_jax.py` | The same cycle in JAX: `vmap` over the samples and `jit` for the full cycle |
| `mppi/controller.py`, `mppi/simulate.py` | The controller of the car and the closed loop |
| `mppi/viz.py`, `mppi/experiments.py` | The drawings and the experiments E1 to E7 |
| `iterative_mpc/*.py` | The baseline: car model, spline path, obstacles and an MPC with a solver (CVXPY and OSQP) |
| `closed_loop/lqr.py` | The exact answer for the linear test: the Riccati recursion |
"""

IMPORTS = '''
sys.path.insert(0, os.path.abspath("lesson_src"))
os.environ["PYTHONPATH"] = os.path.abspath("lesson_src") + os.pathsep + os.environ.get("PYTHONPATH", "")

import numpy as np
from IPython.display import Image, display

from fundamentals.iterative_mpc import scene
from fundamentals.iterative_mpc.model import step
from fundamentals.iterative_mpc.path import reference
from fundamentals.mppi import car, core
from fundamentals.mppi import experiments as E
from fundamentals.mppi.controller import CAR_CONFIG, CarMppi

results = {}
print("lesson code:", os.path.relpath(os.path.dirname(E.__file__)))
print("numbers of the car controller:", CAR_CONFIG)
'''

CYCLE = """
## 2. One cycle has five stages

MPPI keeps one plan: one input for each of the next $`T`$ steps.
One cycle makes the plan better and gives its first input to the car.

### Stage 1: sample

The controller makes $`K`$ copies of the plan and adds random numbers to each copy.
A larger noise searches a wider area around the plan.

```math
\\textcolor{#168874}{v_t^k} = \\textcolor{#3078db}{u_t} + \\textcolor{#bd601c}{\\epsilon_t^k}, \\qquad \\epsilon_t^k \\sim \\mathcal{N}(0, \\textcolor{#bd601c}{\\Sigma})
```

```math
% legend
\\begin{aligned}
\\textcolor{#168874}{v_t^k} &\\quad \\textcolor{#168874}{\\textbf{try}\\text{: input of sample k at step t}}
\\\\ \\textcolor{#3078db}{u_t} &\\quad \\textcolor{#3078db}{\\textbf{plan}\\text{: the input sequence of the last cycle}}
\\\\ \\textcolor{#bd601c}{\\epsilon_t^k} &\\quad \\textcolor{#bd601c}{\\textbf{noise}\\text{: the random change of one input}}
\\\\ \\textcolor{#bd601c}{\\Sigma} &\\quad \\textcolor{#bd601c}{\\textbf{noise covariance}\\text{: how wide the search is}}
\\end{aligned}
```

### Stages 2 and 3: roll out and cost

The model drives each try for $`T`$ steps. The cost function gives each drive one number.
A low number is good: the car stays near the path and uses small inputs.

```math
x_{t+1}^k = \\textcolor{#7d6cc4}{F}\\big(x_t^k,\\ \\textcolor{#7d6cc4}{g}(\\textcolor{#168874}{v_t^k})\\big), \\qquad \\textcolor{#168874}{S_k} = \\phi(x_T^k) + \\sum_{t=0}^{T-1} \\Big( c(x_t^k) + \\textcolor{#c05192}{\\gamma}\\, u_t^{\\top} \\Sigma^{-1} v_t^k \\Big)
```

```math
% legend
\\begin{aligned}
\\textcolor{#7d6cc4}{F} &\\quad \\textcolor{#7d6cc4}{\\textbf{model}\\text{: one time step of the car}}
\\\\ \\textcolor{#7d6cc4}{g} &\\quad \\textcolor{#7d6cc4}{\\textbf{limits}\\text{: clips the input to the car limits}}
\\\\ \\textcolor{#168874}{v_t^k} &\\quad \\textcolor{#168874}{\\textbf{try}\\text{: input of sample k at step t}}
\\\\ \\textcolor{#168874}{S_k} &\\quad \\textcolor{#168874}{\\textbf{cost}\\text{: one number for each rollout}}
\\\\ \\textcolor{#c05192}{\\gamma} &\\quad \\textcolor{#c05192}{\\textbf{input price}\\text{: 0 for the car of this lesson}}
\\end{aligned}
```

### Stage 4: weights

The controller turns the $`K`$ costs into $`K`$ weights that sum to 1.
The temperature $`\\lambda`$ sets how much the best tries dominate.

```math
\\textcolor{#c05192}{w_k} = \\frac{\\exp\\!\\big(-\\frac{1}{\\textcolor{#c05192}{\\lambda}}\\,(\\textcolor{#168874}{S_k} - \\textcolor{#7d6cc4}{\\rho})\\big)}{\\sum_{j=1}^{K} \\exp\\!\\big(-\\frac{1}{\\lambda}\\,(S_j - \\rho)\\big)}, \\qquad \\rho = \\min_j S_j
```

```math
% legend
\\begin{aligned}
\\textcolor{#c05192}{w_k} &\\quad \\textcolor{#c05192}{\\textbf{weight}\\text{: the share of try k in the update}}
\\\\ \\textcolor{#c05192}{\\lambda} &\\quad \\textcolor{#c05192}{\\textbf{temperature}\\text{: small trusts only the best tries}}
\\\\ \\textcolor{#168874}{S_k} &\\quad \\textcolor{#168874}{\\textbf{cost}\\text{: one number for each rollout}}
\\\\ \\textcolor{#7d6cc4}{\\rho} &\\quad \\textcolor{#7d6cc4}{\\textbf{lowest cost}\\text{: keeps the largest exponential at 1}}
\\end{aligned}
```

### Stage 5: update

The new plan is the old plan plus the weighted mean of the noise.
A moving average along the time axis makes this step smooth.

```math
\\textcolor{#3078db}{u_t} \\leftarrow u_t + \\textcolor{#7d6cc4}{\\mathrm{smooth}}\\Big(\\sum_{k=1}^{K} \\textcolor{#c05192}{w_k}\\, \\textcolor{#bd601c}{\\epsilon_t^k}\\Big)
```

```math
% legend
\\begin{aligned}
\\textcolor{#3078db}{u_t} &\\quad \\textcolor{#3078db}{\\textbf{plan}\\text{: the input sequence that the controller keeps}}
\\\\ \\textcolor{#7d6cc4}{\\mathrm{smooth}} &\\quad \\textcolor{#7d6cc4}{\\textbf{moving average}\\text{: mean over some neighbor steps}}
\\\\ \\textcolor{#c05192}{w_k} &\\quad \\textcolor{#c05192}{\\textbf{weight}\\text{: the share of try k in the update}}
\\\\ \\textcolor{#bd601c}{\\epsilon_t^k} &\\quad \\textcolor{#bd601c}{\\textbf{noise}\\text{: the random change of one input}}
\\end{aligned}
```

The car gets the first input $`u_0`$. Then the plan moves one step: the controller drops $`u_0`$ and repeats the last input.

**Do.** Run the next cell. It computes the weights of five costs for three temperatures.
"""

WEIGHTS_BY_HAND = '''
costs = np.array([3.0, 4.0, 5.0, 9.0, 30.0])
print("costs:              ", costs)
for temperature in (0.1, 2.0, 1000.0):
    weights = core.information_weights(costs, temperature)
    print(f"temperature {temperature:6.1f}: weights {np.round(weights, 3)}, tries that count: "
          f"{core.effective_samples(weights):.2f}")
'''

CYCLE_OBSERVE = """
**Observe.** The lowest temperature puts all the weight on the best try. The highest temperature gives equal weights.
The number of tries that count is $`1 / \\sum_k w_k^2`$. It is 1 for one winner and $`K`$ for equal weights.

**Do.** Run the next cell. It drives the car for 16 cycles. Then it runs one cycle by hand, one stage on each line.
"""

CYCLE_BY_HAND = '''
track = E.make_track()
mppi = CarMppi(seed=0)  # 1000 samples, 25 steps of 0.2 s
state, hint = np.array(scene.START, dtype=float), None
for _ in range(16):  # drive 16 cycles first: then the car moves and the controller has a plan
    ref, hint = reference(track, state, scene.TARGET_SPEED, mppi.horizon, mppi.dt, hint)
    state = step(state, mppi.plan(state, ref).inputs[0], mppi.dt, mppi.car.wheelbase)
ref, hint = reference(track, state, scene.TARGET_SPEED, mppi.horizon, mppi.dt, hint)
config, model = mppi.config, mppi.car
plan_before, last_input = mppi.engine.nominal.copy(), mppi.last_input.copy()

noise = core.sample_noise(np.random.default_rng(0), config.samples, config.horizon, config.sigma)  # stage 1
tries = core.perturb(plan_before, noise)
states, applied = car.rollout(model, state, tries, last_input)  # stage 2
costs = car.total_cost(np, model, states, applied, ref, last_input, car.NO_OBSTACLES, car.NO_MASK)  # stage 3
weights = core.information_weights(costs, config.temperature)  # stage 4
plan_after = core.weighted_update(plan_before, noise, weights, config.smooth_window)  # stage 5

print("tries:", tries.shape, " rollouts:", states.shape, " costs:", costs.shape)
print(f"cost of the best try: {costs.min():.1f}; median cost: {np.median(costs):.1f}")
print(f"tries that count: {core.effective_samples(weights):.1f} of {config.samples}")
print("first input of the new plan [acceleration, steering]:", np.round(plan_after[0], 3))
same = np.allclose(mppi.plan(state, ref, noise=noise).raw_inputs, plan_after)
print("the controller class gives the same plan:", same)

E.cycle_animation(OUT)
display(Image(filename=os.path.join(OUT, "00_one_cycle.png")))
'''

E1_TEXT = """
**Observe.** The last line says `True`: the controller class runs the same five stages.
The image shows this cycle in five moments. A dark pink rollout has a large weight.

## 3. The temperature decides how many tries count

The next cell weighs the 1000 costs of one real cycle with five temperatures.

**Do.** Run the cell. Read the column `effective_samples`.
"""

E1_CODE = '''
figure = E.run_experiment("E1", results, QUICK, WORKERS, OUT)
for row in results["E1_weights"]["rows"]:
    print(row)
display(Image(filename=str(figure)))
'''

E2_TEXT = """
**Observe.** A low temperature keeps one or two tries. Then the plan follows one noisy try, and the inputs shake.
A high temperature keeps hundreds of tries. Then the plan is smooth, but it reacts too little to the path.

## 4. A test with an exact answer

How do you know that the code is right? Use a problem that has an exact answer.
For a linear model, a quadratic cost and no limits, the Riccati recursion gives the best inputs.

With many samples, MPPI goes to the plan that minimizes the cost plus a price on the inputs.
The temperature and the noise set this price. So the exact answer is an LQR with the input price $`R`$.

```math
\\textcolor{#3078db}{U^{*}} = \\arg\\min_{V} \\Big( \\textcolor{#168874}{S(V)} + \\frac{\\textcolor{#c05192}{\\lambda}}{2} \\sum_{t=0}^{T-1} v_t^{\\top} \\textcolor{#bd601c}{\\Sigma}^{-1} v_t \\Big) \\quad\\Rightarrow\\quad \\textcolor{#c05192}{R} = \\frac{\\lambda}{2\\,\\sigma^{2}}
```

```math
% legend
\\begin{aligned}
\\textcolor{#3078db}{U^{*}} &\\quad \\textcolor{#3078db}{\\textbf{target plan}\\text{: where MPPI goes with many samples}}
\\\\ \\textcolor{#168874}{S(V)} &\\quad \\textcolor{#168874}{\\textbf{cost}\\text{: the number of one input sequence}}
\\\\ \\textcolor{#c05192}{\\lambda} &\\quad \\textcolor{#c05192}{\\textbf{temperature}\\text{: a larger value makes inputs expensive}}
\\\\ \\textcolor{#bd601c}{\\Sigma} &\\quad \\textcolor{#bd601c}{\\textbf{noise covariance}\\text{: a wide search makes inputs cheap}}
\\\\ \\textcolor{#c05192}{R} &\\quad \\textcolor{#c05192}{\\textbf{input price}\\text{: the weight in the LQR cost}}
\\end{aligned}
```

The test uses a double integrator and the setting `alpha = 0`, which gives $`\\gamma = \\lambda`$.

**Do.** Run the cell. It repeats the cycle at one state and compares the plan with the LQR inputs.
"""

E2_CODE = '''
figure = E.run_experiment("E2", results, QUICK, WORKERS, OUT)
for row in results["E2_lqr"]["rows"]:
    print(row)
print("slope of log(error) against log(samples):", results["E2_lqr"]["slope_log_error_against_log_samples"])
display(Image(filename=str(figure)))
'''

E3_TEXT = """
**Observe.** The error falls when the number of samples grows. The slope is near -0.5.
This is the Monte Carlo rate: 100 times more samples give an error that is 10 times smaller.

## 5. The car: samples, temperature, noise and smoothing

Now the car drives one lap of the track without obstacles. The cell changes one number at a time.

**Do.** Run the cell. Compare the pink line with the dashed MPC line in the first panel.
"""

E3_CODE = '''
figure = E.run_experiment("E3", results, QUICK, WORKERS, OUT)
print("iterative MPC, cross-track error RMS (m):", results["E3_samples"]["mpc_cte_rmse_m"])
for row in results["E3_samples"]["by_samples"]:
    print({key: row[key] for key in ("samples", "cte_rmse_m", "cte_rmse_std", "steer_change_rms_deg", "reached_share")})
for name, rows in results["E3_samples"]["knobs"].items():
    print(name, [(row["value"], round(row["cte_rmse_m"], 4), round(row["steer_change_rms_deg"], 2)) for row in rows])
display(Image(filename=str(figure)))
'''

E4_TEXT = """
**Observe.** More samples give a smaller tracking error, and then the curve gets flat.
The temperature and the noise each have a middle value that is best.
A longer smoothing window gives a smoother steering input. In the full run, the error grows from a window of 3 steps on.

## 6. MPPI against the iterative MPC

The baseline is an iterative MPC. It makes the car model linear around its last plan.
Then it solves a quadratic program (QP) with the solver OSQP.
Both controllers use the same model, the same horizon and the same cost weights.

**Do.** Run the cell. The third panel repeats the planning at one state and shows the cost of the plan.
"""

E4_CODE = '''
figure = E.run_experiment("E4", results, QUICK, WORKERS, OUT)
keys = ("cte_rmse_m", "cte_max_m", "heading_rmse_deg", "time_s", "steer_change_rms_deg", "driven_cost")
print("iterative MPC:", {key: results["E4_comparison"]["mpc"][key] for key in keys})
print("MPPI (mean): ", {key: results["E4_comparison"]["mppi"][key] for key in keys})
for row in results["E4_comparison"]["gap"]:
    print("state", row["state"], "converged MPC plan cost", row["mpc_cost_converged"],
          [(entry["samples"], entry["cost_after_all"]) for entry in row["mppi"]])
display(Image(filename=str(figure)))
'''

E5_TEXT = """
**Observe.** Both controllers drive the lap. The MPC has the smaller tracking error and the smoother steering.
The plan of MPPI stays more expensive than the converged MPC plan, because each plan is a noisy mean.
More samples close only a part of this gap.

## 7. Obstacles

The MPC needs a convex problem. So a rule must select the side of the obstacle before the solver starts.
MPPI needs no such rule. Its cost uses the true distance to the obstacle circle.
It can also take all obstacles at once, because one more obstacle is one more term in the cost.

**Do.** Run the cell. The lower panels show the free distance between the car and the nearest obstacle.
"""

E5_CODE = '''
figure = E.run_experiment("E5", results, QUICK, WORKERS, OUT)
for name, entry in results["E5_obstacles"]["scenes"].items():
    print(f"{name}: MPC smallest free distance {entry['mpc']['min_clearance_m']:.3f} m; "
          f"MPPI nearest {entry['mppi_nearest']['min_clearance_m']}; MPPI all {entry['mppi_all']['min_clearance_m']}; "
          f"MPPI runs that touch: {entry['mppi_nearest']['runs_that_touch']} and {entry['mppi_all']['runs_that_touch']}; "
          f"share of the MPPI runs at the goal: {entry['mppi_nearest']['reached_share']} and "
          f"{entry['mppi_all']['reached_share']}")
display(Image(filename=str(figure)))
'''

E7_TEXT = """
**Observe.** Read the smallest free distance of each controller, and compare it with the safety margin of 0.15 m.
Both controllers pay the same price for each meter inside the margin.
The MPC has this price on the slack of a corridor bound. MPPI has it as a penalty on the distance to the circle.
In the full run, the MPC stays out of the margin, and some MPPI runs go into it.
Read `reached_share` too: a value below 1 means that one run did not reach the goal.

## 8. A start with the wrong heading

The car starts on the path, but it looks 90, 135 or 180 degrees away from the path direction.
The MPC model is a linear copy of the car near the last plan. A large turn is far from that copy.
MPPI drives the true model. So it can find a plan that no small change of the last plan gives.

**Do.** Run the cell. The red dots mark the points where the car drives backward.
"""

E7_CODE = '''
figure = E.run_experiment("E7", results, QUICK, WORKERS, OUT)
for entry in results["E7_wrong_heading"]["angles"]:
    print(entry["start_heading_deg"], "deg: MPC", entry["mpc"], "\\n     MPPI", entry["mppi"])
display(Image(filename=str(figure)))
'''

E6_TEXT = """
**Observe.** MPPI drives backward first, and its largest error is smaller than the error of the MPC.
The cost has no term against backward driving. So MPPI uses it, and the MPC makes a forward loop.
Read `reached_share` and the list `runs`. A share below 1 means that one run did not reach the goal.
In such a run the car stands still in many cycles, and `effective_samples` is near 1.
All tries are expensive there. Then one try gets all the weight, and each cycle starts a new maneuver.

## 9. The time of one cycle, and what an accelerator changes

The rollouts of one cycle do not depend on each other. So one array operation can run all of them.
The JAX engine writes the rollout for one sample. `jax.vmap` runs it for all samples, and `jax.jit` compiles the cycle.
JAX selects the device by itself: a TPU, a GPU or the CPU.

| Part of this notebook | Where it runs | Does a GPU or a TPU help? |
|---|---|---|
| JAX engine: the rollouts and the cost of one cycle | The device that JAX selects | Yes, for a large number of samples |
| NumPy engine, sections 3 to 8 | CPU | No |
| Iterative MPC: CVXPY and OSQP | CPU | No |
| The closed loop: one cycle after the other | CPU | No. Each cycle needs the state from the cycle before. |
| Figures and animations | CPU | No |

A device call has a fixed cost. For a small number of samples, this fixed cost is most of the cycle time.
The first call of the JAX engine also compiles the cycle. The table below shows this time as `first_call_ms`.
JAX computes with 32-bit numbers by default, and the NumPy engine computes with 64-bit numbers.

**Do.** Run the cell. It measures one cycle for each number of samples, in this process only.
"""

E6_CODE = '''
figure = E.run_experiment("E6", results, QUICK, WORKERS, OUT)
timing = results["E6_timing"]
for name, rows in timing["engines"].items():
    print(name)
    for row in rows:
        print("   ", row)
print("iterative MPC, median time of one cycle (ms):", timing["mpc_cycle_ms_median"])
for lap in timing.get("jax_laps", ()):
    print("lap with the JAX engine:", lap)
print("largest input difference between the JAX plan and the NumPy plan, same noise:",
      timing.get("jax_against_numpy_largest_input_difference"))
display(Image(filename=str(figure)))
'''

DRIVE_TEXT = """
**Observe.** Find the number of samples where the JAX line goes below the NumPy line on your device.
Compare each line with the control cycle of 200 ms. A cycle that needs more time is too slow for this car.

## 10. Watch it drive

The animation shows what the controller sees in each cycle, as the animations of `python_simple_mppi` do.
The car is in the middle. The fan shows the sampled rollouts, and a dark pink rollout has a large weight.
The green line is the plan of the cycle, and the blue line is the driven path.

**Do.** Run the cell. Watch the fan when the car comes near an obstacle.
"""

DRIVE_CODE = '''
sizes, seconds = E.drive_animation(OUT, QUICK)
results["animations"] = {"files_bytes": sizes, "drive_seconds": seconds}
print("animation:", sizes, "bytes;", seconds, "s of driving")
display(Image(filename=os.path.join(OUT, "09_drive.gif")))
'''

SUMMARY_TEXT = """
**Observe.** Near an obstacle, the rollouts that go through the safety distance become pale: their weight is near 0.
The plan goes to the side where the dark rollouts are.

## 11. The numbers of this run
"""

SUMMARY_CODE = '''
path = E.save_results(results, OUT, HOST, quick=QUICK, workers=WORKERS, device=DEVICE,
                      wall_seconds=round(time.time() - T_START, 1))
print("\\n".join(E.summary_lines(results)))
print(f"results file: {path}")
print(f"run time of the notebook: {time.time() - T_START:.0f} s")
'''

CLOSING = """
## 12. Teach back and gap check

**Teach back.** Explain each answer to another person without the notebook.

| Question | Answer |
|---|---|
| Why does stage 4 subtract the lowest cost before the exponential? | The best try then has the exponent 0. So the sum is never 0, for costs of each size. |
| The temperature goes to 0. What is the new plan? | The best try alone. The plan then jumps with the noise of one sample. |
| The temperature goes to infinity. What is the new plan? | The plain mean of all tries. This is almost the old plan, so the car does not react. |
| Why does the error against the LQR fall with the square root of the sample number? | The update is a mean of random samples. The error of such a mean has this rate. |
| Why can MPPI use the true obstacle circle? | It only computes the cost of a rollout. It needs no convex problem and no derivative. |
| Which part of the notebook does a GPU or a TPU speed up? | The rollouts and the cost of the JAX engine. The loop, the solver and the figures stay on the CPU. |

**Gap check.**

| Gap | Fact |
|---|---|
| "MPPI finds the best plan" | No. It returns a weighted mean of random tries. Section 6 shows the gap to the converged MPC plan. |
| "MPPI always arrives" | No. When all tries are expensive, one try gets all the weight. Section 8 lists each run. |
| "More samples always help" | The tracking error gets flat (section 5). The time of one cycle grows with the samples (section 9). |
| "The penalty is a limit" | No. A penalty has a price, and the controller can pay it. Only the input limits in the model are hard. |
| "MPPI needs a GPU" | No. The NumPy engine with 1000 samples drives this car on one CPU core. |
| "The result is the same in each run" | Only with the same seed. Another seed gives other noise and another path. |
"""


def to_jupyter(text):
    """The math form of the repository documents -> the math form that a notebook renders."""
    text = re.sub(r"```math\n(.*?)\n```", lambda match: "$$\n" + match.group(1) + "\n$$", text, flags=re.S)
    return re.sub(r"\$`([^`\n]+)`\$", r"$\1$", text)


def cells():
    """The cells in order, as (kind, text). The text of a markdown cell has the form of the repository documents."""
    out = [("markdown", TITLE), ("code", SETTINGS), ("code", INSTALL), ("code", DEVICE), ("markdown", CODE_INTRO)]
    packages = {name: (FUNDAMENTALS / name).read_text() for name in PACKAGES}
    lines = ["from pathlib import Path", "", f"PACKAGES = {json.dumps(packages, indent=4)}", "",
             "for name, text in PACKAGES.items():", f'    path = Path("{SOURCE_FOLDER}") / "fundamentals" / name',
             "    path.parent.mkdir(parents=True, exist_ok=True)", "    path.write_text(text)",
             'print("packages:", ", ".join(str(Path(name).parent) for name in PACKAGES))']
    out.append(("code", "\n".join(lines)))
    for name in MODULES:
        out.append(("code", f"%%writefile {SOURCE_FOLDER}/fundamentals/{name}\n" + (FUNDAMENTALS / name).read_text()))
    out += [
        ("code", IMPORTS), ("markdown", CYCLE), ("code", WEIGHTS_BY_HAND), ("markdown", CYCLE_OBSERVE),
        ("code", CYCLE_BY_HAND), ("markdown", E1_TEXT), ("code", E1_CODE), ("markdown", E2_TEXT), ("code", E2_CODE),
        ("markdown", E3_TEXT), ("code", E3_CODE), ("markdown", E4_TEXT), ("code", E4_CODE), ("markdown", E5_TEXT),
        ("code", E5_CODE), ("markdown", E7_TEXT), ("code", E7_CODE), ("markdown", E6_TEXT), ("code", E6_CODE),
        ("markdown", DRIVE_TEXT), ("code", DRIVE_CODE), ("markdown", SUMMARY_TEXT), ("code", SUMMARY_CODE),
        ("markdown", CLOSING),
    ]
    return [(kind, text.strip("\n") + ("\n" if text.lstrip().startswith("%%writefile") else "")) for kind, text in out]


def build():
    """The notebook as a dict in the nbformat 4 form."""
    notebook_cells = []
    for index, (kind, text) in enumerate(cells()):
        cell = {"cell_type": kind, "metadata": {}, "id": f"cell-{index:02d}",
                "source": (to_jupyter(text) if kind == "markdown" else text).splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            if text.startswith("%%writefile"):
                cell["metadata"] = {"jupyter": {"source_hidden": True}, "_kg_hide-input": True}
        notebook_cells.append(cell)
    return {
        "cells": notebook_cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def text_of(notebook):
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def stale_files(path=NOTEBOOK):
    """The carried files whose text in the notebook differs from the file in the repository. Empty: up to date."""
    if not FilePath(path).exists():
        return ["(no notebook)"]
    carried = {}
    for cell in json.loads(FilePath(path).read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith("%%writefile"):
            first, _, body = source.partition("\n")
            carried[first.split("fundamentals/", 1)[1]] = body
        elif cell["cell_type"] == "code" and source.startswith("from pathlib import Path\n\nPACKAGES = "):
            carried.update(json.loads(source.split("PACKAGES = ", 1)[1].split("\n\nfor name", 1)[0]))
    return [name for name in PACKAGES + MODULES if carried.get(name) != (FUNDAMENTALS / name).read_text()]


def markdown():
    """The text cells in the form of the repository documents, for the linters."""
    return "\n\n".join(text.strip("\n") for kind, text in cells() if kind == "markdown") + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="exit 1 when the notebook differs from a new build")
    parser.add_argument("--markdown", metavar="FILE", help="write the text cells to this file and stop")
    parser.add_argument("--out", default=str(NOTEBOOK), help="path of the notebook")
    args = parser.parse_args()
    if args.markdown:
        FilePath(args.markdown).write_text(markdown())
        print(f"[mppi] text cells: {args.markdown}")
        return
    text = text_of(build())
    if args.check:
        same = FilePath(args.out).exists() and FilePath(args.out).read_text() == text
        print("[mppi] the notebook is up to date" if same else f"[mppi] the notebook is old: {stale_files(args.out)}")
        raise SystemExit(0 if same else 1)
    FilePath(args.out).write_text(text)
    print(f"[mppi] wrote {args.out}: {len(json.loads(text)['cells'])} cells, {len(text) / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
