"""Builds the notebook mppi_path_tracking.ipynb from the files of this lesson.

The notebook is a guided demo: the track, the idea, one cycle by hand, the car driving past obstacles, the
experiments with intervals over seeds, and a comparison with the results file of the lesson. It carries the
lesson code in hidden `%%writefile` cells right after the intro, so it runs on Kaggle, on Colab and on a
cluster node without a clone of this repository. The checks (exact LQR answer, controller parity) sit in an
appendix. Run from the repository root:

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

RUN_TIME_FULL = "three to four minutes (182 to 233 s)"
RUN_TIME_QUICK = "39 to 47 s"
REPO_RESULTS = HERE / "figures" / "mppi_results.json"

TITLE = """
# MPPI: Steer a Car With a Thousand Random Guesses

Picture a small car that has to follow a winding track, slow down for the bends and slip past obstacles that drift
along its lane. A classic model predictive controller (MPC) handles this by solving an optimization problem in every
control cycle: which sequence of accelerations and steering angles is the best one? Model predictive path integral
control (MPPI) takes a lazier and surprisingly robust route. It invents a thousand random input sequences, drives each
one through a model of the car, scores the result, and blends the sequences into a new plan, giving more say to the
ones that scored well.

In this notebook you build that loop from five small functions, watch it steer the car past moving obstacles, and
then race it against an iterative MPC that solves a quadratic program in every cycle. Both controllers get the same
car model, the same five-second horizon and the same cost, so every difference you see comes from the method.

Everything runs on the CPU. The full set of experiments took __FULL_TIME__ in our tests with four worker processes,
the number of cores of a free Kaggle CPU session. Set `QUICK = True` in the first code cell for a short run with
fewer seeds (__QUICK_TIME__ in our tests). If JAX finds a GPU or a TPU, the timing section also shows what an accelerator buys.
"""

SETUP_TEXT = """
## Setting up

The first cell holds the switches you may want to change. The cells after it are hidden on Kaggle: they install
CVXPY and OSQP when they are missing, ask JAX which device it sees, and write the lesson code (thirteen small Python
files) into the folder `lesson_src`, so the notebook needs nothing but itself.
"""

SETTINGS = '''
import os
import sys
import time

QUICK = os.environ.get("MPPI_QUICK", "0") == "1"  # True: fewer samples, seeds and scenes
OUT = os.environ.get("MPPI_OUT", "mppi_out")  # figures, animations and the results file go here
HOST = os.environ.get("MPPI_HOST", "notebook")  # a label for this machine in the results file

T_START = time.time()
# One thread for each process: the experiments start one process for each closed-loop run.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # JAX takes GPU memory only when it needs it
if os.environ.get("MPPI_DEVICE", "auto") == "cpu":  # MPPI_DEVICE=cpu keeps JAX off the accelerator
    os.environ["JAX_PLATFORMS"] = "cpu"
CORES = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
WORKERS = int(os.environ.get("MPPI_WORKERS", max(1, min(16, CORES))))
print(f"quick mode: {QUICK}, {CORES} CPU cores, {WORKERS} worker processes for the experiments")
'''

INSTALL = '''
import importlib.util
import subprocess

NEEDED = {"numpy": "numpy", "scipy": "scipy", "matplotlib": "matplotlib", "PIL": "pillow", "cvxpy": "cvxpy",
          "osqp": "osqp"}
OPTIONAL = {"jax": "jax"}  # the fast engine of the timing section; the lesson runs without it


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
print(f"device for the JAX engine: {DEVICE} ({device_text})")
'''

IMPORTS = '''
sys.path.insert(0, os.path.abspath("lesson_src"))
os.environ["PYTHONPATH"] = os.path.abspath("lesson_src") + os.pathsep + os.environ.get("PYTHONPATH", "")

import base64
import json

import numpy as np
from IPython.display import HTML, Image, display
from scipy import stats

from fundamentals.iterative_mpc import scene
from fundamentals.iterative_mpc.model import step
from fundamentals.iterative_mpc.path import reference
from fundamentals.mppi import car, core, viz
from fundamentals.mppi import experiments as E
from fundamentals.mppi.controller import CAR_CONFIG, CarMppi

os.makedirs(OUT, exist_ok=True)
results = {}


def show_gif(path):
    """Shows an animated GIF below the cell as an inline HTML image, which every notebook viewer plays."""
    with open(path, "rb") as handle:
        data = base64.b64encode(handle.read()).decode()
    display(HTML(f'<img src="data:image/gif;base64,{data}">'))


def interval95(mean, std_over_seeds, seeds):
    """95 % t-interval of a mean over seeds. `std_over_seeds` is the plain standard deviation (ddof 0)."""
    if seeds < 2:
        return float("nan"), float("nan")
    half = stats.t.ppf(0.975, seeds - 1) * std_over_seeds / np.sqrt(seeds - 1)
    return mean - half, mean + half
'''

TRACK_TEXT = """
## The car and the track

The car is a kinematic bicycle: a position, a speed and a heading, driven by an acceleration and a steering angle.
Both inputs have hard limits, and so has their rate of change, so the controller cannot simply jerk the wheel.
The track is a spline through ten waypoints, and three round obstacles creep along it. The next cell draws the scene
and prints the numbers the controller works with.
"""

TRACK_CODE = '''
plt = viz._pyplot()
track, problem = E.make_track(), car.CarProblem()
obstacles_now = scene.obstacle_states(scene.OBSTACLES, track, 0.0)
fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=110)
viz.draw_track(ax, track, problem.track_inner)
viz.draw_obstacles(ax, obstacles_now, clearance=problem.clearance)
for x, y, radius, vx, vy in obstacles_now:
    ax.annotate("", xy=(x + 6 * vx, y + 6 * vy), xytext=(x, y), arrowprops={"arrowstyle": "->", "color": "#d64545"})
viz.draw_car(ax, scene.START)
ax.plot(*track.xy[:, -1], "*", color="k", markersize=12, label="goal")
ax.set_title("The track, the lane edges, the obstacles at t = 0 (arrows: 6 s of their motion) and the car", fontsize=9)
ax.legend(fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(f"{OUT}/track.png")
plt.close(fig)
display(Image(f"{OUT}/track.png"))
print(f"track length {track.length:.1f} m, target speed {scene.TARGET_SPEED} m/s, {len(scene.OBSTACLES)} obstacles")
print(f"limits: acceleration {problem.max_acc} m/s^2, steering {np.degrees(problem.max_steer):.1f} deg, "
      f"steering rate {np.degrees(problem.max_d_steer):.1f} deg/s")
print(f"plan: {CAR_CONFIG.horizon} steps of {problem.dt} s, {CAR_CONFIG.samples} random tries in each cycle")
'''

IDEA_TEXT = """
## The idea in five lines

MPPI keeps one plan, an input $`u_t`$ for each of the next $`T`$ steps, and improves it once per control cycle:

1. Sample $`K`$ noisy copies of the plan, $`v^k_t = u_t + \\epsilon^k_t`$ with Gaussian noise $`\\epsilon^k_t`$.
2. Drive each copy through the car model for $`T`$ steps (a rollout).
3. Give each rollout one cost $`S_k`$: distance to the path, speed error, input size, and a stiff price for every
   meter inside the safety distance of an obstacle or outside the lane.
4. Turn the costs into weights that sum to one, with a temperature $`\\lambda`$:

```math
w_k = \\frac{\\exp\\big(-(S_k - \\rho)/\\lambda\\big)}{\\sum_j \\exp\\big(-(S_j - \\rho)/\\lambda\\big)}, \\qquad \\rho = \\min_j S_j
```

5. Move the plan by the weighted mean of the noise, smoothed along time: $`u_t \\leftarrow u_t + \\mathrm{smooth}\\big(\\sum_k w_k \\epsilon^k_t\\big)`$.

The car receives $`u_0`$, the plan shifts by one step, and the next cycle starts from there. Subtracting the lowest
cost $`\\rho`$ changes nothing mathematically, but it keeps the largest exponential at exactly one, so the sum can
never underflow to zero however large the costs get.

The temperature is the knob that matters most. The next cell feeds five made-up costs through step 4 at three
temperatures and counts how many tries effectively take part, $`1/\\sum_k w_k^2`$.
"""

WEIGHTS_BY_HAND = '''
costs = np.array([3.0, 4.0, 5.0, 9.0, 30.0])
print("costs:", costs)
for temperature in (0.1, 2.0, 1000.0):
    weights = core.information_weights(costs, temperature)
    print(f"temperature {temperature:6.1f}: weights {np.round(weights, 3)}, tries that count: "
          f"{core.effective_samples(weights):.2f}")
'''

CYCLE_TEXT = """
A cold temperature hands all the weight to the single best try, so the plan would jump around with the noise of one
sample. A hot temperature averages everything equally and the plan barely moves. Somewhere in between, a few dozen
good tries pull the plan together.

Now the real thing. The next cell lets the controller drive the car for 16 cycles so that it is moving and has a
plan, then runs one full cycle by hand, one line per step, with 1000 tries over 25 steps. The picture and the short
animation below it show that cycle in five moments: the old plan, a sample of the rollouts, their weights (dark pink
means heavy), the new plan, and the step the car takes.
"""

CYCLE_BY_HAND = '''
mppi = CarMppi(seed=0)  # 1000 samples, 25 steps of 0.2 s
state, hint = np.array(scene.START, dtype=float), None
for _ in range(16):  # drive 16 cycles first: then the car moves and the controller has a plan
    ref, hint = reference(track, state, scene.TARGET_SPEED, mppi.horizon, mppi.dt, hint)
    state = step(state, mppi.plan(state, ref).inputs[0], mppi.dt, mppi.car.wheelbase)
ref, hint = reference(track, state, scene.TARGET_SPEED, mppi.horizon, mppi.dt, hint)
config, model = mppi.config, mppi.car
plan_before, last_input = mppi.engine.nominal.copy(), mppi.last_input.copy()

noise = core.sample_noise(np.random.default_rng(0), config.samples, config.horizon, config.sigma)  # 1. sample
tries = core.perturb(plan_before, noise)
states, applied = car.rollout(model, state, tries, last_input)  # 2. roll out
costs = car.total_cost(np, model, states, applied, ref, last_input, car.NO_OBSTACLES, car.NO_MASK)  # 3. cost
weights = core.information_weights(costs, config.temperature)  # 4. weights
plan_after = core.weighted_update(plan_before, noise, weights, config.smooth_window)  # 5. update

print("tries:", tries.shape, " rollouts:", states.shape, " costs:", costs.shape)
print(f"cost of the best try: {costs.min():.1f}, median cost: {np.median(costs):.1f}")
print(f"tries that count: {core.effective_samples(weights):.1f} of {config.samples}")
print("first input of the new plan [acceleration m/s^2, steering rad]:", np.round(plan_after[0], 3))

E.cycle_animation(OUT)
display(Image(filename=os.path.join(OUT, "00_one_cycle.png")))
show_gif(os.path.join(OUT, "08_one_cycle.gif"))
'''

DRIVE_TEXT = """
Only a small fraction of the thousand tries carries real weight, and their blend already points the car along the
path.

## Watch it drive

Here is the controller in action for a stretch of the track with the moving obstacles. The car sits in the middle of
each frame. The fan shows a sample of the rollouts of that cycle, shaded by weight, the green line is the plan it
settles on, and the blue line is the path driven so far. On the right, a small map shows where the car is on the
whole track, and two bars show the steering angle and the acceleration. Keep an eye on the fan when an obstacle comes
close.
"""

DRIVE_CODE = '''
sizes, seconds = E.drive_animation(OUT, QUICK)
results["animations"] = {"files_bytes": sizes, "drive_seconds": seconds}
print(f"{seconds:.0f} s of driving, animation of {sizes['09_drive.gif'] / 1e3:.0f} kB")
show_gif(os.path.join(OUT, "09_drive.gif"))
'''

E1_TEXT = """
Rollouts that would cut through the safety ring of an obstacle turn pale: their cost is huge, so their weight is
practically zero, and the plan swings to the side where the dark rollouts are. Nobody told the controller which side
to pass on; the weights decided.

## How hot should it be?

The animation used a temperature of 10. The next cell takes the thousand costs of one real cycle and weighs them at
five temperatures, to show how many tries take part in each case.
"""

E1_CODE = '''
figure = E.run_experiment("E1", results, QUICK, WORKERS, OUT)
for row in results["E1_weights"]["rows"]:
    print(f"temperature {row['temperature']:>7g}: tries that count {row['effective_samples']:7.1f}")
display(Image(filename=str(figure)))
'''

E3_TEXT = """
At the lowest temperature one or two tries carry the whole update, and at the highest almost all of them do. Both
ends are bad for driving: the first makes the steering nervous, the second makes the plan sluggish.

## Samples, temperature, noise and smoothing on a full lap

Now the car drives a full lap without obstacles, once for each setting and several seeds per setting, and we measure
how far it strays from the path (the cross-track error, RMS over the lap). The first panel varies the number of
samples and shows the iterative MPC as a dashed line for reference; the other panels change one knob at a time.
"""

E3_CODE = '''
figure = E.run_experiment("E3", results, QUICK, WORKERS, OUT)
e3 = results["E3_samples"]
print(f"iterative MPC: cross-track error RMS {e3['mpc_cte_rmse_m']:.3f} m")
print(f"MPPI over {e3['seeds']} seeds, mean and 95 % interval of the cross-track error RMS:")
for row in e3["by_samples"]:
    low, high = interval95(row["cte_rmse_m"], row["cte_rmse_std"], row["seeds"])
    print(f"  {row['samples']:>6d} samples: {row['cte_rmse_m']:.3f} m  [{low:.3f}, {high:.3f}]   "
          f"steering change {row['steer_change_rms_deg']:.2f} deg per cycle, laps finished {row['reached_share']:.0%}")
for name, rows in e3["knobs"].items():
    print(f"{name}: " + ", ".join(f"{row['value']} -> {row['cte_rmse_m']:.3f} m" for row in rows))
display(Image(filename=str(figure)))
'''

E4_TEXT = """
More samples help at first. In the full run, which goes up to ten thousand samples, the curve flattens beyond a
few thousand tries: the lap barely improves while each cycle gets more expensive. The temperature and the noise each have a sweet spot in the middle, and a longer
smoothing window buys smoother steering at some cost in accuracy.

## MPPI against the iterative MPC

The baseline linearizes the car around its last plan and solves one quadratic program with OSQP in every cycle.
It is the controller of the previous lesson, with the same model, horizon and
weights as MPPI. The cell drives one lap with each, several seeds for MPPI, and then compares the quality of a single
plan: from a few fixed states it lets MPPI improve its plan for many rounds and prices the result with the true cost,
next to the converged MPC plan.
"""

E4_CODE = '''
figure = E.run_experiment("E4", results, QUICK, WORKERS, OUT)
e4 = results["E4_comparison"]
mpc, mppi_mean = e4["mpc"], e4["mppi"]
low, high = interval95(mppi_mean["cte_rmse_m"], mppi_mean["cte_rmse_std"], mppi_mean["seeds"])
print(f"iterative MPC:  cross-track error RMS {mpc['cte_rmse_m']:.3f} m, largest {mpc['cte_max_m']:.2f} m, "
      f"steering change {mpc['steer_change_rms_deg']:.2f} deg per cycle, lap time {mpc['time_s']:.1f} s")
print(f"MPPI, {mppi_mean['seeds']} seeds: cross-track error RMS {mppi_mean['cte_rmse_m']:.3f} m "
      f"[95 % interval {low:.3f}, {high:.3f}], largest {mppi_mean['cte_max_m']:.2f} m, "
      f"steering change {mppi_mean['steer_change_rms_deg']:.2f} deg per cycle, lap time {mppi_mean['time_s']:.1f} s")
for row in e4["gap"]:
    print(f"plan from state {np.round(row['state'], 2)}: converged MPC cost {row['mpc_cost_converged']:.1f}; MPPI after "
          f"{row['mppi'][0]['rounds']} rounds: " + ", ".join(f"{entry['samples']} samples -> {entry['cost_after_all']:.1f}"
                                                              for entry in row["mppi"]))
display(Image(filename=str(figure)))
'''

E5_TEXT = """
On a clean lap the MPC wins: it tracks the path more tightly and steers more smoothly, because each of its plans is
a real optimum, while each MPPI plan is a noisy average. In the lesson's full run even ten thousand samples left
MPPI's plan noticeably more expensive than the converged MPC plan from the same state. That is the honest price of the sampling approach.

## Obstacles

Where MPPI earns its keep is in messy costs. The MPC needs a convex problem, so before the solver starts a rule must
decide on which side of an obstacle the car will pass and turn that into a corridor. MPPI simply prices the true
distance to each obstacle circle inside its cost, and it can take all obstacles into account at once, because one more
obstacle is just one more term. The cell runs several scenes; the lower panels show the free distance between the car and
the nearest obstacle over time, with the safety margin of 0.15 m as a line.
"""

E5_CODE = '''
figure = E.run_experiment("E5", results, QUICK, WORKERS, OUT)
for name, entry in results["E5_obstacles"]["scenes"].items():
    near, every = entry["mppi_nearest"], entry["mppi_all"]
    print(f"{name}: smallest free distance MPC {entry['mpc']['min_clearance_m']:.3f} m; "
          f"MPPI (nearest obstacle) {near['min_clearance_m']['min']:.3f} to {near['min_clearance_m']['max']:.3f} m; "
          f"MPPI (all obstacles) {every['min_clearance_m']['min']:.3f} to {every['min_clearance_m']['max']:.3f} m; "
          f"runs that touch an obstacle: {near['runs_that_touch']} and {every['runs_that_touch']}; "
          f"runs at the goal: {near['reached_share']:.0%} and {every['reached_share']:.0%}")
display(Image(filename=str(figure)))
'''

E7_TEXT = """
Both controllers pay the same price per meter inside the safety margin: the MPC on the slack of its corridor bound,
MPPI as a penalty in its cost. A penalty is a price, not a wall, so a controller may pay it when everything else is
more expensive. In the lesson's reference run the MPC stayed out of the margin while several MPPI runs dipped a few
centimeters into it, so the number of runs that actually touch an obstacle is the line to read first. A share of
runs at the goal below 100 % means that a run stopped in front of an obstacle instead of passing it.

## A start facing the wrong way

The last driving test is nasty for a linearized controller: the car starts on the path but turned by 90, 135 or 180
degrees. The MPC's model is a linear copy of the car around its last plan, and a U-turn is far from that copy. MPPI
drives the true nonlinear model, so it can discover a maneuver that no small change of the last plan would give.
Red dots mark the moments where a car drives backward.
"""

E7_CODE = '''
figure = E.run_experiment("E7", results, QUICK, WORKERS, OUT)
for entry in results["E7_wrong_heading"]["angles"]:
    mppi_runs = entry["mppi"]
    print(f"start turned by {entry['start_heading_deg']} deg: largest cross-track error MPC {entry['mpc']['cte_max_m']:.2f} m, "
          f"MPPI {mppi_runs['cte_max_m']['mean']:.2f} m on average; MPPI runs at the goal {mppi_runs['reached_share']:.0%}")
display(Image(filename=str(figure)))
'''

E6_TEXT = """
MPPI happily backs up first, because nothing in the cost forbids reversing, while the MPC swings through a wide
forward loop. If a share falls below 100 %, one MPPI run got stuck: when every try is expensive, a single try takes all
the weight and each cycle starts a new maneuver.

## How long does a cycle take, and what does an accelerator change?

The thousand rollouts of a cycle do not depend on each other, so one array operation can run them all. The JAX engine
writes the rollout for a single sample, `jax.vmap` runs it for all samples, and `jax.jit` compiles the whole cycle for
whatever device JAX found: a TPU, a GPU or the CPU. The closed loop, the MPC solver and the drawings stay on the CPU,
because each cycle needs the state of the one before. The cell times one cycle for growing sample counts in this
process only; the first JAX call also pays for compilation (`first_call_ms`). JAX computes in 32-bit floats here and
NumPy in 64-bit, so their plans differ in the last digits.
"""

E6_CODE = '''
figure = E.run_experiment("E6", results, QUICK, WORKERS, OUT)
timing = results["E6_timing"]
for name, rows in timing["engines"].items():
    print(f"{name}: " + ", ".join(f"{row['samples']} samples -> {row['cycle_ms_median']:.2f} ms" for row in rows))
print(f"iterative MPC: {timing['mpc_cycle_ms_median']:.2f} ms per cycle")
for lap in timing.get("jax_laps", ()):
    print(f"a full lap with the JAX engine and {lap['samples']} samples: cross-track RMS {lap['cte_rmse_m']:.3f} m, "
          f"{lap['solve_ms_median']:.2f} ms per cycle")
display(Image(filename=str(figure)))
'''

COMPARE_TEXT = """
Compare each line with the control period of 200 ms: a cycle that takes longer is too slow for this car. On a CPU the
NumPy engine with 1000 samples is comfortably fast; the JAX lines show where an accelerator starts to pay off.

## This run next to the repository

The lesson's reference run (five seeds per setting, full mode) is stored with the lesson code. The cell puts its
headline numbers next to the numbers of this run.
"""

COMPARE_CODE = '''
REFERENCE = json.loads(r"""__REFERENCE__""")
rows = [("MPPI cross-track RMS, 1000 samples (m)", e4["mppi"]["cte_rmse_m"], REFERENCE["mppi_cte_rmse_m"]),
        ("iterative MPC cross-track RMS (m)", e4["mpc"]["cte_rmse_m"], REFERENCE["mpc_cte_rmse_m"]),
        ("MPPI steering change per cycle (deg)", e4["mppi"]["steer_change_rms_deg"], REFERENCE["mppi_steer_deg"]),
        ("iterative MPC steering change per cycle (deg)", e4["mpc"]["steer_change_rms_deg"], REFERENCE["mpc_steer_deg"])]
print(f"{'':48s} {'this run':>9s} {'repository':>11s}")
for label, ours, theirs in rows:
    print(f"{label:48s} {ours:9.3f} {theirs:11.3f}")
low, high = interval95(e4["mppi"]["cte_rmse_m"], e4["mppi"]["cte_rmse_std"], e4["mppi"]["seeds"])
inside = low <= REFERENCE["mppi_cte_rmse_m"] <= high
print(f"the repository's MPPI tracking error lies {'inside' if inside else 'outside'} the 95 % interval of this run "
      f"[{low:.3f}, {high:.3f}] m ({e4['mppi']['seeds']} seeds here, {REFERENCE['mppi_seeds']} in the repository)")
'''

CLOSING = """
The MPC lap has no randomness, so its numbers move only a little with the CPU and the library versions. The MPPI
numbers also move with the random seeds, which is why they come with an interval.

## What to take away

MPPI is not an optimizer in the usual sense. It returns a weighted mean of random tries, and on a smooth, convex
tracking problem a real solver beats it on accuracy and smoothness, as the lap comparison showed. Its strengths lie
elsewhere: it needs no derivative and no convex form, it can price the true distance to every obstacle, it handles a
start that requires a large maneuver, and its work is a batch of independent rollouts that maps directly onto an
accelerator. Use the iterative MPC when the problem has a clean convex form and you need smooth, repeatable inputs;
reach for MPPI when the cost or the model refuses to be convex, or when the plan must change by a large step.
"""

APPENDIX_TEXT = """
## Appendix: checks

Three checks back up the story above. First, the controller class must run the same five steps as the hand-written
cycle. Second, MPPI must converge to a known answer where one exists: for a linear model with quadratic cost and no
limits, many samples drive MPPI to the LQR solution with an input price $`R = \\lambda / (2\\sigma^2)`$ set by the
temperature and the noise, and the error must shrink like one over the square root of the sample count (a slope near
-0.5 on log-log axes). Third, the cell writes all numbers of this run to `mppi_out/mppi_results.json` and prints the
headline lines.
"""

APPENDIX_CODE = '''
same = np.allclose(mppi.plan(state, ref, noise=noise).raw_inputs, plan_after)
print("the controller class gives the plan of the hand-written cycle:", same)
assert same

figure = E.run_experiment("E2", results, QUICK, WORKERS, OUT)
for row in results["E2_lqr"]["rows"]:
    print(f"{row['samples']:>7d} samples: input error against the LQR {row['error_median']:.4f} (median over the seeds)")
slope = results["E2_lqr"]["slope_log_error_against_log_samples"]
print(f"slope of log(error) against log(samples): {slope:.2f} (Monte Carlo rate: -0.5)")
display(Image(filename=str(figure)))
'''

SAVE_CODE = '''
path = E.save_results(results, OUT, HOST, quick=QUICK, workers=WORKERS, device=DEVICE,
                      wall_seconds=round(time.time() - T_START, 1))
print("\\n".join(E.summary_lines(results)))
print(f"results file: {path}")
print(f"run time of the notebook: {time.time() - T_START:.0f} s")
'''

SOURCES = """
## Sources and licenses

- The algorithm: Williams et al., "Information Theoretic Model Predictive Control:
  Theory and Applications to Autonomous Driving", arXiv
  1707.02342, Algorithms 1 and 2.
- The way of drawing it (fan of rollouts, plan, gauges) follows `MizuhoAOKI/python_simple_mppi` (MIT), commit
  `ee3e3bf`. The notebook holds no code of that repository.
- The track, the three obstacles and the iterative MPC baseline follow `mcarfagno/mpc_python`; the code here is our
  own rewrite.
- The code of this notebook is our own and carries the Apache-2.0 license.
"""

def reference_numbers():
    """The headline numbers of the lesson's results file that the notebook compares with."""
    results = json.loads(REPO_RESULTS.read_text())
    e4 = results["E4_comparison"]
    return json.dumps({"mppi_cte_rmse_m": e4["mppi"]["cte_rmse_m"], "mpc_cte_rmse_m": e4["mpc"]["cte_rmse_m"],
                       "mppi_steer_deg": e4["mppi"]["steer_change_rms_deg"],
                       "mpc_steer_deg": e4["mpc"]["steer_change_rms_deg"], "mppi_seeds": e4["mppi_seeds"]},
                      separators=(",", ":"))


def to_jupyter(text):
    """The math form of the repository documents -> the math form that a notebook renders."""
    text = re.sub(r"```math\n(.*?)\n```", lambda match: "$$\n" + match.group(1) + "\n$$", text, flags=re.S)
    return re.sub(r"\$`([^`\n]+)`\$", r"$\1$", text)


def cells():
    """The cells in order, as (kind, text). kind: "markdown", "code", or "code:all" / "code:input" for a code cell
    whose input (and output) the Kaggle viewer hides. The text of a markdown cell has the form of the repository
    documents."""
    out = [("markdown", TITLE.replace("__FULL_TIME__", RUN_TIME_FULL).replace("__QUICK_TIME__", RUN_TIME_QUICK)),
           ("markdown", SETUP_TEXT), ("code", SETTINGS), ("code:all", INSTALL), ("code:input", DEVICE)]
    packages = {name: (FUNDAMENTALS / name).read_text() for name in PACKAGES}
    lines = ["from pathlib import Path", "", f"PACKAGES = {json.dumps(packages, indent=4)}", "",
             "for name, text in PACKAGES.items():", f'    path = Path("{SOURCE_FOLDER}") / "fundamentals" / name',
             "    path.parent.mkdir(parents=True, exist_ok=True)", "    path.write_text(text)",
             'print("packages:", ", ".join(str(Path(name).parent) for name in PACKAGES))']
    out.append(("code:all", "\n".join(lines)))
    for name in MODULES:
        out.append(("code:all", f"%%writefile {SOURCE_FOLDER}/fundamentals/{name}\n" + (FUNDAMENTALS / name).read_text()))
    out += [
        ("code:all", IMPORTS), ("markdown", TRACK_TEXT), ("code", TRACK_CODE), ("markdown", IDEA_TEXT),
        ("code", WEIGHTS_BY_HAND), ("markdown", CYCLE_TEXT), ("code", CYCLE_BY_HAND), ("markdown", DRIVE_TEXT),
        ("code", DRIVE_CODE), ("markdown", E1_TEXT), ("code", E1_CODE), ("markdown", E3_TEXT), ("code", E3_CODE),
        ("markdown", E4_TEXT), ("code", E4_CODE), ("markdown", E5_TEXT), ("code", E5_CODE), ("markdown", E7_TEXT),
        ("code", E7_CODE), ("markdown", E6_TEXT), ("code", E6_CODE), ("markdown", COMPARE_TEXT),
        ("code", COMPARE_CODE.replace("__REFERENCE__", reference_numbers())), ("markdown", CLOSING),
        ("markdown", APPENDIX_TEXT), ("code", APPENDIX_CODE), ("code", SAVE_CODE), ("markdown", SOURCES),
    ]
    return [(kind, text.strip("\n") + ("\n" if text.lstrip().startswith("%%writefile") else "")) for kind, text in out]


HIDE = {"all": {"_kg_hide-input": True, "_kg_hide-output": True,
                "jupyter": {"source_hidden": True, "outputs_hidden": True}},
        "input": {"_kg_hide-input": True, "jupyter": {"source_hidden": True}}}


def build():
    """The notebook as a dict in the nbformat 4 form."""
    notebook_cells = []
    for index, (kind, text) in enumerate(cells()):
        kind, _, hide = kind.partition(":")
        cell = {"cell_type": kind, "metadata": {}, "id": f"cell-{index:02d}",
                "source": (to_jupyter(text) if kind == "markdown" else text).splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            if hide:
                cell["metadata"] = json.loads(json.dumps(HIDE[hide]))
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
