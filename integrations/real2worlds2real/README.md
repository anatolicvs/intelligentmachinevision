# Lesson: Real2Worlds2Real in Small (`integrations/real2worlds2real/`)

Paper: Gu et al., "Real2Worlds2Real: Scaling Self-Improving Agentic Real2Sim2Real for Robot Manipulation", arXiv 2611.31098 v2, <https://arxiv.org/abs/2611.31098>.
Upstream code: [`third_party/real2worlds2real`](https://github.com/real2worlds2real/real2worlds2real/tree/789c25a7978f16bcf15826f52f3e142a93f0dabb), commit `789c25a`, MIT license.
Section and table numbers in this lesson are those of the paper.

## Overview

### One-page summary

A policy that trains in a simulation works on the real robot only if the simulation is right.
The paper lets a coding agent build that simulation from a video of the real scene.
The agent builds a copy of the scene (the twin) and many variations of it (the cousins).
It tunes the physics of the twin until simulated motion repeats recorded motion.
It develops the policy in these worlds. A person tests the policy on the real robot.

This lesson does each of these steps for one small task on a CPU.
The task: shove a puck over a table so that it stops at a target distance.
You do not know the friction of the table. A wrong friction in the twin gives a wrong shove.

Analogy (ours): you learn to putt on a practice green before a tournament.
You roll one ball on the real green and watch how far it goes.
You set the speed of the practice green to match.
You also practice on faster and slower greens, because the next course will differ.

The lesson has seven tasks. Each task is one file with tests.

| Task | Idea | File | Paper |
|---|---|---|---|
| 1. The gap | A twin with default physics does not repeat the real motion. | [`worlds.py`](worlds.py) | Section 3.2.4 |
| 2. Closed form | A tracked motion gives a physical parameter with one formula. | [`calibration.py`](calibration.py) | Table 3, row "2D tracking + analytic" |
| 3. Twin loop | Simulate, compare, refine. Verify the value that the simulator uses. | [`calibration.py`](calibration.py) | Section 3.2.4 |
| 4. Transfer | Plan the shove in the twin. Do it in the real world. | [`shove.py`](shove.py) | Section 3.3, Table 1(a) |
| 5. Cousins | Share a fixed number of demonstrations between many worlds. | [`cousins.py`](cousins.py), [`shove.py`](shove.py) | Section 3.2.2, Fig. 4(b) |
| 6. World quality | A measure that punishes missed and invented objects. | [`world_quality.py`](world_quality.py) | Appendix D.1, Table 2 |
| 7. Upstream on a CPU | The parts of the release that need no GPU. | [`upstream_check.py`](upstream_check.py) | Code release |

Measured on 2026-12-08 on one CPU machine.
The source of each number is [`results/lesson.json`](results/lesson.json) or [`results/upstream.json`](results/upstream.json).
The "real world" of this lesson is a second MuJoCo simulation with hidden parameters.

| Question | Answer |
|---|---|
| Friction error of the twin with the simulator default, 10 slide worlds (median) | 220.9 % |
| The same with the closed form and with the twin loop | 1.52 % and 1.36 % |
| Length error of a pendulum: point-mass formula against twin loop (median) | 5.35 % against 0.08 % |
| Friction estimates outside the bounds that an incline gives: default, prior, twin loop | 100 %, 50 %, 0 % |
| Shoves that stop within 2 cm of the target, 50 shoves: default twin, prior twin, calibrated twin | 0 %, 30 %, 98 % |
| Success in 100 unseen worlds, 1,000 demonstrations from 1, 3, 10, 1,000 worlds | 11.0 %, 68.3 %, 99.2 %, 99.8 % |
| Upstream slide estimator on our tracks, 10 worlds (median friction error) | 0.68 % (ours: 0.81 %) |
| Upstream CMA-ES search with our twin as the simulator (median friction error) | 0.84 % with 429 rollouts (ours: 0.83 % with 89) |
| Assumed densities in the five released scenes | 650, 850, 900, 1240 and 2450 kg/m^3 |

### Quick reference

| Component | What it does | Code | Paper |
|---|---|---|---|
| Slide world | A puck on a table; gravity turns for an incline | [`worlds.py:25`](worlds.py) `SlideSpec`, [`:57`](worlds.py) `slide_model` | Table 3 motions |
| Pendulum world | A rod with mass and a ball | [`worlds.py:36`](worlds.py) `PendulumSpec`, [`:76`](worlds.py) `pendulum_model` | Table 3 motions |
| Real versions | Fine time step, air drag, hinge damping | [`worlds.py:47`](worlds.py), [`:52`](worlds.py) | Ours |
| Readback | The friction that the solver uses for the contact | [`worlds.py:102`](worlds.py) `effective_friction` | "verifies the effective parameter values", Section 3.2.4 |
| Tracker model | Scale error and Gaussian noise | [`worlds.py:153`](worlds.py) `observe` | Ours |
| Closed forms | Slide, incline, pendulum | [`calibration.py:33`](calibration.py), [`:47`](calibration.py), [`:72`](calibration.py) | Appendix D.2 |
| Search | Nelder-Mead simplex over candidate ranges; one rollout for each call | [`calibration.py:88`](calibration.py) `refine` | "candidate parameter ranges", Section 3.2.4 |
| Twin loop | Apply, verify, roll out, compare with the track | [`calibration.py:125`](calibration.py), [`:143`](calibration.py) | Section 3.2.4 |
| Bounds | A puck that holds and then slides bounds the friction | [`calibration.py:163`](calibration.py), [`:168`](calibration.py) | "Bound Viol.", Table 3 |
| Cousins | New friction and mass, same structure | [`cousins.py:20`](cousins.py), [`:26`](cousins.py) | Section 3.2.2 |
| Task program | Finds the release speed by simulated execution | [`shove.py:26`](shove.py) `solve_speed` | "code-as-policy", Section 3.3 |
| Demonstrations | Runs the program in many worlds | [`shove.py:51`](shove.py) `make_demos` | Section 3.3 |
| Policy | A network with two hidden layers, trained by behavior cloning | [`shove.py:66`](shove.py), [`:90`](shove.py) | Section 3.3 |
| Quality measures | Position, penetration, completeness, F1, stability | [`world_quality.py:22`](world_quality.py) to [`:71`](world_quality.py) | Appendix D.1 |
| Experiments | E1 to E4, JSON and figures | [`experiments.py`](experiments.py) | Ours |
| Upstream check | Seven parts of the release on a CPU | [`upstream_check.py`](upstream_check.py) | Code release |

### Source rule

The upstream repository has the MIT license.
This folder holds no upstream code and no adapted upstream code.
We wrote each function from the text of the paper.
`upstream_check.py` imports the upstream packages from the submodule at run time.

### What runs here

| Part of the upstream work | Here | Evidence or requirement |
|---|---|---|
| Install of the three upstream packages with `uv` | Yes | Section "Quickstart", step 3 |
| `real2sim-harness`, `calibrated-scene-reconstruction`, `astra-station`, `astra-e2e` with `--help` | Yes | Exit status 0 for each, `results/upstream.json` |
| `calibrated-scene-reconstruction schemas`, `astra-e2e schemas`, `astra-e2e catalog` | Yes | 39 and 4 request contracts |
| `real2sim-harness doctor` | Yes, it reports a fault | Exit status 1: no Blender on the machine |
| Skill registry: catalog, search, start-up layers | Yes | 40 skills |
| Slide estimator `fit_slide` on our tracks | Yes | 0.68 % median error |
| Parameter space and CMA-ES search, with our MuJoCo twin as the simulator | Yes | 0.84 % median error |
| Cousin structure contract | Yes | Three cases, `results/upstream.json` |
| Experience ledger: propose, check, promote, recall, stale entry | Yes | Statuses `candidate`, `adopted`, `stale` |
| The five released USDZ scenes: read bodies, mass, friction | Yes | `results/upstream.json`, part `twins` |
| The stability rule of the paper on the released scenes | In part | MuJoCo with convex hulls, three of five scenes |
| Reconstruction of a twin from a video | Reference | It needs Blender 4.5, Isaac Sim 5.1, perception models and a session of the agent model |
| The released scenes in Isaac Sim with PhysX | Reference | It needs Isaac Sim |
| Policy development on a station | Reference | The release has no task directory (upstream `policy_development/README.md`) |
| A table or figure of the paper | Reference | The release has no evaluation code for Tables 1 to 3 |

## Core Architecture

### Data flow

<p align="center">
  <img src="assets/flow_int-real2worlds2real-flow.png" alt="A camera tracks the real world, which has a hidden friction and a hidden length, and gives an observed track with noise. A closed form finds the values with one formula. The twin loop starts from a prior, a default or handbook value, and simulates, compares and refines; it applies the values and reads them back. Both give the calibrated twin. The twin gives cousins with the same structure and new physics, and a task program that searches the shove in simulation and then does the shove in the real world. Cousins and the task program give demonstrations; behavior cloning turns them into a policy, and the success rate of the policy in unseen worlds is the result." width="920">
</p>

*Read from left to right: the closed form and the twin loop both calibrate the twin, the twin feeds the task program and the cousins, and the arrow over the top row is the shove in the real world.*

### Terms

| Term | Meaning |
|---|---|
| Real world | The MuJoCo simulation that plays the recording. It has hidden parameters, a time step of 0.5 ms, air drag and hinge damping. |
| Twin | The MuJoCo model that the lesson calibrates. Its time step is 2 ms for the slide and 4 ms for the pendulum. |
| Track | The positions or angles that the camera gives, at 50 frames each second. |
| Prior | A value that you have before you see motion. For friction it is 0.5, the default of the upstream parameter bank. |
| Simulator default | The friction of a MuJoCo geom when the model sets nothing: 1.0. |
| Closed form | One formula from the track to the parameter. |
| Twin loop | The search that runs the twin, compares its track with the observed track and changes the parameter. |
| Rollout | One run of the twin with one set of parameters. |
| Readback | The value that the solver uses, read from the contact after the write. |
| Cousin | A world with the structure of the twin and with new friction and mass. |
| Task program | A function that finds the release speed for a target by rollouts in one world. |
| Demonstration | One pair: what the policy sees, and the release speed that the task program found. |
| Probe | One test shove with a random speed. The policy sees its speed and its distance. |

### The physics of the three motions

A puck on a level table loses speed at a constant rate. This gives the distance of a shove.

```math
\textcolor{#168874}{d} = \frac{\textcolor{#3078db}{v}^2}{2\,\textcolor{#3078db}{\mu}\,\textcolor{#7d6cc4}{g}}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{d} &\quad \textcolor{#168874}{\textbf{distance}\text{: where the puck stops}}
\\ \textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{release speed}\text{: the action of the task}}
\\ \textcolor{#3078db}{\mu} &\quad \textcolor{#3078db}{\textbf{friction}\text{: the hidden parameter}}
\\ \textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{gravity}\text{: 9.81 meters per second squared}}
\end{aligned}
```

The mass is not in the formula. Friction force and inertia both grow with the mass.
Thus a slide cannot measure the mass. The upstream estimator states the same fact (`physics/video/fit.py:15`).

A puck on a tilted table starts to slide when the tilt is steep enough. Then it gains speed at a constant rate.

```math
\textcolor{#168874}{a} = \textcolor{#7d6cc4}{g}\,\big(\sin\textcolor{#168874}{\alpha} - \textcolor{#3078db}{\mu}\cos\textcolor{#168874}{\alpha}\big)
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{a} &\quad \textcolor{#168874}{\textbf{acceleration}\text{: measured from the track}}
\\ \textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{gravity}\text{: pulls along the table}}
\\ \textcolor{#168874}{\alpha} &\quad \textcolor{#168874}{\textbf{tilt}\text{: the angle of the table}}
\\ \textcolor{#3078db}{\mu} &\quad \textcolor{#3078db}{\textbf{friction}\text{: the hidden parameter}}
\end{aligned}
```

A puck that holds at one tilt and slides at a steeper tilt bounds the friction from two sides.
The paper counts an estimate outside such a bound as a bound violation (Appendix D.2).

```math
\tan\textcolor{#168874}{\alpha_{hold}} \le \textcolor{#3078db}{\mu} \lt \tan\textcolor{#168874}{\alpha_{slide}}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\alpha_{hold}} &\quad \textcolor{#168874}{\textbf{hold tilt}\text{: the puck does not move}}
\\ \textcolor{#3078db}{\mu} &\quad \textcolor{#3078db}{\textbf{friction}\text{: must lie between the bounds}}
\\ \textcolor{#168874}{\alpha_{slide}} &\quad \textcolor{#168874}{\textbf{slide tilt}\text{: the puck moves}}
\end{aligned}
```

The pendulum of the lesson is a rod with mass and a ball. Its period depends on where the mass sits.

```math
\textcolor{#168874}{T} = \textcolor{#7d6cc4}{2\pi}\sqrt{\frac{\textcolor{#7d6cc4}{I}}{\textcolor{#7d6cc4}{M}\,\textcolor{#7d6cc4}{g}\,\textcolor{#3078db}{r}}}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{T} &\quad \textcolor{#168874}{\textbf{period}\text{: time of one full swing}}
\\ \textcolor{#7d6cc4}{2\pi} &\quad \textcolor{#7d6cc4}{\textbf{constant}\text{: one full turn in radians}}
\\ \textcolor{#7d6cc4}{I} &\quad \textcolor{#7d6cc4}{\textbf{inertia}\text{: of rod and ball about the hinge}}
\\ \textcolor{#7d6cc4}{M} &\quad \textcolor{#7d6cc4}{\textbf{mass}\text{: of rod and ball together}}
\\ \textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{gravity}\text{: sets the time scale}}
\\ \textcolor{#3078db}{r} &\quad \textcolor{#3078db}{\textbf{distance}\text{: hinge to the center of mass}}
\end{aligned}
```

The point-mass formula of the paper, `T0 = 2 pi sqrt(L / g)`, is the special case of a ball on a string without mass.
For the rod of the lesson it gives a length that is about 5 % too short (test `test_point_mass_formula_gives_a_short_pendulum`).

### The twin loop

The twin loop searches the parameters that make the twin repeat the track. Its loss is the mean distance between the two tracks.

```math
\textcolor{#bd601c}{J}(\textcolor{#3078db}{\theta}) = \sqrt{\frac{1}{\textcolor{#7d6cc4}{N}}\sum_{k=1}^{\textcolor{#7d6cc4}{N}}\big(\textcolor{#7d6cc4}{x^{sim}_k}(\textcolor{#3078db}{\theta}) - \textcolor{#168874}{x^{obs}_k}\big)^2}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{J} &\quad \textcolor{#bd601c}{\textbf{loss}\text{: track error in meters or radians}}
\\ \textcolor{#3078db}{\theta} &\quad \textcolor{#3078db}{\textbf{parameters}\text{: friction and speed, or length and angle}}
\\ \textcolor{#7d6cc4}{N} &\quad \textcolor{#7d6cc4}{\textbf{frames}\text{: the number of camera frames}}
\\ \textcolor{#7d6cc4}{x^{sim}_k} &\quad \textcolor{#7d6cc4}{\textbf{twin track}\text{: one rollout of the twin}}
\\ \textcolor{#168874}{x^{obs}_k} &\quad \textcolor{#168874}{\textbf{observed track}\text{: what the camera gave}}
\end{aligned}
```

One call of the loss does four steps, as in Section 3.2.4 of the paper:

1. Write the candidate parameters into the twin.
2. Read back the value that the solver uses. Stop with an error if it differs.
3. Roll out the twin from the start state of the recording.
4. Compare the twin track with the observed track.

The search is the Nelder-Mead simplex method inside the candidate ranges.
It needs no gradient, so a simulator can be the loss function.
The upstream release uses CMA-ES for the same job (`physics/replay/optim.py:13`).

### The quality measure

The paper scores a reconstructed scene with a measure that counts each missed and each invented object as zero.

```math
\textcolor{#3078db}{Q} = \frac{\sum_{i}\textcolor{#168874}{q_i}}{\textcolor{#7d6cc4}{N_{GT}} + \textcolor{#7d6cc4}{N_{FP}}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{Q} &\quad \textcolor{#3078db}{\textbf{quality}\text{: between 0 and 1}}
\\ \textcolor{#168874}{q_i} &\quad \textcolor{#168874}{\textbf{object score}\text{: of each matched object}}
\\ \textcolor{#7d6cc4}{N_{GT}} &\quad \textcolor{#7d6cc4}{\textbf{true objects}\text{: matched and missed}}
\\ \textcolor{#7d6cc4}{N_{FP}} &\quad \textcolor{#7d6cc4}{\textbf{invented objects}\text{: not in the real scene}}
\end{aligned}
```

## Prerequisites

| Item | Value |
|---|---|
| Lesson and tests | The pixi environment `pora` of this repository: Python 3.11, MuJoCo 4.0, NumPy, SciPy, Matplotlib, pytest |
| Upstream check | The same environment for six of the seven parts |
| Part `twins` of the upstream check | An environment with `usd-core`. Step 3 of the Quickstart makes it with `uv`. |
| Submodule | `third_party/real2worlds2real` at commit `789c25a` |
| Hardware | One CPU core for the tests. The full experiment uses 8 worker processes. |
| Not needed | A GPU, Blender, Isaac Sim, a model key |

## Quickstart

Run each block in the root folder of the repository.

1. Run the tests (about 15 seconds):

```bash
pixi run --frozen -e pora python -m pytest -q integrations/real2worlds2real
```

2. Run the measurements of the lesson. The full run takes about 6 minutes with 8 workers.

```bash
pixi run --frozen -e pora python -m integrations.real2worlds2real.experiments --quick
pixi run --frozen -e pora python -m integrations.real2worlds2real.experiments --workers 8
```

3. Make the environment for the upstream check. It installs the three upstream packages as the upstream README says.

```bash
git submodule update --init third_party/real2worlds2real
ENV_DIR="${IMV_DATA:-$HOME/imv_data}/real2worlds2real/venv"
UPSTREAM="$PWD/third_party/real2worlds2real"
pixi exec uv venv --python 3.11 "$ENV_DIR"
pixi exec uv pip install --python "$ENV_DIR/bin/python" \
    "$UPSTREAM/real2sim[scene,fitting]" "$UPSTREAM/policy_development" "$UPSTREAM/end_to_end" \
    mujoco matplotlib pytest
```

4. Run the upstream check (about 1 minute):

```bash
ENV_DIR="${IMV_DATA:-$HOME/imv_data}/real2worlds2real/venv"
"$ENV_DIR/bin/python" -m integrations.real2worlds2real.upstream_check
```

### Task 1: see the gap

A twin with default physics is a different world.
The MuJoCo default friction is 1.0. The hidden friction of the first slide world is 0.23.

**Analogy.** You practice putts on a carpet and then play on ice.

**Do.**

```bash
pixi run --frozen -e pora python - <<'EOF'
from integrations.real2worlds2real import worlds
real = worlds.slide_model(worlds.real_slide(0.23))
twin = worlds.slide_model(worlds.SlideSpec(friction=1.0))
print("real", worlds.stop_distance(real, 1.0), "m   default twin", worlds.stop_distance(twin, 1.0), "m")
EOF
```

**Observe.** The real puck goes about 0.22 m. The puck of the default twin goes about 0.05 m.
The left panel of the figure shows the same gap for a release speed of 1.18 m/s.

![Observed slide and swing with the tracks of four twins. Each twin starts with the true start state.](figures/calibration_tracks.png)

**Teach back.** Say why a policy that trained in the default twin will shove far too hard on the real table.

**Gap check.** Does a heavier puck slide a shorter distance? Run `test_mass_does_not_change_the_slide` and explain the result.

### Task 2: one formula from the track

A camera gives the position of the puck in each frame.
A slide curve with two unknowns, release speed and deceleration, fits these positions.
The deceleration divided by gravity is the friction.

**Analogy.** A police officer reads the speed of a car from the length of its brake marks.

**Do.** Read `closed_form_slide`, `closed_form_incline` and `closed_form_pendulum` in [`calibration.py`](calibration.py).
Then run `pixi run --frozen -e pora python -m pytest -q integrations/real2worlds2real -k closed_form`.

**Observe.** The table gives the median error over 10 hidden worlds for each motion (`results/lesson.json`, key `summary`).

| Motion | Simulator default | Prior | Closed form | Twin loop |
|---|---|---|---|---|
| Slide: friction error | 220.9 % | 60.4 % | 1.52 % | 1.36 % |
| Incline: friction error | 161.5 % | 30.8 % | 0.08 % | 0.13 % |
| Pendulum: length error | no default | 7.45 % | 5.35 % | 0.08 % |

The closed form is as good as the twin loop for the slide and for the incline.
It is wrong for the pendulum, because its formula assumes a point mass.

**Teach back.** Say which assumption each of the three formulas makes about the object.

**Gap check.** The track has a scale error of 10 %, because the camera height is wrong.
What happens to the friction, and what happens to the pendulum length?
The answer is in `results/lesson.json`, key `side_checks.scale_error`: the friction grows by 10.0 %, the length does not change.
This is why the paper takes the metric scale from an object of known size (Section 3.2.1).

### Task 3: simulate, compare, refine

The twin loop needs no formula for the motion. It needs a twin with the right structure.
The twin of the pendulum has a rod and a ball, so the loop finds the right length.

**Analogy.** A piano tuner plays a note, hears the beat against the fork and turns the pin a little.

**Do.**

```bash
pixi run --frozen -e pora python - <<'EOF'
import numpy as np
from integrations.real2worlds2real import calibration, worlds
t, angle = worlds.rollout_pendulum(worlds.pendulum_model(worlds.real_pendulum(0.5)), 0.3, 4.0)
seen = worlds.observe(angle, np.radians(0.5), np.random.default_rng(0))
fit = calibration.twin_fit_pendulum(t, seen, length_prior=0.55, length_range=(0.385, 0.715))
print("closed form", calibration.closed_form_pendulum(t, seen)["length"])
print("twin loop  ", fit.values["length"], "after", fit.evaluations, "rollouts")
EOF
```

**Observe.** The closed form prints about 0.473 m. The twin loop prints about 0.500 m.
The right panel of the figure above shows the two twins against the observed swing.
The next figure shows the error of the parameter and the error on a new trial.
A new trial is a motion that the search did not see.
Examples: another release speed, a steeper tilt, a wider swing.

![Median error of the parameter and median error on a new trial, for three motions and four ways to get the parameter.](figures/calibration_errors.png)

| Motion | Error on a new trial: closed form | Twin loop | Rollouts for each world (mean) |
|---|---|---|---|
| Slide: stop distance at 1.0 m/s | 1.56 % | 1.61 % | 80.9 |
| Incline: distance at a tilt 5 degrees steeper | 0.26 % | 0.11 % | 36.3 |
| Pendulum: period at a start angle of 0.8 rad | 2.41 % | 0.37 % | 48.1 |

Two details of the loop matter:

- **Readback.** MuJoCo uses the larger friction of the two geoms of a contact.
  A script that writes 0.2 to the puck only gets a contact friction of 1.0 (`side_checks.readback`).
  `set_and_verify_friction` reads the contact and stops with an error.
- **Bounds.** A twin with too much friction does not slide on the incline. Its track is flat for each such candidate.
  The search has no direction there (test `test_twin_loop_needs_the_bounds_on_an_incline`).
  The bounds from the hold tilt and the slide tilt give the candidate range.
  In the 10 incline worlds, the default violates the bounds in 100 % of the worlds and the prior in 50 %.
  The closed form and the twin loop violate them in 0 %.

**Teach back.** Explain the four steps of one loss call. Say which step catches a parameter that never reached the solver.

**Gap check.** Why does the search for a slide fit two parameters and not only the friction?
Hint: the distance depends on the speed squared divided by the friction.

### Task 4: plan in the twin, do it in the real world

The task program searches the release speed in a twin by rollouts.
Then the same speed moves the real puck. A shove succeeds when the puck stops within 2 cm of the target.

**Analogy.** You plan a putt on the practice green and then make the same stroke on the tournament green.

**Do.** Run `pixi run --frozen -e pora python -m pytest -q integrations/real2worlds2real -k "program or wrong_twin"`.

**Observe.** 10 real worlds, 5 targets from 0.15 m to 0.45 m, 50 shoves for each twin (`results/lesson.json`, key `transfer`).

| Twin friction from | Success | Mean miss |
|---|---|---|
| Simulator default | 0 % | 69.2 cm |
| Prior | 30 % | 20.5 cm |
| Closed form | 100 % | 0.48 cm |
| Twin loop | 98 % | 0.54 cm |

![Miss of each shove in the real world for four twins. The band marks the tolerance of 2 cm.](figures/transfer.png)

The one miss of the twin loop is in the world with its largest friction error, 5.09 %.

**Teach back.** Say why the default twin always shoves too hard and never too soft.

**Gap check.** A friction error of 5 % gives which distance error at a target of 0.45 m? Use the distance formula.

### Task 5: cousins and a fixed number of demonstrations

A new table has a new friction. A policy that saw one table knows one friction.
The policy of this task sees the target and one probe shove. Its output is the release speed.
The demonstrations come from the task program. The number of demonstrations stays at 1,000.
Only the number of worlds that share them changes.

**Analogy.** One thousand practice putts on one green teach you that green. The same putts on thirty greens teach you to read a green.

**Do.** Run `pixi run --frozen -e pora python -m pytest -q integrations/real2worlds2real -k "cousins or more_worlds"`.

**Observe.** Success in 100 unseen worlds, 200 shoves, mean of 3 seeds (`results/lesson.json`, key `cousins.table`).

| Worlds | Demonstrations in each world | Success (lowest to highest seed) | Mean miss |
|---|---|---|---|
| 1 | 1,000 | 11.0 % (8.5 to 14.0) | 11.0 cm |
| 3 | 333 | 68.3 % (47.5 to 83.0) | 2.11 cm |
| 10 | 100 | 99.2 % (98.5 to 100) | 0.31 cm |
| 30 | 33 | 99.2 % (99.0 to 99.5) | 0.29 cm |
| 100 | 10 | 99.8 % (99.5 to 100) | 0.27 cm |
| 300 | 3 | 99.7 % (99.5 to 100) | 0.29 cm |
| 1,000 | 1 | 99.8 % (99.5 to 100) | 0.28 cm |

![Success in unseen worlds against the number of worlds that share 1,000 demonstrations.](figures/cousins_scaling.png)

The curve is flat after 10 worlds, because the cousins of this lesson change one property that matters.
The paper changes object shape, layout and background, and its curve still rises at 1,000 worlds (Fig. 4(b)).

**Teach back.** In one world the probe distance follows from the probe speed. Say why the policy then learns nothing from the probe.

**Gap check.** The mass of each cousin also changes. Why does this not make the task harder?

### Task 6: a measure that does not reward a short list

A reconstruction can leave out the hard objects and score well on the rest.
The measure `Q` of the paper divides by all true objects and all invented objects.

**Analogy.** A student who answers two of five questions without an error does not get full marks.

**Do.** Run `pixi run --frozen -e pora python -m pytest -q integrations/real2worlds2real -k "quality or settle"`.

**Observe.** Three reconstructions of a scene with five objects. The position errors are examples, not measurements (`quality_example`).

| Reconstruction | Mean over the matched objects | `Q` | Object F1 |
|---|---|---|---|
| All five objects, each 2 cm off | 0.670 | 0.670 | 1.00 |
| Two objects, each 2 mm off, three missed | 0.961 | 0.384 | 0.57 |
| All five objects 2 cm off, three invented | 0.670 | 0.419 | 0.77 |

**Teach back.** Say which of the three reconstructions a mean over the matched objects prefers, and why that is wrong.

**Gap check.** `settle_test` uses the stability rule of the paper. What does a floating object do in 1.25 s?

### Task 7: the upstream release on a CPU

The authors made the release for a coding agent with Blender and Isaac Sim.
Seven of its parts run without them. `upstream_check.py` runs each part and writes `results/upstream.json`.

**Analogy.** You cannot fly the aircraft, but you can read the checklists and test the instruments on the ground.

**Do.** Run step 4 of the Quickstart. Then open `results/upstream.json`.

**Observe.**

| Part | Result |
|---|---|
| Commands | The four commands print their help with exit status 0. `doctor` exits with status 1 and reports `"blender": null`. |
| Skills | 40 skills. The start-up layers for a twin are `work-with-task-evidence`, `reconstruct-object`, `generate-editable-object`. |
| Estimator | The upstream `fit_slide` finds the friction of our 10 tracks with a median error of 0.68 %. Ours has 0.81 %. |
| Optimizer | The upstream CMA-ES finds the friction with a median error of 0.84 % and 429 rollouts. Our simplex search has 0.83 % and 89 rollouts. |
| Cousins | New geometry with the same joints passes. The same geometry fails. A door joint that becomes prismatic fails. |
| Ledger | A proposal with two passed checks becomes `adopted`. A recall for another motion returns nothing. An edit of the file makes the entry `stale`. |
| Twins | 13 of 15 bodies have one closed collision mesh. Each such mass is the mesh volume times a round density: 650, 850, 900, 1240 or 2450 kg/m^3. |
| Twins, friction | Seven of eight materials in the reed-diffuser scene have round values. One pair material has 0.1742 static and 0.1451 dynamic. |
| Twins, stability | The 8 bodies of the gear, cup and peg scenes are stable in MuJoCo. The largest shift is 4.1 mm. |

**Teach back.** Say what the ledger protects against when it marks an entry as stale.

**Gap check.** The stability test replaces each collision mesh with its convex hull. Which task of the released scenes can this test not check?

## API/Interface

| Function | Input | Output |
|---|---|---|
| `worlds.slide_model(spec)` | `SlideSpec(friction, tilt, mass, timestep, air_density)` | MuJoCo model |
| `worlds.rollout_slide(model, speed, duration)` | Release speed in m/s, duration in s | Frame times, positions in m |
| `worlds.stop_distance(model, speed)` | Release speed | Distance in m |
| `worlds.effective_friction(model)` | Model | The contact friction that the solver uses |
| `worlds.rollout_pendulum(model, angle0, duration)` | Start angle in rad | Frame times, angles in rad |
| `calibration.closed_form_slide(t, x)` | Track | `friction`, `speed`, `rms` |
| `calibration.closed_form_incline(t, x, tilt)` | Track and tilt | `friction`, `acceleration` |
| `calibration.closed_form_pendulum(t, angle)` | Track | `length`, `period` |
| `calibration.refine(loss, start, ranges)` | Loss function, start values, candidate ranges | `Fit(values, loss, history, evaluations)` |
| `calibration.twin_fit_slide(t, x, tilt, release, friction_range)` | Track | `Fit` with `friction` and `speed` |
| `calibration.twin_fit_pendulum(t, angle, length_prior, length_range)` | Track | `Fit` with `length` and `angle0` |
| `calibration.friction_bounds(hold_tilt, slide_tilt)` | Two tilts in rad | Lower and upper bound |
| `cousins.make_cousins(twin, count, rng)` | Twin spec | List of specs |
| `cousins.check_cousin(parent, child)` | Two specs | `ok`, `failures` |
| `shove.solve_speed(model, distance)` | World and target | Release speed |
| `shove.make_demos(specs, total, rng)` | Worlds, number of demonstrations | Observations `(n, 3)`, actions `(n,)` |
| `shove.fit_policy(observations, actions)` | Demonstrations | `Policy` with `act(observations)` |
| `shove.evaluate(policy, specs, episodes, rng)` | Policy and worlds | Miss of each shove in m |
| `world_quality.completeness_quality(q, n_truth, n_false)` | Object scores and counts | `Q` |
| `world_quality.settle_test(model)` | MuJoCo model with free bodies | Shift, turn and `stable` for each body |

Command options:

| Command | Option | Effect |
|---|---|---|
| `python -m integrations.real2worlds2real.experiments` | `--quick` | A short run; it writes to a temporary folder |
| | `--workers N` | Worker processes for the cousin runs (default 4) |
| | `--figures-only` | Draws the figures again from `results/lesson.json` |
| | `--out DIR` | Another folder for the results and figures |
| `python -m integrations.real2worlds2real.upstream_check` | `--upstream DIR` | Another checkout of the upstream repository |
| | `--cases N` | Slide worlds for the estimator and the optimizer (default 10) |
| | `--out FILE` | Another results file |

## Verification

| Check | Command | Result |
|---|---|---|
| Unit tests | `pixi run --frozen -e pora python -m pytest -q integrations/real2worlds2real` | 27 passed |
| Measurements | `pixi run --frozen -e pora python -m integrations.real2worlds2real.experiments --workers 8` | `results/lesson.json`, 4 figures, 334 s |
| Upstream check | `"$ENV_DIR/bin/python" -m integrations.real2worlds2real.upstream_check` | `results/upstream.json`, 60 s |

Each test checks one statement against its own computation:

| Statement | Test |
|---|---|
| The slide distance follows Coulomb friction within 1 % | `test_slide_distance_follows_coulomb_friction` |
| The puck holds below the friction angle and slides above it | `test_puck_holds_below_the_friction_angle_and_slides_above_it` |
| The pendulum period equals the compound pendulum formula within 0.3 % | `test_pendulum_period_is_that_of_a_rod_with_a_ball_not_of_a_point_mass` |
| A friction on one geom does not reach the contact | `test_friction_on_one_geom_does_not_reach_the_contact` |
| The search finds a known minimum and counts each call | `test_refine_finds_the_minimum_and_counts_each_call` |
| The policy training fits a known function | `test_policy_training_fits_a_known_function` |
| More worlds give a better policy with the same number of demonstrations | `test_more_worlds_generalize_better_with_the_same_number_of_demos` |
| The numbers of this document agree with the results file | `test_results_file_supports_the_statements_of_the_readme` |
| The upstream slide estimator agrees with ours within 2 % | `test_upstream_slide_estimator_agrees_with_ours` |

### Limits of the lesson

| Limit | Detail |
|---|---|
| Source of the tracks | The real world is a simulation. The paper measures 4.2 % parameter error on real videos (Table 3); the numbers here are not comparable. |
| One friction value | MuJoCo has one sliding friction for a contact. PhysX and the paper have a static and a dynamic value. |
| Restitution | The paper has a bounce task. This lesson covers slide, incline and pendulum. |
| Small mismatch | The real world differs from the twin by its time step, air drag and hinge damping only. |
| One varied property | The cousins change friction and mass. The paper changes shape, layout, background and lighting. |
| A policy with a probe | The policy sees a test shove. The policies of the paper see camera images. |
| Programs | A person wrote each program of this lesson. The paper lets an agent write them and learn skills from the records. |
| Convex hulls | The stability test of the released scenes cannot test insertion, nesting or gear contact. |
