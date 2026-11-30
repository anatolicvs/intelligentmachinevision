# Lesson 14: measure the actuation gap of a real SO-101, then close it part by part

## Overview

Send the same commands to a real arm and to its simulation, and compare the joint angles.
The difference is the actuation gap. Some of it is smooth: a slower servo, a sag under gravity. You fit such parts as numbers.
The rest has structure: a dead time and the play of the gears. You model such parts as an operator.
This lesson replays 50 real SO-101 motions of SAGE in MuJoCo and closes the gap in these two steps.

| Item | Value |
|---|---|
| Sources | Sim-to-Real SO-101, [What Is Sim-to-Real?](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/03-sim-to-real.html): section "Actuation Gaps" |
| | Sim-to-Real SO-101, [Strategy 4: SAGE and GapONet](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/15-strategy4-sage.html): sections "What Is SAGE?" and "Verify the Robot Configuration" |
| | The same page: sections "Case Study: SO-101 SAGE Pipeline Overview" and "Key Takeaways" |
| | Sim-to-Real SO-101, [Calibrating the SO-101](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/07-calibrating-so101.html): sections "Check Your Work" and "Calibrate the Teleop Arm (Leader)" |
| | Isaac Lab, [Simulation to Reality](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/robot-learning-fundamentals/08-simulation-to-reality.html): sections "Locate the Gap" and "Closing the Reality Gap" |
| | Isaac Lab, [Actuator Modeling](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/transfer-policies-from-simulation-to-reality/04-bridging-the-gap-real-world-data-integration/01-actuator-modeling.html): section "Actuator Modeling" |
| | Isaac Lab, [Visualizing the Reality Gap](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/transfer-policies-from-simulation-to-reality/02-the-reality-gap/01-visualizing-the-reality-gap.html): section "Deployment Considerations" |
| | Sim-to-Real SO-101, [Strategy 1](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/09-strategy1-dr-teleop.html), [Strategy 2](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/13-strategy2-cotraining.html), [Strategy 3](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/14-strategy3-cosmos.html): sections "What Is Domain Randomization?", "What Is Co-Training?" and "Key Capabilities" |
| | Sim-to-Real SO-101, [Real Evaluation](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/12-real-evaluation.html): section "Terminal 2 (`real-robot` container) — Evaluation rollout" |
| Data | SAGE (Apache-2.0), commit 5b31cfa: 50 real SO-101 motions; the Sim-to-Real SO-101 Workshop (Apache-2.0), commit ce807d9: 16 calibration files. `check.py fetch --lesson 14` |
| Model | The MuJoCo Menagerie SO-101 (Apache-2.0) in `third_party/mujoco_menagerie/robotstudio_so101/` |
| Your file | [`exercise.py`](exercise.py): 10 functions in 3 tasks and 1 extension |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): readers of the logs and calibrations, the MuJoCo models, the exact servo ODE, the figures |
| Download | [`fetch.py`](fetch.py): standard library only; it checks the git hash of each file and the hash of each folder |
| Time | About 2 hours |
| After this lesson | You can replay real commands in a simulator and measure the gap per joint. You can fit an actuator model by least squares. You can tell which gap a fit closes and which gap needs a model of its structure. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.

```mermaid
flowchart LR
    M[50 real motions: commands and joint angles] -->|same commands| S[Menagerie SO-101 in MuJoCo]
    S --> G[Ex 1: gap per joint: lag, sag, RMSE]
    M --> F[Ex 2: fit the smooth part: time constant, offset]
    F --> T[Ex 3: model the structure: dead time, play]
    T --> L[gap ledger on 46 held-out motions]
```

| Term | Meaning in this lesson |
|---|---|
| replay | Send the logged commands of a real motion to a simulator, sample by sample |
| lag | How many samples the real joint comes after the simulated one |
| sag | The mean offset of the real joint after the lag: here mostly gravity |
| actuator model | Our model of one joint: a first-order lag with a dead time and an offset |
| dead time | A delay of whole samples between a command and the first reaction |
| play | Backlash: the input can move by this width before the output moves |
| held-out motion | A motion that the fit did not see |
| condition number | Largest by smallest singular value of the regressor matrix: large means weak excitation |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `pora` (MuJoCo 4.0.1, NumPy, SciPy). `check.py` starts it with `pixi run`. |
| Data | `pixi run --frozen -e pora python physical_ai/check.py fetch --lesson 14` on a machine with internet, 79.8 MB (key `logs.megabytes`) |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| GPU | Not needed |
| Background | [`third_party/SIM2REAL.md`](../../third_party/SIM2REAL.md) sections 5 and 6 (calibration and SysID of the SO-101), [`interactive_math/foundations/07_least_squares.py`](../../interactive_math/foundations/07_least_squares.py), lesson 13 (a dataset needs a contract) |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 14
pixi run --frozen -e pora python physical_ai/lesson14_actuation_gap/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 16 open tests.
A task ends when that command reports `DONE`. The second command writes your figures to `figures/quick/exercise/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26043075, 2026-11-30) or from the test that the text names.
The logs hold 50 motions with 200 files and 75.3 minutes of real motion (keys `logs.motions`, `logs.files` and `logs.minutes`).
SAGE sends one command every 20 ms: the median spacing is 20,059 µs (key `logs.spacing_us_all`). The Strategy 4 page names 50 Hz.

### Ex 1: replay the commands and measure the gap

A replay sends each logged command to the position servos of the simulated arm, one every 20 ms.
Row $`k`$ of the result is the joint angle before command $`k`$ acts, as in the log.
Then three numbers describe the gap of each joint: the lag, the sag and the RMSE that remains.

**Analogy.** Two pianos play the same score. You hear which one is late, which one plays flat, and which notes stick.

**Do.** Fill in `replay(model, q_cmd, q0, substeps)` and `gap_metrics(real, sim, max_lag)`.
`helpers.so101_model()` loads the Menagerie SO-101; its servo class has kp 998.22 and kv 2.731.

**Observe.** First the check of the replay itself (key `replay_check`).
A one-joint servo in MuJoCo meets the exact ODE within 5e-07 rad for five sets of gains. It uses RK4 and a step of 0.5 ms.
With the Menagerie integrator and its step of 5 ms, the error reaches 0.0197 rad, about 1.1 degrees.

The Menagerie arm follows its commands within 0.114 degrees RMSE on the motion `step_response` (key `gap_step_response.sim_to_command_rmse_deg`).
The real arm does not (key `gap_step_response`):

| Joint | RMSE (deg) | Lag (ms) | Sag (deg) | RMSE left after lag and sag (deg) |
|---|---|---|---|---|
| shoulder_pan | 0.468 | 80 | -0.078 | 0.382 |
| shoulder_lift | 2.423 | 80 | 1.961 | 1.389 |
| elbow_flex | 3.19 | 100 | 2.342 | 2.133 |
| wrist_flex | 0.958 | 80 | 0.577 | 0.744 |
| wrist_roll | 0.799 | 80 | -0.095 | 0.749 |

![Motion step_response: real elbow, Menagerie elbow and command](figures/lesson14_replay.png)

The two joints that carry the arm against gravity sag most. Over all 50 motions, the elbow misses by 3.36 degrees RMSE (key `gap_all_motions.rmse_deg_mean`).

**Teach back.** The simulated servo follows its command within a tenth of a degree. Why does that not make it a good model of the real servo?

<details>
<summary>Model answer</summary>

A good model repeats the real joint, not the command. The real joint comes 80 to 100 ms later and sags up to 2.3 degrees.
A servo that follows its command too well hides the gap that the policy meets on the real arm.

</details>

**Gap check.** The real elbow comes 100 ms late. How many control samples is that? $`100 / 20 = 5`$.
Then reread "Verify the Robot Configuration" of the Strategy 4 page. SAGE simulates with kp 100 and kd 2; the Menagerie file uses kp 998.22.

### Ex 2: fit the smooth part

A slow servo and a constant sag are smooth parts of the gap. A first-order model with three numbers holds them.
In each sample, the angle moves a fraction $`\alpha`$ of the way to its target. The target is the delayed command plus an offset.

```math
q_{k+1} = q_k + \textcolor{#c05192}{\alpha}\,\big(\textcolor{#168874}{u_{k-d}} + \textcolor{#bd601c}{s} - q_k\big)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\alpha} &\quad \textcolor{#c05192}{\textbf{gain}\text{: the fraction of the way in one sample}}
\\ \textcolor{#168874}{u_{k-d}} &\quad \textcolor{#168874}{\textbf{command}\text{: the logged command, d samples ago}}
\\ \textcolor{#bd601c}{s} &\quad \textcolor{#bd601c}{\textbf{offset}\text{: the sag of the joint}}
\end{aligned}
```

For a fixed dead time $`d`$ the model is linear in $`\alpha`$ and $`\alpha s`$. So ordinary least squares fits it.
Drag the numbers of a least-squares fit in [`interactive_math/foundations/07_least_squares.py`](../../interactive_math/foundations/07_least_squares.py).
The Actuator Modeling page fits a neural network to commands and joint histories. This model is its smallest form.

**Analogy.** Tuning a piano string: one screw for the pitch, and the sound fits the score.

**Do.** Fill in `fit_fopdt(segments, delay)` and `simulate_fopdt(u, q0, alpha, offset, delay)`.
Solve the normal equations with `numpy.linalg.solve`. The tests use `numpy.linalg.lstsq` as the second solver.

**Observe.** Fitted on the four excitation motions `chirp_sweep`, `frequency_sweep`, `multisine` and `prbs_excitation` (key `fit`):

| Joint | Dead time (ms) | Time constant (ms) | Offset (deg) | Condition number: excitation / `static_holding` |
|---|---|---|---|---|
| shoulder_pan | 40 | 94.1 | -0.066 | 25.7 / 74.7 |
| shoulder_lift | 20 | 143.8 | 2.079 | 19.4 / 44.5 |
| elbow_flex | 20 | 161.8 | 1.897 | 18.4 / 30.1 |
| wrist_flex | 20 | 98.6 | 0.518 | 22.1 / 70.0 |
| wrist_roll | 20 | 92.7 | -0.096 | 21.9 / 69.2 |

The time constant is $`-20\,\mathrm{ms} / \ln(1 - \alpha)`$. A hold excites the model weakly, so its condition number grows.
On 46 held-out motions the fitted model beats the Menagerie servo on every joint (key `ledger`).
The mean RMSE of the elbow falls from 3.358 to 2.1 degrees. On a single motion it can still lose: see `ledger.motions_where_the_fit_beats_menagerie`.

![Held-out motion pick_place: real elbow, Menagerie servo and the fitted models](figures/lesson14_fit.png)

The figure shows such a motion. The fitted model follows the timing of the real elbow, but its constant offset puts the plateaus too high.

**Teach back.** Why does a fit on a static hold give a poor model, even with many samples?

<details>
<summary>Model answer</summary>

In a hold, the error $`u - q`$ stays almost constant. Then the column of the gain and the column of the offset point the same way.
The least-squares problem cannot tell the two numbers apart; the condition number shows it.

</details>

**Gap check.** Compute the time constant of the elbow from $`\alpha = 0.1163`$: $`-20 / \ln(0.8837) \approx 162`$ ms.
Then reread "Closing the Reality Gap" of the Simulation to Reality page. It lists latency and actuator response as numbers that system identification estimates.

### Ex 3: model the structure

A dead time is a count of whole samples, and a fit cannot slide smoothly over it. So search it: fit each candidate, then run the model and compare.
The play of the gears is an operator, not a number in a straight line.
The output stays while the input moves inside the play, and follows only when the input pulls at one edge.

```math
y_k = \min\!\Big(\max\big(y_{k-1},\; \textcolor{#168874}{x_k} - \tfrac{\textcolor{#7d6cc4}{b}}{2}\big),\; \textcolor{#168874}{x_k} + \tfrac{\textcolor{#7d6cc4}{b}}{2}\Big)
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{x_k} &\quad \textcolor{#168874}{\textbf{input}\text{: the model angle without play}}
\\ \textcolor{#7d6cc4}{b} &\quad \textcolor{#7d6cc4}{\textbf{width}\text{: the total play of the gears}}
\end{aligned}
```

**Analogy.** A piano key that sticks a little. Tuning does not fix it; you must model how the key moves.

**Do.** Fill in `best_delay(segments, delays)`, `backlash(x, width, y0)` and `fit_backlash(pairs, widths)`.

**Observe.** The search keeps a dead time of 20 ms for four joints and 40 ms for `shoulder_pan` (key `fit`).
The play comes out at 0.70 degrees for `shoulder_lift` and 1.00 degree for `elbow_flex` (key `fit`). The other joints get none.
Those two joints carry the arm, so gravity holds their gears at one edge of the play.

![Motion backlash_detection: elbow command, real elbow and the models](figures/lesson14_backlash.png)

From 5 s to 10 s of `backlash_detection`, the elbow command swings over 4.55 degrees (key `backlash_window`).
The real elbow swings over 0.44 degrees. The model swings over 1.56 degrees, and the play cuts this to 0.56. The ledger of the 46 held-out motions (key `ledger`):

![Mean RMSE on 46 held-out motions, stage by stage](figures/lesson14_ledger.png)

| Joint | Menagerie servo (deg) | Fitted model (deg) | Model and play (deg) | MuJoCo arm driven by the model (deg) |
|---|---|---|---|---|
| shoulder_pan | 0.897 | 0.511 | 0.511 | 0.556 |
| shoulder_lift | 2.045 | 1.634 | 1.377 | 1.395 |
| elbow_flex | 3.358 | 2.1 | 1.752 | 1.756 |
| wrist_flex | 0.934 | 0.745 | 0.745 | 0.77 |
| wrist_roll | 0.98 | 0.622 | 0.622 | 0.659 |

The play helps `shoulder_lift` on 45 and `elbow_flex` on 43 of the 46 motions (key `ledger.motions_where_play_helps`).
In the last column the actuator model sends its output as the target of the Menagerie servos. The arm keeps most of the gain.

**Teach back.** Which gap did the fit close, and which gap did it leave to a model of structure?

<details>
<summary>Model answer</summary>

The fit closed the slow response and the mean sag: smooth parts, as numbers.
The dead time needed a search over whole samples, and the play needed an operator with memory. A straight line cannot hold either.

</details>

**Gap check.** The elbow still misses by 1.752 degrees after all three stages. Name one cause that our model leaves out.
Hint: the sag depends on the pose, but our offset is one number. Then reread "Locate the Gap" of the Simulation to Reality page.

### Source pitfall: the logged torque has no sign

The Strategy 4 page says that SAGE compares position, velocity and torque between simulation and the real arm.
In the 50 SO-101 logs, none of the 1,350,870 torque values is negative (key `torque_sign`).
The velocities take both signs: 208,516 negative and 213,285 positive values.
The log holds the size of the motor current, not its direction. `test_pitfall_the_logged_torque_has_no_sign` shows it.
So this lesson fits from angles and commands, not from torque. A torque comparison with a signed simulation would mislead.

### Extension: calibration

A calibration file stores the range of each joint in encoder ticks. SAGE puts the zero of a joint in the middle of its range.
The workshop compares the ranges of an arm with the statistics of other arms. It flags a range beyond 2 standard deviations.

**Do.** Fill in `ticks_to_rad`, `z_scores` and `wrap_margin`.

**Observe.** The statistics file of the workshop gives the deviations of the Calibrating page (key `calibration.z_scores_stats_file`).
They are -0.23, +0.04, +0.90, +0.11, -1.48 and +0.23.
The rounded means and deviations of the printed table give -0.22, +0.04, +0.89, +0.12, -1.48 and +0.24 (key `calibration.z_scores_rounded_table`).
The statistics count 15 calibrations, and the folder holds 16 (key `calibration.stats_n`).
Without `follower_arm_1` the statistics agree to the printed digits (key `calibration.std_without_it`).
That file records about a full turn on three joints (key `calibration.follower_arm_1_ranges`).
With it, the deviation of `shoulder_lift` grows from 77.32 to 429.04 ticks (key `calibration.std_with_all_16`).

![The ranges of 16 calibrations](figures/lesson14_calibration.png)

The Calibrating page warns that the wrist roll uses almost the whole turn of its motor.
The mean wrist range of 4026.2 ticks leaves 34.9 ticks, 3.07 degrees, at each end (keys `calibration.wrap_margin_ticks_wrist_roll_mean` and `calibration.wrap_margin_deg_wrist_roll_mean`).
11 of the 16 files record a wrist range of 4095 ticks or more (key `calibration.wrist_roll_full_turn_files`).
In these files the sweep crossed the seam of the encoder.

### Teach back: which strategy closes which gap

The course teaches four strategies. The Visualizing the Reality Gap page groups them into simulation enhancement, real-world data integration and policy robustness.

| Gap | Course strategy | Evidence in this repository |
|---|---|---|
| Lighting, textures, camera noise | Strategy 1, domain randomization; Strategy 3, Cosmos | Lesson 13: 70 Cosmos episodes carry 7 new trajectories, so they add pictures, not motions |
| Real images and real task words | Strategy 2, co-training with real data | Lesson 13: the real datasets break the camera and task rules of the simulated contract |
| Servo lag, sag and play | Strategy 4, SAGE and GapONet | This lesson: the ledger above |
| Timing of the control loop | None of the four directly | Lesson 12: lockstep against free run |

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| Which three numbers describe the gap of one joint after a replay? | Any sim-to-real lesson |
| Why must a fit see a moving signal? | Identification tasks |
| Which gap needs a model of its structure instead of a fit? | Contact and grasp lessons |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Sim-to-Real SO-101, Strategy 4 | SAGE in Isaac Sim and GapONet training | Isaac Sim does not install here, and GapONet needs Isaac Lab on a GPU. MuJoCo and our actuator model stand in. |
| Sim-to-Real SO-101, Strategy 4 | New real recordings with `run_real.py` | No SO-101 on the cluster. The 50 SAGE motions replace them. |
| Sim-to-Real SO-101, Calibrating the SO-101 | Calibration of a real arm | No arm; the 16 workshop files serve as examples |
| Sim-to-Real SO-101, Real Evaluation | `so101_eval.py` on the real arm | No arm and no GR00T server |
| Isaac Lab, Actuator Modeling | An actuator network | Our three-number model per joint shows the same idea |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `replay(model, q_cmd, q0, substeps)` | Ex 1 | The simulated joint angles, one row per command |
| `gap_metrics(real, sim, max_lag)` | Ex 1 | `[{"rmse", "lag", "offset", "rmse_aligned"}]` for each joint |
| `fit_fopdt(segments, delay)` | Ex 2 | `{"alpha", "offset", "delay", "cond", "residual_rms"}` |
| `simulate_fopdt(u, q0, alpha, offset, delay)` | Ex 2 | The model angles |
| `best_delay(segments, delays)` | Ex 3 | `(delay, rmse, fit)` |
| `backlash(x, width, y0)` | Ex 3 | The output of the play operator |
| `fit_backlash(pairs, widths)` | Ex 3 | `(width, rmse)` |
| `ticks_to_rad(ticks, range_min, range_max)` | Extension | Angles in rad, zero in the middle of the range |
| `z_scores(ranges, stats)` | Extension | `{joint: z}` |
| `wrap_margin(range_ticks)` | Extension | Unused ticks at each end of one turn |

Public helpers for later lessons. Load them with `course.sibling("14", "helpers")`.

| Name | Contract |
|---|---|
| `load_sage(motion)` | One real motion: time, commands, angles, velocities, torque sizes, names, events |
| `motions()`, `held_out()`, `TRAIN` | The 50 motion names, the 46 held-out ones, the 4 fit motions |
| `so101_model()`, `one_joint_model(kp, kv, inertia)` | The Menagerie SO-101 and a test servo |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 14` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 14 fit_fopdt` | Prints our solution of one function |
| `pixi run --frozen -e pora python physical_ai/lesson14_actuation_gap/run.py` | Writes the figures and `results.json` of our solution |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 14` | `DONE`: 19 passed in 26.6 s (job 26043075) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 14` | `OPEN`: 16 open, 3 passed, 0 failed (job 26043075) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 14` | 5 PNG files and `results.json` (job 26043075) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 14` | 15 references, every fact on its page |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 14` | 0 findings |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 14` | 0 errors |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="12 13 14" slurms/physical_ai.sh` | Job 26043075: status 0 |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson14_actuation_gap/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson14_actuation_gap/README.md` | 0 errors |

| Not tested | Reason |
|---|---|
| A pose-dependent sag | Our offset is one number per joint. A gravity term would need the pose of all joints. |
| The gripper (`Jaw`) | SAGE logs it from 0 to 1, not in radians; the lesson replays the five arm joints |
| Torque | The logs hold its size only (source pitfall) |
