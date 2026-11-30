# Lesson 11: the SO-101 vial task is a contract

## Overview

A trained policy is half of a contract. The other half is the environment. It fixes what an action means, the order of the observation values and the success rule.
Change one clause and the same weights do something else.
This lesson checks the three clauses of the SO-101 vial task of the Isaac Lab course. It uses the Menagerie SO-101 in MuJoCo.

| Item | Value |
|---|---|
| Sources | Isaac Lab, [Running Simple Agents](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/04-simple-agents.html): sections "Adding Actions", "Updating Environment Configuration" and "Zero Agent" |
| | Isaac Lab, [SO-101 Robot](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/02-so101-robot.html): section "Describing the Action Space" |
| | Isaac Lab, [Vial and Rack Scene](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/03-vial-and-rack.html): section "Adding Objects to the Scene" |
| | Isaac Lab, [Train a Teacher Policy](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/05-teacher-policy.html): sections "Preparing Training Resets" and "Giving the Teacher Feedback" |
| | The same page: section "How the Reward Helpers Produce Feedback" |
| | The same page: sections "What the Observation Helpers Read" and "How Placement Ends an Episode" |
| | The same page: sections "Evaluate the Teacher Policy" and "Analyzing the Teacher’s Results" |
| | Isaac Lab, [Distill a Student Policy](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/06-distilled-policy.html): sections "From Joint State to Proprioception", "Distillation Training Configuration", "Analyzing the Student’s Results" |
| | Isaac Lab, [Managing Experiments](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/07-managing-experiments.html): section "Optional: Repeat an Experiment" |
| | Isaac Lab, [Policy Distillation](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/robot-learning-fundamentals/07-policy-distillation.html): section "The Distillation Loop" |
| | Isaac Lab, [Leveraging Privileged Information](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/transfer-policies-from-simulation-to-reality/05-bridging-the-gap-policy-robustness/01-leveraging-privileged-information.html): section "Asymmetric Actor-Critic" |
| | Isaac Lab, [Reward Design and Evaluation](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/robot-learning-fundamentals/06-reward-design-and-policy-evaluation.html): section "Evaluating Learned Policies" |
| | Sim-to-Real SO-101, [Sim Evaluation](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/11-sim-evaluation.html): section "Watching the Evaluation" |
| Open model | MuJoCo Menagerie `robotstudio_so101` (Apache-2.0): the arm and its floor scene |
| | Its servo class: kp 998.22, kv 2.731, joint damping 0.60, friction loss 0.052 (key `zero_action.actuators`) |
| Your file | [`exercise.py`](exercise.py): 10 functions in 3 tasks, and 1 function in the extension |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): the SO-101 at the rate of the task, the layouts, a scripted policy, the jaw sensors, the figures |
| Deeper code in this repository | [`vla/vla_lab/benchmark_stats.py`](../../vla/vla_lab/benchmark_stats.py): Wilson intervals, interval of a difference, trials needed. [`third_party/SIM2REAL.md`](../../third_party/SIM2REAL.md): section 7.2 lists the SO-101 state observation of another task. |
| Time | About 2 hours |
| After this lesson | You can predict what a zero action does to an arm. You can find a swapped observation block that the shapes do not show. You can tell whether two success counts differ. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.

```mermaid
flowchart LR
    P[policy weights] -->|6 values| A[Ex 1: action meaning<br/>relative joint targets]
    A --> R[SO-101: servos, gravity, contacts]
    R --> O[Ex 2: observation layout<br/>names, sizes, order]
    O --> P
    R --> S[Ex 3: success rule<br/>latched milestones, 10 steps]
    S --> N[count: m of n, with its interval]
```

| Term | Meaning in this lesson |
|---|---|
| action | Six numbers from the policy, about 1 in size: five arm joints and the gripper |
| scale | The factor from an action value to a joint offset in radians: 0.033 for the arm, 0.02 for the gripper |
| relative target | Joint target = measured joint position + scale x action |
| absolute target | Joint target = default joint position + scale x action |
| bias | The torque that a joint must give to stay still against gravity (MuJoCo `qfrc_bias` at rest) |
| layout | The slice of each named term in the observation vector |
| privileged term | A value that the simulator knows and the real robot cannot measure |
| latched | A flag that stays true until the episode resets |
| milestone | Grasp, lift or insertion: each pays a reward once per episode |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `pora` (MuJoCo 4.0.1, NumPy, SciPy). Install it once with `pixi install --frozen -e pora`. |
| Model | `third_party/mujoco_menagerie/robotstudio_so101/` (a git submodule of this repository) |
| Working directory | The repository root |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| Background | [Lesson 10](../lesson10_rl_environment/README.md): the order of one control step |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 11
pixi run --frozen -e pora python physical_ai/lesson11_so101_task/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 16 open tests.
The second command writes your figures and results to `figures/quick/exercise/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26042765, 2026-11-30) or from the test that the text names.
The SO-101 runs at a physics step of 1/120 s with a decimation of 4, as in the vial task.

### Ex 1: what an action means

The vial task sends relative joint targets. Before each physics step, the target is the measured joint position plus scale times action.
A zero action therefore asks for the position that the joint already has. The spring of the servo gives no torque, and only damping resists gravity.
So the arm sinks at a speed that a closed form predicts. The speed is the gravity torque above the dry friction, divided by the damping.

```math
\textcolor{#3078db}{\dot{q}} = -\operatorname{sign}(\textcolor{#168874}{b}) \, \frac{\max(|\textcolor{#168874}{b}| - \textcolor{#7d6cc4}{f}, 0)}{\textcolor{#c05192}{k_{v}} + \textcolor{#c05192}{d}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\dot{q}} &\quad \textcolor{#3078db}{\textbf{drift speed}\text{ of the joint under zero action [rad/s]}}
\\ \textcolor{#168874}{b} &\quad \textcolor{#168874}{\textbf{bias}\text{: the torque to stay still [N m]}}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{friction loss}\text{: dry friction, 0.052 N m}}
\\ \textcolor{#c05192}{k_{v}} &\quad \textcolor{#c05192}{\textbf{servo damping}\text{: 2.731 N m s}}
\\ \textcolor{#c05192}{d} &\quad \textcolor{#c05192}{\textbf{joint damping}\text{: 0.60 N m s}}
\end{aligned}
```

With absolute targets, the spring holds the arm. It must carry the bias, so the joint settles a small distance from its target.

```math
\textcolor{#bd601c}{\Delta q} = -\frac{\textcolor{#168874}{b}}{\textcolor{#c05192}{k_{p}}}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\Delta q} &\quad \textcolor{#bd601c}{\textbf{sag}\text{: the steady joint position minus its target [rad]}}
\\ \textcolor{#168874}{b} &\quad \textcolor{#168874}{\textbf{bias}\text{ at the target pose [N m]}}
\\ \textcolor{#c05192}{k_{p}} &\quad \textcolor{#c05192}{\textbf{servo stiffness}\text{: 998.22 N m/rad}}
\end{aligned}
```

**Analogy.** A dog on a leash that you always give a little slack. It never pulls you, and it never stops either: it walks wherever the slope goes.

**Do.** Fill in `joint_targets(q_meas, q_default, action, scale, relative)`, `drift_speed(bias, kv, damping, frictionloss)` and `sag(bias, kp)`.
`helpers.rollout` calls your `joint_targets` before each physics step of the Menagerie SO-101.

**Observe.** One second of zero action from the zero pose, with both target rules (key `zero_action`):

![Zero action: relative targets drift, absolute targets sag](figures/lesson11_zero_action.png)

| Joint | Bias at the start [N m] | Drift speed at 0.5 s, measured [rad/s] | Drift speed, closed form [rad/s] | Drift in 1 s | Sag, absolute targets [mrad] |
|---|---|---|---|---|---|
| shoulder_lift | -0.5729 | 0.16506 | 0.16522 | 9.28 degrees | 0.574 |
| elbow_flex | -0.4833 | 0.12864 | 0.12867 | 7.23 degrees | 0.484 |
| wrist_flex | -0.1299 | 0.02306 | 0.02307 | 1.28 degrees | 0.130 |
| wrist_roll | -0.0068 | below the friction: 0 | 0 | 0.013 degrees | 0.007 |

The measured speeds come from key `zero_action.relative.speed_measured`, the closed forms from key `zero_action.relative.speed_closed_form`.
The test asserts 1 % agreement for the moving joints. A joint whose bias is below the friction loss stays within 0.001 rad.
With absolute targets the offset after 1 s equals $`-b / k_p`$ to $`2 \times 10^{-6}`$ rad (key `zero_action.absolute.offset_after_1_s_rad`).
The Isaac Lab simple-agents page makes the same point: a zero action does not hold the arm still.

**Teach back.** The relative action of the vial task behaves like a speed command, not like a position command. Why?

<details>
<summary>Model answer</summary>

The target moves with the measured position at every physics step. A constant action keeps the target a fixed distance ahead, so the joint keeps moving.
A zero action holds no position: the arm drifts with gravity until the policy acts against it.

</details>

**Gap check.** Compute the drift of shoulder_lift by hand: $`(0.5729 - 0.052) / (2.731 + 0.60) = 0.156`$ rad/s at the start.
The table gives 0.165 at 0.5 s, because the bias grows as the arm sinks. Then reread "Adding Actions" of the simple-agents page. It gives the arm scale 0.033 and the larger scales for the real shoulder and elbow.

### Ex 2: what an observation means

A policy sees one vector of numbers. Only the layout says which numbers are joint positions and which are velocities.
Two blocks of the same size can swap places. The vector keeps its length, every shape check passes, and the policy reads speeds as positions.
The layout also decides which values a deployed policy may use. The student must not receive a value that the real robot cannot measure.

**Analogy.** A plug and a socket. The same shape with two swapped pins still fits, and still burns the device.

**Do.** Fill in `layout(terms)`, `concat(values, lay)`, `slice_back(vec, lay)` and `privileged(lay, deployable)`.
`helpers.reach_policy` is a scripted policy. It reads `joint_pos` from its slice and sends relative actions towards a goal pose.

**Observe.** The layouts of the vial task (key `observation.sizes`):

| Group | Terms | Values |
|---|---|---|
| Simple agents, policy | joint_pos, joint_vel, previous_action | 18 |
| Teacher, policy | the 18 values, joint_target, end_effector, vial, vial_in_rack, placement, progress | 60 |
| Teacher, critic | the 60 values and the jaw contact flags | 63 |
| Student, proprioception | joint_pos, joint_vel, joint_target, previous_action | 24 |

Each body state holds 13 values (position, quaternion, linear and angular speed). The student also gets two RGB frames of 64 x 48.
The scripted policy reaches its goal pose within 0.517 degrees with the training layout. With joint_pos and joint_vel swapped, the error grows to 117.9 degrees in 3 s (key `observation.swap`):

![The same 18 values with two blocks swapped](figures/lesson11_swap.png)

Four teacher terms carry privileged values: vial, vial_in_rack, placement and progress, 23 of the 60 values (key `observation.privileged`).
The critic adds the contact flags. The student holds none of them.

**Teach back.** Why may the critic of the teacher read the contact flags, while the student may not?

<details>
<summary>Model answer</summary>

The critic only exists during training: it judges actions and never runs on the robot. The student runs on the robot.
A real SO-101 has no contact sensor in its jaws, so the student must work without those flags.

</details>

**Gap check.** Find the slice of the vial pose in the 60-value layout. Four joint terms of 6 values and 13 end-effector values come first.
So the vial pose holds the values 37 to 49.
Then reread "The Distillation Loop". It asks how the physical robot measures each input.

### Ex 3: what success means, and how sure a count is

The vial task pays each milestone once, so the episode must remember it. Grasp, lift and insertion therefore stay true once reached.
Success needs a seated, released and still vial for ten control steps in a row. A brief pass through the hole does not count.
A success rate is m successes of n episodes. It is an estimate, and two estimates can differ by chance.

Fisher's exact test assumes that both policies have the same rate. It gives the probability of a split as uneven as the observed one.

```math
\textcolor{#c05192}{P(k)} = \frac{\binom{\textcolor{#7d6cc4}{n_1}}{k} \binom{\textcolor{#7d6cc4}{n_2}}{\textcolor{#168874}{s} - k}}{\binom{n_1 + n_2}{s}}, \qquad \textcolor{#3078db}{p} = \sum_{k:\, P(k) \le P(\textcolor{#168874}{s_1})} P(k)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{P(k)} &\quad \textcolor{#c05192}{\textbf{probability}\text{: the first policy has } k \text{ successes}}
\\ \textcolor{#7d6cc4}{n_1} &\quad \textcolor{#7d6cc4}{\textbf{episodes}\text{ of the first policy}}
\\ \textcolor{#7d6cc4}{n_2} &\quad \textcolor{#7d6cc4}{\textbf{episodes}\text{ of the second policy}}
\\ \textcolor{#168874}{s} &\quad \textcolor{#168874}{\textbf{successes}\text{ of both policies together}}
\\ \textcolor{#3078db}{p} &\quad \textcolor{#3078db}{\textbf{p-value}\text{: probability of a split this uneven}}
\\ \textcolor{#168874}{s_1} &\quad \textcolor{#168874}{\textbf{successes}\text{ of the first policy}}
\end{aligned}
```

**Analogy.** A referee's goal decision. The ball must stay fully behind the line, and a goal once given stays on the score sheet. A coin that lands heads 6 times in 10 is still a fair coin.

**Do.** Fill in `progress(grasp_ok, lifted, inserted, seated, start, hold, grasp_steps)`, `jaw_flags(force_fixed, force_moving, threshold)` and `fisher_p(s1, n1, s2, n2)`.
Two traps. An episode that starts in the lift phase already has its grasp and lift: they pay nothing. Binomial coefficients of 2,048 do not fit into a float: use `math.lgamma`.

**Observe.** The table tests of `progress` give no success for 9 seated steps, a break and 9 more. Ten seated steps in a row give success at the tenth step.
The course counts and two short runs (key `counts.intervals`):

![Success rates with their 95 % Wilson intervals](figures/lesson11_intervals.png)

| Run | Successes | Rate | 95 % Wilson interval |
|---|---|---|---|
| Teacher (LAB arm/05) | 1,020 of 1,024 | 0.9961 | 0.9900 to 0.9985 |
| Student (LAB arm/06) | 1,014 of 1,024 | 0.9902 | 0.9821 to 0.9947 |
| Short sim run | 7 of 10 | 0.70 | 0.397 to 0.892 |
| Short sim run | 5 of 10 | 0.50 | 0.237 to 0.763 |

Fisher's p for teacher against student is 0.178 (key `counts.fisher_teacher_student`). The 0.59 points between them do not show a difference.
For 7 against 5 of 10 it is 0.650 (key `counts.fisher_7_vs_5_of_10`). `benchmark_stats.trials_needed` asks for 93 episodes per policy to tell 50 % from 70 % (key `counts.trials_needed_50_vs_70`).

**Teach back.** Is 1,020 of 1,024 better than 1,014 of 1,024?

<details>
<summary>Model answer</summary>

Not with this evidence. Fisher's p is 0.178, and the two Wilson intervals overlap.
Both counts also come from one training seed each, and the 1,024 episodes repeat 128 start poses eight times.

</details>

**Gap check.** The 1,024 episodes repeat 128 home starts eight times. If every start gave the same result eight times, each count would be a multiple of 8.
1,020 and 1,014 leave the remainders 4 and 6 (key `counts.intervals`): some starts succeeded only sometimes. Then reread "Optional: Repeat an Experiment" about seeds.

**Source pitfall.** The vial scene page warns that nothing filters the fixed-jaw sensor. It reports any contact, not only the vial.
`test_ex3_the_fixed_jaw_flag_fires_on_the_floor` reproduces it. After 6 s of zero action the arm rests on the floor. The fixed jaw reads 2.52 N, the moving jaw 0 N (key `counts.floor`).
The fixed flag is on, and no vial is in the gripper. Only the flag "both" stays off.

**Source pitfall.** The sim evaluation page of the Sim-to-Real course expects a success rate between 50 and 70 % from short runs.
Its example log shows episodes 7 and 8. With 10 episodes, 5 and 7 successes give a Fisher p of 0.650.
Such a run cannot place a policy inside that range.

### Extension: when a randomizer draws

The teacher of the vial task trains with a vial mass between 0.015 and 0.025 kg. The event that sets it runs at startup, not at each reset.
So each environment draws its mass once and keeps it for the whole run. A reset draw would give each environment a new mass in every episode.
Both cover the range when there are thousands of environments. They differ in what one environment sees over time.

**Analogy.** A card game. A startup draw deals each player one card for the whole evening. A reset draw deals new cards every round.

**Do.** Fill in `draw_physics(rng, n_envs, n_episodes, low, high, mode)` with the modes "startup" and "reset".

**Observe.** 4,096 environments and 10 episodes (key `draws`):

![Vial masses drawn at startup and at each reset](figures/lesson11_draws.png)

With "startup" each environment sees 1 mass in 10 episodes, with "reset" it sees 10 (key `draws.distinct_per_env`).
A Kolmogorov-Smirnov test finds both samples uniform on 0.015 to 0.025 kg (`test_ext_the_draws_are_uniform`).
Equal bounds, as in the playback of the course (0.020 kg), give one mass everywhere.

**Teach back.** A policy trained with 16 environments and a startup draw fails on a heavy vial. What would you change first?

<details>
<summary>Model answer</summary>

Draw the mass at each reset, or use many more environments. With 16 startup draws the policy sees only 16 masses in the whole run.

</details>

**Gap check.** Count the masses by hand. 16 environments with a startup draw see 16 masses in the whole run. A reset draw gives them 160 masses in 10 episodes.
Then reread "Preparing Training Resets" of the teacher page. Find the mode of the event that sets the vial mass.

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| What does a zero relative action do to an arm under gravity? | Lesson 14 (the real SO-101 and its servos) |
| Which check finds two swapped observation blocks of the same size? | Lesson 13 (the LeRobot data contract) |
| How many episodes tell 50 % from 70 % with power 0.8? | Lesson 14 (sim against real evaluation) |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Isaac Lab, Running Simple Agents | The zero and random agents in Isaac Lab with the Newton viewer | Isaac Lab and its renderer run on a GPU. The lesson runs the same zero action in MuJoCo on the Menagerie model. |
| Isaac Lab, Train a Teacher Policy | The teacher training and its evaluation on 1,024 episodes | A GPU run with the course assets. The lesson uses the published counts. |
| Isaac Lab, Distill a Student Policy | The camera student and its distillation | Rendering and training on a GPU |
| Sim-to-Real SO-101, Sim Evaluation | The GR00T policy server and the Isaac Sim evaluation | Docker, Isaac Sim and a GR00T checkpoint |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `joint_targets(q_meas, q_default, action, scale, relative)` | Ex 1 | Joint targets, a float array |
| `drift_speed(bias, kv, damping, frictionloss)` | Ex 1 | Joint speeds [rad/s] |
| `sag(bias, kp)` | Ex 1 | Joint offsets [rad] |
| `layout(terms)` | Ex 2 | `{name: (start, stop)}` |
| `concat(values, lay)` | Ex 2 | One observation vector |
| `slice_back(vec, lay)` | Ex 2 | `{name: values}` |
| `privileged(lay, deployable)` | Ex 2 | Term names in layout order |
| `progress(grasp_ok, lifted, inserted, seated, start, hold, grasp_steps)` | Ex 3 | Flags, milestone rewards, `success_step` |
| `jaw_flags(force_fixed, force_moving, threshold)` | Ex 3 | `{"fixed", "moving", "both"}` |
| `fisher_p(s1, n1, s2, n2)` | Ex 3 | Two-sided p-value |
| `draw_physics(rng, n_envs, n_episodes, low, high, mode)` | Extension | Array `(n_episodes, n_envs)` |

Public helpers for later lessons. Load them with `course.sibling("11", "helpers")`:

| Name | Signature | Contract |
|---|---|---|
| `load_model` | `load_model(scene=False)` | The Menagerie SO-101 at a time step of 1/120 s |
| `rollout` | `rollout(model, targets, policy=None, seconds=1.0, q0=None, relative=True)` | Joint positions at each physics step; the action changes every 4 steps |
| `ARM04_POLICY`, `ARM05_POLICY`, `ARM05_CRITIC`, `ARM06_PROPRIO` | lists of `(name, size)` | The observation terms of the vial task |
| `jaw_forces` | `jaw_forces(model, data, other_geoms)` | Normal forces of the unfiltered fixed jaw and the filtered moving jaw |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 11` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 11 fisher_p` | Prints our solution of one function |
| `pixi run --frozen -e pora python physical_ai/lesson11_so101_task/run.py` | Writes the figures and `results.json` of our solution |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 11` | `DONE`: 16 passed in 2.2 s (job 26042765) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 11` | `OPEN`: 16 open, 0 failed (job 26042765) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 11` | 4 PNG files and `results.json`; `run.py` 2.0 s (job 26042765) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 11` | 20 references, every fact on its page |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 11` | 0 findings |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 11` | 0 errors |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="09 10 11" slurms/physical_ai.sh` | Job 26042765: status 0 (all rows above) |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson11_so101_task/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson11_so101_task/README.md` | 0 errors |

| Not tested | Reason |
|---|---|
| The servos of a real SO-101 | The Menagerie servo class is a model. Lesson 14 compares it with real motor logs. |
| The vial, the rack and their contacts | The lesson has no vial asset. The jaw sensor test uses a cylinder far from the gripper. |
| Clustered intervals for the 128 x 8 starts | The pages give totals only, not the result of each start |
