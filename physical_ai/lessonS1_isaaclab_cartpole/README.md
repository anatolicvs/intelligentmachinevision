# Stretch lesson S1: the Isaac Lab cartpole without a container, checked with physics you can write down

## Overview

A reward curve is a claim about a policy. This lesson trains the Isaac Lab 3.0 cartpole on one GPU node, without a container.
Then it checks the claim in three ways: equations of motion, the reward ledger and 1,024 episodes of its own.

The training reproduces the reference run of the NVIDIA page. Seed 42 with 4,096 worlds and 150 iterations gives a mean return of 4.94.
The mean episode length is 300.00.
Your closed-form model then predicts each of 3,225,600 recorded Isaac Lab transitions to float32 precision.
The trained policy runs in that model too. It ends each of the 1,024 episodes as it does in Isaac Lab.

| Item | Value |
|---|---|
| Sources | Isaac Lab, [Cartpole Training](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/isaac-lab-basics/07-cartpole-training.html): sections "Choose a Starting Environment Count", "Train a Policy", "Inspect the Terminal Metrics", "Check Your Understanding" |
| | Isaac Lab, [The Cartpole Example](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/isaac-lab-basics/06-isaac-lab-cartpole.html): sections "Testing With the Zero Agent", "Testing With the Random Agent", "Key Takeaways" |
| | Isaac Lab, [Manager-Based Workflows](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/isaac-lab-basics/05-manager-based-workflows.html): sections "How Managers Handle Terms", "Check Your Understanding" |
| | Newton course, [Scene and Simulation Setup](https://docs.nvidia.com/learning/physical-ai/getting-started-with-newton/latest/isaac-lab-newton/scene-and-simulation.html): section "Part 3: Setting Up the Simulation" |
| Your file | [`exercise.py`](exercise.py): 4 functions in 3 tasks |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): the parameters with their sources, the MuJoCo model, the NumPy policy, the replay, the figures |
| GPU side | [`isaaclab_side.py`](isaaclab_side.py) runs in the Isaac Lab venv: the asset layer, the TensorBoard reader, the rollouts. [`slurms/physical_ai_cartpole.sh`](../../slurms/physical_ai_cartpole.sh) runs the whole chain. |
| Time | About 2 hours |
| After this lesson | You can write the equations of a cart-pole and the time step of an Isaac Lab task. You can rebuild a logged reward from its terms. You can test a trained policy in a model of your own. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.

```mermaid
flowchart LR
    A[Newton wheel: cartpole_single_pendulum.usda] --> W[our wrapper layer]
    W --> T[Isaac Lab 3.0 train.py: task Isaac-Cartpole, RSL-RL PPO, Newton MuJoCo-Warp, H200]
    T --> L[TensorBoard: reward curves]
    T --> C[checkpoint: actor MLP]
    C --> R[our rollout in Isaac Lab: 1024 worlds, every transition]
    R -->|Ex 1 and Ex 2| M[closed-form model]
    R -->|Ex 3| G[reward ledger]
    C --> P[replay: the actor in the closed-form model]
    M --> P
    P --> V[verdict: same outcome in every episode?]
    R --> V
```

| Term | Meaning in this lesson |
|---|---|
| state | $`(x, \theta, \dot x, \dot\theta)`$: cart position, pole angle (0 is upright), and their speeds |
| world | One of the parallel copies of the task that Isaac Lab steps together |
| action | The policy output $`a`$. The action force on the cart is $`100\,a`$ newtons. |
| drive | The cart actuator of the asset: damping 10 N s/m, effort limit 400 N |
| physics step | One step of the simulator: 1/120 s |
| control step | One policy step: the action holds for 2 physics steps, 1/60 s |
| episode | Up to 300 control steps (5 s). It fails early when the cart leaves the rail at 3 m. |
| completed | An episode that reaches 5 s without a failure |
| transition | One control step: state and action before, state after |
| run | One training: short (64 worlds, 50 iterations) or full (4,096 worlds, 150 iterations) |
| rollout | Our test of a policy in Isaac Lab: 1,024 worlds, one episode each, the mean action without noise |
| replay | The same policy in your closed-form model, from the same 1,024 start states |
| ledger | The reward terms of an episode, as Isaac Lab logs them |

## Prerequisites

| Item | Value |
|---|---|
| Environment of the tests | `pora`: NumPy, MuJoCo 4.0.1, Matplotlib. Install it once with `pixi install --frozen -e pora`. |
| Isaac Lab venv | `$IMV_DATA/rp1/train_ws/roboparty_train/.venv`: Isaac Lab 3.0.0, Newton 1.6.1, MuJoCo Warp 3.12.0, RSL-RL 5.5.1, 13 GB. Install it once with `bash integrations/rp1/install_upstream_train.sh`. The `oracle` tests use it on the CPU. |
| GPU | Only for the training: compute capability 8.0 or higher. The Slurm script carries the class marker `default`. |
| Data | `$IMV_DATA/physical_ai/lessonS1/`: runs, rollouts and the asset layer (276 MB). The Slurm script writes them. The `data` tests read them. |
| Private copy of the NVIDIA pages | Not needed. Only `run.py --cite` and `check.py copycheck` read it. |
| Working directory | The repository root |
| Background | Lesson 00 (wheels, the GPU rule); Newton's equations of motion; PPO at the level of `reinforcement_learning/` |

## Quickstart

```bash
source tools/env.sh
PAI_TARGET=exercise pixi run --frozen -e pora python -m pytest physical_ai/lessonS1_isaaclab_cartpole/tests -q
pixi run --frozen -e pora python physical_ai/lessonS1_isaaclab_cartpole/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start, 19 tests are `OPEN` and 15 pass.
`physical_ai/check.py` lists only folders with a lesson number, so this stretch lesson runs its tests with pytest directly.
The second command writes your figures and results to `figures/quick/exercise/`.

Train the five seeds of this README, roll out, write the figures and test in one Slurm job:

```bash
source tools/env.sh
tools/submit.sh --export=ALL,SEEDS="42 1 2 3 4" slurms/physical_ai_cartpole.sh
```

The strict tests read the records of the runs `full_s42`, `short_s42` and `short_s2`.

## The training run

Isaac Lab 3.0 runs without Isaac Sim when the physics is Newton. The venv of `integrations/rp1/` already trains a humanoid that way.
The cartpole task needs two changes on the command line, and no change of a file.

| Change | Why |
|---|---|
| `env.scene.robot.spawn.usd_path=$OUT/cartpole.usda` | The task loads its cartpole from the NVIDIA asset server through `omni.client`. That package ships only `manylinux_2_35` wheels, so the venv leaves it out (see lesson 00). Newton's wheel holds a flattened copy of the same asset, `cartpole_single_pendulum.usda`. Our wrapper layer references it. |
| `env.scene.ground=None` | The ground plane also comes from the asset server. The cart rides on a rail 2 m above the ground and never touches it. |

The wrapper layer exists for one reason. The Newton file names the default prim `cartPole`, but its root prim is `cartpole`.
A reference by default prim then composes nothing; a reference to `</cartpole>` composes the articulation (`test_asset_reference_needs_the_prim_path`).

The NVIDIA page trains the task of a generated template project.
The core task `Isaac-Cartpole` of Isaac Lab 3.0.0 has the same asset, MDP terms and PPO settings.
So the two runs of the page repeat with the core task and seed 42.
All numbers below come from [`figures/results_gpu.json`](figures/results_gpu.json) (Slurm job 26041518, one NVIDIA H200 NVL, glibc 2.34).

| Quantity | Reference log of the page | Ours, seed 42 (key `runs.full_s42`) |
|---|---|---|
| Worlds x iterations x steps | 4,096 x 150 x 16 | 4,096 x 150 x 16 |
| Environment transitions | 9,830,400 | 9,830,400 |
| Mean return, last iteration | 4.94 | 4.94 (4.935) |
| Mean episode length | 300.00 | 300.00 |
| `pole_pos`, `cart_vel`, `pole_vel` | -0.0074, -0.0032, -0.0014 | -0.0078, -0.0031, -0.0013 |
| Action noise (`Policy/mean_std`) | 0.08 | 0.065 |
| Training time | 12.67 s (GPU not named) | 13.52 s; 24.7 s with start-up |

The short run of the page has 64 worlds, 50 iterations and 51,200 transitions.
It took 4.56 s of training and 15.1 s with start-up (key `runs.short_s42`).
The first short run started on an empty kernel cache (Slurm job 26041468). It took 21.54 s of training and 69.8 s in total.
Jobs 26041468 and 26041518 end `short_s42` with the same mean return 1.93 and episode length 128.12 (Slurm logs).

![Mean return and mean episode length of ten runs against the environment transitions](figures/lessonS1_training.png)

The figure shows ten runs: five seeds, short and full. Each full run reaches the time limit of 300 steps after 2.2 to 3.5 million transitions (key `runs.full_sN.transitions_at_time_limit`).
The return first falls below zero, then rises. At its lowest point, seed 42 keeps the cart on the rail for 88 steps, but not the pole upright.
There the angle term costs 3.77 per episode, and the alive term pays 1.47 (key `runs.full_s42.lowest_return`).

| Seed (full run) | Mean return | Mean episode length | Completed in our rollout | Worst angle in the last second [rad] |
|---|---|---|---|---|
| 42 | 4.935 | 300.00 | 1,024 of 1,024 | 0.017 |
| 1 | 4.925 | 300.00 | 1,023 of 1,024 | 0.053 |
| 2 | 4.931 | 300.00 | 1,024 of 1,024 | 0.011 |
| 3 | 4.926 | 300.00 | 1,024 of 1,024 | 0.090 |
| 4 | 4.846 | 294.31 | 991 of 1,024 | 0.029 |

Keys: `runs.full_sN.final` and `runs.full_sN.isaaclab_rollout.policy`; the last column covers the completed episodes.
Four seeds end with a return above 4.92, and only three of them complete every episode.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
The CPU numbers come from [`figures/results.json`](figures/results.json); the GPU numbers come from `figures/results_gpu.json`.

### Ex 1: the equations of motion

The cart moves along its rail, and the pole turns about a hinge on the cart.
Only the cart gets a force. The pole answers through the coupling of the two bodies.
Lagrange's equations give the two accelerations from the state and the force: a 2 x 2 linear system.

The mass matrix couples the two accelerations; gravity and the cart force drive them.

```math
\begin{bmatrix} \textcolor{#7d6cc4}{M+m} & -\textcolor{#7d6cc4}{ml}\cos\textcolor{#3078db}{\theta} \\ -\textcolor{#7d6cc4}{ml}\cos\textcolor{#3078db}{\theta} & \textcolor{#7d6cc4}{I+ml^2} \end{bmatrix} \begin{bmatrix} \ddot{x} \\ \ddot{\theta} \end{bmatrix} = \begin{bmatrix} \textcolor{#3078db}{F} - \textcolor{#7d6cc4}{ml}\sin\textcolor{#3078db}{\theta}\,\dot{\theta}^2 \\ \textcolor{#7d6cc4}{mgl}\sin\textcolor{#3078db}{\theta} \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{M+m} &\quad \textcolor{#7d6cc4}{\textbf{total mass}\text{: cart 1 kg and pole 1 kg}}
\\ \textcolor{#7d6cc4}{ml} &\quad \textcolor{#7d6cc4}{\textbf{coupling}\text{: pole mass times 0.47 m to its centre}}
\\ \textcolor{#3078db}{\theta} &\quad \textcolor{#3078db}{\textbf{pole angle}\text{: 0 is upright}}
\\ \textcolor{#7d6cc4}{I+ml^2} &\quad \textcolor{#7d6cc4}{\textbf{pole inertia}\text{: about the hinge}}
\\ \textcolor{#3078db}{F} &\quad \textcolor{#3078db}{\textbf{cart force}\text{: action force plus drive force}}
\\ \textcolor{#7d6cc4}{mgl} &\quad \textcolor{#7d6cc4}{\textbf{gravity torque}\text{: largest with the pole horizontal}}
\end{aligned}
```

Drag the entries of a 2 x 2 matrix and watch its determinant in [`interactive_math/foundations/01_linear_maps.py`](../../interactive_math/foundations/01_linear_maps.py).

**Analogy.** Balance a broom upright on your palm. You can only move your hand, and the broom answers each push of it.

**Do.** Fill in `accelerations(state, force, p)`.
Three traps. A positive $`\theta`$ tilts the pole towards $`-x`$: its centre sits at $`x - l\sin\theta`$.
`pole_inertia` is about the centre of mass; the hinge adds $`ml^2`$. The force argument already holds the damping.

**Observe.** Your function agrees with two engines and with the energy law (key `ex1`):

![Pole acceleration at rest against the pole angle: closed form, MuJoCo and Newton](figures/lessonS1_accelerations.png)

| Check | Oracle | Largest gap |
|---|---|---|
| 2,000 random states and forces | MuJoCo 4.0.1, `mj_forward` | 2.8e-13 rad/s² (`ex1.mujoco_random`) |
| 5 states of the Isaac Lab asset | Newton 1.6.1 reads the USD file (Featherstone, float32) | 2.6e-6 relative (`ex1.newton`) |
| Free motion for 2 s, RK4 with h = 1 ms | The energy stays constant | 3.2e-11 relative (`ex1.energy_rk4`) |

Newton reads the masses 1 kg and 1 kg and the centre at 0.47 m (key `ex1.newton`).
The pole inertia, 0.08363 kg m², is that of a 0.04 x 0.06 x 1.0 m box.
At rest with a tilt of 0.3 rad, the pole accelerates at 6.688 rad/s² (key `ex1.theta_0_3_rest`). The cart accelerates at 1.501 m/s².

**Teach back.** At rest, why is the pole acceleration largest near 1.6 rad, and zero at 3.14 rad?

<details>
<summary>Model answer</summary>

The gravity torque grows with $`\sin\theta`$: it is largest with the pole horizontal.
At 3.14 rad the pole hangs straight down. Gravity then pulls along the pole and gives no torque.

</details>

**Gap check.** Compute the determinant at $`\theta = 0`$ by hand: $`2 \cdot 0.30453 - 0.47^2 = 0.38817`$.
Near upright, $`\ddot\theta \approx 23.76\,\theta`$, so a small tilt grows by a factor $`e`$ in $`1/\sqrt{23.76} = 0.205`$ s.
The policy must act faster than that. Then reread "Cartpole" on the page The Cartpole Example: the controller pushes only the cart.

### Ex 2: one control step

Isaac Lab holds each action for two physics steps of 1/120 s: the control decimation is two.
In each physics step, MuJoCo Warp first updates the speeds, then the positions with the new speeds.
Its integrator `implicitfast` treats the drive damping with the new speed. That choice is visible in the records.

The step solves a linear system with the damping added to the mass matrix.

```math
\Bigl(\textcolor{#7d6cc4}{A(\theta)} + \textcolor{#c05192}{h}\,\textcolor{#c05192}{D}\Bigr)\bigl(\textcolor{#3078db}{v_{k+1}} - \textcolor{#3078db}{v_k}\bigr) = \textcolor{#c05192}{h}\,\textcolor{#3078db}{f}(\textcolor{#3078db}{q_k}, \textcolor{#3078db}{v_k}), \qquad \textcolor{#3078db}{q_{k+1}} = \textcolor{#3078db}{q_k} + \textcolor{#c05192}{h}\,\textcolor{#3078db}{v_{k+1}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{A(\theta)} &\quad \textcolor{#7d6cc4}{\textbf{mass matrix}\text{: the matrix of Ex 1}}
\\ \textcolor{#c05192}{h} &\quad \textcolor{#c05192}{\textbf{physics step}\text{: 1/120 s}}
\\ \textcolor{#c05192}{D} &\quad \textcolor{#c05192}{\textbf{damping}\text{: 10 N s/m on the cart only}}
\\ \textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{speeds}\text{: cart and pole}}
\\ \textcolor{#3078db}{f} &\quad \textcolor{#3078db}{\textbf{forces}\text{: right-hand side of Ex 1}}
\\ \textcolor{#3078db}{q} &\quad \textcolor{#3078db}{\textbf{positions}\text{: cart and pole}}
\end{aligned}
```

The cart force in $`f`$ has two parts. The action force $`100\,a`$ has no limit.
The drive force $`\mathrm{clip}(-10\,\dot x, -400, 400)`$ carries the effort limit of the asset.

**Analogy.** A film shows 60 frames per second, but the camera behind it records 120. The policy sees every second picture.

**Do.** Fill in `control_step(state, action, p, implicit_damping)`.
Four traps. Do not clip the action force. Clip only the drive force. Keep the term $`h D`$ also while the drive force is at its limit.
Update the speeds first, then the positions with the new speeds.

**Observe.** The implicit step predicts every recorded transition of Isaac Lab; the explicit step does not (key `ex2`):

![One-step prediction errors on the transitions of the full run, implicit and explicit damping](figures/lessonS1_step_error.png)

| Check | Oracle | Implicit damping | Explicit damping |
|---|---|---|---|
| 2,000 states, drive below its limit, action forces up to 1,000 N | MuJoCo 4.0.1, `implicitfast` | 8.0e-15 | 1.31 |
| 512 states with cart speeds up to 80 m/s, 255 of them over the drive limit | MuJoCo 3.12.0 of the training stack | 2.1e-14 | |
| The same 512 states | MuJoCo 4.0.1 | 3.07 | |
| 3,225,600 Isaac Lab transitions of ten policies and two baselines (float32) | The GPU records | 7.6e-5 rad/s, 4.8e-5 m/s | 0.018 rad/s or more |

Keys: `ex2.mujoco_unsaturated`, `ex2.mujoco_saturated`, `ex2.isaaclab_total`. The gaps are the largest absolute differences of the state after the step.
The records also show the effort limit at work. A failing short policy (`short_s2`) asks for up to 2,133 N, and Isaac Lab applies it.
In 46 recorded transitions the drive force starts at its limit. The rule "clip the drive, keep $`h D`$" still fits them.
MuJoCo 4.0.1 drops the term $`h D`$ in that case; MuJoCo 3.12.0 keeps it (`test_ex2_mujoco_4_drops_the_implicit_term_at_the_drive_limit`).
Newton 1.6.1 sets the limit with the MuJoCo joint attribute `actuatorfrcrange`, which acts on actuator forces only.
It copies its joint force array into MuJoCo's `qfrc_applied`, outside the actuators (`newton/_src/solvers/mujoco/kernels.py`).

**Teach back.** The asset sets an effort limit of 400 N. Why can a policy push the cart with 2,133 N?

<details>
<summary>Model answer</summary>

Isaac Lab sends the action force to the joint as an applied force.
The effort limit belongs to the drive, which here only damps the cart speed.

</details>

**Gap check.** At $`\dot x = 1`$ m/s the damping takes $`h c / (M + m) = 10 / (120 \cdot 2) \approx 0.042`$ m/s per physics step.
The implicit form divides by $`1 + h c / (M + m)`$, about 1.04: a 4 % change of the damping term, far above float32 round-off.
Then reread "Testing With the Random Agent" on The Cartpole Example.
Also reread "Part 3: Setting Up the Simulation" of the Newton course: the integrator is a solver setting.

### Ex 3: the reward ledger

Isaac Lab adds weighted terms for each control step and multiplies the sum by the control-step duration, 1/60 s.
It logs each term as the episode sum divided by the episode length of 5 s.
So the logged numbers are arithmetic that you can check.

The logged value of a term, and the return of an episode:

```math
\textcolor{#168874}{L_j} = \frac{1}{\textcolor{#7d6cc4}{T}} \sum_{k} \textcolor{#c05192}{w_j}\, \textcolor{#168874}{r_j}(s_k)\, \textcolor{#c05192}{\Delta t}, \qquad \textcolor{#168874}{G} = \textcolor{#7d6cc4}{T} \sum_j \textcolor{#168874}{L_j}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{L_j} &\quad \textcolor{#168874}{\textbf{logged term}\text{: for example Episode\_Reward/pole\_pos}}
\\ \textcolor{#7d6cc4}{T} &\quad \textcolor{#7d6cc4}{\textbf{episode length}\text{: 5 s, also for a failed episode}}
\\ \textcolor{#c05192}{w_j} &\quad \textcolor{#c05192}{\textbf{weight}\text{: 1, -2, -1, -0.01, -0.005}}
\\ \textcolor{#168874}{r_j} &\quad \textcolor{#168874}{\textbf{term}\text{: alive, failure, angle squared, speeds}}
\\ \textcolor{#c05192}{\Delta t} &\quad \textcolor{#c05192}{\textbf{control step}\text{: 1/60 s}}
\\ \textcolor{#168874}{G} &\quad \textcolor{#168874}{\textbf{return}\text{: the mean reward of the log}}
\end{aligned}
```

**Analogy.** A bank statement lists each fee of the month, and the bank also reports the average fee per day. Both come from the same list.

**Do.** Fill in `step_terms(post, terminated, p)` and `ledger(post, terminated, p)`.
Three traps. Wrap the pole angle to $`[-\pi, \pi)`$ before you square it. `terminated` marks a failure, not the time limit.
Divide by the full 5 s, also for an episode that ended early.

**Observe.** A perfect episode returns 5.0 (key `ex3.perfect_episode`).
The reference log of the page agrees with itself: $`5 \cdot (1 - 0.0074 - 0.0032 - 0.0014) = 4.94`$ (key `ex3.reference_log`).
Your ledger matches Isaac Lab's reward manager (key `ex3.isaaclab_total`):

| Check | Compared | Largest gap |
|---|---|---|
| Each term of each step, weights applied | 3,225,600 steps | 1.0e-5 |
| Each logged `Episode_Reward` value of the rollouts | 11,283 episodes | 2.4e-6 |

The baselines show why the time limit alone proves nothing (key `runs.full_s42.isaaclab_rollout`).
The zero action completes all 256 episodes, because a fallen pole does not end this task.
Its pole swings up to 4.95 rad, and its return is -21.88. The random action completes 224 of 256, with a return of -17.08.
The trained policy of seed 42 completes 1,024 of 1,024, with a return of 4.95.

**Teach back.** The zero action reaches the time limit in every episode. Why is its return still -21.88?

<details>
<summary>Model answer</summary>

The pole hangs down, so $`\theta^2`$ is close to $`\pi^2`$ at each step.
The angle term costs about 26.8 over 5 s; the alive term pays 5.

</details>

**Gap check.** Count the transitions of the full run by hand: $`4096 \cdot 16 \cdot 150 = 9{,}830{,}400`$ (key `runs.full_s42.transitions`).
Then reread "Choose a Starting Environment Count": it compares runs by transitions, not by iterations.

### The second check: the policy in your model

The page asks if one good recording proves a reliable policy, and answers no.
This lesson runs 1,024 episodes in Isaac Lab instead. It runs the same episodes in your closed-form model (Ex 2 and Ex 3).
The actor network of the checkpoint runs in NumPy; it differs from torch by at most 9.0e-7 (key `replay.full_sN.numpy_actor_max_abs_error`).

![Largest pole angle of all live episodes over time, in Isaac Lab and in the replay](figures/lessonS1_verdict.png)

The figure shows seed 42: the full run in blue, the short run in pink. Isaac Lab (lines) and the replay (circles) agree.
In the full run the worst angle falls from 0.785 rad to below 0.02 rad. In the short run it stays near 0.4 rad.
The zero and random actions leave the pole down or spinning.

| Run | Completed in Isaac Lab | Completed in the replay | Episodes with another outcome | Largest angle gap at 1 s [rad] |
|---|---|---|---|---|
| `full_s42` | 1,024 | 1,024 | 0 | 2.6e-6 |
| `full_s4` | 991 | 991 | 0 | 2.0e-6 |
| `short_s42` | 242 | 242 | 0 | 1.3e-6 |
| `short_s2` | 894 | 894 | 0 | 3.4e-4 |

Keys: `replay.<run>.isaaclab`, `replay.<run>.replay`, `replay.<run>.paired`, `replay.<run>.max_theta_gap_rad`.
All ten runs give the same outcome in every episode in both simulators.
The full run of seed 42 keeps the pole within 0.017 rad in the last second of every episode. The short run of seed 42 allows 0.36 rad.
`test_full_run_keeps_the_pole_upright_and_the_short_run_does_not` checks the claim "within 0.05 rad", and the short run fails it.

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| How many physics steps does one control step hold, and why does it matter for the damping? | Lesson 10 (RL environment) |
| Which limit acts on the action force of an Isaac Lab joint-effort action? | Lessons 11 and 14 (SO-101 task, actuation gap) |
| Why does a time-out rate of 1.0 not prove that a cart-pole policy balances? | Lesson 10 |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Isaac Lab, Project Generation and The Cartpole Example | The generated project `IsaacLabTutorial-Balance-Cartpole` | This lesson trains the core task `Isaac-Cartpole` of Isaac Lab 3.0.0. It has the same asset, MDP terms and PPO settings. |
| Isaac Lab, The Cartpole Example | `zero_agent` and `random_agent` with the Newton viewer | No display. `isaaclab_side.py evaluate` rolls out the zero and random actions without a viewer. |
| Isaac Lab, Cartpole Training | Videos with `--video` and the Newton viewer | Not tried. The lesson judges a policy by 1,024 recorded episodes, not by one video. |
| Isaac Lab, Cartpole Training | Weights & Biases | An external account. The TensorBoard files hold the same curves. |
| All four pages | The cartpole asset of the NVIDIA asset server | The venv has no `omni.client` (its wheel needs glibc 2.35). Newton's wheel holds a copy. |
| All four pages | The PhysX backend | It needs Isaac Sim, and its wheels need glibc 2.35 (lesson 00). |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `accelerations(state, force, p)` | Ex 1 | Array `(..., 2)`: $`\ddot x`$, $`\ddot\theta`$ |
| `control_step(state, action, p, implicit_damping=True)` | Ex 2 | Array `(..., 4)`: the state after one control step |
| `step_terms(post, terminated, p)` | Ex 3 | Array `(..., 5)`: alive, terminating, pole_pos, cart_vel, pole_vel |
| `ledger(post, terminated, p)` | Ex 3 | `{"terms": {name: value}, "return": value}` for one episode |

| Helper | Contract |
|---|---|
| `helpers.PARAMS`, `helpers.params(**changes)` | The model of Isaac-Cartpole; `PARAM_SOURCES` names the file of each value |
| `helpers.cartpole_mjcf(p, drive=False, integrator="Euler")` | A MuJoCo model with the same masses and axes; `drive=True` adds the drive as Newton builds it |
| `helpers.mujoco_control_steps(p, states, actions)` | Control steps in CPU MuJoCo |
| `helpers.mlp_forward(weights, obs)`, `helpers.actor_weights(npz)` | The exported actor in NumPy |
| `helpers.replay(m, weights, start, p)`, `helpers.first_episode(...)` | The second check |

| Command of `isaaclab_side.py` (Isaac Lab venv) | Output |
|---|---|
| `asset --usd-out FILE` | The wrapper layer around Newton's `cartpole_single_pendulum.usda` |
| `report --run DIR --out FILE` | The TensorBoard curves and the parameters of one run as JSON |
| `evaluate --checkpoint FILE --usd FILE --out-npz FILE --out FILE` | Rollouts of the policy, the zero action and the random action: transitions, step rewards, logs, actor weights |
| `probe --usd FILE --states JSON` | The asset as Newton reads it, and Featherstone accelerations (CPU) |

| Variable of `slurms/physical_ai_cartpole.sh` | Default |
|---|---|
| `RUNS` | `short full` |
| `SEEDS` | `42` |
| `EVAL_ENVS`, `EVAL_SEED` | `1024`, `123` |
| `REPORT`, `TESTS` | `1`, `1` |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Training and rollouts | `tools/submit.sh --export=ALL,SEEDS="42 1 2 3 4",REPORT=0,TESTS=0 slurms/physical_ai_cartpole.sh` | Job 26041518: 10 runs, status 0, 5 min 47 s on one H200 NVL |
| Cold kernel cache | `tools/submit.sh --export=ALL,RUNS=short,REPORT=0,TESTS=0 slurms/physical_ai_cartpole.sh` | Job 26041468: the short run trains in 21.54 s, 69.8 s in total |
| Figures and results | `pixi run --frozen -e pora python physical_ai/lessonS1_isaaclab_cartpole/run.py --gpu`, then the same without `--gpu` | 4 figures, `results_gpu.json` in 3 s, `results.json` in 28 s (CPU) |
| Our solution | `PAI_STRICT=1 pixi run --frozen -e pora python -m pytest physical_ai/lessonS1_isaaclab_cartpole/tests -q` | 34 passed in 17.5 s (CPU) |
| The scaffold | `PAI_TARGET=exercise pixi run --frozen -e pora python -m pytest physical_ai/lessonS1_isaaclab_cartpole/tests -q` | 19 `OPEN`, 15 passed, 0 failed |
| Citations | `pixi run --frozen -e pora python physical_ai/lessonS1_isaaclab_cartpole/run.py --cite` | 10 references, every fact on its page |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck physical_ai/lessonS1_isaaclab_cartpole/*.py physical_ai/lessonS1_isaaclab_cartpole/*.md physical_ai/lessonS1_isaaclab_cartpole/*.toml physical_ai/lessonS1_isaaclab_cartpole/tests/*.py slurms/physical_ai_cartpole.sh` | 0 findings in 10 files |
| Leak check | `pixi run --frozen -e pora python tools/public_export.py check physical_ai/lessonS1_isaaclab_cartpole slurms/physical_ai_cartpole.sh` | 0 findings |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lessonS1_isaaclab_cartpole/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lessonS1_isaaclab_cartpole/README.md` | 0 errors |

The CPU rows ran in an interactive session with the GPU hidden. In one job, `run.py` and the tests take about 70 s after the training.

| Not tested | Reason |
|---|---|
| Other GPUs than the H200 NVL | Every job of this lesson ran on the same node type. The training time depends on the GPU. |
| A second Isaac Lab version | The rollouts and the test of the drive limit hold for Isaac Lab 3.0.0, Newton 1.6.1 and MuJoCo Warp 3.12.0. |
| The PhysX backend | Not installable here (glibc 2.34). |
| A real cart-pole | None exists in this repository. |
