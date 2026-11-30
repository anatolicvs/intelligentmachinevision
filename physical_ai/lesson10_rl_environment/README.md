# Lesson 10: an RL environment is a fixed order of small terms

## Overview

An RL environment does not run a task description. It calls small terms in a fixed order. The order runs from the action term over the physics to the endings, rewards, reset and observations.
The order decides what the reward scores and what the policy sees next.
This lesson builds that step for a batch of cart-poles. It reads the reward as a ledger of its terms. It also follows the time-out into the return.

| Item | Value |
|---|---|
| Sources | Isaac Lab, [Manager-Based Workflows](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/isaac-lab-basics/05-manager-based-workflows.html): sections "Follow One Control Step" and "How Managers Handle Terms" |
| | Isaac Lab, [Cartpole Training](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/isaac-lab-basics/07-cartpole-training.html): section "Inspect the Terminal Metrics" |
| | Isaac Lab, [Reward Design and Evaluation](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/robot-learning-fundamentals/06-reward-design-and-policy-evaluation.html): section "Reward Design and Task Success" |
| | Isaac Lab, [Train a Teacher Policy](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/05-teacher-policy.html): sections "Giving the Teacher Feedback" and "How the Reward Helpers Produce Feedback" |
| | Isaac Lab, [Running Simple Agents](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/04-simple-agents.html): section "Updating Environment Configuration" |
| | Isaac Lab, [Reinforcement Learning](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/robot-learning-fundamentals/04-reinforcement-learning.html) and [Proximal Policy Optimization](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/robot-learning-fundamentals/05-proximal-policy-optimization.html): sections "Value Functions and Advantage Estimation" and "Returns and Advantages" |
| | Newton course, [Building the RL Pipeline](https://docs.nvidia.com/learning/physical-ai/getting-started-with-newton/latest/isaac-lab-newton/rl-pipeline.html): the page introduction |
| | Newton course, [Scene and Simulation Setup](https://docs.nvidia.com/learning/physical-ai/getting-started-with-newton/latest/isaac-lab-newton/scene-and-simulation.html): section "Part 3: Setting Up the Simulation" |
| | Newton course, [Training and Playback](https://docs.nvidia.com/learning/physical-ai/getting-started-with-newton/latest/isaac-lab-newton/training-and-playback.html): sections "Training" and "Playback" |
| Open code that the lesson restates or runs | Isaac Lab 3.0.0 (BSD-3-Clause): `ManagerBasedRLEnv.step`, `RewardManager`, the cart-pole task |
| | rsl_rl 5.5.1, the RoboParty fork in the Isaac Lab venv (BSD-3-Clause): `PPO.process_env_step`, `PPO.compute_returns`, `OnPolicyRunner` |
| | Newton (Apache-2.0): the cart-pole asset `cartpole_single_pendulum.usda` |
| Your file | [`exercise.py`](exercise.py): 7 functions in 3 tasks, and 2 functions in the extension |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): the batch cart-pole, the managers of a toy environment, scripted SO-101 rewards, a small PPO, the oracles, the figures |
| Time | About 3 hours |
| After this lesson | You can write the step of a manager-based environment in the right order. You can predict which behavior a reward pays most before you train. You can tell why a time-out needs a bootstrap. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.

```mermaid
flowchart LR
    A[raw action] --> P[process once]
    P --> L{decimation times}
    L -->|apply, physics step| L
    L --> C[count the step]
    C --> E[endings: terminated, time-out]
    E --> R[rewards: sum of weight x term x dt]
    R --> X[reset the ended environments]
    X --> O[observations]
    R --> G[Ex 2: ledger of the terms]
    E --> T[Ex 3: time-out rule of the return]
```

| Term | Meaning in this lesson |
|---|---|
| control step | One call of the environment step: one action of the policy |
| physics step | One integration step of the simulator, 1/120 s here |
| decimation | Physics steps in one control step |
| term | One small function of the environment state: a reward term, an ending term, an observation term |
| manager | The part of the environment that calls the terms of one kind in order |
| terminated | The episode ended by a task condition, for example the cart left the track |
| time-out | The episode ended by its time limit. The library calls it truncated. |
| ledger | The contribution of each reward term to the return of one episode |
| bootstrap | The value estimate of a state, used in place of the rewards after it |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `pora` (NumPy, MuJoCo 4.0.1, torch on the CPU). Install it once with `pixi install --frozen -e pora`. |
| Working directory | The repository root |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| Isaac Lab interpreter | Optional. Three `oracle` tests run Isaac Lab and rsl_rl code in the venv of [`integrations/rp1/`](../../integrations/rp1/README.md). Without it they skip. |
| Background | [Lesson 00](../lesson00_setup/README.md). Discounted returns and the actor-critic loop of [`reinforcement_learning/`](../../reinforcement_learning/README.md). |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 10
pixi run --frozen -e pora python physical_ai/lesson10_rl_environment/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 21 open tests.
The second command writes your figures and results to `figures/quick/exercise/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26042765, 2026-11-30) or from the test that the text names.

### Ex 1: one control step in a fixed order

A configuration only names terms. The environment calls them, and the order of the calls is part of the task.
The action term runs once. The physics then runs `decimation` times, and the environment applies the processed action before each physics step.
The endings come next, then the rewards of the state after the physics. Only then does the reset run, and the observation comes last.

One control step lasts as long as its physics steps.

```math
\textcolor{#7d6cc4}{\Delta t_{c}} = \textcolor{#7d6cc4}{\Delta t_{p}} \cdot \textcolor{#7d6cc4}{d}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\Delta t_{c}} &\quad \textcolor{#7d6cc4}{\textbf{control interval}\text{: the time of one action}}
\\ \textcolor{#7d6cc4}{\Delta t_{p}} &\quad \textcolor{#7d6cc4}{\textbf{physics time step}\text{: 1/120 s in the cart-pole task}}
\\ \textcolor{#7d6cc4}{d} &\quad \textcolor{#7d6cc4}{\textbf{decimation}\text{: physics steps per action}}
\end{aligned}
```

**Analogy.** A kitchen with stations. Each cook does one step, always in the same order. A plate that leaves before the taster tastes it gets no score.

**Do.** Fill in `env_step(env, actions)`. The helper `helpers.ToyEnv` holds 8 cart-poles and the manager methods. You call them in order.
Two traps. A reward after the reset scores the new start state, not the last state of the episode. An observation before the reset gives the policy the last state of the old episode.

**Observe.** One step of six cart-poles, where one cart starts outside the track (key `step.calls`):

![One control step: the order of the calls](figures/lesson10_step_order.png)

The step calls the action term once and the physics twice (key `step.counts`).
The 300th step of a balanced cart-pole ends by a time-out, and no step before it does (key `step.time_out_step`).
The physics of the helpers equals MuJoCo's Euler integrator to $`4.6 \times 10^{-14}`$ over 1 s (key `step.mujoco_max_abs_diff`).
The order equals the order of `ManagerBasedRLEnv.step` in the Isaac Lab 3.0.0 source, which `test_ex1_order_equals_the_isaac_lab_source` reads with `ast` (key `step.isaac_lab_order_equal`).

**Teach back.** Why must the reward term "terminating" run before the reset of the environment that ended?

<details>
<summary>Model answer</summary>

The reset writes a new start state. A term that runs after it reads the new state, and the episode that ended gets no penalty.
The order "endings, rewards, reset" lets the reward read the ending flags and the last state.

</details>

**Gap check.** Compute the control interval and the steps of one episode: $`\tfrac{1}{120} \cdot 2 = \tfrac{1}{60}`$ s, and 5 s give 300 steps.
Then reread "Follow One Control Step" of the manager-based workflows page. It names the decimation of two of the cart-pole task.

### Ex 2: the reward ledger

The reward manager multiplies each term by its weight and by the control interval, and adds the products.
So the return of an episode splits into one contribution per term: the ledger.
The ledger shows what a behavior earns before any training. A policy learns the behavior that the ledger pays most, not the behavior that you meant.

```math
\textcolor{#3078db}{R} = \sum_{i} \textcolor{#c05192}{w_{i}} \, \textcolor{#7d6cc4}{\Delta t_{c}} \sum_{t} \textcolor{#168874}{f_{i,t}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{R} &\quad \textcolor{#3078db}{\textbf{episode return}\text{: the sum of all term contributions}}
\\ \textcolor{#c05192}{w_{i}} &\quad \textcolor{#c05192}{\textbf{weight}\text{ of term } i \text{, from the configuration}}
\\ \textcolor{#7d6cc4}{\Delta t_{c}} &\quad \textcolor{#7d6cc4}{\textbf{control interval}\text{: the reward manager multiplies by it}}
\\ \textcolor{#168874}{f_{i,t}} &\quad \textcolor{#168874}{\textbf{raw term value}\text{ at control step } t}
\end{aligned}
```

A training log prints each contribution divided by the maximum episode length in seconds. The sum of these rates times that length gives back the return.

```math
\textcolor{#3078db}{R} = \textcolor{#7d6cc4}{T_{\max}} \sum_{i} \textcolor{#168874}{\rho_{i}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{R} &\quad \textcolor{#3078db}{\textbf{episode return}\text{ of an episode of full length}}
\\ \textcolor{#7d6cc4}{T_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{maximum episode length}\text{ in seconds}}
\\ \textcolor{#168874}{\rho_{i}} &\quad \textcolor{#168874}{\textbf{logged rate}\text{ of term } i \text{: contribution over } T_{\max}}
\end{aligned}
```

**Analogy.** A shop's books, one line per product. The total says the shop earns money. The lines say which product earns it.

**Do.** Fill in `ledger`, `logged_rates`, `return_from_rates` and `break_even_weight`.
`helpers.so101_behaviors()` gives the raw term values of four scripted SO-101 episodes: place, hover, drop and idle. The weights are those of the teacher reward of the vial task.

**Observe.** The ledger of the four episodes with the teacher weights (key `ledger.default`):

![The return of four scripted episodes, split into terms](figures/lesson10_ledger.png)

| Behavior | Steps | Main contributions | Return |
|---|---|---|---|
| place | 250 | success 6.67, milestones 2.33, approach 0.50 | 9.72 |
| hover | 600 | held_goal 1.26, milestones 1.00, approach 0.50 | 2.76 |
| drop | 201 | vial_lost -1.67, milestones 1.00, approach 0.50 | -0.06 |
| idle | 600 | none | 0.00 |

The step counts come from key `ledger.steps`.
Placing pays most. The success term pays 200 x 1/30 = 6.67 once, and the milestones pay 10 x (1 + 2 + 4) / 30 = 2.33.
Hovering pays the held_goal term at every step until the time-out.
At a held_goal weight of 0.764 both behaviors earn the same (key `ledger.break_even_held_goal`).
At 0.916 hovering earns 13.08 and placing earns 11.48 (key `ledger.raised`):

![The same episodes with a larger held_goal weight](figures/lesson10_ledger_raised.png)

The cart-pole log of the Isaac Lab course gives the rates alive 1.0, pole_pos -0.0074, cart_vel -0.0032 and pole_vel -0.0014.
They imply a return of $`5 \cdot (1 - 0.0074 - 0.0032 - 0.0014) = 4.94`$, the mean reward of that log. The best case is 5.0 (key `ledger.reference_log`).
Our scripted LQR balancer earns 4.9956 in one episode (key `ledger.balanced_episode`). Its logged rates equal the rates of our reward manager.

**Teach back.** A colleague raises the held_goal weight to make the grasp more stable. Which behavior does the new policy learn, and which number tells you before training?

<details>
<summary>Model answer</summary>

It learns to hover over the rack, if the new weight is above the break-even weight of 0.764.
The ledger tells you. Compare the returns of a scripted hover episode and a scripted place episode under the new weights.

</details>

**Gap check.** An episode that leaves the track after 30 steps logs an alive rate of $`29 \cdot \tfrac{1}{60} / 5 = 0.0967`$ (key `ledger.early_end_30_steps`). The alive term pays 0 at the step that ends the episode.
The log divides by 5 s, not by the 0.5 s of the episode. A logged rate below 1.0 can therefore mean short episodes, not a bad pole.
Then reread "Reward Design and Task Success". It asks for this accounting check before training.

### Ex 3: the time-out and the return

A time-out stops an episode, but the task itself goes on. The state at the time limit still has a value.
A task ending, for example a dropped vial, has no future. The return must treat the two endings in different ways.
The temporal-difference residual carries the rule: after a time-out it adds the discounted value of the last state.

```math
\textcolor{#bd601c}{\delta_{t}} = \textcolor{#168874}{r_{t}} + \textcolor{#7d6cc4}{\gamma} \, \textcolor{#3078db}{V_{\mathrm{next}}} \, (1 - \textcolor{#168874}{\mathrm{done}_{t}}) - \textcolor{#3078db}{V(s_{t})}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\delta_{t}} &\quad \textcolor{#bd601c}{\textbf{TD residual}\text{: the surprise of step } t}
\\ \textcolor{#168874}{r_{t}} &\quad \textcolor{#168874}{\textbf{reward}\text{; at a time-out it holds the bootstrap } \gamma V}
\\ \textcolor{#7d6cc4}{\gamma} &\quad \textcolor{#7d6cc4}{\textbf{discount}\text{: 0.99 here}}
\\ \textcolor{#3078db}{V_{\mathrm{next}}} &\quad \textcolor{#3078db}{\textbf{value}\text{ of the next state of the rollout}}
\\ \textcolor{#168874}{\mathrm{done}_{t}} &\quad \textcolor{#168874}{\textbf{episode end}\text{: terminated or time-out}}
\\ \textcolor{#3078db}{V(s_{t})} &\quad \textcolor{#3078db}{\textbf{value}\text{ of the state before the step}}
\end{aligned}
```

The lesson compares three rules for the reward of a time-out step:

| Rule | Reward at a time-out step | Used by |
|---|---|---|
| `terminal` | $`r_t`$: no bootstrap | A wrapper that merges the two endings into one flag |
| `final` | $`r_t + \gamma V(s_{\mathrm{final}})`$, with the last state of the episode | A wrapper with the final observation |
| `pre_step` | $`r_t + \gamma V(s_t)`$, with the state before the step | rsl_rl 5.5.1. Its environment returns the observation after the reset, so it has no final state. |

**Analogy.** A football match that stops at 90 minutes with one team in attack. The attack still had value. The whistle did not end the game's chances; a red card does.

**Do.** Fill in `advantages(rewards, values, terminated, truncated, last_values, gamma, lam, timeout_mode, final_values)`.
The recursion runs backwards and stops at every episode end. The rule only changes the reward of the time-out step.

**Observe.** A chain pays 1 at every step, and only a time-out after 100 steps ends its episodes (key `timeouts.targets_first_episode`):

![Return targets inside one episode for three rules](figures/lesson10_timeouts.png)

With a bootstrap of 100, every return target is 100 = 1 / (1 - 0.99), the true value (rules `final` and `pre_step`).
Without it, the target at step k is $`(1 - 0.99^{100 - k}) / (1 - 0.99)`$ (key `timeouts.target_at_k0`). It falls from 63.40 at the first step to 1.0 at the last step.
The observation has no clock, so a critic sees one state with 100 different targets.
A critic without a clock that learns from these targets settles at 46.02 instead of 100 (key `timeouts.fixed_point_time_unaware`).
The rule `pre_step` equals rsl_rl's own code within $`10^{-5}`$ (float32) on random rollouts with both endings. `test_ex3_rsl_rl_rule_equals_rsl_rl` runs that comparison.

**Teach back.** Why does a cart-pole time-out need the bootstrap, while a dropped vial does not?

<details>
<summary>Model answer</summary>

The balanced cart-pole at the time limit could balance on. Its future rewards are real, and the bootstrap estimates them.
A dropped vial ends the task: no reward follows, so the value after it is 0.

</details>

**Gap check.** The rule `pre_step` adds $`\gamma V(s_t)`$, the rule `final` adds $`\gamma V(s_{\mathrm{final}})`$. Their advantages differ by $`\gamma (V(s_t) - V(s_{\mathrm{final}}))`$ at the time-out step.
`test_ex3_the_rules_differ_by_a_closed_form_at_the_time_out` checks this difference, and lambda carries it back by $`(\gamma \lambda)^{k}`$.
Then reread "Returns and Advantages" of the PPO page. It says that a library must keep the two endings apart, and it names no rule.

### Extension: two facts of a training run

A configuration fixes two numbers of a run before it starts. The episode length in seconds gives the control steps of one episode.
The iterations and the save interval give the names of the checkpoint files.

**Analogy.** A bus timetable. A bus leaves every 50 minutes, and the last bus leaves at closing time, on the grid or not.

**Do.** Fill in `episode_steps(episode_s, physics_dt, decimation)` and `checkpoint_names(iterations, interval)`.

**Observe.** The episode lengths of three course tasks (key `extension.episode_steps`):

| Task | Episode | Physics step, decimation | Control steps |
|---|---|---|---|
| Cart-pole, Isaac Lab course | 5 s | 1/120 s, 2 | 300 |
| SO-101 vial task, Isaac Lab course | 20 s | 1/120 s, 4 | 600 |
| Franka cube, Newton course | 3.0 s | 1/120 s, 2 | 180 |

A run of 400 iterations writes `model_399.pt` as its last file.
A run of 3000 iterations with a checkpoint every 50 writes 61 files (key `extension.checkpoints`). Its last file is `model_2999.pt`.
The library rsl_rl writes the same files as `checkpoint_names(7, 3)` in a short run on a dummy environment.
The test `test_ext_checkpoint_names_equal_the_files_rsl_rl_writes` runs it.

**Teach back.** Which files does a run of 150 iterations with a checkpoint every 50 write?

<details>
<summary>Model answer</summary>

`model_0.pt`, `model_50.pt`, `model_100.pt` and `model_149.pt` (key `extension.checkpoints`). The last file is not on the grid of 50.

</details>

**Gap check.** Compute the steps of the SO-101 task by hand: $`20 / (4 \cdot \tfrac{1}{120}) = 600`$.
Then reread "Part 3: Setting Up the Simulation" of the Newton scene page. It sets the physics step and the decimation of the Franka cube.

**Source pitfall.** The Newton course page "Training and Playback" gives a configuration of 3000 iterations, with a checkpoint every 50.
It then plays back the bundled checkpoint `model_399.pt`. That configuration never writes a file of this name. 399 is not a multiple of 50, and it is not the last iteration.
`test_ext_checkpoint_names_and_the_399_pitfall` shows it. The bundled file comes from a run of 400 iterations.

### Extension: PPO learns what the ledger pays

A short PPO run of our own trains the batch cart-pole on the CPU (`helpers.train_ppo`). It uses the agent settings of the Isaac Lab cart-pole task.
The ledger predicts the result. Take an alive weight of -1. Balancing for 300 steps then costs -5.0 (key `ledger.alive_minus_one`).
Leaving the track after 30 steps costs only -0.517.

![Two PPO runs: the reference weights and an alive weight of -1](figures/lesson10_ppo.png)

| Run, 200 iterations, 64 cart-poles | Mean return | Mean episode length |
|---|---|---|
| Reference weights | 4.952 | 300.0 steps |
| Random actions, reference weights | -17.70 | 289.0 steps |
| Alive weight -1 | -1.394 | 60.9 steps |

The values come from key `extension.ppo`. With the reference weights the policy balances until the time-out. With an alive weight of -1 it learns to push the cart off the track.
PPO results differ between CPU models. In the earlier job 26042452, with 150 iterations on another CPU, the balancing episodes lasted 272.9 steps on average.
So `test_ext_ppo_learns_what_the_ledger_pays` compares the two runs and the random baseline, not exact values.

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| In which order does one step call the endings, the rewards and the reset? | Lesson 11 (the success rule) and lesson 12 (the simulator clock) |
| How do you find the behavior that a reward pays most, before training? | Lesson 11 (the milestones of the vial task) |
| Why does a time-out need a bootstrap, and what does rsl_rl use for it? | Lesson 14 (episodes of a real robot) |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Isaac Lab, Cartpole Training | Training with 4,096 environments, TensorBoard and W&B | Isaac Lab training runs on a GPU. The extension trains 64 cart-poles of our own on the CPU. |
| Isaac Lab, Manager-Based Workflows | The generated project and its physics backends | The project generator needs an Isaac Lab checkout. The oracle test reads the step of the Isaac Lab source instead. |
| Isaac Lab, Train a Teacher Policy | The PPO teacher of the vial task with 4,096 environments | A GPU run of Isaac Lab. The ledger uses scripted reward values of our own. |
| Newton course, Training and Playback | The Franka cube training and playback | The project download is not part of the private copy, and playback needs Kit or a viewer |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `env_step(env, actions)` | Ex 1 | `(obs, reward, terminated, truncated, extras)` |
| `ledger(raw, weights, step_dt)` | Ex 2 | `{term: contribution, "total": return}` |
| `logged_rates(contributions, max_episode_s)` | Ex 2 | `{term: rate}` |
| `return_from_rates(rates, max_episode_s)` | Ex 2 | `float` |
| `break_even_weight(raw_a, raw_b, weights, term, step_dt)` | Ex 2 | `float`, `inf` if no weight equalizes |
| `advantages(rewards, values, terminated, truncated, last_values, gamma, lam, timeout_mode, final_values)` | Ex 3 | `(advantages, returns)`, arrays `(T, ...)` |
| `episode_steps(episode_s, physics_dt, decimation)` | Extension | `int` |
| `checkpoint_names(iterations, interval, start=0)` | Extension | `list[str]` |

Public helpers for later lessons. Load them with `course.sibling("10", "helpers")`:

| Name | Signature | Contract |
|---|---|---|
| `ToyEnv` | `ToyEnv(num_envs=8, seed=0, physics_dt=1/120, decimation=2, episode_length_s=5.0, ...)` | Batch cart-pole with the manager methods; `calls` records the order |
| `physics_step` | `physics_step(state, effort, dt, p=CARTPOLE) -> state` | Semi-implicit Euler step, equal to MuJoCo's Euler integrator |
| `isaac_lab_step_order` | `isaac_lab_step_order(decimation=1) -> list[str]` | The call order of `ManagerBasedRLEnv.step`, read from the Isaac Lab source |
| `rsl_rl_returns` | `rsl_rl_returns(rewards, values, dones, time_outs, last_values, gamma, lam) -> dict` | Returns and advantages of rsl_rl 5.5.1 |
| `train_ppo` | `train_ppo(weights=None, iterations=150, num_envs=64, seed=42, m=module) -> dict` | A small CPU PPO on `ToyEnv` |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 10` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 10 advantages` | Prints our solution of one function |
| `pixi run --frozen -e pora python physical_ai/lesson10_rl_environment/run.py` | Writes the figures and `results.json` of our solution |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 10` | `DONE`: 22 passed in 96.9 s (job 26042765) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 10` | `OPEN`: 21 open, 1 passed, 0 failed (job 26042765) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 10` | 5 PNG files and `results.json`; `run.py` 91.0 s (job 26042765) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 10` | 13 references, every fact on its page |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 10` | 0 findings |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 10` | 0 errors |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="09 10 11" slurms/physical_ai.sh` | Job 26042765: status 0 (all rows above) |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson10_rl_environment/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson10_rl_environment/README.md` | 0 errors |

| Not tested | Reason |
|---|---|
| The real Isaac Lab cart-pole environment | It needs the cart-pole USD and a physics backend of Isaac Lab. The order test reads the source instead. |
| The SO-101 reward terms in a simulation | The ledger uses scripted raw values. A teacher run of Isaac Lab needs a GPU. |
| PPO with 4,096 environments | The extension trains 64 cart-poles on one CPU core. |
| Exact PPO numbers on another CPU model | PPO results differ between CPU models; the README gives those of job 26042765 |
