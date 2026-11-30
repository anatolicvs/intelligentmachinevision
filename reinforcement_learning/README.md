# Reinforcement Learning Laboratory

## Overview

This folder is a laboratory for reinforcement learning (RL) on robots.
Here you build each algorithm by hand, you check your code against the paper, and you try new ideas.
A new idea counts only when it beats the baseline over several random seeds on the simulated arm.

Analogy: a chemistry laboratory. First you repeat known reactions. Then you learn why they work.
Then you change one ingredient and measure what happens, with a control sample next to it.

| Stage | Your question | What you do | Where |
|---|---|---|---|
| 1. Learn | How does the algorithm work? | Write four algorithms by hand in PyTorch. | `exercises/` |
| 2. Understand | Does my code do what the paper says? Why does it behave this way? | Test your code against the equations of the paper. Run controlled experiments over seeds. | `tests/`, `rl/ppo_reference.py`, [`experiments/`](experiments/README.md), [`offline_rl/`](offline_rl/README.md) |
| 3. Develop | Is my new idea better than the baseline? | Write a variant of an agent. Run baseline and variant in one grid on Slurm. Decide with the seed statistics. | `algorithms/`, [`experiments/`](experiments/README.md) |

```mermaid
flowchart LR
    L["1. Learn<br/>write the algorithm<br/>(exercises/)"] --> U["2. Understand<br/>tests against the paper,<br/>sweeps over seeds"]
    U --> O["Observation<br/>a measured surprise"]
    O --> H["Hypothesis<br/>with a number that<br/>can refute it"]
    H --> V["3. Develop<br/>smallest change:<br/>a variant in algorithms/"]
    V --> T["Tests: special case<br/>equals the baseline"]
    T --> G["Grid on Slurm:<br/>baseline and variant,<br/>same seeds"]
    G --> D{"Better than the<br/>seed spread?"}
    D -- "yes or no: write it down" --> O
```

The four exercises come from Homework 4 of the ETH Zurich robot learning course 2026.
This laboratory keeps their code. It has no deadline, no grading and no submission.
The directory `third_party/` adds the reading, the notebooks and the GPU-scale code for each exercise.

State of the exercise files on 2026-11-28:

| File | State |
|---|---|
| `exercises/ex1_mdp.py` | 7 open blocks. A script stops with `NotImplementedError` until you complete them. |
| `exercises/ex2_dqn.py`, `ex3_ppo.py`, `ex4_sac.py` | Working code stands under each `TODO` mark. To practice, delete it and write it again. The tests tell you if your version is right. |

| Exercise | Algorithm | Environment | File |
|---|---|---|---|
| 1 | Policy iteration, value iteration | Cliff Walking, 48 states | `exercises/ex1_mdp.py` |
| 2 | DQN | CartPole, 4-D state, 2 actions | `exercises/ex2_dqn.py`, `exercises/ex2_dqn_config.py` |
| 3 | PPO | SO-100 arm, end-effector tracking | `exercises/ex3_ppo.py`, `exercises/ex3_ppo_config.py` |
| 4 | SAC | SO-100 arm, end-effector tracking | `exercises/ex4_sac.py`, `exercises/ex4_sac_config.py` |

| Term | Meaning in this document |
|---|---|
| course root | `repository root` |
| RL directory | `reinforcement_learning` |
| agent | The class that you complete in one exercise file. |
| policy | The network that maps an observation to an action. |
| checkpoint | One saved agent: `iter_N.pt` or `dqn_cartpole.pth`. |
| run directory | `logs/ppo/YY_MM_DD_HH_MM_SS_model` or `logs/sac/YY_MM_DD_HH_MM_SS_model`. |
| digest | One file in `third_party/_digests/` that explains one repository or one book chapter. |
| PoRA | The book "Principles of Robot Autonomy", <https://porabook.com/book/>. |
| playground | The repository `third_party/mujoco_playground`. |
| baseline | The known algorithm that a new idea must beat, for example the PPO of exercise 3. |
| variant | A changed copy of a baseline agent: one class in `algorithms/`. |
| seed | The start value of the random numbers. One seed gives one run. Three seeds or more give a mean and a spread. |
| grid | All combinations of the chosen settings and seeds. The launcher starts one run for each. |

## Core Architecture

```mermaid
flowchart LR
    subgraph Read [Read: third_party]
        R1[PoRA chapters 17 and 18]
        R2[pora-exercises ch17, ch18]
    end
    subgraph Write [Write: this directory]
        E1[ex1: policy and value iteration]
        E2[ex2: DQN]
        E3[ex3: PPO]
        E4[ex4: SAC]
    end
    subgraph Check [Check: pixi environment]
        S[Stable-Baselines3 PPO and SAC]
    end
    subgraph Scale [Scale: third_party]
        P[playground: PPO, SO101PickCube]
        M[mjlab-agility: PPO, Digit V3]
    end
    R1 --> E1
    R2 --> E1
    R2 --> E2
    E1 --> E2 --> E3 --> E4
    E3 --> S
    E4 --> S
    E3 --> P --> M
```

| Path | Content |
|---|---|
| `exercises/` | The four agents with `TODO` blocks, and one config file for exercises 2, 3 and 4. |
| `envs/` | `grid_world.py`, `cartpole_wrapper.py`, `so100_rl_env.py`, `so100_mdp_utils.py`. |
| `rl/` | Given code: networks, buffers, common functions. `ppo_reference.py`: the PPO paper as small functions. |
| `tests/` | Your code against the papers: `test_ppo_paper.py`, `test_ppo_kl_stop.py`. |
| `algorithms/` | New variants. The worked example: `ppo_kl_stop.py`. |
| `experiments/` | The launcher for grids of runs over settings and seeds, with a Slurm backend and a plotter. |
| `offline_rl/` | Learning from a fixed dataset: fitted Q-iteration and CQL. |
| `scripts/` | One script to train and one script to evaluate each agent. |
| `assets/mujoco/` | The SO-100 model: `so100_pos_ctrl.xml`, `so100_torque_ctrl.xml`. |
| `logs/` | Output of the scripts. The first run creates it. |
| `../slurms/course_rl.sh` | The Slurm script that trains one agent on a GPU node. |
| `../slurms/rl_experiment_grid.sh` | One array task per run of a grid. The launcher submits it. |
| `../slurms/offline_rl_lab.sh` | Tests and all experiments of `offline_rl/`. |
| `../pixi.toml` | The environment of all course directories. |

### Third-party map

Each row links one exercise to its material in `third_party/`. Read the digest before you open the repository.

| Exercise | Read | Practice first | Compare or scale |
|---|---|---|---|
| 1 | [decision-making](../third_party/_digests/pora/decision-making.md), [reinforcement-learning](../third_party/_digests/pora/reinforcement-learning.md) sections 18.1 and 18.2 | `pora-exercises/ch18/policy_iteration.ipynb`, `ch17/exercises/markovian_drone.ipynb` | none |
| 2 | [reinforcement-learning](../third_party/_digests/pora/reinforcement-learning.md) section 18.5.1 | `pora-exercises/ch18/exercises/widget_sales.ipynb`, `cartpole_balance.ipynb` | `CartpoleBalance` in the [playground](../third_party/_digests/mujoco_playground.md) |
| 3 | [reinforcement-learning](../third_party/_digests/pora/reinforcement-learning.md) section 18.5.2, the PPO and GAE papers | `pora-exercises/ch18/exercises/advantage_actor_critic.ipynb` | Stable-Baselines3 PPO, `SO101PickCube` in the playground, [mjlab-agility](../third_party/_digests/mjlab-agility.md) |
| 4 | The SAC paper | none | Stable-Baselines3 SAC |

| Fact | Consequence |
|---|---|
| PoRA chapter 18 stops at A2C and Dyna-Q. | Read the papers for PPO, GAE and SAC. |
| The DQN in PoRA has no target network. | Exercise 2 adds one. Question 2 of that exercise asks why. |
| The playground trains PPO with `rsl-rl-lib` on thousands of GPU worlds. | Exercise 3 trains one CPU MuJoCo world. The loss terms are the same. |
| The playground has the SO-101 arm. This directory has the SO-100 arm. | A checkpoint of one arm does not run on the other arm. |
| `mujoco_menagerie/trs_so_arm100` is the upstream SO-100 model. | The live viewer shows it without an install. See the Quickstart. |

The guide for all repositories is [third_party/NAVIGATION.md](../third_party/NAVIGATION.md). Exercises 1 to 4 are stage 6 of its learning path. The playground is stage 7.

## Prerequisites

| Item | Value |
|---|---|
| Environment tool | `pixi`. Do not create a `venv`. Do not use `pip install -r requirements.txt`. |
| pixi on Maxwell | `module load maxwell pixi` |
| Environment file | `pixi.toml` |
| Python | 3.12 |
| Packages | torch 2.14.0+cu130, mujoco 3.5.0, gymnasium 1.2.3, stable-baselines3 2.9.0 |
| GPU | A100, L40S, H100 or H200. Not necessary for exercises 1 and 2. |
| GPU to avoid | V100. This torch build has no kernels for it. |
| Notebooks | `git submodule update --init --depth 1 third_party/pora-exercises` from the course root. |

`requirements.txt` stays in the directory as a record of the original course setup. The pixi environment contains each of its packages.

The login node `the cluster login node` has V100 GPUs. A training script there stops with `CUDA error: CUBLAS_STATUS_ARCH_MISMATCH`.
Set `CUDA_VISIBLE_DEVICES=""` on that node. The script then uses the CPU.

## Quickstart

### 1. Activate pixi

```bash
module load maxwell pixi
cd reinforcement_learning
pixi run python --version
```

`pixi run` finds `pixi.toml` in the course root. It keeps the RL directory as the working directory.
Start each later command with `pixi run`.

### 2. Run the smoke tests

```bash
module load maxwell pixi
cd repository root
pixi run rl-smoke-a
pixi run rl-smoke-b
```

| Task | Checks | Expected output |
|---|---|---|
| `rl-smoke-a` | Cliff Walking and CartPole (exercises 1 and 2) | `OK ex1/ex2: 48 (4,) float` |
| `rl-smoke-b` | MuJoCo and the SO-100 environment (exercises 3 and 4) | `OK ex3/ex4: (19,)` and one reward. The reward changes with each run. |

### 3. Look at the arm in the browser

Open the SO-100 model in the MuJoCo live viewer:

<https://live.mujoco.org/?model=github:google-deepmind/mujoco_menagerie/main/trs_so_arm100/scene.xml>

The live viewer runs physics only. It cannot run a policy.

### 4. Complete and run one exercise

1. Read the digest in the "Read" column of the third-party map.
2. Do the notebook in the "Practice first" column.
3. Complete the `TODO` blocks of the exercise file. The section API/Interface lists them.
4. Run the commands of the exercise.

```bash
module load maxwell pixi
cd reinforcement_learning
export CUDA_VISIBLE_DEVICES=""
pixi run python scripts/run_policy_iteration.py --slip_chance 0.01
pixi run python scripts/run_value_iteration.py --slip_chance 0.01
pixi run python scripts/train_dqn.py
pixi run python scripts/eval_dqn.py
```

### 5. Train PPO or SAC on a GPU node

```bash
cd repository root
sbatch --export=ALL,ALGO=ppo slurms/course_rl.sh
sbatch --export=ALL,ALGO=sac slurms/course_rl.sh
```

`ALGO` is `dqn`, `ppo` or `sac`. The job writes to `reinforcement_learning/logs/$ALGO/`.
The job log is `logs/course_rl_JOBID.out`.
Add `--partition=hpcgwgpu` when the partition `maxgpu` is full.

### 6. Inspect and evaluate

```bash
module load maxwell pixi
cd reinforcement_learning
pixi run tensorboard --logdir logs --port 6006
```

Forward port 6006 with `ssh -L 6006:localhost:6006`. Then open `http://localhost:6006`.

```bash
module load maxwell pixi
cd reinforcement_learning
pixi run python scripts/eval_ppo.py
pixi run python scripts/eval_sac.py
```

Each script loads the newest checkpoint of the newest run directory.

### 7. Go to GPU-scale PPO

Do this step after exercise 3. It trains the playground PPO on the SO-101 pick task with five seeds:

```bash
cd repository root
sbatch --array=0-4 --export=ALL,ENV_NAME=SO101PickCube slurms/playground_rl.sh
```

The Quickstart of [third_party/NAVIGATION.md](../third_party/NAVIGATION.md) has the install, the viewers and the sim-to-sim check.

## API/Interface

### Scripts

Run each script from the RL directory with `pixi run python`.

| Script | Options | Output |
|---|---|---|
| `scripts/run_policy_iteration.py` | `--slip_chance` (default 0.0) | `logs/mdp/policy_iteration_values_slip_*.png`, `policy_iteration_policy_slip_*.png` |
| `scripts/run_value_iteration.py` | `--slip_chance` (default 0.0) | `logs/mdp/value_iteration_values_slip_*.png`, `value_iteration_policy_slip_*.png` |
| `scripts/train_dqn.py` | none | `logs/dqn/models/dqn_cartpole.pth`, `logs/dqn/results/dqn_training_curve.png` |
| `scripts/eval_dqn.py` | `--model_path`, `--num_eval_episodes` (50), `--success_threshold` (475.0), `--play`, `--record_video` | Evaluation summary on the terminal. |
| `scripts/train_ppo.py` | none | Run directory in `logs/ppo/` with `iter_N.pt` and TensorBoard events. |
| `scripts/eval_ppo.py` | `--model_path`, `--num_eval_episodes` (20), `--play` | Evaluation summary on the terminal. |
| `scripts/train_sac.py` | none | Run directory in `logs/sac/` with `iter_N.pt` and TensorBoard events. |
| `scripts/eval_sac.py` | `--model_path`, `--num_eval_episodes` (20), `--play` | Evaluation summary on the terminal. |

The training scripts take no options. Set hyperparameters in the config file of the exercise.
`--play` opens a window, thus it needs a display. `--play` and `--record_video` cannot run together.
On macOS, run `--play` with `mjpython` in place of `python`.

### Configuration

| File | Key | Value | Note |
|---|---|---|---|
| `exercises/ex2_dqn_config.py` | `lr` | `1e-3` | Tune. |
| `exercises/ex2_dqn_config.py` | `epsilon` | `0.03` | Tune. |
| `exercises/ex2_dqn_config.py` | `target_update` | `10` | Tune. |
| `exercises/ex2_dqn_config.py` | `hidden_dim` | `128` | Tune. |
| `exercises/ex2_dqn_config.py` | `num_episodes` | `500` | Fixed. |
| `exercises/ex3_ppo_config.py` | `total_iterations` | `500` | One iteration is `n_steps` = 2048 environment steps. |
| `exercises/ex3_ppo_config.py` | `clip_ratio` | `0.2` | |
| `exercises/ex3_ppo_config.py` | `gae_lambda` | `0.95` | |
| `exercises/ex3_ppo_config.py` | `target_kl` | `0.01` | The agent adapts the learning rate to this value. |
| `exercises/ex4_sac_config.py` | `learning_start_steps` | `1000` | Uniform random actions fill the replay buffer first. |
| `exercises/ex4_sac_config.py` | `train_freq`, `gradient_steps` | `500`, `200` | 200 gradient steps after each 500 environment steps. |
| `exercises/ex4_sac_config.py` | `target_entropy` | `None` | The agent sets the default. |
| all three | `seed` | `0`, `42`, `42` | Change it for each run of a seed comparison. |

### Exercise 1: dynamic programming in Cliff Walking

The agent starts at the bottom-left cell. The goal is the bottom-right cell. The cliff is between them.
The environment executes the selected action with probability `1 - slip_chance`.
With probability `slip_chance` it executes a different action, selected uniformly at random.
A move beyond the grid border keeps the agent in its state.

| Event | Reward | Episode ends |
|---|---|---|
| Each step | -1 | No |
| Fall into the cliff | -100 | Yes |
| Reach the goal | -1 | Yes |

<p align="center">
  <img src="assets/imgs/CliffWalking.png" width="500"/>
</p>
<p align="center">
  <em>Figure 1-1: Cliff Walking environment (AI-generated)</em>
</p>

<p align="center">
  <img src="assets/imgs/policy_iteration.png" width="500"/>
</p>
<p align="center">
  <em>Figure 1-2: Policy iteration</em>
</p>

<p align="center">
  <img src="assets/imgs/value_iteration.png" width="500"/>
</p>
<p align="center">
  <em>Figure 1-3: Value iteration</em>
</p>

| Class in `exercises/ex1_mdp.py` | Method with a `TODO` block | Task |
|---|---|---|
| `PolicyIteration` | `policy_evaluation` | The value update for each state, and the convergence check. |
| `PolicyIteration` | `policy_improvement` | The Q-values of all actions in each state. |
| `PolicyIteration` | `policy_iteration` | The main loop. |
| `ValueIteration` | `value_iteration` | The value update, and the convergence check. |
| `ValueIteration` | `get_policy` | The greedy policy from the Q-values. |

Both methods must converge to the same optimal policy.
Run both scripts with `--slip_chance` 0.0, 0.01 and 0.2. Compare the six policy images.

Questions to answer in your own words (teach-back):

1. What is the difference between the update procedures of policy iteration and value iteration?
2. What occurs if the discount factor `gamma` is near 0 or near 1?
3. How does a larger `slip_chance` change the optimal policy?
4. Why does the agent behave more conservatively when the slip probability increases?

The digest [reinforcement-learning](../third_party/_digests/pora/reinforcement-learning.md) gives both update equations in results 6 to 9.

### Exercise 2: DQN on CartPole

A table cannot store a continuous state space. DQN replaces the table with a network.

<p align="center">
  <img src="assets/gifs/cartpole.gif" width="500"/>
</p>
<p align="center">
  <em>Figure 2-1: CartPole environment</em>
</p>

| State index | Description | Range |
|---|---|---|
| 0 | Cart position | [-2.4, 2.4] |
| 1 | Cart velocity | (-inf, inf) |
| 2 | Pole angle | About [-41.8°, 41.8°] |
| 3 | Pole angular velocity | (-inf, inf) |

| Action | Description |
|---|---|
| 0 | Push the cart to the left. |
| 1 | Push the cart to the right. |

The reward is +1 at each step. The episode ends when the pole falls, the cart leaves the track or the step limit comes.

| DQN component | Function |
|---|---|
| Q-learning update | It learns from the Bellman equation. |
| Experience replay | Random mini-batches break the correlation between samples. |
| Target network | A slowly updated copy of the network makes the target stable. |

<p align="center">
  <img src="assets/imgs/DQN.png" width="500"/>
</p>
<p align="center">
  <em>Figure 2-2: Deep Q-Network (DQN)</em>
</p>

| Class in `exercises/ex2_dqn.py` | Method with a `TODO` block | Task |
|---|---|---|
| `ReplayBuffer` | `add` | Append one transition. |
| `QNet` | `forward` | The forward pass. |
| `DQN` | `take_action` | Epsilon-greedy action selection. |
| `DQN` | `update` | The TD target `q_targets`. |

Then tune `lr`, `epsilon`, `target_update` and `hidden_dim` in `exercises/ex2_dqn_config.py`.
The default success threshold of `eval_dqn.py` is a mean return of 475.

Questions to answer in your own words (teach-back):

1. Why is experience replay important in DQN?
2. What is the function of the target network? How does it make training more stable?
3. What is Double DQN? How does it decrease the overestimation bias of DQN?

Sources: the [DQN paper](https://arxiv.org/abs/1312.5602) and the [Double DQN paper](https://arxiv.org/abs/1509.06461).

### Exercises 3 and 4: the SO-100 tracking task

PPO is on-policy. SAC is off-policy. Both agents use the same environment, reward and evaluation.
The policy moves the end-effector to a target position. One episode is 3 s long.

| Observation index | Dimension | Description |
|---|---|---|
| 0–5 | 6 | Joint positions (`qpos`) |
| 6–8 | 3 | End-effector position, base frame |
| 9–12 | 4 | End-effector orientation quaternion, base frame |
| 13–15 | 3 | Target position, base frame |
| 16–18 | 3 | Position error: target minus end-effector, base frame |

The action is a 6-D vector in the range [-1, 1].
`process_action` in `envs/so100_mdp_utils.py` maps each component linearly to the position range of its joint.

| Joint index | Joint name | Axis | Range (rad) |
|---|---|---|---|
| 0 | Rotation | Y | [−1.92, 1.92] |
| 1 | Pitch | X | [−3.32, 0.174] |
| 2 | Elbow | X | [−0.174, 3.14] |
| 3 | Wrist_Pitch | X | [−1.66, 1.66] |
| 4 | Wrist_Roll | Y | [−2.79, 2.79] |
| 5 | Jaw | Z | [−0.174, 1.75] |

The evaluation scripts print this summary. The numbers are an example from the course text:

```
===== Evaluation Summary =====
Number of episodes   : 20
Mean return          : 60.058
Std return           : 12.936
Min return           : 21.256
Max return           : 69.988
Median return        : 65.168
Mean length          : 30.00
Std length           : 0.00
Mean tracking error  : 0.015097
Std tracking error   : 0.015067
Min tracking error   : 0.003123
Max tracking error   : 0.064921
```

### Exercise 3: PPO

Sources: the [PPO paper](https://arxiv.org/abs/1707.06347) and the [GAE paper](https://arxiv.org/abs/1506.02438).

| Method of `PPOAgent` in `exercises/ex3_ppo.py` | Task |
|---|---|
| `select_action` | Sample the action, clip it, get the log-probability, the mean, the std and the value. |
| `compute_kl_mean` | The KL divergence between the old and the new Gaussian policy. |
| `compute_surrogate_loss` | The clipped surrogate objective. |
| `compute_value_loss` | The value loss with clipping. |
| `compute_entropy_loss` | The entropy loss. |
| `update` | One update step of the actor and the critic. |

Questions to answer in your own words (teach-back):

1. Why does PPO clip the probability ratio and not constrain the KL divergence directly, as TRPO does?
2. What goes wrong without the clipping?
3. PPO discards the collected data after each update. Why can it not use old rollouts for more gradient steps?
4. What does the GAE parameter λ control? What occurs at λ = 0 and at λ = 1?

Third-party steps after your PPO trains:

1. Train the Stable-Baselines3 PPO on `SO100RLEnv` with the same step budget. The pixi environment contains the package.
2. Compare the two agents over 5 seeds. One seed proves nothing.
3. Read `rsl_rl` in the playground digest. Find your six methods in its PPO.
4. Train `SO101PickCube` with step 7 of the Quickstart.

### Exercise 4: SAC

Source: the [SAC paper](https://arxiv.org/abs/1812.05905). This implementation adds two items to the paper:

1. Automatic temperature tuning is on by default.
2. The first `learning_start_steps` = 1000 environment steps use uniform random actions.

| Method of `SACAgent` in `exercises/ex4_sac.py` | Task |
|---|---|
| `sample_action` | Sample an action from the actor. |
| `compute_critic_loss` | The Bellman target and the critic loss. |
| `compute_actor_loss` | The actor objective. |
| `compute_alpha_loss` | The temperature loss. |
| `soft_update_targets` | The soft update of the target critics. |
| `update` | One update step of the actor, the critics and the temperature. |

Questions to answer in your own words (teach-back):

1. SAC adds an entropy bonus to the reward. What are the benefits?
2. SAC squashes actions through tanh. Why does this make a log-probability correction necessary?
3. What occurs when the policy entropy is above the target? What occurs when it is below?
4. Compare the update-to-data ratio of SAC and PPO. The ratio is gradient steps divided by environment steps.
5. What are the advantages and disadvantages of on-policy and off-policy algorithms?

## Stage 2: understand

Your agent runs. Now prove that it is the algorithm of the paper, and watch it under controlled changes.
Analogy: you built a clock. Now you open it, compare each wheel with the drawing, and change one wheel to see its effect.

| Lesson | What you learn | Run |
|---|---|---|
| [`tests/test_ppo_paper.py`](tests/test_ppo_paper.py) | Exercise 3 against the equations of the PPO paper and against Stable-Baselines3. Digest: [`ppo.md`](../third_party/_digests/ppo.md). | `pixi run --frozen python -m pytest -q tests/test_ppo_paper.py` |
| [`rl/ppo_reference.py`](rl/ppo_reference.py) | Each equation of the paper as one small function. | The tests import it. |
| [`experiments/`](experiments/README.md) | Grids over settings and seeds, one Slurm array task for each run, plots with a seed band. | `pixi run --frozen python -m experiments.run ppo --clip_ratio 0.1 0.2 0.3 --seed 0 10 20 --backend slurm` |
| [`offline_rl/`](offline_rl/README.md) | Learning from a fixed dataset: why fitted Q-iteration overestimates, and how CQL repairs it. 5 seeds. | `sbatch slurms/offline_rl_lab.sh` from the course root |

The sweep of [`experiments/README.md`](experiments/README.md) section 13 gave the surprise that starts stage 3.
With `clip_ratio` 0.3 the PPO of exercise 3 learns almost nothing.
At 1.0 million steps its return is 8.5. With 0.2 the return is 33.4.

## Stage 3: develop a new algorithm

This section is one complete worked example. It has a wrong first idea in it. That is the normal case.
Read it as a protocol that you can copy for your own idea.

```mermaid
flowchart TD
    O["Observation<br/>clip 0.3: return 8.5, not 33.4"] --> H1["Hypothesis 1<br/>the step-size rule is the cause;<br/>a KL stop repairs it"]
    H1 --> V["Variant<br/>algorithms/ppo_kl_stop.py<br/>one method changed"]
    V --> T["Tests<br/>special case equals the baseline"]
    T --> G1["Grid 1 on Slurm<br/>2 agents x 2 clips x 3 seeds"]
    G1 --> R1{"Better than<br/>the seed spread?"}
    R1 -- "no: worse in both cases" --> D["Diagnosis from the logs<br/>the KL limit acts below the<br/>KL scale of the clip range"]
    D --> H2["Hypothesis 2<br/>a matched target_kl<br/>removes the collapse"]
    H2 --> G2["Grid 2 on Slurm<br/>3 settings x 3 seeds"]
    G2 --> R2{"Prediction<br/>correct?"}
    R2 -- "yes: 8.2 becomes 39.7" --> W["Write down what is proven<br/>and what is open"]
```

### Step 1: the observation

The course PPO has two brakes on the size of one policy update.

| Brake | Where | What it does |
|---|---|---|
| Clip range `clip_ratio` ($`\epsilon`$) | [`exercises/ex3_ppo.py:173`](exercises/ex3_ppo.py), paper Eq. 7 | A sample gives no gradient when its probability ratio is outside $`[1-\epsilon, 1+\epsilon]`$ on the favored side. |
| Step-size rule with `target_kl` | [`exercises/ex3_ppo.py:142`](exercises/ex3_ppo.py) | After each minibatch: KL above 2 x `target_kl` divides the Adam step by 1.5. The floor is 1e-5. |

With `clip_ratio` 0.3 the Adam step is at the floor in 67 % of the iterations ([`experiments/README.md`](experiments/README.md) section 13).

### Step 2: hypothesis 1 and the variant

Hypothesis 1: the step-size rule causes the collapse. A different KL brake removes it and costs nothing at clip 0.2.
The different brake keeps the Adam step fixed. It stops the updates of a rollout when the KL is above 1.5 x `target_kl`.
This is the rule of Stable-Baselines3 (`stable_baselines3/ppo/ppo.py:263-268`).

The variant is one class with one changed method: [`algorithms/ppo_kl_stop.py`](algorithms/ppo_kl_stop.py).
A variant must pass one test before it gets compute time: in a special case it equals the baseline.

| Test in [`tests/test_ppo_kl_stop.py`](tests/test_ppo_kl_stop.py) | What it proves |
|---|---|
| `test_without_a_kl_limit_the_variant_is_plain_fixed_step_ppo` | With no KL limit, variant and baseline give the same network weights. |
| `test_a_small_kl_limit_stops_the_updates_early_and_keeps_the_step_size` | The new brake acts, and the step size does not change. |
| `test_the_stop_statistic_is_the_sb3_approximate_kl` | The KL estimate is the one of Stable-Baselines3. |

### Step 3: grid 1 and its result

One command starts baseline and variant with the same seeds. Each run is one Slurm array task (array 26013642, 12 tasks).

```bash
cd reinforcement_learning
pixi run --frozen python -m experiments.run ppo --exp_name ppo_kl_stop_vs_ppo --agent ppo ppo_kl_stop \
    --clip_ratio 0.2 0.3 --seed 0 10 20 --total_iterations 489 --cpu 1 --dt \
    --backend slurm --sbatch_args "--time=01:30:00 --constraint=EPYC"
```

Result at 1.0 million steps. Each value is the mean of 3 seeds, plus or minus one standard deviation.
Each seed value is the mean of the last 50 iterations.

| Agent | `clip_ratio` | Training return | Tracking error | Updates for each rollout (of 20) |
|---|---|---|---|---|
| PPO, step-size rule (baseline) | 0.2 | 32.7 ± 0.9 | 11.0 ± 1.3 mm | 20 |
| PPO, KL stop (variant) | 0.2 | 15.1 ± 2.2 | 40.5 ± 12.6 mm | 8.1 |
| PPO, step-size rule (baseline) | 0.3 | 8.2 ± 0.2 | 63.8 ± 4.6 mm | 20, with the step at the floor in 66 % of the iterations |
| PPO, KL stop (variant) | 0.3 | 6.4 ± 0.1 | 74.1 ± 3.3 mm | 2.8 |

Hypothesis 1 is false in both parts. The variant does not remove the collapse, and at clip 0.2 it costs half of the return.
Write a negative result down with the same care as a positive one. It stops you from testing the same idea again.

### Step 4: the diagnosis

The logs show where the variant loses: it stops after 2.8 of 20 updates at clip 0.3.
One more fact is free of confounders. For one seed, the runs with clip 0.2 and clip 0.3 start equal: same first policy, same first rollout.
On this same data the variant makes all 20 updates with clip 0.2. With clip 0.3 it stops after 5 updates.
This is true for all 3 seeds.
So the clip range sets how far the KL can go. A wider clip lets the KL pass the limit sooner.

How far? A short calculation (ours) gives the scale. For a small change, KL is about one half of the mean of $`(\log r)^2`$.
The clip stops a sample near $`\vert\log r\vert= \epsilon`$. If many samples reach this edge, the KL is about $`\epsilon^2 / 2`$.

```math
\mathrm{KL}(\pi_{\text{old}} \,\Vert\, \pi_{\text{new}}) \approx \tfrac{1}{2}\,\mathbb{E}_{\text{old}}\big[\textcolor{#c05192}{(\log r)^2}\big] \approx \frac{\textcolor{#7d6cc4}{\epsilon}^2}{2}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{(\log r)^2} &\quad \textcolor{#c05192}{\textbf{squared log ratio}\text{: new over old action probability}}
\\ \textcolor{#7d6cc4}{\epsilon} &\quad \textcolor{#7d6cc4}{\textbf{clip range}\text{: sets the edge where samples stop}}
\end{aligned}
```

| `clip_ratio` | KL scale of the clip range, $`\epsilon^2/2`$ | Step-size rule acts at 2 x 0.01 | KL stop acts at 1.5 x 0.01 |
|---|---|---|---|
| 0.2 | 0.020 | 0.020: at the scale | 0.015: below the scale |
| 0.3 | 0.045 | 0.020: far below the scale | 0.015: far below the scale |

The course default (0.2 and 0.01) is a matched pair. With 0.3 the KL brake acts long before the clip does.
The brake then removes most of the update: by a tiny step (baseline) or by an early stop (variant).
The functions are `kl_at_clip_boundary` and `matched_target_kl` in [`rl/ppo_reference.py`](rl/ppo_reference.py). Two tests check them.

### Step 5: hypothesis 2 and grid 2

Hypothesis 2: the collapse is a mismatch of the two brakes. A `target_kl` at the KL scale of the clip range removes it.
The prediction has a number that can refute it.
With clip 0.3 and a matched `target_kl`, the return must reach the level of clip 0.2.

```bash
pixi run --frozen python -m experiments.run ppo --exp_name ppo_c03_kl0225 --agent ppo --clip_ratio 0.3 \
    --target_kl 0.0225 --seed 0 10 20 --total_iterations 489 --cpu 1 --dt \
    --backend slurm --sbatch_args "--time=01:30:00 --constraint=EPYC"
```

The two other grids use `--agent ppo_kl_stop` with `--clip_ratio 0.3 --target_kl 0.03` and with `--clip_ratio 0.2 --target_kl 0.0133`.
Slurm arrays: 26014211, 26014217, 26014221. Report: `pixi run --frozen python -m algorithms.kl_brakes_report`.

![PPO: the clip range and the KL limit](algorithms/figures/kl_brakes.png)

Figure: mean of 3 seeds, band of one standard deviation, moving average over 15 iterations.
Right panel: one point for each setting. Left of 1, the KL brake acts below the KL scale of the clip range.
All numbers: [`algorithms/figures/kl_brakes.json`](algorithms/figures/kl_brakes.json).

| Agent | `clip_ratio` | `target_kl` | Training return | Tracking error | Updates (of 20) |
|---|---|---|---|---|---|
| PPO, step-size rule | 0.3 | 0.01 | 8.2 ± 0.2 | 63.8 ± 4.6 mm | 20, step at the floor in 66 % |
| PPO, step-size rule | 0.3 | 0.0225, matched | **39.7 ± 0.7** | **9.3 ± 0.7 mm** | 20, step at the floor in 0 % |
| PPO, KL stop | 0.3 | 0.01 | 6.4 ± 0.1 | 74.1 ± 3.3 mm | 2.8 |
| PPO, KL stop | 0.3 | 0.03, matched | 29.7 ± 0.7 | 16.3 ± 1.5 mm | 15.5 |
| PPO, KL stop | 0.2 | 0.01 | 15.1 ± 2.2 | 40.5 ± 12.6 mm | 8.1 |
| PPO, KL stop | 0.2 | 0.0133, matched | 24.1 ± 0.4 | 19.0 ± 1.9 mm | 12.8 |

### Step 6: what is proven and what is open

| Statement | State | Evidence |
|---|---|---|
| A KL stop in place of the step-size rule repairs clip 0.3. | False. | 6.4 against 8.2. |
| The collapse at clip 0.3 comes from a KL brake that acts below the KL scale of the clip range. | Supported. | A matched `target_kl` lifts the return from 8.2 to 39.7. The seed spread is 0.7. |
| The same holds for the variant. | Supported. | 6.4 becomes 29.7 (clip 0.3). 15.1 becomes 24.1 (clip 0.2). |
| The KL stop is better than the step-size rule. | False on this task. | At matched settings: 29.7 against 39.7, and 24.1 against 32.7. |
| The matched `target_kl` is the best `target_kl`. | Not shown. | Clip 0.1 with `target_kl` 0.01 has a brake 4 times above its scale and reaches 41.5 ± 0.7. |
| Clip 0.3 with `target_kl` 0.0225 is better than the course default. | Open. | 39.7 against 32.7 at 1.0 million steps. Not tested: more steps, more seeds, a second task. |

Decision: `ppo_kl_stop` stays in `algorithms/` as the worked example. It does not replace the baseline.
The gain of this cycle is a rule for the hyperparameters: when you change `clip_ratio`, change `target_kl` with it.

Limits of this evidence: one task (SO-100 reach), 3 seeds, 1.0 million steps, one network size.
The $`\epsilon^2/2`$ scale is a rough calculation, not a bound. The test of it here is indirect: the predicted repair worked.

### Your turn: the same protocol for your idea

1. Write the observation with its number and its source (a log file or a plot).
2. Write the hypothesis with a number that can refute it.
3. Make the smallest change: one class in `algorithms/` that inherits from the baseline agent.
4. Register the class in `PPO_AGENTS` in [`experiments/algos.py`](experiments/algos.py). Then `--agent` can select it.
5. Write a test: in a special case, the variant equals the baseline.
6. Start one grid with baseline and variant, the same seeds, and 3 seeds or more.
7. Compare the difference of the means with the seed spread. Read the logs of the losing runs.
8. Write the result in a table like the one of step 6. A false hypothesis is a result.

## Verification

| Check | Command or evidence | Result on 2026-11-13 |
|---|---|---|
| pixi | `pixi --version` after `module load maxwell pixi` | 0.63.2 |
| Packages | `pixi run python -c "import torch, mujoco, gymnasium, stable_baselines3"` | torch 2.14.0+cu130, mujoco 3.5.0, gymnasium 1.2.3, stable-baselines3 2.9.0 |
| Smoke test A | `pixi run rl-smoke-a` | `OK ex1/ex2: 48 (4,) float` |
| Smoke test B | `pixi run rl-smoke-b` | `OK ex3/ex4: (19,)` and one reward. The reward changes with each run. |
| Working directory of `pixi run` | `pixi run python -c "import os; print(os.getcwd())"` in the RL directory | The RL directory. |
| Exercise 1 with open `TODO` blocks | `pixi run python scripts/run_value_iteration.py` | `NotImplementedError: TODO: implement value iteration update`, as expected. |
| V100 limit | `pixi run python scripts/train_dqn.py` on `the cluster login node` | `CUDA error: CUBLAS_STATUS_ARCH_MISMATCH` |

| Open item | State |
|---|---|
| The four exercises | The `TODO` blocks are open. No agent trained. |
| `slurms/course_rl.sh` | Syntax checked. Not submitted. |
| Stable-Baselines3 comparison | No script exists. |
| `pora-exercises` notebooks | Not run in the pixi environment. `advantage_actor_critic.ipynb` needs jax and the `Xvfb` program. |
| `--play` and `--record_video` | Not tested. Off-screen rendering failed on the login node. |

An exercise is complete when its row is true:

| Exercise | Done when |
|---|---|
| 1 | Policy iteration and value iteration give the same policy for `slip_chance` 0.0, 0.01 and 0.2. |
| 2 | `eval_dqn.py` reports a mean return of 475 or more. |
| 3 | Your PPO matches Stable-Baselines3 PPO on the SO-100 task over 5 seeds. |
| 4 | Your SAC gets the tracking error of your PPO with fewer environment steps. |
