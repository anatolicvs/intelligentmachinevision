# Soft-body evaluation: does a simulator rank robot policies like the real robot?

## 1. Overview

A test on a real robot is slow. Someone must put the rope back after each try.
Real2Sim-Eval (Zhang et al., arXiv 2511.04665) moves this test into a simulator that looks and bends like the real scene.
This folder reruns its rope task and its T-block task with the released policies.
Then it compares three success rates: our simulation, the simulation of the paper, and the real robot of the paper.

Think of a flight simulator. It is a fair exam only if good pilots score well in it and weak pilots do not.
Here the pilots are robot policies, and the exam is a rope or a T-shaped block.

<p align="center">
  <img src="assets/flow_softbody-eval.png" alt="Released files go through fetch.py. Policies and the soft twin enter the episodes on the GPU. The success rule scores each episode, then report.py compares with the paper and writes the results." width="920">
</p>

*Read from left to right: a policy meets the soft twin, and each episode gets a pass or a fail.*

| Question | Answer from job 26327037 (`results/softbody_eval.json`) |
|---|---|
| Do we get the simulated rates of the paper? | Our counts differ by 0 to 3 episodes at each of the 10 checkpoints (section 6.1) |
| Does our simulation order the rope checkpoints like the real robot? | Yes: no pair is swapped (MMRV 0). Pearson r is 0.909, bootstrap 95 % 0.533 to 0.975 |
| And the T-block checkpoints? | Nearly: 3,000 and 5,000 steps swap places by one episode (MMRV 0.031). Pearson r is 0.982, 0.612 to 0.997 |
| Is the simulated rate equal to the real rate? | Not always. At 7,000 steps the rope policy wins 19 of 27 for us and 26 of 27 on the real robot |

So use this simulator to choose between checkpoints. Do not read its rate as the real rate.

<p align="center">
  <img src="assets/episodes.png" alt="Four simulated camera frames. Top: a rope on a table, then the gripper has laid it into a clip. Bottom: a T-shaped block, then the same block turned to its goal pose by a pusher." width="720">
</p>

*Left: first frame of an episode. Right: last frame. Every pixel is a rendered splat, not a photo.*

### 1.1 Words used here

| Word | Meaning in everyday words |
|---|---|
| policy | A trained network. Camera pictures go in, the next hand motion comes out |
| checkpoint | A copy of the network, saved after a number of training steps |
| ACT, DP | Two kinds of policy: Action Chunking with Transformers, and Diffusion Policy |
| splat | A set of 3D Gaussians: small soft ellipsoids with a color and an opacity. Rendered together, they look like the scene from any side |
| twin | A copy of a real object inside the simulator |
| PhysTwin | A twin made of small masses and springs. It bends like a rope |
| episode | One try, from the start state to the end of the time limit |
| Wilson interval | A range that holds the true success rate with 95 % confidence |
| Pearson r | 1 means that two lists of rates rise and fall together on a line |
| MMRV | The mean size of ranking mistakes. 0 means the same order as the real robot |

## 2. Core Architecture

### 2.1 Parts

| Part | File | What it does |
|---|---|---|
| Install | `install_env.sh` | Builds the simulator from the submodule `third_party/real2sim-eval` in its own Python environment |
| Fetch | `fetch.py` | Downloads the policies, twins and scans at pinned revisions. It writes a SHA-256 for each file |
| Episodes | `run_eval.py` | Runs one worker process per episode slot, spread over all GPUs. It scores while the episode runs |
| Statistics | `metrics.py` | Wilson and Clopper-Pearson intervals, MMRV, Pearson r with a bootstrap interval |
| Paper counts | `paper_figure.py` | Reads the 52 success counts of Figure 4 from the vector graphics of the paper |
| Report | `report.py` | Joins our counts with the counts of the paper |

### 2.2 What one episode does

1. The simulator puts the object at one start state of the grid: 27 for the rope, 16 for the T-block.
2. The scene settles for 1 s.
3. The policy sees a front camera and a wrist camera at each frame. It returns the next hand pose.
4. The springs move the rope. The splats follow the springs, so the next picture shows the bent rope.
5. The success rule checks each of the last 100 frames. An episode wins with 30 or more good frames.

| Task | Length | A frame is good if |
|---|---|---|
| Rope routing | 900 frames, 30 s | At least 100 springs of the rope cross each of the two clip openings |
| T-block pushing | 1,800 frames, 60 s | The mean squared distance to the goal pose is below 0.002 |

The start states are fixed. Our run uses each one once per checkpoint, so it has no seed sweep.
The intervals below cover the small number of episodes, not a new choice of start states.

### 2.3 Where it fits in the testbed

The stages of [`real2sim2real/`](../README.md) build scenes with rigid objects. This stage adds objects that bend.

| Stage of the testbed | Same job here | Consequence |
|---|---|---|
| `recon.gsplat` | The scans are splats too, made with a phone app | A splat of your own room can become a background, after a crop |
| `metric.*` | ICP fits the robot splat to its URDF | Without this fit, the arm in the picture and the arm in the physics disagree |
| `assets.*`, `physics.table` | A PhysTwin replaces the convex hull and the mass table | A hull cannot bend, so a rope needs springs |
| `robot.openarm`, `robot.tidybot`, `robot.g1` | An xArm 7 with a gripper or a pusher | The policies know only this arm. The [OpenArm](../openarm/README.md) needs its own splat, URDF list and policies |
| `eval` | The same Wilson interval | You can compare the width of the intervals, not the tasks |

### 2.4 Can I use my own phone video?

Only for one half. A phone video gives the look of the room and of the object.
It does not give the springs of a soft object.

| Input for a new scene | Is one phone video enough? |
|---|---|
| Splat of the room and the objects | Yes. Crop and align the splats by hand afterwards |
| Rigid object | Yes, through a mesh. Upstream fills the mesh with stiff springs (`create_rigid_phystwin.py`) |
| Soft object (rope, plush toy) | No. PhysTwin used three RealSense D455 depth cameras that filmed a hand moving the object |
| Colour match | No. It needs pictures from the camera of the robot at the same view |
| Policy | No. It needs demonstrations on the real robot |

The upstream repository does not contain the PhysTwin training. Its release plan lists it as open (commit `8bd7091`).

## 3. Prerequisites

| Item | Detail |
|---|---|
| GPU | An NVIDIA GPU of the Ampere, Ada or Hopper generation. One rope worker needs about 1.7 GiB of GPU memory, a T-block worker about 3 GiB. Four T-block workers on one GPU used up to 78 GiB for a short time |
| Disk | 5.3 GB for the released files and 16 GB for the environment |
| Tools | `git`, `pixi`, and a system `gcc` 11 |
| Data folder | `IMV_DATA`; all files go to `$IMV_DATA/real2sim_eval` |

Run every command from the root of this repository.

## 4. Quickstart

### 4.1 Get the upstream code

```bash
git -c url."https://github.com/".insteadOf="git@github.com:" \
  submodule update --init --recursive third_party/real2sim-eval
```

The option replaces an SSH address inside upstream, so you need no SSH key.

### 4.2 Install

```bash
bash real2sim2real/softbody_eval/install_env.sh
```

The last line starts with `environment ready:`. You run this once.

### 4.3 Download

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PYTHONPATH=$PWD $IMV_DATA/real2sim_eval/venv/bin/python -m real2sim2real.softbody_eval.fetch --set rope --set pusht
PYTHONPATH=$PWD $IMV_DATA/real2sim_eval/venv/bin/python -m real2sim2real.softbody_eval.fetch --verify
```

The second command prints `37 of 37 files match MANIFEST.json`. It takes about 30 s.

### 4.4 Try two episodes

```bash
sbatch --time=0-01:00:00 \
  --export=ALL,TASKS=rope,ROPE_STEPS=007000,EPISODES=2,TAG=smoke real2sim2real/slurms/r2s_softbody_eval.sh
```

The log ends with a line such as `act-insert-rope 007000: 1 / 2 = 0.500`. The count can differ.
Our smoke job ran 4 episodes in 6 min 24 s (job 26326980).

### 4.5 Run the full comparison

```bash
sbatch real2sim2real/slurms/r2s_softbody_eval.sh
```

This runs 226 episodes and took 4 h 20 min on four H200 GPUs (job 26327037).
It writes `real2sim2real/softbody_eval/results/softbody_eval.json`.

### 4.6 Run without Slurm

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PYTHONPATH=$PWD $IMV_DATA/real2sim_eval/venv/bin/python -m real2sim2real.softbody_eval.run_eval \
  --task rope --policy act-insert-rope --steps 007000 --episodes 2 --gpus 0 --out $IMV_DATA/real2sim_eval/runs/demo
```

One episode took 97 to 287 s with one worker on each H200 (job 26326980).

## 5. API/Interface

| Option of `run_eval.py` | Meaning |
|---|---|
| `--task` | `rope` or `pusht` |
| `--policy` | Folder name of the policy, for example `act-insert-rope` |
| `--steps` | One or more checkpoints, for example `000300 007000` |
| `--per-gpu` | Worker processes on each GPU |
| `--episodes` | Number of start states. 0 runs the whole grid |
| `--out` | Output folder. A second run skips episodes that have a file |

| Variable of the Slurm script | Default |
|---|---|
| `TASKS` | `rope pusht` |
| `ROPE_STEPS`, `PUSHT_STEPS` | All checkpoints of Figure 4 for ACT and DP |
| `PER_GPU` | 0: one worker for each episode of a checkpoint |
| `EPISODES` | 0: the whole grid |
| `TAG` | `grid`. Another tag skips the report |

Each episode writes one JSON file with its success, its good frames and its time.
It also saves the first and the last picture of both cameras.
TensorBoard events go to `$TENSORBOARD_ROOT/real2sim2real/softbody_eval_<task>_<policy>_<tag>`.

## 6. Verification

### 6.1 Our counts next to the paper

Each cell gives the successes and the Wilson 95 % interval of the rate.
We computed the intervals of the paper columns from its counts.

Rope routing with ACT, 27 episodes for each cell:

| Training steps | Ours, simulated | Paper, simulated | Paper, real robot |
|---|---|---|---|
| 300 | 6 (0.106 to 0.408) | 5 (0.082 to 0.367) | 10 (0.215 to 0.558) |
| 500 | 8 (0.159 to 0.485) | 10 (0.215 to 0.558) | 12 (0.276 to 0.627) |
| 700 | 16 (0.407 to 0.755) | 15 (0.373 to 0.724) | 15 (0.373 to 0.724) |
| 1,000 | 18 (0.478 to 0.814) | 19 (0.515 to 0.841) | 21 (0.592 to 0.894) |
| 4,000 | 19 (0.515 to 0.841) | 20 (0.553 to 0.868) | 26 (0.817 to 0.993) |
| 7,000 | 19 (0.515 to 0.841) | 22 (0.633 to 0.918) | 26 (0.817 to 0.993) |

T-block pushing with DP, 16 episodes for each cell:

| Training steps | Ours, simulated | Paper, simulated | Paper, real robot |
|---|---|---|---|
| 1,000 | 5 (0.142 to 0.556) | 5 (0.142 to 0.556) | 5 (0.142 to 0.556) |
| 3,000 | 13 (0.570 to 0.934) | 12 (0.505 to 0.898) | 12 (0.505 to 0.898) |
| 5,000 | 12 (0.505 to 0.898) | 12 (0.505 to 0.898) | 13 (0.570 to 0.934) |
| 7,000 | 15 (0.717 to 0.989) | 14 (0.640 to 0.965) | 15 (0.717 to 0.989) |

Agreement over the checkpoints of one policy:

| Pair | Rope, Pearson r | Rope, MMRV | T-block, Pearson r | T-block, MMRV |
|---|---|---|---|---|
| Ours and the real robot | 0.909 (0.533 to 0.975) | 0.000 | 0.982 (0.612 to 0.997) | 0.031 |
| Ours and the simulation of the paper | 0.973 (0.628 to 0.983) | 0.012 | 0.995 (0.589 to 0.997) | 0.000 |
| Simulation and real robot of the paper | 0.948 | 0.000 | 0.995 | 0.016 |

The ranges in brackets come from 20,000 bootstrap draws. They are wide, because 6 or 4 checkpoints are few.
Table 1 of the paper gives r 0.901 for the rope and 0.915 for the T-block. It pools all policies of a task.
Our values use one policy for each task, so do not compare them with Table 1.

### 6.2 Tests

```bash
pixi run --frozen -e pora python -m pytest -q real2sim2real/softbody_eval/tests
```

The result is `16 passed` in about 15 s on a CPU. The tests check the intervals against binomial tails.
They also check Pearson r against NumPy, MMRV on hand-worked cases, and the decoded counts of the paper.

### 6.3 Limits

| Limit | Consequence |
|---|---|
| We ran no real robot | The real counts come from Figure 4 of the paper |
| 16 or 27 episodes for each checkpoint | One rate is uncertain by about 0.15 to 0.2 to each side |
| One policy for each task: ACT for the rope, DP for the T-block | The other policies and the toy task remain to run |
| The splat rasterizer has a non-commercial license from Inria and MPII | Use this stage for research only. A product needs another rasterizer |
| The splat centres follow the springs, but the splats do not turn | A strongly bent rope can look slightly wrong ([notebook 71](../../interactive_math/real2sim2real/71_splats_follow_the_springs.py)) |

### 6.4 Learn the theory

| Notebook | Idea |
|---|---|
| [70 Spring-mass soft body](../../interactive_math/real2sim2real/70_spring_mass_soft_body.py) | A rope as small masses and springs |
| [71 Splats follow the springs](../../interactive_math/real2sim2real/71_splats_follow_the_springs.py) | How the picture bends with the physics |
| [72 Sim-real rank agreement](../../interactive_math/real2sim2real/72_sim_real_rank_agreement.py) | When you may trust a simulator to pick a policy |

### 6.5 Sources

| Source | License |
|---|---|
| Zhang et al., "Real-to-Sim Robot Policy Evaluation with Gaussian Splatting Simulation of Soft-Body Interactions", [arXiv 2511.04665](https://arxiv.org/abs/2511.04665) | CC BY 4.0 |
| [kywind/real2sim-eval](https://github.com/kywind/real2sim-eval/tree/8bd70918307aa23d0ebdd3c231aac18300533dab), commit `8bd7091` | MIT; its rasterizer has the Gaussian-Splatting License |
| [Policies, twins and scans](https://huggingface.co/collections/shashuo0104/real-to-sim-policy-eval) by `shashuo0104` on the Hub | MIT on every card (checked 2026-12-22) |
| Jiang et al., "PhysTwin", [arXiv 2503.17973](https://arxiv.org/abs/2503.17973) | Paper only |
| Li et al., "SIMPLER", [arXiv 2405.05941](https://arxiv.org/abs/2405.05941): the MMRV score | Paper only |
