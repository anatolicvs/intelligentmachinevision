---
license: apache-2.0
library_name: pytorch
pipeline_tag: reinforcement-learning
tags:
- reinforcement-learning
- robotics
- manipulation
- ppo
- mujoco
- so-100
- hyperparameter-sweep
---

# SO-100 reach: nine PPO policies of a clip sweep

## What It Is

This repository holds nine policies for the SO-100 robot arm in simulation.
Each policy moves the end-effector of the arm to a target position.
The nine policies come from one experiment: 3 values of the PPO clip range and 3 seeds for each value.
Six policies reach the target with an error near 1 cm. The three policies of clip 0.3 stay 45 mm to 78 mm from it.
The failure has a known cause, thus the sweep is a study example for PPO.

| Folder | Clip range | Seeds | Files in each seed folder |
|---|---|---|---|
| `clip_0.1/` | 0.1 | 0, 10, 20 | `model.pt`, 1.3 MB, and `progress.txt` |
| `clip_0.2/` | 0.2 | 0, 10, 20 | the same |
| `clip_0.3/` | 0.3 | 0, 10, 20 | the same |

Each checkpoint holds the actor, the critic and the optimizer state. `progress.txt` has one row for each training iteration.
`files.json` gives the SHA-256 value of each checkpoint.

## How It Was Trained

| Item | Value |
|---|---|
| Task | End-effector reach of the SO-100 arm, from homework 4 of the ETH Zurich robot learning course 2026 |
| Simulator | MuJoCo 3.5.0 on the CPU |
| Observation | 19 numbers. The function `_get_obs` of the course file `envs/so100_rl_env.py` defines them. |
| Action | 6 numbers from -1 to 1 |
| Episode | 30 steps, 3 seconds |
| Algorithm | PPO with a clipped value loss and a learning rate that adapts to the KL divergence |
| Actor | MLP 19, 256, 128, 128, 6 with ReLU, and one log standard deviation for each action |
| Critic | MLP 19, 256, 128, 128, 1 with ReLU |
| Steps for each iteration | 2,048 |
| Iterations | 1,000 |
| Environment steps | 2,048,000 |
| Minibatch, epochs | 1,024 and 10 |
| Discount, GAE lambda | 0.99 and 0.95 |
| Start learning rate, KL target | 0.0003 and 0.01 |
| Entropy weight, value-loss weight | 0.005 and 0.01 |
| Training time of one run | 1,901 s to 2,930 s on one CPU core (`progress.txt`, column `Time`) |
| Date | 2026-11-28 |

No data set took part: each policy learned from simulation only. No base model took part.
The Kaggle notebook `ppo-so100-clip-and-kl-lab` trains the same nine policies in its mode `full`.

## Measured Results

The training wrote each number below. The source file is `training_summary.csv`.
Each seed value is the mean of the last 10 iterations. The table gives the mean and the standard deviation of 3 seeds.
The tracking error is the distance between the end-effector and the target in 5 test episodes without action noise.

| Clip range | Training return | Tracking error | Tracking error of the seeds 0, 10, 20 |
|---|---|---|---|
| 0.1 | 49.5 ± 1.4 | 10.8 ± 1.2 mm | 12.2, 9.4, 10.8 mm |
| 0.2 | 45.2 ± 0.6 | 8.3 ± 0.8 mm | 9.4, 7.7, 7.8 mm |
| 0.3 | 12.8 ± 0.4 | 59.2 ± 14.0 mm | 54.4, 44.8, 78.2 mm |

Why clip 0.3 fails: a wide clip range gives a large KL divergence in each update.
The learning-rate rule then divides the learning rate until it is at its floor of 0.00001.
In `progress.txt`, the column `LR` shows this, and the column `KL` shows the cause.
For clip 0.3 and seed 0, the learning rate is at its floor in 620 of 1,000 iterations.

The repair is a KL target that fits the clip range. A second experiment used clip 0.3 with a KL target of 0.0225.
At 1.0 million steps, its tracking error was 9.3 ± 0.7 mm. With the KL target 0.01, it was 63.8 ± 4.6 mm.
Those policies are not in this repository. The Kaggle notebook trains them in its grid `ppo_c03_kl0225`.

## How to Load It

This code loads one policy with PyTorch only. It gives the action without noise for one observation.

```python
import torch

checkpoint = torch.load("clip_0.2/seed_10/model.pt", map_location="cpu", weights_only=True)
actor = checkpoint["actor"]
mlp = torch.nn.Sequential(
    torch.nn.Linear(19, 256), torch.nn.ReLU(), torch.nn.Linear(256, 128), torch.nn.ReLU(),
    torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 6))
mlp.load_state_dict({k.removeprefix("mu_net."): v for k, v in actor.items() if k.startswith("mu_net.")})


def act(observation):
    """The action of the policy for one observation of 19 numbers, without noise."""
    with torch.no_grad():
        return torch.clamp(mlp(observation), -1.0, 1.0)


print(act(torch.zeros(1, 19)))
```

`load_check.json` holds the test of this code. The test used 1,000 random observations for each of the nine checkpoints.
The code gave the same actions as the agent class of the training. The largest difference was 0.

## Limits

| Limit | Fact |
|---|---|
| Environment | This repository holds no environment and no robot model. The task belongs to the course repository `mees-robot-learning-course/ethz-course-2026`, which has no license. |
| Use | To run a policy, get the course repository and build its class `SO100RLEnv`. |
| Real robot | No test on a real SO-100 arm exists. All numbers come from simulation. |
| Evaluation | The tracking error comes from 5 test episodes for each iteration. No separate evaluation of 100 episodes exists. |
| Clip 0.3 | These three policies are poor on purpose: they are the negative result of the sweep. |
| One task | One task, one network size, 3 seeds. |
| CPU type | The same seed gives the same rows only on the same CPU type. The seed means are stable. |
| File format | A `.pt` file is a pickle archive. Load it with `weights_only=True`. |

## License

The weights and the files of this repository have the Apache-2.0 license.
The environment of the training is third-party material and is not part of this repository.
