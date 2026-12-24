# Lesson: REAL, a robot agent that explores, asks and acts (`integrations/real_agents/`)

Source: [`Sage-PhysicalAI/REAL`](https://github.com/Sage-PhysicalAI/REAL), MIT license, in the submodule `third_party/REAL`.
The training code is on the branch [`gspo`](https://github.com/Sage-PhysicalAI/REAL/tree/gspo/training/mcp_gspo). The versions stand in the [reference list](../../third_party/REFERENCES.md).
Paper: "Exploratory, Communicative, and Deployable: Vision-Driven Embodied Agents for Open-World Mobile Manipulation" ([arXiv 2607.13653](https://arxiv.org/abs/2607.13653)). The authors are Mi, Ma, Yao and others, ECCV 2026.

## Overview

A user says: "Bring me a fruit from the couch." Three fruits lie there. REAL trains a vision-language model to look around, to ask, and then to act.
The model calls twelve tools. The same tool names work in simulation and on the real robot.

Start with the notebook [`real_agents.ipynb`](real_agents.ipynb). It runs on a CPU. We measured 35 s on an AMD EPYC 9374F and 113 s on an Intel Xeon Silver 4114.

<p align="center">
  <img src="assets/flow_int-real-loop.png" alt="The user gives a vague task to the agent. The agent calls one of twelve tools. The world, Isaac Sim, a real robot or the text twin of this lesson, runs the call and returns an observation to the agent. The world also updates the world graph. The reward compares the world graph with the goal, and group reinforcement learning uses the reward to update the agent." width="770">
</p>

*Read from left to right. The dashed arrows are the two loops: observations return in each step, updates return after each batch of episodes.*

| Idea of the paper | Why it helps | Here |
|---|---|---|
| No privileged tools: no object list, no positions | The policy sees in simulation what it sees on the robot. | [`world.py`](world.py) |
| A user who answers questions | Looking cannot resolve a vague word. A question can. | `ask` in [`world.py`](world.py) |
| World graph: receptacle to contents | One structure defines the task, the score and the reward. | [`tasks.py`](tasks.py), [`reward.py`](reward.py) |
| Cloning, then group RL (GSPO) | The clone learns the tool format. RL learns when to ask. | [`train.py`](train.py) |

The original needs Isaac Sim, its scene assets and an 8B model. The release that we used holds neither the assets nor the weights.
This lesson keeps the released tasks. A text twin replaces the simulator, and a small network replaces the model.

## Core Architecture

| File | Content |
|---|---|
| [`tasks.py`](tasks.py) | reads the 241 released episodes; draws new training tasks |
| [`world.py`](world.py) | the twelve tools, their rules, and vision as a noisy match score |
| [`planner.py`](planner.py) | a scripted agent, also the teacher |
| [`reward.py`](reward.py) | the reward after the paper, with two switches for the settings of the training code |
| [`policy.py`](policy.py), [`train.py`](train.py) | the small policy; cloning, GSPO, GRPO, NGRPO advantage |
| [`upstream.py`](upstream.py), [`audit.py`](audit.py) | load upstream code from git and compare the two reward settings with it |
| [`paper_data.py`](paper_data.py) | published numbers, Wilson intervals, Fisher test |
| [`experiments.py`](experiments.py), [`viz.py`](viz.py) | the sweep and the figures |
| [`build_notebook.py`](build_notebook.py) | writes and runs the notebook |

## Prerequisites

- The pixi environment `pora` of this repository. A GPU is not necessary.
- The submodule `third_party/REAL` (1 MB).

## Quickstart

Run each command from the repository root.

```bash
git submodule update --init third_party/REAL
pixi run --frozen -e pora jupyter lab integrations/real_agents/real_agents.ipynb
```

Write and run the notebook again from its source:

```bash
pixi run --frozen -e pora python -m integrations.real_agents.build_notebook
```

Repeat the audit and the sweep. The sweep took 81 s on a CPU node with 128 hardware threads.

```bash
tools/submit.sh slurms/real_agents.sh
```

## Results

### What RL learns

Success in percent on the 241 released episodes, with five noise draws for each. Mean and standard deviation over 16 seeds.
Source: [`results/sweep.json`](results/sweep.json). The training tasks are generated, so no released episode is in the training.

| Variant | FDP | FODP | FDO | SUL | Questions, SUL | Questions, FDP |
|---|---|---|---|---|---|---|
| Clone only | 97.8 ± 0.3 | 78.4 ± 0.8 | 97.3 ± 0.3 | 34.8 ± 0.1 | 0.0 | 0.0 |
| RL, instance reward (GSPO) | 97.7 ± 0.5 | 85.4 ± 6.8 | 97.3 ± 0.3 | 81.5 ± 8.7 | 1.0 | 0.0 |
| RL, category reward | 97.9 ± 0.1 | 80.0 ± 3.8 | 97.2 ± 0.4 | 73.5 ± 6.6 | 1.0 | 0.0 |
| RL, every ask pays | 97.5 ± 0.5 | 89.6 ± 6.9 | 97.1 ± 0.4 | 85.4 ± 10.2 | 3.0 | 3.0 |
| RL, release reward | 97.5 ± 0.6 | 83.1 ± 5.1 | 15.1 ± 32.4 | 76.0 ± 7.8 | 3.0 | 3.0 |
| RL, user without answers | 98.0 ± 0.1 | 83.6 ± 7.2 | 97.4 ± 0.3 | 34.6 ± 0.5 | 0.5 | 0.0 |
| RL, token ratio (GRPO) | 97.9 ± 0.2 | 88.7 ± 6.8 | 97.3 ± 0.3 | 86.4 ± 6.4 | 1.0 | 0.0 |
| RL, NGRPO advantage | 97.6 ± 0.5 | 90.4 ± 3.4 | 96.7 ± 2.4 | 87.6 ± 4.5 | 1.0 | 0.0 |

<p align="center"><img src="figures/04_sweep.png" alt="Success of eight variants on four task families, one dot for each of 16 seeds." width="920"></p>

- The teacher asks in 15 % of the vague tasks. The clone never asks. After RL the policy asks once, and only when the task is vague.
- "Release reward" stands for the settings of the training code. Objects become categories, each of three questions pays, and doors do not count. In this twin the policy then leaves the door open in most seeds.
- GSPO is not the best choice here. GRPO and NGRPO score 3 to 6 points higher on FODP and SUL. The paired Wilcoxon p is below 0.02, without a correction for several tests. An episode has about 16 tokens here, so this says little about an 8B model.

### Category or instance: what a reward can see

A reward can ask two questions about an object. Is it the right kind? Is it the right one?
The training code asks the first: `_convert_world_graph_to_category` in [`environment.py`](https://github.com/Sage-PhysicalAI/REAL/blob/gspo/training/mcp_gspo/rl_runtime/environment.py) gives each object the name of its category.
This lesson asks the second, which is our reading of the paper.
[`audit.py`](audit.py) runs the upstream code with both settings on each released episode. Source: [`results/audit.json`](results/audit.json).

| Check | Result |
|---|---|
| Category setting: another object of the same category earns the same reward | 50 of 50 FODP episodes with such a neighbour |
| Instance setting: another object of the same category earns the same reward | 0 of 50 |
| Training code: the task counts as complete before the door is closed | 48 of 48 FDO episodes |

So choose the setting by the task. If the user means one exact teddy bear, the reward must know which one.

If you build on the released episodes, know these points too:

| Item | What we found |
|---|---|
| Answers for `ask` | The episode files hold none. This lesson takes the caption of the target object. |
| Goal | Build it from the source, the destination and the target, as the server does. The stored `goal_world_graph` accepts the correct final state in 164 of 241 episodes. |
| Algorithm | The training scripts select GRPO with the NGRPO advantage, and the paper describes GSPO. The sweep has all three. |
| Scenes | 1 |

These points describe the versions in our reference list. The release does not name the version that trained the published model.
So they say nothing about the results of the paper.

### The published numbers

The paper gives percentages. With the number of episodes, each one gets an error bar.
On SUL it reports 56.9 % after RL. That is 37 of 65 episodes, with a 95 % interval from 45 % to 68 %.

| Comparison on SUL | Counts | Fisher p |
|---|---|---|
| after RL, against one epoch of cloning | 37 and 24 of 65 | 0.035 |
| after RL, against two epochs of cloning | 37 and 33 of 65 | 0.60 |
| after RL, against gemini-3-pro-preview | 37 and 35 of 65 | 0.86 |

## API/Interface

```python
from integrations.real_agents.tasks import load_tasks
from integrations.real_agents.world import World
from integrations.real_agents.reward import Reward

task = next(t for t in load_tasks() if t.family == "SUL")
world = World(task, seed=0)
reward = Reward(world, keys="instance", ask="ambiguous")
event = world.step("navigate_to", task.src)
print(event.text, reward(event))
```

## Verification

```bash
pixi run --frozen -e pora python -m pytest -q integrations/real_agents
```

The result is `14 passed`. The tests compare the score, the graph difference and the NGRPO advantage with the upstream code.
They also show that GSPO and GRPO have the same first gradient. On one machine, training repeats bit for bit.

## Limits

- Vision is a score with noise. Its two noise levels (0.8 and 0.2) are our choice. Success rates here do not compare with the rates of the paper.
- The policy gets a perfect summary of the past, so the failure type "lost memory" of the paper cannot occur.
- The twin has no images, no physics and no language understanding.
- Another CPU type rounds differently, and training amplifies that. One seed with the "release reward" solved 0 of 240 door tasks on one machine and 193 on another. Read the 16 seeds, not one run. The table comes from an AMD EPYC 9374F.
- The upstream test suite passes on a CPU (53 tests). The simulator, the 8B model and the real robot were not run.
