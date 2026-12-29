# A lift policy that learns in the scanned scene

## 1. Overview

The testbed in [`real2sim2real/`](../README.md) turns a scan into a physics scene with a robot arm.
Until now a script moved the arm: it computes a grasp and follows it.
Here the arm learns the lift by practice. It tries the task in thousands of copies of the scene and keeps what works.

This folder answers one question: does practice help where the script fails, for example with a slippery hand?

<p align="center">
  <img src="assets/flow_openarm-rl-lift.png" alt="The exported OpenArm scene goes into MuJoCo Warp, which runs thousands of copies on one GPU. PPO of DexRL improves the policy from all copies. A curriculum makes the copies harder after success. The finished policy goes to a test in MuJoCo C next to the scripted pick." width="770">
</p>

*Read from left to right: many copies of the scan teach one policy. Then a second engine tests it next to the script.*

Yes. We trained four policies, each from its own random start. The test places are new, up to 3 cm from the scan in x and y. The numbers count lifts at 200 places for each method and seed:

| Friction of the hand | Scripted pick | Planner with preview | Four learned policies |
|---|---|---|---|
| 1.0 | 157 of 200 | 200 of 200 | 800 of 800 |
| 0.2 | 88 of 200 | 195 of 200 | 800 of 800 |
| 0.1 | 32 of 200 | 80 of 200 | 800 of 800 |
| 0.05 | 0 of 200 | 33 of 200 | 692 of 800 |
| 0.02 | 0 of 200 | 0 of 200 | 0 of 800 |

<p align="center">
  <img src="assets/success_by_friction.png" alt="Bars of the lift success for five values of the hand friction. The learned policies stay at 100 percent down to friction 0.1 and reach 86 percent at 0.05. The planner falls to 40 and 16 percent, the script to 16 and 0 percent. All are at 0 for friction 0.02." width="720">
</p>

The thin lines show the 95 % range of each number. The files are [`openarm_rl_lift.json`](../results/openarm_rl_lift.json) and [`openarm_rl_planner.json`](../results/openarm_rl_planner.json).

- At normal friction the planner is as good as the policies. The gain of practice starts at a slippery hand.
- The planner reads the true friction before it chooses. The policies do not know it.
- The script finds no reachable grasp at 43 of the 200 places. The planner and the policies reach all of them.
- At friction 0.05 three policies lift the tin at all 200 places. The fourth lifts it at 92.

<p align="center">
  <img src="assets/same_place.jpg" alt="Two rows of five pictures. Upper row: the scripted hand tips the red tin over and it falls. Lower row: the learned policy lifts the same tin from the same place and holds it in the air." width="920">
</p>

*Same place, friction 0.2. Upper row: the script tips the tin over. Lower row: the policy lifts it. Read each row from left to right.*

The result has limits:

- It is a simulation of one scene with one object. No real arm took part.
- The policy reads the exact object pose from the simulator, not from a camera.
- The rule checks the last moment of the episode. The arm still moves the tin around in the air after the lift.
- The policies trained in this scene. No test shows that they work in another one.


### 1.1 Words used here

| Word | Meaning in everyday words |
|---|---|
| Policy | A small neural network. It reads the state of the arm and the object and says how each joint moves next. |
| World | One copy of the scene in the simulator. One GPU runs 8,192 of them at the same time. |
| Reward | Points for each moment: near the object, both fingers on it, object in the air. |
| PPO | A learning rule. It makes good actions more likely, in small steps, so that the policy does not break. |
| Critic | A second network that guesses the points still to come. Only the training uses it. |
| Curriculum | The task starts easy and becomes harder each time the policy wins often enough. |
| Friction | How well two surfaces grip. 1.0 is the value of the robot model; 0.05 is close to wet ice. |

## 2. Core Architecture

### 2.1 What the policy sees and does

The policy acts 20 times per second for 6 seconds.

| Item | Content |
|---|---|
| Input, 61 numbers | Joint angles and speeds, last commands, hand position and direction, object position, direction and speed, the clock |
| Not in the input | Friction, mass and contacts. A real arm does not know them either. |
| Extra input of the critic, 5 numbers | Finger contacts, friction, mass, movement of the neighbours |
| Output, 8 numbers | A small change of 7 joint targets and of the finger target |

All positions are relative to the base of the robot. So the place of the scan in the world does not matter.
The object pose comes from the simulator. A camera does not take part yet.

### 2.2 The points

Each term counts at every step ([`task.py`](task.py), `reward`):

| Term | Points | Why |
|---|---|---|
| Reach | up to 1 | Brings the hand to the grasp point. |
| Grasp | up to 0.5 | Both fingers touch the object, near the grasp point. |
| Lift | up to 4 | Grows with the height up to 8 cm. It counts only while both fingers hold the object. |
| Success | 3 | The rule of the test holds at this moment. |
| Neighbours | down to -2 | Other objects moved. |
| Jerky actions and fast joints | small minus | Keeps the motion calm. |

The condition on the lift term matters. Without it a policy earns points when it knocks the object into the air.

### 2.3 The curriculum

Each world draws three values at its start. The ranges have 20 levels.
A level opens after 70 % of a full round of episodes ended with success.

| Value | Level 0 | Level 20 |
|---|---|---|
| Lowest friction of the hand (highest: 1.0) | 0.8 | 0.04 |
| Shift of the object in x and y | 1 cm | 4 cm |
| Change of the mass | 0 % | 30 % |

<p align="center">
  <img src="assets/learning_curves.png" alt="Left: share of episodes won against PPO updates for four seeds; each curve jumps from 0 to over 80 percent, the first before update 100 and the last after update 200. Right: the lowest friction in training falls from 0.8 to 0.04 for all four seeds." width="720">
</p>

*One color is one random start. Left: nothing works for a while, then the policy finds the grasp. Right: the task becomes harder at once.*

All four seeds reach level 20 within 340 of the 1,000 updates.
The wait before the first lift depends on chance, so train more than one seed.

The discount says how much later points count. The recipe uses 0.98.
With 0.99 and more random actions, one of four seeds never left level 0 ([`openarm_rl_lift_gamma99.json`](../results/openarm_rl_lift_gamma99.json)).
Another seed of that recipe lifted the tin at 146 of 200 places at friction 0.02. At the place that we filmed, it tilts the tin so that the tin rests in the hand.

### 2.4 Two engines, one task

| | Training | Test |
|---|---|---|
| Engine | MuJoCo Warp on a GPU | MuJoCo C on a CPU |
| Time step | 2.5 ms | 1 ms (scene file) |
| Extra passes against slip (noslip) | none | 3 (scene file) |
| Start, observation, controller | [`task.py`](task.py), [`scene.py`](scene.py) | the same functions |
| Success rule | the same thresholds | `judge` in [`robot_openarm.py`](../plugins/robot_openarm.py), also used for the script |

The training settings do less solver work for each simulated second. The policy never sees the test settings before the test.
The test runs under `GuardedSim` ([the rules](../docs/pipeline.md#no-shortcuts)): nothing but contacts can move the object.

### 2.5 What comes from DexRL

[DexRL](https://github.com/NVlabs/DexRL) 1.0.0 is the learning library of NVIDIA behind [Dex](https://github.com/NVlabs/Dex).
It gives the networks, the buffer, PPO and the checkpoints. Our code gives the worlds, the points and the test.
Dex itself trains in Isaac Sim. This folder needs no Isaac Sim, because DexRL accepts any environment with `reset` and `step`.

The license of DexRL allows research and evaluation only, on NVIDIA hardware. It covers what you do with this folder too.
This folder holds no file of DexRL; it calls the submodule.

## 3. Prerequisites

| Item | Value |
|---|---|
| GPU | NVIDIA. A V100 with 32 GB runs 4,096 worlds. 8,192 worlds use 8.7 GB. |
| Time | 1,000 updates with 8,192 worlds: 2.1 to 2.6 hours for each seed on an H200 |
| Scene | The `robot` stage of an OpenArm scene ([`openarm/`](../openarm/README.md)) |
| Environment | [`envs/dexrl.sh`](../envs/dexrl.sh): Python 3.12, torch 2.6.0, MuJoCo Warp 4.0.1 |

## 4. Quickstart

Run each command from the repository root.

```bash
git submodule update --init third_party/DexRL
bash real2sim2real/envs/dexrl.sh
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export R2S_ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real} WANDB_MODE=disabled
PY=$R2S_ROOT/envs/dexrl/bin/python
SCENE=$R2S_ROOT/openarm_release/video/robot.openarm
```

Train one policy, then test it on 100 places:

```bash
$PY -m real2sim2real.rl.train --robot-dir $SCENE --run-dir $R2S_ROOT/rl/my_run/seed0 --num-envs 4096 algo_cfg.num_updates=500
$PY -m real2sim2real.rl.evaluate --robot-dir $SCENE --runs $R2S_ROOT/rl/my_run/seed0 --episodes 100 --out my_eval.json
```

With Slurm, one job trains one seed on each GPU of a node and then runs the test:

```bash
sbatch real2sim2real/slurms/r2s_rl.sh
sbatch real2sim2real/slurms/r2s_rl_planner.sh   # the planner baseline, CPU
```

### Watch the training and its versions

The job writes TensorBoard event files, and [MLflow tracking](../../integrations/mlflow_tracking/README.md) turns them into curves and versions. The experiment is `real2sim2real_rl`. Read `reward/success` first, then `reward/reach`, `reward/grasp` and `reward/lift` for the stage that fails.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --match real2sim2real_rl/    # step, loss and remaining time in the terminal
bash integrations/mlflow_tracking/serve.sh    # curves in the browser; stays open until Ctrl+C
```

## 5. API/Interface

The pipeline has the same two steps as plugins:

```python
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle

scene = SceneBundle("my_openarm_scene")                      # with a robot.openarm stage
dispatch.run(scene, "train.dexrl_lift", {"n_seeds": 4})      # one seed per GPU
dispatch.run(scene, "eval.dexrl_lift", {"episodes": 100})
```

| File | Role |
|---|---|
| [`task.py`](task.py) | Observation, controller, points, success rule, curriculum, for both engines |
| [`scene.py`](scene.py) | Finds the arm, the hand and the object in an exported scene |
| [`lift_env.py`](lift_env.py) | The worlds in MuJoCo Warp |
| [`openarm_lift_ppo.yaml`](openarm_lift_ppo.yaml) | The recipe: networks and PPO settings |
| [`train.py`](train.py), [`evaluate.py`](evaluate.py) | One run, and the test against the script |
| [`planner_baseline.py`](planner_baseline.py) | The planner of [Preview before the motion](../docs/robots.md#preview-before-the-motion) on the same places |
| [`figures.py`](figures.py) | The pictures of this page |

## 6. Verification

A test on a GPU, with the exported scene, checks the first row. The other rows come from the results file:

| Check | Expected |
|---|---|
| Same actions in MuJoCo Warp and in MuJoCo C | The arm and the object end at the same place, within the limits of the test |
| Slippery hand, friction 0.02 | 0 lifts of the four policies. A lift by anything but contact would show here. |
| Other objects in the 3,092 successful episodes of the policies | They did not move (`neighbours_moved_m` in the results file). In failed episodes they moved by up to 9 cm. |

Draw the pictures again from the results:

```bash
RUNS=$R2S_ROOT/rl/my_run
$PY -m real2sim2real.rl.figures --results real2sim2real/results/openarm_rl_lift.json --planner real2sim2real/results/openarm_rl_planner.json --curves $RUNS/seed0
$PY -m real2sim2real.rl.figures --robot-dir $SCENE --run $RUNS/seed0 --seed 1001 --friction 0.2
```
