# MuJoCo and NablaEngine on scanned scenes: speed, accuracy and gradients

## 1. Overview

The testbed in [`real2sim2real/`](../../README.md) turns a scan into a physics scene and simulates it with MuJoCo.
[NablaEngine](https://github.com/sailab-ai/NablaEngine/tree/906577d) runs MuJoCo models on a GPU. It also returns the gradient of each step.
A gradient tells how a small change of the input changes the result. Learning and planning can use it.

This folder answers one question: what does NablaEngine bring for our own scenes?

<p align="center">
  <img src="assets/flow_nabla-engine-bench.png" alt="An exported scene goes through the converter. MuJoCo makes 1024 start states. MuJoCo C, MuJoCo Warp and NablaEngine take the same model and states. One step compares speed and errors and writes nabla_benchmark.json." width="920">
</p>

*Read from left to right: three engines get the same model and start states, then one step compares them.*

| Question | Answer from the runs of this folder |
|---|---|
| Is it faster than MuJoCo Warp, the other GPU engine? | Yes. With 1,024 worlds or more it is 2.9 to 3.3 times as fast on the two object scenes. On the G1 scene the factor is 1.05 to 1.6 |
| Is it faster than MuJoCo on the CPU? | Only with many worlds and few bodies. At 16,384 worlds it reaches 1.08 and 1.38 times the speed of 128 CPU cores. With the G1 the CPU wins at every size |
| Is the step correct? | Its error is about as large as the error of MuJoCo Warp. Its median is 0.01 % to 0.21 %. In one of ten states the error is above 1.6 % to 8.6 % |
| Is the gradient correct? | Yes, where the step agrees with MuJoCo. There the median error is 0.04 % or less |
| Does it run all our scenes? | Three of five. It refuses the OpenArm scene and the TidyBot scene |
| Can it find the friction of a scanned object from a push? | A plain least-squares fit with MuJoCo does it better: 2.4 % error against 18 % |

All numbers come from [`real2sim2real/results/nabla_benchmark.json`](../../results/nabla_benchmark.json): one node with four H200 NVL and 128 CPU cores. Each GPU measurement uses one GPU.

### 1.1 Words used here

| Word | Meaning in everyday words |
|---|---|
| world | One copy of the scene. A GPU simulates thousands of copies at the same time |
| control step | 20 ms of simulated time, the time between two commands to a robot. Here it holds 10 physics steps |
| contact | A place where two bodies touch. Most of the work and most of the error come from contacts |
| gradient | The answer to "how does the result change if I change the input a little?" |
| central difference | The plain way to get a gradient: simulate twice, with a slightly larger and a slightly smaller input |
| friction cone | The rule that limits the sideways force of a contact. The elliptic cone is round. The pyramidal cone is a four-sided approximation |

## 2. Core Architecture

| File | What it does |
|---|---|
| [`scenes.py`](scenes.py) | Loads an exported scene, converts it, makes the start states and the reference step |
| [`engines.py`](engines.py) | Measures one engine on one scene in a fresh process |
| [`calibrate.py`](calibrate.py) | Finds the friction of an object from a push, with a gradient and with least squares |
| [`run.py`](run.py) | Runs all parts on all GPUs and writes the results file |
| [`chart.py`](chart.py) | Draws the speed chart from the results file |

| Rule | Reason |
|---|---|
| All engines take the converted model | The comparison then shows the engine and not the model |
| The reference is MuJoCo C with a solver that runs to the end | A loose reference hides the error of the others |
| MuJoCo C runs alone on the node | It needs all cores for a fair speed |
| Median of 5 rounds after a warm-up | One slow round does not change the result |

## 3. Prerequisites

| Item | Value |
|---|---|
| Submodule | `git submodule update --init third_party/NablaEngine` |
| Python | `bash real2sim2real/envs/nabla.sh` |
| Compiler | `nvcc` of a complete CUDA 12 toolkit, with its headers. Set `NVCC` to its path |
| Scenes | Exported scenes in `$IMV_DATA/real2sim2real/scenes/` (see the [main README](../../README.md)) |
| GPU | One NVIDIA GPU. A build of one scene takes 82 to 102 s, then a cache holds it |

## 4. Quickstart

Run each block from the repository root.

1. Run the tests on a CPU. Expected: `7 passed`.

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
"$IMV_DATA/real2sim2real/envs/nabla/bin/python" -m pytest real2sim2real/benchmarks/nabla/tests -q
```

2. Run the benchmark on a GPU node. It took 10 min on four H200.

```bash
export NVCC=${NVCC:-$(command -v nvcc)}
sbatch real2sim2real/slurms/nabla_benchmark.sh
```

3. Draw the chart. The `gsplat` environment has matplotlib.

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
"$IMV_DATA/real2sim2real/envs/gsplat/bin/python" -m real2sim2real.benchmarks.nabla.chart
```

## 5. API/Interface

| Command | Output |
|---|---|
| `python -m real2sim2real.benchmarks.nabla.run --out RUN --gpus 4` | All parts. A second call skips the finished parts |
| `python -m real2sim2real.benchmarks.nabla.engines nabla --scene kitchen --xml scene.xml --out FILE` | One engine on one scene |
| `python -m real2sim2real.benchmarks.nabla.calibrate --xml scene.xml --body NAME --out FILE` | The friction test on one object |

To add a scene, add its path to `SCENES` in [`scenes.py`](scenes.py).

## 6. Verification

### 6.1 Speed

<p align="center">
  <img src="assets/speed.png" alt="Three charts of control steps per second over the number of worlds, for the kitchen, the tabletop and the G1 counter scene. MuJoCo C leads with few worlds. NablaEngine catches up at 4,096 worlds on the two object scenes and stays below MuJoCo C on the G1 scene. MuJoCo Warp lies below NablaEngine in all three." width="920">
</p>

*Higher is faster. Both axes grow by factors: each grid line is ten times the one below. The dashed line includes the gradient.*

| Scene, 16,384 worlds | MuJoCo C, 128 cores | MuJoCo Warp, 1 GPU | NablaEngine, 1 GPU | NablaEngine with gradient |
|---|---|---|---|---|
| kitchen, 1 object | 1,221,417 | 452,273 | 1,313,090 | 66,031 |
| tabletop, 4 objects | 461,311 | 211,441 | 634,790 | 49,632 |
| counter with the G1 | 45,811 | 34,207 | 36,064 | 15,272 |

The numbers are control steps per second. A policy that trains on the GPU also saves the copy from the CPU. This test does not measure that copy.

A step with its gradient takes 2.4 times as long as a plain step on the G1 scene.
On the kitchen scene it takes 20 times as long.
The paper reports less than twice a plain step, for a humanoid model.

The gradient still pays off when a scene has many joints. MuJoCo C needs two steps for each joint speed to get the same gradient:

| Scene, 16,384 worlds | Joint speeds | Gradients per second, central differences with MuJoCo C | Gradients per second, NablaEngine |
|---|---|---|---|
| kitchen | 6 | 101,785 | 66,031 |
| tabletop | 24 | 9,611 | 49,632 |
| counter with the G1 | 67 | 342 | 15,272 |

### 6.2 Accuracy

The table shows the relative error of the joint speeds after one control step, over 1,024 states.

| Scene | MuJoCo Warp, median | NablaEngine, median | MuJoCo Warp, 90 % of states below | NablaEngine, 90 % of states below |
|---|---|---|---|---|
| kitchen | 0.010 % | 0.010 % | 11.9 % | 8.6 % |
| tabletop | 0.23 % | 0.21 % | 5.9 % | 5.7 % |
| counter with the G1 | 0.047 % | 0.042 % | 1.6 % | 1.6 % |

Both GPU engines make the same size of error. Rounded input numbers do not explain it: they change 90 % of the MuJoCo C results by less than 0.002 %.
So the difference arises inside the step. We did not isolate the cause.

The gradient test uses 128 states and central differences of MuJoCo C. "Same step" means that the step error is below 0.1 %.

| Scene | States with the same step | Median gradient error there | Median gradient error, all states |
|---|---|---|---|
| kitchen | 107 of 128 | 0.0009 % | 0.003 % |
| tabletop | 52 of 128 | 0.036 % | 0.48 % |
| counter with the G1 | 68 of 128 | 0.012 % | 0.44 % |

### 6.3 Friction from a push

MuJoCo plays the real world. It pushes the scanned toy bulldozer over the scanned table 64 times, each time with a hidden friction.
A simulated camera sees the position with 1 mm of noise and the angle with 0.5 degrees. The fit must find the friction and the start speed.

| Method | Median friction error | 90 % of pushes below | Time for 64 pushes |
|---|---|---|---|
| Fixed guess of 0.4 | 35 % | 108 % | 0 s |
| Least squares with MuJoCo C, wide differences | 2.4 % | 19 % | 1.8 s |
| Least squares with MuJoCo C, tiny differences | 35 % | 83 % | 1.5 s |
| NablaEngine gradient | 25 % | 58 % | 28 s |
| NablaEngine gradient, mean of 32 shifted copies | 18 % | 53 % | 76 s |

A scanned hull stands on a few corners. A tiny change of the friction flips which corners touch. So the error curve is a valley with a rough floor.
A wide difference sees the valley. An exact gradient sees the rough floor. The paper names the same limit for contacts that open and close.

These rows use the pyramidal cone in both engines, because NablaEngine has no friction gradient for the elliptic cone.
Our scenes use the elliptic cone. There the least-squares fit has 5.9 % error and the gradient 19 %.

### 6.4 What to use when

| Task | Engine |
|---|---|
| Export, settle test, scripted picks, evaluation | MuJoCo C. It is the reference and runs all five scenes |
| Friction of an object from a push | MuJoCo C with least squares and wide differences |
| Many worlds on a GPU, few bodies, no gradient | NablaEngine, about 3 times MuJoCo Warp |
| Training or planning that needs gradients for a robot with many joints | NablaEngine, 45 times the CPU gradients on the G1 scene |

## 7. Limits

| Limit | Effect |
|---|---|
| OpenArm scene refused | It uses the elliptic cone together with the `noslip` solver, which holds the picked object. NablaEngine has no such pair |
| TidyBot scene refused | The converter stops at its own check of the coupled gripper joints |
| One node type, one run | The speed has no interval. Another GPU or CPU gives other factors |
| The friction test is a simulation | It says nothing yet about a real push |
| CPU cores against one GPU | The factor depends on the node. Divide the CPU speed by your share of the cores |
