# From photos of a table to a robot that picks things up

## Overview

Take photos of a table. This folder turns them into a physics scene, and a robot picks things up in it.
Try it now. You need a Linux computer with `git` and `curl`. You need no graphics card, no account and no other installation.

```bash
git clone --depth 1 https://github.com/anatolicvs/intelligentmachinevision
cd intelligentmachinevision/real2sim2real
./start
```

After about two minutes you have this picture on your own disk, in `my_first_run/result.png`:

![Top row: three computer-drawn pictures of a table with a red tin, a blue mug, a green box and a yellow block, then the rebuilt scene with a robot. Bottom row: the robot arm reaches the red tin, closes its fingers and lifts it](assets/first_run.png)

*Top: three of the 24 input pictures, and the scene that the program built from them. Bottom: the robot takes the tin. Only friction holds it.*

A computer drew these 24 pictures, so every reader starts from the same input. The distances and the outlines of the things come with them.
With your own photos, the program finds both by itself.

Then choose what you want to do:

| I want to | Command | It needs | Time |
|---|---|---|---|
| see that it works | `./start` | a Linux computer | 2 minutes |
| use my own photos or video | `./start photos my_photos "wooden table" "red mug"` | one NVIDIA GPU with 15 GB | 3 to 7 minutes for 5 to 17 photos. The first call also installs packages |

The time for your own photos is the sum of all stages in the 28 complete runs of `results/photos_to_pick.json`.

## Core Architecture

<p align="center">
  <img src="assets/chain.png" alt="The chain as tiles. Middle row, real to sim: capture, poses, metric, segment, assets, physics. Bottom row, from right to left: curate and export (scene files), then robot, demos, train and eval (sim to policy). Top row: a branch from metric to recon, refine and an Isaac USD export (appearance)." width="920">
</p>

Start at the camera tile and follow the arrows. The middle row builds the scene. The bottom row runs from right to left and puts a robot into it.

Each stage answers one question and writes one folder. The next stage reads that folder.

| Stage | Question |
|---|---|
| capture | Which pictures do we have? |
| poses | Where was the camera? |
| metric | How long is a metre, and where is down? |
| recon | What does the room look like from any side? |
| segment | Which pixels belong to which thing? |
| assets | Which solid shape has each thing? |
| physics | How heavy and how slippery is it? |
| curate | What may move, and what is the goal? |
| export | Does the scene stand still? |
| robot, demos | Can the robot reach the thing, and can it lift it by friction alone? |
| train, eval | Can a network learn the job from the examples? |

[The pipeline, stage by stage](docs/pipeline.md) explains each one with the numbers of one run on a rendered test video.

## Prerequisites

`./start check` tells you what your computer can run. It installs nothing.

| For | You need |
|---|---|
| `./start` | Linux on an x86_64 processor, `git`, `curl`, 4 GB of free disk |
| `./start photos` | the same as `./start`, and one NVIDIA GPU with 15 GB of memory. Its packages and networks go to `$IMV_DATA`, which is `~/imv_data` unless you set it |

No GPU? `./start` needs none. [The measured results](docs/results.md) are in the repository.

Windows? Use WSL 2.

## Quickstart

1. Get the code and run the first scene.

```bash
git clone --depth 1 https://github.com/anatolicvs/intelligentmachinevision
cd intelligentmachinevision/real2sim2real
./start
```

2. Compare your numbers with ours. `./start` prints this table at the end:

```text
                                  yours         expected
  height of the table             0.739 m       0.739 m       ok
  objects move while they rest    0.006 mm      0.006 mm      ok
  tin picked up                   8 of 10       8 of 10       ok
  tin lifted by                   8.6 cm        8.6 cm        ok
```

3. Take your own photos. [Your own photos](docs/your_own_photos.md) tells how to take good ones.

```bash
./start photos ~/my_photos "wooden table" "red mug" "green box"
```

## API/Interface

| Command | What it does |
|---|---|
| `./start` | The first run: 24 pictures become a scene, and a robot picks up a tin |
| `./start photos FOLDER TABLE THING ...` | Your own photos or video, the same way |
| `./start profile` | Measures what the GPU does while it trains 3D Gaussians: three runs under NVIDIA Nsight Systems ([results](docs/results.md#what-the-gpu-does)) |
| `./start check` | Tells what this computer can run |
| `./start shell` | Opens a shell in which `python` knows all packages |

You can also run one stage of the pipeline from Python. First type `./start`, then `./start shell`, then `python`:

```python
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle

scene = SceneBundle("my_first_run/scene")             # the scene folder that ./start made from 24 pictures
print(dispatch.run(scene, "export.mujoco_urdf"))      # writes the MuJoCo scene again, then simulates 5 s without a touch
```

It prints this:

```text
{'bodies': 4, 'all_stable': True, 'max_shift_m': 5.956678514551262e-06}
```

Four things can move, all of them stayed in place, and the largest shift was 0.006 mm.
The scene is in `my_first_run/scene/export/export.mujoco_urdf/simulation_mujoco/scene.xml`.
[Add your own tool](docs/add_a_tool.md) explains the call and writes a stage of your own.

| Read more | |
|---|---|
| [The pipeline, stage by stage](docs/pipeline.md) | What each stage does, how errors travel, all tools |
| [Your own photos](docs/your_own_photos.md) | How to take them, how many you need |
| [Robots and policies](docs/robots.md) | pi0.5 training, the walking G1, a preview before the motion |
| [Objects from a scan](docs/objects.md) | One scan becomes separate things |
| [Which tool is better?](docs/comparisons.md) | Splat methods, renderers, simulators, learners, measured side by side |
| [All results](docs/results.md) | Every question with its answer and its results file |
| [Weights, data, browser playground](docs/hub.md) | What is on the Hugging Face Hub |
| [Viewer and Isaac Sim](docs/viewer_and_isaac_sim.md) | Look at a splat, export to USD |
| [Add your own tool](docs/add_a_tool.md) | One function and one entry in `plugins.yaml` |

| Lesson in its own folder | |
|---|---|
| [OpenArm from a phone video](openarm/README.md) | A two-armed robot in your filmed room |
| [Recovery](recovery/README.md) | What the robot does after a failed pick |
| [Reinforcement learning](rl/README.md) | Practice in thousands of copies of the scene |
| [Scanned products](r2s2r/README.md) | Checks before a robot may use a scene |
| [Object poses](openreal2sim/README.md) | Repair the place of a thing |
| [Soft bodies](softbody_eval/README.md) | Does a simulator rank policies like the real robot? |

## Verification

`./start` compares four numbers of your run with the expected ones. It writes both to `my_first_run/numbers.json`.
`./start photos` has no expected numbers, because the result depends on your photos. [Your own photos](docs/your_own_photos.md) shows how the number of picks changes between photo sets (`results/photos_to_pick.json`).

| What stays fixed | How |
|---|---|
| The input | The 24 pictures are a file of this repository |
| The packages | `pixi.lock` names the exact version of each one. `./start` also fixes the version of the installer |
| The robot | A submodule at one commit |

In the first run, the robot picks up the tin at 8 of 10 places.
At the other two places the program finds no arm pose that reaches the tin.

| If you see this | Do this |
|---|---|
| `MuJoCo cannot draw here` | Install the library that the message names. You need no graphics card |
| `git could not fetch the robot model` | Get the repository with `git clone`, not as a ZIP file |
| `none is visible here` | The computer has no NVIDIA GPU, or its driver is missing. `nvidia-smi` must work |
| A number says `DIFFERENT` | Open an issue and add `my_first_run/numbers.json` |
| The installation stopped in the middle | Run the same command again |
| You want to start from nothing | Delete the folders `.pixi` and `my_first_run` |

The code is Apache-2.0. The models of the default chain are open too: Apache-2.0, MIT or BSD.
Some tools have other terms. The weights of VGGT are for non-commercial use (CC BY-NC 4.0). `./start photos` uses them. pi0.5 follows the Gemma Terms of Use.
The weights of ArtiFixer and of TokenGS are for research only. The DexRL library is for research or evaluation only.
`plugins.yaml` names the license of each tool.
