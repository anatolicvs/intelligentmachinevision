# Failure recovery: what a robot does after a failed pick

## 1. Overview

A scripted arm picks an object where the scan saw it. Then somebody moves the object, and the arm misses or knocks it over.
This lesson adds what comes next. The robot names the failure, goes on from the failed state, and checks the result.
Nobody resets the scene.

The idea comes from Recova by NVIDIA ([arXiv 2610.01178](https://arxiv.org/abs/2610.01178), code [`third_party/Recova`](https://github.com/NVlabs/Recova)).
Recova treats recovery as a skill of its own, with its own instruction and its own training data.
The code here is our own. It uses the OpenArm scene of [`openarm/`](../openarm/README.md).

<p align="center">
  <img src="assets/strip.png" alt="Five pictures of one episode: the red tin has moved, the hand closes beside it, the arm goes back to its ready pose, the hand comes down around the tin at its new place, the tin is lifted." width="920">
</p>

*Read from left to right: one episode, seed 1, the tin stands 8 cm from its scanned place.*

| Question | Answer from the runs of this folder |
|---|---|
| Does a second try help by itself? | A little. The same motion again saves 17 of 133 failed picks, Wilson 95 % 0.081 to 0.195 |
| Does a look before the second try help? | Yes: 42 of 133. The usual plan then often finds no grasp in reach |
| Does a recovery skill help more? | Yes: 91 of 133, Wilson 95 % 0.601 to 0.757. The blind repeat saves no case that the skill loses |
| Is recovery better than care? | No. A look before the first try gives 350 of 360 picks. A blind first try plus the skill gives 318 of 360 |
| How exact must the look be? | An error of 2 cm on each axis costs nothing here: 92 of 133. At 3 cm it saves 84 |
| Do the skills of NVIDIA reproduce? | Yes. All 120 reference episodes match bit for bit, if NumPy and OpenBLAS do not use AVX-512 (section 6.1). On seeds without a published result, 266 of 272 episodes succeed |

Our numbers come from [`results/recovery_openarm_truth.json`](../results/recovery_openarm_truth.json).

<p align="center">
  <img src="assets/success.png" alt="Line chart of the share of picks that succeed over the distance between the scanned and the real place, 0 to 10 cm. Looking first stays at 100 percent up to 8 cm and falls to 83 percent at 10 cm. A stale try with the skill gives 73 to 83 percent from 6 cm on. A blind repeat falls to 23 percent, a stale try alone to 13 percent." width="820">
</p>

*Each point is 60 episodes. The bands show the Wilson 95 % interval.*

Up to 4 cm the open hand forgives the error. At 6 cm the fingers hit the tin and knock it over.
Of the 27 failures at 6 cm, 18 are toppled tins, and the skill saves 2 of those. At 8 cm the hand often misses the tin cleanly.
At 6 and 8 cm the skill saves all 33 tins that were missed or pushed and still stand. So the skill line dips at 6 cm.

## 2. Core Architecture

<p align="center">
  <img src="assets/flow_r2s-recovery.png" alt="Flow chart: Try leads to Check. From Check one arrow goes to Task data and one to Look. Look leads to New grasp, then Check again, then Recovery data. A second arrow from New grasp goes to Ask a person." width="860">
</p>

*Read from left to right. The two shields apply the same rule, before and after the recovery.*

### 2.1 Names of a failure

| Name | Rule in `verify()` | Instruction for the recovery |
|---|---|---|
| `missed` | The object moved less than 5 mm | Pick up the tin where it stands now |
| `pushed` | It moved farther and still stands | Pick up the tin where it was pushed to |
| `toppled` | Its axis leans more than 45 degrees | Pick up the fallen tin across its long side |
| `slipped` | It is up, but the fingers do not hold it alone | Grasp the tin again |
| `off_table` | It lies more than 15 cm lower | None: ask a person |
| `unreachable` | No grasp is in reach | None: ask a person |

### 2.2 Three ways to go on

| Strategy | Looks? | Search |
|---|---|---|
| `repeat` | No | None: the same motion again |
| `look` | Yes | The plan of `demos.openarm_pick`: straight at the object, hand tilt 0 to 45 degrees |
| `skill` | Yes | Five directions around the object, along the long side of a fallen one, tilt up to 70 degrees, both arms |

`repeat` is the control. Without it, you cannot tell a good recovery from a second chance.
All three start from a copy of the same failed state, so each comparison is paired. Each gets at most two tries.

### 2.3 What keeps the result honest

- `GuardedSim` checks each physics step. A recovery that moves the object by hand stops with an error, and a test proves it.
- The success rule comes from `demos.openarm_pick`. After 1 s of hold, only the two fingers touch the object, at least 3 cm above its start.
- The other objects count too. All 91 saved picks leave each neighbour within 1 cm.
- The rule accepts a tin that is held on its side. Of the 91 saved picks, 55 hold it upright.
- The second arm was tried twice and failed twice. The gain comes from more directions and a flatter hand.

### 2.4 Training data in two sets

`demos.openarm_recover` writes two kinds of episodes, as Recova does. First tries that work teach the task.
Recoveries that work teach the way back, each with its instruction. A failed try enters neither set.
The episodes hold joint states and motor targets at 10 Hz. They hold no camera images.

## 3. Prerequisites

| Item | Value |
|---|---|
| Submodules | `git submodule update --init third_party/openarm_mujoco third_party/Recova` |
| Our experiment | `bash real2sim2real/envs/core.sh`, then the scene of [`openarm/`](../openarm/README.md), Quickstart step 2 |
| The suites of NVIDIA | `bash real2sim2real/envs/recova.sh`. MuJoCo 3.13.0 and NumPy 2.2.6 in their own environment |
| Hardware | CPU only |

## 4. Quickstart

Run each block from the repository root.

1. Run the tests. Expected: `8 passed` in about 45 s.

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
MUJOCO_GL=egl "$IMV_DATA/real2sim2real/envs/core/bin/python" -m pytest real2sim2real/tests/test_recovery.py -q
```

2. Run the experiment. Expected: 91 of 133 for `skill@0`. It takes 52 s with 64 processes.

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
"$IMV_DATA/real2sim2real/envs/core/bin/python" -m real2sim2real.recovery.benchmark \
  --scene "$IMV_DATA/real2sim2real/scenes/openarm_truth"
```

3. Record recovery episodes. For your own scene, change the path. The scene needs the stage `robot.openarm`. Expected: 2 task episodes, 6 recoveries and 2 cases for a person.

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
"$IMV_DATA/real2sim2real/envs/core/bin/python" - <<PY
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle
print(dispatch.run(SceneBundle("$IMV_DATA/real2sim2real/scenes/openarm_truth"), "demos.openarm_recover", {"n_episodes": 10}))
PY
```

4. Run the seven suites of NVIDIA. Expected: `"identical": 120` and 266 of 272 fresh episodes. It takes about 21 min on 64 cores.

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
"$IMV_DATA/real2sim2real/envs/recova/bin/python" -m real2sim2real.recovery.upstream
```

On a cluster, `tools/submit.sh slurms/r2s_recovery.sh` runs steps 2 and 4 on one CPU node.

## 5. API/Interface

| Call | Does |
|---|---|
| `begin(robot_dir, seed, shift_m)` | Starts an episode with the object moved by exactly `shift_m` |
| `World.fork()` | Copies the present state |
| `verify(world)` | Applies the success rule and names the failure |
| `recover(world, strategy, failure, stale_plan, sigma, rng, tries)` | Tries to recover. Returns one verdict for each try |

| Setting of `demos.openarm_recover` | Default | Meaning |
|---|---|---|
| `n_episodes` | 10 | Number of first tries |
| `shift_m` | 0.08 | Distance between the scanned and the real place |
| `sigma_m` | 0 | Error of the look on each axis |
| `tries` | 2 | Recoveries before the case goes to `ask_a_person.jsonl` |

To add a skill, add the failure name and its instruction to `INSTRUCTIONS`, and the motion to `recover()` in [`pick.py`](pick.py).

## 6. Verification

### 6.1 The suites of NVIDIA

The release holds a SHA-256 checksum of the states and commands of each reference episode.

| CPU | AVX-512 | Episodes that succeed | Same as the release, bit for bit | File |
|---|---|---|---|---|
| AMD EPYC 75F3 | not in this CPU | 119 of 120 | 120 of 120 | `results/recova_upstream.json` |
| Intel Xeon Gold 6240 | on (the default of the libraries) | 119 of 120 | 0 of 120 | `results/recova_upstream_avx512_auto.json` |
| Intel Xeon Gold 6240 | off (the default of our script) | 119 of 120 | 120 of 120 | `results/recova_upstream_avx512_off.json` |

AVX-512 is a set of wide CPU instructions. NumPy and its library OpenBLAS choose their code by the CPU, and the last bits then differ.
The checksum fails, but the number of successes stays the same. `upstream.py` switches these instructions off in both libraries.

We also ran 272 episodes with fresh seeds, for which the release gives no result. Of these, 266 succeed.
Five of the six failures belong to `cached_pose`, a mode of the pencil task. It fails in 5 of its 10 fresh episodes.

### 6.2 Limits

- One object, one scene, one arm model, all in simulation. The numbers say nothing about a real robot.
- The look reads the simulator and adds noise. No camera and no vision model takes part.
- `look_first` uses the wide grasp search of `skill`. Its lead over the first try mixes the look with the better search.
- The check knows contacts and heights exactly. A monitor that sees only pictures makes mistakes, and this lesson does not measure them.
