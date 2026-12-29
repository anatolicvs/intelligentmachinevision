# Trust a scene before you train in it: the lessons of InSpatio-R2S2R

## 1. Overview

[InSpatio-R2S2R](https://github.com/inspatio/InSpatio-R2S2R) (Apache-2.0, report [arXiv 2612.21930](https://arxiv.org/abs/2612.21930)) builds a digital copy of a robot cell.
It trains a policy in that copy and runs it on the real robot.
Nobody demonstrates the task on the real robot first.
The report counts 81 successes in 88 trials with known objects and light.

Much of the report is about discipline, not about the network. Each object passes a test before a robot sees it.
Physics runs before any image exists. The conditions of the exam are fixed before the first result.

This lesson brings those habits into our testbed. It also checks where they can mislead you.

<p align="center">
  <img src="assets/chain.png" alt="Top row: scanned scene (assets, physics, roles), export to scene.xml, qualify (drop, grip, settle), and after a PASS the robot placed in the scene. Bottom row from right to left: expert (physics, no camera), looks (new colors, light), both inside the new plugin demos.tidybot_relook; policy training on a GPU; evaluation (unseen looks, intervals)." width="880">
</p>

*Read the top row from left to right, then the bottom row from right to left. The dark tiles are checks. The dashed frame marks a new plugin; "Qualify" is new too.*

| Question | Answer from the runs of this folder |
|---|---|
| Are our scenes fit for a robot? | Five scenes pass the drop, grip and settle tests (`r2s2r_scenes.json`) |
| Do the published products survive our conversion? | Yes. 32 of 32 pass with our own collision parts (`r2s2r_library.json`) |
| Does the OpenArm pick survive a 2 mm error? | The grasp does. The planner does not always find one: 82 to 89 of 100, against 88 without the error (`r2s2r_robustness.json`) |
| Does friction randomization of the object help? | Not here. No episode changes its result, from 5 % of the friction to 25 % more. Section 2.3 shows why |
| Can one motion serve many images? | Yes. States and actions stay identical. With updated body poses, the clean images match to one gray level (`r2s2r_replay_check.json`) |
| Does a robot policy survive a new look? | Poorly. Trained on clean pictures, four pi0.5 policies drop from 64 to 33 successes of 400 (`r2s2r_policy_looks.json`) |
| Do random looks in the training help that policy? | Not shown. Four new policies reach 28 of 400 on held-out looks, against 33. Section 2.6 also shows a flaw in our training data that both groups share |
| Do random looks help a small network to see? | Yes, under conditions it never saw. It finds the tin within 20 mm in 72 % of the images, against 26 % without them. On clean images both look equally good (`r2s2r_looks_probe.json`) |

The files are in [`real2sim2real/results/`](../results/). Every number of ours is from simulation. No real robot moved for this lesson.

### 1.1 Words used here

| Word | Meaning in everyday words |
|---|---|
| gate | A test with a fixed pass mark. Fail, and the next step does not start |
| expert | A scripted program that solves the task, so that a network can copy it |
| policy | The network that turns images into robot motion |
| look | Colors, light and camera signal of a scene. The geometry stays the same |
| randomization | Changing a property at random during training, so that the policy cannot rely on it |
| in-distribution (ID) | Test conditions like those of the training |
| out-of-distribution (OOD) | Test conditions that the training never showed |
| collider | The simple shape that physics uses in place of the detailed mesh |
| Wilson interval | The range of true success rates that fits a count of successes |

## 2. Core Architecture

### 2.1 What we take, and what we leave

Upstream paths refer to the version that [REFERENCES.md](../../third_party/REFERENCES.md) lists.

| Upstream stage | What it does | In our testbed | Decision |
|---|---|---|---|
| Real2Sim | Calibrates arms and cameras with a printed board, places tested products | Scan, splat, convex parts, `scene.xml` | Keep ours. Add the object tests as the stage `qualify` |
| Collect, physics | An expert grasps by finger contact, without a camera | `demos.tidybot_expert` | Add `demos.tidybot_relook`: physics first |
| Collect, render | Draws each success with random light and materials in Isaac Sim | MuJoCo renderer | Same idea, simpler looks. No Isaac Sim needed |
| Train | Fine-tunes all of pi0.5 on 40 GPUs | LoRA with openpi | Keep ours. Theirs needs far more hardware |
| Serve and deploy | Server, station without PyTorch, safety layer | Not part of this testbed | Learn the checklist of section 2.9 |
| Product library | 1,218 products, CC BY 4.0 | `assets.r2s2r` holds 32 of them | In use. Now tested after conversion |

The modules are our own code. Protocol and pass marks follow upstream, and each file names its source.

### 2.2 The gate: drop, grip, settle

A scan can look perfect and still be useless. A collider may float, or a mass may be ten times too high.
The robot then fails, and you blame the policy. So test the object alone first.

| Test | What happens | Pass mark |
|---|---|---|
| Drop | The object falls 30 mm, tilted by 0, 7 and 15 degrees, and has 4 s | In the last second: drift up to 1 mm, speed up to 0.01 m/s. Lowest point within 1 mm of the bench. Load 0.9 to 1.1 of its weight |
| Grip | Two free jaws press with 8 N or 14 N, then rise by 60 mm. Two sides, three heights | Lift above 50 mm, tilt below 10 degrees, both jaws loaded, nothing left on the bench |
| Settle | The whole scene runs for 4 s without a robot | 0.5 mm sideways, 1 mm in height, 1 degree, 2 mm of overlap at the start |

The jaws are not a robot. Nothing pulls the object up except friction, so the grip test measures the object and not the controller.

Two jaws can carry a weight only up to this limit:

$$2\,\mu\,N \ge m\,g$$

Here $\mu$ is the friction, $N$ the force of one jaw, $m$ the mass, and $g$ is 9.81 m/s².
With $\mu = 0.65$ and $N = 8$ newtons the limit is 10.4 newtons, or 1.06 kg.
In the simulator the edge comes earlier. A box of 0.8 kg already misses the mark with 49.3 mm of lift.
MuJoCo contacts are soft, so a loaded contact creeps a little before it slides. The jaws also accelerate the box upward.
A 300 g tin passes with room to spare. An 8 kg "tin" with a wrong density fails.

`qualify.r2s2r` writes PASS or REWORK, together with the SHA-256 of `scene.xml`.
`demos.tidybot_relook` refuses a scene without a PASS. It also refuses a scene that changed after the test.
The pass marks are constants in the code. A parameter would invite someone to relax them until a bad scene passes.

One pass mark differs from upstream, and we set it after a first run. You should know why:

- Upstream allows 0.5 mm of height change. Our tool places each product 0.5 mm above the table, so that nothing overlaps.
- Two scenes therefore failed with height changes of 0.51 to 0.59 mm, while the sideways motion stayed below 0.004 mm.
- The mark is now 0.5 mm plus the known gap of 0.5 mm. An object that floats 3 mm high still fails, and a test checks that.

The gate has blind spots:

| It does not see | Consequence |
|---|---|
| The visual mesh | A collider that is smaller than the picture passes. Compare both by eye or with a volume check |
| The real friction | It uses the friction you wrote down. A guess stays a guess |
| Which way up | An object that falls over and lies still passes the drop test |
| Your robot | A real hand has another shape and force. Section 2.3 follows up on this |

### 2.3 Small errors, and a randomization that does nothing

A scan is never exact. So change the scene a little and run the same episodes again.
Upstream fixes nine variants before the first result. Fixing them early stops you from choosing the pleasant ones later.

We ran the OpenArm pick with 100 fixed starts for each variant:

| Variant | Successes of 100 | No grasp in reach | Lost and gained against the base |
|---|---|---|---|
| base | 88 | 12 | |
| pose, 2 mm and up to 2 degrees, four draws | 82, 82, 89, 83 | 18, 18, 11, 17 | 34 lost, 18 gained in 400 |
| mass 25 % down, up | 88, 88 | 12, 12 | 0, 0 |
| half the time step | 88 | 12 | 0, 0 |
| friction of the object 25 % down, up | 88, 88 | 12, 12 | 0, 0 |
| friction of object and hand 25 % down, up | 88, 88 | 12, 12 | 0, 0 |
| friction of object and hand at 5 % | 88 | 12 | 0, 0 |
| friction of object and hand at 1 % | 0 | 12 | 88 lost |

Read it in three steps.

First, every failure above the last row has the same cause: the planner finds no grasp in reach. Once the hand arrives, it holds.
A 2 mm shift moves some starts across the edge of the reach, in both directions. Better physics would not fix this. A better planner would.

Second, the row "friction of the object" looks like good news and is not.
With 25 % less, all 100 episodes end at the same height to the last bit. Even 5 % of the friction gives the same bits.
MuJoCo [chooses the friction of a contact](https://mujoco.readthedocs.io/en/stable/computation/index.html#contact) like this:

| Case | Friction of the contact |
|---|---|
| One geom has a higher `priority` | The value of that geom. The other one is ignored |
| Equal priority | The larger of the two values |

The fingers of the OpenArm and of the TidyBot have `priority="1"`. The object never has a say in the grasp.
With 25 % more, 88 lifts do change, by up to 0.26 mm. That comes from the table: table and object have equal priority, and now the object has the larger value.
The result of each episode stays the same.
If you randomize only the object, your log says "friction randomized" and your robot never feels it. Randomize the hand as well.

Third, 5 % is still enough because this hand is strong. Its two fingers press with about 130 N in total.
A tin of 2.45 N then needs a friction of only 2.45 / 130, which is about 0.02. The runs agree: 0.05 holds, 0.01 drops.
So this pick cannot tell you if your friction value is right. The grip test with 8 N is the sharper tool.

Before you trust any randomization, run its extreme values once. If nothing changes, find out why.

### 2.4 Physics first, looks later

A demonstration has two parts: the motion and the pictures. The motion decides about success. The pictures cost time.
So record the motion without a camera, throw away the failures, and draw only the successes.

`demos.tidybot_relook` stores all joint positions (`qpos`) of each control step. To draw, it writes them back and renders. No physics runs.

| Measured on 24 episodes, 12 processes | Value |
|---|---|
| Successful motions | 22 of 24 |
| Episodes in the dataset, four looks each | 88 |
| Physics for one motion | 4.2 s |
| Drawing and saving one look | 7.1 s |

Four recordings with a camera would repeat the same physics four times. Here it runs once.

Is a drawn-later picture the same picture? We compared an episode of 169 frames.
States and actions are identical. The pixels first were not: some differed by up to 148 gray levels, at the edges of moving parts.

The reason is a detail of MuJoCo. `mj_step` moves the joints last, so the body poses are one step old when it returns.
A normal recording therefore shows a picture that is 2 ms older than its state.
With updated body poses, both ways agree to one gray level. At 10 decisions per second, 2 ms do no harm. In a fast task they could.

### 2.5 Which looks to randomize

<p align="center">
  <img src="assets/looks.png" alt="Six columns of the same moment, exterior camera above and wrist camera below. The first column is the clean scene with a brown table. Three training looks have a green, a brown-red and an olive table. Two held-out looks have purple tables and colored light. The red tin, the products and the robot keep their own colors." width="960">
</p>

*Each column is the same moment of the same motion. Column 1 is clean. Columns 2 to 4 are training looks. The test uses looks like columns 5 and 6. The products are from the R2S2R library (InSpatio Team, CC BY 4.0, converted).*

| Property | Upstream (report, Table 8) | Here |
|---|---|---|
| Share of clean episodes | 30 % | 30 % |
| Light | Five presets, or one strong side light in 20 % | Position, strength, ambient light |
| Surfaces | Scanned materials | Plain colors for table and room |
| Exposure, color gain, noise | ±0.30 EV, ±3.5 %, 1.25 gray levels | The same |
| Mass | × 0.80 to 1.25 | Not in this plugin |
| Friction | × 0.70 to 1.40 | Not in this plugin. Read section 2.3 first |
| Camera pose | Not randomized. It is calibrated | Not randomized |

Two rules matter more than the ranges.

- Never change what the instruction names. If the task says "red tin", the tin stays red.
- Keep some looks for the test only. Our training never shows a blue to pink table. Otherwise the test asks what the training already answered.

Is the effort worth it? A small network had to find the tin on the table from one image.
It trained on 3,000 layouts and was tested on 500 new ones. The second training set only changes pixels: brightness, color gain and noise. That costs no rendering.

Median error in mm, mean of three training runs. In brackets: the share of images with an error below 20 mm.

| Training images | Test: clean | Test: training looks | Test: held-out looks |
|---|---|---|---|
| Clean only | 2.3 (100 %) | 21.2 (50 %) | 34.9 (26 %) |
| Clean, pixels changed | 2.9 (99 %) | 11.6 (71 %) | 23.1 (47 %) |
| Random looks | 3.0 (99 %) | 4.2 (98 %) | 13.4 (72 %) |

Always guessing the middle of the table gives 166 mm.

- The first column shows no useful difference. If you only test on clean images, you would pick the network that fails first.
- Changing pixels is free and gives almost half of the gain. Do it first.
- Random looks give the rest. A likely reason: they recolor the table alone and move the shadows, and a change of all pixels cannot. We did not test the reason.
- Even the best network is four times worse on held-out looks than on clean images. Randomization narrows the gap. It does not close it.

This is a test of seeing on one scene. It does not prove that a policy grasps better.

### 2.6 The same question for a robot policy

Now the network has to act. The four pi0.5 policies of our [testbed](../docs/robots.md) learned to move the red tin from 390 clean episodes.
They differ only in the random seed of the training.
Each one gets 100 starts that it never saw. Each start comes three times, once with each group of looks. Only the pictures differ.

| Looks in the test | Successes of the four policies | Of 400 | 95 % interval | Against clean: lost, gained |
|---|---|---|---|---|
| Clean | 5, 15, 34, 10 | 64 | 13 to 20 % | |
| Training looks | 3, 6, 10, 5 | 24 | 4 to 9 % | 57, 17 |
| Held-out looks | 1, 12, 13, 7 | 33 | 6 to 11 % | 54, 23 |

These policies saw neither group, so "training looks" is only the name of the group here.

- A new table color and new light cost about half of the successes or more. All four policies lose. Chance alone rarely does that (p = 0.0005 for held-out looks).
- The testbed counted 62 on the same starts with clean pictures, and here it is 64. The policy draws random numbers, so a repeated test moves by a few successes.
- The same data gives 5 successes with one training seed and 34 with another. That gap is larger than the effect of the looks. Train several seeds before you credit a change of the data.
- Some starts fail on clean pictures and work with a new look. A weak policy is near the edge in many starts, and any change can tip it.

Do random looks in the training repair this? We trained four more policies on the same 390 motions, each drawn with four looks.
Steps, batch size and test stayed the same. We fixed the main question before their training had finished: the successes on held-out looks.

| Looks in the test | Trained on clean pictures | Trained on random looks | Difference | p, by training run |
|---|---|---|---|---|
| Clean | 5, 15, 34, 10: 64 of 400 | 0, 20, 8, 3: 31 of 400 | -8 points | 0.37 |
| Training looks | 3, 6, 10, 5: 24 of 400 | 1, 24, 5, 6: 36 of 400 | +3 points | 0.86 |
| Held-out looks | 1, 12, 13, 7: 33 of 400 | 0, 21, 2, 5: 28 of 400 | -1 point | 0.89 |

This experiment does not show a benefit.

- The new policies score about the same with each look: 31 on clean pictures, 28 on held-out looks (p = 0.77). But they start lower, at 31 against 64. A policy that rarely succeeds has little to lose.
- The test compares training runs, because runs with the same data differ so much. Four against four can only show a large effect. The smallest p value that it can give is 0.03.
- So "no benefit shown" does not mean "no benefit". The small network of section 2.5 gained a lot, but it only had to see.
- Two side conditions differ. The training on clean pictures stopped once about half way and continued. Its pictures are also 2 ms older than the state (section 2.4).
- The success test of all these runs could not tell an upright tin from a tin on its head. We corrected the test later and have not repeated the runs. Both groups were judged by the same rule.

### 2.7 Look at the numbers that the network sees

All eight policies are weak, so we looked for a common cause. The training log gave the first hint.
It gives the mean loss of every 100 steps. In the second half of the training the lowest value is 0.002 and the highest 0.56.
Of these 386 means, 216 lie above 0.01.

The base of the TidyBot stands still in this task. Its pose still appears in the data, as three of the eleven values.
The training code of pi0.5 divides each value by its range in the data. That range goes from the 1 % to the 99 % quantile. For a value that never changes, this range is only noise.
The table shows the actions. The network learns them as changes from the current state, except for the gripper.

| Value | Range in the data | Largest scaled value |
|---|---|---|
| Base, position x and y | 0.018 and 0.012 mm | 9.5 and 17.7 |
| Base, heading | 0.015 mrad | 162 |
| Arm joints | 0.4 to 1.2 rad | 1.5 to 2.4 |

In 5 of the 390 motions the base moves a little: up to 0.11 mm and 1.3 mrad. The task does not depend on that.
After scaling, these are the largest numbers in the dataset, and the loss squares them.

`norm_check.py` computes how much loss these moments add if the network does not predict them. We compare that with the logs:

| Training data | Frames with a scaled value above 5 | Loss they add if the network does not predict them | Mean logged loss, per run |
|---|---|---|---|
| Table, clean pictures | 39 of 67,541 | 0.110 | 0.064 to 0.071 |
| Table, random looks | 152 of 270,164 | 0.110 | 0.060 to 0.077 |
| Kitchen | 26 of 68,834 | 0.002 | 0.002 |

So fewer than one frame in 1,000 can explain most of the logged loss. The kitchen data has only small outliers, up to 17, and its loss never passes 0.004.
Both groups of section 2.6 carry the same flaw, so their comparison stays fair.
Whether the flaw also costs successes is open. A new training must show it, and we have not run one.

Three habits follow:

- Print the range of each value before the training. A range of micrometres in a robot dataset is a warning.
- Give the range a lower limit, for example 1 cm for a position. Or leave out a value that never changes.
- Do not read a loss curve as noise. Here the jumps pointed to five motions.

### 2.8 A dataset can be valid and wrong

Upstream ships a checker for LeRobot datasets, the common format for robot demonstrations. We ran it on four of our own.

| Dataset | Episodes | Frames | Checker | Robot named in the file |
|---|---|---|---|---|
| TidyBot, table | 390 | 67,541 | passes | tidybot |
| TidyBot, counter | 283 | 43,018 | passes | tidybot |
| G1, table | 300 | 95,339 | passes | tidybot |
| G1, counter | 148 | 28,173 | passes | tidybot |

All four pass, and two carry the wrong robot name. The converter had a default value, and nobody set it for the G1.
A checker sees shapes and types. It cannot know what you meant. The job scripts now pass the robot name, and the published G1 table dataset names the right robot.

### 2.9 From the simulator to a robot

This part is reading, not our measurement. The report names four details that decided about its transfer:

| Detail | What goes wrong without it |
|---|---|
| The same control period in training and on the robot | The same actions run too fast or too slow |
| The same opening of the gripper at the start | The first image and state are already unknown to the policy |
| A schedule that blends overlapping action chunks | The arm jerks each time a new prediction arrives |
| Speed limits with headroom | The real arm lags behind the plan, and the images no longer match |

The order of a first run on hardware:

1. Leave the motor commands switched off. Upstream does this by default.
2. Compare the predicted motion with a safe motion on the screen.
3. Set the emergency stop within reach and test it.
4. Run at reduced speed with an empty table.
5. Run at reduced speed with the object.
6. Raise the speed only after all steps passed.

Upstream also clamps each command, limits its slope, and stops at a joint error above 10 degrees.
Its report states one gap: the runtime has no check for collisions between the arms and no workspace limit. Add both before you copy the design.

### 2.10 Read the published numbers like a reviewer

`claims.py` recomputes intervals and tests from the published counts. A small p-value means that chance alone rarely gives such a gap.

| Claim of the report | Counts | What the counts support |
|---|---|---|
| Randomization transfers | 81/88 against 50/88 known, 39/44 against 18/44 light, 32/40 against 22/40 new objects | Strong for known objects and light (p below 0.00001). Weaker for new objects (p = 0.03) |
| A better expert helps | 81/88 against 64/88, 39/44 against 33/44, 32/40 against 19/40 | Clear for known and new objects (p = 0.001 and 0.005). Not shown for light (p = 0.17) |
| 1,200 simulated demos match 180 real ones | 58/60 against 59/60, 40/44 against 42/44, 37/40 against 36/40 | No difference found. That is not a proof of equality: with 40 trials, a gap of 10 points stays hidden |
| A gate at 95 % | 4 of 4 episodes in the desktop example | Little. The Wilson interval for 4 of 4 starts at 51 %. You need 73 successes in 73 trials to show 95 % |

The most useful number hides in Table 5. In simulation, the policy without look randomization scored 94.0 %, the full one 96.0 %.
On the robot the same two scored 56.8 % and 92.0 %. A test in the training conditions could not see a gap of 35 points.
So always report a test with unseen conditions. A high score at home says little.

More limits to keep in mind:

- Trials with the same object are related. The true uncertainty is larger than these tests say.
- The simulated and the real set of new objects differ, so their scores do not compare directly.
- All real trials ran in one cell with one robot type and one task.
- Friction and contact stiffness were never measured, only assumed or randomized.
- The products come from a closed generator. You can use them, but you cannot make new ones the same way.

We also ran two upstream examples on our machine (`r2s2r_upstream_runs.json`):

| Example | Result |
|---|---|
| Desktop task in MuJoCo | Passes its gate: 4 of 4, twice |
| PiPER code policy, public products | 38 of 42 and one safety violation, so it fails its own gate of 95 %. One of 22 products does not convert, because MuJoCo has no textured transparency |

The upstream guide reports a failed gate for this policy as well. A gate that its own authors fail in public is a gate you can believe.

## 3. Prerequisites

| Need | For | How |
|---|---|---|
| Environment `core` | Everything except the network of section 2.5 and the policies of section 2.6 | `bash real2sim2real/envs/core.sh` |
| Environment `gsplat`, one GPU | `looks_probe train` | `bash real2sim2real/envs/gsplat.sh` |
| Environment `openpi`, four GPUs | The policies of section 2.6 | The notes at the top of [`real2sim2real/slurms/r2s_pi05.sh`](../slurms/r2s_pi05.sh) |
| `IMV_DATA` | Scenes and data | A folder outside the repository |
| A scene with a robot | All commands below | Quickstart of the [testbed](../README.md), or `openarm_truth` from the [OpenArm lesson](../openarm/README.md) |
| R2S2R products | `library_check` and the picture above | `python -m real2sim2real.plugins.objects_r2s2r fetch`, then the same with `convert` |

## 4. Quickstart

Run all commands from the root of the repository. `IMV_DATA` must be set.

Step 1. Test the scene:

```bash
PY=$IMV_DATA/real2sim2real/envs/core/bin/python
export SCENE=$IMV_DATA/real2sim2real/scenes/tabletop_r2s MUJOCO_GL=egl
$PY - <<'PYTHON'
import os
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle
if __name__ == "__main__":
    print(dispatch.run(SceneBundle(os.environ["SCENE"]), "qualify.r2s2r", {"workers": 1}))
PYTHON
```

You see `'status': 'PASS'`. With `REWORK`, the list `reasons` names the object and the failed test.

Step 2. Record motions once and draw each one four times. The plugin starts processes, so it needs a script file:

```bash
PY=$IMV_DATA/real2sim2real/envs/core/bin/python
export SCENE=$IMV_DATA/real2sim2real/scenes/tabletop_r2s MUJOCO_GL=egl
DEMO=$(mktemp -d)/relook_demo.py
cat > "$DEMO" <<'PYTHON'
import os
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle
if __name__ == "__main__":
    print(dispatch.run(SceneBundle(os.environ["SCENE"]), "demos.tidybot_relook", {"n_episodes": 8, "n_looks": 4}))
PYTHON
PYTHONPATH=. $PY "$DEMO"
```

Step 3. Repeat the measurements:

```bash
PY=$IMV_DATA/real2sim2real/envs/core/bin/python
S=$IMV_DATA/real2sim2real/scenes
export MUJOCO_GL=egl
$PY -m real2sim2real.r2s2r.claims
$PY -m real2sim2real.r2s2r.library_check
$PY -m real2sim2real.r2s2r.relook --scene $S/tabletop_r2s
$PY -m real2sim2real.r2s2r.robustness --scene $S/openarm_truth
```

The first three take under a minute each. The last one took 5 minutes with 28 processes.

Step 4. Train the small networks. This took 19 minutes on a V100 that other jobs used as well:

```bash
E=$IMV_DATA/real2sim2real/envs
D=$IMV_DATA/real2sim2real/runs/r2s2r/probe
export MUJOCO_GL=egl
$E/core/bin/python -m real2sim2real.r2s2r.looks_probe render --scene $IMV_DATA/real2sim2real/scenes/tabletop_r2s --out $D
$E/gsplat/bin/python -m real2sim2real.r2s2r.looks_probe train --data $D
```

Step 5. Test robot policies under new looks. This needs the openpi environment and one GPU per policy. The policies come from the training in [Robots and policies](../docs/robots.md) with `TAG=main`. The job took 24 minutes on four H200:

```bash
sbatch --export=ALL,TAG=main,REPO_ID=r2s/tidybot_tabletop_r2s real2sim2real/slurms/r2s_looks_eval.sh
$IMV_DATA/real2sim2real/envs/core/bin/python -m real2sim2real.r2s2r.look_compare
```

Step 6. Train on random looks. Run step 1 first, because the recording needs a PASS. The first command records, converts and computes the statistics. The second one trains four policies:

```bash
R=r2s/tidybot_tabletop_relook
S=$IMV_DATA/real2sim2real/scenes/tabletop_r2s
sbatch --export=ALL,SCENE=$S,DEMOS=demos.tidybot_relook,N_DEMOS=400,REPO_ID=$R real2sim2real/slurms/r2s_pi05_data.sh
sbatch --export=ALL,STAGES=train,TAG=relook,REPO_ID=$R,LOADER_WORKERS=8 real2sim2real/slurms/r2s_pi05.sh
```

The training took 4 hours 42 minutes, with two policies on each of two nodes. Then run step 5 again with `TAG=relook` and `REPO_ID=r2s/tidybot_tabletop_relook`.

Step 7. Check the scaled values of a dataset. This takes seconds and needs no GPU:

```bash
$IMV_DATA/openpi/venv/bin/python -m real2sim2real.r2s2r.norm_check --out norm_check.json table=r2s/tidybot_tabletop_r2s
```

Do this for every new dataset, after the stage `stats` and before the training. To compare with training logs, append each log file to the dataset name with a colon.

## 5. API/Interface

| Entry | Purpose |
|---|---|
| Plugin `qualify.r2s2r` | Tests the exported scene. Parameter: `workers` |
| Plugin `demos.tidybot_relook` | Parameters: `n_episodes`, `n_looks`, `seed`, `look_seed`, `split` (`train`, `clean`, `ood`), `require_qualified` |
| `plugins/qualify.py: require_pass(scene)` | Call it at the start of your own plugin. It raises `NotQualified` |
| `gates.py: qualify_object(scene_xml, body, required)` | Tests one object of any MuJoCo scene with meshes or boxes |
| `robustness.py: VARIANTS` | Add a row to test another error |
| `relook.py: sample_look(rng, split)` | The random looks. Change ranges here |
| `look_eval.py: LookEnv` | The robot environment whose cameras see a random look. Same start, same look for every policy |
| `look_compare.py: mcnemar(...)`, `permutation(...)` | Compare two looks for one policy, and two groups of training runs |
| `norm_check.py: check(...)` | Range of each value, scaled outliers and the loss that they can add |
| `claims.py: fisher(...)`, `trials_for_gate(rate)` | Compare two counts. Plan the size of a test |

An episode file has the fields of `demos.tidybot_expert`, plus `qpos` and `look`. The converter `policy/to_lerobot.py` reads it without a change.

To qualify scenes of your own, run step 1 for each one. `python -m real2sim2real.r2s2r.scenes_check SCENE ...` then writes one table.

## 6. Verification

| Check | Expected |
|---|---|
| The gate can fail | 8 kg object, 100 mm wide object, floating object, no jaw force and no friction all fail |
| Published rates | Each rate of the report equals a whole number of trials |

## 7. Exercises

1. Compute the heaviest object that two jaws can hold at 8 N. Then find the real edge: call `gates.grip` with several masses.
2. Your colleague randomizes the friction of all objects by ±30 % and reports a robust grasp. Which two questions do you ask?
3. A policy scores 19 of 20. May you claim 90 %? Use `trials_for_gate` and `wilson`.
4. Add a variant that shifts only the target by 5 mm. Predict first: will the grasp fail, or the planner?
5. Add the tin's own color to `sample_look`. What happens to an instruction that says "red tin"?

<details>
<summary>Answers</summary>

1. The formula gives $2 \mu N / g$, about 1.06 kg. The test ends below 0.8 kg, because the contact creeps while it holds.
2. What is the `priority` of the finger geoms? Did an extreme value change any episode?
3. No. The Wilson interval for 19 of 20 starts at 76 %. Even a perfect result needs 35 trials to show 90 %.
4. The planner. The hand has force to spare, and the reach is the edge that the 2 mm variants already touched.
5. The instruction becomes false in most images. The policy learns to ignore the color word.

</details>

## 8. Sources

| Topic | Source |
|---|---|
| Drop and grip protocol | Upstream `src/r2s2r/real2sim/qc/tabletop_fixture.py`, `product_motion.py` |
| Settle marks and variants | Upstream `src/r2s2r/real2sim/assembly/world.py`, `src/r2s2r/real2sim/qc/audit.py` |
| Physics apart from rendering | Upstream `src/r2s2r/collect/pipeline/physics.py`, `render.py` |
| Results, randomization, deployment | Report [arXiv 2612.21930](https://arxiv.org/abs/2612.21930), Tables 3, 4, 5 and 8, appendix D |
| Contact friction in MuJoCo | [MuJoCo documentation](https://mujoco.readthedocs.io/en/stable/computation/index.html#contact) |
| Licenses | [`NOTICE`](../../NOTICE) |
