# Robots and policies

Paths such as `results/...` start in the folder `real2sim2real/`. [Back to the start](../README.md)

## pi0.5 LoRA policies

Each run trains 4 LoRA seeds of `pi05_base` on the successful expert episodes of one scene. Each seed then runs 100 held-out episodes (seeds 1000 to 1099) in closed loop under `GuardedSim`.
The baseline is `pi05_droid` without training.

| Robot, scene, task | Training data | Successes of seeds 0, 1, 2, 3 (of 100 each) | All seeds, Wilson 95 % | pi0.5 DROID |
|---|---|---|---|---|
| TidyBot, tabletop, pick and place | Expert episodes, 10,000 steps | 5, 18, 29, 10 | 62 of 400, 0.123 to 0.194 | 0 of 100 |
| G1, tabletop, pick and place | Expert episodes, 10,000 steps | 20, 53, 35, 34 | 142 of 400, 0.310 to 0.403 | 0 of 100 |
| TidyBot, counter, remove and hold | 283 episodes, 43,018 frames, 8,000 steps | 0, 2, 6, 6 | 14 of 400, 0.021 to 0.058 | 0 of 100 |
| G1, counter, remove and hold | 148 episodes, 28,173 frames, 8,000 steps | 20, 63, 23, 38 | 144 of 400, 0.314 to 0.408 | 0 of 100 |

Sources: `results/pi05_<robot>_<tag>_seed<s>.json` and `results/pi05_droid_<robot>_<tag>.json`.
`experiments/r2s_report.py` pools the seeds into `results/r2s_summary.json`.

1. The training seed matters as much as the method. The G1 hold seeds range from 20 to 63 of 100.
   So the table gives every seed. The pooled Wilson interval treats all 400 episodes as independent and is too narrow for a new seed.
2. The G1 hold policy reaches 0.36 on held-out seeds. Its expert reaches 0.37 on the recorded seeds (148 of 400) and 0.44 on held-out seeds (87 of 200). It learned from the successes only.
3. The TidyBot hold policy stays at 0.035, far below its expert (283 of 300 recorded episodes, 0.94). In 385 of its 400 episodes the candle never lifts (`lifted` in the result rows).
4. pi0.5 DROID never succeeds without training. The DROID data has another robot, other cameras and another action space.
5. In the two tabletop LoRA rows, the success test could not tell a standing tin from one on its head. The stored files do not show whether that happened.
   The test tells them apart now, but these runs are not repeated. The hold rows use another test, and 0 of 100 cannot get lower.

## Policy

| Item | Value |
|---|---|
| Config | `pi05_r2s_tidybot_lora` in `policy/openpi_r2s.py`: pi0.5, Gemma 2B with LoRA, action expert with LoRA, no EMA |
| Inputs | Exterior camera, wrist camera (224 x 224), state of 11 numbers, instruction |
| Actions | Base x, y, heading, 7 arm joints (as changes), gripper (absolute), 10 steps per query |
| Data | `policy/to_lerobot.py`: successful episodes only, 10 Hz |
| Rollout | `policy/rollout.py`: one policy server per GPU, `TidyBotEnv.step` under `GuardedSim`, Wilson 95 % interval |
| Baselines | `pi05_droid` without training (`--mode droid`); a LoRA trained in another scene (`EVAL_SCENE`) |

## Train it yourself

You need a Slurm cluster with GPUs. Three things must be there first:

| What | How |
|---|---|
| Core environment | `bash real2sim2real/envs/core.sh` |
| Submodules | `git submodule update --init third_party/spz third_party/openpi third_party/mujoco_menagerie` |
| openpi with the checkpoints `pi05_base` and `pi05_droid` | the head of `slurms/openpi_finetune.sh` tells how |

Run the next commands from the root of the repository. First fetch the scene:

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
hf download anatolicvs/r2s-tabletop-scene --repo-type dataset --local-dir $IMV_DATA/real2sim2real/scenes/tabletop_r2s
```

Then record the demonstrations. This job needs no GPU:

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
sbatch --export=ALL,SCENE=$IMV_DATA/real2sim2real/scenes/tabletop_r2s,REPO_ID=r2s/tidybot_tabletop_r2s,N_DEMOS=400 real2sim2real/slurms/r2s_pi05_data.sh
```

Then train four seeds and test them:

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
sbatch --export=ALL,SCENE=$IMV_DATA/real2sim2real/scenes/tabletop_r2s,REPO_ID=r2s/tidybot_tabletop_r2s,STAGES="train eval droid" real2sim2real/slurms/r2s_pi05.sh
```

## Watch the training and its versions

The job writes TensorBoard event files, and [MLflow tracking](../../integrations/mlflow_tracking/README.md) turns them into curves and versions. The experiment is `real2sim2real`. Read `train/loss` with all seeds in one plot. The success rate comes from the rollouts after the training, not from this curve.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --match real2sim2real/    # step, loss and remaining time in the terminal
$PY -m integrations.mlflow_tracking.track versions pi05-r2s-tidybot-tabletop-lora    # weights with their download command
bash integrations/mlflow_tracking/serve.sh    # curves in the browser; stays open until Ctrl+C
```

## Preview before the motion

The plugin `demos.openarm_preview` simulates a grasp many times before the arm moves.
The idea comes from the Metamorphysics paper ([arXiv 2612.29337](https://arxiv.org/abs/2612.29337), section III-C).

1. The plugin lists every approach that the arm reaches: turn, tilt and grasp height.
2. It copies the hand, the table and the objects into Metamorphysics, eight times for each approach.
3. Each copy gets its own error in pose, friction and mass.
4. The approach with the best success rate wins. A tie goes to the approach that moves the neighbours least.
5. MuJoCo executes this approach once, under GuardedSim.

| Planner, 100 held-out seeds each | Scene from video | Same, perturbed | True scene | Same, perturbed |
|---|---|---|---|---|
| Default plan (`demos.openarm_pick`) | 72 % | 76 % | 80 % | 80 % |
| First approach of the longer list | 77 % | 83 % | 100 % | 100 % |
| Preview in Metamorphysics | 99.0 % | 98.3 % | 100 % | 100 % |

"Scene from video" comes from an earlier version of the test room.
"Perturbed" gives the planner a wrong pose, with a standard deviation of 5 mm and 0.05 rad. It also changes mass and friction by up to 30 %.
In the true scene the longer list alone gives the gain. In the scene from video the preview adds 22 and 15 points to it.
One pick needs about 104 core seconds of preview, so it fits a choice before the motion.
Both engines are simulators and share the scanned shapes. The test shows a better choice in simulation, not on a real arm.

```bash
bash real2sim2real/envs/mmp.sh
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export R2S_ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
OUT=$R2S_ROOT/openarm_preview
$R2S_ROOT/envs/mmp/bin/python -m real2sim2real.openarm.preview_benchmark run --root $R2S_ROOT/openarm_release --out $OUT --seeds 100 200
$R2S_ROOT/envs/mmp/bin/python -m real2sim2real.openarm.preview_benchmark report --out $OUT
```

## G1 walking controller

The G1 policy of the mission sends a walking command and arm and finger targets.
A learned controller turns the walking command into leg and waist targets (`robots/g1_loco/`).

| Item | Value |
|---|---|
| Model | `unitree_g1/g1_with_hands.xml` of MuJoCo Menagerie, changed in code through MjSpec |
| Observation | 89 numbers: body velocity, gyro, gravity, command, leg and waist joints, arm joints, last action, gait phase |
| Action | 15 targets: 12 leg joints and 3 waist joints, 50 Hz |
| Training | PPO of MuJoCo Playground, 600 million steps, arms and fingers follow random targets, random hand load 0 to 0.5 kg |
| Command range | Forward -0.5 to 0.8 m/s, sideways 0.3 m/s, turn 0.8 rad/s, 20 % standing |
| Result | 4 seeds, 0 falls each; selected seed: walking error 0.056 m/s, turn error 0.027 rad/s (`results/g1_loco.json`) |
| Pushes | 12 directions, 1.0 to 3.5 m/s, 2,880 pushes for each seed while walking. The selected seed 3 survives 71 %, seed 2 survives 77 % (`robots/g1_loco/push_test.py`, `results/g1_loco_push.json`; [how to choose a seed](../../interactive_math/learning/06_choosing_a_policy.py)) |
| Pushes with a force | 0.05 s on the torso, 12 directions, 5 moments of the gait cycle, arms still. Strongest push before a fall while walking: 568, 581, 628 and 571 N for seeds 0 to 3. While standing: 652, 633, 642 and 642 N (`results/g1_loco_push_force.json`) |

The evaluation runs the same model in CPU MuJoCo without pushes or noise. It makes no claim about a real robot.

## Remove and hold on a scanned counter (Mip-NeRF 360)

<p align="center">
  <img src="../assets/mipnerf360_hold.png" alt="The remove-and-hold scenario as tiles: the shipped COLMAP model of the Mip-NeRF 360 counter photos, metric depth, the splat and its depth, Florence-2 and SAM 2.1 masks, occlusion-aware hulls, physics and the MuJoCo export, then the TidyBot branch and the G1 branch with the hold check." width="920">
</p>

Read from left to right: the top row builds the scene from public photos; the bottom row runs each robot.

The task: take the white candle off the kitchen counter and hold it in the air.
A plain pick and place ends with the object on a table. Here the hand alone must carry it, by friction.
The scene comes from the 240 photos of the Mip-NeRF 360 scene `counter` (Barron et al., CVPR 2022).
Its page states no license. So the photos, splat, meshes, demonstrations and trained weights stay out of git and off the Hub. The results files hold numbers only.

| Rule of a success | Value | Reason |
|---|---|---|
| Lifted | Object bottom 0.10 m above the counter top | More than three times the 3 cm that the experts call "lifted" |
| Free | No contact except the hand | Rules out a hidden second support, such as the robot base |
| Two sides | The hand touches the object from two sides | One finger alone cannot hold by friction |
| Removed | Outside the counter top, or carried 0.15 m | Off its support, not only above it |
| Held | 3.0 s in a row, slip below 10 mm | A dropped candle falls 0.10 m in 0.14 s |

| Robot | Scripted expert, held-out seeds | Friction test |
|---|---|---|
| TidyBot | 186 of 200, Wilson 95 % 0.886 to 0.958 | Pad friction 0.02: 0 of 20 |
| G1 | 87 of 200, Wilson 95 % 0.368 to 0.504, 0 falls; most failures are in-hand slip above 10 mm | Hand friction 0.02: 0 of 20 |

Sources: `results/mipnerf360_counter_tidybot.json`, `results/mipnerf360_counter_g1.json`, `results/mipnerf360_counter_scene.json`.
The code is `experiments/mipnerf360_hold.py` (stages `prepare`, `feasibility`, `robot`, `expert`) and `robots/hold.py` (the success rules).
Section [pi0.5 LoRA policies](#pi05-lora-policies) trains pi0.5 on the expert episodes of this scene.
