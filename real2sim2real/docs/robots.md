# Robots and policies

Paths such as `results/...` start in the folder `real2sim2real/`. [Back to the start](../README.md)

## pi0.5 LoRA policies

Each run trains 4 LoRA seeds of `pi05_base` on the successful expert episodes of one scene. Each seed then runs 100 held-out episodes (seeds 1000 to 1099) in closed loop under `GuardedSim`.
The baseline is `pi05_droid` without training.

<!-- table:pi05 -->
| Robot, scene, task | Each seed, of 100 | All seeds | 95 % range | Without training |
| --- | --- | --- | --- | --- |
| TidyBot, table: pick and place | 5, 18, 29, 10 | 62 of 400 | 12.3 to 19.4 % | 0 of 100 |
| G1, table: pick and place | 20, 53, 35, 34 | 142 of 400 | 31.0 to 40.3 % | 0 of 100 |
| TidyBot, counter: remove and hold | 0, 2, 6, 6 | 14 of 400 | 2.1 to 5.8 % | 0 of 100 |
| G1, counter: remove and hold | 20, 63, 23, 38 | 144 of 400 | 31.4 to 40.8 % | 0 of 100 |
<!-- end:pi05 -->

Numbers from [`results/r2s_summary.json`](../results/r2s_summary.json). [`r2s_report.py`](../experiments/r2s_report.py) collects them there from one file for each seed, `results/pi05_*_seed*.json`.
The tabletop policies trained for 10,000 steps. The counter policies trained for 8,000 steps: TidyBot on 283 episodes, the G1 on 148.
"Without training" is `pi05_droid` as published. The range is a Wilson interval: the true share lies in it with 95 % confidence.

1. The training seed matters as much as the method. The G1 hold seeds range from 20 to 63 of 100.
   So the table gives every seed. The pooled Wilson interval treats all 400 episodes as independent and is too narrow for a new seed.
2. The G1 hold policy reaches 0.36 on held-out seeds. Its expert reaches 0.37 on the recorded seeds (148 of 400) and 0.44 on held-out seeds (87 of 200). It learned from the successes only.
3. The TidyBot hold policy stays at 0.035, far below its expert (283 of 300 recorded episodes, 0.94). In 385 of its 400 episodes the candle never lifts (`lifted` in the result rows).
4. pi0.5 DROID never succeeds without training. The DROID data has another robot, other cameras and another action space.
5. In the two tabletop LoRA rows, the success test could not tell a standing tin from one on its head. The stored files do not show whether that happened.
   The test tells them apart now, but I did not repeat these runs. The hold rows use another test, and 0 of 100 cannot get lower.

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

Run the next commands from the root of the repository.

1. Fetch the scene: a table with things on it, and the TidyBot in front of it.

```bash
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
pixi global install huggingface_hub    # only once: the command hf
hf download anatolicvs/r2s-tabletop-scene --repo-type dataset --local-dir $IMV_DATA/real2sim2real/scenes/tabletop_r2s
```

2. Record the demonstrations. A script picks up the tin 400 times, each time from another place. This job needs no GPU:

```bash
SCENE=$IMV_DATA/real2sim2real/scenes/tabletop_r2s    # the scene from step 1
REPO_ID=r2s/tidybot_tabletop_r2s                     # the name of the new training data, in the LeRobot format
sbatch --export=ALL,SCENE=$SCENE,REPO_ID=$REPO_ID,N_DEMOS=400 real2sim2real/slurms/r2s_pi05_data.sh
```

3. After this job, train four seeds, one on each GPU, and test each of them in 100 new layouts:

```bash
sbatch --export=ALL,SCENE=$SCENE,REPO_ID=$REPO_ID,STAGES="train eval droid" real2sim2real/slurms/r2s_pi05.sh
```

`train` fits the LoRA weights, `eval` tests them, and `droid` tests `pi05_droid` without training.
The job writes `results/pi05_tidybot_main_seed0.json` to `seed3.json`. Each file holds the number of successes and one row for each episode.

4. Put the new numbers into the table at the top of this page:

```bash
python3 -m real2sim2real.experiments.r2s_report       # results/pi05_*.json -> results/r2s_summary.json
python3 real2sim2real/experiments/tables.py           # results/r2s_summary.json -> the table
```

## Watch the training and its versions

The training writes TensorBoard event files. [MLflow tracking](../../integrations/mlflow_tracking/README.md) turns them into curves and versions.
Look at `train/loss` with all seeds in one plot. The curve shows whether the training runs well. Only the 100 test episodes show whether the robot can do the job.

```bash
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --match real2sim2real/              # step, loss and remaining time of each run
$PY -m integrations.mlflow_tracking.track versions pi05-r2s-tidybot-tabletop-lora    # all versions of the weights, with a download command
bash integrations/mlflow_tracking/serve.sh                                           # the curves in the browser, until Ctrl+C
```

## Preview before the motion

The plugin `demos.openarm_preview` simulates a grasp many times before the arm moves.
The idea comes from the Metamorphysics paper ([arXiv 2612.29337](https://arxiv.org/abs/2612.29337), section III-C).

1. The plugin lists every approach that the arm reaches: turn, tilt and grasp height.
2. It copies the hand, the table and the objects into Metamorphysics, eight times for each approach.
3. Each copy gets its own error in pose, friction and mass.
4. The approach with the best success rate wins. A tie goes to the approach that moves the neighbours least.
5. MuJoCo executes this approach once, under GuardedSim.

<!-- table:preview -->
| Planner, 100 new layouts | Scene from video | Scene from video, with errors | True scene | True scene, with errors |
| --- | --- | --- | --- | --- |
| Default plan (`demos.openarm_pick`) | 72.0 % | 76.0 % | 80.0 % | 80.0 % |
| First approach of the longer list | 77.0 % | 83.0 % | 100.0 % | 100.0 % |
| Preview in Metamorphysics | 99.0 % | 98.3 % | 100.0 % | 100.0 % |
<!-- end:preview -->

Numbers from [`results/openarm_preview_benchmark.json`](../results/openarm_preview_benchmark.json).

"Scene from video" comes from an earlier version of the test room.
"Perturbed" gives the planner a wrong pose, with a standard deviation of 5 mm and 0.05 rad. It also changes mass and friction by up to 30 %.
In the true scene the longer list alone gives the gain. In the scene from video the preview adds 22 and 15 points to it.
One pick needs about 104 core seconds of preview, so it fits a choice before the motion.
Both engines are simulators and share the scanned shapes. The test shows a better choice in simulation, not on a real arm.

To repeat the table, install the simulator, fetch the two scenes and run the 100 layouts:

```bash
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
R=$IMV_DATA/real2sim2real
bash real2sim2real/envs/mmp.sh
hf download anatolicvs/openarm-r2s-scenes --repo-type dataset --local-dir $R/openarm_release
$R/envs/mmp/bin/python -m real2sim2real.openarm.preview_benchmark run --root $R/openarm_release --out $R/openarm_preview --seeds 100 200
$R/envs/mmp/bin/python -m real2sim2real.openarm.preview_benchmark report --out $R/openarm_preview
```

`--seeds 100 200` means the layouts 100 to 199. For a first look, take `--seeds 100 102`: two layouts took 16 minutes on a node with 4 V100 GPUs.
`report` prints the success rate of each planner and writes `results/openarm_preview_benchmark.json`.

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

Four seeds learned to walk. Then each of them had to walk, and to take pushes from 12 sides:

<!-- table:walking -->
| Seed | Falls in walks of 20 s | Error of the walking speed | Pushes survived | Strongest push, walking | Strongest push, standing |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 of 100 | 0.071 m/s | 74 % | 568 N | 652 N |
| 1 | 0 of 100 | 0.067 m/s | 70 % | 581 N | 633 N |
| 2 | 0 of 100 | 0.069 m/s | 77 % | 628 N | 642 N |
| 3 | 0 of 100 | 0.056 m/s | 71 % | 571 N | 642 N |
<!-- end:walking -->

Numbers from [`g1_loco.json`](../results/g1_loco.json), [`g1_loco_push.json`](../results/g1_loco_push.json) and [`g1_loco_push_force.json`](../results/g1_loco_push_force.json).

- "Pushes survived": a kick changes the speed of the walking robot by 1.0 to 3.5 m/s at once. Each seed gets 2,880 kicks.
- "Strongest push": a force on the torso for 0.05 s. The robot still stands after it. The number is a mean over 12 directions and 5 moments of a step.

I use seed 3, because it follows the walking command best. Seed 2 survives more pushes.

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

<!-- table:hold -->
| Robot | Script, seeds for the training data | Script, new seeds | With friction 0.02 |
| --- | --- | --- | --- |
| TidyBot | 49 of 50 (89.5 to 99.6 %) | 186 of 200 (88.6 to 95.8 %) | 0 of 20 |
| G1 | 18 of 50 (24.1 to 49.9 %) | 87 of 200 (36.8 to 50.4 %) | 0 of 20 |
<!-- end:hold -->

Numbers from [`mipnerf360_counter_tidybot.json`](../results/mipnerf360_counter_tidybot.json) and [`mipnerf360_counter_g1.json`](../results/mipnerf360_counter_g1.json).
The G1 never fell. Most of its failures are a candle that slips more than 10 mm in the hand. With almost no friction, neither robot can hold it, so nothing else carries the candle.
The code is `experiments/mipnerf360_hold.py` (stages `prepare`, `feasibility`, `robot`, `expert`) and `robots/hold.py` (the success rules).
Section [pi0.5 LoRA policies](#pi05-lora-policies) trains pi0.5 on the expert episodes of this scene.
