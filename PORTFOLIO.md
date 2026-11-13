# Portfolio Plan

## Overview

The portfolio must show two abilities: deep reinforcement learning and computer vision for robots.
A visitor must be able to operate the evidence.
Each item below has a claim, the proof, the interactive view and its state.
An item counts as done only when the proof is a measured number and the view opens in a browser.

```mermaid
flowchart LR
    P1[1 PPO from scratch] --> P2[2 GPU-scale PPO on the SO-101]
    P2 --> P3[3 Sim-to-sim transfer]
    P3 --> P4[4 Vision policy from pixels]
    P2 --> P5[5 One evaluation protocol for all policies]
    P6[6 Imitation learning: ACT] --> P5
    P4 --> P7[7 Real SO-101 arm]
    P6 --> P7
    P8[8 Perception: calibration, success detector] --> P7
    P9[9 Real-to-sim scene from a splat] --> P7
    P5 --> P10[10 Portfolio site]
    P7 --> P10
```

## Items

| # | Claim | Proof (number) | Interactive view | Code | State |
|---|---|---|---|---|---|
| 1 | I can write DQN, PPO and SAC by hand. | Return curves over 5 seeds against Stable-Baselines3. | Training curves in the Rerun web viewer. | `reinforcement_learning/exercises/`, `slurms/course_rl.sh`, `tools/tb_to_rrd.py` | Code written. Seeds and comparison not run. |
| 2 | I can train a manipulation policy at GPU scale. | `SO101PickCube`: success 0.997 after 1000 PPO iterations, 20 min on one H200. | The policy in the playground web viewer. | `slurms/playground_rl.sh`, `slurms/playground_view.sh` | Done for 1 seed. 5 seeds not run. |
| 3 | My policy does not depend on the training simulator. | Plain CPU MuJoCo: 3 of 3 and 5 of 5 episodes succeeded. | Episode recordings in the Rerun web viewer. | `tools/sim2sim_eval.py` | Works. 100 episodes and recordings not done. |
| 4 | I can train a policy from camera pixels. | `SO101PickCubeVision` success rate in training and in CPU MuJoCo. | Wrist-camera stream next to joint plots in Rerun. | `slurms/playground_rl.sh`, `slurms/playground_view.sh` with `MODE=record` | Training in progress. |
| 4b | I can train a humanoid locomotion policy. | Digit V3 velocity tracking on flat ground: mean reward and tracking error after 12,000 PPO iterations. | A video of the policy that walks in MuJoCo. | `slurms/mjlab_rl.sh` | Chain verified with a 60-iteration run: checkpoints and ONNX export. Full run in progress (Slurm 25768273). |
| 5 | I evaluate RL and imitation policies with one protocol. | Success rate, staged score and inference latency in `_result.json`. | A results table on the portfolio page. | `integrations/robodojo/` | Works for the PPO policy: 5 of 5, 2.1 ms latency. |
| 6 | I can train a transformer policy from demonstrations. | ACT on PushT: success rate on the 50-episode protocol. | Videos of failed episodes. | `slurms/physicalai_fit.sh` | Chain verified with a 300-step run: checkpoint, benchmark, ONNX export. Full 70,000-step run in progress (Slurm 25766181). |
| 7 | My simulation policy works on a real arm. | Real SO-101: successes out of 20 trials, with the same metric. | Real episode recordings in Rerun, next to the simulated ones. | `mujoco_playground` deploy code | Needs the hardware. |
| 8 | I can build the perception around the arm. | Reprojection error of the calibration. Precision and recall of the success detector. | Detections over the overhead video. | PoRA chapters 6 to 10, `examples-monorepo` | Not started. |
| 9 | I can rebuild a real scene in simulation. | Position error of the detected objects against a tape measure. | The splat and the 3D boxes in a browser. | `splat_analyzer`, `VLSplat` | Not started. |
| 10 | A visitor can check all of this in a browser. | A public page with every view above. | The page itself. | `tools/serve_recordings.py` as the base | Local page works. No public hosting yet. |

## What Makes It Convincing

| Rule | Reason |
|---|---|
| Report seeds and confidence intervals. | One seed proves nothing. |
| Show a failure and its cause for each item. | Diagnosis shows understanding. A success curve does not. |
| Keep a baseline next to each learned result. | A state policy next to the vision policy. Stable-Baselines3 next to the hand-written PPO. |
| Tie each item to the theory. | Link the digest of the PoRA chapter that explains it. |
| Make each view interactive. | A visitor moves the timeline or the camera. A video is the fallback. |

## Order of Work

1. Finish item 4: wait for the vision run, then record episodes with `MODE=record`.
2. Finish item 6: one full ACT run on PushT, then the benchmark.
3. Put the ACT policy behind the RoboDojo protocol. Item 5 then covers RL and imitation learning.
4. Run 5 seeds for items 1 and 2. Add the Stable-Baselines3 comparison.
5. Add episode recording to `tools/sim2sim_eval.py`, so item 3 has a view.
6. Build item 10 as a static page from the recordings. Decide where to host it.
7. Buy the SO-101 pair. Then do items 7 and 8.
8. Do item 9 after the first real episodes.

## Open Decisions

| Decision | Options |
|---|---|
| Hosting of the public page | GitHub Pages of a public repository, or a private page with a share link. Recordings can be large. |
| Public or private code | This repository is private and holds private interview material in `sim/`. A public portfolio needs a separate repository. |
| Container for Isaac Sim | Needed only for the RoboDojo simulator and RoboLab. It breaks the pixi and uv rule. |
