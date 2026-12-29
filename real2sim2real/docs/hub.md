# Weights, data and the browser playground

Paths such as `results/...` start in the folder `real2sim2real/`. [Back to the start](../README.md)

## Weights and data on the Hub

The trained weights and the recorded demonstrations of this testbed are public on Hugging Face.
Each repository holds a `backup.json` with the size and SHA-256 of every file.

| Repository | Content |
|---|---|
| [`pi05-r2s-tidybot-tabletop-lora`](https://huggingface.co/anatolicvs/pi05-r2s-tidybot-tabletop-lora) | pi0.5 LoRA, TidyBot tabletop, 4 seeds, step 9999 (see [pi0.5 LoRA policies](robots.md#pi05-lora-policies)) |
| [`pi05-r2s-g1-tabletop-lora`](https://huggingface.co/anatolicvs/pi05-r2s-g1-tabletop-lora) | pi0.5 LoRA, G1 tabletop, 4 seeds, step 9999 (see [pi0.5 LoRA policies](robots.md#pi05-lora-policies)) |
| [`r2s-tidybot-tabletop-demos`](https://huggingface.co/datasets/anatolicvs/r2s-tidybot-tabletop-demos) | 390 expert episodes, LeRobot v2.1 |
| [`r2s-g1-tabletop-demos`](https://huggingface.co/datasets/anatolicvs/r2s-g1-tabletop-demos) | 300 expert episodes, LeRobot v2.1 |
| [`g1-dex3-walking-policy`](https://huggingface.co/anatolicvs/g1-dex3-walking-policy) | G1 walking controller as ONNX (see [G1 walking controller](robots.md#g1-walking-controller)) |
| [`eyeful-kitchen-sparse160-3dgut`](https://huggingface.co/anatolicvs/eyeful-kitchen-sparse160-3dgut) | 3DGUT base splat of the Eyeful kitchen (see [ArtiFixer](comparisons.md#artifixer-when-a-generative-fixer-helps)) |
| [`eyeful-kitchen-sparse160-colmap`](https://huggingface.co/datasets/anatolicvs/eyeful-kitchen-sparse160-colmap) | Its 478 photos and the COLMAP model |
| [`artifixer-eyeful-kitchen-outputs`](https://huggingface.co/datasets/anatolicvs/artifixer-eyeful-kitchen-outputs) | Repaired views and splats of the kitchen (see [ArtiFixer](comparisons.md#artifixer-when-a-generative-fixer-helps)), research or evaluation only |
| [`r2s-tabletop-scene`](https://huggingface.co/datasets/anatolicvs/r2s-tabletop-scene) | The full tabletop scene with both robots |
| [`r2s-photos-to-pick-scenes`](https://huggingface.co/datasets/anatolicvs/r2s-photos-to-pick-scenes) | 36 scenes from 5, 9 or 17 photos, for non-commercial use only ([how to start from them](your_own_photos.md#start-from-the-finished-scenes)) |

Fetch one seed, then check each file against `backup.json`:

```bash
pixi global install huggingface_hub    # only once: the command hf
hf download anatolicvs/pi05-r2s-g1-tabletop-lora \
  --include "main_seed1/*" --include backup.json --local-dir pi05_r2s_g1_lora
```

The last line prints the number of checked files and `0 problems`. Without `--include`, drop `--partial`.

A program of this folder that loads published weights looks for them in a fixed order (`tools/weights.py`).
It prints one line that says what happened:

| Case | Line |
|---|---|
| The path is on the computer. | `[weights] on this computer: PATH` |
| The path is missing, and its repository holds it. | `[weights] fetched from the Hub: REPOSITORY at COMMIT, 18 files, 6.3 GB, each SHA-256 equal to backup.json` |
| No repository holds it. | `[weights] PATH is not on this computer and not in REPOSITORY. This script trains it: SCRIPT` |

The third case starts no training. The header of the script shows the command.
For a run with a record in MLflow, `track.py rerun` submits the job again. See [Run a training again, train it again](../../integrations/mlflow_tracking/README.md#run-a-training-again-train-it-again).
Four places use this order: the policy server (`policy/openpi_r2s.py serve`), `experiments/policy_speed.py`, the G1 walking controller (`robots/g1_loco/player.py`) and `slurms/r2s_looks_eval.sh`.

Test of 2026-12-28: we moved the folder `phone_near_1000_seed0/9999` of the pi0.5 policy aside.
`experiments/policy_speed.py` then fetched its 18 files with 6.3 GB, and the policy answered. The whole command took 3 min 30 s.
The fetched files and the files that we moved aside have the same SHA-256.
The pi0.5 weights derive from Gemma, so the Gemma Terms of Use apply. Each repository holds the terms and the notice.
The Mip-NeRF 360 scenes stay off the Hub, and so does everything made from them. [Remove and hold on a scanned counter](robots.md#remove-and-hold-on-a-scanned-counter-mip-nerf-360) tells why.

## Browser playground

The [playground](https://huggingface.co/spaces/anatolicvs/real2sim2real-playground) is a static page. It has no server.
The visitor picks a robot, a layout and a finger friction. MuJoCo WebAssembly then computes the episode in the browser.

| File | Task |
|---|---|
| `space/runner.py` | Names the three scenes and runs one scripted episode |
| `space/web_data.py` | Packs a scene: physics model, display meshes, motor commands of 30 layouts, success rule |
| `space/web/sim.js` | Runs the physics and applies the success rule in the browser |
| `space/build.py` | Builds the page, checks it for internal data and pushes it |
| `space/playground.sh` | The same steps by hand, with one command each |
| `space/benchmark.py` | Measures the success rate of the TidyBot scene for each friction |

The script plans each layout with the object poses. So the page replays its motor commands and does not plan again.
In the exact OpenArm scene, WebAssembly gives the outcome of native MuJoCo in every tested layout.
In the scene from the video it also agrees in all 30 layouts of the page. The arm lifts the tin in 20 of them. In the other 10 the tin is out of reach.

<!-- table:browser -->
| Finger friction of the TidyBot | Tin on the goal | 95 % range |
| --- | --- | --- |
| 0.7 | 189 of 200 | 90.4 to 96.9 % |
| 0.2 | 46 of 50 | 81.2 to 96.8 % |
| 0.05 | 47 of 50 | 83.8 to 97.9 % |
| 0.02 | 0 of 50 | 0.0 to 7.1 % |
<!-- end:browser -->

The first row is the friction of the real pads. Numbers from [`results/space_tidybot.json`](../results/space_tidybot.json). This table has the scanned objects, so it is harder than the table of `results/tidybot_expert_synthetic.json`.

### Update the page by hand

`space/playground.sh` has one short command for each step. It needs pixi and no GPU. Without a command it prints this list.

```bash
real2sim2real/space/playground.sh setup      # once: a small Python environment
real2sim2real/space/playground.sh build      # download the scenes and pack the page, about 2 minutes
real2sim2real/space/playground.sh look       # open http://localhost:8000 and run each scene once
export HF_TOKEN=...                          # a Hugging Face token with write access
real2sim2real/space/playground.sh publish    # shows the target and asks before the upload
real2sim2real/space/playground.sh status     # what is online now
```

To publish to your own Space, put its name before the command: `SPACE=name/my-space`.
To undo an update, open the Space, then Files, then History, and restore the earlier commit.

If you have a new scene from the video, do these steps before `build`:

1. Run `sbatch real2sim2real/slurms/r2s_openarm.sh`. It makes the scene on one GPU in about 5 minutes.
2. Run `playground.sh scene RUN_FOLDER`. It tests 50 picks and copies the scene to the release folder. The old scene stays beside it.
3. Write the new numbers into the text of the dataset entry (`$IMV_DATA/hf_backup/items.toml`).
4. Run `playground.sh dataset`. It checks the licenses and private data, asks, and uploads.
5. Run `playground.sh pin REVISION` with the dataset revision that `status` prints.
