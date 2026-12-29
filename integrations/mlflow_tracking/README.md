# MLflow tracking: watch a training, version the result

## Overview

A training job runs for hours on another machine. Three questions come up each time. How far is it, and does the loss still fall? Which settings and which code made this run? Which weights belong to it?

This folder answers them with [MLflow](https://mlflow.org/docs/latest/ml/tracking/) and changes no training code. The trainers of this repository already write [TensorBoard](https://www.tensorflow.org/tensorboard) event files. `track.py` reads these files and writes MLflow runs. The weights stay on the Hugging Face Hub, and a model version stores their commit.

<p align="center">
  <img src="assets/flow_int-mlflow-tracking-flow.png" alt="A training job writes TensorBoard event files and never talks to a server. At its start, the job also stores a stamp with the commit and the open changes of the code. track.py sync reads both every 60 s and writes MLflow runs. The browser shows the curves. The trained weights go to the Hugging Face Hub. track.py register reads the commit and the file hashes there and stores a model version that points to the run." width="770">
</p>

*Top row: what you watch during a training. Lower row: what you store after it.*

## Core Architecture

| Term | Meaning here | Example |
|---|---|---|
| Experiment | All runs of one lesson. It is the first folder below `$TENSORBOARD_ROOT`. | `real2sim2real` |
| Run | One training with one seed. It is one folder with event files. | `pi05_r2s_tidybot_lora_relook_seed0_26359047` |
| Parameter | A setting that stays constant in a run. | `seed = 0`, `steps = 10000` |
| Metric | A number that the trainer logs again and again. | `train/loss` |
| Model version | One set of weights, with its Hub commit and one SHA-256 over all weight files. | `gr00t-n1-2b-cansort-finetunes` version 2 |
| Alias | A movable name for one version. | `published`, `best` |

| Decision | Reason |
|---|---|
| The job does not talk to the server. | A stopped server or a closed port cannot stop a training. Compute nodes need no network access to it. |
| A second `sync` sends only new points. | MLflow stores the time of the last point as the tag `events.until_ms`. |
| A curve has at most about 1,000 points in MLflow. | A trainer that logs each of 30,000 steps would slow down the page. The event file keeps every point. |
| MLflow stores no large weights. | One GR00T N1 checkpoint has 8.7 GB, and the Hub already keeps each commit. |

What belongs to the version of a run:

| Part | Where it comes from | Where you see it |
|---|---|---|
| Settings | The text summary `hparams`, `config`, `settings` or `flags` of the event file. | Parameters of the run |
| Code | | Source commit of the run. The artifact folder `code/` holds `changes.patch.gz` with the changes that had no commit. |
| Data | `track.py register --data`, with the commit of the Hub dataset. | Datasets of the run |
| Weights | `track.py register --repo`, with the commit of the Hub model. | Model registry |

A run from before the stamp has the tag `code.version = guess`. Its commit is the last one before the start, and changes without a commit are unknown.

## Prerequisites

| Need | Value |
|---|---|
| [pixi](https://pixi.sh) | It downloads `uv`, and `uv` builds the environment. |
| Disk | About 1 GB in `$IMV_DATA/mlflow` (default `~/imv_data/mlflow`) |
| GPU | None |
| Slurm | Optional. `sacct` gives the state of a job. Without it, a run counts as live for 10 minutes after its last point. |

## Quickstart

Run each command from the repository root.

1. Build the environment one time.

   ```bash
   bash integrations/mlflow_tracking/install_env.sh
   ```

2. Look at the live runs in the terminal. This needs no server.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   ${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python -m integrations.mlflow_tracking.track status
   ```

   ```text
   real2sim2real/pi05_r2s_tidybot_lora_relook_seed0_26359047
       step 5300/10000 (53 %)   train/loss 0.004609   36.8 steps/min   2 h 07 min left   last point 3 min ago
   ```

3. Start the server. It reads new points each 60 s until you press Ctrl+C.

   ```bash
   bash integrations/mlflow_tracking/serve.sh
   ```

4. Open the page. Choose the line for your setup.

   | Your browser runs on | Do this |
   |---|---|
   | The same machine | Open `http://localhost:5050`. |
   | A laptop with VS Code Remote | Open the **Ports** view, forward port 5050 and choose **Open in Browser**. |
   | A laptop with a terminal | Run the `ssh` line that the script prints. Then open `http://localhost:5050`. |

   The `ssh` line waits without output while the tunnel is open. If it times out, your laptop cannot reach the jump host. Set `CLUSTER_JUMP` in your shell to the gateway of your cluster.

5. Set the switch at the top left to **Model training**. MLflow starts in the mode **GenAI**, which shows only calls to language models. There, every training looks empty. Your browser remembers the choice.
6. Choose an experiment. The page **Runs** lists its trainings.
7. Click the chart icon above the list to see the curves. MLflow draws the first 10 runs. Click the eye beside a run to show or hide it.

A link can open the curves directly. The number is the experiment id in the address line:

```text
http://localhost:5050/#/experiments/17/runs?workflowType=machine_learning&compareRunsMode=CHART
```

The server has no password and listens only on its own machine. Every user of that machine can open the port. Start it on a node that you use alone, not on a shared login node.

## Watch a training

| Question | Look at | What it tells you |
|---|---|---|
| Does the job still work? | `last point` in `status` | A gap much longer than the log interval means that the job hangs. |
| When is it done? | `min left` in `status` | The speed of the last 20 points gives the rest. |
| Does it learn? | `train/loss`, all seeds in one plot | One seed alone can mislead you. Select the runs and press **Compare**. |
| Does it learn the task? | The `eval/...` metric of the table below | The loss of a robot policy can fall while the success rate stays the same. |
| Do the steps get too large? | `train/grad_norm` | Peaks that grow with the loss point to a learning rate that is too high. |
| Why did it stop? | The tag `slurm.state` | `TIMEOUT` and `OUT_OF_MEMORY` give a failed run. |

The search field of an experiment takes a filter:

```text
params.seed = "0" and metrics.`train/loss` < 0.01
tags.`slurm.job` = "26359047"
attributes.status = "RUNNING"
```

### The trainings of this repository

| Experiment | Guide | First metric to read | Published model |
|---|---|---|---|
| `real2sim2real` | [real2sim2real](../../real2sim2real/README.md) | `train/loss` | `pi05-r2s-tidybot-tabletop-lora`, `pi05-r2s-g1-tabletop-lora` |
| `real2sim2real_rl` | [real2sim2real/rl](../../real2sim2real/rl/README.md) | `reward/success` | |
| `real2sim2real_g1_loco` | [real2sim2real](../../real2sim2real/README.md) | `eval/episode_reward` | `g1-dex3-walking-policy` |
| `openpi_finetune` | [openpi](../openpi/README.md) | `train/loss` | `openpi-libero-finetunes` |
| `openpi_tiny_family` | [openpi](../openpi/README.md) | `test/success` | |
| `policy_api` | [policy_api](../policy_api/README.md) | `eval/held_out_loss` | `qwen3-vl-2b-construction-policy-lora`, `florence-2-construction-boxes-lora` |
| `internnav` | [internnav](../internnav/README.md) | `n1/full/seed0/val_ade` | `interndata-n1-small-navigation-policies` |
| `mlsysbook` | [mlsysbook](../mlsysbook/README.md) | `val/loss` | `mlsysbook-char-gpt-tinyshakespeare` |
| `asimov_1` | [asimov_1](../asimov_1/README.md) | `Train/mean_reward` | `asimov-1-velocity-ppo` |
| `rp1` | [rp1](../rp1/README.md) | `Train/mean_reward` | |
| `gr00t_n1` | [vla/gr00t_n1](../../vla/gr00t_n1/README.md) | `eval/cansort_heldout_mse_all` | `gr00t-n1-2b-cansort-finetunes` |
| `flux3_action` | [vla/flux3_action](../../vla/flux3_action/README.md) | `eval/eval_loss` | |
| `flow_rl_steering` | [vla/flow_rl_steering](../../vla/flow_rl_steering/README.md) | `eval/success` | `flow-rl-steering-point-robot` |
| `offline_actor_critic` | [offline_actor_critic](../../reinforcement_learning/offline_actor_critic/README.md) | `eval/success_rate` | `ogbench-offline-actor-critic` |
| `offline_to_online` | [offline_to_online](../../reinforcement_learning/offline_to_online/README.md) | `eval/success_rate` | `ogbench-offline-to-online` |
| `llm_agent_rl` | [llm_agent_rl](../../reinforcement_learning/llm_agent_rl/README.md) | `eval/success` | `qwen2.5-0.5b-grid-agent-rl` |
| `post_training` | [post_training](../../reinforcement_learning/post_training/README.md) | `val/reward_mean` | |
| `diffusion_pusht_rerun` | [lerobot07](../../imitation_learning/diffusion_pusht_rerun/lerobot07/README.md) | `eval/pc_success` | `diffusion-pusht-lerobot07-20k` |

The trainers of `asimov_1` and `rp1` write their event files into the run folder. Give that folder to `sync`:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track sync --root "$IMV_DATA/asimov_1/runs" --experiment asimov_1
$PY -m integrations.mlflow_tracking.track sync --root "$IMV_DATA/rp1/runs/logs/rsl_rl" --experiment rp1
```

## Version a model

1. Upload the weights to a Hub repository. A folder for each seed works well.
2. Link the run with the uploaded folder:

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   ${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python -m integrations.mlflow_tracking.track register \
     --run gr00t_n1/posttrain_cansort_b192_seed3_26235944 \
     --repo anatolicvs/gr00t-n1-2b-cansort-finetunes --path seed3
   ```

   `--data OWNER/DATASET` also stores the commit of the training data. `--alias best` marks the version. A private Hub repository needs `HF_TOKEN` in the environment.

3. List the versions. Each one comes with the command that downloads exactly these weights:

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   ${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python -m integrations.mlflow_tracking.track versions gr00t-n1-2b-cansort-finetunes
   ```

   ```text
   gr00t-n1-2b-cansort-finetunes v5 run gr00t_n1/posttrain_cansort_b192_seed3_26235944
       hf download anatolicvs/gr00t-n1-2b-cansort-finetunes --revision <commit> --include 'seed3/*'
   ```

A new version appears only when a weight file changes. A corrected model card on the Hub gives a new commit but the same version.

`track.py catalog FILE.toml` registers each `[[model]]` block of a TOML file. A block has the keys `repo`, `title` and `text`. The command moves the alias `published` to the weights of today. These versions have no link to a run, because the catalog does not name the run.

### Add tracking to a new training

Write the event files to the shared folder. The rest works without more code:

```python
import json, os
from torch.utils.tensorboard import SummaryWriter

run = f"my_method_seed{seed}_{os.environ.get('SLURM_JOB_ID', 'local')}"
writer = SummaryWriter(os.path.join(os.environ["TENSORBOARD_ROOT"], "my_lesson", run))
writer.add_text("hparams", json.dumps({"seed": seed, "lr": lr, "steps": steps}))
writer.add_scalar("train/loss", loss, step)
```

Then set `export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}`. The parameter `steps` gives the remaining time in `status`.

### A small model inside MLflow

A model of a few megabytes can live in MLflow itself, in the [MLflow Model format](https://mlflow.org/docs/latest/ml/model/). [`example_model.py`](example_model.py) clones a cart controller with two gains. It logs each epoch, stores the model with its input and output types, and loads it again by its alias.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
MLFLOW_TRACKING_URI=http://127.0.0.1:5050 ${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python -m integrations.mlflow_tracking.example_model
```

### The setup wizard of MLflow

The script `https://mlflow.org/wizard/setup.sh` prepares [tracing](https://mlflow.org/docs/latest/genai/tracing/quickstart/): it records the calls of an application to a language model. A training does not need it. For an agent, download the script, read it, and start it against the running server:

```bash
curl -LsSf https://mlflow.org/wizard/setup.sh -o /tmp/mlflow_setup.sh
less /tmp/mlflow_setup.sh
MLFLOW_DISABLE_TELEMETRY=true sh /tmp/mlflow_setup.sh \
  --tracking-uri http://127.0.0.1:5050 --experiment-name llm_agent_traces --agent manual
```

Without `--agent manual`, the wizard starts a coding agent that edits the repository.

## Run a training again, train it again

A batch job leaves a record: the commit, the changes without a commit, the settings and the submit line.
`rerun` takes this record and submits the same job again. Then it prints the metric of the old and the new runs side by side.
The example is a stage of [`real2sim2real/`](../../real2sim2real/README.md): gsplat trains the 3D Gaussians of the synthetic tabletop.
One job trains two variants, with depth weight 0 and 0.1. On an H200 the job ends in less than 2 minutes.

```bash
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
# 1. Track: a short training as a batch job, then its event files become runs
sbatch --export=ALL,STAGES=recon_sweep,SEEDS=1 real2sim2real/slurms/real2sim2real.sh
$PY -m integrations.mlflow_tracking.track sync --match recon_gsplat
# 2. Version: upload the weights, then link run, code, settings and weights
hf upload OWNER/NAME $IMV_DATA/real2sim2real/runs/job_JOB/recon/dw0_s0/recon/recon.gsplat/splat.ply RUN/splat.ply
$PY -m integrations.mlflow_tracking.track register --run real2sim2real/RUN --repo OWNER/NAME --path RUN --best test/psnr_mean
# 3. Run again: the same submit line, a new job, both results
$PY -m integrations.mlflow_tracking.track rerun real2sim2real/RUN test/psnr_mean
# 4. Train again with one other setting, then step 2 for the new run
$PY -m integrations.mlflow_tracking.track rerun real2sim2real/RUN test/psnr_mean --set STEPS=15000
```

`RUN` is the run name, for example `recon_gsplat_dw0_seed0_26391570`. The last number is the job.

| Step | What the MLflow page shows |
|---|---|
| 1 | Experiment `real2sim2real`, one run for each variant. Curves: `train/loss`, `train/n_gaussians`. Values at the end: `test/psnr_mean`, `test/ssim_mean`, `test/depth_absrel_mean`. Parameters: `steps`, `seed`, `depth_weight`. The source commit. The folder `code/` with `stamp.json` and `changes.patch.gz`. |
| 2 | Models: a version with the Hub commit, one SHA-256 over the weight files, and the run. `--best METRIC` moves the alias `best` to this version only when its run has a higher value. |
| 3 | The runs of the new job. The terminal prints the old value, the new value and the difference for each run. |
| 4 | The runs of the third job with `steps = 15000`. After step 2, version 2. |

Measured on 2026-12-28, each job on one H200 NVL, variant with depth weight 0:

| Job | Steps | Run | `test/psnr_mean` | Model version |
|---|---|---|---|---|
| 26391570 | 7,000 | `recon_gsplat_dw0_seed0_26391570` | 34.889 dB | 1, alias `best` |
| 26391578, step 3 | 7,000 | `recon_gsplat_dw0_seed0_26391578` | 34.952 dB | none |
| 26391583, step 4 | 15,000 | `recon_gsplat_dw0_seed0_26391583` | 34.889 dB | 2 |

The second run of the same record differs by 0.063 dB. With 15,000 steps the value is 34.8888 dB against 34.8889 dB.
So version 2 is not better, and `best` stays on version 1.
Each `rerun` took 2 min 36 s, with the wait for the job.

`rerun` prints the commit of the old run and the commit of the checkout now.
In this example the checkout moved by one commit between job 1 and job 2. It also held changes without a commit.
The stamp of each run stores them, so the page shows which code made which value.
A run from before 2026-12-28, or a run without a batch job, has no submit line. `rerun` says so and stops.

The weights of a run can be gone from the computer. Then [`real2sim2real/tools/weights.py`](../../real2sim2real/tools/weights.py) fetches them from their Hub repository and checks each SHA-256.
For weights that are in no repository, it names the training script.
[Weights and data on the Hub](../../real2sim2real/docs/hub.md#weights-and-data-on-the-hub) shows the three cases.

## API/Interface

| Command of `track.py` | Result |
|---|---|
| `status [--match TEXT] [--minutes 30]` | Live runs with step, loss, speed and remaining time |
| `sync [--match TEXT] [--watch SECONDS]` | New points to the server |
| `sync --root DIR --experiment NAME` | The same for event files in another folder |
| `register --run RUN --repo REPO [--path DIR] [--data DATASET] [--alias NAME] [--best METRIC]` | A model version that points to the run. `--best` moves the alias `best` here when this metric of the run is higher |
| `rerun RUN METRIC [--set NAME=VALUE]` | The job of the run again, then the metric of the old and the new runs |
| `catalog FILE.toml` | One entry for each published model of the file |
| `versions [NAME]` | Versions with their download command |

| Variable | Default | Content |
|---|---|---|
| `TENSORBOARD_ROOT` | `$IMV_DATA/tensorboard` | Event files, `<lesson>/<run>/` |
| `IMV_MLFLOW` | `$IMV_DATA/mlflow` | Environment, database `mlflow.db`, `artifacts/`, `jobs/<job id>/` |
| `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5050` | Server that `track.py` writes to |
| `MLFLOW_PORT`, `SYNC_SECONDS`, `MATCH` | `5050`, `60`, all runs | Settings of `serve.sh` |
| `IMV_STAMP` | `1` | `0` turns the code stamp off |

| File | Role |
|---|---|
| [`track.py`](track.py) | Event files to runs, Hub commits to versions, terminal view |
| [`serve.sh`](serve.sh) | Server and sync loop |
| [`job_stamp.sh`](job_stamp.sh) | Code version of a Slurm job. |
| [`install_env.sh`](install_env.sh), [`env/`](env/) | Environment with fixed versions: MLflow 3.19.0, TensorBoard 2.20.0 |

## Verification

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python -m pytest -q integrations/mlflow_tracking/tests
```

18 tests need no server and no network. They write event files with TensorBoard, run `sync` two times and compare every point in the store. Other tests cover the text formats of the settings and a diverged loss. One test makes a code stamp in a scratch git repository. One test checks that only changed weights give a new version.

Sources: the MLflow pages on [tracking](https://mlflow.org/docs/latest/ml/tracking/), [models](https://mlflow.org/docs/latest/ml/model/), the [model registry](https://mlflow.org/docs/latest/ml/model-registry/), [datasets](https://mlflow.org/docs/latest/ml/dataset/) and the [tracking server](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/).
