# Kaggle Notebooks for Imitation Learning and for Our Released VLA

## Overview

This folder makes two experiments of the repository reproducible on Kaggle.
Each notebook is self-contained: it carries its lesson files in `%%writefile` cells and needs no clone of this repository.
A builder writes the notebooks from the files of the repository. A test fails when a notebook is old.

**Analogy.** A cook sends a recipe together with each ingredient in one box.
The person who gets the box needs no visit to the kitchen of the cook.
The notebook is the box, and the `%%writefile` cells are the ingredients.

| Experiment | Notebook | Kaggle slug | Accelerator | Default run time | Proof |
|---|---|---|---|---|---|
| Behavioral cloning against DAgger on a toy lane | `bc_dagger_compounding_error.ipynb` | `aytacozkan/bc-vs-dagger-compounding-error` | none | 60 s to 90 s for all cells in 6 runs | 118 of 118 numbers are equal to `tutorials/icml2018_il/figures/compounding_error.json`. One run used Python 3.13.18 and NumPy 2.1.3, the versions of the Kaggle image. On Kaggle, version 1 printed `this run reproduces the repository: True` after about 100 s (`proof/kaggle_runs.json`). |
| Our CompVLA fine-tune of pi0 from the Hugging Face Hub | `compvla_hub_inference.ipynb` | `aytacozkan/compvla-hub-inference` | one GPU with 16 GB | 109 s for all cells on a Tesla P100 with local files. The full mode took 1193 s. On Kaggle add the environment and the download of 8.2 GB. | The mean difference to the reference chunks is 0.0017 standard deviations, with a limit of 0.02. In the full mode each of the 9 held-out errors lies in the interval of `integrations/compvla/results/`. On Kaggle, version 1 ran on a Tesla T4 with files from the Hub (`proof/kaggle_runs.json`). It took 307 s for all cells. The mean difference was 0.0017, and the notebook printed `check passed: True`. |

Each number of this document comes from `proof/proof.json`. The section "Verification" tells you how to make that file.
Its part `read_from_logs` holds the numbers that we read from a log or from an executed notebook.

### What the folder covers, and what it does not

| Part of `imitation_learning/` | Whose code | Notebook, or the reason for none |
|---|---|---|
| `tutorials/icml2018_il/compounding_error_lab.py` and its test | Ours | `bc_dagger_compounding_error.ipynb` |
| `tutorials/icml2018_il/icml2018_imitation_learning_tutorial.pdf` | Yue and Le, ICML 2018 | Not in a notebook. A notebook carries no slide and no PDF. |
| `so100_imitation/`, `so101_gym/`, `scripts/`: the three SO-101 labs | Course base, no license | Not reproducible in public. See the three reasons below. |
| `student_eval/`: the evaluation harness | Course base, binary files | Not reproducible in public. The source code is not in the repository. |
| Trained weights of the folder | None exist | No release. |

The SO-101 labs get no notebook for three reasons:

1. The files are the base of a university course and have no license. A public notebook cannot carry them.
2. The data of each lab is your own teleoperation with a keyboard. A headless notebook has no person at the keyboard.
3. The repository holds no result of these labs: the policy and the training step are open blocks for the learner.

An own replacement of these labs is a new lesson, not a reproduction. It is not in this folder.

## Core Architecture

```mermaid
flowchart LR
  F["Lesson files of the repository"] --> B["build_il_notebooks.py"]
  R["Results files of the repository"] --> B
  B --> N["Two notebooks:<br/>code in %%writefile cells,<br/>expected numbers inside"]
  N --> K["Kaggle: Run All"]
  N --> C["Cluster: jupyter nbconvert<br/>in an empty folder"]
  C --> P["proof/proof.json"]
  H["Hugging Face Hub:<br/>weights, samples,<br/>held-out episodes"] --> K
```

| File | Content |
|---|---|
| `build_il_notebooks.py` | The builder: both notebooks, `--check`, `--stage DIR` with `kernel-metadata.json`, `--markdown FILE`. |
| `bc_dagger_compounding_error.ipynb` | Notebook 1: the experiment, the figure, the comparison with the repository and the 3 tests. |
| `compvla_hub_inference.ipynb` | Notebook 2: environment, download, action chunks, comparison with the reference. |
| `compvla_hub_check.py` | The tool of notebook 2: `fetch`, `load_policy`, `Preprocessor`, the modes `samples` and `heldout`. |
| `record_vla_samples.py` | Cluster tool: records 8 held-out frames of each task with the reference chunks. |
| `card_snippet.py` | The loading code of the model card. The Slurm script runs it. |
| `build_model_card.py` | Writes the proposed model card from the results files and `proof/proof.json`. |
| `collect_proof.py` | Collects the results of the proof runs into `proof/proof.json`. |
| `tests/test_il_notebooks.py` | 15 tests: current build, carried code, license gate, publish gate, expected numbers, README tables. |

### The VLA notebook in five steps

| Step | What happens | Why |
|---|---|---|
| 1 | The notebook makes a Python 3.11 environment from `integrations/compvla/requirements-compvla.lock.txt`. | The policy needs LeRobot v0.4.3 and PyTorch 2.7.1. The Kaggle kernel has other versions. |
| 2 | It clones `compvla/CompVLA` at the commit `8393e22`. | The policy class is in that code, not in the `lerobot` release. |
| 3 | It downloads one task folder and the samples file from the model repository. | `from_pretrained` of the CompVLA code takes a local folder. It has no `subfolder` argument. |
| 4 | It predicts 8 action chunks from stored inputs and stored noise. | The tokenizer `google/paligemma-3b-pt-224` has an access gate. The samples file holds the token ids. |
| 5 | It compares the chunks with the reference chunks of our cluster GPU. | Equal chunks show that the download is complete and that the code path is correct. |

### What we measured for a 16 GB GPU

The weights are 4.08 billion numbers. In bfloat16 they take 8.17 GB. In float32 they take 16.3 GB.

<!-- proof:samples -->
| GPU | Slurm job | Task | Number format | Peak GPU memory | Peak main memory | Load | 8 chunks | Mean difference | Largest difference | Test |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tesla V100-SXM2-32GB, 32 GB, limit 15 GB | 26172270 | Dispense | bfloat16 | 8.65 GB | 16.9 GB | 90 s | 4.30 s | 0.0000 | 0.000 | passed |
| Tesla V100-SXM2-32GB, 32 GB, limit 15 GB | 26172270 | Dispense | float32 | out of memory at 14.21 GB | 16.9 GB | | | | | does not fit |
| Tesla V100-SXM2-32GB, 32 GB, limit 15 GB | 26172270 | Erase | bfloat16 | 8.65 GB | 16.9 GB | 90 s | 4.30 s | 0.0000 | 0.000 | passed |
| Tesla V100-SXM2-32GB, 32 GB, limit 15 GB | 26172270 | Pivot | bfloat16 | 8.65 GB | 16.9 GB | 90 s | 4.29 s | 0.0000 | 0.000 | passed |
| Tesla V100-SXM2-32GB, 32 GB, limit 15 GB | 26172270 | PnP | bfloat16 | 8.65 GB | 16.9 GB | 90 s | 4.29 s | 0.0000 | 0.000 | passed |
| NVIDIA A100-SXM4-40GB, 39 GB, limit 15 GB | 26172304 | Dispense | bfloat16 | 8.65 GB | 16.9 GB | 88 s | 0.65 s | 0.0067 | 0.189 | passed |
| NVIDIA A100-SXM4-40GB, 39 GB, limit 15 GB | 26172304 | Erase | bfloat16 | 8.65 GB | 16.9 GB | 81 s | 0.66 s | 0.0097 | 1.816 | passed |
| NVIDIA A100-SXM4-40GB, 39 GB, limit 15 GB | 26172304 | Pivot | bfloat16 | 8.65 GB | 16.9 GB | 81 s | 0.66 s | 0.0062 | 0.143 | passed |
| NVIDIA A100-SXM4-40GB, 39 GB, limit 15 GB | 26172304 | PnP | bfloat16 | 8.65 GB | 16.9 GB | 81 s | 0.66 s | 0.0064 | 0.881 | passed |
| Tesla P100-PCIE-16GB, 16 GB | 26172333 | Dispense | bfloat16 | 8.65 GB | 16.8 GB | 88 s | 7.14 s | 0.0017 | 0.015 | passed |
| Tesla P100-PCIE-16GB, 16 GB | 26172333 | Erase | bfloat16 | 8.65 GB | 16.8 GB | 98 s | 7.15 s | 0.0018 | 0.142 | passed |
| Tesla P100-PCIE-16GB, 16 GB | 26172333 | Pivot | bfloat16 | 8.65 GB | 16.8 GB | 97 s | 7.14 s | 0.0017 | 0.018 | passed |
| Tesla P100-PCIE-16GB, 16 GB | 26172333 | PnP | bfloat16 | 8.65 GB | 16.8 GB | 100 s | 7.15 s | 0.0020 | 0.377 | passed |
<!-- /proof:samples -->

The unit of the difference is the standard deviation of each action number.
Two GPU types do not give equal chunks, because each type rounds the bfloat16 sums in its own order.
Thus the test uses the mean difference, with a limit of 0.02. A control used the weights of the Erase policy on the Dispense samples. Its mean was 0.63, and the test failed (Slurm job 26172479).

The held-out test of the repository, repeated through the tool and through the notebook:

<!-- proof:heldout -->
| GPU | Run | Task | Frames | Time of the test | Peak GPU memory | Force error, this run | Force error, repository | Largest relative difference of an error | All 9 errors in the interval |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Tesla V100-SXM2-32GB, 32 GB, limit 15 GB | Slurm job 26172270 | Dispense | 523 | 11.6 min | 9.67 GB | 1.378 N | 1.378 N | 1.33 % | yes |
| NVIDIA A100-SXM4-40GB, 39 GB, limit 15 GB | Slurm job 26172304 | Dispense | 523 | 1.0 min | 9.67 GB | 1.377 N | 1.378 N | 0.86 % | yes |
| NVIDIA A100-SXM4-40GB, 39 GB, limit 15 GB | Slurm job 26172304 | Erase | 553 | 1.1 min | 9.67 GB | 2.209 N | 2.211 N | 0.57 % | yes |
| NVIDIA A100-SXM4-40GB, 39 GB, limit 15 GB | Slurm job 26172304 | Pivot | 675 | 1.3 min | 9.67 GB | 0.659 N | 0.658 N | 0.42 % | yes |
| NVIDIA A100-SXM4-40GB, 39 GB, limit 15 GB | Slurm job 26172304 | PnP | 358 | 0.7 min | 9.67 GB | 0.056 N | 0.056 N | 1.14 % | yes |
| Tesla P100-PCIE-16GB, 16 GB | notebook, mode heldout, job 26172334 | Dispense | 523 | 18.3 min | 9.67 GB | 1.378 N | 1.378 N | 0.12 % | yes |
<!-- /proof:heldout -->

## Prerequisites

| For | You need |
|---|---|
| The builder and the tests | The pixi environment `pora` of this repository. |
| Notebook 1 | Python with NumPy, Matplotlib and pytest. It needs no accelerator. |
| Notebook 2 on Kaggle | The accelerator "GPU T4 x2", and the internet switched on. |
| Notebook 2 with a private model repository | The Kaggle secret `HF_TOKEN`. A public repository needs no token. |
| Notebook 2 on a cluster | The CompVLA environment of [`integrations/compvla/`](../../integrations/compvla/README.md) and one GPU. |
| A push to Kaggle | The pixi environment `publish` with the Kaggle CLI, and your Kaggle token. |

Notebook 2 needs three repositories on the Hub. The table says what each one must hold.

| Repository | Type | Content |
|---|---|---|
| `anatolicvs/compvla-pi0-finetune` | model | For each task the folder `<Task>/` with weights, configuration and processor files, and `samples/<Task>_heldout_samples.npz` |
| `anatolicvs/compvla-heldout-lerobot` | data set | For each task a LeRobot v3.0 data set. Only the mode `heldout` needs it. |
| `compvla/CompVLA` on GitHub | code | Public, Apache-2.0. The notebook clones it. |

## Quickstart

Run each command from the repository root.

1. Build both notebooks:

   ```bash
   pixi run --frozen -e pora python imitation_learning/kaggle/build_il_notebooks.py
   ```

2. Run the tests:

   ```bash
   pixi run --frozen -e pora python -m pytest -q imitation_learning/kaggle
   ```

3. Write the folders for the Kaggle CLI. Each folder gets the notebook and `kernel-metadata.json`:

   ```bash
   pixi run --frozen -e pora python imitation_learning/kaggle/build_il_notebooks.py --stage "$STAGE"
   ```

4. Run notebook 1 in an empty folder:

   ```bash
   mkdir -p /tmp/il_run && cp imitation_learning/kaggle/bc_dagger_compounding_error.ipynb /tmp/il_run/ && cd /tmp/il_run
   jupyter nbconvert --to notebook --execute bc_dagger_compounding_error.ipynb --output run.ipynb
   ```

5. Run the proof of notebook 2 on a cluster GPU:

   ```bash
   tools/submit.sh slurms/kaggle_imitation.sh
   ```

6. Push a staged folder to Kaggle. A push runs the notebook on Kaggle:

   ```bash
   pixi run --frozen -e publish kaggle kernels push -p "$STAGE/bc-vs-dagger-compounding-error"
   pixi run --frozen -e publish kaggle kernels push -p "$STAGE/compvla-hub-inference" --accelerator NvidiaTeslaT4
   ```

Step 6 publishes. Do it only when the model repository is on the Hub.

## API/Interface

### Variables of the notebooks

| Notebook | Variable | Default | Meaning |
|---|---|---|---|
| 1 | `IL_QUICK` | `0` | `1`: 3 horizons, 2 seeds, 1500 episodes. The comparison then checks the slopes only. |
| 1 | `IL_OUT` | `il_out` | Folder for the figure and `bc_dagger_results.json`. |
| 2 | `COMPVLA_TASK` | `Dispense` | `Dispense`, `Erase`, `Pivot` or `PnP`. |
| 2 | `COMPVLA_MODE` | `samples` | `heldout`: the held-out test of the repository for one task. |
| 2 | `COMPVLA_SOURCE` | `anatolicvs/compvla-pi0-finetune` | Model repository, or a local folder with the same layout. |
| 2 | `COMPVLA_DATA` | `anatolicvs/compvla-heldout-lerobot` | Data set repository, or a local folder with one data set for each task. |
| 2 | `COMPVLA_PYTHON` | not set | An interpreter that has the pinned packages. The notebook then installs nothing. |
| 2 | `COMPVLA_CODE` | not set | A folder with the CompVLA code. The notebook then clones nothing. |
| 2 | `COMPVLA_CAP_GB` | `0` | More than 0: PyTorch gets at most this much GPU memory. |

### Options of `compvla_hub_check.py`

| Option | Default | Meaning |
|---|---|---|
| `--task` | `Dispense` | The task folder of the model repository. |
| `--mode` | `samples` | `samples`: 8 stored frames. `heldout`: each 5th frame of all held-out episodes. |
| `--source`, `--data` | the two Hub repositories | A repository id or a local folder. |
| `--dtype` | as trained | `float32` loads the weights in float32. That needs more than 16 GB. |
| `--cap-gb` | no limit | Memory limit for PyTorch, to imitate a smaller GPU. |
| `--batch`, `--stride`, `--workers` | 16, 5, 2 | Settings of the held-out test. The repository used batch 16 and stride 5. |
| `--out` | `results/vla_results.json` | The results file. The mode `samples` also writes `chunks.npz` next to it. |

The mode `samples` passes when two conditions hold. The mean difference to the reference is at most 0.02.
At most 1 % of the numbers differ by more than 0.25.
The mode `heldout` passes when each error lies in the 95 % interval of the results file of the repository.

### What a complete VLA model repository holds

| Item | In `anatolicvs/compvla-pi0-finetune` |
|---|---|
| Card metadata | `license: gemma`, `base_model: lerobot/pi0_base`, `library_name: lerobot`, `pipeline_tag: robotics`, `tags`, `model-index` with the held-out errors |
| Files that the loader needs | `<Task>/config.json` and `<Task>/model.safetensors` |
| Files that the processors need | The two processor JSON files and the two statistics files of each task |
| Notice for derived weights | The file `NOTICE` with the sentence of the Gemma Terms of Use, section 3.1, condition 4 |
| Copy of the terms | `GEMMA_TERMS_OF_USE.md`, for condition 2 |
| Statement of the change | The card says that we changed the weights of `lerobot/pi0_base` by training, for condition 3 |
| Attribution of the data | Kim et al., 2026, CC BY 4.0, in the card and in `NOTICE` |
| Loading code | In the card, tested on our cluster: `card_snippet.py` |
| Measured results | `<Task>/open_loop_full_<Task>.json`, a copy of `integrations/compvla/results/` |
| A check for each user | `samples/<Task>_heldout_samples.npz` and the Kaggle notebook |
| Limits | Open loop only, one seed, one instruction for each task, 16 GB in bfloat16 |

## Verification

1. The tests:

   ```bash
   pixi run --frozen -e pora python -m pytest -q imitation_learning/kaggle
   ```

   Expected: `15 passed`.

2. The notebooks are the current build:

   ```bash
   pixi run --frozen -e pora python imitation_learning/kaggle/build_il_notebooks.py --check
   ```

   Expected: `[il_notebooks] the notebooks are up to date`.

3. Notebook 1 reproduces the repository. The last lines of its section 4 must be:

   ```text
   {'mode': 'full', 'numbers_compared': 118, 'same_keys': True, 'numbers_equal': 118, 'largest_difference': 0.0}
   this run reproduces the repository: True
   ```

4. Notebook 2 passes its check. Its section 4 must end with `check passed: True`.

5. The proof file: `collect_proof.py` reads the results of steps 3 and 4 and of the Slurm job and writes `proof/proof.json`.

### What did not run

| Item | State |
|---|---|
| A run on Kaggle | Done on 2026-12-08 for the default mode of each notebook, version 1 (`proof/kaggle_runs.json`). Notebook 1: complete after about 100 s, the 3 tests pass, the slopes are 1.822 and 1.043. Notebook 2: complete after 307 s. The mode `heldout` of notebook 2 did not run on Kaggle. |
| A download from the Hub | Done on Kaggle. The model repository `anatolicvs/compvla-pi0-finetune` is public since 2026-12-08. Notebook 2 downloaded the task `Dispense` without a token. The proof runs on the cluster read a local folder with the same layout. |
| A Tesla T4 | Tested on Kaggle in the mode `samples` only. The T4 has 14.56 GB. The weights loaded in 123.9 s, and 8 chunks took 14.8 s. PyTorch reserved 9.16 GB. The main memory peak was 17.08 GB. The largest difference to the reference was 0.016 standard deviations. Our cluster has no T4. A Tesla P100 with 16 GB ran both modes there. PyTorch reserved 9.2 GB in the mode `samples` and 10.7 GB in the mode `heldout`. |
| The install cell of notebook 2 on Kaggle | It ran on Kaggle in version 1 and gave PyTorch 2.7.1+cu126. We did not time it alone there. On the cluster its two `uv` commands took 65 s with a filled package cache and 7.7 GB on disk. |
| The clone cell of notebook 2 | It ran on Kaggle in version 1. The proof runs on the cluster used a local copy of the CompVLA code at the same commit. |
| The disk on Kaggle | Enough for one task: version 1 held the environment (7.7 GB here) and the weights of `Dispense` (8.2 GB). We did not test more than one task in one session. |

### Limits

| Limit | Fact |
|---|---|
| Open loop | Notebook 2 compares actions with demonstrations and with a reference. No robot ran a policy. |
| GPU types | The pinned PyTorch 2.7.1 does not run on an RTX PRO 6000 Blackwell: "no kernel image is available". |
| Reference | The reference chunks come from one GPU type. Another type gives a mean difference up to 0.010. |
| Toy task | Notebook 1 shows the two growth rates on a lane with 101 states. The theorems are in the two papers. |
