# RT-1 (google-research/robotics_transformer): environment, tests and checkpoint runs (`integrations/robotics_transformer/`)

## Overview

RT-1 is a robot policy of Google. It reads the camera images of the last 6 steps and a text instruction.
For each new image, it writes one action as 11 tokens.
The upstream code and its three trained checkpoints are the git submodule [`third_party/robotics_transformer`](../../third_party/robotics_transformer).
Our files only read the submodule. This directory answers three questions with code that runs on a CPU node:

1. Does the upstream code install, and do its unit tests pass?
2. Do the three released checkpoints run? Does the open-source code give the same actions as the checkpoint?
3. Does our NumPy tokenizer [`vla/vla_lab/rt_action_tokens.py`](../../vla/vla_lab/rt_action_tokens.py) give the RT-1 tokens bit for bit?

The answer to questions 1 and 3 is yes. For question 3, graph mode has one limit: 8 or more per-dimension bounds.
For question 2, the three SavedModels run. The open-source code gives the tokens of `rt1main` and `rt1simreal` for embeddings of norm 0 or 1.
The training checkpoint of `rt1multirobot` ends early upstream, so it cannot load.
The numbers are in [Verification](#verification), the limits in [Limits](#limits).
The analysis of the code, the paper and the checkpoints is in the digest [`third_party/_digests/robotics_transformer.md`](../../third_party/_digests/robotics_transformer.md).

| Part | Status on 2026-11-30 | Evidence |
|---|---|---|
| Environment: Python 3.10, TensorFlow 2.11.1, tf-agents 0.15.0, 64 pins | Installs from an empty folder in 98 s. | `results/install_fresh.json` |
| Upstream unit tests | 33 passed, 10 skipped, 0 failed. | `results/upstream_tests.json` |
| Our tests | 37 passed in the RT-1 environment. | `results/our_tests_rt1_env.json` |
| `rt1main`, `rt1simreal`, `rt1multirobot` SavedModels | Run on CPU. Deterministic. All actions inside the bounds. | `results/infer_*.json` |
| Open-source code with the training checkpoint | Same tokens as the SavedModel at 8 of 8 steps, for `rt1main` and `rt1simreal`. This holds for embeddings of norm 0 or 1. With `noise_wide` (norm 13.2): at 4 of 8 steps (`rt1main`) and 1 of 8 (`rt1simreal`). The `rt1multirobot` training checkpoint does not load. | `results/infer_*.json` |
| `rt1main` on 8 real frames of an Open X-Embodiment episode | Runs. The open-source code gives the same tokens at 8 of 8 steps. | `results/infer_rt1main_oxe.json` |
| GPU inference, training | Not run. | [Limits](#limits) |

| File | Purpose |
|---|---|
| [`install_env.sh`](install_env.sh) | Creates the RT-1 environment in `$RT1_HOME`. `check` compares it with the lock. |
| [`requirements-rt1.in`](requirements-rt1.in), [`requirements-rt1.lock.txt`](requirements-rt1.lock.txt), [`build-constraints.txt`](build-constraints.txt) | The 11 direct pins, the 64 locked pins, the build pins of the `gym` source package. |
| [`patches/tensor2robot-ed816f4-tf2.patch`](patches/tensor2robot-ed816f4-tf2.patch) | Replaces `tensorflow.contrib` in tensor2robot, which TensorFlow 2 does not have. |
| [`run_upstream_tests.sh`](run_upstream_tests.sh), [`plugins/rt1_pytest_tmp.py`](plugins/rt1_pytest_tmp.py), [`test_report.py`](test_report.py) | The upstream unit tests with pytest. The submodule stays clean. A JSON summary without host names. |
| [`tests/test_action_tokens_parity.py`](tests/test_action_tokens_parity.py) | Our tokenizer against the upstream tokenizer, eager and inside `tf.function`. |
| [`inspect_checkpoints.py`](inspect_checkpoints.py), [`checkpoint_architecture.py`](checkpoint_architecture.py) | Reads every tensor of the 6 checkpoint files. The Transformer size of each checkpoint. |
| [`network_checks.py`](network_checks.py) | Parameters, tokens, attention mask, loss scale of the open-source network. |
| [`checkpoint_infer.py`](checkpoint_infer.py) | Runs one checkpoint on defined observations. Checks determinism, bounds, token parity, the open-source code. |
| [`oxe_frames.py`](oxe_frames.py), [`use_embed.py`](use_embed.py) | 8 real camera frames and the sentence embedding of their task text. |
| [`disk_usage.py`](disk_usage.py) | The sizes of the submodule and of `$RT1_HOME`. Standard library only. |
| [`report_tables.py`](report_tables.py) | Prints the tables of [Verification](#verification) from the JSON files. Standard library only. |
| [`results/`](results) | The JSON files of the Slurm job in [Verification](#verification). `install_fresh.json` comes from an install by hand. |
| [`../../slurms/robotics_transformer.sh`](../../slurms/robotics_transformer.sh) | All steps in one CPU job. |

## Core Architecture

### How RT-1 works

RT-1 runs once for each camera frame. The policy state keeps the last 6 steps.

```mermaid
flowchart LR
  IMG["Camera image<br/>256 x 320 x 3, uint8"] --> ENC["EfficientNet-B3 with FiLM<br/>9 x 9 x 512 features"]
  TXT["Instruction embedding<br/>512 numbers"] --> ENC
  ENC --> TL["TokenLearner<br/>81 tokens to 8"]
  TL --> WIN["Window of the last 6 steps<br/>6 x (8 + 11) = 114 positions"]
  WIN --> TR["Transformer<br/>8 layers, width 512"]
  TR --> TOK["11 tokens<br/>integers 0 to 255"]
  TOK --> ACT["Action<br/>1 mode, 10 numbers"]
```

`rt1multirobot` has a larger Transformer: 10 layers, width 1024 (`results/checkpoint_architecture.json`).

| Term | Meaning | Source |
|---|---|---|
| Step | One call of the policy: one camera image in, one action out. | `transformer_network.py:301` of the submodule |
| Window | The last 6 steps. The SavedModel state holds their images, the open-source state their image tokens. Both hold their action tokens. | `policy_specs.pbtxt:498-596`, `transformer_network.py:125-146` |
| Token | An integer from 0 to 255. | `configs/transformer_mixin.gin:16` |
| Mode token | The first of the 11 tokens of a step. 0 = terminate, 1 = arm and gripper, 2 = base. | `third_party/open_x_embodiment/models/rt1.py:265-269` |
| SavedModel | The exported policy in each checkpoint folder: `saved_model.pb` and `variables/`. | `README.md:43` of the submodule |
| Training checkpoint | The files `ckpt-N.*`. N is the training step, for example `ckpt-424760`. | `results/inspect_checkpoints.json` |
| Open-source code | The Python classes of the submodule, `SequenceAgent` and `TransformerNetwork`, with the weights of the training checkpoint. | `checkpoint_infer.build_open_source` |
| Eager mode, graph mode | TensorFlow runs each operation at once (eager), or an optimized graph inside `tf.function` (graph). Next to a bin edge, the two modes give other float32 results. | `tests/test_action_tokens_parity.py` |
| Bin edge | The action value where the token changes from k - 1 to k. | `action_tokenizer.py:119-123` |

| Tokens | Action key | Range |
|---|---|---|
| 0 | `terminate_episode` (the mode) | 0, 1, 2 |
| 1 to 3 | `world_vector` | -1 to 1 |
| 4 to 6 | `rotation_delta` | -π/2 to π/2 |
| 7 | `gripper_closedness_action` | -1 to 1 |
| 8 | `base_displacement_vertical_rotation` | -π to π |
| 9 to 10 | `base_displacement_vector` | -1 to 1 |

The digest explains each stage with its file and line: [`robotics_transformer.md`](../../third_party/_digests/robotics_transformer.md#core-architecture).

### How the scripts work

```mermaid
flowchart TD
  subgraph UP["third_party/robotics_transformer (read only)"]
    CODE["Python code<br/>tokenizers, film_efficientnet, transformer"]
    TESTS["10 *_test.py files"]
    CKPT["trained_checkpoints/<br/>rt1main, rt1simreal, rt1multirobot"]
  end
  subgraph HOME["$RT1_HOME (outside git)"]
    VENV["venv and uv_python: Python 3.10, TF 2.11.1"]
    T2R["t2r/tensor2robot<br/>patched, t2r_pb2.py"]
    HUB["tfhub_cache<br/>sentence encoder"]
  end
  INSTALL["install_env.sh"] --> VENV
  INSTALL --> T2R
  JOB["slurms/robotics_transformer.sh"] --> S2["run_upstream_tests.sh"]
  JOB --> S3["pytest tests/"]
  JOB --> S4["inspect_checkpoints.py<br/>checkpoint_architecture.py<br/>network_checks.py"]
  JOB --> S5["checkpoint_infer.py"]
  JOB --> S6["oxe_frames.py, use_embed.py"]
  JOB --> S7["disk_usage.py"]
  TESTS --> S2
  CODE --> S3
  CODE --> S4
  CKPT --> S4
  CKPT --> S5
  S6 --> S5
  HUB --> S6
  S2 --> R["results/*.json"]
  S3 --> R
  S4 --> R
  S5 --> R
  S7 --> R
```

One step of `checkpoint_infer.py`:

| Step | What happens | Source |
|---|---|---|
| 1 | Load the SavedModel with `SavedModelPyTFEagerPolicy(load_specs_from_pbtxt=True)`, like the OXE RT-1-X colab. | `checkpoint_infer.py` |
| 2 | Build one observation: a 256 x 320 uint8 image, a 512-number embedding, the text. The other 11 keys get zeros. | `policy_specs.pbtxt:19-232` |
| 3 | Call `policy.action` with the state of the last call. The state holds 6 images and 6 rows of 11 tokens. | `policy_specs.pbtxt:498-596` |
| 4 | Read the 11 newest tokens from the state. Steps 0 to 5 fill rows 0 to 5. From step 6 on, the newest tokens are in row 5. | `checkpoint_infer.run_savedmodel_episode` |
| 5 | Decode them with our `rt1_detokenize(tokens, mode="graph")`. Compare with the action of the policy, bit for bit. | `vla/vla_lab/rt_action_tokens.py` |
| 6 | Run the same episode in the open-source `SequenceAgent` with `ckpt-N`. Compare the tokens. | `checkpoint_infer.build_open_source` |

## Prerequisites

| Item | Value |
|---|---|
| System | Linux x86_64, CPU only. |
| Tools | pixi (https://pixi.sh). It must read lock-file version 7 (`pixi.lock`, line 1). The older pixi 0.63.2 reads version 6 at most. It stops with `Lock-file version 7 is newer than supported`. pixi gives `uv` and `protoc`. Also git, Git LFS, curl, tar, patch. |
| Site settings | Optional file `~/.config/imv/site.sh`, from the template `tools/site.example.sh`. It sets `IMV_DATA` and the Slurm values. |
| Submodule | `third_party/robotics_transformer` with its Git LFS files: `git submodule update --init third_party/robotics_transformer`, then `git -C third_party/robotics_transformer lfs pull`. |
| RT-1 folder | `$RT1_HOME`, default `$IMV_DATA/robotics_transformer`. An install from an empty folder writes 3.83 GB of files. They take 6.07 GB on our file system (`results/install_fresh.json`). The sentence encoder adds 0.61 GB (`results/disk_usage.json`, key `rt1_home.tfhub_cache`). |
| pixi environments | `default` runs part 1 of our tests. `pora` (polars) and `media` (PyAV) read the Open X-Embodiment episode. |
| Data (optional) | `$IMV_DATA/oxe/utokyo_xarm_pick_and_place`. Command: [`rt-x.md`](../../third_party/_digests/rt-x.md#how-this-repository-uses-it). |
| Internet | For the install, the pixi environments and the first download of the sentence encoder. The Slurm job needs no internet. |

`$RT1_HOME` must be outside every git work tree. `install_env.sh` stops otherwise. A symbolic link into the repository counts as inside it.

## Quickstart

Run each block from the repository root. Each block sets its own variables.

Prepare everything one time, on a node with internet:

```bash
source tools/env.sh
export RT1_HOME="$IMV_DATA/robotics_transformer"
bash integrations/robotics_transformer/install_env.sh
pixi install --frozen -e default
pixi install --frozen -e pora
pixi install --frozen -e media
```

Embed one instruction with the Universal Sentence Encoder. The first run downloads the model into `$TFHUB_CACHE_DIR`:

```bash
source tools/env.sh
export RT1_HOME="$IMV_DATA/robotics_transformer"
export CUDA_VISIBLE_DEVICES="" PYTHONPYCACHEPREFIX="$RT1_HOME/pycache" TFHUB_CACHE_DIR="$RT1_HOME/tfhub_cache"
mkdir -p "$RT1_HOME/results"
"$RT1_HOME/venv/bin/python" integrations/robotics_transformer/use_embed.py "pick coke can" \
    "$RT1_HOME/results/coke.npy" "$RT1_HOME/results/coke.json"
```

Run all steps in one Slurm job. `tools/submit.sh` adds the partition and the log folder of your site file:

```bash
source tools/env.sh
tools/submit.sh --export=ALL,RT1_HOME="$IMV_DATA/robotics_transformer" slurms/robotics_transformer.sh
```

Run single steps without Slurm. The outputs go to `$RT1_HOME/results`, so the committed files in `results/` do not change:

```bash
source tools/env.sh
export RT1_HOME="$IMV_DATA/robotics_transformer"
export CUDA_VISIBLE_DEVICES="" PYTHONPYCACHEPREFIX="$RT1_HOME/pycache"
bash integrations/robotics_transformer/run_upstream_tests.sh "$RT1_HOME/results/upstream_tests.json"
"$RT1_HOME/venv/bin/python" -m pytest -q -p no:cacheprovider integrations/robotics_transformer/tests
"$RT1_HOME/venv/bin/python" integrations/robotics_transformer/checkpoint_infer.py --checkpoint rt1main \
    --kinds zeros,noise --open-source --out "$RT1_HOME/results/infer_rt1main.json"
```

Run the tokenizer tests without TensorFlow. The TensorFlow tests skip:

```bash
pixi run --frozen python -m pytest -q -p no:cacheprovider integrations/robotics_transformer/tests vla/tests/test_rt_action_tokens.py
```

## API/Interface

| Script | Main options | Output |
|---|---|---|
| `install_env.sh` | `install` (default), `check` | `$RT1_HOME/venv`, `$RT1_HOME/uv_python`, `$RT1_HOME/t2r` |
| `run_upstream_tests.sh` | `[OUT_JSON]` | `results/upstream_tests.json`, `$RT1_HOME/results/upstream_pytest_junit.xml` |
| `checkpoint_infer.py` | `--checkpoint rt1main\|rt1simreal\|rt1multirobot`, `--steps`, `--kinds zeros,noise,noise_wide`, `--frames FILE.npz --embedding FILE.npy --instruction TEXT`, `--open-source`, `--out FILE` | One JSON file |
| `inspect_checkpoints.py` | `OUT_JSON` | `results/inspect_checkpoints.json` |
| `checkpoint_architecture.py` | `OUT_JSON` | `results/checkpoint_architecture.json` |
| `network_checks.py` | `OUT_JSON` | `results/network_checks.json` |
| `oxe_frames.py` | `meta --out META.json` (pixi `pora`), `frames --meta META.json --out FRAMES.npz` (pixi `media`), `--root`, `--episode`, `--frames` | Task text, frame times and dataset actions; 8 images of 224 x 224 |
| `use_embed.py` | `TEXT OUT.npy OUT.json` | The 512-number sentence embedding |
| `test_report.py` | `RUN.xml OUT.json --label NAME` | Counts for each test file, no host name |
| `disk_usage.py` | `OUT_JSON`, `--submodule`, `--rt1-home DIR`, `--extra JSON` | Sizes in bytes: `du -s -b` (apparent) and `du -s -B1` (blocks) |
| `report_tables.py` | `[tests] [checkpoints] [network] [infer] [frames]` | The tables of [Verification](#verification) |

| Variable | Default | Meaning |
|---|---|---|
| `RT1_HOME` | `$IMV_DATA/robotics_transformer` | The environment, the caches, the JUnit files and the frames. |
| `STEPS` | 8 | Steps of each defined episode in the Slurm job. |
| `OXE_ROOT` | `$IMV_DATA/oxe/utokyo_xarm_pick_and_place` | The dataset of step 6. Step 6 skips when it is absent. |
| `TFHUB_CACHE_DIR` | `$RT1_HOME/tfhub_cache` (Slurm job) | The cache of the sentence encoder. |

Observation kinds of `checkpoint_infer.py`:

| Kind | Image | Instruction embedding |
|---|---|---|
| `zeros` | Black | All zeros |
| `noise` | A new random uint8 image for each step (seed 0) | A random direction of L2 norm 1 (seed 1), the norm of a sentence-encoder embedding |
| `noise_wide` | The same images | Uniform in [-1, 1] (seed 2), L2 norm 13.2: far outside the training data |
| `frames` | 8 camera frames of 224 x 224. `tf.image.resize_with_pad` makes 256 x 320, like the OXE RT-1-X colab. The image is 256 x 256. Black bars of 32 pixels fill the left and the right side. | The sentence embedding of the task text |

Python interface of [`vla/vla_lab/rt_action_tokens.py`](../../vla/vla_lab/rt_action_tokens.py):

| Name | What it gives |
|---|---|
| `tokenize(action, low, high, vocab=256, mode="eager")` | int32 tokens, float32 arithmetic, like `action_tokenizer.py:119-123`. `mode="graph"` gives the result inside `tf.function`. Limit: scalar bounds, or bounds with up to 7 entries. |
| `detokenize(tokens, low, high, vocab=256, mode="eager")` | float32 values, like `action_tokenizer.py:151-153`. |
| `rt1_tokenize(action_dict, mode)`, `rt1_detokenize(tokens, mode)` | The 11 RT-1 tokens of one step, in `RT1_ACTION_ORDER`. |
| `onehot_tokenize`, `onehot_detokenize` | The mode token. A token of 3 or more decodes to class 0. |
| `RT1_ACTION_SPEC`, `RT1_ACTION_ORDER`, `RT1_MODE_TERMINATE`, `RT1_MODE_ARM`, `RT1_MODE_BASE` | The released action spec and token order. |
| `bounds_from_data(actions, q)` | Bounds for each dimension from the percentiles of a dataset. A constant dimension gets a range that float32 keeps. |
| `to_text`, `from_text` | RT-2 action strings. Their terminate flag (0 = continue) is not the RT-1 mode token (0 = terminate). |

## Verification

All rows: 2026-11-30, CPU only, no container.
Job: Slurm 26034618 on one node with an AMD EPYC 9554. State COMPLETED, exit code 0:0, 8 min 46 s, peak memory 4.3 GB.
The script asks for 16 CPUs and 16 GB. The partition gave the whole node: `sacct` reports 256 CPUs.
These values come from `sacct -j 26034618 --format=State,ExitCode,Elapsed,MaxRSS` and from the job log.
Command: `tools/submit.sh --export=ALL,RT1_HOME=$IMV_DATA/robotics_transformer_env slurms/robotics_transformer.sh`.
Evidence: the log `robotics_transformer_26034618.out` in the log folder of `tools/submit.sh`, and the files in [`results/`](results).
The logs of the installs are in `$IMV_DATA/robotics_transformer_env/logs/`, the `RT1_HOME` of the job.
Print the tables below again with `python3 -I integrations/robotics_transformer/report_tables.py`.

| Check | Command | Result |
|---|---|---|
| Install from an empty folder | `RT1_HOME="$IMV_DATA/rt1_install_check_20261130b" bash integrations/robotics_transformer/install_env.sh`, then `disk_usage.py results/install_fresh.json --rt1-home "$RT1_HOME"` | Exit 0 in 98 s, with an empty uv cache. Steps: Python 3.10.22, 64 packages, the tensor2robot patch, `t2r_pb2.py`, the import test, the checks. 3.83 GB of files. We deleted the folder after the check. `results/install_fresh.json`, log `install_env_fresh_20261130b.log`. |
| Install on the folder of the job | `RT1_HOME="$IMV_DATA/robotics_transformer_env" bash integrations/robotics_transformer/install_env.sh` | Its old venv used a Python outside `$RT1_HOME`. The script made a new venv with a Python in `$RT1_HOME/uv_python`. Exit 0 in 177 s. Log `install_env_rebuild_20261130.log`. |
| Install again | The same command | Exit 0 in 12 s. No package changed. Log `install_env_rerun_20261130b.log`. |
| Lock | `pixi exec uv pip compile ... requirements-rt1.in` (options in the header of `requirements-rt1.in`) | The output equals `requirements-rt1.lock.txt` (uv 0.13.7, `cmp`). |
| Environment | Step 1 of the job | The venv uses the Python of `$RT1_HOME/uv_python`. It holds exactly the 64 pins. The 6 checkpoint data files are real files, not Git LFS pointers. |
| Upstream tests | Step 2 | 43 tests: 33 passed, 10 skipped, 0 failed in 46.87 s. All skips are `tf.test.TestCase.test_session` with the message `Not a test.`. |
| Our tests, RT-1 environment | Step 3 | 37 passed: 29 in `tests/test_action_tokens_parity.py`, 8 in `vla/tests/test_rt_action_tokens.py`. |
| Our tests, pixi `default` | Step 3 | 22 passed, 15 skipped. The 15 TensorFlow tests skip. |
| Checkpoint files | Step 4 | Table below. `results/inspect_checkpoints.json`, `results/checkpoint_architecture.json` |
| Network structure | Step 4 | Table below. `results/network_checks.json` |
| Checkpoint inference | Steps 5 and 6 | Tables below. `results/infer_*.json` |
| Disk sizes | Step 7 | The submodule takes 4.46 GB with its `.git` folder. `results/disk_usage.json` |
| Submodule | Step 7 | 0 new, changed or ignored files. |
| Shell scripts | `pixi exec --spec shellcheck shellcheck -x` on the 3 scripts | ShellCheck 0.11.0: no finding. |
| Linter | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py integrations/robotics_transformer/README.md` | 0 long, 0 passive, 0 filler. |

### Tests

| Run | Tests | Passed | Failed | Error | Skipped | Seconds |
|---|---|---|---|---|---|---|
| Upstream, RT-1 environment | 43 | 33 | 0 | 0 | 10 | 46.87 |
| Ours, RT-1 environment | 37 | 37 | 0 | 0 | 0 | 3.04 |
| Ours, pixi `default` | 37 | 22 | 0 | 0 | 15 | 0.59 |

| Upstream test file | Passed | Skipped | Failed or error |
|---|---|---|---|
| `action_tokenizer_test` | 8 | 1 | 0 |
| `film_conditioning_layer_test` | 2 | 1 | 0 |
| `film_efficientnet_encoder_test` | 2 | 1 | 0 |
| `image_tokenizer_test` | 2 | 1 | 0 |
| `preprocessors_test` | 6 | 1 | 0 |
| `pretrained_efficientnet_encoder_test` | 2 | 1 | 0 |
| `sequence_agent_test` | 3 | 2 | 0 |
| `token_learner_test` | 1 | 0 | 0 |
| `transformer_network_test` | 5 | 2 | 0 |
| `transformer_test` | 2 | 0 | 0 |

`sequence_agent_test.py:15` and `transformer_network_test.py:26` import the set-up classes `SequenceAgentTestSetUp` and `TransformerNetworkTestUtils`.
pytest runs these two classes too. They give 1 pass and 2 of the 10 skips.
The upstream README command fails: no module has the name `robotics_transformer.tokenizers.action_tokenizer.test`.

### Checkpoints

| Checkpoint | Written by TF | Model variables | Parameters | Layers x width | SavedModel tensors read | Training checkpoint tensors read | Training data file [bytes] |
|---|---|---|---|---|---|---|---|
| `rt1main` | 2.11.0 | 732 | 35,339,431 | 8 x 512 | 734 of 734 | 1883 of 1883 | 423,721,772 |
| `rt1simreal` | 2.11.0 | 732 | 35,339,431 | 8 x 512 | 734 of 734 | 1883 of 1883 | 423,721,719 |
| `rt1multirobot` | 2.12.0 | 760 | 111,363,239 | 10 x 1024 | 762 of 762 | 206 of 1967 | 536,870,913 |

The layer and width column comes from `results/checkpoint_architecture.json`. It reads the index files only, so it also works for `rt1multirobot`.

### Network structure

The open-source `TransformerNetwork` of `rt1main` and `rt1simreal`, with random weights (`network_checks.py`):

| Part | Parameters |
|---|---|
| All parameters | 35,339,431 |
| Trainable | 35,252,128 |
| Not trainable | 87,303 |
| Image tokenizer, trainable | 15,744,160 |
| Image tokenizer: EfficientNet-B3 with its FiLM layers | 14,398,040 |
| Image tokenizer: the 26 FiLM layers inside the EfficientNet | 3,701,808 |
| Image tokenizer: 1 x 1 convolution | 786,432 |
| Image tokenizer: last FiLM layer | 525,312 |
| Image tokenizer: TokenLearner | 34,376 |
| Transformer | 19,376,384 |
| Action-token embedding | 131,584 |

### Inference

Each run: 8 steps, then the same 8 steps again from the initial state.
"Values not bit-equal": our `rt1_detokenize` of the 11 state tokens against the action of the SavedModel. One step has 13 values, so a run has 104.

| Checkpoint | Observation | Embedding norm | Same in a 2nd episode | Inside the bounds | Values not bit-equal, graph mode | Values not bit-equal, eager mode | Mode tokens | SavedModel step, median [s] | Open source: steps with the same tokens | Open-source step, median [s] |
|---|---|---|---|---|---|---|---|---|---|---|
| `rt1main` | zeros | 0.0 | yes | yes | 0 of 104 | 58 of 104 | 1 | 0.904 | 8 of 8 | 0.485 |
| `rt1main` | noise | 1.0 | yes | yes | 0 of 104 | 62 of 104 | 1 | 0.929 | 8 of 8 | 0.422 |
| `rt1main` | noise_wide | 13.2 | yes | yes | 0 of 104 | 44 of 104 | 36, 190, 216, 218, 219, 222, 229 | 0.910 | 4 of 8 | 0.472 |
| `rt1main` | 8 real frames | 1.0 | yes | yes | 0 of 104 | 50 of 104 | 1 | 0.783 | 8 of 8 | 0.444 |
| `rt1simreal` | zeros | 0.0 | yes | yes | 0 of 104 | 80 of 104 | 1 | 0.832 | 8 of 8 | 0.390 |
| `rt1simreal` | noise | 1.0 | yes | yes | 0 of 104 | 80 of 104 | 1 | 0.837 | 8 of 8 | 0.401 |
| `rt1simreal` | noise_wide | 13.2 | yes | yes | 0 of 104 | 25 of 104 | 13, 66, 217, 247, 248, 250 | 0.883 | 1 of 8 | 0.378 |
| `rt1multirobot` | zeros | 0.0 | yes | yes | 0 of 104 | 59 of 104 | 1 | 1.321 | restore fails | - |
| `rt1multirobot` | noise | 1.0 | yes | yes | 0 of 104 | 48 of 104 | 1, 103, 140 | 1.286 | restore fails | - |
| `rt1multirobot` | noise_wide | 13.2 | yes | yes | 0 of 104 | 31 of 104 | 1, 11, 39, 45, 166, 252, 253 | 1.275 | restore fails | - |

#### Findings

1. Our graph-mode detokenize reproduces every action of the 3 checkpoints. So the token order of `RT1_ACTION_ORDER` is the order of the checkpoints.
2. The open-source code with `ckpt-N` gives the tokens of the SavedModel, for embeddings of norm 0 or 1.
3. The `noise_wide` embedding (norm 13.2) drives the largest logit of a step to 0.3 to 2.6 million (`near_ties.max_abs_logit`).
   Then the open-source tokens differ from the SavedModel tokens at 4 of 8 steps (`rt1main`) and 7 of 8 (`rt1simreal`).
4. With `noise_wide`, 23 of the 24 mode tokens of the three SavedModels are 3 or more. Such a token decodes to class 0, terminate.
5. `rt1multirobot` gives mode tokens of 3 or more at 3 of 8 `noise` steps: 140, 140 and 103.
6. The `rt1multirobot` training checkpoint fails with `IndexError: Read less bytes than requested`.
7. Our eager arithmetic differs in 25 to 80 of the 104 values of a run, by at most 2.4e-7 (`token_parity.eager`).

Load times: 21 s (`rt1main`, `rt1simreal`) and 23 s (`rt1multirobot`). The open-source build and restore takes 7.6 to 7.9 s.
The sentence encoder loads in 5.8 s from its cache and embeds one sentence in 2.3 s (`results/use_embedding_oxe_task.json`).

### Real frames

Episode 0 of `utokyo_xarm_pick_and_place`, camera `observation.images.image`, frames 0 to 7 (AV1, decoded with libdav1d).
Task text: "Pick up a white plate, and then place it on the red plate." Source: `results/infer_rt1main_oxe.json`.

| Step | 11 tokens | `world_vector` | `rotation_delta` | Gripper | Base rotation | Base vector |
|---|---|---|---|---|---|---|
| 0 | 1 144 127 112 130 141 127 127 127 127 127 | 0.129, -0.004, -0.122 | 0.031, 0.166, -0.006 | -0.0039 | -0.0123 | -0.0039, -0.0039 |
| 1 | 1 135 128 112 130 141 127 127 127 127 127 | 0.059, 0.004, -0.122 | 0.031, 0.166, -0.006 | -0.0039 | -0.0123 | -0.0039, -0.0039 |
| 2 | 1 130 128 112 130 142 130 127 127 127 127 | 0.020, 0.004, -0.122 | 0.031, 0.179, 0.031 | -0.0039 | -0.0123 | -0.0039, -0.0039 |
| 3 | 1 139 128 102 130 147 130 127 127 127 127 | 0.090, 0.004, -0.200 | 0.031, 0.240, 0.031 | -0.0039 | -0.0123 | -0.0039, -0.0039 |
| 4 | 1 152 128 102 132 160 130 127 127 127 127 | 0.192, 0.004, -0.200 | 0.055, 0.400, 0.031 | -0.0039 | -0.0123 | -0.0039, -0.0039 |
| 5 | 1 158 116 100 132 148 137 127 127 127 127 | 0.239, -0.090, -0.216 | 0.055, 0.253, 0.117 | -0.0039 | -0.0123 | -0.0039, -0.0039 |
| 6 | 1 140 116 123 121 148 135 127 127 127 127 | 0.098, -0.090, -0.035 | -0.080, 0.253, 0.092 | -0.0039 | -0.0123 | -0.0039, -0.0039 |
| 7 | 1 149 130 123 118 148 135 127 127 127 127 | 0.169, 0.020, -0.035 | -0.117, 0.253, 0.092 | -0.0039 | -0.0123 | -0.0039, -0.0039 |

The mode is 1 (arm) at every step. The gripper token and the 3 base tokens stay at 127.
Token 127 decodes to -0.0039 for the gripper and the base vector, and to -0.0123 for the base rotation. Zero motion is not 0.
The dataset stores a 7-number action of the xArm (key `frames.dataset_actions`). At step 0 it is 0.423, 0.108, 0.485, 3.041, -0.065, -0.054, 0.
RT-1 writes 10 numbers for another robot. So no number of this table has a ground truth. The run shows that the model runs on real images.

## Limits

| Limit | Consequence |
|---|---|
| The code is of early 2023: Python 3.10, TensorFlow 2.11.1, numpy 1.23.5. | The environment is old. We did not test newer versions. |
| CPU only. TensorFlow 2.11 needs CUDA 11.2 and cuDNN 8.1 for a GPU. | One SavedModel step takes 0.78 to 1.32 s (median). The paper needs 3 Hz on a robot. |
| Graph mode of our tokenizer: bounds with 8 or more entries. TensorFlow then computes 1/(high - low) with a CPU kernel that is not exact. | Its tokens depend on the CPU, so our port can give other tokens next to a bin edge. The released spec has scalar bounds: no effect on the checkpoints. |
| The frames come from an xArm, not from an Everyday Robots robot. RT-1 never saw this robot. | The actions show that the model runs on real images. They are not correct robot commands, and no ground truth exists. |
| The frames are 224 x 224. Like the OXE colab, we pad them to 256 x 320. | Another image source than in training. The black bars take 64 of the 320 columns. |
| `rt1multirobot/ckpt-589960` ends early upstream. | Only its SavedModel runs. |
| Inference takes batch size 1 (`transformer_network.py:303`). | One policy for each robot. |
| No training run. The repository has no trainer and no data pipeline. | We did not test the training of `SequenceAgent`. |
