# RT-1, RT-2 and RT-X (Open X-Embodiment): robot actions as tokens

## Overview

RT-2 is a vision-language model that answers "what should the robot do?" with a string of numbers.
Each number is one bin of one action dimension. The robot action is just text. So the model keeps what it learned from web images and text.
It uses that knowledge for robot tasks it never saw.
RT-X trains the same models on Open X-Embodiment (OXE): one million robot episodes from many labs and robots.

Analogy: a translator who already speaks many languages learns one more, "robot". Its vocabulary has 256 words
per joint direction. The translator's world knowledge carries over into the new language.

| Item | Value | Source |
|---|---|---|
| RT-2 paper | Brohan et al. 2023, arXiv 2307.15818, [`research/rt2_2307.15818.pdf`](../../research/rt2_2307.15818.pdf), 26 pages | p. 1 |
| RT-2 project page | <https://robotics-transformer2.github.io/> | page |
| RT-X / OXE paper | Open X-Embodiment Collaboration 2023, arXiv 2310.08864, [`research/open_x_embodiment_2310.08864.pdf`](../../research/open_x_embodiment_2310.08864.pdf) | page |
| RT-X project page | <https://robotics-transformer-x.github.io/> | page |
| RT-2 weights and code | **Not released.** The paper and page name no release (checked 2026-11-28). `kyegomez/RT-2` is an unofficial re-implementation. | GitHub API |
| RT-1 code (official) | [`third_party/robotics_transformer`](../robotics_transformer): a real directory, registered as a git submodule (Apache-2.0, TensorFlow, 3 checkpoints; 4.2 GB). `$IMV_DATA/robotics_transformer` is a link back to it. | repo, `.gitmodules`, `ls -ld` |
| OXE code (official) | [`third_party/open_x_embodiment`](../open_x_embodiment) (Apache-2.0 code, CC-BY-4.0 data): 3 colabs, Flax RT-1-X in `models/rt1.py` | repo |
| Ours | [`vla/vla_lab/rt_action_tokens.py`](../../vla/vla_lab/rt_action_tokens.py), [`vla/tools/oxe_action_tokens.py`](../../vla/tools/oxe_action_tokens.py), tests | ours |

## Terms

| Term | Meaning |
|---|---|
| VLA | Vision-language-action model: a VLM whose output tokens can also be robot actions (RT-2 p. 2). |
| Co-fine-tuning | Train on robot data and web data together, not robot data alone (RT-2 p. 6-7). |
| Action token | One of 256 integer bins of one action dimension (RT-2 p. 5). |
| RLDS | The episode format of OXE: a sequence of steps per episode (OXE README). |
| RT-1-X, RT-2-X | RT-1 and RT-2 trained on the OXE data mixture (RT-X page). |

## Core Architecture

```mermaid
flowchart LR
  IMG["Camera image"] --> VLM["VLM backbone<br/>PaLI-X 5B / 55B or PaLM-E 12B"]
  TXT["Q: what action should the robot<br/>take to [task]? A:"] --> VLM
  VLM --> TOK["8 integers:<br/>terminate dx dy dz drx dry drz gripper"]
  TOK --> DET["Detokenize: bin -> value<br/>(RT-1 action_tokenizer.py:151-153)"]
  DET --> ROB["Robot controller<br/>1-3 Hz (55B), about 5 Hz (5B)"]
  WEB["Web data (WebLI)"] -. "co-fine-tuning" .-> VLM
  RD["Robot data: RT-1 set,<br/>or OXE for RT-2-X"] -. "co-fine-tuning" .-> VLM
```

| Fact | Value | Source |
|---|---|---|
| Action string | 8 integers: terminate, 3 position deltas, 3 rotation deltas, gripper | RT-2 p. 5-6 |
| Bins | 256 uniform bins per continuous dimension | RT-2 p. 5 |
| Token reuse | PaLI-X: its integer tokens. PaLM-E: overwrite the 256 least used tokens ("symbol tuning") | RT-2 p. 6 |
| Decoding | On robot prompts, only valid action tokens may come out | RT-2 Sec. 3.2 |
| Robot data share | about 50 % of the mixture (PaLI-X), about 66 % (PaLM-E) | RT-2 p. 7 |
| Inference | Multi-TPU cloud service; 55B at 1-3 Hz, 5B at about 5 Hz | RT-2 p. 6 |
| OXE size | 1M+ real trajectories, 22 embodiments, 60 datasets, 34 labs | RT-X page |
| OXE action | 7-D in the gripper frame: x, y, z, roll, pitch, yaw, gripper (or their rates) | RT-X page |

## Results

| Comparison | Result | Source |
|---|---|---|
| Seen tasks: RT-2 PaLI-X / PaLM-E vs RT-1 | 91 / 93 vs 92 % | RT-2 Table 4, p. 23 |
| Unseen objects, backgrounds, environments (average) | RT-2 62 / 62 vs RT-1 32, MOO 35, VC-1 10, R3M 12 % | RT-2 Table 4, p. 23 |
| Emergent skills (symbols, reasoning, humans) | PaLI-X 60, PaLM-E 40 vs RT-1 17, VC-1 11 % | RT-2 Table 5, p. 24 |
| 5B: from scratch / fine-tune / co-fine-tune | 9 / 42 / 44 % | RT-2 Table 6, p. 24 |
| 55B: fine-tune / co-fine-tune | 52 / 63 % | RT-2 Table 6, p. 24 |
| Language-Table simulation | 90 ± 10 vs LAVA 77 ± 4 | RT-2 Table 1, p. 9 |
| RT-1-X vs single-dataset models | +50 % in the small-data domain | RT-X page |
| RT-2-X vs RT-2 on emergent skills | 3x | RT-X page |

Teach-back question: "Why does training from scratch reach only 9 %?" Gap check: the robot data alone is too small for a 5B model.
The web pretraining carries the generalization (Table 6).

Limits (RT-2 p. 11): no new motor skills beyond the robot data; high compute; few VLMs to build on.
Failures include grasps by a handle, wiping, tool use and towel folding (p. 23).
Source inconsistencies: the action example on p. 6 shows 7 numbers, but the text says 8.
For the same 55B model, Table 6 gives 63 % and Table 4 gives 62 %.

## How this repository uses it

We cannot run RT-2, but its two key ideas run here: the action tokens and the OXE data.
`$IMV_DATA` is the data folder, default `~/imv_data`. Run `source tools/env.sh` first to set it.

| Step | Command (from the repository root) | Result on 2026-11-28 |
|---|---|---|
| 1. Get one OXE dataset (LeRobot port) | `python3 -I tools/hf_dataset_mirror.py lerobot/utokyo_xarm_pick_and_place "$IMV_DATA/oxe/utokyo_xarm_pick_and_place"` | 102 episodes, 7490 frames, 10 Hz, 0.12 GB, Apache-2.0 |
| 2. Tokenize its actions like RT-1/RT-2 | `third_party/mujoco_playground/.venv/bin/python vla/tools/oxe_action_tokens.py` | [`vla/figures/oxe/oxe_action_tokens.json`](../../vla/figures/oxe/oxe_action_tokens.json) |
| 3. Test the tokenizer | `third_party/mujoco_playground/.venv/bin/python -m pytest -q vla/tests/test_rt_action_tokens.py` | 8 passed |

Measured on the 7490 OXE frames, bounds = 1st to 99th percentile per dimension:

| Quantity | Value |
|---|---|
| Round-trip error / action std | 0.7 % to 1.8 % per dimension |
| Clipped frames | 2 % per continuous dimension (by construction of the percentile bounds) |
| Bins used | 256 in dims 0-2, 38 in dim 3, 255 in dims 4-5, 154 for the gripper |
| Example RT-2 strings | `0 192 190 239 251 101 70 0`, `0 169 154 217 255 141 56 0` |

Dim 3 uses only 38 bins. The cause is an angle that wraps at ±π. We tested it with the same tokenizer:

| Check on dim 3 | Raw values | Angle moved to 0 to 2π |
|---|---|---|
| Bins used | 38: tokens 0 to 8 and tokens 227 to 255 | 256: tokens 0 to 255 |
| Bounds (1st to 99th percentile) | -3.129 to 3.133 rad | 2.545 to 3.270 rad |
| Bin width | 0.0246 rad | 0.0028 rad |

Dim 3 is an angle near π: 99.88 % of the frames have an absolute value above 2.5 rad.
The stored value jumps between -π and π. So the values sit at the two ends of the range, and tokens 9 to 226 stay empty.
Command: `third_party/mujoco_playground/.venv/bin/python vla/tools/oxe_action_tokens.py --wrap-dim 3`.
Results: [`oxe_action_tokens.json`](../../vla/figures/oxe/oxe_action_tokens.json) and [`oxe_action_tokens_wrap3.json`](../../vla/figures/oxe/oxe_action_tokens_wrap3.json), keys `token_runs_used_per_dim` and `bin_width`.
Lesson B of [`iclr26_vla.md`](iclr26_vla.md) found the wrap and measures what it costs each tokenizer.
Rule for our own VLA tokenizers: first move an angle away from its wrap point. Then cut it into bins.

| Repository part | Connection |
|---|---|
| [`vla/`](../../vla/README.md) (urdf2vla, LeRobot v2.1, GR00T N1.7, flow matching) | OXE LeRobot ports load with the same tools. Flow matching predicts continuous actions; RT tokens are the discrete alternative. |
| [`gr00t-2.md`](gr00t-2.md) | GR00T 2 also co-trains on mixed data (human video, UMI, robots), with a video DiT instead of text tokens. |
| [`reinforcement_learning/offline_rl/`](../../reinforcement_learning/offline_rl/README.md) | OXE is an offline dataset. Offline RL on such data must handle unseen actions (CQL). |
| [`nemotron-sigma-vla.md`](nemotron-sigma-vla.md), [`urdf2vla.md`](urdf2vla.md) | Other VLA paths in this repository. |

## Not done

| Item | Reason |
|---|---|
| Run RT-1 or RT-1-X inference | Needs TensorFlow 2 or JAX with the 1.8 GB checkpoints; no environment in this repository has them yet. |
| Full OXE RLDS from `gs://gdm-robotics-open-x-embodiment` | Needs `gsutil` or `tensorflow_datasets`; the LeRobot ports cover the learning goal. |
| Train an RT-style token policy | A next step: replace the flow-matching head in `vla/vla_lab/models.py` by 7 x 256-way classification. |
