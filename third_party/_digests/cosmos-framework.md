# cosmos-framework (NVIDIA, v1.2.2, `1f17379`)

## Overview

Plain words: a world model is a program that predicts what a camera sees next.
Give it the actions of a robot, and it predicts the result of these actions.
Cosmos 3 is a family of such models from NVIDIA.
One network reads text, pictures, video and robot actions. The same network writes text, video and robot actions.
`cosmos-framework` is the code around the models: training, checkpoints, inference and policy servers.

Analogy (ours): a chess player holds the board in the mind. The player can do three things with it.
"If I move this piece, the board looks like this." This is forward dynamics.
"The board changed like this, thus the move was that one." This is inverse dynamics.
"I make this move, and then the board looks like this." This is an action policy.
A world model does the same. The camera picture is the board. The robot action is the move.

| Item | Value | Source |
|---|---|---|
| Upstream | <https://github.com/NVIDIA/cosmos-framework> | `.gitmodules:112-114` |
| Checkout | [`third_party/cosmos-framework`](../cosmos-framework), commit `1f17379` (2026-11-13). The clone has 1 commit (shallow). | `git log -1`, `git rev-list --count HEAD` |
| Name | "an end-to-end framework for training and serving world models, including the Cosmos3 model family" | `F:README.md:16` |
| Version | 1.2.2 | `F:pyproject.toml:10` |
| License | Code and models: OpenMDW-1.1. Vendored code: Apache-2.0. See "Licenses". | `F:pyproject.toml:16`, `F:LICENSE:4`, `F:NOTICE:9-46` |
| Size | 1,988 Python files, 612,232 lines. The largest part is `posttrain`: 774 files, 221,580 lines. | `find ... \| wc -l` on 2026-11-29 |
| Tests | 255 `*_test.py` files in the package. pytest collects 5,992 tests here, without `posttrain`. | `find`, [run] |
| Documentation | 66 Markdown files, 16,607 lines, in `F:docs/`. 24 agent-skill folders in `F:.agents/skills/`. | `find`, `ls` |
| Paper | "Cosmos 3: Omnimodal World Models for Physical AI", NVIDIA, 2026-06-22, 139 pages | [`research/cosmos3_technical_report.pdf`](../../research/cosmos3_technical_report.pdf), `F:README.md:25` |
| Our integration | [`integrations/cosmos3/`](../../integrations/cosmos3/README.md), `slurms/cosmos3_tests.sh`, `slurms/cosmos3_infer.sh`, `slurms/cosmos3_libero_eval.sh` | ours |

Citation keys: `F:` = `third_party/cosmos-framework/`. `C:` = `F:cosmos_framework/`. `D:` = `F:docs/`.
`R:pN` = page N of the paper. `[card]` = a model card on Hugging Face, read on 2026-11-29.
`[HF]` = the Hugging Face API, read on 2026-11-29 without a token. `[run]` = a number from our Slurm jobs; see "Verification".
A row without `[run]` is a statement of the clone, the paper or a card. We did not test it.

What runs in this repository, and what does not:

| Part | Status on 2026-11-29 | Where |
|---|---|---|
| Environment without Docker and without sudo | Runs. 445 packages. No wheel needs more than glibc 2.34. | `integrations/cosmos3/install_env.sh` |
| The CPU tests of the framework | Run. 3,226 tests: 3,174 passed, 2 failed, 1 error, 49 skipped. | `slurms/cosmos3_tests.sh` |
| Inference with Cosmos3-Edge and Cosmos3-Nano, 4 modes | Runs on one A100. No token necessary. | `slurms/cosmos3_infer.sh` |
| Cosmos3-Nano LIBERO-10 policy, closed loop in the LIBERO simulator | Runs. 476 of 500 trials succeed (95.2 %). | `slurms/cosmos3_libero_eval.sh` |
| The LIBERO policy server, unchanged | Does not start: it needs the gated guardrail model. Our launcher switches the guardrails off. | `integrations/cosmos3/libero_policy_server.py` |
| The data step of the LIBERO recipe on the real data | Runs on a CPU. | `integrations/cosmos3/libero_data_check.py` |
| SFT training of a policy | Not run. The recipe needs 16 GPUs, or one GPU with 256 GB. | `F:examples/toml/sft_config/action_policy_libero_10_nano.toml:21-23`, [card] |
| DROID policy server, RoboLab client | Not run. Code read only. | `C:scripts/action_policy_server_robolab.py` |
| Post-training with RL, AutoML, quantization, NIM, the world-simulation models | Not run. Documents read only. | "Framework parts" |
| A real robot | No robot ran a Cosmos 3 policy here. | ours |

## Terms

| Term | Meaning in this digest | Source |
|---|---|---|
| World model | A model that predicts future observations. With actions as input, it predicts their effect. | `F:README.md:16`, `R:p24` |
| Omnimodal | One model for language, image, video, audio and action. | `R:p1` |
| Cosmos 3 | The model family: Edge, Nano and Super. | `D:models/README.md:23-27` |
| Reasoner | The part that reads text and pictures and writes text. It is a VLM. | `D:models/README.md:21`, `R:p11` |
| Generator | The part that makes pictures, video, audio and actions from noise. | `D:models/README.md:21`, `R:p11` |
| MoT | Mixture-of-Transformers. Each layer holds two parameter sets: one for the Reasoner, one for the Generator. | `R:p11` |
| VLM | Vision-language model: text and pictures in, text out. | `R:p11` |
| VLA | Vision-language-action model: a VLM that also gives robot actions. | `R:p68` |
| WAM | World-action model: it predicts the future video and the actions together. The mode name is `wam`. | `R:p68`, `C:data/generator/action/utils/transforms.py:53` |
| Mode | The task of one request (`model_mode`). It fixes which tokens the request gives. | `D:inference.md:176-186` |
| Token | One vector in the sequence of the model. | `C:data/generator/sample_token_counter.py:233-239` |
| AR subsequence | The first part of the sequence: text and ViT picture tokens. AR = autoregressive. | `R:p9-11` |
| Diffusion subsequence | The second part of the sequence: video, audio and action tokens. | `R:p9-11` |
| Clean, noisy | The request gives a clean token. A noisy token starts as noise; the model makes its value. | `R:p9-10` |
| Tokenizer | Here: the video tokenizer, the Wan2.2 VAE. It packs 4 frames x 16 x 16 pixels into one latent vector. | `C:inference/configs/model/Cosmos3-Nano.yaml:134,149-150` |
| VAE | Variational autoencoder: the network type of the video tokenizer. | `R:p9` |
| ViT | Vision transformer: the picture encoder of the Reasoner. | `R:p9` |
| Latent frame | One time step after the tokenizer. 17 frames give 5 latent frames. | `C:data/generator/sample_token_counter.py:233-239` |
| Flow matching | The training rule. It mixes data and noise on a straight line. The model predicts `noise - data`. Also: rectified flow. | `C:model/generator/diffusion/rectified_flow.py:205-210`, `C:model/generator/omni_mot_model.py:1870` |
| Denoising step | One model call during generation. The LIBERO server uses 30 steps. | `C:scripts/action_policy_server_libero.py:460` |
| UniPC | The sampler that does the denoising steps. The clone does not expand the name. | `C:model/generator/diffusion/samplers/fm_solvers_unipc.py:181-188` |
| Shift | A number that moves the denoising steps toward high noise. | `C:model/generator/diffusion/samplers/fm_solvers_unipc.py:105` |
| CFG | Classifier-free guidance: one call with the instruction, one without, then an extrapolation. Scale 1.0 = off. | `D:action_policy_droid_server.md:93`, `R:p32` |
| Action | The numbers that describe the robot motion between two frames. | `R:p8` |
| Action chunk | The actions of one model call. LIBERO recipe: 16 steps. DROID recipe: 32 steps. | `C:configs/base/experiment/action/posttrain_config/action_policy_libero_nano.py:203`, `D:action_policy_droid_posttrain.md:58` |
| rot6d | A rotation as 6 numbers: the first two columns of the rotation matrix. | `R:p8`, `C:data/generator/action/datasets/libero_lerobot_dataset.py:298-306` |
| EE | End effector: the gripper end of the arm. | `D:action_fd_droid_posttrain.md:17` |
| Domain | The id of a robot type. It selects one row of the action tables. Upstream also says "embodiment". | `C:data/generator/action/utils/domain_utils.py:6-61` |
| Action head | The two linear layers `action2llm` and `llm2action`. Each has one weight row for each domain. | `C:model/generator/mot/domain_aware_linear.py:23-56` |
| Pre-training, mid-training | Training stages at NVIDIA. Mid-training adds paired text, video and action data. | `R:p24` |
| Post-training | Training after the released base model: SFT, distillation or RL. | `D:post_training/choose_path.md:10-12` |
| SFT | Supervised fine-tuning: training on paired examples, for example observation → action. | `D:training.md:27`, `D:post_training/choose_path.md:10` |
| Recipe | One experiment file, one TOML file and one launch script. | `D:action_policy_libero_posttrain.md:9-16` |
| DCP | PyTorch Distributed Checkpoint: the sharded checkpoint format of the trainer. | `D:code_structure.md:108`, `D:training.md:185` |
| Export | The conversion of a DCP checkpoint to a Hugging Face safetensors directory. | `D:training.md:423-433` |
| EMA | Exponential moving average of the Generator weights. | `D:training.md:506` |
| LoRA | Low-rank adapters: small trainable matrices in place of the full weights. | `D:faq.md:285` |
| Rank | One training or inference process on one GPU. | `D:training.md:508` |
| FSDP | It shards the weights over the ranks. The clone does not expand the name (PyTorch: fully sharded data parallel). | `D:inference.md:117`, `D:training.md:508` |
| HSDP | FSDP groups, repeated: `shard x replicate` ranks. The clone does not expand the name. | `D:training.md:509` |
| CP | Context parallelism: one sample, split along the sequence over GPUs. | `D:inference.md:197`, `D:training.md:510` |
| CFGP | CFG parallelism: the two CFG calls run on two GPUs. | `D:training.md:511`, `D:action_policy_droid_server.md:91-93` |
| TP, PP | Tensor parallel and pipeline parallel: two more ways to split a model. | `D:code_structure.md:167`, `F:README.md:18` |
| HF | Hugging Face: the site that hosts the models and the datasets. | `D:training.md:423` |
| LeRobot | A dataset format for robot episodes. The recipes use version 3.0. | `D:action_policy_droid_posttrain.md:5` |
| LIBERO | A simulated manipulation benchmark. LIBERO-10 has 10 long tasks. | `D:action_policy_libero_posttrain.md:1-4`, `R:p69` |
| DROID | A real-robot dataset and platform: Franka Panda arm, Robotiq gripper. | `R:p31-32` |
| PSNR | Peak signal-to-noise ratio in dB. A higher value means that two videos are closer. | `D:evaluation.md:7-8` |
| MSE | Mean squared error between the predicted actions and the recorded actions. | `D:evaluation.md:7` |
| Guardrails | Safety filters for prompts and outputs. They need a gated model. | `D:inference.md:384` |
| Gated | A Hugging Face repository that needs a login and accepted terms. | [HF] |
| RL | Reinforcement learning: training from a reward. | `D:post_training/choose_path.md:12` |
| DPO, NFT, GRPO, GSPO, PPO, OPD | Post-training algorithms. GSPO = Group Sequence Policy Optimization. OPD = on-policy distillation. The clone expands no other name. | `D:post_training/model_algorithm_support.md:14`, `D:posttrain/index.md:3` |
| AutoML | Automatic search for training settings. Here it covers Reasoner SFT only. | `D:automl.md:7-9` |
| GEPA | The prompt optimizer of AutoML. The clone does not expand the name. | `D:automl.md:8` |
| FP8, BF16 | Number formats for weights with 8 and 16 bits. | `D:inference.md:213`, `C:inference/args.py:2418` |
| NIM | A prebuilt NVIDIA container that serves a model. The clone does not expand the name. | `D:deploy/serving.md:16` |
| WSM | World Scenario Map: a control video for driving scenes. | `D:models/README.md:52` |
| DMD2 | The distillation method of the four-step models. The clone does not expand the name. | `D:models/README.md:35` |
| SDG | Synthetic data generation. | `R:p97` |
| PT-init, MT-init | Start from the pre-trained or from the mid-trained checkpoint. Terms of the paper. | `R:p65` |
| HTTP, JSON, PNG, EGL | Wire and render formats: web protocol, text data format, picture format, GPU rendering without a display. | `C:scripts/action_policy_server_libero.py:4-11`, `D:action_policy_libero_posttrain.md:108-112` |

## What Cosmos 3 is

### The family

| Fact | Edge | Nano | Super | Source |
|---|---|---|---|---|
| Total parameters | 3.86B | 15.75B | 64.6B | `D:models/README.md:25-27` |
| Parameters of one tower | 2B | 8B | 32B | `R:p14` |
| Language model base | Trained from scratch. The design follows Qwen3-1.7B. | Qwen3-VL 8B | Qwen3-VL 32B | `R:p14` |
| Layers, hidden size, attention heads | 28, 2,048, 16 | 36, 4,096, 32 | 64, 5,120, 64 | `R:p14`, Table 2 |
| Weight memory by the rule of the code | 8 GB | 32 GB | 128 GB | `C:inference/args.py:2418-2424` |
| Download size | 9.18 GB | 34.99 GB | 132.71 GB | [HF] |
| Generator modes in the framework | All except audio | All | `text2image`, `text2video`, `image2video` | `D:models/README.md:25-27` |
| One GPU | "Edge fits on a single GPU" | no statement | "does not fit on one 80 GB H100" | `D:models/README.md:29` |
| Peak GPU memory here, one robot clip of 17 frames | 7.5 to 15.6 GB | 17.5 to 39.4 GB | not run | [run] |

The rule of the code: 1 billion parameters x 2 bytes (BF16) x 2 towers (`C:inference/args.py:2418`).
Each checkpoint holds the Reasoner and the Generator. No separate Reasoner repository exists (`D:models/README.md:21`).
The name `nvidia/Cosmos3-Nano-Reasoner` is a label inside a configuration file (`C:inference/configs/model/Cosmos3-Nano.yaml:168`).
It is not a repository [HF].

### Two towers

Plain words: one model has two sets of weights. One set reads and reasons. The other set draws and acts.
Both sets look at one shared sequence.

| Fact | Source |
|---|---|
| Each layer has two parameter sets. The Reasoner set processes the AR subsequence. The Generator set processes the diffusion subsequence. | `R:p11` |
| Both sets start from the weights of one pre-trained VLM. | `R:p11` |
| AR tokens attend to earlier AR tokens only. Diffusion tokens attend to all tokens. | `R:p12`, Eqs. 7-8 |
| Diffusion tokens never change an AR token. | `R:p12` |
| The Reasoner writes text token by token. The Generator removes noise in steps. | `R:p9` |
| The code names the Generator weights `moe_gen`. The LIBERO recipe trains these and the action head. | `C:configs/base/experiment/action/posttrain_config/action_policy_libero_nano.py:83-91` |
| The sequence order is: text, end mark, start mark, video tokens, end mark, then the action tokens. | `C:data/generator/sample_token_counter.py:233-234` |
| One action step is one token. One latent frame of 192 x 320 pixels is 60 tokens. | `C:data/generator/sample_token_counter.py:289-292,321-330` |

### Modes

Plain words: one model, one sequence. A mode says which parts of the sequence the request gives.
The model makes the other parts.

| Mode (`model_mode`) | Analogy (ours) | The request gives (clean) | The model makes (noisy) | Source |
|---|---|---|---|---|
| `text2image`, `text2video` | A painter who gets a description. | Text | A picture or a video. Sound too with `enable_sound`. | `D:inference.md:180-181,188` |
| `image2video`, `video2video` | A painter who gets the first frame and continues the film. | Text and the first frames | The rest of the video | `D:inference.md:182-183`, `R:p10` |
| Transfer | A colouring book: the lines stay, the model adds colour and texture. | Text and a control video: edge, blur, depth or segmentation | A video with the same layout | `D:inference_transfer.md:3-7`, `R:p10` |
| `forward_dynamics` | A flight simulator: you move the stick, it shows the view. | Text, the first frame and all actions | The future frames | `D:inference.md:184`, `C:data/generator/action/utils/transforms.py:338-339,374-375` |
| `inverse_dynamics` | A referee who watches the replay and names each move. | Text and all frames | The actions between the frames | `D:inference.md:185`, `C:data/generator/action/utils/transforms.py:340-342` |
| `wam`, `policy` | A chess player who picks the next moves and sees the board after them. | Text and the first frame | The actions and the future frames | `D:inference.md:186`, `C:data/generator/action/utils/transforms.py:338-339,376-380` |
| `reasoner` | A person who looks at a photo and answers a question. | Text and a picture or a video | Text | `D:models/README.md:21`, `R:p9` |

Precise definition: action token `a_t` is the change from frame `t-1` to frame `t` (`R:p10`).
A sequence plan lists the clean frames and the clean action steps (`C:data/generator/action/utils/transforms.py:286-414`).
The framework also adds one mode sentence to the instruction (`C:data/generator/action/utils/transforms.py:49-54`).
Example for `wam`: "Predict the future video and action given the image."
With 17 frames and 16 actions, `policy` and `wam` give the same plan (`C:data/generator/action/utils/transforms.py:376-380,397-400`).
They differ in the mode sentence. `wam` has two more layouts, for an extra first action that holds the robot state.
The LIBERO recipe trains in the mode `wam` (`C:configs/base/experiment/action/posttrain_config/action_policy_libero_nano.py:205`).
The DROID recipe trains in the mode `policy`, with the robot state as input (`D:action_policy_droid_posttrain.md:53-54`).
Our code repeats the plan in [`integrations/cosmos3/cosmos3_methods.py`](../../integrations/cosmos3/cosmos3_methods.py) (`sequence_plan`).
A test compares it with the upstream function.

### Actions

| Fact | Source |
|---|---|
| The arm part of an action is a pose change: 3 position numbers and 6 rotation numbers (rot6d). | `R:p8`, Fig. 3 |
| The gripper part is the current state, not a change. | `R:p8` |
| One arm with a gripper has 10 numbers. Two arms have 20. A humanoid has 29. | `R:p8`, Fig. 3 |
| The model pads each action to 64 slots. It sets the unused slots to zero. | `C:inference/configs/model/Cosmos3-Nano.yaml:62`, `C:model/generator/omni_mot_model.py:2811-2813` |
| Each domain has its own weight matrix into the model and out of it. The tables have 32 rows. | `C:model/generator/mot/domain_aware_linear.py:23-56`, `C:inference/configs/model/Cosmos3-Nano.yaml:66`, `R:p8-9` |
| The data pipeline scales each action number to about [-1, 1]. | `R:p25`, `C:data/generator/action/datasets/libero_lerobot_dataset.py:108-110` |
| Action data of mid-training: 8.4M episodes, 61.3K hours. Robots give 5.4K hours (8.7 %). | `R:p24-25` |
| The robot part has 516.7K episodes: AgiBot, Franka Panda, Google Robot, WidowX-250, UMI and UR. | `R:p25`, Table 4 |

### Which robots can a checkpoint act for (ours)

Plain words: a new row of an action table has a bias of exactly zero (`C:model/generator/mot/domain_aware_linear.py:53-56`).
Training changes the bias only for the domains in the training data.
Thus a row with a zero bias had no training step. We read the bias tables of two checkpoints [run].

| Checkpoint | Rows with a trained bias (domain id: names) | Result |
|---|---|---|
| `nvidia/Cosmos3-Edge` (base) | 1: `av`. 2: `camera_pose`. 3: `hand_pose`. 6: `umi`. 7: `bridge_orig_lerobot`. 8: `droid_lerobot`, `robomind-franka`. 12: `robomind-franka-dual`. 13: `robomind-ur`. 15: `agibotworld`. 20: `fractal`. | 10 of 32 rows. No row for `libero` (5). No row for SO-101 (25, 26, 27). |
| `nvidia/cosmos3-nano-libero10-sft-exports`, `iter2000` | 5: `libero` | 1 of 32 rows. The SFT run made this row. |

The 10 rows of the base model agree with the action data that the paper lists (`R:p24-25`).
Tool: [`integrations/cosmos3/action_head_audit.py`](../../integrations/cosmos3/action_head_audit.py).
Result file: [`integrations/cosmos3/results/action_head_audit.json`](../../integrations/cosmos3/results/action_head_audit.json).
Limit of the method: a trained bias proves a training step. It does not prove a good policy.

## Core Architecture

The path from a dataset to a served policy. Solid lines: the LIBERO recipe. Dashed lines: other parts of the framework.

```mermaid
flowchart LR
  subgraph DATA["1 Data"]
    LD["LeRobot dataset<br/>video, action, task text"]
    ST["Action statistics<br/>q01 and q99 for each number"]
    DS["Dataset class<br/>7 numbers to 10, scale, chunk of 16"]
    LD --> DS
    ST --> DS
  end
  subgraph TRAIN["2 SFT"]
    HFB["Base model<br/>Cosmos3-Nano, safetensors"]
    CNV["convert_model_to_dcp"]
    TR["scripts.train --sft-toml<br/>flow-matching loss on video and action tokens"]
    HFB --> CNV --> TR
  end
  DS --> LDR["CosmosDataLoader<br/>distribute, process, batch, collate"] --> TR
  TR --> CK["DCP checkpoint<br/>weights, EMA, optimizer"]
  CK --> EX["export_model<br/>safetensors directory"]
  subgraph SERVE["3 Serve"]
    SRV["Policy server<br/>HTTP + JSON, or WebSocket + msgpack"]
    CL["Client<br/>LIBERO or RoboLab simulator, or a robot"]
    SRV -->|"action chunk"| CL
    CL -->|"camera pictures, instruction"| SRV
  end
  EX --> SRV
  EX -.-> INF["Inference CLI<br/>all modes, JSON sample files"]
  EX -.-> BK["Other backends<br/>Diffusers, vLLM-Omni, TensorRT-LLM, NIM"]
  EX -.-> QT["FP8 quantization"]
  CK -.-> RLP["posttrain<br/>DPO and NFT for the Generator"]
```

| Stage | What happens | Source |
|---|---|---|
| 1. Dataset | The dataset class reads a local LeRobot directory. LIBERO-10: 379 episodes at 20 frames for each second. | `D:action_policy_libero_posttrain.md:31-33`, [run] |
| 2. Action layout | 7 stored numbers become 10: position change, rot6d, gripper. | `C:data/generator/action/datasets/libero_lerobot_dataset.py:298-306` |
| 3. Scale | `quantile_rot` maps the range from `q01` to `q99` to [-1, 1]. It reads the key `global_raw` of the statistics file. | `C:data/generator/action/datasets/libero_lerobot_dataset.py:108-110,130-132` |
| 4. Picture | Two cameras of 256 x 256 stand side by side: 256 x 512. The pipeline fits this into a canvas of 192 x 320. | `D:action_policy_libero_posttrain.md:51-53` |
| 5. Loader | Four roles in a fixed order: distributor, processor, batcher, collator. | `D:custom_dataset.md:9-27` |
| 6. Base checkpoint | `convert_model_to_dcp` converts the Hugging Face model one time. | `D:training.md:185-196` |
| 7. Train | `torchrun ... -m cosmos_framework.scripts.train --sft-toml=FILE`. LIBERO: learning rate 5e-5, global batch 2,048, 2,000 iterations, 16 ranks. | `D:training.md:322-323`, `F:examples/toml/sft_config/action_policy_libero_10_nano.toml:21-46` |
| 8. Trained weights | The Generator weights, the time embedding, the video projections and the action head. The action head has a 5x learning rate. | `C:configs/base/experiment/action/posttrain_config/action_policy_libero_nano.py:83-97` |
| 9. Checkpoint | `checkpoints/iter_NNNNNNNNN/` with `model/`, `optim/`, `scheduler/`, `trainer/`. | `D:training.md:330-345` |
| 10. Export | `export_model` writes safetensors files and the processor files. | `D:training.md:423-433` |
| 11. Serve | The server loads the export. It answers each request with one action chunk. | `C:scripts/action_policy_server_libero.py:4-11` |
| 12. Closed loop | The LIBERO client renders two cameras, asks the server, and executes the chunk. | `C:simulation/libero/closed_loop_eval.py:605-746` |

## Framework parts

| Part | What it is | Source | For a robot learner |
|---|---|---|---|
| Trainer | `cosmos_framework.scripts.train` with a TOML recipe. 20 recipes ship in `F:examples/toml/sft_config/`. "Tested on 8x H100 (80 GB)." | `D:training.md:27,230`, `ls` | Read the LIBERO and DROID recipes. Too large to run here. |
| Parallelism | FSDP shard degree x HSDP replicate degree x CP degree = number of ranks. `fsdp` is the only supported value. | `D:training.md:508-511,538` | Know the words. |
| Data adapters | LeRobot dataset classes for 10 data sources. JSONL for video and text. `CosmosDataLoader` for your own dataset. | `C:data/generator/action/datasets/`, `D:dataset_jsonl.md`, `D:custom_dataset.md:1-27` | Yes: the dataset class is the place where a new robot enters. |
| Checkpoints | DCP save and load. Import and export of Hugging Face safetensors. EMA. | `D:code_structure.md:104-110`, `D:training.md:506` | Yes: you need `export_model` before you serve. |
| Inference CLI | `python -m cosmos_framework.scripts.inference` with JSON sample files. | `D:deploy/serving.md:9`, `D:inference.md:176-186` | Yes: runs here, see `slurms/cosmos3_infer.sh`. |
| Other backends | Ray Serve and Gradio, vLLM-Omni, vLLM, TensorRT-LLM, Diffusers, Transformers, NIM. | `D:deploy/serving.md:10-16` | No. They serve media and text, not a robot loop. |
| Policy servers | Three scripts: LIBERO (HTTP), RoboCasa (HTTP), RoboLab for DROID (WebSocket). | `C:scripts/action_policy_server_libero.py`, `C:scripts/action_policy_server_robocasa.py:4-9`, `C:scripts/action_policy_server_robolab.py:4-10` | Yes: this is the interface to a robot. |
| Simulation clients | Closed-loop evaluation in LIBERO and RoboCasa. | `C:simulation/libero/closed_loop_eval.py`, `ls C:simulation` | Yes: runs here. |
| Evaluation | `cosmos_framework.scripts.eval`: PSNR for videos, MSE for actions. | `D:evaluation.md:3-9` | Yes, as a cheap check before a closed-loop run. |
| Post-training and RL | SFT, Flow-DPO and DiffusionNFT for the Cosmos 3 Generator. Joint PPO for GR00T-N1.7 and pi0.5 on LIBERO-Spatial. | `D:post_training/model_algorithm_support.md:14-25`, `D:post_training/choose_path.md:54` | Read only. No RL method for a Cosmos 3 policy. |
| AutoML | Search for Reasoner SFT settings. A prompt optimizer. NVIDIA did not publish the engine wheel. | `D:automl.md:7-9`, `D:post_training/choose_path.md:58`, `F:pyproject.toml:62,361` | No. |
| Quantization | Load-time flags `mxfp8`, `nvfp4`, `fp8`. Ready FP8 checkpoints for Edge, Nano and Super. | `D:inference.md:213-214`, [HF] | Later: for a small robot computer. |
| World-simulation models | Transfer-Auto, Sim-Auto, Sim-Transfer, Sim-Bimanual: four Nano checkpoints. | `D:models/README.md:48-55` | Sim-Transfer can restyle robot demonstrations. Not run here. |
| Distilled models | Four-step students of Super for text-to-image and image-to-video. | `D:models/README.md:33-35` | No. |
| Agent skills | 24 folders of instructions for coding agents. | `F:README.md:142`, `ls F:.agents/skills` | Documentation only. |

Post-training with RL has a container as its documented path (`D:posttrain/howto/run-posttrain.md:1,18`).
The reference machine is one GB200 node with four B200 GPUs (`D:posttrain/howto/run-posttrain.md:15-16`).
The GR00T-N1.7 guide needs the gated model `nvidia/Cosmos-Reason2-2B` (`D:posttrain/guides/joint-ppo-gr00t-public.md:17`).

## Requirements

What the documents state:

| Item | Value | Source |
|---|---|---|
| GPU | Ampere or newer (A100). Hopper (H100) or Blackwell (B200) for full training speed. | `D:setup.md:35` |
| CUDA and driver | CUDA 12.8 or newer. The CUDA 13.0 build needs driver 580 or newer. | `D:setup.md:37`, `D:get_started/quickstart.md:10` |
| Operating system | Linux x86-64 or aarch64. glibc 2.35 or newer. | `D:setup.md:38-39` |
| Python | 3.10 or newer. The group `cu130-train` pins 3.13. | `F:pyproject.toml:15,403` |
| uv | Exactly 0.11.29. | `F:pyproject.toml:354` |
| Install command | `uv sync --all-extras --group=cu130-train` | `D:setup.md:173` |
| System libraries | FFmpeg shared libraries. "A Python wheel installation does not replace these system libraries." | `D:setup.md:307-309` |
| Disk | About 150 GiB: model cache 90, uv cache 20, outputs 30. | `D:setup.md:42`, `D:faq.md:93-97` |
| GPU memory for inference | Nano: 32 GB. Super: 128 GB. | `D:faq.md:155-158` |
| Longest video | 400 frames at 256p, 300 at 480p, 200 at 720p. | `D:faq.md:197-201` |
| SFT | "Tested on 8x H100 (80 GB)." | `D:training.md:27` |
| LIBERO policy recipe | 16 ranks (2 nodes of 8 GPUs), global batch 2,048. | `F:examples/toml/sft_config/action_policy_libero_10_nano.toml:21-23,42` |
| The same recipe on one GPU | One GB300 with 256 GB: 53.7 h, 226 to 252 GB of GPU memory, 166 GiB for each DCP checkpoint. | [card] `nvidia/cosmos3-nano-libero10-sft-exports` |
| DROID policy recipe | "single node / 8 GPUs and beyond", global batch 8,192, dataset of 758 GB. | `D:action_policy_droid_posttrain.md:7,63`, [HF] |
| DROID policy server | 4 denoising steps, shift 5, guidance 3, no video decoding. The paper serves it on 2 RTX Pro 6000 GPUs. | `C:scripts/action_policy_server_robolab.py:346-352`, `R:p32` |
| Post-training with RL | Docker-compatible runtime. Reference: 4 B200 GPUs, 150 GiB disk. | `D:posttrain/howto/run-posttrain.md:15-26` |
| AutoML on Slurm | A container image (`.sqsh`) with Pyxis or Enroot. Example: 8 GPUs, 64 CPUs, 4 hours for each candidate. | `D:automl-slurm.md:24,44`, `F:examples/automl/reasoner-slurm.yaml:43-46` |

What we used on DESY Maxwell (RHEL 9, glibc 2.34, no Docker), 2026-11-29:

| Question | Result | Evidence |
|---|---|---|
| Does a wheel need glibc 2.35? | No. 1,105 compiled files in 125 wheels: the highest need is `GLIBC_2.34` (5 wheels). No wheel tag is above `manylinux_2_34`. | `integrations/cosmos3/glibc_audit.py`, [run] |
| Do the compiled packages run on an A100? | Yes. 13 modules import. The attention backends `flash2`, `cudnn` and `natten` load. | `integrations/cosmos3/env_check.py`, Slurm 26018294 |
| What is absent on the nodes? | FFmpeg libraries. We use the FFmpeg 7.1.5 files of `vla/tools/openpi_fetch_ffmpeg.py`. | `integrations/cosmos3/install_env.sh` |
| Does the framework need `uv` at run time? | Yes. It calls `uv run ... hf download` for each checkpoint. Without `uv` on `PATH`: `FileNotFoundError: ... 'uv'`. | `C:utils/checkpoint_db.py:140-178`, Slurm 26018253 |
| Does a V100 work? | No. `cuDNN version 91501 is not compatible with devices with SM < 7.5`. | login node, `C:model/attention/backends.py:116-166` |
| Is a token necessary? | No, for all steps here. We switched the guardrails off. | "Gated models" below |
| Disk in the group directory | 98 GB: models 76 GB, environment 16 GB, LIBERO simulator 4 GB, caches and outputs 2 GB. | `du -sh` |

Gated models:

| Repository | State [HF] | Which step needs it | Without it |
|---|---|---|---|
| `nvidia/Cosmos-Guardrail1` (7.17 GB) | Gated | Inference CLI: on by default. | Pass `--no-guardrails` (`D:inference.md:384`). All 4 modes ran this way [run]. |
| the same | Gated | LIBERO and RoboCasa policy servers: on, and no flag exists. | The server stops at start: "Error: Access denied. This repository requires approval." [run] Our launcher sets `guardrails=False`. |
| the same | Gated | RoboLab (DROID) policy server | Not necessary: the code sets `"guardrails": False` (`C:scripts/action_policy_server_robolab.py:485-493`). |
| `nvidia/Cosmos-Reason2-2B` (4.89 GB) | Gated | The GR00T-N1.7 Joint PPO guide | Not tried. |
| The 18 `nvidia/Cosmos3-*` model repositories | Not gated | Base models, policies, simulation models | Public download. |

## Licenses

| Item | License | Source |
|---|---|---|
| Framework code | OpenMDW-1.1. You may use, change and share it. Keep the license text and the notices. | `F:LICENSE:15-23` |
| Patent clause | A lawsuit that claims infringement by the materials ends your rights. | `F:LICENSE:25-29` |
| Outputs | "does not impose any restrictions" on generated outputs. | `F:LICENSE:31-33` |
| Vendored code | Apache-2.0 parts from Transformers, Bagel, Diffusers and Detectron2. | `F:NOTICE:9-46` |
| Dependencies | 369 packages in `F:ATTRIBUTIONS.md`. Most are MIT, BSD or Apache. One is GPLv3+ (`plyfile`). | our parse of `F:ATTRIBUTIONS.md` |
| 16 `nvidia/Cosmos3-*` models: base, FP8, DROID policies, simulation, distilled | OpenMDW-1.1 | [HF] tag `openmdw1.1-license` |
| `nvidia/Cosmos3-H-Embodied-Nano`, `nvidia/Cosmos3-H-Dreams` (surgical robots) | NVIDIA Open Model License | [HF] |
| `nvidia/cosmos3-nano-libero10-sft-exports` and 14 `sdg-export` repositories | NVIDIA Open Model License | [card] |
| `nvidia/Cosmos-Guardrail1`, `nvidia/Cosmos-Reason2-2B` | NVIDIA Open Model License, gated | [HF] |
| Dataset `nvidia/LIBERO_LeRobot_v3` | OpenMDW-1.1 | [HF] |
| Dataset `nvidia/Cosmos3-DROID` (758 GB) | OpenMDW-1.1 | [HF] |
| Video tokenizer `Wan-AI/Wan2.2-TI2V-5B` | Apache-2.0 | [HF] |
| LIBERO simulator code | MIT | LIBERO `LICENSE`, commit `f78abd6` |

`nvidia/Cosmos3-DROID` is a dataset. A model with this name does not exist [HF].

## Useful for a robot learner, and not useful

| Part | Verdict | Reason |
|---|---|---|
| The three action modes on one clip | Useful | One model shows forward dynamics, inverse dynamics and a policy. You see each idea in 5 minutes of GPU time. |
| The LIBERO recipe as a text | Useful | It shows each step from recorded actions to model numbers. Our code repeats 11 steps with tests. |
| The LIBERO policy checkpoint | Useful | A public policy that you can evaluate and compare with pi0.5 on the same benchmark. |
| The policy servers | Useful | Two wire formats to compare with openpi and RoboDojo. |
| The action head audit | Useful | It answers "can this checkpoint act for my robot?" before any download of 30 GB. |
| SFT of a policy | Not usable here now | 16 GPUs, or 256 GB on one GPU. Maxwell nodes have 1 to 4 GPUs of 40 to 96 GB. |
| Post-training with RL | Not useful now | It has no method for a Cosmos 3 policy. Its robot recipes need a container and B200 GPUs. |
| AutoML | No role | It tunes Reasoner SFT. The engine wheel is not public. Its Slurm path needs Pyxis or Enroot. |
| Media generation, sound, driving models, NIM, TensorRT | No role | They are outside robot manipulation, or they need other hardware. |
| A Cosmos 3 policy on the SO-101 | Not ready | No public checkpoint has a trained SO-101 row. See "Connection to this repository". |

## Limits and edge cases

| Limit or edge case | What to do | Source |
|---|---|---|
| The documents demand glibc 2.35. | Ignore it for this environment: glibc 2.34 is sufficient. | `D:setup.md:39`, [run] |
| A policy server without `uv` on `PATH` fails at checkpoint load. | Source `integrations/cosmos3/env.sh`. It adds the environment to `PATH`. | `C:utils/checkpoint_db.py:140-178`, [run] |
| An exported checkpoint keeps the tokenizer path of the training machine. | Pass `model.config.tokenizer.vae_path=FILE` as an override. | `D:action_policy_libero_posttrain.md:98`, [run] |
| The public LIBERO export is from commit `c23e51f`. Commit `1f17379` reads 12 newer configuration fields. | `integrations/cosmos3/compat_overrides.py` gives each field its class default. | [run] `ConfigAttributeError('Missing key lidar_patch_spatial_hw ...')` |
| An export needs `--format-prompt-as-json True`. The card states that plain prompts give 0 %. | Keep the flag. We did not test plain prompts. | [card] |
| The LIBERO server listens on `0.0.0.0` without a password. | Use `--host 127.0.0.1` on a shared cluster. | `C:scripts/action_policy_server_libero.py:497-499` |
| The first request of each new batch size compiles the model: 16 to 51 s. | Send one warm-up request for each batch size. Set the client timeout high. The client default is 30 s. | [run], `C:simulation/libero/closed_loop_eval.py:823` |
| A server error becomes a failed episode in the client. | Check each trial for an error text before you count successes. | `C:simulation/libero/closed_loop_eval.py:1008-1015`, `integrations/cosmos3/libero_report.py` |
| The 10 warm-up steps count toward the limit of 520 steps. The policy has 510 steps. | Know it when you compare with another harness. Our report tool subtracts the 10 steps. | `C:simulation/libero/closed_loop_eval.py:66-72,991-1000` |
| The docstring of `_remap_gripper` says "binarize". The code is a clamped `1 - 2g`. | Trust the code. | `C:simulation/libero/closed_loop_eval.py:507-533` |
| The statistics file of the recipe is not the statistics of LIBERO-10 alone. | Use the shipped file for the shipped checkpoint. Compute your own file for your own data. | [run] `integrations/cosmos3/results/libero_data_check.json` |
| The sample files carry the limits `golden_mse_max` and `golden_psnr_min`. No code of the clone reads them. | Compute the numbers yourself. `integrations/cosmos3/infer_report.py` does it. | `grep -r golden_mse_max F:`, `C:inference/fixtures/script.py:214-215` |
| Two upstream tests fail here (`load_balancing_test.py`). | We did not find the cause. Do not read it as a diagnosed bug. | [run] |
| The base model has no trained row for your robot. | Run the action head audit first. Plan an SFT run. | [run] |
| A V100 fails at import. | Use the Slurm constraint of the scripts. | [run] |

## Connection to this repository

### GR00T 2

Plain words: GR00T 2 and a Cosmos 3 policy are the same kind of model, a WAM.
GR00T 2 builds on an older Cosmos generation.

| GR00T 2 takes from Cosmos | Cosmos 3 does it this way | Source |
|---|---|---|
| The backbone: the 2B video DiT of Cosmos-Predict2.5-2B | Its own MoT with two towers of 2B, 8B or 32B parameters | [`gr00t-2.md:36,56,66`](gr00t-2.md), `R:p14` |
| The language part: a frozen Cosmos-Reason1 VLM, read through cross-attention | The Reasoner tower in the same network. Generator tokens attend to its tokens in each layer. | [`gr00t-2.md:53,68`](gr00t-2.md), `R:p12` |
| The video tokenizer: Wan 2.1 VAE (GR00T 2), Wan 2.2 VAE (Turbo) | Wan 2.2 VAE, 4 x 16 x 16 | [`gr00t-2.md:67`](gr00t-2.md), `C:inference/configs/model/Cosmos3-Nano.yaml:134,149-150` |
| The idea: imagine the future video, read the actions from the same computation | The same idea in the modes `wam` and `policy` | [`gr00t-2.md:5-7`](gr00t-2.md), `R:p10` |

Difference in access: GR00T 2 has no public weights ([`gr00t-2.md`](gr00t-2.md)). Cosmos 3 has 18 public model repositories [HF].
Thus Cosmos 3 is the WAM that you can run in this repository today.
The framework also holds post-training code for GR00T-N1.7, an older GR00T model (`D:post_training/choose_path.md:54`).

### The VLA trends of ICLR 2026

| Trend or claim in [`iclr26_vla.md`](iclr26_vla.md) | Where Cosmos 3 stands | Evidence |
|---|---|---|
| Trend 6, claim 24 (line 121): "Video models give useful priors. They are slow at inference and costly to fine-tune." | It is the largest public example of this trend. Slow: 1.59 s for one chunk on an A100, against 80 ms for `pi05_libero`. Costly: 16 GPUs, or 53.7 h on a 256 GB GPU. | [run], [card] |
| Trend 8, claim 26 (line 123): most VLAs avoid pretraining on mixed action spaces. | Cosmos 3 does it: one action table row for each robot type, 10 trained rows in the base model. | [run], `R:p8-9` |
| The paper says that mid-training on mixed actions helps: 24.6 % against 0.0 % on LIBERO-10 after 500 iterations. | A claim of the paper. Not checked. | `R:p70`, Table 20 |
| Trend 3 (lines 117-118): action tokenizers such as FAST. | Not used. Actions are continuous tokens, one for each step, made by flow matching. | `C:data/generator/sample_token_counter.py:321-330` |
| Trend 4, claim 22 (line 119): quantization and distillation for speed. | Both exist: FP8 checkpoints, four-step students, 4 denoising steps in the DROID server. | `D:inference.md:213`, `C:scripts/action_policy_server_robolab.py:350` |
| Trend 5, claim 23 (line 120): RL fine-tuning has no standard method. | The framework has Joint PPO for GR00T-N1.7 and pi0.5. It has none for a Cosmos 3 policy. | `D:post_training/model_algorithm_support.md:16,23-24` |
| Claim 8 (line 105): LIBERO results near 99 % do not separate models. | We compare with an interval, not with two bare numbers. | "Verification", lesson A of `vla/` |
| The Cosmos Policy paper (line 198) fine-tunes an older Cosmos video model. | Cosmos 3 puts the action head into the base model. | [`iclr26_vla.md:198`](iclr26_vla.md) |

### What a Cosmos 3 policy needs to drive our SO-101 task

Our task: `SO101PickCubeVision`, wrist camera of 16 x 16 pixels, 10 Hz, joint increments (`third_party/SIM2REAL.md:45-51`).
The arm has 5 joints and a gripper (`third_party/SIM2REAL.md:153`).

| Need | State today | Source |
|---|---|---|
| A trained action table row for the SO-101 | Absent. The domain table has `so101-molmo-midtrain-15hz` (id 25). The public Edge base has a zero bias there. | `C:data/generator/action/utils/domain_utils.py:41`, [run] |
| Demonstrations in LeRobot 3.0 format with video | Absent. Our teleoperation logs are MCAP files. The converter is "Missing". | `third_party/SIM2REAL.md:639-640` |
| Camera pictures that the model can read | 16 x 16 pixels is too small: the smallest canvas of the recipe is 192 x 320. Render the camera larger. | `D:action_policy_libero_posttrain.md:51-53` |
| An action layout | Choice A: 10 numbers (EE pose change and gripper), with forward kinematics. Choice B: joint positions, as the DROID recipe (8 numbers there). | `D:action_fd_droid_posttrain.md:17`, `D:action_policy_droid_posttrain.md:52` |
| Action statistics | `F:tools/compute_action_stats.py` (153 lines) writes the file. Not run here. | `wc -l` |
| A dataset class and an experiment file | Copy the LIBERO pair: 330 and 233 lines. | `C:data/generator/action/datasets/libero_lerobot_dataset.py`, `C:configs/base/experiment/action/posttrain_config/action_policy_libero_nano.py` |
| Compute for SFT | The Nano recipe is outside our cluster limits. An Edge recipe for a policy does not ship in the clone. | "Requirements" |
| Speed at 10 Hz | One chunk of 16 actions is 1.6 s of motion at 10 Hz. The Nano server needs 1.59 s for it on an A100. The robot then acts on a picture that is 1.6 s old. | [run] |
| A safety layer and the deploy bridge | Outside the framework. Keep the limit checks of our deploy code. | `third_party/SIM2REAL.md` section 12 |

The Hugging Face listing shows 9 community repositories with SO-101 or SO-ARM in the name [HF].
Examples: `geonmin-kim/Cosmos3-Edge-Policy-SO101-init` and `sapanostic/cosmos3-edge-so101-pick-place-testtube-helicopter-300eps`.
We read the card of the first one [card]. It holds the Edge-Policy-DROID weights in the LeRobot `cosmos3` policy format, without SO-101 training.
Its configuration has 6 action numbers: 5 joints and the gripper.
We downloaded none and tested none.

### Other parts of this repository

| Repo part | Connection | Status |
|---|---|---|
| [`vla/libero_eval/`](../../vla/libero_eval/README.md) | The same benchmark with `pi05_libero` in openpi. Our report tool reads its episode files. | Compared, see "Verification" |
| `vla/vla_lab/benchmark_stats.py` | Wilson interval and difference interval for the comparison. | Used |
| [`integrations/robodojo/`](../../integrations/robodojo/README.md) | A third policy-server protocol. The wire table is in the lesson. | Compared by reading and by measurement |
| [`third_party/openpi`](iclr26_vla.md) | The RoboLab server of Cosmos imports the openpi WebSocket server class. | Read only (`C:scripts/action_policy_server_robolab.py:4-10`) |
| [`RoboLab.md`](RoboLab.md) | The benchmark of the DROID policy. The paper reports 39.7 % for Cosmos3-Nano-Policy-DROID. | Not run (`R:p68`) |
| `third_party/SIM2REAL.md` | A WAM is one more policy form for the deploy loop. | Open |

## Feynman loop

| Step | Content |
|---|---|
| Plain words | Cosmos 3 puts text, video and actions into one sequence. A mode marks some parts as given. The model fills the rest. A policy is the mode "first frame given, actions and future frames absent". |
| Analogy | The chess player with the board in the mind (Overview). The action table row is the player's knowledge of one set of pieces: a new robot is a new set. |
| Teach-back question 1 | One clip, one model. Why is the action error of inverse dynamics 0.006 and the action error of the policy 0.14? |
| Answer to check | Inverse dynamics sees all frames. Only one action sequence explains them. The policy sees one frame. Many futures are possible, and the recorded one is only one of them. |
| Teach-back question 2 | The base model has a domain id for the SO-101. Why can it not drive the SO-101? |
| Answer to check | The id selects a row of the action tables. This row never had a training step. Its output is a random linear map of the model state. |
| Gap check 1 | Can you say which tokens are clean in `forward_dynamics`? If not, read "Modes". |
| Gap check 2 | Can you say why the LIBERO server needs 30 model calls for one chunk? If not, read the Terms rows "Flow matching" and "Denoising step". |
| Gap check 3 | Open: no SFT run, no real robot, no SO-101 data. |

## Verification

All rows: 2026-11-28 and 2026-11-29, DESY Maxwell, glibc 2.34, no container, no Hugging Face token.
Details, commands and figures: [`integrations/cosmos3/README.md`](../../integrations/cosmos3/README.md).

| Step | Check | Result |
|---|---|---|
| a | Environment: `bash integrations/cosmos3/install_env.sh` | 445 packages, torch 2.10.0+cu130, Python 3.13. 15 GB. A second run into an empty directory: exit code 0 after 383 s. |
| a | glibc audit of all compiled files | 1,105 files in 125 wheels. 0 wheels need more than this node gives. Highest need: `GLIBC_2.34`. |
| a | GPU check, Slurm 26018253 and 26018294, A100-PCIE-40GB | 13 compiled modules import. Attention differs from PyTorch by 0.003 at most. torchcodec decodes 17 frames. |
| b | Framework tests, marker `L0 and CPU`, Slurm 26018199, CPU node `max-wn162`, 9 min 38 s | 3,226 tests: 3,174 passed, 2 failed, 1 error, 49 skipped. Slurm 26019313 on `max-wn056`: the same counts. |
| b | The 2 failures | `load_balancing_test.py`, 2 tests: gradient differs, "Greatest relative difference: 0.5". Cause not found. |
| b | The 1 error | `tests/automl/workload_test.py`: `No module named 'automl_core'`. The wheel is not public. |
| b | Our tests, `integrations/cosmos3/tests/` | 115 passed on a CPU node (Slurm 26019605). |
| c | Cosmos3-Edge, 4 modes, Slurm 26018294, A100-PCIE-40GB, 3 min 11 s | 1.2 to 1.7 s for each sample. Peak 7.5 to 15.6 GB. |
| c | Cosmos3-Nano, 4 modes, Slurm 26019137, A100-SXM4-80GB, 5 min 21 s | 2.4 to 3.8 s for each sample. Peak 17.5 to 39.4 GB. |
| c | Forward dynamics: PSNR of the 16 predicted frames against the recorded clip | Edge 25.04 dB. Nano 26.65 dB. |
| c | Inverse dynamics: action MSE against the recorded actions | Edge 0.0078. Nano 0.0055. |
| c | Policy (`wam`): action MSE against the recorded actions | Edge 0.238. Nano 0.139. The recorded future is only one of the possible futures. |
| c | Outputs viewed | Forward dynamics repeats the grasp and lift of the bowl. Nano's policy also grasps and lifts. Edge's policy leaves the bowl. |
| d | Action head audit of 2 checkpoints | Edge base: 10 trained rows, no LIBERO row. LIBERO export: row 5 only. |
| d | Data step on the real LIBERO-10 data | 379 episodes, 101,469 frames, 1.41 hours. The upstream dataset class gives video `[3,17,256,512]` and action `[16,10]`. |
| d | Smoke run, Slurm 26018720, A100 80GB: 2 tasks x 2 trials | 4 of 4 successes. Server memory 31.9 GB. |
| d | LIBERO-10, 10 tasks x 50 trials, seed 7, Slurm array 26018867 | 476 of 500 (95.2 %, Wilson interval 93.0 % to 96.8 %). No trial has an error. All 24 failures reach the step limit. |
| d | Comparison with `pi05_libero` (464 of 500, Slurm 26016086) | +2.4 points (-0.6 to +5.4): not distinguishable. With two pi0.5 seeds (923 of 1,000): +2.9 (+0.2 to +5.3). Task 8 gives the difference: 49 of 50 against 31 of 50. |
| e | Policy server: time for one chunk of 16 actions, 30 denoising steps | A100 80GB: 1.59 s. H100: 0.98 s. Batch of 8: 8.3 s and 3.85 s. |
| e | Wire protocol | HTTP and JSON. Request 467 kB (two PNG pictures). Answer 3.5 kB for one chunk. |
| all | Linter on this file | 0 long, 0 passive, 0 filler |

The paper reports 97.4 % for its own LIBERO-10 run after 2,000 iterations (`R:p70`).
The card of the public export reports 95.1 ± 0.1 % over 3 seeds [card].
Both are statements of NVIDIA. Our run is the row "LIBERO-10" above.

| Not verified | Reason |
|---|---|
| SFT training of any model | Hardware: 16 GPUs, or one GPU with 256 GB. |
| The DROID policy checkpoints, RoboLab, RoboCasa | Not downloaded. RoboLab needs Isaac Sim; the nodes have glibc 2.34. |
| Guardrails switched on | The model needs an approved login. We used no token. |
| Cosmos3-Super, sound, text-to-image, transfer, the world-simulation models | Outside the robot question, or too large for one GPU. |
| Other backends, NIM, quantization, AutoML, post-training with RL | Documents read only. |
| The 2,766 collected tests outside the marker `L0 and CPU`, and all tests of `posttrain` | They need a GPU, a model or data. The upstream CI also ignores `posttrain`. |
| Plain prompts without `--format-prompt-as-json True` | Not tested. |
| The LIBERO seeds 0, 1 and 2 of the card | We used seed 7, as `vla/libero_eval`. |
| A real robot | No hardware. |
