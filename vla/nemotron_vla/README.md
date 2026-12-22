# Nemotron-VLA: a Small Diffusion VLA on Two Frozen NVIDIA Models, from MetaWorld to an SO-101 Arm

Nemotron-VLA reads one camera image, one instruction and the robot state. It writes the next action.
Two large models stay frozen: RADIO reads the image, Nemotron Nano 9B v2 reads the words.
A small network of about 3 million weights joins the three inputs and makes the action with diffusion.
Upstream trains it on 8 MetaWorld tasks and tests it on the start states of its own training data.
This lesson runs the upstream experiment again with pins and seeds, then tests it on new start states.
Then it moves the same model to a different robot: the SO-101 arm of MuJoCo Playground.
There the instruction is the only place where the goal is. The VLA runs as a server, and MuJoCo calls it.
One Slurm job does all of it, from the downloads to the videos.

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Upstream | [nemotron-vla](https://github.com/keivalya/nemotron-vla/tree/2221539def699eb58134359aa0ecb7f653af7cce) as the submodule `third_party/nemotron-vla`, commit `2221539`, MIT |
| Frozen vision model | RADIO v2.5-B ([NVlabs/RADIO](https://github.com/NVlabs/RADIO/tree/4ffaf15d0ff48197c194e306772bdb5fb92db230), weights `nvidia/RADIO`): one summary vector of 2304 numbers for each image |
| Frozen language model | [NVIDIA-Nemotron-Nano-9B-v2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/tree/6533e8de2c68e4536bf7c411d7a3ce5734111476): 56 layers (27 Mamba-2, 4 attention, 25 MLP), width 4480 (`config.json`) |
| Trainable part | Upstream `NemotronVLA` (`models.py`), unchanged: 2,783,492 weights (MetaWorld), 3,372,038 (SO-101 state) |
| Simulators | MetaWorld 3 (8 tasks, scripted experts); MuJoCo Playground `997cf26`, task `SO101PickCube`, a PPO expert |
| Pipeline | [`slurms/nemotron_vla.sh`](../../slurms/nemotron_vla.sh): 7 stages, one GPU, 57 min 25 s |
| Results | [`results/summary.json`](results/summary.json), figures and videos in [`results/`](results/) |

What the run measured on one NVIDIA H200 NVL. Slurm job 26179729 ran all stages. Job 26182898 added the centered variant and the RADIO check:

| Question | Answer |
|---|---|
| Does the upstream MetaWorld result repeat? | Yes. Cell 27: 10/10, as upstream. Cell 28: 7/8 with the same failed task (window-open), as upstream. Demonstrations: 15,688 steps against 15,696 |
| Does the VLA work on start states outside its training data? | Mostly: 129/160 (95 %: 0.74 to 0.86). 5 tasks 20/20; window-open 0/20 |
| Does a new wording of an instruction work? | No for MetaWorld: 1/20 on push-v3. On the SO-101, paraphrases do as well as the training wording, because neither steers the goal (next row) |
| Does the SO-101 VLA follow the goal in the instruction? | Not as upstream builds it: 22/40, the side is at chance. The left and right text vectors have cosine 0.9998. With the mean of the training vectors subtracted: 40/40. New wordings still fail (20/40, always left) |
| Does the run repeat? | Training: identical weights in two runs. Demonstrations: identical physics and images in a new process (8 of 8 MetaWorld, 2 of 2 SO-101). Three CPU types give the same SO-101 physics with two settings (section 11) |

### 1.2 Stage map

<p align="center">
  <img src="assets/flow_vla-nemotron-vla-stages.png" alt="fetch.py downloads RADIO and Nemotron and checks the SHA-256 of each file. The collect stage runs on the CPU: MetaWorld with 8 tasks x 30 episodes of scripted experts, and the SO-101 in MuJoCo with 2 goals x 50 episodes of a PPO expert, trained with MuJoCo Warp on a GPU. The features stage (GPU) runs RADIO for each frame and Nemotron for each text. The train stage (GPU) trains 4 models, each 2 times. The eval stage runs MetaWorld in closed loop and the SO-101 with a VLA server and a MuJoCo client. The report gives tables, figures and videos." width="920">
</p>

*Read from left to right; the frame holds the two collect jobs, and the PPO expert feeds the SO-101 demonstrations.*

### 1.3 Source rule

Each number in this file comes from a file in [`results/`](results/) or from a command in section 13.
Each claim about upstream names the file and the line at commit `2221539`.
`models.py` stays upstream code: [`upstream.py`](upstream.py) reads it from the pinned commit and runs it unchanged.

## 2. Terms

| Term | Meaning here |
|---|---|
| VLA | Vision-language-action model: image and words in, robot action out |
| Frozen | The weights do not change in training. The lesson computes their outputs one time and stores them |
| Summary vector | The one vector that RADIO gives for a whole image (2304 numbers for v2.5-B) |
| Text vector | The mean of Nemotron's last hidden states over the tokens of the instruction (4480 numbers) |
| Diffusion head | The part that starts with random numbers and removes noise in 20 steps to get one action |
| Expert | The policy that makes the demonstrations: MetaWorld's scripted policies, or our PPO policy for the SO-101 |
| Episode | One run from a reset to the end: success, or 150 steps (MetaWorld), or 250 and 300 steps (SO-101) |
| Start state | The positions of the robot and the objects after a reset. A seed fixes them |
| Held-out | Start states that no training episode has |
| Closed loop | The VLA acts, the simulator steps, the VLA sees the result. Errors can grow |
| Physics digest | SHA-256 of the observations and actions of an episode. Equal digests mean equal trajectories, bit for bit |
| Wilson interval | A 95 % interval for a success rate from k successes in n episodes |

## 3. Core Architecture

The model, as upstream builds it (`models.py`, lines 221 to 560):

<p align="center">
  <img src="assets/flow_vla-nemotron-vla-model.png" alt="The image (224 x 224) goes through RADIO v2.5-B, frozen, to a summary of 2304 numbers, and vision_proj (Linear + LayerNorm) makes 256. The instruction goes through Nemotron Nano 9B v2, frozen: the mean of the last hidden states has 4480 numbers, and text_proj (Linear + LayerNorm) makes 256. The robot state goes through the StateEncoder (MLP) to 256. CrossAttentionFusion takes the 3 tokens, runs self-attention with 4 heads and takes the mean of the 3 tokens: 256. The DiffusionPolicyHead (DDPM, T = 20, MLP denoiser) makes one action." width="920">
</p>

*Read from left to right: three inputs, each projected to 256 numbers, meet in the fusion; the diffusion head turns the fused token into one action. Blue lines name the upstream classes.*

The files of the lesson:

| File | Does | Runs in |
|---|---|---|
| [`pins.py`](pins.py) | All versions, hashes, seeds, tasks, goals and training settings | both |
| [`install_env.sh`](install_env.sh) | Two uv environments from lock files; Playground and the menagerie from the recorded submodule commits | login node |
| [`fetch.py`](fetch.py) | Downloads RADIO code and weights and Nemotron; checks each SHA-256; `--verify` checks again | lesson env |
| [`upstream.py`](upstream.py) | Reads `models.py` from commit `2221539` with `git show`; records its SHA-256 | lesson env |
| [`encoders.py`](encoders.py) | Loads RADIO and Nemotron; image preparation; text vectors; deterministic settings | lesson env |
| [`metaworld_stage.py`](metaworld_stage.py) | MetaWorld demonstrations and the closed-loop evaluation | lesson env |
| [`train_expert.py`](train_expert.py) | Playground PPO training with the compatibility shim | Playground env |
| [`so101_sim.py`](so101_sim.py) | The SO-101 scene with a fixed goal; expert check; demonstrations; the deployment client | Playground env |
| [`features.py`](features.py) | RADIO features of each frame, Nemotron vectors of each text | lesson env |
| [`train.py`](train.py) | Trains upstream `NemotronVLA` on the features; trains again and compares the weights | lesson env |
| [`policy.py`](policy.py), [`serve.py`](serve.py) | The trained VLA as a policy, and as a TCP server on 127.0.0.1 | lesson env |
| [`wire.py`](wire.py) | The message format between server and client: a JSON header and raw arrays | both |
| [`repeat.py`](repeat.py) | Collects first episodes again in a new process; compares physics digests | lesson env |
| [`report.py`](report.py) | `summary.json`, figures and videos | lesson env |
| [`../../tools/playground_compat.py`](../../tools/playground_compat.py) | Fixes a field-name mismatch between Playground `997cf26` and its locked `mujoco_warp` | Playground env |

Two environments are necessary. The lesson needs torch 2.10 and transformers 5.27 for Nemotron.
Playground locks its own torch, MuJoCo and MuJoCo Warp. One process cannot hold both.
So the deployment is two processes. The VLA serves actions; the simulator asks for them:

<p align="center">
  <img src="assets/flow_vla-nemotron-vla-deploy.png" alt="The server serve.py runs in the lesson environment on a GPU; the client so101_sim.py deploy runs in the Playground environment with CPU MuJoCo. 1. The server loads the checkpoint and RADIO, binds 127.0.0.1:0 and writes a port file. 2. The client sends hello. For each episode: 3. the client sends reset(instruction, seed). For 300 control steps (6 s at 50 Hz): 4. the client sends act(side image, wrist image, state), 5. the server answers with an action (6 joint targets), 6. the client runs a MuJoCo step. 7. At the end the client sends bye." width="920">
</p>

*Read the numbers in order: the top frame is the server, the lower frame the client. The dashed arrows repeat the control step and the episode.*

## 4. Prerequisites

| Need | Value |
|---|---|
| GPU | One GPU with 24 GB or more. Nemotron in bfloat16 needs about 18 GB. The run used one H200 NVL |
| CPU | 16 cores for the job. The SO-101 collection and deployment run on the CPU |
| Disk | 37 GB after the run in `$NEMOTRON_VLA_ROOT` (default `$IMV_DATA/nemotron_vla`) |
| Disk use | Models 18 GB, venv 8.7 GB, Playground source 8.1 GB, run folder 2.0 GB |
| Internet | Only for `install_env.sh` and `fetch.py`. The job runs offline (`HF_HUB_OFFLINE=1`) |
| Tools | git, `uv` (here through `pixi exec uv`), EGL for rendering without a display |
| Submodules | `third_party/nemotron-vla`, `third_party/mujoco_playground`, `third_party/mujoco_menagerie` |
| Licenses | RADIO: research or evaluation only. Nemotron: NVIDIA Open Model License. See section 15 |

## 5. Quickstart

From the repository root:

```bash
# 1. Environments and models, one time (internet)
bash vla/nemotron_vla/install_env.sh
NVLA=${NEMOTRON_VLA_ROOT:-$IMV_DATA/nemotron_vla}
PYTHONPATH=$PWD $NVLA/venv/bin/python -m vla.nemotron_vla.fetch
# 2. Tests (seconds)
PYTHONPATH=$PWD $NVLA/venv/bin/python -m pytest -q vla/nemotron_vla
# 3. A small run of all stages (minutes)
tools/submit.sh --export=ALL,SMOKE=1,RUN=smoke slurms/nemotron_vla.sh
# 4. The full run (hours)
tools/submit.sh slurms/nemotron_vla.sh
# 5. Only some stages again, for example after a change of the training
tools/submit.sh --export=ALL,STAGES="train eval report" slurms/nemotron_vla.sh
```

Each stage skips work whose output exists. Delete the output of a stage to run it again.

## 6. Stage 1: the two frozen encoders

The VLA never sees pixels or words. It sees two fixed vectors: one for the image, one for the instruction.
The `features` stage computes them one time for all frames and all texts.
Training then needs no GPU memory for the two large models.

### 6.1 The image: RADIO v2.5-B

| Step | Upstream (`models.py`, lines 61 to 110) | Ours ([`encoders.py`](encoders.py)) |
|---|---|---|
| Size | `Resize(224, BICUBIC)` and `CenterCrop(224)` of a PIL image | The same with torchvision v2 on the uint8 tensor, `antialias=True` |
| Store | The 480 x 480 frame in one `.npz` for each task (`collect_multitask.py`, lines 170 to 176) | The 224 x 224 frame, rounded to uint8 (`prepare_image`) |
| Range | `ToTensor()`: [0, 1] | [0, 1] |
| Normalization | `input_conditioner(x)`, then `radio_model(x)` | `radio_model(x)` only |
| Precision | float16 (`load_radio_model`, line 24) | float32 |
| Output | `summary`: 2304 numbers | the same |

The RADIO forward applies `input_conditioner` itself (NVlabs/RADIO `4ffaf15`, `radio/radio_model.py`, line 196).
Its docstring asks for pixels in [0, 1]. So upstream normalizes two times.
[`encoder_checks.py`](encoder_checks.py) measures the effect on the first frame of each MetaWorld task:

| Quantity | One normalization (ours) | Two normalizations (upstream) |
|---|---|---|
| Backbone input range | -1.792 to 2.146 | -8.464 to 6.301 |
| Backbone input standard deviation | 0.812 | 3.035 |
| Mean cosine between the 8 tasks' vectors | 0.9568 | 0.9732 |
| Largest cosine between two tasks | 0.9974 | 0.9995 |

The two vectors of the same frame have cosine 0.40 to 0.53 (mean 0.46, `results/summary.json`, `encoder_checks`).
So upstream feeds RADIO an input almost 4 times wider than its training range, and gets a different vector.
The tasks also move closer together. The upstream model still learned MetaWorld from these features.
With one normalization, our run matches the upstream results of cells 27 and 28 (section 8).

The test `test_prepare_image_is_close_to_the_upstream_pil_path` compares our preparation with upstream's PIL path.

### 6.2 The instruction: Nemotron Nano 9B v2

Upstream (`models.py`, lines 162 to 205) tokenizes the instruction and runs the model with the hidden states on.
It takes the last hidden state and averages it over the tokens: one vector of 4480 numbers.
We do the same with the attention mask, in bfloat16, with the native `NemotronH` class of transformers 5.27.
Upstream loads float16 with `trust_remote_code=True`, and so needs `mamba-ssm` and `causal-conv1d` (README, line 89).
The native class needs neither. `fetch.py` checks the SHA-256 of all 4 weight files and of `tokenizer.json`.

How far apart are the instruction vectors? `features.py` stores the cosine similarity of each pair:

| Pair of instructions | Cosine |
|---|---|
| "lift the cube and hold it on the left" / "... on the right" | 0.9998 |
| "pick up the block and move it to the left side" / "... to the right side" | 0.9999 |
| "lift the cube and hold it on the left" / "pick up the block and move it to the left side" | 0.9536 |
| "open the door" / "open the window" (MetaWorld) | 0.9902 |
| "open the door" / "close the drawer" (MetaWorld) | 0.9509 |
| Lowest pair of the 8 MetaWorld tasks: "close the drawer" / "pick up the object and place it at the goal" | 0.7648 |

Two instructions that differ in one word, left or right, are almost the same vector.
Two instructions with the same goal and other words are further apart. Section 10 shows what this does to the SO-101.

## 7. Stage 2: the trainable part and its diffusion head

The trainable part is upstream `NemotronVLA` (`models.py`, lines 442 to 560), unchanged.
[`upstream.py`](upstream.py) reads the file from commit `2221539` and records its SHA-256 in each checkpoint.
`vision_proj` and `text_proj` map 2304 and 4480 numbers to 256. `StateEncoder` maps the state to 256.
`CrossAttentionFusion` puts the 3 vectors in a sequence of 3 tokens, applies self-attention and an MLP.
Then it takes the mean of the 3 tokens: the condition `c` (lines 242 to 292).

### 7.1 The diffusion head

The head is a DDPM with T = 20 steps (lines 300 to 440). Training adds noise to an expert action `a`:

```math
\bar\alpha_t = \prod_{s=0}^{t} (1 - \beta_s), \qquad \beta_s = \text{linspace}(10^{-4},\ 0.02,\ 20)
```

```math
x_t = \sqrt{\bar\alpha_t}\, a + \sqrt{1 - \bar\alpha_t}\, \varepsilon, \qquad
\mathcal{L} = \lVert \varepsilon_\theta(x_t, t, c) - \varepsilon \rVert^2
```

The sampler starts with `x` from N(0, I). At each step it estimates the action and steps down:

```math
\hat a = \frac{x_t - \sqrt{1 - \bar\alpha_t}\, \varepsilon_\theta(x_t, t, c)}{\sqrt{\bar\alpha_t}}, \qquad
x_{t-1} = \sqrt{\alpha_t}\, \hat a + \sqrt{\beta_t}\, z
```

At t = 0 it returns `â`. The tests check the schedule, the marginal of `q_sample`, and the sampler with a perfect denoiser.

### 7.2 Two gaps in the head

The test `test_upstream_schedule_never_reaches_noise_and_the_reverse_step_is_not_the_ddpm_posterior` holds the numbers.

| Gap | Numbers | Effect |
|---|---|---|
| The schedule ends far from noise | `ᾱ` at t = 19 is 0.8168. The noisiest training input is 0.904 a + 0.428 ε. With T = 1000 (Ho et al. 2020) it is 4.0e-5 | The sampler starts from N(0, I), an input that training never shows |
| The reverse step is not the DDPM posterior | First step: noise std 0.1414 (`√β`). The posterior of Ho et al. 2020 (eq. 6, 7) has 0.1348 and another mean. The network saw noise std 0.4081 at t = 18 | Each step feeds the network an input with less noise than its training input |

We keep both gaps: the lesson runs upstream's model. The first step mostly maps noise to a first guess `â`.
The next 19 steps then refine a guess that is already close to the data.

### 7.3 Training

[`train.py`](train.py) follows `train_nemotron_vla` (`utils.py`, lines 65 to 177):

| Setting | Upstream | Ours |
|---|---|---|
| Optimizer | AdamW, lr 3e-4, weight decay 1e-5 (notebook cell 22) | The same |
| Schedule | `CosineAnnealingLR`, `eta_min = lr x 0.01` (lines 114 to 118) | The same |
| Gradient clip | 1.0 (line 145) | The same |
| Batches | 128, shuffled, last batch dropped (lines 98 to 105) | The same; the shuffle uses a CPU generator with seed `seed x 1000003 + epoch` |
| Epochs | 80 | 80 |
| Normalization | None | MetaWorld: none, as upstream. SO-101: mean and std of the state and the action (std floor 1e-3) |
| Determinism | None | Seeds, no TF32, deterministic cuDNN and `torch.use_deterministic_algorithms` |
| Repeat check | None | Each model trains 2 times; the job fails if the two weight digests differ |

## 8. Stage 3: MetaWorld, as upstream runs it, then on new start states

### 8.1 Demonstrations

[`metaworld_stage.py`](metaworld_stage.py) `collect` repeats notebook cell 11: 8 tasks, 30 episodes each, seed 42.
The scripted policy of MetaWorld acts; an episode ends at success or after 150 steps.
Upstream printed its counts in cell 11. Ours, from `demos.json` of the run:

| Task | Steps, ours | Steps, upstream | Expert successes, ours | Expert successes, upstream |
|---|---|---|---|---|
| button-press-v3 | 1785 | 1785 | 30/30 | 30/30 |
| door-open-v3 | 2424 | 2431 | 29/30 | 29/30 |
| drawer-close-v3 | 2353 | 2355 | 30/30 | 30/30 |
| faucet-open-v3 | 1771 | 1771 | 30/30 | 30/30 |
| pick-place-v3 | 1557 | 1553 | 30/30 | 30/30 |
| push-v3 | 1818 | 1821 | 30/30 | 30/30 |
| reach-v3 | 1341 | 1341 | 30/30 | 30/30 |
| window-open-v3 | 2639 | 2639 | 30/30 | 30/30 |
| All | 15,688 | 15,696 | 239/240 | 239/240 |

4 of 8 tasks have the same number of steps; the other 4 differ by 2 to 7 steps.
Upstream pins no package version (README, lines 86 to 90). We use MetaWorld 3.1.2 and MuJoCo 3.3.0.
A different MuJoCo or MetaWorld release is a probable cause of the small differences.

### 8.2 Training

80 epochs on the 15,688 steps took 33.5 s on one H200 NVL. Two runs gave the same weights (digest `c52ca751…`).
The model has 2,783,492 weights, as upstream cell 21 prints. The final loss is 0.1177; upstream cell 22 ends at 0.1148.

### 8.3 Evaluation

An episode succeeds if MetaWorld reports success at any of its 150 steps (upstream `utils.py`, lines 286 to 287).

| Protocol | Start states | Ours | Upstream |
|---|---|---|---|
| Cell 27 | push-v3, seed 42: the first 10 training episodes | 10/10 (95 %: 0.72 to 1.00) | 10/10 |
| Cell 28 | 8 tasks, seed 42: the first training episode of each | 7/8; window-open fails | 7/8; window-open fails |
| Cell 28, new instruction | push-v3, "move the red block forward" | 0/1 | 0/1 |
| Held-out | 8 tasks x 20, seed 1000: not in the training data | 129/160 (95 %: 0.74 to 0.86) | New protocol |
| Held-out, new instruction | push-v3 x 20, "move the red block forward" | 1/20 (95 %: 0.01 to 0.24) | New protocol |

Our run repeats each upstream result of cells 27 and 28, task by task.
On held-out start states, 5 tasks succeed in 20 of 20 episodes:

![MetaWorld held-out success](results/figures/metaworld_success.png)

| Task | Held-out success | 95 % interval |
|---|---|---|
| button-press, drawer-close, faucet-open, pick-place, push | 20/20 each | 0.84 to 1.00 |
| reach-v3 | 17/20 | 0.64 to 0.95 |
| door-open-v3 | 12/20 | 0.39 to 0.78 |
| window-open-v3 | 0/20 | 0.00 to 0.16 |

The video [`results/videos/metaworld_heldout.mp4`](results/videos/metaworld_heldout.mp4) shows the first held-out episode of each task.
The text vector of "open the window" has cosine 0.9902 with "open the door" (section 6.2). This is an observation, not a cause.
The image already tells the tasks apart, so the text has little work to do in MetaWorld.
The new instruction "move the red block forward" fails: the model never saw a vector near it in training.

## 9. Stage 4: the SO-101 arm, its expert and its demonstrations

`SO101PickCube` of MuJoCo Playground asks the arm to lift a cube to a target. The target changes at each reset.
[`so101_sim.py`](so101_sim.py) makes the goal a word. Two fixed goals exist; the instruction names one:

| Goal | Position (m) | Training instruction | Paraphrase (evaluation only) |
|---|---|---|---|
| left | (0.25, 0.09, 0.15) | "lift the cube and hold it on the left" | "pick up the block and move it to the left side" |
| right | (0.25, -0.09, 0.15) | "lift the cube and hold it on the right" | "pick up the block and move it to the right side" |

The scene hides the target marker (alpha 0), so no image shows the goal.
The expert sees the goal in its observation (columns 15 to 17: cube to goal). The VLA never gets these columns.
The test `test_vla_state_never_contains_the_goal` checks this for the VLA state columns.
Success: the cube centre is within 5 cm of the named goal at the last step.

| Step | Result |
|---|---|
| PPO expert, Playground `rsl_rl` on the GPU, seed 0, 1000 iterations | 16 min 26 s on one H200 NVL; checkpoint `model_999.pt`, SHA-256 `c3823037…` |
| Expert check in CPU MuJoCo, 20 episodes for each goal | 39/40 (95 %: 0.87 to 1.00): left 20/20, right 19/20 |
| Demonstrations: 50 episodes for each goal, 250 steps (5 s at 50 Hz) | 100 episodes, 25,000 steps, 100/100 successes, 4 min 45 s |
| Images | `side` and `robot/wrist_cam`, 224 x 224, EGL |

## 10. Stage 5: deployment: the VLA drives the SO-101 in MuJoCo

[`serve.py`](serve.py) holds the VLA on the GPU. [`so101_sim.py`](so101_sim.py) `deploy` runs CPU MuJoCo and asks for each action.
Each episode lasts 300 steps (6 s). Each variant runs 20 episodes for each goal and each instruction set.
The server needed 15.1 ms and 15.3 ms for each action, over 24,000 actions for each variant.

| Variant | State input | Text vector |
|---|---|---|
| `so101_vision` | joint positions and velocities, last action (columns 0 to 11, 18 to 23) | as Nemotron gives it |
| `so101_state` | the same plus gripper to cube (columns 0 to 14, 18 to 23) | as Nemotron gives it |
| `so101_state_centered` | as `so101_state` | minus the mean of the 2 training vectors (`train.py --text-center`) |

![SO-101 success](results/figures/so101_success.png)

Where does the cube end? The success rate alone hides it:

![SO-101 outcomes](results/figures/so101_outcomes.png)

| Variant | Instructions | Success (95 % interval) | Left goal | Right goal | Cube lifted | Cube ends at the other goal |
|---|---|---|---|---|---|---|
| PPO expert (sees the goal) | none | 39/40 (0.87 to 1.00) | 20/20 | 19/20 | – | – |
| `so101_vision` | training | 1/40 (0.00 to 0.13) | 0/20 | 1/20 | 3/40 | 1/40 |
| `so101_vision` | paraphrase | 4/40 (0.04 to 0.23) | 0/20 | 4/20 | 4/40 | 0/40 |
| `so101_state` | training | 22/40 (0.40 to 0.69) | 13/20 | 9/20 | 40/40 | 18/40 |
| `so101_state` | paraphrase | 20/40 (0.35 to 0.65) | 16/20 | 4/20 | 38/40 | 18/40 |
| `so101_state_centered` | training | **40/40 (0.91 to 1.00)** | 20/20 | 20/20 | 40/40 | 0/40 |
| `so101_state_centered` | paraphrase | 20/40 (0.35 to 0.65) | 20/20 | 0/20 | 40/40 | 20/40 |

Source: `results/summary.json`, keys `eval_so101` and `so101_outcomes`; follow-up job 26182898 for the centered variant.

What the runs show:

1. `so101_vision` almost never lifts the cube: 3 of 40 times with the training instructions.
   Its only view of the cube is one summary vector for each camera. A probable cause: the vector holds too little of the cube's position.
2. `so101_state` lifts the cube in 40 of 40 episodes and holds it 1.1 cm (median) from a goal. It picks the goal side by chance: 22/40.
   With the training instructions the cube ends left 24 times and right 16 times, whatever the instruction says.
   With the paraphrases it ends left 30 times, right 8 times, and near no goal 2 times.
3. The cause is in the text vectors. The left and right instructions have cosine 0.9998.
   The two wordings of one goal differ more (0.953). The mean over all tokens keeps the wording and loses the one word that names the side.
4. Centering fixes the training instructions. `so101_state_centered` succeeds in 40 of 40 episodes, as the expert does with the goal in view.
   After centering, the two training vectors are +d/2 and −d/2, with length 1.887 along the left-right direction and nothing else.
   `text_proj` is a linear layer and then a LayerNorm (`models.py`, lines 495 to 498). Without centering, the shared part sets the scale of the LayerNorm
   and the side difference stays small. With centering, the difference is almost all of the input, and the LayerNorm scales it to full size.
5. Centering does not fix the paraphrases: 20/40, and the cube ends at the left goal in all 40 episodes.
   The paraphrase vectors after centering have length 67.6. 66.9 of it is orthogonal to the left-right direction.
   Along that direction both are positive: +9.37 ("left side") and +8.06 ("right side"). So both read as "left".
   A new wording moves the vector further than the side word does. A fix needs a text encoder whose vectors keep the side word, or training with many wordings.

Videos of the first episode for each goal: [`results/videos/`](results/videos/), for example `so101_state_centered_train_right.mp4`.

## 11. Reproducibility: what repeats, and where

### 11.1 Pins

| Input | Pin | Check |
|---|---|---|
| Upstream code | commit `2221539` | `upstream.py` reads `models.py` with `git show`; each checkpoint stores its SHA-256 |
| RADIO code | NVlabs/RADIO `4ffaf15` as a tar archive | SHA-256 of the unpacked tree |
| RADIO weights | `nvidia/RADIO` revision `10f0448`, `radio-v2.5-b_half.pth.tar` | size 649,011,254 bytes and SHA-256 |
| Nemotron | revision `6533e8d` | SHA-256 of 4 weight files and `tokenizer.json` |
| Python packages | `env/uv.lock` (lesson), Playground's own `uv.lock` | `uv sync --frozen`; `ENV_MANIFEST.json` records both lock hashes |
| Simulators | Playground `997cf26`, menagerie `526cc49`, MetaWorld 3.1.2 | `install_env.sh` exports the recorded submodule commits with `git archive` |
| Seeds | `pins.py`: collection, evaluation, training, the robot build | Each JSON output records its seeds |

`upstream.py` never reads the working tree of the submodule. A local change there cannot reach a run.
Playground loads the SO-101 model of the menagerie from `<playground>/../mujoco_menagerie` if it exists.
Otherwise it downloads the menagerie at `HEAD` (`DEFAULT_MENAGERIE_COMMIT = 'HEAD'`). `install_env.sh` puts the pinned copy there.

### 11.2 Three traps that the pipeline closes

| Trap | What we saw | Fix |
|---|---|---|
| Random robot at startup | `SO101PickCube` randomizes the robot when it builds the task. It draws from the global torch generator. Two processes simulated two different robots | `so101_sim.Scene` seeds `random`, NumPy and torch with `SO101_BUILD_SEED = 0` before the build |
| CPU type | The same collection gave other trajectories on three CPU types (table below). MKL and the vectorized ATen kernels pick a code path for each instruction set | `MKL_CBWR=COMPATIBLE` and `ATEN_CPU_CAPABILITY=default`, set before `import torch` |
| Field names | Playground `997cf26` maps `site_xmat` to `site_xquat`; its locked `mujoco_warp` has no `site_xquat`. The first reset fails | `tools/playground_compat.py` removes the 3 mappings whose quaternion field is missing |

Physics digest of one SO-101 demonstration episode (first 16 hex digits), on three CPU types:

| Setting | Xeon Silver 4114 | Xeon E5-2640 v4 | EPYC 9555 |
|---|---|---|---|
| none | `777952377f13d34e` | `12eef60a7124c4b2` | `192eaaf13d37c375` |
| `MKL_CBWR=COMPATIBLE` | `27c7338854f1bf27` | `4670de1ed98c2353` | `27c7338854f1bf27` |
| `MKL_CBWR=COMPATIBLE ATEN_CPU_CAPABILITY=default` | `4670de1ed98c2353` | `4670de1ed98c2353` | `4670de1ed98c2353` |

With fixed actions instead of the expert, the two Xeon CPUs gave equal trajectories without settings.
So the CPU differences came from torch on the CPU, not from MuJoCo.
MetaWorld trajectories were equal on all machines without settings: its scripted experts use NumPy only.

### 11.3 What repeats in the main run

| Check | Result |
|---|---|
| MetaWorld demonstrations: first episode of each task, collected again in a new process | 8 of 8 equal in physics and images |
| SO-101 demonstrations: first episode of each goal, collected again in a new process | 2 of 2 equal in physics and images |
| Training: each model trained twice from seed 0 | identical weights: `metaworld` `c52ca751…`, `so101_vision` `027ba99f…`, `so101_state` `e0f67309…`, `so101_state_centered` `19618117…` |
| SO-101 evaluation, `so101_state_centered`, run again by the Kaggle notebook (Slurm 26184845, same GPU and CPU type) | 80 of 80 cube end positions equal to 0.1 mm (`kaggle/proof/proof.json`) |
| The same notebook on an A100 (Slurm 26184846) | same outcome in 79 of 80 episodes; in the 40 training episodes the cube differs by up to 16.3 mm. On the A100 the MuJoCo EGL image of the wrist camera changes from run to run. The noise stream is equal on V100, A100 and H200 |

The check compares the SHA-256 of the physics arrays and of the images (`repeat.py`; `results/summary.json`, keys `repeat_metaworld` and `repeat_so101`).

Images can differ by one grey level in a few pixels between runs: EGL rasterization on the GPU.
In a test of two SO-101 collections, 2 of 75,264,000 values differed, each by 1. The physics was equal.

### Published files

| Repository | Content | Size |
|---|---|---|
| [`so101-metaworld-vla-demos`](https://huggingface.co/datasets/anatolicvs/so101-metaworld-vla-demos/tree/99eba0550161f4cacde884fa8121f464c2552074) | Demonstrations of the SO-101 arm and of Meta-World | 1.2 GB |

Each link points to one fixed commit. Download it, then check the SHA-256 of each file:

```bash
hf download anatolicvs/so101-metaworld-vla-demos --repo-type dataset --revision 99eba0550161f4cacde884fa8121f464c2552074 \
  --local-dir so101_metaworld_vla_demos
pixi run --frozen -e publish python tools/hf_backup.py verify so101_metaworld_vla_demos
```

The check prints the number of files and `0 problems`.

## 12. API/Interface

Commands (lesson environment `$NVLA/venv/bin/python`, Playground environment `$NVLA/playground_src/.venv/bin/python`):

| Command | Environment | Writes |
|---|---|---|
| `python -m vla.nemotron_vla.fetch [--verify]` | lesson | `models/`, `models/MANIFEST.json` |
| `python -m vla.nemotron_vla.metaworld_stage collect --out DIR [--episodes N]` | lesson | `DIR/demos.json`, `DIR/episodes/ep_NNNN.npz` |
| `python -m vla.nemotron_vla.train_expert --env=SO101PickCube --seed=0 --logdir=DIR` | Playground | `DIR/model_N.pt` |
| `python -m vla.nemotron_vla.so101_sim expert --expert FILE --out DIR` | Playground | `DIR/expert_eval.json` |
| `python -m vla.nemotron_vla.so101_sim collect --expert FILE --out DIR` | Playground | `demos.json`, `episodes/` |
| `python -m vla.nemotron_vla.features --demos DIR --out FILE [--extra-text T ...]` | lesson | `features.npz` and its meta JSON |
| `python -m vla.nemotron_vla.encoder_checks --demos DIR --out FILE` | lesson | the RADIO normalization check |
| `python -m vla.nemotron_vla.train --features FILE --name NAME --out DIR [--state-slices S] [--normalize] [--repeat 2]` | lesson | `NAME.pt`, `NAME_train.json` |
| `python -m vla.nemotron_vla.metaworld_stage eval --checkpoint FILE --out DIR` | lesson | `metaworld_eval.json`, `metaworld_frames.npz` |
| `python -m vla.nemotron_vla.serve --checkpoint FILE --port-file FILE` | lesson | the port file; serves until `bye` |
| `python -m vla.nemotron_vla.so101_sim deploy --port-file FILE --out DIR` | Playground | `deploy.json`, `deploy_frames.npz` |
| `python -m vla.nemotron_vla.repeat --main DIR --again DIR --out FILE` | lesson | the digest comparison |
| `python -m vla.nemotron_vla.report --run DIR --out DIR` | lesson | `summary.json`, `figures/`, `videos/` |
| `python -m vla.nemotron_vla.hub export --checkpoint FILE --out DIR` | lesson | `DIR/model.safetensors`, `DIR/config.json` (no pickle); reads them back and compares |

The Python interface of a trained model ([`policy.py`](policy.py)):

```python
from vla.nemotron_vla.policy import VLAPolicy

pol = VLAPolicy("so101_state_centered.pt")   # or a Hub folder; checks the SHA-256 of upstream models.py
pol.reset("lift the cube and hold it on the left", seed=0)   # an unknown text raises KeyError
action = pol.act({"side": side_uint8, "wrist_cam": wrist_uint8}, obs_float32)
```

The trained models are public on Hugging Face: [`anatolicvs/nemotron-vla-so101-metaworld`](https://huggingface.co/anatolicvs/nemotron-vla-so101-metaworld).
The Kaggle notebook [`aytacozkan/nemotron-vla-so101-reproduce`](https://www.kaggle.com/code/aytacozkan/nemotron-vla-so101-reproduce) downloads the `so101_state_centered` model and checks the SHA-256 of each input. Then it runs the SO-101 evaluation on a T4 or a CPU. Its builder is [`kaggle/build_kaggle.py`](kaggle/build_kaggle.py).
[`hub.py`](hub.py) wrote them: safetensors for the arrays, JSON for the rest. `VLAPolicy` reads a `.pt` file or such a folder.
A test checks that the folder gives the same dictionary, bit for bit, and the same actions.
Licenses on the Hub: the heads carry the RADIO use limitation (research or evaluation only). The PPO expert and the results are Apache-2.0.

The server messages ([`wire.py`](wire.py)): a 4-byte big-endian header length, a JSON header, then the raw arrays.
The header lists each array with its name, dtype and shape. Allowed dtypes: uint8, int32, int64, float32, float64.
The server refuses a header over 64 KiB and a message over 256 MiB. It binds 127.0.0.1 only.

## 13. Verification

| Check | Command | Result |
|---|---|---|
| Unit tests | `pytest vla/nemotron_vla/tests -q` (with the venv of section 5) | 22 passed |
| Hub copy | `hub export`, then the actions of `.pt` and folder on fixed inputs | identical (max difference 0.0); download SHA-256 equal |
| Full pipeline | `tools/submit.sh slurms/nemotron_vla.sh` | job 26179729, COMPLETED, 57 min 25 s |
| Follow-up: centered variant, RADIO check, report | `STAGES="features train eval report"` | job 26182898, COMPLETED, 13 min 34 s |
| Training repeats bit for bit | `train.py --repeat 2` | 4 of 4 models identical |
| Demonstrations repeat | `repeat.py` | 8 of 8 MetaWorld, 2 of 2 SO-101 equal |
| Upstream MetaWorld numbers | cells 11, 27 and 28 | same expert counts, 10/10 and 7/8 as upstream |
| Same physics on three CPU types | section 11.2 | one digest with the two settings |

## 14. What is from upstream and what is ours

| Part | Source |
|---|---|
| `NemotronVLA`, `DiffusionPolicyHead`, `CrossAttentionFusion`, `StateEncoder` | Upstream `models.py` at `2221539`, read with `git show`, unchanged |
| MetaWorld collection: tasks, instructions, seed 42, 30 episodes, 150 steps, `corner2`, flip | Upstream `collect_multitask.py` and notebook cell 11, written again |
| Training loop and its settings | Upstream `utils.py` and notebook cell 22, written again with seeds |
| Success rule: success at any step in 150 steps | Upstream `utils.py`, lines 283 to 290, and notebook cell 28 |
| Evaluation on held-out start states, with Wilson intervals | Ours |
| One RADIO normalization, float32 RADIO, bfloat16 native Nemotron | Ours (section 6) |
| Pins, hashes, offline job, repeat checks, CPU settings | Ours |
| The SO-101 task: fixed goals, words for the goal, the PPO expert, server and client | Ours, on MuJoCo Playground `SO101PickCube` |

Deviations from upstream that change numbers:

| Deviation | Why |
|---|---|
| RADIO input normalized one time, not two | RADIO's forward normalizes itself (section 6.1) |
| Frames stored at 224 x 224 uint8 after resize and crop | 15,696 frames take 2.4 GB, not 10.8 GB. Training and evaluation see the same pixels |
| RADIO float32, Nemotron bfloat16 | Nemotron's `config.json` says bfloat16; float32 RADIO removes one source of rounding |
| Evaluation of all 8 tasks on 20 new start states | Upstream evaluates start states of its training data |

## 15. Licenses

| Material | License | In git |
|---|---|---|
| Our code in `vla/nemotron_vla/` | Apache-2.0 (this repository) | Yes |
| keivalya/nemotron-vla | MIT, Copyright (c) 2026 Keivalya Pandya | Submodule pointer only |
| NVlabs/RADIO code, nvidia/RADIO weights | NVIDIA Source Code License for RADIO: "non-commercially", that is "for research or evaluation purposes only" (LICENSE, lines 49 to 51) | No. `fetch.py` downloads them |
| nvidia/NVIDIA-Nemotron-Nano-9B-v2 | NVIDIA Open Model License (model card) | No. `fetch.py` downloads it |
| MuJoCo Playground, MuJoCo Menagerie `robotstudio_so101` | Apache-2.0 (both LICENSE files) | Submodule pointers only |
| Checkpoints and features of this lesson | They use RADIO features: research or evaluation only | No |

The Nemotron-VLA item of `NOTICE` holds the same facts.

## 16. Sources

| Source | Used for |
|---|---|
| [keivalya/nemotron-vla](https://github.com/keivalya/nemotron-vla/tree/2221539def699eb58134359aa0ecb7f653af7cce), `models.py`, `utils.py`, `collect_multitask.py`, `nemotron_vla.ipynb` | Model, training, collection, upstream numbers (cells 11, 21, 22, 27, 28) |
| [NVlabs/RADIO](https://github.com/NVlabs/RADIO/tree/4ffaf15d0ff48197c194e306772bdb5fb92db230), `radio/radio_model.py` | The forward applies `input_conditioner` (line 196) |
| [nvidia/NVIDIA-Nemotron-Nano-9B-v2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/tree/6533e8de2c68e4536bf7c411d7a3ce5734111476), `config.json` | Width 4480, 56 layers, layer pattern, bfloat16 |
| J. Ho, A. Jain, P. Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS 2020, [arXiv 2006.11239](https://arxiv.org/abs/2006.11239) | Forward process, posterior (eq. 6, 7), T = 1000 |
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground/tree/997cf26d0d3399417cd450a2c7af87ab7fea64f4) | `SO101PickCube`, the PPO training script `rl/rsl_rl/train.py` |
| [MetaWorld](https://github.com/Farama-Foundation/Metaworld) 3.1.2 | Tasks, scripted policies `ENV_POLICY_MAP` |
| E. B. Wilson, "Probable Inference, the Law of Succession, and Statistical Inference", JASA 22 (1927) | The 95 % interval |
| oneMKL "Conditional Numerical Reproducibility"; PyTorch `ATEN_CPU_CAPABILITY` | The CPU settings of section 11 |
