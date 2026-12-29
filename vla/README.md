# Vision-language-action lessons (`vla/`)

This folder holds lessons on vision-language-action (VLA) models. Each lesson has its own README with tests and measured numbers.

- [`urdf2vla/`](urdf2vla/README.md): from the URDF of a robot arm to a fine-tuned NVIDIA GR00T N1.7, with upstream
  [urdf2vla](https://github.com/momoiorg-repository/urdf2vla). Level A runs on a CPU. Level B needs Isaac Sim (Isaac Lab Arena) and an RTX GPU,
  and level C fine-tunes GR00T on H200 GPUs. See [Section 1](#1-urdf2vla-from-a-urdf-to-a-fine-tuned-gr00t-n17).
- [`integrations/openpi/`](../integrations/openpi/README.md): the openpi model itself, opened up step by step: tokens, mask, denoising steps, cache, data path, LoRA probe.
- [`lingbot_vla/`](lingbot_vla/README.md): LingBot-VLA opened up. One call of the 4.2-billion-weight RoboTwin checkpoint in its steps. Experiments with steps, cameras, prompt and state. A small model with the same parts runs live in a marimo notebook.
- [`nemotron_vla/`](nemotron_vla/README.md): Nemotron-VLA end to end on one GPU. The lesson looks at the RADIO and Nemotron features and repeats the upstream MetaWorld result. Then it trains the SO-101 arm in MuJoCo with a PPO expert, demonstrations and a VLA server. Measured: why the VLA ignores left and right, and the fix (40/40).
- [`gr00t_n1/`](gr00t_n1/README.md): GR00T N1 2B read from its code, measured open loop and post-trained on CanSort with 4 seeds. Our Euler sampler gives the actions of the upstream head. The held-out MSE falls from 0.830 to 0.0036; the hold policy has 0.087.
- [`flux3_action/`](flux3_action/README.md): FLUX 3 Action, a 7B world action model, on recorded DROID windows and in a MuJoCo Franka task. Measured: error, latency and memory of four packages. A pilot run does a service loop: collect, fine-tune a LoRA, serve, evaluate.
- [`flow_rl_steering/`](flow_rl_steering/README.md): RL post-training of a frozen flow policy in MuJoCo: a bounded residual against noise steering (DSRL). 288 runs with 16 seeds for each cell, an oracle and a support probe.
- `apple_pick_place/`: a Unitree G1 puts an apple on a plate, after a demo of NVIDIA. We rebuild the task in MuJoCo, play back what a human did, and break one part at a time. Then GR00T N1.7 looks and plans. With live pictures it wins 133 of 320, with a frozen picture 8 of 320. With a look after 4 steps instead of 16 it never closes in time: 0 of 320.
- GR00T 2 (NVIDIA, 2026-11). Its weights are not public.
  Three of its algorithms run as tested code in [`vla_lab/gr00t2_methods.py`](vla_lab/gr00t2_methods.py).
  They are Bradley-Terry Elo for A/B policy comparison, GRPO advantages with memory, and visual-steering marks.
  Test: `third_party/mujoco_playground/.venv/bin/python -m pytest -q vla/tests/test_gr00t2_methods.py` (12 passed).
- "State of VLA Research at ICLR 2026" (M. Reuss, blog post, 2025) and openpi.
  Four claims of the post run as tested lessons: benchmark error bars, action-chunk tokenizers, discrete diffusion decoding, openpi inference.
  Lesson D also runs `pi05_droid` on real DROID frames (open-loop prediction with controls).
  See [Section 3](#3-iclr-2026-vla-lessons-vla_lab--tools).
- CompVLA (Seoul National University and Microsoft Research Asia, CoRL 2026).
  Each action also holds a stiffness and a virtual displacement. Its weights and its controller are not public.
  The label rule and the control law run as tested code in [`vla_lab/compvla_methods.py`](vla_lab/compvla_methods.py).
  See [Section 4](#4-compvla-lesson-stiffness-as-an-action).

| Related folder | Content |
|---|---|
| [`isaac-sim/`](../isaac-sim) | The Isaac Sim 6.2 image |
| [`imitation_learning/`](../imitation_learning) | ACT, LeRobot datasets |
| [`integrations/robodojo/`](../integrations/robodojo) | Policy server and simulator client |

---

## 1. urdf2vla: from a URDF to a fine-tuned GR00T N1.7

The lesson [`urdf2vla/README.md`](urdf2vla/README.md) follows the upstream pipeline in ten stages.
The first five are the URDF, the questions about it, the reach check, the change to USD, and scripted demonstrations.
The other five are data checks, the GR00T format, the GR00T N1.7 model, the fine-tuning, and the closed-loop evaluation.
Each stage has a command that you can run and change, and tests (`pytest vla/urdf2vla/tests`).
The notebook [`from_urdf_to_gr00t.ipynb`](urdf2vla/colab/from_urdf_to_gr00t.ipynb) shows the main ideas in Google Colab, on a free CPU runtime.
Upstream runs in Docker; this lesson runs the same software as a Singularity image and as uv environments on Slurm.

## 2. Concept tutorials (`tutorials/`, NumPy on a CPU)

The six scripts teach the ideas of urdf2vla with a small NumPy tabletop simulator and small PyTorch models.
Measured on 2026-12-09 on a CPU (`CUDA_VISIBLE_DEVICES` empty): each `--test` prints `PASS`.

```bash
PY=third_party/mujoco_playground/.venv/bin/python
"$PY" vla/tutorials/01_urdf_anatomy_and_reach.py --test       # 01 to 06 in the same way
```

| # | Script | Idea | Measured (2026-12-09, CPU) |
|---|---|---|---|
| 01 | [`01_urdf_anatomy_and_reach.py`](tutorials/01_urdf_anatomy_and_reach.py) | URDF tree, mimic joints, DROID cameras, reach check and the table shift | PASS, 15 s |
| 02 | [`02_control_ik_splines_and_checks.py`](tutorials/02_control_ik_splines_and_checks.py) | DLS IK, quintic splines, PID, and two grasp checks with a hand-written rule for the solver iterations | PASS, 2 s |
| 03 | [`03_scripted_collection_and_gates.py`](tutorials/03_scripted_collection_and_gates.py) | scripted expert, HDF5 format 2, three recording gates | PASS, 88 s |
| 04 | [`04_groot_dataset_and_tail_padding.py`](tutorials/04_groot_dataset_and_tail_padding.py) | LeRobot v2.1, modality file, DROID `eef_9d`, `hold_tail` | PASS, 7 s. DROID without padding: 40 of 40 episodes cannot learn the release; with `hold_tail`: 0 of 40 |
| 05 | [`05_train_vla_flow_matching_vs_act.py`](tutorials/05_train_vla_flow_matching_vs_act.py) | a small flow-matching VLA and ACT, offline `release_check` | PASS, 464 s |
| 06 | [`06_closed_loop_vla_eval_and_bridge.py`](tutorials/06_closed_loop_vla_eval_and_bridge.py) | policy server, replay of a recorded episode, execution horizon, failure names | PASS, 65 s. Flow matching 4/8 (execution horizon 4 or 8, with or without ensembling), ACT 8/8. The interval of the difference is 6.8 to 78.5 points (`difference_interval(8, 8, 4, 8)`, [Lesson A](#3-iclr-2026-vla-lessons-vla_lab--tools)) |

---

## 3. ICLR 2026 VLA lessons (`vla_lab/` + `tools/`)

Source: the blog post "State of VLA Research at ICLR 2026" (M. Reuss) and the one repository that it links, openpi.
Each lesson tests **one claim of the post** with code, tests and a measured number.
All numbers are ours, measured on 2026-11-28 on A100 nodes. First run: Slurm jobs 26014806 and 26014788.
Second run: jobs 26015965 and 26015966 (lesson C, 20,000 steps), 26016177 (real DROID frames), 26016179 (openpi tests with FFmpeg).
The JSON files are in [`figures/iclr26/`](figures/iclr26/).
GPU: Ampere, Ada or Hopper. Lesson D needs 17.7 GB of GPU memory for both openpi checkpoints and 23.3 GB of disk for them.
Jobs: `slurms/vla_iclr26_lessons.sh` and `slurms/vla_openpi_check.sh`. The lessons script tests each pixi and takes one that can read `pixi.lock` version 7 (pixi 0.56.0 cannot).

| Lesson | Code | Concepts | Claim of the post | Measured result |
|---|---|---|---|---|
| **A** | [`vla_lab/benchmark_stats.py`](vla_lab/benchmark_stats.py), [`tools/iclr26_benchmark_ci.py`](tools/iclr26_benchmark_ci.py) | Wilson interval of a success rate, interval of a difference, exact power, trials needed, CALVIN chain length | 99 % vs 98 % on LIBERO does not help | `495/500` vs `490/500` is **not distinguishable**. A 1-point gap near 99 % needs 2,319 trials per policy for 80 % power. 22 tests. |
| **B** | [`vla_lab/action_chunk_tokenizers.py`](vla_lab/action_chunk_tokenizers.py), [`tools/iclr26_action_tokenizers.py`](tools/iclr26_action_tokenizers.py) | 256 bins vs FAST-style DCT + byte-pair merge vs BEAST-style B-spline; the official FAST+ tokenizer on the same chunks | New tokenizers write an action chunk in few tokens | 1 s of UTokyo xArm motion: 70 tokens → 15.8 at error 0.0165 (range 2). Official FAST+: 17.6 tokens, the same error. 30 tests. |
| **C** | [`vla_lab/discrete_diffusion.py`](vla_lab/discrete_diffusion.py), [`tools/iclr26_discrete_diffusion.py`](tools/iclr26_discrete_diffusion.py) | Autoregressive vs masked discrete diffusion decoding; forward passes per chunk; two order rules | A few parallel passes replace one pass per token | Toy task, 32 tokens: random order reaches 98.1 % valid chunks in 12 passes (AR: 98.2 % in 32). "Surest first" needs 24. One pass: 0 %. 13 tests. Longer training does not help "surest first". After 20,000 steps it still has 34 to 39 % valid chunks from 6 to 16 passes. |
| **D** | [`tools/iclr26_openpi_check.py`](tools/iclr26_openpi_check.py), [`tools/openpi_fetch_checkpoint.py`](tools/openpi_fetch_checkpoint.py), [`tools/openpi_fetch_ffmpeg.py`](tools/openpi_fetch_ffmpeg.py) | openpi in a uv environment outside the repository; π0.5 flow matching vs π0-FAST token decoding. FFmpeg 7 libraries for `torchcodec` without root rights | The training code of the top RoboArena policies is public | `pi05_droid`: 82.7 ms per call. `pi0_fast_droid`: 237.4 ms. openpi tests: 58 passed with FFmpeg (57 passed, 1 failed without). The short training test of openpi is not stable here. Of 17 runs, 3 passed, 10 aborted and 4 stalled, with and without FFmpeg. |
| **D, part 2** | [`vla_lab/open_loop_eval.py`](vla_lab/open_loop_eval.py), [`tools/openpi_real_frames.py`](tools/openpi_real_frames.py) | Open-loop action prediction on real robot frames; controls (random-noise images, wrong instruction); trivial baselines; bootstrap interval over episodes | (the same claim: what does the public checkpoint predict on real data?) | `pi05_droid` on 40 DROID episodes, 320 frames: joint velocity error 0.119 (95 % interval 0.108 to 0.131). Random-noise images: 0.230. Wrong instruction: 0.165. Zero action: 0.160. Repeat the last recorded action: 0.131. This is an error, **not a success rate**, and the policy probably saw these episodes in training. 26 tests. |
| **E** | [`tools/libero_eval_client.py`](tools/libero_eval_client.py), [`tools/libero_eval_report.py`](tools/libero_eval_report.py), [`libero_eval/README.md`](libero_eval/README.md) | A real benchmark run: policy server, LIBERO client, Wilson interval against the published rate, repeat with a second seed | A success rate near the ceiling needs error bars | `pi05_libero` on LIBERO: 1,933/2,000 = 96.65 % (95.8 % to 97.4 %). Published: 96.85 %. **Not distinguishable.** Seed 8: 1,932/2,000. 37 tests. |

```bash
# Run from the repository root.
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}

# 1. Tests of lessons A-C on the login node (CPU): 71 passed, 2 skipped (the 2 need `transformers`)
pixi run --frozen python -m pytest -q -p no:cacheprovider \
    vla/tests/test_benchmark_stats.py vla/tests/test_action_chunk_tokenizers.py \
    vla/tests/test_discrete_diffusion.py vla/tests/test_rt_action_tokens.py

# 2. The same tokenizer tests against the official FAST code (openpi environment): 30 passed
"$IMV_DATA/openpi/venv/bin/python" -m pytest -q -p no:cacheprovider \
    vla/tests/test_action_chunk_tokenizers.py

# 3. Tests of lesson D, part 2 (open-loop tables, fetch tools): 22 passed, 4 skipped in pixi; 26 passed in the openpi environment
pixi run --frozen python -m pytest -q -p no:cacheprovider vla/tests/test_open_loop_eval.py vla/tests/test_openpi_real_frames.py
"$IMV_DATA/openpi/venv/bin/python" -m pytest -q -p no:cacheprovider \
    vla/tests/test_open_loop_eval.py vla/tests/test_openpi_real_frames.py

# 4. Lessons A, B, C on one GPU node (11 min). One lesson only: --export=ALL,LESSONS=C
sbatch slurms/vla_iclr26_lessons.sh
#    Lesson C with longer training (6 min): the answer to "does the plateau of 'surest first' stay?"
sbatch --export=ALL,LESSONS=C,STEPS=20000,SEEDS=1,TAG=tune20k slurms/vla_iclr26_lessons.sh

# 5. Lesson D: FFmpeg setup + openpi tests + speed check + real DROID frames. The script header has the install commands.
sbatch slurms/vla_openpi_check.sh
#    Real DROID frames only (3 min):
sbatch --export=ALL,RUN_TESTS=0,RUN_CHECK=0 slurms/vla_openpi_check.sh
```

![Lesson A: error bars of success rates](figures/iclr26/lesson_a_benchmark_ci.png)

![Lesson B: tokens against reconstruction error](figures/iclr26/lesson_b_action_tokenizers.png)

![Lesson C: valid chunks against forward passes](figures/iclr26/lesson_c_discrete_diffusion.png)

![Lesson D, part 2: open-loop error of pi05_droid on real DROID frames, with controls](figures/iclr26/lesson_d_real_frames.png)

Notes on these results:

- Lesson A gives the error bar of tutorial 06. ACT has 8 of 8 successes and flow matching 4 of 8. The 95 % interval of the difference is 6.8 to 78.5 points. Zero is outside the interval, so ACT is better in this test. With eight trials per policy, the size of the difference stays open.
- Lesson B found an error source in the UTokyo xArm data. Action dimension 3 is a roll angle near ±π. The stored value jumps between -π and π in 80 of 102 episodes. Wrap the angle before you tokenize it: the B-spline roll error falls from 0.1095 rad to 0.0026 rad.
- In lesson D, part 2, each control makes the error larger, so the policy uses the images and the instruction. Over 15 steps it is a little better than "repeat the last recorded action" (0.119 against 0.131). On steps 1 to 8 that baseline is better (0.086 against 0.114). The baseline reads the last action of the operator, and the policy never sees it. Two samples of the policy are 0.096 apart.
- An open-loop error is not a success rate: the robot does not move, so no error builds up. For a closed-loop success rate, see the LIBERO run of `pi05_libero` in [`libero_eval/README.md`](libero_eval/README.md).

### Lesson E: pi0.5 on LIBERO

Lesson E is the first real benchmark run of this folder: `pi05_libero` on 2,000 LIBERO trials. Full text: [`libero_eval/README.md`](libero_eval/README.md).
Seed 7: 1,933 successes, 96.65 % (95.8 % to 97.4 %). The published 96.85 % is not distinguishable. Seed 8: 1,932 successes.
A run of 1,000 LoRA steps of pi0 on the LIBERO data checks the training path (Slurm 26018133).

```bash
# Run from the repository root.
sbatch --array=0-3 slurms/vla_libero_eval.sh
pixi run --frozen python vla/tools/libero_eval_report.py --repeat vla/libero_eval/episodes_seed8
```

---

## 4. CompVLA lesson: stiffness as an action

Source: "CompVLA: A Variable Compliance Vision-Language-Action Model for Contact-rich Manipulation" (Kim et al., CoRL 2026).
Paper: `research/compvla_2609.23614.pdf`. Official code: [`third_party/CompVLA`](https://github.com/compvla/CompVLA/tree/8393e22e01ee90cd884c8198a4151c9166aca34e) (Apache-2.0).

A position-only action says where the tool goes. It does not say how hard the tool presses.
CompVLA adds a stiffness and a virtual displacement to each action, and a spring-damper controller executes them.
The trained weights and the controller are not public (checked 2026-11-30). This lesson tests the parts that need no weights.
The training of the official model on the released data is in [`integrations/compvla/`](../integrations/compvla/README.md).
All numbers are ours, measured on 2026-11-30 on a CPU. The JSON files are in [`figures/compvla/`](figures/compvla/).

| Check | Code | Claim of the paper | Measured result |
|---|---|---|---|
| **Labels** | [`vla_lab/compvla_methods.py`](vla_lab/compvla_methods.py), [`tools/compvla_lesson.py`](tools/compvla_lesson.py) `labels` | A rule turns the force of a demonstration into stiffness and displacement labels (App. B.2) | Our rule equals the official code on 400 released demonstrations: 100,492 frames, largest difference 0.0. Frames with an active force label: Erase 42.2 %, Pivot 18.1 %. Cup Dispense 68.2 %, Pick and Place 2.2 %. |
| **Control law** | [`vla_lab/compvla_methods.py`](vla_lab/compvla_methods.py), [`tools/compvla_lesson.py`](tools/compvla_lesson.py) `press` | Stiffness and displacement must act together (Table 2) | A 1 kg point mass on a wall, operator force 15 N. Stiff spring to the surface: 0.00 N. Both labels: 14.94 N. Fixed stiffness with the learned displacement: 37.13 N. |
| **Error bars** | [`vla_lab/benchmark_stats.py`](vla_lab/benchmark_stats.py), [`tools/compvla_lesson.py`](tools/compvla_lesson.py) `table` | 67.1 % average success against 54.4 % for the best baseline (Table 1) | Pivot: 44 of 60 against 27 of 60, **distinguishable** (10.8 to 43.6 points). Cup Dispense: 21 of 60 against 30 of 60, **not distinguishable** (-31.4 to 2.6 points). Table 3: 7 of 10 against 4 of 10, not distinguishable. |

```bash
# Run the commands in the root folder of the repository.
# 1. Tests with NumPy only: 29 passed, 3 skipped (the 3 need the official code and pandas)
pixi run --frozen python -m pytest -q -p no:cacheprovider vla/tests/test_compvla_methods.py

# 2. The same tests against the official code in third_party/CompVLA: 32 passed
pixi run --frozen -e pora python -m pytest -q -p no:cacheprovider vla/tests/test_compvla_methods.py

# 3. Error bars of the paper tables and the point mass on a wall (CPU, 20 s)
pixi run --frozen python vla/tools/compvla_lesson.py table press

# 4. The label rule on the released demonstrations (CPU, 3 min).
#    First unzip the four files of the data set into $IMV_DATA/compvla/raw_data/ (link: third_party/CompVLA/README.md).
pixi run --frozen -e pora python vla/tools/compvla_lesson.py labels
```

![CompVLA lesson: steady force of a point mass on a wall for four controllers](figures/compvla/press.png)

![CompVLA lesson: force, stiffness label and displacement label of one released demonstration](figures/compvla/labels.png)

How to read the first figure: a demonstration records the tool on the surface. A stiff spring to that pose is slack: 0.00 N.
The virtual displacement moves the target 75 mm into the wall. The soft spring of 200 N/m then gives 14.94 N.
The same displacement with a stiff spring of 500 N/m gives 37.13 N: 2.5 times too much.
The point mass has no joints and no rotation, so the test shows only the control law.

---

## 5. SketchVLM: a sketch between language and action

[`sketchvlm.md`](sketchvlm.md) reads SketchVLM (arXiv 2604.22875) for VLA work. A VLM writes strokes on a grid over the image. A person can check the drawing before the robot moves.
The tested example in [`sketch_lab/`](sketch_lab/sketch.py) turns a sketch into waypoints and then into action chunks.

```bash
pixi run --frozen -e pora python -m pytest -q vla/sketch_lab   # 21 passed, 1 skipped
```

