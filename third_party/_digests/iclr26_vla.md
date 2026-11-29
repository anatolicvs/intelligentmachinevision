# State of VLA Research at ICLR 2026 (blog post by M. Reuss) and openpi

## Overview

Plain words: a vision-language-action model (VLA) is a robot policy.
Its base is a model that learned from web images and text.
The post is one researcher's map of the VLA papers that authors sent to ICLR 2026.
It sorts the papers into 9 trends. It tells you how to read their benchmark numbers.
It also says that simulation scores hide a gap between open models and closed models.

Analogy: a guide to a trade fair. It names the halls that are worth a visit.
It also names the price tags that you must not trust.
This digest reads the guide. Then it goes into four halls and measures.

| Item | Value | Source |
|---|---|---|
| Post | M. Reuss, "State of VLA Research at ICLR 2026", blog post, October 2025: <https://mbreuss.github.io/blog_post_iclr_26_vla.html> | post, "Cite this post" |
| Local copy | `third_party/_web/iclr26_vla/post.md` (5,976 words) and `post.html`. The text belongs to the author. The copy is not in git. | `wc -w` |
| Code that the post links | One repository: <https://github.com/Physical-Intelligence/openpi> | post, Gap |
| openpi clone | [`third_party/openpi`](../openpi): a real directory, registered as a git submodule. Commit `215abfb`, Apache-2.0. | `git rev-parse HEAD`, `LICENSE`, `.gitmodules` |
| Back-link | `/data/dust/group/it/crystalsfirst/aytac/openpi/repo` is a link to `third_party/openpi`. The Slurm script reads the code through it. | `ls -ld` |
| Papers and sources that the post names | 58: 26 ICLR 2026 submissions and 32 other sources. 48 have public code. 10 have none. | [Papers and code](#papers-and-code) |
| Ours | 5 lessons in [`vla/`](../../vla/README.md): code, tests, figures and 5 Slurm scripts | [How this repository uses it](#how-this-repository-uses-it) |
| Tests | Lessons A to C: 71 passed and 2 skipped in the pixi environment, 30 passed in the openpi environment. Real frames: 26 passed in the openpi environment. openpi's own tests: 58 passed with FFmpeg. Its short training test is not stable here. | [Verification](#verification) |
| Slurm jobs, first run | 26014806 (lessons A to C) and 26014788 (lesson D). Both COMPLETED on 2026-11-28. | `sacct` |
| Slurm jobs, second run | 26015965 and 26015966 (lesson C, 20,000 steps), 26016177 (real DROID frames), 26016179 (openpi tests with FFmpeg). All on 2026-11-28. | `sacct` |

The post asks for this citation:

```bibtex
@misc{reuss2025state-vla-iclr26,
  title        = {State of VLA Research at ICLR 2026},
  author       = {Reuss, Moritz},
  year         = {2025},
  month        = {October},
  howpublished = {\url{https://mbreuss.github.io/blog_post_iclr_26_vla.html}},
  note         = {Blog post},
}
```

## Terms

| Term | Meaning |
|---|---|
| VLA | A policy whose backbone learned from internet-scale vision-language data first. This is the post's own definition (Definition). |
| Multimodal policy | The post's name for a policy with image and text input but without that joint pretraining. |
| LBM | Large behavior model: a policy trained on large multitask robot data. A VLM backbone is not necessary (Definition). |
| Action chunk | The next H actions as one block: H steps times D dimensions. |
| Action tokenizer | A rule that turns an action chunk into integers and back. |
| DCT | Discrete cosine transform: it writes a curve as a sum of cosine waves. |
| BPE | Byte-pair encoding: it replaces the most frequent pair of symbols by one new symbol, again and again. |
| B-spline | A smooth curve that a few control points define. |
| AR | Autoregressive decoding: one token for each forward pass, from left to right. |
| Masked discrete diffusion | Decoding that starts from `[MASK]` tokens only and fixes some tokens in each pass. |
| Forward pass | One run of the network. The papers call the count per chunk "number of function evaluations" (NFE). |
| ECoT | Embodied chain-of-thought: the policy writes a plan, a sub-task or boxes before the action (Trend 2). |
| LIBERO, CALVIN, SIMPLER | The three simulation benchmarks that most papers in the post use (Guide). |
| Wilson interval | A confidence interval for a success rate. It stays between 0 and 100 % (Wilson 1927). |
| Power | The chance that a test finds a gap that truly exists. |
| Open-loop prediction | The policy sees one recorded frame and predicts the next actions. The robot does not move. |
| Bootstrap interval | A confidence interval from many resamples of the measured episodes (Efron and Tibshirani 1993). |

## Core Architecture

```mermaid
flowchart LR
  POST["Blog post<br/>State of VLA Research<br/>at ICLR 2026"]
  POST --> G["Guide<br/>how to read benchmark numbers"]
  POST --> T3["Trend 3<br/>new action tokenizers"]
  POST --> T1["Trend 1<br/>discrete diffusion VLAs"]
  POST --> GAP["Gap<br/>links openpi"]
  POST --> PAP["58 papers and sources"]
  G --> A["Lesson A<br/>error bars of success rates<br/>NumPy, CPU"]
  T3 --> B["Lesson B<br/>3 tokenizers on real xArm data<br/>plus the official FAST+"]
  T1 --> C["Lesson C<br/>masked diffusion against<br/>autoregressive decoding, GPU"]
  GAP --> D["Lesson D<br/>openpi tests, speed and<br/>real DROID frames on an A100"]
  PAP --> TAB["Paper table<br/>code and license of each row"]
  D -. "FAST+ tokenizer copy" .-> B
```

This digest uses short tags for the sections of the post:

| Tag | Section title in the post |
|---|---|
| Definition | "What is a Vision-Language-Action Model?" |
| Growth | "The Explosive Growth of VLA Research" |
| Guide | "Practitioner's Guide to Understanding Benchmark Results in VLA Research" |
| Trend 1 to Trend 9 | The nine parts of "ICLR 2026 VLA Research Trends" |
| Gap | "The Hidden Gap Between Frontier and Research VLAs" |
| Summary | "Summary and Outlook" |

## What the post claims

Each row is a statement of the post in our words. "Not checked" means that we did not test it.

| # | Claim of the post (paraphrased) | Section | Status here |
|---:|---|---|---|
| 1 | The field has no agreed definition of a VLA. A survey defines it by input and output only. | Definition | Not checked |
| 2 | The author's test: a VLA needs a backbone with internet-scale vision-language pretraining. | Definition | A definition, not a testable claim |
| 3 | A separate text encoder plus a separate vision encoder is not joint pretraining. Such a model is a multimodal policy. | Definition | A definition |
| 4 | An LBM is a policy trained on large multitask robot data. A VLA with such data is an LBM too. | Definition | A definition |
| 5 | Most current VLAs still fail at zero-shot generalization and at complex tasks. | Definition | Not checked |
| 6 | OpenReview keyword "Vision-Language-Action": 1 submission at ICLR 2024, 9 at ICLR 2025, 164 at ICLR 2026. | Growth | Not checked. We did not repeat the search. |
| 7 | About 90 % of the papers in the post test on LIBERO, SIMPLER or CALVIN. | Guide | Not checked |
| 8 | Current models solve LIBERO. A result of 99 % against 98 % does not help. | Guide | Tested with statistics: lesson A |
| 9 | LIBERO rule of thumb: above 95 % for Spatial, Goal and Object. 90 to 95 % for Long and 90. | Guide | Stored as data in `POST_RULES`. We did not check the numbers. |
| 10 | LIBERO needs no VLA. A tuned Diffusion Policy reaches these scores. | Guide | Not checked |
| 11 | LIBERO is a lifelong-learning benchmark by design. Almost all papers train on the full dataset. | Guide | Not checked |
| 12 | CALVIN is almost saturated. ABC: above 4 is standard, above 4.5 is the top range. D: 3.75 and 4. ABCD: above 4.5. | Guide | Stored in `POST_RULES`. Lesson A adds an error bar. |
| 13 | SIMPLER is hard to compare across papers: 40 to 99 % on Bridge. Google Robot: about 70 to 80 %. | Guide | Not checked |
| 14 | On RLBench, VLAs are far behind 3D methods such as 3D Diffuser Actor. | Guide | Not checked |
| 15 | Real-robot results count more than simulation. Models with 7B+ parameters overfit the benchmarks. | Guide | Opinion. Lesson A shows the price: few trials, wide error bars. |
| 16 | Discrete diffusion decodes action tokens in parallel. It needs a few forward passes, not one per token. | Trend 1 | Tested on a toy task: lesson C |
| 17 | It also removes the speed limit of ECoT: reasoning and actions come out together. | Trend 1 | Not checked |
| 18 | Reasoning steps (sub-tasks, boxes, 2D paths) improve generalization. They make the policy easier to debug. | Trend 2 | Not checked |
| 19 | ECoT is slow. Its training labels come from the same few datasets (BRIDGE, LIBERO). | Trend 2 | Not checked |
| 20 | Binning gives coarse actions or long sequences. FAST showed that tokens can replace a diffusion or flow expert. | Trend 3 | Token count and error tested: lesson B. Policy quality not tested. |
| 21 | New tokenizers mix residual vector quantization, B-splines and DCT losses. They claim more compression than FAST. | Trend 3 | Not checked. FASTer and OmniSAT have no public code. |
| 22 | Efficiency work has two groups: smaller models for training, and quantization or distillation for inference. | Trend 4 | Not checked |
| 23 | Real-world success of 70 to 80 % must reach 99 %. RL fine-tuning has no standard method yet. | Trend 5 | Not checked |
| 24 | Video models give useful priors. They are slow at inference and costly to fine-tune. | Trend 6 | Not checked |
| 25 | New benchmarks, real-to-sim pipelines and world-model evaluators exist. The author does not trust them as replacements yet. | Trend 7 | Not checked |
| 26 | Most VLAs avoid pretraining on mixed action spaces, because positive transfer is rare. | Trend 8 | Not checked |
| 27 | Long input histories hurt VLAs. Memory modules that compress the past look better. | Trend 9 | Not checked |
| 28 | The score of a VLM on VLM benchmarks does not predict its quality as a VLA backbone (VLM4VLA). | Trend 9 | Not checked |
| 29 | Open VLAs beat pi0.5 baselines in simulation. Closed models are far ahead in zero-shot open-world tasks. | Gap | Not checked |
| 30 | Reasons for the gap: saturated benchmarks, little good data, narrow evaluation, small labs, review incentives. | Gap | Opinion |
| 31 | The training code of the top RoboArena policies is public in openpi. | Gap | Partly checked: lesson D ran the openpi tests, the speed check and open-loop prediction on real frames. Training not run. |
| 32 | Two neglected problems: data quality and in-context learning. | Summary | Opinion |

Findings in the source (ours, from the local copy):

| Finding | Where |
|---|---|
| The link of XR-1 has the OpenReview id of Cosmos Policy (`wPEIStHxYH`). | Trend 6 and Trend 8 |
| The text projects "2,100+" submissions for ICLR 2027. The chart beside it says "1000+?". | Growth |
| The link text "VQ-VAE" opens arXiv 2403.03181. That paper is VQ-BeT. | Trend 3 |
| The post is from October 2025 and describes submissions. The decisions came later: see the column "ICLR 2026" in Table 1. | "Cite this post" |

## Papers and code

Plain words: the post names 58 papers, benchmarks and datasets. For each one we looked for public code and read its license.

| Group | Rows | With public code | No code found | Not checked |
|---|---:|---:|---:|---:|
| ICLR 2026 submissions that the post highlights (Table 1) | 26 | 19 | 7 | 0 |
| Other papers, benchmarks and datasets that the post names (Table 2) | 32 | 29 | 3 | 0 |
| Total | 58 | 48 | 10 | 0 |

| License of the code | Rows |
|---|---:|
| MIT | 19 |
| Apache-2.0 | 16 |
| MIT or Apache-2.0 | 1 |
| Custom license text | 4 |
| No license file | 8 |

The 48 rows point to 46 repositories: FAST, pi0 and pi0.5 share openpi.
18 of the 26 submissions are posters in the ICLR 2026 list. 15 of these 18 have public code.

| Check | Method | Result | Record in `third_party/_web/iclr26_vla/` |
|---|---|---|---|
| Paper, code and license of each row | Web search by two agents in an earlier run on 2026-11-28 | 58 rows | `papers/out_iclr26.json`, `papers/out_refs.json` |
| arXiv ids | One arXiv API request in this session. We compared each title with the name. | 57 of 57 ids give the right paper | `papers/recheck_arxiv.json` |
| Repository pages | HTTP GET in this session | 48 of 48 give status 200 | `papers/recheck_repos.json` |
| License files | We read the head of each license file in this session. | 40 files agree with the tables. 8 repositories have no license file. | `papers/recheck_repos.json` |
| ICLR 2026 decision | OpenReview id and title against a saved copy of the iclr.cc paper list (5,691 entries) | 18 posters, 8 not in the list | `papers/iclr2026_status.json` |
| Not checked again | That each repository is the official code of its paper. The 10 searches without a result. | - | - |

Read the tables with these rules:

- "No code found" means that the search found no repository on 2026-11-28. A repository can still exist.
- "Not in the list" means that the saved ICLR 2026 list does not have the paper. We did not look for the reason.
- A repository without a license file gives you no right to copy its code.
- We cloned one repository: openpi. We copied no code from any repository in the tables.
- The one-line summaries are ours. They come from the abstracts, not from a full reading.

### Table 1: the 26 ICLR 2026 submissions that the post highlights

| # | Name | Trend in the post | Paper | One line | ICLR 2026 | Public code | License of the code |
|---:|---|---|---|---|---|---|---|
| 1 | Discrete Diffusion VLA | 1 Discrete diffusion | [arXiv 2508.20072](https://arxiv.org/abs/2508.20072) | Masked discrete diffusion decodes binned action chunks inside an OpenVLA backbone. | not in the list | [Liang-ZX/DiscreteDiffusionVLA](https://github.com/Liang-ZX/DiscreteDiffusionVLA) (LIBERO part only) | custom, all rights reserved |
| 2 | dVLA | 1 Discrete diffusion | [arXiv 2509.25681](https://arxiv.org/abs/2509.25681) | One diffusion objective generates sub-goal images, reasoning text and actions together. | not in the list | no code found | - |
| 3 | DIVA | 1 Discrete diffusion | [OpenReview mNya9d1DA2](https://openreview.net/forum?id=mNya9d1DA2) | Discrete diffusion VLA for parallel action tokens. Abstract not read: no arXiv version found. | not in the list | no code found | - |
| 4 | Unified Diffusion VLA | 1 Discrete diffusion | [arXiv 2511.01718](https://arxiv.org/abs/2511.01718) | Denoises future-image tokens and action tokens in one discrete diffusion process. | poster | [OpenHelix-Team/Unified-Diffusion-VLA](https://github.com/OpenHelix-Team/Unified-Diffusion-VLA) | MIT |
| 5 | Actions as Language (VLM2VLA) | 2 Reasoning / ECoT | [arXiv 2509.22195](https://arxiv.org/abs/2509.22195) | Writes actions as text, so LoRA tuning turns a VLM into a VLA without forgetting. | poster | [irom-princeton/vlm2vla](https://github.com/irom-princeton/vlm2vla) | no license file |
| 6 | InstructVLA | 2 Reasoning / ECoT | [arXiv 2507.17520](https://arxiv.org/abs/2507.17520) | Two training stages keep the VLM reasoning and add a latent-action expert. | poster | [Sage-PhysicalAI/InstructVLA](https://github.com/Sage-PhysicalAI/InstructVLA) | no license file |
| 7 | Embodied-R1 | 2 Reasoning / ECoT | [arXiv 2508.13998](https://arxiv.org/abs/2508.13998) | A 3B VLM that points at objects, places, parts and traces as a plan. | poster | [pickxiguapi/Embodied-R1](https://github.com/pickxiguapi/Embodied-R1) | Apache-2.0 |
| 8 | Hybrid Training | 2 Reasoning / ECoT | [arXiv 2510.00600](https://arxiv.org/abs/2510.00600) | Trains with reasoning text, and can skip the text at test time for speed. | poster | no code found | - |
| 9 | FASTer | 3 Tokenizers | [arXiv 2512.04952](https://arxiv.org/abs/2512.04952) | Learned residual-VQ action tokenizer with frequency and time losses; block-wise decoding. | poster | no code found (the paper promises a release) | - |
| 10 | OmniSAT | 3 Tokenizers | [arXiv 2510.09667](https://arxiv.org/abs/2510.09667) | B-spline encoding plus residual VQ gives short action token sequences. | not in the list | no code found (project page has no link) | - |
| 11 | HyperVLA | 4 Efficient | [arXiv 2510.04898](https://arxiv.org/abs/2510.04898) | A hypernetwork writes a small task policy; only that policy runs at inference. | not in the list | [MasterXiong/Hyper-VLA](https://github.com/MasterXiong/Hyper-VLA) | MIT |
| 12 | AutoQVLA (QVLA) | 4 Efficient | [arXiv 2602.03782](https://arxiv.org/abs/2602.03782) | Per-channel bit widths for VLA quantization, set by the effect on the action. | poster | [AutoLab-SAI-SJTU/QVLA](https://github.com/AutoLab-SAI-SJTU/QVLA) | no license file |
| 13 | Self-improving VLA, residual RL (PLD) | 5 RL | [arXiv 2511.00091](https://arxiv.org/abs/2511.00091) | A small residual RL policy collects recovery data; the VLA learns from it. | poster | no code found (one unofficial copy exists) | - |
| 14 | Stage-aware RL (STARE-VLA) | 5 RL | [arXiv 2512.05107](https://arxiv.org/abs/2512.05107) | Splits a task into stages and gives one reward per stage. | not in the list | no code found (one empty repository exists) | - |
| 15 | Disentangled Robot Learning (DeFI) | 6 Video prediction | [arXiv 2604.16391](https://arxiv.org/abs/2604.16391) | Pretrains a forward model and an inverse model apart, then tunes them together. | poster | [LogosIntelligenceLab/DeFi](https://github.com/LogosIntelligenceLab/DeFi) (CALVIN part only) | Apache-2.0 |
| 16 | Unified VLA (UniVLA) | 6 Video prediction | [arXiv 2506.19850](https://arxiv.org/abs/2506.19850) | One autoregressive model over image, text and FAST action tokens. | poster | [baaivision/UniVLA](https://github.com/baaivision/UniVLA) | no license file |
| 17 | Cosmos Policy | 6 Video prediction | [arXiv 2601.16163](https://arxiv.org/abs/2601.16163) | Fine-tunes the Cosmos video model to output actions, future frames and values. | poster | [nvlabs/cosmos-policy](https://github.com/nvlabs/cosmos-policy) | Apache-2.0 |
| 18 | RobotArena ∞ | 7 Evaluation | [arXiv 2510.23571](https://arxiv.org/abs/2510.23571) | Turns real robot videos into simulated scenes and scores policies there. | poster | [offjangir/RobotArena](https://github.com/offjangir/RobotArena) | MIT |
| 19 | RoboCasa365 | 7 Evaluation | [arXiv 2603.04356](https://arxiv.org/abs/2603.04356) | Kitchen simulation with 365 tasks and more than 2,000 hours of teleoperation data. | poster | [robocasa/robocasa](https://github.com/robocasa/robocasa) | MIT |
| 20 | WorldGym | 7 Evaluation | [arXiv 2506.00613](https://arxiv.org/abs/2506.00613) | A video world model is the test environment; a VLM judges success. | poster | [world-model-eval/world-model-eval](https://github.com/world-model-eval/world-model-eval) | MIT |
| 21 | X-VLA | 8 Cross-action-space | [arXiv 2510.10274](https://arxiv.org/abs/2510.10274) | One learned soft prompt per data source absorbs the embodiment differences. | poster | [2toinf/X-VLA](https://github.com/2toinf/X-VLA) | Apache-2.0 |
| 22 | XR-1 | 8 Cross-action-space | [arXiv 2511.02776](https://arxiv.org/abs/2511.02776) | Shared discrete codes for visual change and robot motion link human and robot data. | not in the list | [Open-X-Humanoid/XR-1](https://github.com/Open-X-Humanoid/XR-1) | Apache-2.0 |
| 23 | HiMoE-VLA | 8 Cross-action-space | [arXiv 2512.05693](https://arxiv.org/abs/2512.05693) | Layered mixture-of-experts action module for mixed action spaces. | not in the list | [ZhiyingDu/HiMoE-VLA](https://github.com/ZhiyingDu/HiMoE-VLA) (no pre-training code yet) | MIT |
| 24 | HAMLET | 9 Other | [arXiv 2510.00695](https://arxiv.org/abs/2510.00695) | Adds moment tokens and a small memory module, so a VLA uses past frames. | poster | [myungkyuKoo/HAMLET-Isaac-GR00T](https://github.com/myungkyuKoo/HAMLET-Isaac-GR00T) | NVIDIA License, non-commercial |
| 25 | Compose Your Policies (GPC) | 9 Other | [arXiv 2510.01068](https://arxiv.org/abs/2510.01068) | Combines the scores of several diffusion or flow policies at test time. | poster | [SageCao1125/GPC](https://github.com/SageCao1125/GPC) | MIT |
| 26 | VLM4VLA | 9 Other | [arXiv 2601.03309](https://arxiv.org/abs/2601.03309) | Compares many VLM backbones; VLM benchmark scores predict control quality poorly. | poster | [CladernyJorn/VLM4VLA](https://github.com/CladernyJorn/VLM4VLA) (not linked by the paper; first author's account) | no license file |

### Table 2: the 32 other papers, benchmarks and datasets that the post names

| # | Name | Where the post names it | Paper | One line | Public code | License of the code |
|---:|---|---|---|---|---|---|
| 27 | VLA survey | Definition | [arXiv 2510.07077](https://arxiv.org/abs/2510.07077) | Survey of VLA models: architectures, data, platforms and benchmarks. | no code found (a survey) | - |
| 28 | Large Behavior Models (TRI) | Definition | [arXiv 2507.05331](https://arxiv.org/abs/2507.05331) | Careful evaluation of multitask diffusion policies in simulation and on hardware. | [ToyotaResearchInstitute/lbm_eval](https://github.com/ToyotaResearchInstitute/lbm_eval) (evaluation benchmark only) | MIT OR Apache-2.0 |
| 29 | LIBERO | Benchmarks | [arXiv 2306.03310](https://arxiv.org/abs/2306.03310) | Simulation benchmark for lifelong robot learning with four task suites. | [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | MIT |
| 30 | SIMPLER | Benchmarks | [arXiv 2405.05941](https://arxiv.org/abs/2405.05941) | Simulated copies of real setups that score real-robot policies. | [simpler-env/SimplerEnv](https://github.com/simpler-env/SimplerEnv) | MIT |
| 31 | CALVIN | Benchmarks | [arXiv 2112.03227](https://arxiv.org/abs/2112.03227) | Simulated benchmark with chains of five language tasks. | [mees/calvin](https://github.com/mees/calvin) | MIT |
| 32 | FLOWER | Benchmarks | [arXiv 2509.04996](https://arxiv.org/abs/2509.04996) | Compact flow-matching VLA by the author of the post. | [intuitive-robots/flower_vla_calvin](https://github.com/intuitive-robots/flower_vla_calvin) | MIT |
| 33 | RLBench | Benchmarks | [arXiv 1909.12271](https://arxiv.org/abs/1909.12271) | Simulated benchmark with 100 manipulation tasks. | [stepjam/RLBench](https://github.com/stepjam/RLBench) | custom text, no SPDX id |
| 34 | 3D Diffuser Actor | Benchmarks | [arXiv 2402.10885](https://arxiv.org/abs/2402.10885) | Diffusion policy on 3D scene features. | [nickgkan/3d_diffuser_actor](https://github.com/nickgkan/3d_diffuser_actor) | MIT |
| 35 | MDLM | 1 Discrete diffusion | [arXiv 2406.07524](https://arxiv.org/abs/2406.07524) | Masked diffusion language model with a simple training loss. | [kuleshov-group/mdlm](https://github.com/kuleshov-group/mdlm) | Apache-2.0 |
| 36 | LLaDA-V | 1 Discrete diffusion | [arXiv 2505.16933](https://arxiv.org/abs/2505.16933) | A diffusion language model with vision input. | [ML-GSAI/LLaDA-V](https://github.com/ML-GSAI/LLaDA-V) | no license file |
| 37 | ECoT | 2 Reasoning / ECoT | [arXiv 2407.08693](https://arxiv.org/abs/2407.08693) | The VLA writes a plan, a sub-task and object boxes before each action. | [MichalZawalski/embodied-CoT](https://github.com/MichalZawalski/embodied-CoT) | MIT |
| 38 | ECoT training analysis (ECoT-Lite) | 2 Reasoning / ECoT | [arXiv 2505.08243](https://arxiv.org/abs/2505.08243) | Studies why reasoning helps policies and gives lighter training recipes. | no code found (page says coming soon) | - |
| 39 | MolmoAct | 2 Reasoning / ECoT | [arXiv 2508.07917](https://arxiv.org/abs/2508.07917) | Predicts depth tokens, then a trajectory sketch, then actions. | [allenai/molmoact](https://github.com/allenai/molmoact) | Apache-2.0 |
| 40 | RT-1 | 3 Tokenizers | [arXiv 2212.06817](https://arxiv.org/abs/2212.06817) | Transformer policy with 256-bin action tokens. | [google-research/robotics_transformer](https://github.com/google-research/robotics_transformer) | Apache-2.0 |
| 41 | VQ-BeT (linked as VQ-VAE) | 3 Tokenizers | [arXiv 2403.03181](https://arxiv.org/abs/2403.03181) | Vector-quantized action chunks with a transformer prior. Not the original VQ-VAE paper. | [jayLEE0301/vq_bet_official](https://github.com/jayLEE0301/vq_bet_official) | MIT |
| 42 | FAST | 3 Tokenizers | [arXiv 2501.09747](https://arxiv.org/abs/2501.09747) | DCT plus byte-pair encoding turns action chunks into few tokens. | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) (tokenizer on Hugging Face `physical-intelligence/fast`) | Apache-2.0 |
| 43 | SoundStream | 3 Tokenizers | [arXiv 2107.03312](https://arxiv.org/abs/2107.03312) | Audio codec that introduced residual vector quantization. | [google/lyra](https://github.com/google/lyra) (inside the Lyra codec, inference only) | Apache-2.0 |
| 44 | BEAST | 3 Tokenizers | [arXiv 2506.06072](https://arxiv.org/abs/2506.06072) | B-spline control points as action tokens of fixed length. | [intuitive-robots/beast_calvin](https://github.com/intuitive-robots/beast_calvin) | MIT |
| 45 | GR-1 | 6 Video prediction | [arXiv 2312.13139](https://arxiv.org/abs/2312.13139) | GPT-style policy pretrained on video; predicts future images and actions. | [bytedance/GR-1](https://github.com/bytedance/GR-1) | Apache-2.0 |
| 46 | pi0 | 6 Video prediction / 8 | [arXiv 2410.24164](https://arxiv.org/abs/2410.24164) | Flow-matching action expert on a PaliGemma VLM. | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) (this digest, lesson D) | Apache-2.0 |
| 47 | RoboArena | 7 Evaluation / gap | [arXiv 2506.18123](https://arxiv.org/abs/2506.18123) | Distributed real-world evaluation on DROID robots with pairwise ranking. | [robo-arena/roboarena](https://github.com/robo-arena/roboarena) (evaluation tooling) | MIT |
| 48 | EgoDex | 8 Cross-action-space | [arXiv 2505.11709](https://arxiv.org/abs/2505.11709) | 829 hours of egocentric video with 3D hand tracking. | [apple-aiml-research/ml-egodex](https://github.com/apple-aiml-research/ml-egodex) (data tools) | custom text, no SPDX id |
| 49 | Gemini Robotics 1.5 | 8 Cross-action-space | [arXiv 2510.03342](https://arxiv.org/abs/2510.03342) | Closed multi-embodiment VLA with motion transfer and a reasoning model. | no code found (closed model; SDK needs tester access) | - |
| 50 | EO-1 | Gap | [arXiv 2508.21112](https://arxiv.org/abs/2508.21112) | Open 3B model for embodied reasoning and control. | [EO-Robotics/EO1](https://github.com/EO-Robotics/EO1) (`pyproject.toml` says Apache-2.0) | no license file |
| 51 | ManipulationNet | Gap | [arXiv 2603.04363](https://arxiv.org/abs/2603.04363) | Infrastructure for real-world manipulation benchmarks with standard kits. | [ManipulationNet/mnet_client](https://github.com/ManipulationNet/mnet_client) (benchmark client) | Apache-2.0 |
| 52 | OpenVLA | named without a link | [arXiv 2406.09246](https://arxiv.org/abs/2406.09246) | Open 7B VLA with 256-bin action tokens. | [openvla/openvla](https://github.com/openvla/openvla) | MIT |
| 53 | Diffusion Policy | named without a link | [arXiv 2303.04137](https://arxiv.org/abs/2303.04137) | Visuomotor policy that denoises action chunks. | [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) | MIT |
| 54 | pi0.5 | named without a link | [arXiv 2504.16054](https://arxiv.org/abs/2504.16054) | Successor of pi0, co-trained on web data and sub-task prediction. | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) (this digest, lesson D) | Apache-2.0 |
| 55 | GR00T N1.5 | named without a link | no paper; N1 is [arXiv 2503.14734](https://arxiv.org/abs/2503.14734) | NVIDIA humanoid model: a VLM plus a diffusion transformer. | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T/tree/n1d5) (branch `n1d5`; weights: NVIDIA non-commercial license) | Apache-2.0 |
| 56 | DROID | named without a link | [arXiv 2403.12945](https://arxiv.org/abs/2403.12945) | 76k trajectories, 350 hours, 564 scenes on Franka arms. | [droid-dataset/droid](https://github.com/droid-dataset/droid) (robot platform code) | no license file |
| 57 | BridgeData V2 | named without a link | [arXiv 2308.12952](https://arxiv.org/abs/2308.12952) | 60,096 trajectories from 24 environments on a low-cost arm. | [rail-berkeley/bridge_data_v2](https://github.com/rail-berkeley/bridge_data_v2) | MIT |
| 58 | Open X-Embodiment | named without a link | [arXiv 2310.08864](https://arxiv.org/abs/2310.08864) | Pooled datasets of 22 robots in one format, and the RT-X models. | [google-deepmind/open_x_embodiment](https://github.com/google-deepmind/open_x_embodiment) | Apache-2.0 |

## How this repository uses it

Plain words: we cannot train a 7B model here. But four claims of the post are small enough to test.

| Lesson | Question | Section of the post | Code (ours) | Tests | Run |
|---|---|---|---|---|---|
| A | How many trials does a success rate need? | Guide | [`benchmark_stats.py`](../../vla/vla_lab/benchmark_stats.py), [`iclr26_benchmark_ci.py`](../../vla/tools/iclr26_benchmark_ci.py) | 22 | CPU, job 26014806 |
| B | How many tokens does one second of real robot motion need? | Trend 3 | [`action_chunk_tokenizers.py`](../../vla/vla_lab/action_chunk_tokenizers.py), [`iclr26_action_tokenizers.py`](../../vla/tools/iclr26_action_tokenizers.py) | 30 | CPU, job 26014806 |
| C | Do a few parallel passes match token-by-token decoding? | Trend 1 | [`discrete_diffusion.py`](../../vla/vla_lab/discrete_diffusion.py), [`iclr26_discrete_diffusion.py`](../../vla/tools/iclr26_discrete_diffusion.py) | 13 | A100, job 26014806. 20,000 steps: jobs 26015965 and 26015966 |
| D | Does openpi run here, and how fast? | Gap | [`iclr26_openpi_check.py`](../../vla/tools/iclr26_openpi_check.py), [`openpi_fetch_checkpoint.py`](../../vla/tools/openpi_fetch_checkpoint.py), [`openpi_fetch_ffmpeg.py`](../../vla/tools/openpi_fetch_ffmpeg.py) | openpi's own | A100, job 26014788. Tests with FFmpeg: job 26016179 |
| D, part 2 | What does `pi05_droid` predict on real robot frames? | Gap | [`open_loop_eval.py`](../../vla/vla_lab/open_loop_eval.py), [`openpi_real_frames.py`](../../vla/tools/openpi_real_frames.py) | 26 | A100, job 26016177 |
| E | Does the official pi0.5 checkpoint reach its published LIBERO rate here? | Guide | [`libero_eval_client.py`](../../vla/tools/libero_eval_client.py), [`libero_eval_report.py`](../../vla/tools/libero_eval_report.py) | 37 | A100, jobs 26016086 and 26016088 to 26016090 |

Run lessons A, B and C with one command. Run lesson D and its part 2 with the second command. Run lesson E with the third command.

```bash
cd repository root
sbatch slurms/vla_iclr26_lessons.sh
sbatch slurms/vla_openpi_check.sh
sbatch --array=0-3 slurms/vla_libero_eval.sh
```

Each lesson follows the same loop: plain words, analogy, do, observe, teach back.
All numbers below are ours, from the JSON files in [`vla/figures/iclr26/`](../../vla/figures/iclr26/), measured on 2026-11-28.

### Lesson A: a success rate is a count, and a count has an error bar

Plain words: "98 % on LIBERO" means 490 successes in 500 trials.
With 500 trials, the true rate can be between 96.4 % and 98.9 %.
Thus 99 % against 98 % is no evidence that one policy is better.

Analogy: two coins. You flip each one 500 times. One shows 495 heads, the other 490.
You cannot tell from this which coin is better.

Sources: the post gives the warning and the rules of thumb (Guide). It gives no formula.
The statistics are ours: the Wilson interval (Wilson 1927) and the interval of a difference (Newcombe 1998, method 10).
The file header of `benchmark_stats.py` has the full references. The trial counts come from the papers:

| Trial count | Where papers use it | Source |
|---|---|---|
| 500 | One LIBERO suite: 10 tasks x 50 episodes | Discrete Diffusion VLA, arXiv 2508.20072, Sec. 4.2 |
| 2000 | The 4 LIBERO suites together | 4 x 500 (ours) |
| 1000 | CALVIN instruction chains | BEAST, arXiv 2506.06072, Sec. 5.2, CALVIN table |
| 10 | Real-robot trials for a task | BEAST, arXiv 2506.06072, Appendix F.2 |
| 20 | Real-robot trials per task | GR00T 2 whitepaper p. 27, see [`gr00t-2.md`](gr00t-2.md) |

The pitfalls that the post names (row 2 is from the Gap, all other rows from the Guide):

| Pitfall | The post says | Lesson A adds |
|---|---|---|
| Scores near the ceiling | LIBERO: 99 % against 98 % does not help. | 495/500 against 490/500 is not distinguishable. The test finds a true 1-point gap in 22 % of the cases. |
| Small gains count as progress | "+0.5 %" near the ceiling is no evidence. | 98.5 % against 98.0 % needs 10,795 trials per policy. |
| A benchmark used against its design | LIBERO is a lifelong-learning benchmark by design. Papers train on the full dataset. | Not tested |
| Weak baselines | A tuned Diffusion Policy reaches the LIBERO scores. The most cited baseline shows less. | Not tested |
| Variants with one name | CALVIN D, ABC and ABCD test three different things. | The error bar of an average length of 4.0 is about 0.10. |
| Setups differ between papers | SIMPLER Bridge results go from 40 to 99 %. | Not tested |
| Strong baselines left out | VLA papers on RLBench avoid the 3D methods. | Not tested |
| Simulation only | Large models overfit the benchmarks. Real-robot results count more. | 10 or 20 real trials find only gaps above 30 points. |

Do: `pixi run --frozen python vla/tools/iclr26_benchmark_ci.py` (job 26014806 ran this command).

Observe:

![Lesson A: Wilson intervals and smallest detectable gap](../../vla/figures/iclr26/lesson_a_benchmark_ci.png)

Left: the 95 % interval of one reported rate. Right: the smallest gap that a test finds in 80 % of the cases.

| Case | Successes / trials | Rate | 95 % Wilson interval | Width |
|---|---:|---:|---:|---:|
| real robot, 10 trials | 9 / 10 | 90.0 % | 59.6 to 98.2 % | 38.6 points |
| real robot, 20 trials | 19 / 20 | 95.0 % | 76.4 to 99.1 % | 22.7 points |
| one task, 50 trials | 49 / 50 | 98.0 % | 89.5 to 99.6 % | 10.1 points |
| LIBERO suite, 500 trials | 490 / 500 | 98.0 % | 96.4 to 98.9 % | 2.6 points |
| CALVIN, 1000 chains (first task) | 980 / 1000 | 98.0 % | 96.9 to 98.7 % | 1.8 points |
| 4 LIBERO suites, 2000 trials | 1960 / 2000 | 98.0 % | 97.3 to 98.5 % | 1.2 points |

Can you tell two results apart? The rule: the 95 % interval of the difference must not contain 0.

| Case | Result A | Result B | 95 % interval of A minus B | Distinguishable |
|---|---:|---:|---:|---|
| 99 % vs 98 %, LIBERO suite | 495/500 | 490/500 | -0.6 to 2.7 points | no |
| 99 % vs 98 %, 4 suites | 1980/2000 | 1960/2000 | 0.2 to 1.8 points | yes |
| 98 % vs 95 %, LIBERO suite | 490/500 | 475/500 | 0.7 to 5.5 points | yes |
| 98 % vs 95 %, 4 suites | 1960/2000 | 1900/2000 | 1.9 to 4.2 points | yes |
| 90 % vs 70 %, 10 real trials | 9/10 | 7/10 | -16.0 to 51.4 points | no |
| 90 % vs 70 %, 20 real trials | 18/20 | 14/20 | -5.4 to 43.1 points | no |
| 90 % vs 50 %, 20 real trials | 18/20 | 10/20 | 11.6 to 61.3 points | yes |

How often does that rule find a gap that truly exists?

| True rates | Trials per policy | Chance that the rule says "different" |
|---|---:|---:|
| 0.990 vs 0.980 | 500 | 22.0 % |
| 0.990 vs 0.980 | 2000 | 74.3 % |
| 0.980 vs 0.950 | 500 | 74.3 % |
| 0.980 vs 0.950 | 2000 | 100.0 % |
| 0.985 vs 0.980 | 500 | 7.5 % |
| 0.985 vs 0.980 | 2000 | 22.1 % |
| 0.900 vs 0.700 | 10 | 14.3 % |
| 0.900 vs 0.700 | 20 | 34.1 % |
| 0.900 vs 0.500 | 20 | 83.7 % |

How many trials does a gap need?

| True rates | Trials per policy for 80 % power (formula) | Exact power at that count |
|---|---:|---:|
| 0.990 vs 0.980 | 2319 | 80.6 % |
| 0.985 vs 0.980 | 10795 | 80.1 % |
| 0.980 vs 0.950 | 588 | 80.5 % |
| 0.950 vs 0.900 | 435 | 80.3 % |
| 0.900 vs 0.700 | 62 | 81.0 % |
| 0.800 vs 0.600 | 82 | 80.9 % |

The smallest gap, in points, that the rule finds with 80 % power:

| Trials per policy | 10 | 20 | 50 | 100 | 200 | 500 | 1000 | 2000 | 5000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Better policy at 98 % | 51.5 | 32.3 | 16.4 | 9.8 | 5.9 | 3.3 | 2.1 | 1.4 | 0.9 |
| Better policy at 90 % | 58.4 | 37.9 | 22.2 | 14.8 | 9.9 | 5.9 | 4.1 | 2.8 | 1.7 |
| Better policy at 70 % | 58.8 | 43.9 | 27.0 | 19.2 | 13.4 | 8.4 | 5.9 | 4.1 | 2.6 |

CALVIN reports an average chain length from 0 to 5.
Our model for its error bar: each of the 5 tasks succeeds with the same chance, independently.

| CALVIN average length | Per-task success in our model | Standard error, 1000 chains | 95 % half width |
|---:|---:|---:|---:|
| 3.75 | 90.6 % | 0.057 | 0.111 |
| 4.00 | 92.7 % | 0.053 | 0.103 |
| 4.50 | 96.5 % | 0.040 | 0.079 |

The same tool on numbers that this repository already reports (ours, computed with `wilson_interval` and `difference_interval`):

| Reported result | Where | Lesson A result | Reading |
|---|---|---:|---|
| Sim-to-sim, state policy: 99 of 100 | [`SIM2REAL.md`](../SIM2REAL.md), section 17 | interval 94.6 to 99.8 % | A solid number |
| Sim-to-sim, vision policy: 87 of 100 | [`SIM2REAL.md`](../SIM2REAL.md), section 17 | interval 79.0 to 92.2 % | State against vision: the gap is 5.1 to 20.0 points. Distinguishable. |
| Policy server: 5 of 5 | [`SIM2REAL.md`](../SIM2REAL.md), section 17 | interval 56.6 to 100 % | It proves that the loop runs. It gives no rate. |
| CPU MuJoCo: 3 of 3 | root `README.md`, Verification | interval 43.9 to 100 % | The same |
| ACT 8 of 8 against flow matching 6 of 8 | [`vla/README.md`](../../vla/README.md), tutorial 06 | gap -12.0 to 59.1 points | Not distinguishable with 8 trials each |
| "95 % vs 99 % needs about 285 trials per policy" | [`gr00t-2.md`](gr00t-2.md), Limits | `trials_needed(0.99, 0.95)` gives 285 | Agrees |
| GR00T 2 results, one task: up to 20 trials for each policy | [`gr00t-2.md`](gr00t-2.md), Results | smallest gap at 20 trials: 32.3 to 43.9 points | An older text there said that gaps under about 10 points are noise. The limit is 3 to 4 times higher. |
| GR00T 2 results, one table row: 6 or 7 tasks, so 120 or 140 trials | [`gr00t-2.md`](gr00t-2.md), Results | `smallest_detectable_gap(0.70, 120)` gives 17.4 points, with 140 trials 16.1 | For a mean over tasks, the limit is about 16 to 17 points, not 10. Corrected there. |
| GR00T 2 against Turbo on YAM: 86 of 120 against 78 of 120 | [`gr00t-2.md`](gr00t-2.md), Results | gap -5.1 to 18.2 points | Not distinguishable. The counts are our reading of 71.7 % and 65.0 %. |

Teach-back question: "A paper reports 96 % against 94 % on one LIBERO suite. What do you ask first?"
Gap check: ask for the trial count. With 500 trials per policy, the rule finds a 3-point gap at 98 % in 74.3 % of the cases.
A 2-point gap near 95 % is harder.

Limits: the formulas assume independent trials. Real evaluations repeat tasks, scenes and seeds.
Trials inside one task are alike, so the true interval is wider than ours.

### Lesson B: three ways to write one second of robot motion as integers

Plain words: a VLA that speaks in tokens must write an action chunk as integers.
One integer for each value is long: 10 steps x 7 dimensions = 70 tokens.
Neighbouring actions are almost equal. So a tokenizer can describe the chunk as a smooth curve and store the curve.

Analogy: a song. You can store the air pressure 44,100 times per second. Or you store the notes.

| Tokenizer | Idea | Length | Source of the method |
|---|---|---|---|
| 256 bins | One bin for each value. Optional: keep every k-th step. | Fixed | RT-1, RT-2 (see [`rt-x.md`](rt-x.md)) |
| FAST style (ours) | DCT, round, flatten with low frequencies first, byte-pair merge | Varies with the chunk | FAST, arXiv 2501.09747, Sec. V-B and Algorithm 1 |
| Official FAST+ | The same steps with the released vocabulary of 2048 tokens | Varies with the chunk | Hugging Face `physical-intelligence/fast`, revision `ec4d7aa7`, Apache-2.0 |
| B-spline, BEAST style (ours) | A few control points for each dimension, 256 bins for each point | Fixed | BEAST, arXiv 2506.06072, Sec. 3 and 4.1 |

```mermaid
flowchart LR
  CH["Action chunk<br/>10 steps x 7 dimensions<br/>normalized to -1..1"] --> DCT["DCT for each dimension"]
  DCT --> RND["round(scale x coefficient)<br/>most values become 0"]
  RND --> FLAT["Flatten:<br/>low frequencies first"]
  FLAT --> BPE["Byte-pair merge<br/>lossless"]
  BPE --> TOK["8 to 27 tokens"]
  CH --> RIDGE["Ridge regression<br/>on a B-spline basis"]
  RIDGE --> CP["5 control points<br/>for each dimension"]
  CP --> BIN["256 bins"]
  BIN --> TOK2["35 tokens"]
```

All code in `action_chunk_tokenizers.py` is ours. It copies no code from FAST or BEAST.
Two tests compare our integer coefficients and our decoder with the official FAST code. They pass in the openpi environment.

Data: `lerobot/utokyo_xarm_pick_and_place` (Apache-2.0), 102 episodes, 7490 frames, 10 Hz, 7 action dimensions.
Episodes 0 to 80 train the byte-pair merges and the control-point bounds. Episodes 81 to 101 are the test set.
A chunk of 10 steps gives 1085 training chunks and 273 test chunks.
Normalization: the 1st and 99th percentile of each dimension map to -1 and 1 (FAST Sec. V-B). The clip to that range is ours.

Do: `sbatch --export=ALL,LESSONS=B slurms/vla_iclr26_lessons.sh` (CPU work; the script still asks for a GPU node).

Observe:

![Lesson B: tokens against reconstruction error, and the roll-angle trap](../../vla/figures/iclr26/lesson_b_action_tokenizers.png)

Error unit: normalized action units. The full range of a dimension is 2. "Compression" is 70 divided by the token count.

| Tokenizer | Setting | Tokens per chunk | Compression | Mean absolute error |
|---|---|---:|---:|---:|
| 256 bins, one token per value | every step | 70.0 | 1.00 | 0.0016 |
| 256 bins, one token per value | every 2nd step and the last | 42.0 | 1.67 | 0.0065 |
| 256 bins, one token per value | every 3rd step and the last | 28.0 | 2.50 | 0.0138 |
| 256 bins, one token per value | every 5th step and the last | 21.0 | 3.33 | 0.0262 |
| FAST style (ours) | scale 1, 818 merges | 3.8 (1 to 8) | 18.52 | 0.1042 |
| FAST style (ours) | scale 2, 1011 merges | 6.2 (3 to 14) | 11.21 | 0.0623 |
| FAST style (ours) | scale 5, 991 merges | 11.1 (6 to 18) | 6.32 | 0.0282 |
| FAST style (ours) | scale 10, 959 merges | 15.8 (8 to 27) | 4.43 | 0.0165 |
| FAST style (ours) | scale 20, 897 merges | 21.2 (12 to 36) | 3.29 | 0.0091 |
| FAST style (ours) | scale 50, 707 merges | 30.0 (17 to 44) | 2.34 | 0.0040 |
| FAST style (ours) | scale 100, 391 merges | 38.3 (25 to 52) | 1.83 | 0.0021 |
| Official FAST+, released vocabulary | scale 10, vocabulary 2048 | 17.6 (10 to 28) | 3.97 | 0.0165 |
| Official FAST code, fitted on our training chunks | scale 10, vocabulary 1024 | 19.9 (8 to 35) | 3.51 | 0.0165 |
| B-spline, BEAST style (ours) | 2 control points, degree 1 | 14.0 | 5.00 | 0.0437 |
| B-spline, BEAST style (ours) | 3 control points, degree 2 | 21.0 | 3.33 | 0.0233 |
| B-spline, BEAST style (ours) | 4 control points, degree 3 | 28.0 | 2.50 | 0.0154 |
| B-spline, BEAST style (ours) | 5 control points, degree 3 | 35.0 | 2.00 | 0.0100 |
| B-spline, BEAST style (ours) | 6 control points, degree 3 | 42.0 | 1.67 | 0.0077 |
| B-spline, BEAST style (ours) | 8 control points, degree 3 | 56.0 | 1.25 | 0.0042 |
| B-spline, BEAST style (ours) | 10 control points, degree 3 | 70.0 | 1.00 | 0.0032 |

| Observation | Numbers |
|---|---|
| The frequency tokenizer needs the fewest tokens for a given error. | At about 21 tokens: FAST style 0.0091, B-spline 0.0233, subsampled bins 0.0262. |
| Scale 10 is a coarse setting on this data. | 15.8 tokens in place of 70, but about 10 times the error of the 256 bins. |
| Our DCT and rounding equal the official FAST code. | Ours and both official runs give the same error, 0.0165. |
| The byte-pair step differs. | Ours: 15.8 tokens. Official code fitted on the same chunks: 19.9. Released FAST+ vocabulary: 17.6. |
| We do not know the cause of that difference. | We did not compare the two byte-pair implementations. |

Longer chunks show the trade between a fixed and a variable length:

| Chunk length | Values | FAST style (ours), scale 10 | Official FAST+ | B-spline, 5 control points |
|---|---:|---:|---:|---:|
| 10 steps (1 s), 273 test chunks | 70 | 15.8 tokens, error 0.0165 | 17.6 tokens, error 0.0165 | 35 tokens, error 0.0100 |
| 20 steps (2 s), 122 test chunks | 140 | 31.0 tokens, error 0.0159 | 34.3 tokens, error 0.0159 | 35 tokens, error 0.0314 |

The B-spline keeps 35 tokens for 2 seconds, and its error grows about 3 times.
The FAST style keeps its error, and its token count doubles.

A trap in the data (ours): dimension 3 is the roll angle, stored in -π to π.
The tool points near π, so the stored value jumps between -π and π.

| Fact about the roll angle | Value |
|---|---:|
| Frames with an absolute roll above 2.5 rad | 99.88 % |
| Jumps of more than π between two frames | 142 |
| Episodes with a jump | 80 of 102 |
| Standard deviation, raw | 1.712 rad |
| Standard deviation after the wrap to 0..2π | 0.178 rad |

Every tokenizer pays for the jump. A curve tokenizer pays most, because a jump is not a smooth curve:

| Tokenizer | Roll error, raw angle (mean / max) | Roll error, wrapped angle (mean / max) | Position error (mean) |
|---|---:|---:|---:|
| 256 bins, every step | 0.0062 / 0.012 rad | 0.0007 / 0.001 rad | 0.00034 |
| FAST style (ours), scale 10 | 0.0415 / 0.288 rad | 0.0063 / 0.032 rad | 0.00294 |
| B-spline (ours), 5 control points | 0.1095 / 2.413 rad | 0.0026 / 0.032 rad | 0.00057 |

The dataset card states no units. The roll values lie in -π to π, so radians are our reading.
The position error is in the units of the dataset.
[`rt-x.md`](rt-x.md) reports that dimension 3 uses only 38 of 256 bins.
The wrap is the cause. We tested it. The 38 bins are tokens 0 to 8 and tokens 227 to 255: the two ends of the range.
With the angle in 0 to 2π, the same tokenizer uses all 256 bins. The bin width falls from 0.0246 rad to 0.0028 rad.
Command: `third_party/mujoco_playground/.venv/bin/python vla/tools/oxe_action_tokens.py --wrap-dim 3`.
Result: [`oxe_action_tokens_wrap3.json`](../../vla/figures/oxe/oxe_action_tokens_wrap3.json).

Teach-back question: "Why does the B-spline lose against the 256 bins on the raw roll angle?"
Gap check: a spline is smooth by construction. It cannot follow a jump of 2π inside a chunk.
The test `test_bspline_cannot_follow_a_jump_but_bins_can` shows this on synthetic data.

Limits: one dataset, one robot, 10 Hz. We measured reconstruction, not policy success.
The papers claim better policies, and this lesson does not test that claim.

### Lesson C: fill a chunk in a few parallel passes, or token by token

Plain words: an autoregressive decoder writes 32 tokens in 32 forward passes.
A masked diffusion decoder starts with 32 `[MASK]` tokens. Each pass predicts all of them and keeps some.
The catch: tokens that the decoder fixes in the same pass cannot see each other. If they depend on each other, they can disagree.

Analogy: 32 people fill in one form. One by one, each person reads what the others wrote.
All at the same time, they are fast, but two of them can write answers that do not fit together.

```mermaid
flowchart LR
  subgraph AR["Autoregressive: 32 passes"]
    direction LR
    B0["BOS"] --> A1["token 1"] --> A2["token 2"] --> A3["..."] --> A32["token 32"]
  end
  subgraph MD["Masked diffusion: T passes"]
    direction LR
    M0["32 x MASK"] --> P1["pass 1:<br/>predict all,<br/>fix a few"] --> P2["pass 2:<br/>predict the rest,<br/>fix more"] --> PT["pass T:<br/>fix the rest"]
  end
```

Sources: the post, Trend 1. Training and decoding rules: Discrete Diffusion VLA, arXiv 2508.20072, Sec. 3.4 and 3.5.
That paper reports 56 passes for AR and 12 for its decoder on LIBERO (Sec. 4.5; from the paper, not checked).
Ours: the toy task, the small model and the validity test. Not implemented: the re-masking step of Sec. 3.5, images, language.

| Part | Value |
|---|---|
| Task `TwoWayReach` (ours) | Reach a goal and pass an obstacle on the left or on the right. Both sides are correct. |
| Chunk | 8 steps x 4 dimensions = 32 tokens, 64 bins |
| What couples the tokens | One hidden number sets the side and the width of the detour for the whole chunk. |
| Model | Transformer with 4 layers, width 128, 4 heads: 574,272 parameters. One causal copy, one bidirectional copy. |
| Training | 12,000 steps, batch 256, 3 seeds, about 100 s for each model on an A100 |
| Evaluation | 1024 goals for each seed. A chunk is valid if every token is within 1 bin of a possible chunk. |
| Order rules for the masked decoder | "Surest tokens first" (the paper's rule) and random order. Both use the cosine schedule of the paper. |

Do: `sbatch --export=ALL,LESSONS=C slurms/vla_iclr26_lessons.sh`.

Observe:

![Lesson C: valid chunks against forward passes](../../vla/figures/iclr26/lesson_c_discrete_diffusion.png)

The time is for one batch of 1024 chunks. The AR decoder has no key-value cache, so its time is an upper bound.

| Decoder | Forward passes | Valid chunks, mean (min to max over 3 seeds) | Error (bins, RMS) | Time per batch |
|---|---:|---:|---:|---:|
| Autoregressive, sampled | 32 | 98.2 % (98.0 to 98.3) | 0.35 | 232 ms |
| Autoregressive, greedy | 32 | 100.0 % (100.0 to 100.0) | 0.31 | 230 ms |
| Masked, one pass, greedy | 1 | 0.0 % (0.0 to 0.0) | 6.43 | 7 ms |
| Masked diffusion, random order | 1 | 0.0 % (0.0 to 0.0) | 6.79 | 7 ms |
| Masked diffusion, random order | 2 | 0.0 % (0.0 to 0.0) | 5.10 | 13 ms |
| Masked diffusion, random order | 3 | 4.7 % (4.6 to 4.7) | 3.63 | 20 ms |
| Masked diffusion, random order | 4 | 24.4 % (24.0 to 24.6) | 2.38 | 26 ms |
| Masked diffusion, random order | 6 | 51.0 % (49.5 to 52.0) | 1.37 | 39 ms |
| Masked diffusion, random order | 8 | 84.8 % (83.6 to 85.6) | 0.61 | 52 ms |
| Masked diffusion, random order | 12 | 98.1 % (97.6 to 98.5) | 0.34 | 78 ms |
| Masked diffusion, random order | 16 | 99.0 % (98.7 to 99.3) | 0.33 | 104 ms |
| Masked diffusion, random order | 24 | 98.9 % (98.5 to 99.1) | 0.33 | 156 ms |
| Masked diffusion, random order | 32 | 98.7 % (98.3 to 98.9) | 0.33 | 208 ms |
| Masked diffusion, surest tokens first | 1 | 0.0 % (0.0 to 0.0) | 6.79 | 7 ms |
| Masked diffusion, surest tokens first | 2 | 16.3 % (13.1 to 18.6) | 3.01 | 13 ms |
| Masked diffusion, surest tokens first | 3 | 0.0 % (0.0 to 0.0) | 4.44 | 20 ms |
| Masked diffusion, surest tokens first | 4 | 29.7 % (28.8 to 30.7) | 2.48 | 26 ms |
| Masked diffusion, surest tokens first | 6 | 34.9 % (34.2 to 36.0) | 2.06 | 39 ms |
| Masked diffusion, surest tokens first | 8 | 36.5 % (34.7 to 39.4) | 1.94 | 52 ms |
| Masked diffusion, surest tokens first | 12 | 35.6 % (33.7 to 38.3) | 1.69 | 78 ms |
| Masked diffusion, surest tokens first | 16 | 36.1 % (34.5 to 37.1) | 1.52 | 105 ms |
| Masked diffusion, surest tokens first | 24 | 98.4 % (97.9 to 98.8) | 0.31 | 156 ms |
| Masked diffusion, surest tokens first | 32 | 97.8 % (97.4 to 98.4) | 0.31 | 209 ms |

| Observation | Numbers |
|---|---|
| One pass does not work on this task. | 0.0 % valid chunks, with sampling and with the greedy choice. |
| With random order, 12 passes equal 32 autoregressive passes. | 98.1 % against 98.2 % valid. 78 ms against 232 ms. |
| With "surest tokens first", 6 to 16 passes stay near 36 %. | The rule needs 24 passes for 98.4 %. |
| More passes are not always better with that rule. | 2 passes: 16.3 %. 3 passes: 0.0 %. |
| Both decoders keep both answers. | The mean share of "left" chunks is between 0.48 and 0.51 for all sampled decoders. |

A possible reason for the plateau, not tested: the surest tokens do not depend on the side.
The start and the end of a chunk are such tokens (`test_end_points_do_not_depend_on_the_side`).
The rule fixes them first. The cosine schedule fixes most tokens in the late passes.
So the decoder fixes the tokens that carry the side late, and many at a time.

This result does not contradict the paper. The paper adds a re-masking step that can repair such tokens.
Our decoder does not have it. The task is also a worst case: every token depends on one hidden number.

Does longer training remove the plateau? No. We trained with 20,000 steps in place of 12,000:

| Decoder | Forward passes | 12,000 steps, 3 seeds | 20,000 steps, 1 seed | 20,000 steps, 3 seeds |
|---|---:|---:|---:|---:|
| Autoregressive, sampled | 32 | 98.2 % (98.0 to 98.3) | 98.4 % | 98.8 % (98.7 to 99.0) |
| Masked diffusion, random order | 12 | 98.1 % (97.6 to 98.5) | 98.9 % | 98.9 % (98.6 to 99.2) |
| Masked diffusion, surest tokens first | 4 | 29.7 % (28.8 to 30.7) | 28.3 % | 31.2 % (30.5 to 32.2) |
| Masked diffusion, surest tokens first | 6 | 34.9 % (34.2 to 36.0) | 35.5 % | 34.9 % (34.0 to 36.3) |
| Masked diffusion, surest tokens first | 8 | 36.5 % (34.7 to 39.4) | 38.0 % | 33.9 % (31.4 to 36.2) |
| Masked diffusion, surest tokens first | 12 | 35.6 % (33.7 to 38.3) | 38.5 % | 36.0 % (35.0 to 37.3) |
| Masked diffusion, surest tokens first | 16 | 36.1 % (34.5 to 37.1) | 36.2 % | 34.5 % (33.0 to 36.8) |
| Masked diffusion, surest tokens first | 24 | 98.4 % (97.9 to 98.8) | 100.0 % | 99.4 % (98.8 to 100.0) |

| Observation | Numbers |
|---|---|
| "Surest tokens first" stays near 36 % from 6 to 16 passes. | 20,000 steps, 1 seed: 35.5, 38.0, 38.5 and 36.2 %. With 3 seeds: 34.9, 33.9, 36.0 and 34.5 %. |
| The training length does not move the plateau in this range. | 12,000 steps gave 34.9, 36.5, 35.6 and 36.1 %. |
| The rule still needs 24 passes. | 24 passes give 100.0 % (1 seed) and 99.4 % (3 seeds). |
| The other decoders gain less than 1 point (3 seeds). | AR: 98.2 to 98.8 %. Random order with 12 passes: 98.1 to 98.9 %. |
| Longer training costs time. | 159 to 180 s for each model with 20,000 steps, on an A100. 12,000 steps took about 100 s. |

Do: `sbatch --export=ALL,LESSONS=C,STEPS=20000,SEEDS=1,TAG=tune20k slurms/vla_iclr26_lessons.sh` (job 26015965, 6 min 20 s).
The run with 3 seeds adds `SEEDS=3,TAG=tune20k_3seeds` (job 26015966, 17 min 25 s).
So the plateau comes from the order rule on this task. It does not come from a short training run.

Teach-back question: "Why does one pass give 0 % valid chunks, although each single token is a likely token?"
Gap check: one pass draws every token from its own distribution. Half of the tokens choose left, half choose right.

Limits: a toy task without images or language, and a model with 0.57 million parameters.
A shorter training run (job 26014743: 6000 steps, 1 seed) gave lower numbers: 92.7 % for AR.
From 12,000 to 20,000 steps, the rates above 98 % rise by 0.6 to 1.0 points, and the plateau stays.
We did not test why the plateau exists: the reason above is still a guess.

### Lesson D: openpi on a Slurm GPU

Plain words: openpi is the public code of the pi0 model family.
Two of its checkpoints solve the same robot setup (DROID) in the two ways that the post compares.
`pi05_droid` denoises a continuous action chunk with flow matching.
`pi0_fast_droid` writes FAST action tokens one by one.

Analogy: two painters with the same order. One starts with a blurred picture and sharpens all of it in 10 steps.
The other paints stroke by stroke and stops when the picture is complete.

Paths in the next table are relative to `third_party/openpi/`.

| Fact about openpi | Value | Source |
|---|---|---|
| Models | pi0 (flow matching), pi0-FAST (autoregressive with FAST tokens), pi0.5 (flow-matching head only) | `README.md:5-8` |
| License | Apache-2.0 for the code. The repository also has `LICENSE_GEMMA.txt` (Gemma Terms of Use). | `LICENSE`, `LICENSE_GEMMA.txt` |
| What the Gemma terms cover | Not stated in the README. We did not find it out. | `README.md` |
| Commit | `215abfb217dbac7d5f1273282331b9b1866c0479` (2026-08-25) | `git log -1` |
| Flow-matching sampler | 10 Euler steps by default | `src/openpi/models/pi0.py:222-228` |
| FAST sampler | Greedy, token by token with a key-value cache, at most 256 steps, stops at the end token | `src/openpi/models/pi0_fast.py:236-306` |
| FAST tokenizer | Loaded from Hugging Face `physical-intelligence/fast` with `trust_remote_code=True` | `src/openpi/models/tokenizer.py:61` |
| DROID configs | `pi0_fast_droid`: chunk 10 x 8. `pi05_droid`: horizon 15, model dimension 32. | `src/openpi/training/config.py:616-642` |
| Example input | 2 images of 224 x 224 x 3 with random pixels, 7 joint positions, 1 gripper position, a prompt | `src/openpi/policies/droid_policy.py:10-18` |
| Stated needs | Inference: more than 8 GB of GPU memory. LoRA fine-tuning: more than 22.5 GB. Full fine-tuning: more than 70 GB. | `README.md:26-30`, not checked beyond inference |
| Stated system | Tested with Ubuntu 22.04 only | `README.md:32` |

What we installed (all below `/data/dust/group/it/crystalsfirst/aytac/openpi/`):

| Item | Value | Source |
|---|---|---|
| Environment | uv environment `venv/`, Python 3.11, jax 0.5.3, torch 2.7.1+cu126, transformers 4.53.2 | log of job 26014788 |
| Checkpoint `pi05_droid` | 20 files, 12.43 GB, MD5 of each file checked | `checkpoints/pi05_droid/_fetch_manifest.json` |
| Checkpoint `pi0_fast_droid` | 20 files, 10.84 GB, MD5 of each file checked | `checkpoints/pi0_fast_droid/_fetch_manifest.json` |
| FAST+ tokenizer copy | `hf_fast/`, revision `ec4d7aa7` | lesson B JSON |
| Download tool (ours) | `vla/tools/openpi_fetch_checkpoint.py`: plain HTTPS from the public bucket. Standard library only for files with an MD5 checksum. The 6 composite files of `pi05_libero` need `google_crc32c`. | file |
| FFmpeg libraries | `ffmpeg7/lib/`: FFmpeg 7.1.5, an LGPL-3.0 build. 7 libraries, 131 MB. The download has 50.5 MB, SHA-256 checked. | `ffmpeg7/_fetch_manifest.json`, `ffmpeg7/lib/LICENSE.txt` |
| DROID sample | `droid_sample/`: 40 episodes of `cadene/droid_1.0.1`, 133 files, 95.5 MB, checksum of each file checked | `droid_sample/_fetch_manifest.json` |
| Download tools (ours) | `vla/tools/openpi_fetch_ffmpeg.py` and `vla/tools/openpi_real_frames.py --fetch` | files |

Do: `sbatch slurms/vla_openpi_check.sh`. The header of that script has the install commands.
The script has three switches: `RUN_TESTS`, `RUN_CHECK` and `RUN_REAL`. Each is 1 by default.

Observe 1, openpi's own tests. The first job had no FFmpeg libraries. The second job has them.

| Test run | Job 26014788, no FFmpeg (`max-wng047`, A100) | Job 26016179, FFmpeg 7 (`max-wng056`, A100) |
|---|---|---|
| `src` and `packages`, without the tests marked `manual`: 61 collected, 3 deselected | 57 passed, 1 failed in 290.72 s | 58 passed in 238.43 s |
| `scripts` (`train_test.py`, a short debug training on the CPU) | 1 passed in 105.42 s | Aborted. The test is not stable here: see below. |

The test that failed in the first job is `src/openpi/training/data_loader_test.py::test_with_real_dataset`.
Its first error was `RuntimeError: Could not load libtorchcodec`.
The nodes have no FFmpeg libraries (`libavutil.so.56` to `.59`), so the video decoder cannot start.
This was a missing system library, not a defect in openpi. With the libraries, the test passes.

How we gave openpi the FFmpeg libraries without root rights (ours):

| Fact | Value | Source |
|---|---|---|
| FFmpeg versions that torchcodec 0.4.0 accepts | 4, 5, 6 and 7. It ships one decoder library for each version. | `readelf -d` on `libtorchcodec_decoder4.so` to `libtorchcodec_decoder7.so` |
| File names that it needs for FFmpeg 7 | `libavutil.so.59`, `libavcodec.so.61`, `libavformat.so.61`, `libavdevice.so.61`, `libavfilter.so.10`, `libswscale.so.8`, `libswresample.so.5` | the same; test `test_torchcodec_asks_for_the_names_that_the_tool_provides` |
| FFmpeg in the pixi environment `media` | Version 9.0.2 with `libavutil.so.61`. That is too new. | `.pixi/envs/media/lib/` |
| Links to conda libraries in a directory of their own | They do not work. 10 dependencies of `libavcodec` were "not found". | `ldd`, tried in this session |
| Why the links fail | A conda library looks for its dependencies in the directory of the file (`$ORIGIN`). | `readelf -d`: `RPATH [$ORIGIN/.]` |
| What we use | One pinned build that has the codecs inside the 7 FFmpeg libraries. | `vla/tools/openpi_fetch_ffmpeg.py` |
| What the 7 libraries need | Each other, glibc and `libgcc_s.so.1`. The nodes have these. | test `test_the_installed_ffmpeg_libraries_need_only_the_system_and_each_other` |
| How the job uses it | Step 0 of `slurms/vla_openpi_check.sh` puts `ffmpeg7/lib` first in `LD_LIBRARY_PATH`. | script |
| What the directory shadows | No other library. It holds FFmpeg libraries and one license file only. | the same test |
| Decoding check | torchcodec decodes frame 0 of a DROID video. The frame is equal to the PyAV frame, bit for bit. | this session, login node |

Two findings in the second run (ours):

- openpi's short training test (`scripts/train_test.py`) is not stable here. FFmpeg is not the cause.
- On a node with 4 GPUs, `test_with_fake_dataset` fails: its batch of 2 does not divide by 4 devices (job 26016408).

| Runs of `scripts/train_test.py` on 2026-11-28 | Result |
|---|---|
| Job 26014788, and jobs 26016309 and 26016310 (one run each) | 3 passed, in 78 to 105 s |
| Jobs 26016179, 26016408, 26016704 and 26016804, and jobs 26016493 and 26016494 (3 runs each) | 10 aborted. glibc reports `corrupted double-linked list`. |
| Jobs 26016409, 26016410, 26016557 and 26016558 (one run each) | 4 stalled after the first checkpoint. Each job ran until its time limit of 40 minutes. |

Each abort comes after training step 1, in the part of the test that resumes from a checkpoint.
3 of the 10 aborts had no FFmpeg directory in `LD_LIBRARY_PATH` (job 26016494). The 2 runs of the stalled group without it stalled too.
The capture mode of pytest does not matter: jobs 26016493 and 26016494 tried 3 modes.
The environment did not change between the runs. `find` shows no new package file after the first job, except one generated stub file.
We did not find the cause. The first run of this digest passed, so we did not see the problem then.
The Slurm script now stops each pytest run after `TEST_TIMEOUT` seconds (default 1200). So a stalled test cannot block the job.

Observe 2, real inference with the README example (random-noise images, prompt "pick up the fork"):

| Quantity | `pi05_droid` | `pi0_fast_droid` |
|---|---:|---:|
| Model config class in openpi | `Pi0Config` | `Pi0FASTConfig` |
| Parameters | 3353.4 million | 2923.3 million |
| Load time | 6.8 s | 8.6 s |
| First call (with JAX compilation) | 12.13 s | 10.48 s |
| Later calls, wall time, median of 10 (min to max) | 82.7 ms (82.0 to 106.8) | 237.4 ms (236.4 to 239.8) |
| Later calls, openpi's own timer, median | 59.7 ms | 226.9 ms |
| Action chunk returned (steps x dimensions) | 15 x 8 | 10 x 8 |
| All actions finite | yes | yes |
| Action range | -0.647 to 0.502 | -0.220 to 0.289 |
| GPU memory of the process after this model | 9.09 GB | 17.68 GB |

| Observation | Numbers |
|---|---|
| Both checkpoints run on one A100 with 40 GB. | Both return a finite action chunk of the configured shape. |
| The flow-matching model is faster. | 82.7 ms against 237.4 ms for each call: a factor of 2.9. |
| The first call is slow. | 12.13 s and 10.48 s: JAX compiles the model. |
| The memory number of the second model is a process total. | 17.68 GB can include memory that the first model still holds. |

The factor 2.9 agrees with the post's point that autoregressive action decoding is slow (Trend 1, Trend 3).
It is not a clean comparison: the two models differ in size, chunk length and training.

Two findings in the openpi README (ours):

- The inference example says "here our π0-FAST-DROID model", but its code loads `pi05_droid` (`README.md:91-97`).
- openpi says that it supports Ubuntu 22.04 only. It ran here on a Maxwell node. The login node reports Red Hat Enterprise Linux 9.8.

Teach-back question: "The images were random noise. What does this run prove, and what not?"
Gap check: it proves that the code, the weights and the GPU work together, and it gives the speed.
It proves nothing about the quality of the actions. Part 2 gives the policy real frames.

### Lesson D, part 2: pi05_droid on real robot frames

Plain words: a DROID episode stores what the cameras saw and what the human operator did.
We give one stored frame to `pi05_droid`. It predicts the next 15 actions.
We compare them with the 15 actions that the operator sent. The robot does not move.
This is open-loop prediction. Its result is an error, not a success rate.

Analogy: a driving student watches a dashcam video. You stop the video and ask: "What do you do now?"
You compare the answer with what the driver did. The student never drives.

```mermaid
flowchart LR
  EP["One DROID frame<br/>2 camera images, 7 joint angles,<br/>gripper position, instruction"] --> POL["pi05_droid<br/>10 flow-matching steps"]
  POL --> PRED["Predicted chunk<br/>15 steps x 8 values"]
  REC["Recorded chunk<br/>what the operator sent<br/>in the next 15 steps"] --> ERR["Mean absolute error<br/>for each action dimension"]
  PRED --> ERR
  ERR --> CI["Mean over 40 episodes<br/>with a 95 % interval"]
  EP -. "control 1: random-noise images" .-> POL
  EP -. "control 2: wrong instruction" .-> POL
  REC -. "baselines: zero action,<br/>repeat the last action" .-> ERR
```

| Part | Value | Source |
|---|---|---|
| Dataset | Hugging Face `cadene/droid_1.0.1`, revision `56b622ac`: a LeRobot v2.1 copy of DROID 1.0.1, 95,600 episodes | `droid_sample/meta/info.json` |
| License | The dataset card has the tag `apache-2.0`. It names no homepage and no paper. | `droid_sample/README.md` |
| Sample | 40 episodes with 96 to 657 frames, 10,163 frames in total, 15 Hz, 95.5 MB | `droid_sample/_fetch_manifest.json` |
| Selection | Candidates are the episodes 0, 12, 24 and so on. We took the first 40 with an instruction. 11 had none. | the same |
| Frames | 8 for each episode, evenly spaced: 320 frames | lesson D JSON |
| Input | Exterior camera 1 and wrist camera (180 x 320, padded to 224 x 224), joint angles, gripper position, instruction | `third_party/openpi/examples/droid/main.py:118-127` |
| Predicted action | 15 steps x 8 values: 7 joint velocities and 1 gripper position, at 15 Hz | `third_party/openpi/docs/norm_stats.md:69` |
| Recorded action | The columns `action.joint_velocity` and `action.gripper_position` | ours |
| Error | Mean absolute difference. A joint velocity command lies in -1 to 1. The gripper position lies in 0 to 1. | ours |
| Interval | 95 % bootstrap interval over the 40 episodes, 10,000 resamples | `vla/vla_lab/open_loop_eval.py` |
| Speed | 82.3 ms for each call, the mean of 1279 calls | lesson D JSON |

Paths in this table that start with `droid_sample/` are below `/data/dust/group/it/crystalsfirst/aytac/openpi/`.

Two traps in the data (ours):

- The small sample `lerobot/droid_100` does not fit. Its state is the Cartesian pose, and its action has 7 values.
  `pi05_droid` needs the joint angles and predicts joint velocities. Source: the files `info.json` and `stats.json` of that dataset, read on 2026-11-28.
- The column `action` of `cadene/droid_1.0.1` holds joint positions, not joint velocities.
  The tool reads `action.joint_velocity`. The test `test_the_action_of_the_policy_is_joint_velocity_and_the_dataset_action_column_is_not` checks this.

The controls give the number a scale:

| Control | What changes | What it shows |
|---|---|---|
| Random-noise images | Both images are random pixels. The state and the instruction stay. | How much the prediction needs the images |
| Wrong instruction | The instruction comes from another episode. The images and the state stay. | How much the prediction needs the instruction |
| Second sample | The same real input, with a new start noise | How far two answers of the policy are apart |
| Zero action | No model: zero joint velocity, gripper at 0 | The error of "do nothing" |
| Repeat the last recorded action | No model: the operator's action of the frame before, 15 times | The error of "go on as before" |

The first two controls use the same start noise as the real input. So only the input differs.
The baseline "repeat the last recorded action" reads an action of the operator. The policy never sees that action.

Do: `sbatch --export=ALL,RUN_TESTS=0,RUN_CHECK=0 slurms/vla_openpi_check.sh` (job 26016177, node `max-wng051`, A100 with 40 GB, 2 min 39 s).

Observe:

![Lesson D, part 2: open-loop error of pi05_droid on real DROID frames, with controls](../../vla/figures/iclr26/lesson_d_real_frames.png)

Left: the joint velocity error with its interval. Middle: each action dimension. Right: the error along the 15 steps.
Each cell below is the mean over the 40 episodes, with the 95 % interval in brackets.

| Input or baseline | Joint velocity error, 15 steps | Joint velocity error, steps 1 to 8 | Gripper error | Gripper agreement |
|---|---:|---:|---:|---:|
| `pi05_droid`: real images, real instruction | 0.119 (0.108 to 0.131) | 0.114 (0.103 to 0.125) | 0.073 (0.060 to 0.087) | 94.8 % |
| `pi05_droid`: random-noise images | 0.230 (0.216 to 0.244) | 0.226 (0.212 to 0.240) | 0.205 (0.174 to 0.239) | 81.5 % |
| `pi05_droid`: wrong instruction | 0.165 (0.148 to 0.183) | 0.161 (0.143 to 0.180) | 0.091 (0.076 to 0.107) | 92.9 % |
| Baseline: zero action | 0.160 (0.148 to 0.173) | 0.165 (0.152 to 0.179) | 0.332 (0.262 to 0.402) | 65.4 % |
| Baseline: repeat the last recorded action | 0.131 (0.120 to 0.142) | 0.086 (0.078 to 0.095) | 0.065 (0.049 to 0.080) | 94.5 % |

"Gripper agreement" counts the steps where the two commands are on the same side of 0.5.
It is the share of these steps in all steps.
The DROID client of openpi makes the gripper command binary at 0.5 (`third_party/openpi/examples/droid/main.py:140-146`).

We pair the differences: each episode is its own control.

| Change against the real input | Change of the joint velocity error | Distinguishable from 0 |
|---|---:|---|
| The same real input, second sample of the policy | -0.002 (-0.008 to +0.005) | no |
| Random-noise images | +0.110 (+0.099 to +0.121) | yes |
| Wrong instruction | +0.045 (+0.035 to +0.056) | yes |
| Zero action in place of the policy | +0.041 (+0.032 to +0.051) | yes |
| Repeat the last recorded action in place of the policy | +0.012 (+0.004 to +0.019) | yes |

The error of each action dimension:

| Action dimension | Mean size of the recorded action | `pi05_droid`, real input | Random-noise images | Zero action | Repeat last action |
|---|---:|---:|---:|---:|---:|
| Joint velocity 0 | 0.101 | 0.074 (0.064 to 0.086) | 0.124 | 0.101 | 0.085 |
| Joint velocity 1 | 0.216 | 0.149 (0.131 to 0.168) | 0.327 | 0.216 | 0.162 |
| Joint velocity 2 | 0.101 | 0.074 (0.063 to 0.087) | 0.123 | 0.101 | 0.086 |
| Joint velocity 3 | 0.191 | 0.133 (0.117 to 0.149) | 0.303 | 0.191 | 0.142 |
| Joint velocity 4 | 0.152 | 0.118 (0.103 to 0.133) | 0.204 | 0.152 | 0.134 |
| Joint velocity 5 | 0.185 | 0.141 (0.125 to 0.158) | 0.262 | 0.185 | 0.165 |
| Joint velocity 6 | 0.177 | 0.146 (0.130 to 0.162) | 0.264 | 0.177 | 0.143 |
| Gripper position | 0.332 | 0.073 (0.060 to 0.087) | 0.205 | 0.332 | 0.065 |

The joint velocity error along the chunk:

| Step in the chunk | 1 | 2 | 4 | 8 | 12 | 15 |
|---|---:|---:|---:|---:|---:|---:|
| `pi05_droid`: real images, real instruction | 0.117 | 0.117 | 0.116 | 0.116 | 0.120 | 0.137 |
| `pi05_droid`: random-noise images | 0.216 | 0.220 | 0.223 | 0.234 | 0.233 | 0.232 |
| `pi05_droid`: wrong instruction | 0.159 | 0.161 | 0.160 | 0.166 | 0.166 | 0.178 |
| Baseline: zero action | 0.163 | 0.165 | 0.164 | 0.164 | 0.154 | 0.150 |
| Baseline: repeat the last recorded action | 0.022 | 0.043 | 0.081 | 0.143 | 0.184 | 0.202 |

| Observation | Numbers |
|---|---|
| The policy uses the images. | Random-noise images raise the joint error from 0.119 to 0.230. Zero action has 0.160. |
| The policy uses the instruction. | A wrong instruction raises the joint error by 0.045 (0.035 to 0.056). |
| The policy is better than "do nothing". | 0.119 against 0.160. The difference is 0.041 (0.032 to 0.051). |
| Over 15 steps, the policy is a little better than "repeat the last action". | 0.119 against 0.131. The difference is 0.012 (0.004 to 0.019). |
| On the steps 1 to 8, "repeat the last action" is better. | 0.086 against 0.114. At step 1: 0.022 against 0.117. |
| At the end of the chunk, the policy is better. | At step 15: 0.137 against 0.202. |
| Two samples of the policy are 0.096 apart. | The error of 0.119 is about as large as that distance. A second sample does not change the error. |
| The gripper command agrees in 94.8 % of the steps. | "Repeat the last action" has 94.5 %. Zero action has 65.4 %. |
| The error is alike in all 7 joints, relative to the size of the motion. | It is 69 to 82 % of the mean size of the recorded action. |

What the number tells, and what it does not tell:

| It tells | It does not tell |
|---|---|
| The pipeline is correct: images, state, instruction and action units fit the checkpoint. | A success rate. No error can build up, because the robot does not move. |
| The policy reads the images and the instruction. Each control makes the error larger. | Generalization. The policy probably saw these episodes in training. |
| The error is in the range of a simple baseline. | That the policy is as weak as that baseline. |

Why a good policy can have this error: the operator's action is one of many good actions.
The policy samples one of them. The mean absolute error counts each other choice as an error.
The distance of 0.096 between two samples of the policy shows that spread.

Is the sample a part of the training data? Probably yes. We cannot prove it.

| Fact | Source |
|---|---|
| openpi says that `pi05_droid` is a pi0.5 model "fine-tuned on the DROID dataset". | `third_party/openpi/README.md:81` |
| openpi's training guide tells you to download DROID version 1.0.1. | `third_party/openpi/examples/droid/README_train.md`, "Download DROID dataset" |
| The guide calls itself an approximate reproduction of the pi05-DROID training. | the same file, first paragraph |
| Our sample is a copy of DROID 1.0.1 by its name. The card does not state the source. | `droid_sample/README.md` |
| We found no public list of the training episodes of `pi05_droid`. | ours |
| openpi drops idle frames from training. Our copy of that rule keeps 285 of the 320 frames. | `third_party/openpi/examples/droid/compute_droid_nonidle_ranges.py:1-14`, `droid_nonidle_mask` |

The error on the frames that the idle rule keeps:

| Input or baseline | Joint velocity error on all frames | On the frames that the idle rule keeps |
|---|---:|---:|
| `pi05_droid`: real images, real instruction | 0.119 (0.108 to 0.131) | 0.112 (0.100 to 0.124) |
| `pi05_droid`: random-noise images | 0.230 (0.216 to 0.244) | 0.235 (0.220 to 0.251) |
| `pi05_droid`: wrong instruction | 0.165 (0.148 to 0.183) | 0.159 (0.141 to 0.178) |
| Baseline: zero action | 0.160 (0.148 to 0.173) | 0.172 (0.158 to 0.187) |
| Baseline: repeat the last recorded action | 0.131 (0.120 to 0.142) | 0.138 (0.126 to 0.150) |

Teach-back question: "The policy has 0.119 and 'repeat the last action' has 0.131. Is the policy only 9 % better than a trivial rule?"
Gap check: no. The baseline reads the operator's last action, and the policy never sees it.
The error also counts each good action that differs from the recorded action.
Only a closed loop measures quality: a robot or a simulator runs the predicted actions.

Limits: one checkpoint, 40 episodes, 8 frames for each episode, one sample of the policy for each frame.
We did not run `pi0_fast_droid` on these frames. We have no DROID frames that the policy did not see.

### Lesson E: pi0.5 on LIBERO, measured with error bars

Plain words: lessons A to D ran no real benchmark. Lesson E runs the official checkpoint `pi05_libero` on the 4 LIBERO task suites.
Full lesson: [`vla/libero_eval/README.md`](../../vla/libero_eval/README.md). Do: `sbatch --array=0-3 slurms/vla_libero_eval.sh`.
A run is not deterministic: the renderer changes a few pixel values. Training path verified with 1,000 LoRA steps (job 26018133): no trained policy.

| Run (2,000 trials, A100 nodes) | Successes | Rate (95 % Wilson interval) | Against the published 96.85 % |
|---|---:|---:|---|
| Seed 7, jobs 26016086 and 26016088 to 26016090 | 1,933 | 96.65 % (95.8 % to 97.4 %) | not distinguishable: -0.2 points (-1.3 to +0.9) |
| Seed 8, jobs 26016212, 26016213, 26016230, 26016260 | 1,932 | 96.60 % (95.7 % to 97.3 %) | not distinguishable: -0.25 points |

| Suite, seed 7 | Successes of 500 | Rate (95 % Wilson interval) | Published |
|---|---:|---:|---:|
| `libero_spatial` | 492 | 98.4 % (96.9 % to 99.2 %) | 98.8 % |
| `libero_object` | 488 | 97.6 % (95.9 % to 98.6 %) | 98.2 % |
| `libero_goal` | 489 | 97.8 % (96.1 % to 98.8 %) | 98.0 % |
| `libero_10` | 464 | 92.8 % (90.2 % to 94.8 %) | 92.4 % |

Two tasks of 40 are under 90 %. They are task 8 of `libero_10` (31 of 50) and task 4 of `libero_spatial` (44 of 50).
The openpi README gives rates, not counts. The comparison assumes 500 trials for each suite.

## Not tested

| Item | Reason |
|---|---|
| The benchmark numbers of the post for LIBERO, CALVIN, SIMPLER and RLBench | Not checked in this digest. One exception: lesson E measures `pi05_libero` on LIBERO. |
| The submission counts 1, 9 and 164 | We did not repeat the OpenReview search. |
| The code of the 45 other repositories in the tables | Not cloned, not run. We read license files only. |
| That each repository is the official code of its paper | Taken from the earlier search. Not checked again. |
| The abstract of DIVA | No arXiv version found. |
| A success rate of `pi05_droid` or `pi0_fast_droid` | Not measured. Part 2 of lesson D gives an open-loop error. We have no robot and no DROID simulation. |
| `pi0_fast_droid` on real DROID frames | Not run. |
| DROID frames that `pi05_droid` did not see in training | We have none. The list of its training episodes is not public. |
| More than 2 samples of the policy for one frame | Not run. |
| The second exterior camera and the two other instructions of each DROID episode | Not used. |
| FFmpeg 4, 5 and 6 with torchcodec | Not installed. torchcodec loads FFmpeg 7 first. |
| The 3 openpi tests marked `manual` | Deselected by the Slurm script. |
| openpi full training, the PyTorch path | Not run. Lesson E ran 1,000 LoRA steps and the policy server. |
| openpi's own downloader (`gsutil`, with `gcsfs` as fallback) | Not used. Our tool fetched the checkpoints over HTTPS. |
| A policy trained on the tokens of lesson B | Not done. Lesson B measures reconstruction only. |
| The code of BEAST, FASTer and OmniSAT | Not run. FASTer and OmniSAT have no public code. |
| Why our byte-pair merge needs fewer tokens than the official fit | Not investigated. |
| Re-masking in lesson C (arXiv 2508.20072, Sec. 3.5) | Not implemented. |
| The reason for the plateau of "surest tokens first" | A guess only. Longer training does not remove the plateau. No other experiment. |
| Lesson C with more than 20,000 steps, or with more than 3 seeds | Not run. |
| The full lessons A to C on `hpcgwgpu` | Not run. A smoke run of lesson C with 300 steps passed there (job 26015967). |
| Clustered trials in lesson A | The formulas assume independent trials. |
| media-memory ingest of the 4 figures | Not run. The data directory `~/media-memory` does not exist on this machine. |

## Verification

| Check | Command (from the repository root) | Result on 2026-11-28 |
|---|---|---|
| Tests of lessons A to C and of the RT tokens | `pixi run --frozen python -m pytest -q -p no:cacheprovider vla/tests/test_benchmark_stats.py vla/tests/test_action_chunk_tokenizers.py vla/tests/test_discrete_diffusion.py vla/tests/test_rt_action_tokens.py` | 71 passed, 2 skipped (login node and job 26014806) |
| The 2 skipped tests | They need `transformers`: the comparison with the official FAST code. | They pass in the openpi environment (next row). |
| Tokenizer tests with the official FAST code | `/data/dust/group/it/crystalsfirst/aytac/openpi/venv/bin/python -m pytest -q -p no:cacheprovider vla/tests/test_action_chunk_tokenizers.py` | 30 passed (login node and job 26014806) |
| Tests of lesson D, part 2, without data | `pixi run --frozen python -m pytest -q -p no:cacheprovider vla/tests/test_open_loop_eval.py vla/tests/test_openpi_real_frames.py` | 22 passed, 4 skipped (login node). The 4 need the openpi environment. |
| The same tests with the DROID sample and the FFmpeg directory | `/data/dust/group/it/crystalsfirst/aytac/openpi/venv/bin/python -m pytest -q -p no:cacheprovider vla/tests/test_open_loop_eval.py vla/tests/test_openpi_real_frames.py` | 26 passed (login node) |
| All tests in `vla/tests` | `pixi run --frozen python -m pytest -q -p no:cacheprovider vla/tests` | 147 passed, 6 skipped. The count includes 2 test files that do not belong to this digest. |
| Lessons A, B, C | `sbatch slurms/vla_iclr26_lessons.sh` | Job 26014806, `max-wng043`, A100, COMPLETED in 11 min 25 s |
| Lesson D, first run | `sbatch slurms/vla_openpi_check.sh` | Job 26014788, `max-wng047`, A100, COMPLETED in 7 min 45 s |
| openpi's tests with FFmpeg | `sbatch --export=ALL,RUN_CHECK=0,RUN_REAL=0 slurms/vla_openpi_check.sh` | Job 26016179, `max-wng056`, A100: 58 passed. The training test aborted. Job time 5 min 43 s. |
| The same command on a node with 4 GPUs | `sbatch --partition=hpcgwgpu --export=ALL,RUN_CHECK=0,RUN_REAL=0 slurms/vla_openpi_check.sh` | Job 26016408, `max-hpcgwg001`, H200: 57 passed, 1 failed (`test_with_fake_dataset`). The training test aborted. |
| Lesson D, part 2 | `sbatch --export=ALL,RUN_TESTS=0,RUN_CHECK=0 slurms/vla_openpi_check.sh` | Job 26016177, `max-wng051`, A100, COMPLETED in 2 min 39 s |
| The full script with its defaults, on one GPU of an H200 node | `sbatch --partition=hpcgwgpu --export=ALL,TEST_TIMEOUT=600,CUDA_VISIBLE_DEVICES=0 slurms/vla_openpi_check.sh` | Job 26016704, `max-hpcgwg003`, COMPLETED in 5 min 0 s: 58 passed. The training test aborted. Joint error on real frames: 0.1194 (A100: 0.1193). |
| Result files after that job | We put the files of the A100 jobs back, so each number in this digest keeps its job. | `vla/figures/iclr26/lesson_d_openpi.json` is from job 26014788, `lesson_d_real_frames.json` from job 26016177. |
| The script after its last change (timeout and cleanup of the pytest files) | `sbatch --partition=hpcgwgpu --export=ALL,RUN_CHECK=0,RUN_REAL=0,TEST_TIMEOUT=300,CUDA_VISIBLE_DEVICES=0 slurms/vla_openpi_check.sh` | Job 26016804, `max-hpcgwg003`, COMPLETED in 3 min 9 s: 58 passed. The training test aborted. No pytest directory stays in `work/`. |
| FFmpeg directory | `python3 -I vla/tools/openpi_fetch_ffmpeg.py --check` | `complete`, exit status 0 |
| Tuning run of lesson C (6000 steps, 1 seed) | `sbatch --export=ALL,LESSONS=C,STEPS=6000,SEEDS=1,TAG=tune6k slurms/vla_iclr26_lessons.sh` | Job 26014743, COMPLETED in 2 min 19 s. Its tagged output files are not on disk any more. The job log has its numbers. |
| Lesson C with 20,000 steps, 1 seed | `sbatch --export=ALL,LESSONS=C,STEPS=20000,SEEDS=1,TAG=tune20k slurms/vla_iclr26_lessons.sh` | Job 26015965, `max-wng043`, A100, COMPLETED in 6 min 20 s |
| Lesson C with 20,000 steps, 3 seeds | `sbatch --export=ALL,LESSONS=C,STEPS=20000,SEEDS=3,TAG=tune20k_3seeds slurms/vla_iclr26_lessons.sh` | Job 26015966, `max-wng047`, A100, COMPLETED in 17 min 25 s |
| The first try of that run, on `hpcgwgpu` | The command of the row above with `--partition=hpcgwgpu` and 1 seed | Job 26014744, FAILED after 4 s: pixi 0.56.0 cannot read `pixi.lock` version 7. |
| Which pixi each partition has | Two probe jobs: 26015903 on `max-hpcgwg001`, 26015904 on `max-wng043` | `/software/pixi/bin/pixi` is 0.56.0 on `hpcgwgpu` and 0.83.0 on `maxgpu`. `/software` is a different file system on each. |
| The lessons script on `hpcgwgpu`, with the pixi copy in the group directory | `sbatch --partition=hpcgwgpu --export=ALL,LESSONS=C,STEPS=300,SEEDS=1,TAG=smoke_hpcgw slurms/vla_iclr26_lessons.sh` | Job 26015967, H200, COMPLETED in 41 s. It used pixi 0.83.0. |
| The lessons script on `hpcgwgpu`, with no pixi that reads the lock file | The same command with `PIXI_FALLBACK=/nonexistent/pixi` | Job 26015968, FAILED after 4 s with exit code 3 and a list of what it tried |
| Paper tables | `python3 -I third_party/_web/iclr26_vla/build/recheck_arxiv.py third_party/_web/iclr26_vla` and `recheck_repos.py` with the argument `third_party/_web/iclr26_vla/papers` | 57 of 57 arXiv ids, 48 of 48 pages, 40 license files |

Job logs: `logs/vla_iclr26_lessons_26014806.out` and `vla_openpi_check_26014788.out`.
Logs of the second run, in the same directory: `vla_iclr26_lessons_26015965.out`, `vla_openpi_check_26016177.out` and `vla_openpi_check_26016179.out`.
openpi test logs: `/data/dust/group/it/crystalsfirst/aytac/openpi/logs/pytest_26014788_src.log` and `pytest_26014788_scripts.log`.
With FFmpeg: `pytest_26016179_src.log` and `pytest_26016179_scripts.log` in the same directory.

Why job 26014744 failed, in plain words: `module load maxwell pixi` only puts `/software/pixi/bin` first in `PATH`.
On `hpcgwgpu`, that directory has an older pixi. The module was not missing.
`slurms/vla_iclr26_lessons.sh` now tests each pixi that it finds and takes the first one that reads the lock file.

| pixi binary | Version | Reads `pixi.lock` version 7 | Source |
|---|---|---|---|
| `/software/pixi/bin/pixi` on `maxgpu` and on the login node | 0.83.0 | yes | job 26015904 |
| `/software/pixi/bin/pixi` on `hpcgwgpu` | 0.56.0 | no | job 26015903 |
| `~/.pixi/bin/pixi`, the first pixi in `PATH` without the module | 0.63.2 | no | jobs 26015903 and 26015904, login node |
| `/data/dust/group/it/crystalsfirst/aytac/pixi/0.83.0/bin/pixi`, our copy of the first row | 0.83.0 | yes, on both partitions | job 26015967 |
