# GDPO: One Normalization for Each Reward

A policy often gets several rewards for one rollout: success, a format check, a speed limit, an effort cost.
GRPO adds the rewards and normalizes the sum inside the group of rollouts from one start.
GDPO normalizes each reward inside the group first. Then it adds the normalized values and normalizes the sum once over the batch.
This lesson writes both methods from the equations of the paper and tests them. It also counts the "collapse" of the paper again.
Then it trains a two-link arm with three rewards on CPU cores. Last, it runs the upstream GSM8K script on GPUs.

Analogy: GRPO grades the total of three exams on one curve. GDPO grades each exam on its own curve and adds the grades.
A big exam with large marks then cannot drown a small exam. The cost: the size of a reward no longer acts as a weight.

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Upstream code | [NVlabs/GDPO](https://github.com/NVlabs/GDPO/tree/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115), commit `4ad86b4` (2026-05-20). A plain clone in `third_party/GDPO`, not a submodule. License unclear (section 14) |
| Our code | [`advantages.py`](advantages.py) (NumPy), [`advantages_torch.py`](advantages_torch.py) (PyTorch): GRPO, GRPO w/o std, GDPO, GDPO w/o BN, Eq. 8 |
| Tests | 77 tests in [`tests/`](tests/), CPU, about 17 s |
| Collapse count | [`collapse.py`](collapse.py): all 59 points of Figure 3 of the paper, recounted, are equal ([`results/collapse_counts.json`](results/collapse_counts.json)) |
| Robot experiment | [`experiment.py`](experiment.py), [`reach_task.py`](reach_task.py): 6 settings x 4 methods x 20 seeds = 480 runs in 66 s on 8 CPU cores ([`results/reach_experiment.json`](results/reach_experiment.json)) |
| Main finding | GDPO removes the reward scale as a hidden weight. With equal weights, a dense effort cost wins and the arm stops moving. With the weights (1, 0.25, 0.25), GDPO beats GRPO on success by +0.034 [+0.024, +0.043] |
| Paper error | Section 3.1 says GDPO gives non-zero advantages for r1 = (1, 1, 0), r2 = (0, 0, 1). The value is exactly 0 (section 8.3) |
| GPU run | [`slurms/gdpo_gsm8k.sh`](../../slurms/gdpo_gsm8k.sh): upstream TRL GRPO and GDPO on GSM8K, Qwen2.5-1.5B-Instruct, 1 epoch. Smoke job 26181208 and full job 26183138 (4 h 41 min) on 4 x NVIDIA L40S. Job 26188241 scores the models again |
| GSM8K result | The training curves are within 0.033 of the upstream figure. GDPO ends higher on the integer (+0.020) and format (+0.009) rewards. On the test set (greedy), GRPO and GDPO do not differ: correctness 0.725 and 0.723, base 0.567 (section 10.2) |
| Live notebook | [`explore.py`](explore.py), marimo: drag the rewards of 4 rollouts and see both advantages |
| Trained models | [`anatolicvs/qwen2.5-1.5b-gsm8k-grpo-gdpo`](https://huggingface.co/anatolicvs/qwen2.5-1.5b-gsm8k-grpo-gdpo/tree/dadeeea85e89b571dcca1f108b184ed1424b7164) on Hugging Face: folders `grpo/` and `gdpo/`, the final weights of job 26183138 (section 5, "Use the trained models") |
| Course notebook | [`interactive_math/post_training/09_gdpo_multi_reward.py`](../../interactive_math/post_training/09_gdpo_multi_reward.py): collapse, effective weight $`w_k / s_k`$, live GRPO and GDPO training, the gate of Eq. 8 |

### 1.2 Quick reference

All upstream links point to commit `4ad86b4`.

| Part | Upstream lines | Our code |
|---|---|---|
| GDPO advantage, TRL | [`grpo_trainer.py:1222-1250`](https://github.com/NVlabs/GDPO/blob/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115/trl-GDPO/trl-0.18.0-gdpo/trl/trainer/grpo_trainer.py#L1222-L1250) | `advantages.gdpo_advantages`, `advantages_torch.gdpo_advantages` |
| GRPO advantage, TRL | [`grpo_trainer.py:1252-1266`](https://github.com/NVlabs/GDPO/blob/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115/trl-GDPO/trl-0.18.0-gdpo/trl/trainer/grpo_trainer.py#L1252-L1266) | `advantages.grpo_advantages` |
| The switch `apply_gdpo` | [`grpo_config.py:442-447`](https://github.com/NVlabs/GDPO/blob/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115/trl-GDPO/trl-0.18.0-gdpo/trl/trainer/grpo_config.py#L442-L447) | `advantages.advantages(method, ...)` |
| GDPO advantage, verl (2 rewards) | [`ray_trainer.py:175-201`](https://github.com/NVlabs/GDPO/blob/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115/verl-GDPO/verl/trainer/ppo/ray_trainer.py#L175-L201) | `advantages.gdpo_advantages(..., token_counts=...)` |
| Token whitening, verl | [`torch_functional.py:130-136`](https://github.com/NVlabs/GDPO/blob/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115/verl-GDPO/verl/utils/torch_functional.py#L130-L136) | `advantages.batch_normalize(..., token_counts=...)` |
| GSM8K rewards | [`gsm8k.py:100-125`](https://github.com/NVlabs/GDPO/blob/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115/trl-GDPO/open-r1/src/open_r1/gsm8k.py#L100-L125) | Imported, not copied, by [`gsm8k_eval.py`](gsm8k_eval.py) |
| GSM8K recipes | [`gdpo_gsm8k/config.yaml`](https://github.com/NVlabs/GDPO/blob/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115/trl-GDPO/open-r1/recipes/Qwen2.5-1.5B-Instruct/gdpo_gsm8k/config.yaml) | Used unchanged by [`slurms/gdpo_gsm8k.sh`](../../slurms/gdpo_gsm8k.sh) |

### 1.3 Source rule

Each number of our runs comes from a file in [`results/`](results/), a test or a named Slurm job.
Numbers of the paper carry their table, figure or section. Numbers of the upstream code carry the file and line.

## 2. Terms

| Word | Meaning here |
|---|---|
| Rollout | One try of the policy from one start: one completion of a language model, one arm motion |
| Group | The `G` rollouts from the same start (the same prompt) |
| Batch | All groups of one update |
| Reward | One score of a rollout. Here 2 or 3 rewards for each rollout |
| Advantage | The number that multiplies the log-probability gradient of a rollout |
| Group normalization | `(x - group mean) / group std`, Eq. 2 and Eq. 4 |
| Batch normalization (BN) | `(x - batch mean) / batch std` over all rollouts of the batch, Eq. 6. Not the BN layer of a network |
| Collapse | Two different reward groups get the same advantages |
| Distinct advantage group | One class of reward groups with the same sorted advantages (6 decimals) |
| GRPO w/o std | GRPO without the division by the group std (Dr. GRPO) |
| GDPO w/o BN | GDPO without Eq. 6 |

| Symbol | Meaning | Name in the code |
|---|---|---|
| $`r_{k,j}`$ | Reward `k` of rollout `j` in one group | `rewards[b, j, k]` |
| $`w_k`$ | Weight of reward `k` | `weights` |
| $`G`$ | Rollouts in a group | `num_rollouts`, `num_generations` upstream |
| $`n`$ | Number of rewards | `num_rewards` |
| $`\epsilon`$ | Added to a std; upstream TRL uses `1e-4` | `eps` |

## 3. Core Architecture

<p align="center">
  <img src="assets/flow_rl-gdpo-normalization.png" alt="The rewards r_k,j come for B groups, G rollouts and n rewards. GRPO first sums them with weights, r = sum_k w_k r_k (Eq. 1), then normalizes in the group: (r - group mean) / group std (Eq. 2). GDPO first normalizes each reward in its group: (r_k - group mean_k) / group std_k (Eq. 4), then sums the advantages, A_sum = sum_k w_k A_k (Eq. 5, Eq. 7), then normalizes over the batch: (A_sum - batch mean) / (batch std + eps) (Eq. 6). Both feed the clipped objective with the token mean (Eq. 3)." width="820">
</p>

*Read from left to right: GRPO sums first and normalizes once; GDPO normalizes each reward, sums, then normalizes over the batch.*

```math
\text{GRPO:}\quad A_j = \frac{r_j - \operatorname{mean}_g(r)}{\operatorname{std}_g(r)},\qquad r_j = \sum_k w_k\, r_{k,j}
```

```math
\text{GDPO:}\quad A_{k,j} = \frac{r_{k,j} - \operatorname{mean}_g(r_k)}{\operatorname{std}_g(r_k)},\qquad
A^{\text{sum}}_j = \sum_k w_k A_{k,j},\qquad
\hat A_j = \frac{A^{\text{sum}}_j - \operatorname{mean}_{\text{batch}}(A^{\text{sum}})}{\operatorname{std}_{\text{batch}}(A^{\text{sum}}) + \epsilon}
```

Eq. 8 is a reward rule, not an advantage rule: $`\tilde r_k = r_k`$ only if another reward $`r_l \ge t`$, else 0.

Three facts follow from the equations. The tests check each one.

| Fact | Test |
|---|---|
| Each $`A_k`$ has group mean 0. So the batch mean in Eq. 6 is 0, and Eq. 6 only rescales | `test_eq6_mean_subtraction_has_no_effect` |
| GDPO does not change when you scale or shift one reward ($`a r_k + b`$, $`a > 0`$). GRPO changes | `test_gdpo_invariant_to_scale_and_shift_of_each_reward`, `test_grpo_not_invariant_to_scale_of_one_reward` |
| With one reward, GDPO is GRPO followed by Eq. 6. Upstream applies GDPO only for 2 or more rewards (`grpo_trainer.py:1222`) | `test_gdpo_single_reward_is_batch_normalized_grpo` |

## 4. Prerequisites

| Item | Value |
|---|---|
| CPU parts | The pixi environment `pora` of the repository: numpy, scipy, matplotlib, torch (for one test), pytest |
| Notebook | The `interactive_math` environment: marimo, wigglystuff ([`interactive_math/AUTHORING.md`](../../interactive_math/AUTHORING.md)) |
| GPU part | 1, 2, 4 or 8 GPUs with 40 GB or more. A uv environment from [`env/uv.lock`](env/uv.lock) with 219 packages. Main pins: CPython 3.11, torch 2.6.0, vLLM `0.8.5.post1`, transformers 4.52.3, DeepSpeed 0.16.8. [`install_gsm8k_env.sh`](install_gsm8k_env.sh) builds it under `$IMV_DATA/gdpo` |
| Upstream source | `third_party/GDPO` at commit `4ad86b4`. The install script copies it with `git archive` |
| Model and data | `Qwen/Qwen2.5-1.5B-Instruct` revision `989aa79` (Apache-2.0); `openai/gsm8k` config `main`, revision `740312a` (MIT), 7,473 train and 1,319 test questions. Both are public, not gated |

## 5. Quickstart

```bash
# tests, from the repository root (pora environment)
pixi run --frozen -e pora python -m pytest -q reinforcement_learning/gdpo

# the Figure 3 count and the arm experiment
cd reinforcement_learning
pixi run --frozen -e pora python -m gdpo.collapse
pixi run --frozen -e pora python -m gdpo.experiment --workers 8
cd ..

# the notebook (interactive_math environment)
IM=${IMV_DATA:-$HOME/imv_data}/interactive_math
$IM/venv/bin/marimo edit reinforcement_learning/gdpo/explore.py

# GPU: install one time, then a smoke run, then the full run
bash reinforcement_learning/gdpo/install_gsm8k_env.sh
tools/submit.sh --export=ALL,MODE=smoke slurms/gdpo_gsm8k.sh
tools/submit.sh slurms/gdpo_gsm8k.sh
# score the trained models again: also stop at <|endoftext|>, 16 sampled answers (section 10.2)
MODE=eval FROM_JOB=JOBID EXTRA_STOP='<|endoftext|>' SAMPLES=16 SEED_CHECK=1 tools/submit.sh slurms/gdpo_gsm8k.sh
```

Use the trained models without a GPU run. The command pins a Hub commit, and the hashes check each weight file:

```bash
hf download anatolicvs/qwen2.5-1.5b-gsm8k-grpo-gdpo --revision dadeeea85e89b571dcca1f108b184ed1424b7164 --local-dir gdpo_models
sha256sum gdpo_models/grpo/model.safetensors gdpo_models/gdpo/model.safetensors
# 1e605e93a37d3f9e291e5e743dbe493f83453c6db71c27333b97dff14622f393  gdpo_models/grpo/model.safetensors
# c3bf42b75f713f62745eb0de693727b47cae4d1e835dbed3aba1e6f27aad7fc0  gdpo_models/gdpo/model.safetensors
```

The `generation_config.json` of each Hub folder lists both end tokens, `<|im_end|>` and `<|endoftext|>`. So a plain `generate` call matches evaluation B of section 10.2.

`tools/submit.sh` picks the partition from the `# imv-gpu: default` line.
To use another GPU class, set `IMV_GPU_PARTITION_DEFAULT` and `IMV_GPU_CONSTRAINT_DEFAULT` for one call.

## 6. API/Interface

Shapes: rewards `(B, G, n)` or `(B, G)` for one reward. Advantages `(B, G)`. `G < 2` raises `ValueError`.

| Function of `advantages.py` | Equation | Note |
|---|---|---|
| `group_normalize(x, eps, scale, ddof=1)` | Eq. 2, Eq. 4 | Along the last axis. `eps=0`: a group with std 0 gets 0 |
| `batch_normalize(x, eps, token_counts=None)` | Eq. 6 | With `token_counts`: the token-weighted form of verl, `rsqrt(var + 1e-8)` |
| `grpo_advantages(rewards, weights, eps, scale)` | Eq. 1, Eq. 2 | `scale=False` is GRPO w/o std. NaN rewards count as 0 (`nansum`, as upstream) |
| `gdpo_advantages(rewards, weights, eps, batch_norm)` | Eq. 4, 5, 6, 7 | `batch_norm=False` is GDPO w/o BN. NaN as 0 (`nan_to_num`, as upstream) |
| `gdpo_reward_advantages(rewards, eps)` | Eq. 4 | The per-reward advantages `(B, G, n)` |
| `advantages(method, rewards, weights, eps)` | | `method` in `grpo`, `grpo_no_std`, `gdpo`, `gdpo_no_bn` |
| `conditioned_reward(r_k, r_l, threshold)` | Eq. 8 | |
| `distinct_advantage_groups(method, G, n)` | Figure 3 | Counts over all multisets of binary reward tuples |
| `distinct_advantage_groups_bruteforce(method, G, n)` | Figure 3 | Over all $`2^{Gn}`$ ordered assignments; for small cases |
| `gdpo_refines_grpo(G, n)` | | Does GDPO ever merge two GRPO classes? |

`advantages_torch.py` has `group_normalize`, `grpo_advantages` and `gdpo_advantages` with the same defaults.

Default `eps = 1e-4`, as the upstream TRL code (`grpo_trainer.py:1238`, `1248`, `1266`).
All std values are sample std values (`ddof=1`), as `torch.std` upstream.
The paper's toy value 0.7071 for the totals (0, 1) needs `ddof=1`: `ddof=0` gives 1.0 (`test_sample_std_not_population_std`).

## 7. Stage 1: the equations, by hand

The tests in [`tests/test_advantages.py`](tests/test_advantages.py) compare our code with numbers that you can compute on paper.

| Case | Hand value | Test |
|---|---|---|
| Totals (0, 1), (0, 2), (1, 2) in GRPO (Section 2) | $`(-1/\sqrt 2,\ 1/\sqrt 2) = (-0.7071, 0.7071)`$ for all three | `test_grpo_toy_values_figure2` |
| Totals (0, 1) and (0, 2) in GRPO w/o std | (-0.5, 0.5) and (-1.0, 1.0) | `test_grpo_without_std_toy_values_section2` |
| (0, 2) in GDPO (Section 3.1) | $`(-\sqrt 2, \sqrt 2) = (-1.4142, 1.4142)`$ | `test_gdpo_toy_values_figure2` |
| r1 = (1, 0, 0), r2 = (0.5, 0.5, 2), GRPO | sums (1.5, 0.5, 2.0), std $`\sqrt{7/12}`$: $`(1/6, -5/6, 2/3)/\sqrt{7/12}`$ | `test_hand_computed_three_rollouts` |
| The same rewards, GDPO | $`A_1 = (2,-1,-1)/\sqrt3`$, $`A_2 = (-1,-1,2)/\sqrt3`$, sum $`(1,-2,1)/\sqrt3`$ | `test_hand_computed_three_rollouts` |
| TRL epsilon on (0, 1) | $`0.5/(0.70711 + 10^{-4})`$ | `test_trl_epsilon_changes_the_toy_value` |
| Random rewards | Plain Python loops with `statistics.stdev` | `test_against_plain_python_loops` |
| PyTorch version | Equal to NumPy within 1e-12, with NaN and a zero-std group | `test_torch_equals_numpy` |

Edge cases: a group with std 0 gives 0 for every method (`test_zero_std_group_gives_zero_not_nan`).
A NaN reward counts as 0 in both methods. An `inf` reward makes the GRPO group NaN. GDPO stays finite: `nan_to_num` turns `inf` into the largest float (`test_inf_reward_breaks_grpo_but_not_gdpo`).

The verl version of Eq. 6 whitens over tokens, not over rollouts.
With equal lengths it differs from the TRL version only by a Bessel factor.
With unequal lengths it also shifts all advantages (`test_verl_whitening_*`).

## 8. Stage 2: the collapse, counted

### 8.1 The rule

Figure 3 of the paper has no table and no code. [`collapse.py`](collapse.py) reads the plotted points from the vector figure of the arXiv source.
Then it counts again with this rule:

1. A reward group is a multiset of per-rollout tuples of binary rewards. The rollout order does not count.
2. Two groups are in the same class when their sorted advantage vectors agree to 6 decimals.
3. GDPO counts before Eq. 6. No epsilon.

`test_multiset_count_equals_bruteforce` checks the multiset count against all ordered assignments for small `G` and `n`.

### 8.2 Result

![Distinct advantage groups](figures/collapse_counts.png)

| Check | Result ([`results/collapse_counts.json`](results/collapse_counts.json)) |
|---|---|
| Figure 3, all plotted points | 59 of 59 equal |
| GDPO beyond the figure, `n = 2`, `G = 12..16` | 230, 288, 350, 419, 497 |
| GRPO w/o std | $`\binom{G+1}{2}`$ for `n = 2`, $`\binom{n+3}{3}`$ for `G = 4` (`test_grpo_no_std_count_is_triangular`) |
| Does GDPO merge two GRPO classes? | Never, in 10 settings. `G = 11`, `n = 2`: 364 reward groups, GRPO 56 classes, GDPO 186; GDPO splits 46 GRPO classes |

GDPO is a refinement of GRPO here: it only splits classes.
More classes is a count, not a proof of better learning. Section 9 shows a case where the finer signal hurts.

### 8.3 An error in Section 3.1

Section 3.1 gives an example: the total (1, 1, 1) from r1 = (1, 1, 0) and r2 = (0, 0, 1). It says that GDPO "would yield non-zero advantages".
The value is exactly 0. With two binary rewards and a constant total, $`r_2 = c - r_1`$. So $`A_2 = -A_1`$, and the sum is 0.
`collapse.py` checks every group with a constant total for `G = 2..8`: no group gives a non-zero GDPO advantage.
A non-zero value needs 3 or more rewards. Example: 4 rollouts with r1 = (1, 1, 0, 0), r2 = (0, 0, 1, 0), r3 = (0, 0, 0, 1).
All totals are 1, so GRPO gives 0. GDPO gives (-0.134, -0.134, 0.134, 0.134) (`test_three_rewards_constant_total_can_be_nonzero`).

## 9. Stage 3: a robot experiment on CPU cores

### 9.1 The task

[`reach_task.py`](reach_task.py): a planar arm with two links of 0.5 m reaches a target in 10 steps of 0.1 s.
One group is one start pose and one target. The policy runs `G = 8` rollouts from it.

| Reward | Values | Like in the paper |
|---|---|---|
| Success | 1 if the hand ends within 0.03 m of the target | Correctness |
| Speed limit | 1 if no joint moves faster than 3 rad/s in any step | Format |
| Effort | $`-\lambda \sum_t \lVert \dot q_t \rVert^2 \Delta t`$: a negative number with its own scale | Length cost |

The policy: $`\Delta q_t \sim \mathcal N(k_t J^+(q_t) e_t,\ 0.03^2 I)`$ with $`k_t = \operatorname{sigmoid}(\theta_t)`$.
$`J^+`$ is the damped pseudo-inverse of the arm Jacobian, $`e_t`$ the hand error. The 10 numbers $`\theta`$ are the whole policy.
Large gains help success. Small early gains keep the speed limit. Small gains save effort. The rewards pull apart.

One run has 300 updates. Each update uses 16 starts x 8 rollouts and one Adam step with learning rate 0.05.
With one step for each batch, the ratio of Eq. 3 is 1. Then the clipped objective has the plain policy gradient.
The test: 256 new starts x 4 rollouts, the same for every run. 20 seeds, 95 % t-intervals over seeds.
`test_score_function_equals_finite_difference_of_log_prob` checks the gradient of the log-probability.

| Setting | Rewards | Weights |
|---|---|---|
| `scale_0.1`, `scale_1`, `scale_10` | success, limit, effort with $`\lambda`$ = 0.1, 1, 10 | equal |
| `weights` | $`\lambda`$ = 1 | (1, 0.25, 0.25), Eq. 7 |
| `conditioned` | Eq. 8: limit and an efficiency bonus $`e^{-\text{effort}/10}`$ count only on success | equal |
| `binary` | success, limit, effort below 8: three binary rewards, the case of Section 2 | equal |

### 9.2 Result

![Arm reach: test results](figures/reach_experiment.png)

Start policy (all gains 0.3): success 0.344, limit 0.333, effort 19.55. Test means with 95 % intervals over 20 seeds:

| Setting | Method | Success | Speed limit kept | Effort |
|---|---|---|---|---|
| `scale_0.1` | GRPO | 0.664 [0.655, 0.672] | 0.679 [0.675, 0.684] | 7.50 [7.41, 7.59] |
| `scale_0.1` | GRPO w/o std | 0.578 [0.526, 0.630] | 0.524 [0.476, 0.573] | 9.51 [8.62, 10.39] |
| `scale_0.1` | GDPO | 0.001 [0.001, 0.001] | 1.000 [1.000, 1.000] | 0.20 [0.20, 0.20] |
| `scale_1` | GRPO | 0.001 [0.001, 0.001] | 1.000 [1.000, 1.000] | 0.20 [0.20, 0.21] |
| `scale_1` | GDPO | 0.001 [0.001, 0.001] | 1.000 [1.000, 1.000] | 0.20 [0.20, 0.20] |
| `scale_10` | GRPO | 0.001 [0.001, 0.001] | 1.000 [1.000, 1.000] | 0.20 [0.20, 0.20] |
| `scale_10` | GDPO | 0.001 [0.001, 0.001] | 1.000 [1.000, 1.000] | 0.20 [0.20, 0.20] |
| `weights` | GRPO | 0.645 [0.635, 0.655] | 0.672 [0.667, 0.678] | 7.59 [7.37, 7.80] |
| `weights` | GRPO w/o std | 0.397 [0.307, 0.487] | 0.542 [0.493, 0.591] | 9.44 [7.56, 11.32] |
| `weights` | GDPO | 0.679 [0.673, 0.685] | 0.672 [0.666, 0.679] | 7.81 [7.63, 8.00] |
| `weights` | GDPO w/o BN | 0.682 [0.676, 0.688] | 0.677 [0.671, 0.683] | 7.81 [7.62, 8.00] |
| `conditioned` | GRPO | 0.702 [0.695, 0.709] | 0.655 [0.642, 0.667] | 8.58 [8.25, 8.90] |
| `conditioned` | GDPO | 0.703 [0.697, 0.709] | 0.640 [0.627, 0.653] | 8.44 [8.16, 8.72] |
| `binary` | GRPO | 0.716 [0.709, 0.722] | 0.611 [0.590, 0.632] | 9.75 [9.20, 10.30] |
| `binary` | GRPO w/o std | 0.713 [0.710, 0.715] | 0.651 [0.636, 0.666] | 9.05 [8.65, 9.46] |
| `binary` | GDPO | 0.709 [0.703, 0.715] | 0.649 [0.635, 0.663] | 9.12 [8.59, 9.64] |

Paired differences over the same 20 seeds (all rows in `summary.*.minus_grpo_paired` and `minus_gdpo_no_bn_paired`):

| Setting | Difference | Success | Speed limit kept | Effort |
|---|---|---|---|---|
| `weights` | GDPO - GRPO | +0.034 [+0.024, +0.043] | +0.000 [-0.007, +0.007] | +0.22 [+0.08, +0.36] |
| `weights` | GDPO - GDPO w/o BN | -0.003 [-0.009, +0.003] | -0.005 [-0.009, +0.000] | -0.00 [-0.20, +0.19] |
| `conditioned` | GDPO - GRPO | +0.001 [-0.003, +0.006] | -0.015 [-0.028, -0.001] | -0.14 [-0.51, +0.23] |
| `binary` | GDPO - GRPO | -0.007 [-0.012, -0.002] | +0.038 [+0.024, +0.052] | -0.63 [-1.26, -0.01] |
| `binary` | GDPO - GDPO w/o BN | -0.001 [-0.004, +0.003] | -0.006 [-0.016, +0.004] | +0.11 [-0.48, +0.70] |

![Arm reach: training curves](figures/reach_curves.png)

### 9.3 What the numbers show

1. **The scale trap.** With equal weights, GDPO stops the arm at every effort scale: success 0.001, effort 0.20. The effort cost has a spread in every group, and GDPO gives it the same unit size as success. The gradient of "move less" wins. GRPO stops the arm at $`\lambda`$ = 1 and 10 for the same reason. At $`\lambda`$ = 0.1 the effort numbers are small, so the sum follows success: 0.664.
2. **Explicit weights fix it, and then GDPO helps.** With (1, 0.25, 0.25), GDPO reaches success 0.679 against 0.645 for GRPO with the same weights. The limit is equal. The effort is 0.22 higher: GDPO trades a little effort for success.
3. **Three binary rewards (the case of the paper).** GDPO keeps the speed limit more often (+0.038) and uses less effort (-0.63). It loses a little success (-0.007). GRPO w/o std gives almost the same result as GDPO here.
4. **Eq. 6 has no measurable effect.** Every paired interval of GDPO against GDPO w/o BN contains 0 in the settings that learn. Adam divides each gradient by its running size, so one batch-wide scale changes little. The paper's Figure 8 (Appendix A) shows one failed run without Eq. 6. In our runs, the lowest success of GDPO w/o BN is 0.660 (`weights`), 0.688 (`conditioned`) and 0.676 (`binary`): no failure.
5. **GRPO w/o std is unstable with the continuous effort reward.** In `scale_0.1` and `weights` its intervals are 6 to 11 times as wide as the GRPO intervals. One `weights` seed ends at success 0.073. With binary or conditioned rewards it is as stable as the others. The paper sees a failure on the format reward (Table 2).
6. **The conditioned reward (Eq. 8)** brings all methods to success 0.70 to 0.72. GDPO keeps the limit slightly less often than GRPO (-0.015).

The lesson for a robot reward: GDPO makes each reward count the same unless you set weights. Choose the weights on purpose.

## 10. Stage 4: the upstream GSM8K run on GPUs

### 10.1 What runs

[`slurms/gdpo_gsm8k.sh`](../../slurms/gdpo_gsm8k.sh) runs the upstream script `open_r1/gsm8k.py` with the upstream recipes, unchanged.
Then it scores the base model and both trained models on the GSM8K test split with [`gsm8k_eval.py`](gsm8k_eval.py).
The three evaluations run in parallel, one process for each GPU.
[`gsm8k_report.py`](gsm8k_report.py) writes the result files and the figure.
During the job, `nvidia-smi` writes the use of each GPU every 30 s to `gpu_util.csv` in the run folder.
`MODE=eval FROM_JOB=JOBID` scores the models of an earlier run again, without training.

| Setting | Upstream | This run | Source |
|---|---|---|---|
| Model | Qwen2.5-1.5B-Instruct | The same, revision `989aa79` | `config.yaml:2` |
| Data | GSM8K train, 1 epoch | The same, 7,473 questions | `gsm8k.py:86-97` |
| Rewards | correctness, int, format; weights 1 | The same | `gsm8k.py:100-125` |
| GPUs | 8 x A100, "about an hour" (`trl-GDPO/README.md:41`) | 4 x L40S (46 GB) | `zero3.yaml:16` |
| Completions per optimizer step | 8 GPUs x 16 x 4 accumulation = 512 (32 prompts x 16) | 4 x 16 x 8 = 512 | `config.yaml:15,31,36` |
| Learning rate | 5e-6, cosine, warmup 0.1 | The same | `config.yaml:21,27,47` |
| Seed | 42 | The same | `config.yaml:46` |
| Generation | vLLM colocate, temperature 1.0, max 1024 tokens | The same | `run_gsm8k_gdpo.sh`, `grpo_config.py:294` |
| Loss | `bnpo`, beta 0.04, epsilon 0.2, 1 iteration | The same (TRL defaults) | `grpo_config.py:405-460` |
| Logging | wandb online | wandb offline | |

### 10.2 Result

![GSM8K training rewards of GRPO and GDPO, with the end values of the upstream README figure](figures/gsm8k_rewards.png)

**Run.** Job 26183138 ran all 6 stages with exit code 0 in 4 h 41 min on 4 x L40S.
Each training run took 2 h 14 min: 233 optimizer steps of 512 completions, about 34 s for each step.
The upstream README gives "about an hour" on 8 x A100.
We sampled `nvidia-smi` during the last 3 h 47 min. Each of the 4 GPUs had a mean use of 87 to 90 %. Each used 39 to 42 GB of its 46 GB.
In this job the three evaluations ran one after the other on GPU 0 (13 min). The script now runs them in parallel.

**Training curves.** Each value is the mean over the 512 completions of one step.
"End" is the mean of the last 10 steps, the end labels of the figure.
We read the upstream values by eye from the upstream README figure, +- 0.01.

| Reward | Step 1, both runs | GRPO end | GDPO end | GDPO - GRPO | Upstream GRPO end | Upstream GDPO end | Upstream GDPO - GRPO |
|---|---|---|---|---|---|---|---|
| Correctness | 0.344 | 0.669 | 0.672 | +0.003 | 0.68 | 0.705 | +0.025 |
| Integer | 0.713 | 0.959 | 0.979 | +0.020 | 0.945 | 0.975 | +0.030 |
| Format | 0.193 | 0.947 | 0.956 | +0.009 | 0.95 | 0.96 | +0.010 |

1. Our end values are within 0.033 of the upstream end values. The largest difference is the GDPO correctness: 0.672 against 0.705.
2. GDPO ends higher than GRPO on the integer reward and on the format reward, as in the upstream figure.
3. The correctness gap of the upstream figure (+0.025) does not show in our run (+0.003).
4. The 10-step mean of the GRPO integer reward falls from 0.939 at step 92 to 0.777 at step 110. It is above 0.93 again at step 142. The GDPO integer reward stays above 0.918 after step 80.
5. GDPO gets a format reward of 0.9 (10-step mean) at step 116, GRPO at step 134.
6. The KL term is large in both runs: 8.8 as the mean of the last 20 steps. GRPO has a peak of 411 at step 32, GDPO a peak of 38 at step 42. The KL mean includes the padding positions (section 10.3).

There is one run for each method. One run cannot separate the method from the spread between runs.

**Test set.** 1,319 questions, the chat template, at most 1024 new tokens. Greedy decoding gives one answer for each question.
All intervals are 95 % normal intervals. We ran two evaluations of the same three models:

| Evaluation | Job | GPU | An answer ends at | Sampled answers for each question |
|---|---|---|---|---|
| A | 26183138 | 4 x L40S | the end tokens in the `generation_config.json` of each model | 4, one vLLM seed for all questions |
| B | 26188241 | 2 x H100 NVL | the same tokens, and `<\|endoftext\|>` (`--extra-stop`) | 16, one seed for each answer |

Evaluation A puts GDPO at a disadvantage. The GDPO model ends 68 % of its greedy answers with `<|endoftext|>`.
Its saved `generation_config.json` does not list that token (section 10.3, fact 3).
So in evaluation A, 61 % of the GDPO answers continue to 1024 tokens. Evaluation B is the fair comparison.
Evaluation B took 7 min 17 s, two evaluations at a time, one for each GPU. The mean GPU use was 43 and 52 %, with 54 and 60 GB of 94 GB.
The vLLM start (compile and graph capture) takes 30 to 60 s of the 3.5 min of each evaluation.

Greedy answers, evaluation B ([`results/reeval/gsm8k_reproduction.json`](results/reeval/gsm8k_reproduction.json)):

| Model | Correctness | Integer | Format | All three |
|---|---|---|---|---|
| Base | 0.567 [0.540, 0.594] | 0.789 [0.766, 0.811] | 0.202 [0.181, 0.224] | 0.147 |
| GRPO | 0.725 [0.701, 0.749] | 0.974 [0.965, 0.982] | 0.992 [0.987, 0.997] | 0.723 |
| GDPO | 0.723 [0.698, 0.747] | 0.981 [0.974, 0.988] | 0.995 [0.991, 0.999] | 0.722 |

Paired differences on the same 1,319 questions (greedy, evaluation B), with the exact McNemar test:

| Reward | GDPO - GRPO | Questions that only GDPO passes | Questions that only GRPO passes | p |
|---|---|---|---|---|
| Correctness | -0.002 [-0.024, +0.019] | 104 | 107 | 0.89 |
| Integer | +0.008 [-0.002, +0.017] | 26 | 16 | 0.16 |
| Format | +0.003 [-0.003, +0.009] | 9 | 5 | 0.42 |

1. Both trained models beat the base model on correctness by about 0.16. GRPO: +0.158 [+0.130, +0.185]. GDPO: +0.155 [+0.127, +0.184]. Both p-values are below 1e-24.
2. On the test set, GDPO and GRPO do not differ on any of the three rewards.

Sampled answers at temperature 1.0, evaluation B, 16 answers for each question. The interval uses the question as the unit:

| Model | Correctness | Integer | Format |
|---|---|---|---|
| Base | 0.326 [0.314, 0.338] | 0.631 [0.622, 0.639] | 0.197 [0.191, 0.204] |
| GRPO | 0.576 [0.558, 0.593] | 0.936 [0.930, 0.941] | 0.954 [0.951, 0.957] |
| GDPO | 0.590 [0.572, 0.608] | 0.966 [0.962, 0.970] | 0.924 [0.920, 0.928] |

GDPO samples get a higher integer reward (+0.030) and a lower format reward (-0.030) than GRPO samples. Their correctness intervals overlap.

**Three traps of the evaluation.**

1. End token. Evaluation A, greedy ([`results/gsm8k_reproduction.json`](results/gsm8k_reproduction.json)): GRPO 0.714 / 0.973 / 0.994, GDPO 0.723 / 0.979 / 0.948 (correctness / integer / format).
   There, GDPO - GRPO on format is -0.045 [-0.058, -0.033] (7 against 67 questions, p = 2e-13).
   This difference comes from the end token, not from the training. Evaluation B removes it.
2. Shared seeds. With one seed for a request, vLLM 0.8.5 gives answer i of every question the seed `seed + i` (`vllm/v1/engine/parallel_sampling.py`, `_get_child_sampling_params`).
   Then all 1,319 questions share 16 random streams. Evaluation B runs the base model both ways on the same GPU (`SEED_CHECK=1`).
   The mean correctness of answer i over all questions:

   | Seeds | Mean | Lowest answer i | Highest answer i | Standard deviation over i |
   |---|---|---|---|---|
   | One for each answer | 0.326 | 0.312 | 0.341 | 0.010 |
   | One for all questions | 0.310 | 0.067 | 0.415 | 0.115 |

   With shared seeds, the mean depends on a few random streams. A scratch run on one GPU gave 0.236 with 4 answers and 0.310 with 16 answers.
   The interval of each value was about +- 0.012, so the intervals were false. [`gsm8k_eval.py`](gsm8k_eval.py) now gives each answer its own seed.
3. GPU type. Evaluations A and B score the same models with greedy decoding. The pass or fail of a question still agrees for only 92 to 95 % of the questions.
   The GPU type and the batch change the bf16 numbers. An earlier run of evaluation B on 4 x H200 (job 26188078) gave a GDPO - GRPO integer difference of +0.011. Its p-value was 0.049.
   On the H100 NVL, the same comparison gives p = 0.16. A p-value near 0.05 from one evaluation is not a result.

### 10.3 Three facts of the upstream code that the paper does not state

1. The prompt that vLLM sees has no chat markers. The truncation block re-decodes the prompt with `skip_special_tokens=True` ([`grpo_trainer.py:1018-1025`](https://github.com/NVlabs/GDPO/blob/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115/trl-GDPO/trl-0.18.0-gdpo/trl/trainer/grpo_trainer.py#L1018-L1025), comment "I added this"). So `<|im_start|>` and `<|im_end|>` leave the text. The policy loss uses the token ids with the markers.
2. TRL finds the end of a completion only at `<|im_end|>` ([`grpo_trainer.py:1128`](https://github.com/NVlabs/GDPO/blob/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115/trl-GDPO/trl-0.18.0-gdpo/trl/trainer/grpo_trainer.py#L1128)). vLLM also stops at `<|endoftext|>`. That token is the second end token of the base model and also the padding token. Without chat markers, the model ends its answers with `<|endoftext|>`. In both full runs, `completions/clipped_ratio` is 0.992 or more at all 233 steps. But at the end, the padded completions have only about 620 tokens ([`results/gsm8k_reproduction.json`](results/gsm8k_reproduction.json)). TRL does not see the end: the loss mask covers the padding after each answer.
3. Before it saves the model, `gsm8k.py` sets `eos_token_id` to the tokenizer value `<|im_end|>` only ([`gsm8k.py:226`](https://github.com/NVlabs/GDPO/blob/4ad86b4fbfc5db594f3a2750ff9c39fdc8ee6115/trl-GDPO/open-r1/src/open_r1/gsm8k.py#L226)). The trained GDPO model ends 68 % of its greedy test answers with `<|endoftext|>`. The trained GRPO model ends 99 % with `<|im_end|>`. So vLLM stops the GDPO answers at their end only with `--extra-stop '<|endoftext|>'` (evaluation B in section 10.2).

The three facts apply to GRPO and GDPO in the same way. We keep them: the task is to run the upstream code unchanged.

## 11. Verification

| Check | Command | Result |
|---|---|---|
| Tests | `pixi run --frozen -e pora python -m pytest -q reinforcement_learning/gdpo` | 77 passed, about 17 s |
| Figure 3 | `python -m gdpo.collapse` | 59 of 59 points equal; the decoded points equal `PAPER_FIGURE3` (`--decode`) |
| Arm experiment | `python -m gdpo.experiment --workers 8` | 480 runs, 66 s. Deterministic: the same seeds give the same file |
| Notebook | `interactive_math/check.py --drag reinforcement_learning/gdpo/explore.py` | 7 times PASS: script, lint, 5 tests, structure, labels, prose, 13 of 13 drags |
| GPU smoke | `tools/submit.sh --export=ALL,MODE=smoke slurms/gdpo_gsm8k.sh` | Job 26181208: all 6 stages exit 0 in 11 min 23 s |
| GPU full | `tools/submit.sh slurms/gdpo_gsm8k.sh` | Job 26183138: all 6 stages exit 0 in 4 h 41 min; 233 steps for each method |
| GPU evaluation B | `MODE=eval FROM_JOB=26183138 EXTRA_STOP='<\|endoftext\|>' SAMPLES=16 SEED_CHECK=1 tools/submit.sh slurms/gdpo_gsm8k.sh` | Job 26188241: all 5 stages exit 0 in 7 min 17 s on 2 x H100 NVL |

## 12. Paper against ours

| Claim of the paper | Paper evidence | Our evidence |
|---|---|---|
| GRPO collapses reward groups (Section 2) | Figures 2, 3 | Recounted exactly: 59 of 59 points |
| GDPO gives non-zero advantages for r1 = (1,1,0), r2 = (0,0,1) (Section 3.1) | Text | False: exactly 0 (section 8.3) |
| GDPO is better than GRPO for several rewards | Tables 1-5 | Arm, explicit weights: success +0.034. Binary rewards: speed limit +0.038, success -0.007. Equal weights with a dense reward: the arm stops |
| GDPO beats GRPO "across all settings" (Conclusion) | Tables 1-5 | Not in every cell. GRPO is better for DeepSeek-R1-7B on MATH (94.1 vs 93.9) and Olympiad (60.2 vs 59.7, Table 3). It is better for Qwen3-4B on AMC (85.2 vs 84.3). It is better with 3 coding rewards on Apps (68.1 vs 67.8, Table 5) |
| Training needs Eq. 6 for stability (Appendix A) | Figure 8: two runs | No measurable effect in 120 paired runs of the arm (section 9.3) |
| GRPO w/o std fails on format (Table 2) | 5 runs, format 0 % | Unstable in the arm too: wide intervals, worst success with weights |
| Weights alone do not set priorities; Eq. 8 helps (Section 4.2.1) | Figure 6, Table 4 | Arm: weights did set the priority. Eq. 8 helped GRPO and GDPO equally |
| AIME gain of 6.7 % for DeepSeek-R1-1.5B (Section 4.2 text) | Table 3 | Table 3 gives 29.4 - 23.1 = 6.3 points; the introduction also says 6.3 |
| GDPO beats GRPO on GSM8K (upstream README only) | Figure `imgs/gsm8k_gdpo.png`, training rewards, no table | Training: the same sign for the integer and format rewards; the correctness gap (+0.025) is +0.003 in our run. Test set, greedy: no difference on any reward (section 10.2) |

The paper reports single runs for math and coding, and 5-run means without intervals for tool calling.

## 13. What is from upstream and what is ours

| Part | Origin |
|---|---|
| `advantages.py`, `advantages_torch.py`, `collapse.py`, `reach_task.py`, `experiment.py`, `explore.py`, all tests | Ours, written from the equations of the paper. We copy no upstream function |
| `PAPER_FIGURE3` in `collapse.py` | Numbers read from Figure 3 of the arXiv source (CC BY 4.0) |
| `gsm8k_eval.py` | Ours. It imports the prompt and the three reward functions from the installed upstream `open_r1.gsm8k` at run time. The upstream recipe has no test evaluation |
| `gsm8k_report.py`, `install_gsm8k_env.sh`, `env/`, `slurms/gdpo_gsm8k.sh` | Ours. They run the upstream code unchanged from a `git archive` copy |
| `README_FIGURE` in `gsm8k_report.py` | End values read by eye from `imgs/gsm8k_gdpo.png` of the upstream README, +- 0.01 |

## 14. Licenses

| Item | License |
|---|---|
| Our code in this folder | Apache-2.0, the license of this repository |
| Paper arXiv 2601.05242 | CC BY 4.0 (arXiv listing) |
| Upstream code `NVlabs/GDPO` | Unclear. `LICENSE` is Apache-2.0, added in commit `0675950` (2026-01-05), and the GitHub API reports `apache-2.0`. But `README.md:193-196` says "NVIDIA Source Code License-NC". We copy no upstream code. We run it unchanged from a local copy outside the repository. `third_party/GDPO` is not in git |
| Qwen2.5-1.5B-Instruct | Apache-2.0 (Hugging Face model card) |
| GSM8K | MIT (Hugging Face dataset card) |

## 15. Sources

| Source | Used for |
|---|---|
| S.-Y. Liu et al., arXiv 2601.05242 v1: Sections 2, 3, 4, Appendix A; Eq. 1-8; Figures 2, 3, 8; Tables 1-5 | Equations, claims, numbers |
| `NVlabs/GDPO` at commit `4ad86b4`: `README.md`, `trl-GDPO/`, `verl-GDPO/`, `nemo_rl-GDPO/` | Code facts with file and line |
| Z. Liu et al., "Understanding R1-Zero-Like Training: A Critical Perspective" (Dr. GRPO), arXiv 2503.20783 | GRPO w/o std |
| Z. Shao et al., "DeepSeekMath", arXiv 2402.03300 | GRPO |
