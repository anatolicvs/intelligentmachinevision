# RL Post-Training of a Small VLA in MuJoCo: GRPO, GDPO and an Asynchronous Actor-Learner

The Nemotron-VLA lesson ([`../nemotron_vla/`](../nemotron_vla/README.md)) trained a small VLA on SO-101 demonstrations.
That supervised policy (SFT) lifts the cube in 40 of 40 episodes, but it ignores the side in the instruction.
This lesson asks one question: can reward-driven post-training teach the side choice that SFT missed?
The policy samples its own rollouts in MuJoCo. Three binary rewards score each rollout.
GRPO or GDPO turns the rewards into advantages, and a PPO update changes the 3.37 M trainable weights.
RADIO and the stored Nemotron text vectors stay frozen.
One Slurm job runs everything on one node: Ray env actors, a batched GPU inference actor and a GPU learner.

## 1. Overview

### 1.1 Flow of one job

<p align="center">
  <img src="assets/flow_vla-rl-post-training-job.png" alt="check: the tests, the pins and the GPUs. bench: the RADIO precision, then sync twice, async, and async with a killed env actor. repeat: sync twice in FP32 and twice in TF32, with a hash of each step. batching: the batch wait and 32 env actors. train: GRPO and GDPO for seeds 0 and 1, 32 rollouts per update. scale: 32, 64 and 96 env actors per GPU. more: GRPO and GDPO with 64 rollouts per update. eval: the deploy protocol of the Nemotron-VLA lesson for the start policy and every exported policy. report: summary.json, figures, videos and the README tables." width="820">
</p>

*Read the top row from left to right, then the lower row from right to left.*

Each stage runs its RL runs in parallel, one run on each GPU. The env actors of a stage share the cores of the node.

### 1.2 Source rule

Each number in this file comes from [`results/summary.json`](results/summary.json) or from a file in [`results/`](results/).
`report.py --readme README.md` writes the tables between the `table` markers from that file.
The text around the tables quotes the same file.

## 2. Terms

| Term | Meaning here |
|---|---|
| SFT policy | The checkpoint `so101_state.pt` of the Nemotron-VLA lesson: trained on PPO-expert demonstrations |
| Rollout | One episode of 300 control steps (6 s) that the policy samples itself, with exploration noise |
| Group | G = 8 rollouts with the same reset seed, goal and instruction |
| Batch | The rollouts of one update: 4 groups = 32 rollouts = 9,600 env steps |
| Chain | The 21 states of one diffusion sampling: start noise, 19 noisy states, action |
| Behavior policy (mu) | The weights that sampled a rollout. Each sample stores their version number |
| Staleness | Learner version minus behavior version of a sample at the update |
| Env actor | A Ray actor with one CPU MuJoCo scene (`so101_sim.Scene`) |
| Inference actor | A Ray actor on the GPU: RADIO and the chain policy for a batch of requests |
| Learner | A Ray actor on the GPU: the PPO update; it never runs RADIO |
| Sync mode | All env actors of a round wait for one batched GPU call (lockstep); the learner waits for the full batch |
| Async mode | Env actors ask and continue on their own; dynamic batching; rollouts go on while the learner updates |
| Deploy protocol | `so101_sim.py deploy` of the Nemotron-VLA lesson: 20 episodes for each goal and instruction set, seeds 10000 + i, no exploration noise |
| Paraphrase | The second instruction set. RL never trains on it: it is a test of transfer |

## 3. Core Architecture

### 3.1 Actors and data flow

<p align="center">
  <img src="assets/flow_vla-rl-post-training-actors.png" alt="On the CPU, Ray env actors (EnvWorker 0 to N-1, each a so101_sim.Scene in the Playground environment) send images, state and noise to the InferenceActor on the GPU (RADIO in TF32 and the chain policy, dynamic or lockstep batching). It returns the action, the chain, the log-prob and the version. Each env worker sends its episode (rewards and arrays in the object store) to the driver (run.py: groups, advantages, metrics on a port). The driver gives the advantages and the episode references to the learner (decoupled PPO on the chains) on the GPU. The learner returns weights v+1, and the driver calls set_weights(v+1) on the InferenceActor." width="870">
</p>

*Read the arrows round the square: observations to the InferenceActor and actions back, episodes to the driver, advantages to the learner, and new weights back through the driver.*

| Part | File | Does |
|---|---|---|
| Chain policy | [`chain.py`](chain.py) | Samples the full denoising chain with its log-probability; scores a stored chain under new weights |
| Rewards | [`rewards.py`](rewards.py) | `r_lift`, `r_side`, `r_place` from the end state of a rollout |
| Advantages, loss | [`algorithms.py`](algorithms.py) | GRPO, GDPO, the collapse count, the DPPO clip schedule, decoupled PPO with truncated importance weights |
| Env actor | [`env_worker.py`](env_worker.py) | One scene; one episode as a sequence of inference requests; stores RADIO features, not images |
| Inference actor | [`inference.py`](inference.py) | RADIO and the chain for a batch; dynamic or lockstep batching; versioned weights |
| Learner | [`learner.py`](learner.py) | Recomputes `log pi_prox`; staleness for each sample; Adam; KL stop; exports a checkpoint for `serve.py` |
| Driver | [`run.py`](run.py) | Ray start, episode plan, groups, advantages, weight broadcast, fault test, Prometheus, resume |
| Metrics | [`metrics.py`](metrics.py) | Prometheus text endpoint on 127.0.0.1 (`prometheus_client`) |
| Report | [`report.py`](report.py) | `summary.json`, figures, videos, the tables of this file |
| Precision check | [`precision.py`](precision.py) | RADIO in FP32, TF32 and BF16: speed, feature error, action change |
| Repeat check | [`repeat.py`](repeat.py) | Two runs compared episode by episode and step by step |
| Single-process deploy | [`evaluate.py`](evaluate.py) | The deploy protocol without the TCP hop, for the Kaggle notebook |
| Hub staging | [`stage_hub.py`](stage_hub.py) | The upload folder: safetensors, config, RL record, model card |

### 3.2 The chain policy and its log-probability

Upstream samples an action with T = 20 reverse DDPM steps (`models.py`, lines 408 to 435).
Each step with noise is a Gaussian transition, so the chain has an exact density (DPPO, arXiv 2409.00588):

```math
\log \pi_\theta(\text{chain} \mid c) = \sum_{j=1}^{T} \log \mathcal{N}\big(x_j;\ \mu_\theta(x_{j-1}, k_j, c),\ \sigma_{k_j}^2 I\big), \qquad \sigma_k = \max(\sqrt{\beta_k},\ \sigma_{\min})
```

The mean is the upstream step: $`\mu = \sqrt{\alpha_k}\,\hat{x}_0`$ for k > 0 and $`\mu = \hat{x}_0`$ for k = 0, with $`\hat{x}_0 = (x - \sqrt{1-\bar\alpha_k}\,\epsilon_\theta(x,k,c)) / \sqrt{\bar\alpha_k}`$.
As in DPPO, $`\sigma_{\min} = 0.1`$, and the last step (k = 0) also gets noise with $`\sigma_{\min}`$.
$`\sqrt{\beta_k} > 0.1`$ only for k of 10 or more, so the floor adds exploration in the last 10 steps.
`tests/test_policy.py` checks the density on a hand-computed T = 2 chain.
With $`\sigma_{\min} = 0`$ the sampler gives the upstream action, bit for bit.

### 3.3 Rewards

| Reward | Value 1 when | Source |
|---|---|---|
| `r_lift` | The cube centre is higher than 5 cm at the last step | `rewards.py`, `pins.LIFT_HEIGHT` |
| `r_side` | The goal nearest to the cube is the named goal | `so101_sim.Scene.outcome()["nearest"]` |
| `r_place` | The cube centre is within 5 cm of the named goal (the success of the deploy protocol) | `outcome()["success"]` |

Only five reward vectors can occur: (0,0,0), (0,1,0), (1,0,0), (1,1,0) and (1,1,1).

### 3.4 Advantages: GRPO and GDPO

GRPO (Shao et al., arXiv 2402.03300) sums the rewards and normalizes the sum in each group of G rollouts:

```math
R = \textstyle\sum_k r_k, \qquad A^{\text{GRPO}} = \frac{R - \operatorname{mean}_{\text{group}}(R)}{\operatorname{std}_{\text{group}}(R) + \epsilon}
```

GDPO (Liu et al., arXiv 2601.05242, Eq. 4 to 7) normalizes each reward in its group.
Then it sums the results and normalizes the sum over the batch:

```math
A_k = \frac{r_k - \operatorname{mean}_{\text{group}}(r_k)}{\operatorname{std}_{\text{group}}(r_k) + \epsilon}, \qquad A^{\text{GDPO}} = \frac{\sum_k A_k - \operatorname{mean}_{\text{batch}}}{\operatorname{std}_{\text{batch}} + \epsilon}
```

Both use the sample standard deviation and $`\epsilon = 10^{-4}`$. A group with equal rewards gives advantage 0.
GRPO gives (1,0,0) and (0,1,0) the same advantage: both sums are 1.
GDPO separates them when `r_lift` and `r_side` have different spreads in the group.
In a symmetric group GDPO merges them too: `tests/test_algorithms.py` holds both cases.
The code is ours, from the equations. It copies no file of `NVlabs/GDPO`.

### 3.5 The update: decoupled PPO on the chain

In the async mode an env actor can sample with weights that are one version old.
Decoupled PPO (Hilton et al., arXiv 2110.00641) separates the proximal policy from the behavior policy.
A V-trace weight (Espeholt et al., arXiv 1802.01561) truncated at 1 corrects for the lag:

```math
L = -\,\mathbb{E}\Big[\min\big(\tfrac{\pi_{\text{prox}}}{\mu}, 1\big)\, \min\big(r A,\ \operatorname{clip}(r, 1-\varepsilon_j, 1+\varepsilon_j) A\big)\Big], \qquad r = \frac{\pi_\theta}{\pi_{\text{prox}}}
```

Each denoising transition is one action with its own ratio, as in DPPO.
The clip $`\varepsilon_j`$ grows from $`10^{-3}`$ at the first transition to 0.1 at the last one (DPPO rate 3).
For on-policy samples $`\pi_{\text{prox}} = \mu`$, the weight is 1, and $`L`$ is the PPO-clip loss.
One update: 4 epochs, 8 minibatches, Adam with learning rate 3e-5 and gradient-norm clip 1.
The epochs stop when the mean KL exceeds 0.05.
`pins.py` holds every setting. GRPO and GDPO runs differ only in the advantage function.

### 3.6 Asynchrony, staleness and weight versions

The driver lets the env actors start the rollouts of update n + 1 while the learner computes update n.
A bound keeps the lag at one version: the driver starts at most (updates started + 1) x 4 groups.
After each update the driver sends the new weights to the inference actor with a version number.
The learner records the staleness of each sample and checks the behavior log-probabilities of fresh samples.

The sync mode runs the same code in lockstep: the inference actor computes when every active env actor has asked.
It sorts the requests by worker number, so the batches are equal in each run.
Two sync runs must then give the same SHA-256 digest of physics, chains and weights. Section 6.7 tests this.

### 3.7 RADIO precision in the rollouts

The rollouts run RADIO with TF32 tensor cores. The chain policy and the learner stay in FP32.
The deploy protocol keeps FP32, one image for each call, as in the Nemotron-VLA lesson.
[`precision.py`](precision.py) measures speed and difference on 64 demonstration frames (both cameras) in each job.
The reference is FP32 with one image for each call. The last column is the scale: the spread of the action over 8 noise draws.

<!-- table:precision -->
| RADIO matmul precision | ms per image (batch 64) | Feature error: mean, max (relative) | Action change: mean, max | Action spread over 8 noise draws |
|---|---|---|---|---|
| FP32, one image for each call (deploy protocol) | 6.30 | 0 | 0 | 0.149 |
| FP32, batch 64 | 1.26 | 1.9e-06, 3.0e-06 | 1.2e-07, 1.2e-06 | - |
| TF32, batch 64 | 0.66 | 6.9e-04, 1.2e-03 | 4.6e-05, 3.6e-04 | - |
| BF16, batch 64 | 0.38 | 1.0e-02, 1.5e-02 | 6.6e-04, 6.1e-03 | - |
<!-- /table:precision -->

## 4. Prerequisites

| Item | Value |
|---|---|
| Nemotron-VLA lesson | Environments, model files and checkpoints of `slurms/nemotron_vla.sh` in `$NEMOTRON_VLA_ROOT` (default `$IMV_DATA/nemotron_vla`) |
| Two overlay environments | `bash vla/rl_post_training/install_env.sh`. It installs Ray 2.61.0 and prometheus-client 0.26.0 from hash-locked files in `env/`. One overlay extends the lesson environment, one the Playground environment |
| GPU node | One node with 4 GPUs of compute capability 8.0 or newer. The job uses all GPUs and cores |
| Python | `env -u PYTHONPATH PYTHONNOUSERSITE=1` for every command |

## 5. Quickstart

From the repository root:

```bash
# 1. The two Ray overlay environments, one time (internet)
bash vla/rl_post_training/install_env.sh

# 2. Unit tests (CPU, seconds)
RL=${RL_POST_TRAINING_ROOT:-${NEMOTRON_VLA_ROOT:-$IMV_DATA/nemotron_vla}/rl_post_training}
env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD $RL/venv_policy/bin/python -m pytest -q vla/rl_post_training

# 3. A small run of all stages (minutes)
sbatch --export=ALL,SMOKE=1,RUN=smoke slurms/rl_post_training.sh

# 4. The full run
sbatch slurms/rl_post_training.sh

# 5. Only the evaluation and the report again
sbatch --export=ALL,STAGES="eval report" slurms/rl_post_training.sh
```

## 6. Results

Slurm 26184746 ran the bench stage and the train stage on 4 L40S GPUs. The train stage has four runs:
GRPO and GDPO with the seeds 0 and 1, 200 updates of 32 rollouts.
Slurm 26188266 ran the scale stage, the more stage and the evaluation of all policies.
The more stage has four runs with seed 0 and 150 updates of 64 rollouts.
They train GRPO and GDPO with the learning rates 3e-5 and 3e-4.
Their names contain `b64`, and `lr10` for the learning rate 3e-4.

### 6.1 Success under the deploy protocol

The deploy protocol runs 20 episodes for each goal and each instruction set, without exploration noise.
The intervals are 95 % Wilson intervals. RL never saw the paraphrases.

<!-- table:success -->
| Policy | Train: left | Train: right | Train: all (95 % Wilson) | Paraphrase: left | Paraphrase: right | Paraphrase: all (95 % Wilson) |
|---|---|---|---|---|---|---|
| PPO expert, state with goal (reference) | 20/20 | 19/20 | 39/40 (0.87 to 1.00) | - | - | - |
| SFT `so101_state`, pipeline run (reference) | 13/20 | 9/20 | 22/40 (0.40 to 0.69) | 16/20 | 4/20 | 20/40 (0.35 to 0.65) |
| SFT `so101_state_centered`, centered text (reference, no RL) | 20/20 | 20/20 | 40/40 (0.91 to 1.00) | 20/20 | 0/20 | 20/40 (0.35 to 0.65) |
| SFT `so101_state`, this job (RL start) | 13/20 | 9/20 | 22/40 (0.40 to 0.69) | 16/20 | 4/20 | 20/40 (0.35 to 0.65) |
| GDPO seed 0, 150 updates of 64 rollouts | 15/20 | 10/20 | 25/40 (0.47 to 0.76) | 13/20 | 5/20 | 18/40 (0.31 to 0.60) |
| GDPO seed 0, 150 updates of 64 rollouts, learning rate 0.0003 | 0/20 | 0/20 | 0/40 (0.00 to 0.09) | 0/20 | 0/20 | 0/40 (0.00 to 0.09) |
| GDPO seed 0, 200 updates of 32 rollouts | 9/20 | 15/20 | 24/40 (0.45 to 0.74) | 9/20 | 12/20 | 21/40 (0.38 to 0.67) |
| GDPO seed 1, 200 updates of 32 rollouts | 12/20 | 9/20 | 21/40 (0.38 to 0.67) | 14/20 | 7/20 | 21/40 (0.38 to 0.67) |
| GRPO seed 0, 150 updates of 64 rollouts | 13/20 | 14/20 | 27/40 (0.52 to 0.80) | 17/20 | 11/20 | 28/40 (0.55 to 0.82) |
| GRPO seed 0, 150 updates of 64 rollouts, learning rate 0.0003 | 0/20 | 0/20 | 0/40 (0.00 to 0.09) | 0/20 | 0/20 | 0/40 (0.00 to 0.09) |
| GRPO seed 0, 200 updates of 32 rollouts | 15/20 | 7/20 | 22/40 (0.40 to 0.69) | 17/20 | 3/20 | 20/40 (0.35 to 0.65) |
| GRPO seed 1, 200 updates of 32 rollouts | 18/20 | 0/20 | 18/40 (0.31 to 0.60) | 18/20 | 0/20 | 18/40 (0.31 to 0.60) |
<!-- /table:success -->

Where the cube ends. A lifted cube ends nearer to one of the two goals:

<!-- table:sides -->
| Policy | Set | Lifted | Nearest goal = named goal | Lifted cube ends left | Lifted cube ends right |
|---|---|---|---|---|---|
| SFT `so101_state`, pipeline run (reference) | train | 40/40 | 22/40 | 24 | 16 |
| SFT `so101_state`, pipeline run (reference) | paraphrase | 38/40 | 22/40 | 30 | 8 |
| SFT `so101_state_centered`, centered text (reference, no RL) | train | 40/40 | 40/40 | 20 | 20 |
| SFT `so101_state_centered`, centered text (reference, no RL) | paraphrase | 40/40 | 20/40 | 40 | 0 |
| SFT `so101_state`, this job (RL start) | train | 40/40 | 22/40 | 24 | 16 |
| SFT `so101_state`, this job (RL start) | paraphrase | 38/40 | 22/40 | 30 | 8 |
| GDPO seed 0, 150 updates of 64 rollouts | train | 40/40 | 25/40 | 25 | 15 |
| GDPO seed 0, 150 updates of 64 rollouts | paraphrase | 40/40 | 18/40 | 28 | 12 |
| GDPO seed 0, 150 updates of 64 rollouts, learning rate 0.0003 | train | 0/40 | 14/40 | 0 | 0 |
| GDPO seed 0, 150 updates of 64 rollouts, learning rate 0.0003 | paraphrase | 0/40 | 14/40 | 0 | 0 |
| GDPO seed 0, 200 updates of 32 rollouts | train | 40/40 | 24/40 | 14 | 26 |
| GDPO seed 0, 200 updates of 32 rollouts | paraphrase | 39/40 | 22/40 | 17 | 22 |
| GDPO seed 1, 200 updates of 32 rollouts | train | 40/40 | 21/40 | 23 | 17 |
| GDPO seed 1, 200 updates of 32 rollouts | paraphrase | 39/40 | 22/40 | 27 | 12 |
| GRPO seed 0, 150 updates of 64 rollouts | train | 40/40 | 28/40 | 18 | 22 |
| GRPO seed 0, 150 updates of 64 rollouts | paraphrase | 40/40 | 28/40 | 26 | 14 |
| GRPO seed 0, 150 updates of 64 rollouts, learning rate 0.0003 | train | 0/40 | 14/40 | 0 | 0 |
| GRPO seed 0, 150 updates of 64 rollouts, learning rate 0.0003 | paraphrase | 0/40 | 14/40 | 0 | 0 |
| GRPO seed 0, 200 updates of 32 rollouts | train | 39/40 | 22/40 | 28 | 11 |
| GRPO seed 0, 200 updates of 32 rollouts | paraphrase | 40/40 | 20/40 | 34 | 6 |
| GRPO seed 1, 200 updates of 32 rollouts | train | 38/40 | 20/40 | 36 | 2 |
| GRPO seed 1, 200 updates of 32 rollouts | paraphrase | 39/40 | 19/40 | 38 | 1 |
<!-- /table:sides -->

The deploy protocol during training, for the exported policies:

<!-- table:curve -->
| Run | Set | update 0 | update 50 | update 100 | update 150 | update 200 |
|---|---|---|---|---|---|---|
| gdpo_b64_s0 | train | 22/40 | 22/40 | 20/40 | 25/40 | - |
| gdpo_b64_s0 | paraphrase | 20/40 | 20/40 | 22/40 | 18/40 | - |
| gdpo_b64lr10_s0 | train | 22/40 | 0/40 | 0/40 | 0/40 | - |
| gdpo_b64lr10_s0 | paraphrase | 20/40 | 0/40 | 0/40 | 0/40 | - |
| gdpo_s0 | train | 22/40 | 23/40 | 23/40 | 21/40 | 24/40 |
| gdpo_s0 | paraphrase | 20/40 | 23/40 | 25/40 | 21/40 | 21/40 |
| gdpo_s1 | train | 22/40 | 20/40 | 23/40 | 21/40 | 21/40 |
| gdpo_s1 | paraphrase | 20/40 | 22/40 | 25/40 | 21/40 | 21/40 |
| grpo_b64_s0 | train | 22/40 | 19/40 | 21/40 | 27/40 | - |
| grpo_b64_s0 | paraphrase | 20/40 | 22/40 | 24/40 | 28/40 | - |
| grpo_b64lr10_s0 | train | 22/40 | 0/40 | 0/40 | 0/40 | - |
| grpo_b64lr10_s0 | paraphrase | 20/40 | 0/40 | 0/40 | 0/40 | - |
| grpo_s0 | train | 22/40 | 20/40 | 25/40 | 20/40 | 22/40 |
| grpo_s0 | paraphrase | 20/40 | 19/40 | 23/40 | 24/40 | 20/40 |
| grpo_s1 | train | 22/40 | 20/40 | 22/40 | 20/40 | 18/40 |
| grpo_s1 | paraphrase | 20/40 | 23/40 | 18/40 | 22/40 | 18/40 |
<!-- /table:curve -->

![Success before and after RL](results/figures/success.png)

![Deploy success during training](results/figures/deploy_curve.png)

With the learning rate 3e-5, the RL policies reach 18 to 27 of 40 on the training instructions.
The start policy reaches 22 of 40. Its interval contains the rates of all six RL policies.
The best run is GRPO with 64 rollouts for each update.
It reaches 27 of 40, and 28 of 40 on the paraphrases.
The 95 % interval of its difference to the start is -0.09 to 0.32 on the training instructions.
On the paraphrases it is -0.01 to 0.39. Both intervals contain 0
([`vla/vla_lab/benchmark_stats.py`](../vla_lab/benchmark_stats.py), `difference_interval`).
With the learning rate 3e-4, no policy lifts the cube any more.

The SFT policy with centered text vectors needs no RL for the training instructions: 40 of 40.
On the paraphrases it always moves the cube to the left goal: 20 of 40.

### 6.2 Why RL did not teach the side

The head sees the instruction only as its text token: `text_proj` of the stored Nemotron vector.
The table gives the distance and the cosine between the left and the right token. The last column gives the weight change of RL.

<!-- table:tokens -->
| Checkpoint | Train texts: distance left to right | Train texts: cosine | Paraphrases: distance | Paraphrases: cosine | Weight change from the start: all, text_proj |
|---|---|---|---|---|---|
| `so101_state` | 0.334 | 0.99981 | 0.163 | 0.99995 | - |
| `so101_state_centered` | 36.794 | -0.99711 | 0.718 | 0.99924 | - |
| `gdpo_b64_s0` | 0.335 | 0.99981 | 0.163 | 0.99995 | 1.07 %, 0.95 % |
| `gdpo_b64lr10_s0` | 0.336 | 0.99980 | 0.164 | 0.99995 | 4.82 %, 6.62 % |
| `gdpo_s0` | 0.334 | 0.99981 | 0.163 | 0.99995 | 1.33 %, 1.09 % |
| `gdpo_s1` | 0.333 | 0.99981 | 0.162 | 0.99995 | 1.35 %, 1.10 % |
| `grpo_b64_s0` | 0.335 | 0.99981 | 0.163 | 0.99995 | 1.04 %, 0.94 % |
| `grpo_b64lr10_s0` | 0.320 | 0.99982 | 0.156 | 0.99996 | 10.27 %, 13.31 % |
| `grpo_s0` | 0.334 | 0.99981 | 0.163 | 0.99995 | 1.33 %, 1.11 % |
| `grpo_s1` | 0.334 | 0.99981 | 0.163 | 0.99995 | 1.36 %, 1.18 % |
<!-- /table:tokens -->

The SFT checkpoint gives almost the same token for the two sides: cosine 0.99981, distance 0.334.
The centered reference gives distance 36.8 for the training texts.
With the learning rate 3e-5, RL changed the head weights by 1.0 to 1.4 % and `text_proj` by 0.9 to 1.2 %.
In these six runs, the distance between the two tokens stayed between 0.333 and 0.335.
Thus the instruction signal stayed as weak as at the start.

The updates with the learning rate 3e-5 were also small.
The mean KL of one update was about 0.001, far below the stop value 0.05.
About half of the ratios of the denoising transitions were outside their clip range.
The cause: the DPPO schedule starts at a clip of 0.001.
Section 6.6 gives the runs with twice the batch and with 10 times the learning rate.

### 6.3 Rewards in the training batches

The batches use exploration noise and only the training instructions.

<!-- table:training -->
| Run | Updates | Env steps | Wall time | Env steps/s | Batches: first 5 updates (lift, side, place) | Batches: last 5 updates (lift, side, place) | Last 5: success left, right |
|---|---|---|---|---|---|---|---|
| gdpo_b64_s0 | 150 | 2,880,000 | 1.97 h | 379 | 0.98, 0.57, 0.56 | 0.99, 0.54, 0.52 | 0.52, 0.52 |
| gdpo_b64lr10_s0 | 150 | 2,880,000 | 1.98 h | 378 | 0.27, 0.52, 0.14 | 0.00, 0.47, 0.00 | 0.00, 0.00 |
| gdpo_s0 | 200 | 1,920,000 | 3.20 h | 167 | 0.98, 0.53, 0.51 | 0.99, 0.49, 0.47 | 0.47, 0.47 |
| gdpo_s1 | 200 | 1,920,000 | 3.13 h | 171 | 0.99, 0.53, 0.53 | 1.00, 0.50, 0.50 | 0.72, 0.28 |
| grpo_b64_s0 | 150 | 2,880,000 | 1.97 h | 378 | 0.99, 0.55, 0.55 | 0.99, 0.54, 0.51 | 0.49, 0.52 |
| grpo_b64lr10_s0 | 150 | 2,880,000 | 2.01 h | 371 | 0.21, 0.50, 0.11 | 0.00, 0.47, 0.00 | 0.00, 0.00 |
| grpo_s0 | 200 | 1,920,000 | 3.16 h | 169 | 0.98, 0.53, 0.51 | 0.98, 0.54, 0.51 | 0.65, 0.36 |
| grpo_s1 | 200 | 1,920,000 | 3.13 h | 170 | 0.97, 0.57, 0.54 | 0.94, 0.43, 0.41 | 0.80, 0.01 |
<!-- /table:training -->

![Reward components](results/figures/rewards.png)

With the learning rate 3e-5, `r_lift` stays near 1.
`r_side` and `r_place` stay near 0.5: the side stays a coin toss.
With the learning rate 3e-4, `r_lift` falls to 0.
The fourth panel shows a drift of the side bias. In `grpo_s1` the success for the left goal rose to 0.80. For the right goal it fell to 0.01 (last 5 updates).
A drift toward one side is the only change that the weak instruction signal allows.

### 6.4 Does GRPO merge different reward vectors?

The table counts the training batches of the train stage.

<!-- table:collapse -->
| Item (training batches of the 4 runs of the train stage) | Count |
|---|---|
| Groups | 3,200 |
| Pairs of rollouts in one group with different reward vectors | 32,295 |
| Of these, pairs with the same GRPO advantage | 502 |
| Of these, pairs with the same GDPO advantage (before the batch step) | 88 |
<!-- /table:collapse -->

GRPO gave the same advantage to 502 pairs. All 502 are the pair (0,1,0) and (1,0,0): side without lift against lift without side.
GDPO gave the same advantage to 88 pairs. These come from groups with the same spread of `r_lift` and `r_side` (section 3.4).
The merge is rare here because `r_lift` is near 1: few rollouts give (0,1,0).

### 6.5 Throughput, batching and latency: sync against async

Each row is one run of 3 updates. The env step is the time of the CPU physics and the rendering of the 2 cameras.

<!-- table:batching -->
| Run | GPU | RADIO | Mode | Env actors | Batch wait | Env step (CPU physics + rendering) | Env steps/s | Requests per GPU call: p50, mean | Latency of a request: p50, p95 | GPU call: p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| `bench_sync_a` | L40S | TF32 | sync | 16 | - | 9.7 ms | 211 | 16, 16.0 | 53.0 ms, 60.3 ms | 49.4 ms |
| `bench_async` | L40S | TF32 | async | 16 | 3 ms | 10.7 ms | 172 | 7, 8.0 | 70.6 ms, 81.8 ms | 44.9 ms |
| `bench_async_wait30` | RTX A6000 | TF32 | async | 16 | 30 ms | 10.9 ms | 162 | 11, 10.8 | 82.2 ms, 89.1 ms | 51.0 ms |
| `bench_sync_32` | RTX A6000 | TF32 | sync | 32 | - | 17.1 ms | 232 | 32, 32.0 | 106.8 ms, 121.7 ms | 100.5 ms |
| `bench_async_32` | RTX A6000 | TF32 | async | 32 | 3 ms | 18.3 ms | 214 | 4, 16.0 | 120.6 ms, 137.5 ms | 90.2 ms |
| `bench_async_32_wait30` | RTX A6000 | TF32 | async | 32 | 30 ms | 17.3 ms | 213 | 27, 18.3 | 123.5 ms, 140.6 ms | 90.4 ms |
| `h200_bench_async_32` | H200 NVL | TF32 | async | 32 | 3 ms | 231.5 ms | 94 | 6, 16.0 | 82.5 ms, 281.3 ms | 85.6 ms |
| `h200_bench_async_32_wait30` | H200 NVL | TF32 | async | 32 | 30 ms | 240.3 ms | 94 | 26, 16.4 | 68.3 ms, 268.2 ms | 85.3 ms |
| `h200_bench_async_wait30` | H200 NVL | TF32 | async | 16 | 30 ms | 118.3 ms | 86 | 13, 8.9 | 52.2 ms, 150.8 ms | 42.8 ms |
| `h200_bench_sync_32` | H200 NVL | TF32 | sync | 32 | - | 274.5 ms | 99 | 32, 32.0 | 43.6 ms, 58.1 ms | 28.2 ms |
| `repeat_fp32_a` | H200 NVL | FP32 | sync | 16 | - | 138.6 ms | 82 | 16, 16.0 | 53.2 ms, 59.7 ms | 46.0 ms |
| `repeat_tf32_a` | H200 NVL | TF32 | sync | 16 | - | 138.7 ms | 94 | 16, 16.0 | 27.1 ms, 34.5 ms | 19.7 ms |
<!-- /table:batching -->

![Staleness, throughput, batch sizes](results/figures/actors.png)

| Finding | Evidence (rows of the table) |
|---|---|
| The sync mode was faster than the async mode on each GPU type | L40S, 16 env actors: 211 against 172 env steps/s. RTX A6000, 32 env actors: 232 against 214 |
| One GPU call costs almost the same for small and full batches | L40S: 44.9 ms for a median of 7 requests, 49.4 ms for 16 |
| Lockstep gives full batches; dynamic batching with a 3 ms wait gives small batches | median 16 against 7 requests on the L40S |
| A 30 ms wait fills the batches but does not make async faster | RTX A6000, 32 env actors: median 27 requests, 213 env steps/s |
| The learner adds little time, so the overlap of async saves little | 0.7 s for each update of 9,600 samples, against about 56 s of rollouts |
| On the H200 NVL node, rendering limits the env steps | One env step: 118 to 139 ms with 16 env actors, 232 to 275 ms with 32. On the L40S node with 16: 9.7 and 10.7 ms. The H200 rows give 82 to 99 env steps/s with 16 and with 32 env actors |

The Slurm script therefore asks for GPUs with graphics units.
On the H200, TF32 for RADIO makes the GPU call 2.3 times shorter. For 16 requests: 19.7 ms against 46.0 ms.
The rows `repeat_tf32_a` and `repeat_fp32_a` show this.

### 6.6 GPU memory and scale: more env actors and more data

The train stage used about a fifth of the GPU memory.
The scale stage puts more env actors on each GPU. An update has 8 rollouts for each 8 env actors.
The more stage trains with 64 env actors and 64 rollouts for each update. That is twice the batch of the train stage.
At the end of each update, `nvidia-smi` gives the memory and the utilization of the whole GPU.

<!-- table:scale -->
| Run | GPU | Mode | Env actors on the GPU | Rollouts per update | Requests per GPU call: mean | GPU memory used: mean, max | Env steps/s on the GPU |
|---|---|---|---|---|---|---|---|
| train stage (mean of 4 GPUs, job 26184746) | L40S | async | 20 | 32 | - | 8.5 GiB of 45 GiB | 169 |
| `scale_sync_32` | L40S | sync | 32 | 32 | 32.0 | 10.6, 10.7 of 45 GiB | 263 |
| `scale_sync_64` | L40S | sync | 64 | 64 | 64.0 | 18.2, 18.3 of 45 GiB | 314 |
| `scale_sync_96` | L40S | sync | 96 | 96 | 96.0 | 26.1, 26.1 of 45 GiB | 347 |
| `scale_async_64` | L40S | async | 64 | 64 | 32.0 | 18.2, 18.2 of 45 GiB | 298 |
| `gdpo_b64_s0` | L40S | sync | 64 | 64 | 64.0 | 18.7, 18.8 of 45 GiB | 379 |
| `gdpo_b64lr10_s0` | L40S | sync | 64 | 64 | 64.0 | 18.7, 18.8 of 45 GiB | 378 |
| `grpo_b64_s0` | L40S | sync | 64 | 64 | 64.0 | 18.7, 18.8 of 45 GiB | 378 |
| `grpo_b64lr10_s0` | L40S | sync | 64 | 64 | 64.0 | 18.7, 18.8 of 45 GiB | 371 |
<!-- /table:scale -->

More env actors raised both the GPU memory and the throughput (job 26188266, 4 x L40S, 96 cores).
From the train stage to 96 env actors, the memory rose from 8.5 to 26.1 GiB (19 % to 58 %).
In the same step, the throughput rose from 169 to 347 env steps/s.
Each extra env actor takes about 0.24 GiB of GPU memory: its rendering context.
The gain falls with the actor count. From 32 to 64 env actors: 51 env steps/s more. From 64 to 96: 33 more.
The 4 runs of the scale stage ran together, so their 256 env actors shared 96 cores.
An env actor process holds about 1.5 GB of RAM. The more stage therefore uses 64 env actors on each GPU, not 96.
The more stage uses the faster mode of the scale stage: sync, 314 against 298 env steps/s.

Twice the batch did not teach the side. GRPO reaches 27 of 40 and GDPO 25 of 40 (section 6.1).
With 10 times the learning rate, both policies lost the lift: `r_lift` was 0.00 in the last 5 updates.
The mean KL of one update was 0.91 for GRPO and 0.38 for GDPO, far above the stop value 0.05.
These runs changed the head weights by 10.3 % and 4.8 %.

### 6.7 Repeatability of the sync mode

The repeat stage runs the sync mode two times with RADIO in FP32 and two times in TF32 (`RL_TRACE=1`).
For each step, each env actor writes a short hash of 4 items: images, observation, RADIO features, action.
[`repeat.py`](repeat.py) compares the two runs episode by episode.

<!-- table:repeat -->
| RADIO in the rollouts | Episodes equal | Update 0 | Update 1 | Update 2 | Run digests equal | First difference: what differs, how many episodes |
|---|---|---|---|---|---|---|
| FP32 | 96/96 | 32/32 | 32/32 | 32/32 | yes | - |
| TF32 | 96/96 | 32/32 | 32/32 | 32/32 | yes | - |
<!-- /table:repeat -->

Both pairs gave the same episodes, step by step, and the same run digest (job 26185164, H200 NVL).
An earlier pair of the bench stage diverged (job 26184746, L40S).
Equal episodes: 32 of 32 in update 0, 28 of 32 in update 1, 0 of 32 in update 2.
That run had no step hashes, so its first differing step is unknown.
One change came between the two jobs: an env actor now waits until the inference actor has its `leave` message.

### 6.8 Staleness and off-policy correction

The table counts the samples of the four runs of the train stage.

<!-- table:staleness -->
| Staleness (versions) | Samples | Share |
|---|---|---|
| 0 | 7,566,948 | 0.985 |
| 1 | 113,052 | 0.015 |
<!-- /table:staleness -->

No sample was older than one version: the lag bound holds.
The mean importance weight $`\min(\pi_{\text{prox}}/\mu, 1)`$ was 0.9996 to 0.9997. The truncation at 1 cut 0.65 % to 0.71 % of the weights.
For fresh samples the learner compares the stored behavior log-probability with a new computation. The largest difference was 6.5e-5.

### 6.9 Fault tolerance

The bench stage kills env actor 0 with SIGKILL after update 1 and continues.

<!-- table:fault -->
| Item | Value |
|---|---|
| Signal | SIGKILL to env actor 0 at update 1 |
| Driver sees the failure | 1.96 s after the kill (`ActorUnavailableError`) |
| Ray has restarted the actor | 8.167 s after the kill |
| First episode of the new actor ends | 35.913 s after the kill |
| Updates of the learner while the actor was away | 0 |
| Median time of one update in this run | 56.3 s |
<!-- /table:fault -->

The episode of the dead actor went back to the queue, so no update lost a rollout.
The first update after the kill took 59.9 s, against a median of 56.3 s: a gap of 3.6 s.
The scrape [`results/bench_fault_prometheus.txt`](results/bench_fault_prometheus.txt) shows `rl_env_actor_restarts_total 1.0`.

### 6.10 GPU utilization and memory of each job

Mean of the nvidia-smi samples (every 30 s) over the whole job:

<!-- table:gpu -->
| Job | Sampled time | GPU 0: util, memory | GPU 1: util, memory | GPU 2: util, memory | GPU 3: util, memory |
|---|---|---|---|---|---|
| 26184746 | 200 min | 35 %, 8.4 GiB | 35 %, 8.5 GiB | 34 %, 8.0 GiB | 35 %, 7.9 GiB |
| 26185164 | 14 min | 71 %, 5.2 GiB | 70 %, 6.1 GiB | 66 %, 6.1 GiB | 65 %, 6.1 GiB |
| 26185849 | 7 min | 42 %, 5.2 GiB | 40 %, 5.9 GiB | - | - |
| 26188266 part 1 | 22 min | 36 %, 10.1 GiB | 38 %, 11.7 GiB | 39 %, 13.8 GiB | 36 %, 11.7 GiB |
| 26188266 part 2 | 133 min | 71 %, 17.3 GiB | 70 %, 17.5 GiB | 71 %, 17.2 GiB | 69 %, 17.2 GiB |
| 26188266 part 3 | 61 min | 98 %, 10.2 GiB | 86 %, 7.8 GiB | 86 %, 7.9 GiB | 87 %, 7.8 GiB |
<!-- /table:gpu -->

### 6.11 Prometheus and Grafana

Each run serves its metrics on a free port of 127.0.0.1 and writes the last scrape to `prometheus.txt`.
[`results/grpo_s0_prometheus.txt`](results/grpo_s0_prometheus.txt) is the last scrape of `grpo_s0`: 1.92e+06 env steps, learner version 200.
[`grafana_dashboard.json`](grafana_dashboard.json) shows the metrics of section 7 in 8 panels.

### 6.12 Negative results and limits

| Item | Fact |
|---|---|
| RL did not improve the side choice | Section 6.1 and 6.2 |
| GDPO did not beat GRPO | Section 6.1; the merge of reward vectors is rare in this task (section 6.4) |
| Async was not faster than sync | Section 6.5 |
| One early sync pair diverged | Section 6.7: 28 of 32 equal episodes in update 1, 0 of 32 in update 2. The later FP32 and TF32 pairs matched step by step |
| Eval budget | 40 episodes for each set; an interval of about plus or minus 0.15 for a rate near 0.5 |

### Published files

| Repository | Content | Size |
|---|---|---|
| [`so101-nemotron-vla-grpo`](https://huggingface.co/anatolicvs/so101-nemotron-vla-grpo/tree/b56750cfbbbabd63ef329bcfeba77e4f0591b8d9) | Policy heads after GRPO and GDPO, one folder for each run | 0.11 GB |

Each link points to one fixed commit. Download it, then check the SHA-256 of each file:

```bash
hf download anatolicvs/so101-nemotron-vla-grpo --revision b56750cfbbbabd63ef329bcfeba77e4f0591b8d9 \
  --local-dir so101_nemotron_vla_grpo
```

The check prints the number of files and `0 problems`.
Use these weights for research or evaluation only (section 9).

## 7. API/Interface

Commands (`$RL/venv_policy/bin/python`, from the repository root, `PYTHONPATH=$PWD`):

| Command | Writes |
|---|---|
| `python -m vla.rl_post_training.run --algo grpo --mode async --seed 0 --out DIR --sim-python $RL/venv_sim/bin/python` | `DIR/config.json`, `log.jsonl` (one row for each update), `episodes.jsonl`, `state.pt` (resume), `policy.pt`, `run.json`, `prometheus.txt`, `inference_raw.npz` |
| `... run --mode sync` | The same, with lockstep batching and the repeat digest |
| `... run --mode local` | The same in one process without Ray and Prometheus (the Kaggle notebook) |
| `... run --fault-at N` | Kills env actor 0 with SIGKILL after update N; `run.json` field `fault` |
| `RL_TRACE=1 ... run ...` | `episodes.jsonl` also holds a short hash of the images, observation, features and action of each step |
| `python -m vla.rl_post_training.repeat --a DIR --b DIR --out FILE` | The episodes of two runs compared step by step: the first different step and what differs |
| `python -m vla.rl_post_training.precision --out FILE` | RADIO FP32, TF32, BF16: time, feature error, action change |
| `python -m vla.rl_post_training.evaluate --checkpoint FILE --out DIR [--episodes N]` | The deploy protocol in one process (Playground environment with RADIO packages) |
| `python -m vla.rl_post_training.report --run DIR --out DIR [--readme README.md]` | `summary.json`, `figures/`, `videos/`, the tables of this file |
| `python -m vla.rl_post_training.stage_hub --run DIR --out DIR` | The Hub upload folder; it uploads nothing |
| `python vla/rl_post_training/kaggle/build_kaggle.py [--check] [--stage DIR]` | The Kaggle notebook `kaggle/so101_vla_grpo.ipynb` |

Main options of `run.py` (defaults from [`pins.py`](pins.py)):

| Option | Default | Meaning |
|---|---|---|
| `--env-actors` | 32 | CPU env actors; the Slurm script gives each run an equal share of the cores |
| `--max-batch`, `--max-wait-ms` | 64, 3.0 | Dynamic batching: the largest batch, the longest wait after the first request |
| `--radio-precision` | tf32 | RADIO matmul precision in the rollouts |
| `--group-size`, `--groups-per-batch` | 8, 4 | G rollouts for each group, groups for each update |
| `--iterations` | 200 | Updates |
| `--max-lag` | 1 | Largest version lag of the async mode |
| `--export-every` | 0 (script: 50) | Writes `policy_itNNN.pt` for the evaluation during training |
| `--resume` | off | Continues from `state.pt`: weights, optimizer, digest, episode plan |

Prometheus metrics of the driver (port 0: a free port on 127.0.0.1; `run.json` field `config.metrics_port`):

| Metric | Type | Meaning |
|---|---|---|
| `rl_env_steps_total`, `rl_episodes_total` | counter | Env steps and rollouts that reached the driver |
| `rl_env_steps_per_second` | gauge | Env steps per second of the last update |
| `rl_inference_latency_seconds` | histogram | From the arrival of a request at the inference actor to its answer |
| `rl_inference_batch_size` | histogram | Requests in one GPU call |
| `rl_policy_staleness` | histogram | Staleness of each sample of an update |
| `rl_reward{component}`, `rl_success_rate` | gauge | Means of the last batch |
| `rl_learner_version`, `rl_learner_update_seconds` | gauge | Weight version, time of the last update |
| `rl_env_actor_restarts_total` | counter | Env actors that died and came back |

[`grafana_dashboard.json`](grafana_dashboard.json) shows these metrics in 8 panels. Import it in Grafana and select a Prometheus data source.

## 8. Verification

| Check | Result |
|---|---|
| `python -m pytest -q vla/rl_post_training` in the policy environment (section 5) | 43 passed, 2026-12-23 |
| Two sync runs with the same seed (job 26185164) | 96 of 96 episodes equal step by step, for FP32 and for TF32 (section 6.7) |
| SIGKILL to an env actor (job 26184746) | Ray restarted the actor and the run finished its updates (section 6.9) |
| README tables | `tests/test_report.py` compares them with [`results/summary.json`](results/summary.json) |

## 9. What is ours, what is from others, licenses

| Part | Source |
|---|---|
| `NemotronVLA` and its DDPM head | Upstream `keivalya/nemotron-vla` `models.py` at `2221539`, read with `git show`, unchanged |
| SFT checkpoint, deploy protocol, SO-101 scene, PPO expert | The Nemotron-VLA lesson of this repository, imported, not changed |
| Chain log-probability with a noise floor | Ours, from DPPO (arXiv 2409.00588) and its defaults `min_sampling_denoising_std = min_logprob_denoising_std = 0.1` |
| GRPO, GDPO, decoupled PPO, V-trace truncation, DPPO clip schedule | Ours, from the equations of the papers in section 10. No upstream file is copied |
| Rewards, actor-learner, batching, staleness, fault test, metrics, report | Ours |

| Material | License | In git |
|---|---|---|
| Our code in `vla/rl_post_training/` | Apache-2.0 (this repository) | Yes |
| The post-trained head weights ([`so101-nemotron-vla-grpo`](https://huggingface.co/anatolicvs/so101-nemotron-vla-grpo)) | Research or evaluation only, as the base checkpoint `so101_state` on the Hub. The weights may count as a derivative work of RADIO (`HF_LICENSE.md`) | No |
| RADIO v2.5-B code and weights (NVlabs/RADIO, nvidia/RADIO) | NVIDIA Source Code License for RADIO: non-commercial, "for research or evaluation purposes only". Inference of the head needs RADIO | No. `fetch.py` downloads them |
| The 4 stored instruction vectors in the checkpoint | Outputs of nvidia/NVIDIA-Nemotron-Nano-9B-v2: NVIDIA Open Model License | In the checkpoint, not in git |
| keivalya/nemotron-vla | MIT | Submodule pointer only |
| MuJoCo Playground, MuJoCo Menagerie `robotstudio_so101` | Apache-2.0 | Submodule pointers only |
| Ray 2.61.0, prometheus-client 0.26.0 | Apache-2.0 | No. `install_env.sh` installs them from hash-locked files |
| NVlabs/GDPO | Its README names the NVIDIA Source Code License-NC | Not used: no file is copied |

The Nemotron-VLA lesson puts the research-or-evaluation limit of RADIO on its own heads (the Nemotron-VLA item of `NOTICE`). This head is a fine-tune of one of them and keeps the limit.
Whoever runs this head also runs RADIO, so the RADIO license applies to each use of the policy.

## 10. Sources

| Source | Used for |
|---|---|
| Z. Shao et al., "DeepSeekMath", 2024, [arXiv 2402.03300](https://arxiv.org/abs/2402.03300) | GRPO: group-normalized advantage |
| S.-Y. Liu et al., "GDPO: Group reward-Decoupled Normalization Policy Optimization", 2026, [arXiv 2601.05242](https://arxiv.org/abs/2601.05242) | GDPO, Eq. 4 to 7; the toy example of the tests |
| A. Z. Ren et al., "Diffusion Policy Policy Optimization", 2024, [arXiv 2409.00588](https://arxiv.org/abs/2409.00588) | The denoising chain as a Gaussian MDP; the noise floor 0.1; the clip schedule |
| J. Hilton, K. Cobbe, J. Schulman, "Batch size-invariance for policy optimization", 2022, [arXiv 2110.00641](https://arxiv.org/abs/2110.00641) | Decoupled PPO: proximal and behavior policy |
| L. Espeholt et al., "IMPALA", 2018, [arXiv 1802.01561](https://arxiv.org/abs/1802.01561) | Truncated importance weights (V-trace) |
| J. Schulman et al., "Proximal Policy Optimization Algorithms", 2017, [arXiv 1707.06347](https://arxiv.org/abs/1707.06347) | The clip loss |
| J. Ho, A. Jain, P. Abbeel, "Denoising Diffusion Probabilistic Models", 2020, [arXiv 2006.11239](https://arxiv.org/abs/2006.11239) | The reverse step of the head |
| [Ray 2.61.0](https://docs.ray.io/) | Actors, `max_restarts`, async actors, `runtime_env` `py_executable` |
| [prometheus_client](https://github.com/prometheus/client_python) 0.26.0 | The text endpoint |
| E. B. Wilson, JASA 22 (1927) | The 95 % interval |
