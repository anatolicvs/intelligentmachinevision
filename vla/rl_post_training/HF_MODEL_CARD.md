---
license: other
license_name: radio-nc-use-limitation
license_link: LICENSE.md
library_name: pytorch
pipeline_tag: robotics
base_model: anatolicvs/nemotron-vla-so101-metaworld
tags:
  - robotics
  - vision-language-action
  - vla
  - diffusion-policy
  - reinforcement-learning
  - grpo
  - ppo
  - mujoco
  - so-101
---

# Nemotron-VLA head for the SO-101 arm after GRPO post-training (simulation)

One vision-language-action head of [keivalya/nemotron-vla](https://github.com/keivalya/nemotron-vla/tree/2221539def699eb58134359aa0ecb7f653af7cce), post-trained with reinforcement learning (RL) in MuJoCo.
The start is the SFT head `so101_state` of [anatolicvs/nemotron-vla-so101-metaworld](https://huggingface.co/anatolicvs/nemotron-vla-so101-metaworld).
GRPO advantages and a PPO update on the denoising chain changed the 3,372,038 weights of the head.
RADIO v2.5-B and the stored Nemotron instruction vectors stayed frozen.
This is the run `grpo_s0`. The choice was fixed before the results.

## Results

Deploy protocol, 40 episodes for each instruction set, with 95 % Wilson intervals:

| Policy | Success, training instructions | Success, paraphrases | Cube lifted (training, paraphrases) |
|---|---|---|---|
| Start `so101_state` | 22/40 (0.40 to 0.69) | 20/40 (0.35 to 0.65) | 40/40, 38/40 |
| This head, `grpo_s0` | 22/40 (0.40 to 0.69) | 20/40 (0.35 to 0.65) | 39/40, 40/40 |

RL did not change the success rate. Both policies lift the cube in almost every episode.
They choose the named side in about half of the episodes.
The left and the right instruction give almost the same text token, before and after RL (cosine 0.99981).

## Files

There is no pickle.

| File | Content |
|---|---|
| `model.safetensors` | `model.*`: weights of `NemotronVLA` (upstream `models.py`, unchanged); `text_emb`: one Nemotron vector (4480 numbers) for each instruction in `config.json` `texts`; `norm.state.*`, `norm.action.*`: the normalization of state and action |
| `config.json` | Model sizes, cameras, state columns (`state_slices`), instructions, digests |
| `rl_post_training.json` | The RL record: algorithm, settings, updates, env steps, digests, the evaluation of this head and of its start |
| `LICENSE.md` | The licenses of the files |

## How to use

The head needs RADIO at run time. The instruction vectors are in the file, so Nemotron is not needed:

```python
import json, torch
from huggingface_hub import snapshot_download
from safetensors.numpy import load_file

path = snapshot_download("anatolicvs/so101-nemotron-vla-grpo")
cfg = json.load(open(f"{path}/config.json"))
arrays = load_file(f"{path}/model.safetensors")

# models.py of keivalya/nemotron-vla at commit 2221539 defines NemotronVLA (it imports only torch at the top):
# wget https://raw.githubusercontent.com/keivalya/nemotron-vla/2221539def699eb58134359aa0ecb7f653af7cce/models.py
from models import NemotronVLA
c = cfg["config"]
vla = NemotronVLA(radio_dim=c["radio_dim"], nemotron_dim=c["nemotron_dim"], state_dim=c["state_dim"],
                  action_dim=c["action_dim"], d_model=c["d_model"], n_heads=c["n_heads"], diffusion_T=c["diffusion_T"])
vla.load_state_dict({k: torch.from_numpy(arrays[f"model.{k}"]) for k in cfg["state_dict_keys"]})
vla.eval()

text = torch.from_numpy(arrays["text_emb"][cfg["texts"].index("lift the cube and hold it on the right")])[None]
# vision: RADIO v2.5-B summary of each camera in cfg["cameras"] (224 x 224, pixels in [0, 1], one input
#         normalization), concatenated -> (1, 4608)
# state:  the observation columns in cfg["state_slices"], normalized with norm.state.mean / norm.state.std
# action = vla.act(vision, text, state) * norm.action.std + norm.action.mean
```

The full pipeline is the lesson `vla/rl_post_training/` of the repository [anatolicvs/intelligentmachinevision](https://github.com/anatolicvs/intelligentmachinevision).
It holds the actor-learner, the rewards, GRPO, GDPO, the evaluation and a Kaggle notebook that tests this head.

## Training

| Item | Value |
|---|---|
| Start | `so101_state` of the base repository: SFT on 100 PPO-expert demonstrations, text vectors not centered |
| Rewards | `r_lift`: the cube centre is higher than 5 cm. `r_side`: the goal nearest to the cube is the named goal. `r_place`: the cube centre is within 5 cm of the named goal |
| Advantage | GRPO: the sum of the 3 rewards, normalized in each group of 8 rollouts with the same start state, goal and instruction |
| Policy likelihood | The 20 DDPM steps as Gaussian transitions, standard deviation max(sqrt(beta_k), 0.1) (DPPO) |
| Update | Decoupled PPO on each transition, clip 0.001 at the first step to 0.1 at the last step, V-trace weight truncated at 1 |
| Optimizer | Adam, learning rate 3e-5, 4 epochs, 8 minibatches, gradient-norm clip 1, KL stop 0.05 |
| Data | 200 updates of 32 rollouts (4 groups of 8): 6,400 rollouts, 1,920,000 env steps, 2 training instructions only |
| Actor-learner | Ray 2.61.0, one node: 20 CPU env actors, one GPU inference actor (RADIO in TF32, dynamic batches of at most 64), one GPU learner. Async: the rollouts lag the learner by at most 1 version |
| Staleness | 98.6 % of the samples had staleness 0, 1.4 % had staleness 1 |
| Weight change | Relative L2 change: 1.33 % of all head weights, 1.11 % of `text_proj` |
| Hardware and time | One NVIDIA L40S; 4 runs shared the 96 CPU cores of the node. 11,377 s (3.2 h), 169 env steps/s |
| Software | PyTorch 2.10.0, MuJoCo 4.0.2, MuJoCo Playground 997cf26, MuJoCo Menagerie 526cc497, Python 3.12 |

## Evaluation protocol

- CPU MuJoCo, 300 control steps (6 s) at 50 Hz.
- Success: the cube centre is within 5 cm of the named goal at the last step.
- 20 episodes for each goal and each instruction set, seeds 10000 + i, no exploration noise.
- The goal marker is invisible. The VLA never gets the goal position: only the instruction names it.
- RL trained only on the 2 training instructions. The 2 paraphrases are a test of transfer.
- The intervals are 95 % Wilson intervals.

## Limitations

- Training and evaluation use MuJoCo simulation.
- RL did not teach the side choice (see above). Use this head as a record of a negative result, not as a better policy.
- The instruction vectors are fixed: an instruction that is not in `config.json` needs Nemotron to make its vector.

## Licenses

The file `LICENSE.md` of this repository holds the full terms.

| Part | License |
|---|---|
| VLA weights (`model.safetensors`) | Research or evaluation use only. The weights are trained on, and need, NVIDIA RADIO v2.5-B. RADIO has the "NVIDIA Source Code License for RADIO": non-commercial use, "for research or evaluation purposes only" (section 3.3). The weights may count as a derivative work of RADIO, so they keep this limit. The base head `so101_state` has the same limit |
| Instruction vectors (`text_emb`) | Outputs of NVIDIA Nemotron Nano 9B v2 (`nvidia/NVIDIA-Nemotron-Nano-9B-v2`): NVIDIA Open Model License |
| `NemotronVLA` architecture | MIT (keivalya/nemotron-vla, Copyright (c) 2026 Keivalya Pandya) |
| `rl_post_training.json`, this card | Apache-2.0 |

## Citation

```bibtex
@misc{so101_nemotron_vla_grpo_2026,
  title  = {RL post-training of a small VLA in MuJoCo: GRPO, GDPO and an asynchronous actor-learner},
  author = {Oezkan, Aytac},
  year   = {2026},
  url    = {https://huggingface.co/anatolicvs/so101-nemotron-vla-grpo}
}
```

Methods: GRPO (Shao et al., arXiv 2402.03300), GDPO (Liu et al., arXiv 2601.05242), DPPO (Ren et al., arXiv 2409.00588), decoupled PPO (Hilton et al., arXiv 2110.00641), V-trace (Espeholt et al., arXiv 1802.01561).
Upstream: keivalya/nemotron-vla (MIT); NVIDIA RADIO ([NVlabs/RADIO](https://github.com/NVlabs/RADIO)); NVIDIA Nemotron Nano 9B v2.
