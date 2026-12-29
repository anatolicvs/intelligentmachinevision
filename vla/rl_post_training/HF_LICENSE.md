# Licenses of this repository

| Files | Made by | License |
|---|---|---|
| `model.safetensors`, `config.json` (the post-trained VLA head) | trained by the repository owner | Use limitation below (non-commercial: research or evaluation only) |
| `rl_post_training.json`, `README.md` (numbers and text) | the repository owner | Apache-2.0 |

## Use limitation of the VLA weights

The weights are a fine-tune of `so101_state` of `anatolicvs/nemotron-vla-so101-metaworld`, which carries the same limitation.
They were trained on image features of NVIDIA RADIO v2.5-B and only work together with RADIO.
RADIO is under the "NVIDIA Source Code License for RADIO". Its section 3.3 says: "The Work and any derivative works thereof only may be used or intended for use non-commercially." and "As used herein, 'non-commercially' means for research or evaluation purposes only."
Because these weights may count as a derivative work of RADIO, we release them under the same limitation: you may use, copy, change and share them for research or evaluation purposes only, and you must keep this notice.
THE WEIGHTS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.

## Instruction vectors

`text_emb` in `model.safetensors` holds mean-pooled hidden states of NVIDIA Nemotron Nano 9B v2 (`nvidia/NVIDIA-Nemotron-Nano-9B-v2`, revision 6533e8de) for the 4 listed instructions. RL did not change them. Nemotron Nano 9B v2 is licensed by NVIDIA Corporation under the NVIDIA Open Model License: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/

## Model architecture

The network class is `NemotronVLA` of https://github.com/keivalya/nemotron-vla (commit 2221539, MIT License, Copyright (c) 2026 Keivalya Pandya).
