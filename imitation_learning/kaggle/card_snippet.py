# Load one policy of this repository and predict the action chunks of its 8 sample frames.
# Run it from the root of the CompVLA code (compvla/CompVLA at commit 8393e22), in its Python environment.
import contextlib
import io
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from lerobot.configs.policies import PreTrainedConfig
from safetensors.torch import load_file

from models.compvla import CompVLAPolicy  # this import registers the policy type "compvla"

REPO, TASK, DEVICE = "anatolicvs/compvla-pi0-finetune", "Dispense", "cuda"
root = Path(snapshot_download(REPO, allow_patterns=[f"{TASK}/*", f"samples/{TASK}_*"]))
folder = root / TASK

config = PreTrainedConfig.from_pretrained(str(folder))
config.device = DEVICE
log = io.StringIO()
with contextlib.redirect_stdout(log):
    policy = CompVLAPolicy.from_pretrained(str(folder), config=config)
# The CompVLA loader returns random weights when it cannot read model.safetensors. Stop in that case.
assert "Loaded state dict" in log.getvalue(), log.getvalue()
policy.to(DEVICE).eval()

# The sample frames: images, state, token ids of the instruction, start noise and reference chunks.
samples = np.load(root / "samples" / f"{TASK}_heldout_samples.npz")
stats = load_file(str(folder / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
count = len(samples["state"])
batch = {f"observation.images.{camera}": torch.from_numpy(samples[f"image_{camera}"]).float().div(255.0).to(DEVICE)
         for camera in ("end_effector", "front", "front_right")}
state = (torch.from_numpy(samples["state"]) - stats["observation.state.mean"]) / (stats["observation.state.std"] + 1e-8)
batch["observation.state"] = state.to(DEVICE)
batch["observation.language.tokens"] = torch.from_numpy(samples["tokens"]).to(DEVICE)[None].expand(count, -1)
batch["observation.language.attention_mask"] = torch.from_numpy(samples["token_mask"]).to(DEVICE)[None].expand(count, -1)
noise = {name: torch.from_numpy(samples[name]).to(DEVICE) for name in ("noise_vel", "noise_cp")}

with torch.no_grad():
    chunk = policy.predict_action_chunk(batch, **noise).float().cpu()  # (8, 25, 26), normalized
action = chunk * stats["action.std"] + stats["action.mean"]  # physical units: twist, gripper, stiffness, target shift
difference = (chunk - torch.from_numpy(samples["reference_normalized"])).abs().max()
print(f"chunk {tuple(action.shape)}, largest difference to the reference: {float(difference):.4f} standard deviations")
