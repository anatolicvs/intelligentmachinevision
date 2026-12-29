# SPDX-License-Identifier: Apache-2.0
"""The PushT policy: camera frames in, target positions out."""
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors

import networks


class PushT:
    def __init__(self, folder: str, passes: int = 100, engine: str = "pytorch", device: str = "cuda"):
        """passes: how many times the network removes noise from one answer. The training used 100 levels of noise; the
        DDIM sampler can jump over most of them."""
        self.device = device
        config = PreTrainedConfig.from_pretrained(folder)
        if passes < config.num_train_timesteps:
            config.noise_scheduler_type, config.num_inference_steps = "DDIM", passes
        self.model = DiffusionPolicy.from_pretrained(folder, config=config).to(device).eval()
        self.normalize, self.denormalize = make_pre_post_processors(
            self.model.config, folder, preprocessor_overrides={"device_processor": {"device": device}})
        diffusion = self.model.diffusion
        if engine == "pytorch16":
            diffusion.unet = networks.HalfPrecision(diffusion.unet).eval()
        elif engine == "tensorrt":
            diffusion.unet = networks.engine(diffusion.unet, folder)

    @torch.inference_mode()
    def __call__(self, frames: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """frames (robots, 2, 96, 96, 3) uint8 and positions (robots, 2, 2) -> targets (robots, 8, 2) in pixels."""
        image = torch.from_numpy(frames).to(self.device).permute(0, 1, 4, 2, 3).float() / 255
        batch = self.normalize({"observation.image": image, "observation.state": torch.from_numpy(positions).float()})
        return self.denormalize(self.model.predict_action_chunk(batch)).cpu().numpy()
