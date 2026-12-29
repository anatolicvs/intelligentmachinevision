# SPDX-License-Identifier: Apache-2.0
"""A small policy for PushT. It learns the way from random numbers to the next actions of the robot (flow matching)."""
import math
import pathlib

import numpy as np
import torch
from torch import nn

OBSERVATION, ACTION = 18, 2         # 8 corner points of the block and the position of the robot; the next target position


class Block(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class Policy(nn.Module):
    def __init__(self, recipe: dict):
        super().__init__()
        self.recipe, self.size, width = recipe, recipe["horizon"] * ACTION, recipe["width"]
        self.first = nn.Linear(recipe["frames"] * OBSERVATION + self.size + 64, width)
        self.blocks = nn.Sequential(*[Block(width, recipe["dropout"]) for _ in range(recipe["depth"])])
        self.last = nn.Linear(width, self.size)
        self.register_buffer("waves", torch.exp(torch.linspace(0, math.log(1000), 32)))

    def forward(self, x: torch.Tensor, time: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
        """The direction from noise (time 0) to the action (time 1) at the point x."""
        angle = time[:, None] * self.waves
        return self.last(self.blocks(self.first(torch.cat([x, angle.sin(), angle.cos(), seen], -1))))

    def loss(self, seen: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        seen = seen + self.recipe["noise"] * torch.randn_like(seen)
        noise, time = torch.randn_like(action), torch.rand(len(action), device=action.device)
        point = noise + time[:, None] * (action - noise)
        return ((self(point, time, seen) - (action - noise)) ** 2).mean()

    @torch.no_grad()
    def act(self, seen: torch.Tensor) -> torch.Tensor:
        """seen: robots x frames x 18. Returns robots x execute x 2."""
        steps, seen = self.recipe["denoise"], seen[:, -self.recipe["frames"]:].flatten(1)
        x = torch.randn(len(seen), self.size, device=seen.device)
        for i in range(steps):
            x = x + self(x, torch.full((len(seen),), i / steps, device=seen.device), seen) / steps
        return x.view(len(seen), -1, ACTION)[:, :self.recipe["execute"]]


def scaled(pixels: np.ndarray) -> np.ndarray:
    return (pixels / 256 - 1).astype(np.float32)        # the table goes from 0 to 512, the network wants -1 to 1


def examples(file: pathlib.Path, frames: int, horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
    """What a person saw, and what they did next, for each moment of the 206 demonstrations."""
    import pyarrow.parquet as pq
    table = pq.read_table(file)
    column = lambda name: scaled(np.stack(table[name].to_numpy(zero_copy_only=False)))  # noqa: E731
    seen = np.concatenate([column("observation.environment_state"), column("observation.state")], -1)
    action, demo = column("action"), table["episode_index"].to_numpy()
    now, first, last = np.arange(len(demo)), np.searchsorted(demo, demo), np.searchsorted(demo, demo, "right") - 1
    before = np.stack([seen[np.maximum(now - k, first)] for k in reversed(range(frames))], 1)
    after = np.stack([action[np.minimum(now + k, last)] for k in range(horizon)], 1)
    return torch.tensor(before).flatten(1), torch.tensor(after).flatten(1)
