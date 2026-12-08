"""The trained actors as plain PyTorch modules.

ModelOpt restores its changes into "the original model". So each consumer needs a
way to build that model without the training stack. The two classes below rebuild
the actor of an rsl_rl PPO run with the same layer names as rsl_rl. Thus the key
`actor_state_dict` of a training checkpoint loads into them without a rename.

Layout sources: rsl_rl MLPModel and CNNModel (models/mlp_model.py, models/cnn_model.py),
EmpiricalNormalization (modules/normalization.py) and `_compute_padding` (modules/cnn.py).
"""

import dataclasses
import math
import os
import pathlib

import torch
from torch import nn

NORM_EPS = 1e-2  # rsl_rl EmpiricalNormalization: (x - mean) / (std + eps)


class ObsNormalizer(nn.Module):
    """Fixed observation normalization. The buffers keep the names of the rsl_rl module."""

    def __init__(self, size):
        super().__init__()
        self.register_buffer("_mean", torch.zeros(1, size))
        self.register_buffer("_var", torch.ones(1, size))
        self.register_buffer("_std", torch.ones(1, size))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    def forward(self, x):
        return (x - self._mean) / (self._std + NORM_EPS)


def _mlp(sizes):
    """Linear, ELU, Linear, ELU, ..., Linear. The linear layers get the indices 0, 2, 4, ..."""
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


def conv_padding(size, kernel, stride):
    """The zero padding that rsl_rl picks for one convolution."""
    return math.ceil((stride * math.floor(size / stride) - size - stride + (kernel - 1) + 1) / 2)


class MlpActor(nn.Module):
    """State policy: normalize the observation, then an MLP. Output: the mean action."""

    def __init__(self, obs_dim, hidden, action_dim):
        super().__init__()
        self.obs_dim, self.action_dim = obs_dim, action_dim
        self.obs_normalizer = ObsNormalizer(obs_dim)
        self.mlp = _mlp([obs_dim, *hidden, action_dim])

    def forward(self, obs):
        return self.mlp(self.obs_normalizer(obs))


class VisionActor(nn.Module):
    """Vision policy: a small CNN reads the camera image, an MLP reads the state and the image code.

    One observation is one flat vector: [state | image in channel, row, column order].
    Only the state part is normalized, as in rsl_rl CNNModel.
    """

    def __init__(self, state_dim, image_shape, convs, hidden, action_dim):
        super().__init__()
        self.state_dim, self.image_shape, self.action_dim = state_dim, tuple(image_shape), action_dim
        self.obs_dim = state_dim + math.prod(image_shape)
        self.obs_normalizer = ObsNormalizer(state_dim)
        layers, channels, size = [], image_shape[0], image_shape[1]
        for out, kernel, stride in convs:
            pad = conv_padding(size, kernel, stride)
            layers += [nn.Conv2d(channels, out, kernel, stride=stride, padding=pad), nn.ELU()]
            size = (size + 2 * pad - kernel) // stride + 1
            channels = out
        self.cnns = nn.ModuleDict({"camera": nn.Sequential(*layers)})
        self.mlp = _mlp([state_dim + channels * size * size, *hidden, action_dim])

    def forward(self, obs):
        state = self.obs_normalizer(obs[:, : self.state_dim])
        image = obs[:, self.state_dim :].reshape(-1, *self.image_shape)
        code = self.cnns["camera"](image).flatten(1)
        return self.mlp(torch.cat((state, code), dim=1))


@dataclasses.dataclass(frozen=True)
class Spec:
    """One trained policy: how to build it and where its checkpoint is."""

    name: str
    kind: str  # "mlp" or "vision"
    title: str
    build_args: dict
    checkpoint_env: str  # environment variable that overrides the checkpoint path
    checkpoint_default: str  # path with $IMV_DATA or $HOME
    training: str  # where the training is documented in this repository

    def build(self):
        """A new model with untrained weights: "the original model" of the ModelOpt guide."""
        cls = {"mlp": MlpActor, "vision": VisionActor}[self.kind]
        return cls(**self.build_args).eval()

    def checkpoint(self):
        raw = os.environ.get(self.checkpoint_env) or self.checkpoint_default
        data = os.environ.get("IMV_DATA") or str(pathlib.Path("~/imv_data").expanduser())
        return pathlib.Path(os.path.expandvars(raw.replace("$IMV_DATA", data))).expanduser()


SPECS = {
    spec.name: spec
    for spec in (
        Spec(
            name="rp1_flat",
            kind="mlp",
            title="RP1 humanoid, 24 joints, flat-floor walking (PPO, state MLP)",
            build_args=dict(obs_dim=243, hidden=(512, 256, 128), action_dim=24),
            checkpoint_env="MODELOPT_RP1_CHECKPOINT",
            checkpoint_default="$IMV_DATA/rp1/runs/logs/rsl_rl/rp1_24dof_flat/2026-11-29_00-38-04/model_9000.pt",
            training="integrations/rp1/README.md",
        ),
        Spec(
            name="so101_vision",
            kind="vision",
            title="SO-101 arm, pick a cube from a 16 x 16 camera image (PPO, CNN and MLP)",
            build_args=dict(state_dim=33, image_shape=(3, 16, 16), convs=((16, 5, 2), (32, 3, 2)),
                            hidden=(256, 256, 128), action_dim=6),
            checkpoint_env="MODELOPT_SO101_VISION_CHECKPOINT",
            checkpoint_default="$HOME/rslrl_logs/SO101PickCubeVision/seed0_25764967/model_2999.pt",
            training="slurms/playground_rl.sh",
        ),
    )
}


def actor_state_dict(checkpoint):
    """The actor weights of an rsl_rl checkpoint, without the action noise of the training."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("actor_state_dict", state)
    return {k: v for k, v in state.items() if not (k.startswith("distribution.") or k == "std")}


def load_baseline(spec, checkpoint=None):
    """The trained actor in full precision. The load is strict: each key must fit."""
    model = spec.build()
    model.load_state_dict(actor_state_dict(checkpoint or spec.checkpoint()), strict=True)
    return model.eval()


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
