"""The visuomotor policy of the lesson (ours): the same network for every data source. Only torch.

RoboSplat trains a ResNet-18 + GPT-2 transformer policy on two 128 x 128 images and the proprioception, predicts
chunks of 10 actions and runs temporal ensembling (paper App. D, L386-398, L828). This lesson keeps the inputs, the
chunk, the MSE loss and the ensembling, and uses a smaller network so that 36 policies train in one job: a
convolutional encoder per camera with a spatial-softmax keypoint layer (Levine et al. 2016) and an MLP head.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

try:
    from . import pins
except ImportError:  # a copy outside the package, as in the Hub folder (hub.py)
    import pins


class SpatialSoftmax(nn.Module):
    """Expected image coordinates of each feature map: (B, C, H, W) -> (B, 2C)."""

    def forward(self, x):
        b, c, h, w = x.shape
        p = F.softmax(x.flatten(2), -1).view(b, c, h, w)
        ys = torch.linspace(-1, 1, h, device=x.device)
        xs = torch.linspace(-1, 1, w, device=x.device)
        return torch.cat([(p.sum(3) * ys).sum(2), (p.sum(2) * xs).sum(2)], 1)


def _block(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.GroupNorm(8, cout), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    def __init__(self, width: int = 32, keypoints: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, width, 5, 2, 2, bias=False), nn.GroupNorm(8, width), nn.ReLU(inplace=True),
                                 _block(width, 2 * width, 2), _block(2 * width, 4 * width, 2),
                                 nn.Conv2d(4 * width, keypoints, 1), SpatialSoftmax())
        self.out_dim = 2 * keypoints

    def forward(self, img):  # (B, 3, H, W) in [0, 1]
        return self.net(img - 0.5)


class Policy(nn.Module):
    """Images of the cameras in pins.CAMERAS + 6 joint positions -> CHUNK x 6 normalized actions."""

    def __init__(self, n_cams: int = len(pins.CAMERAS), hidden: int = 512):
        super().__init__()
        self.enc = nn.ModuleList([Encoder() for _ in range(n_cams)])
        d = sum(e.out_dim for e in self.enc) + 64
        self.q_in = nn.Sequential(nn.Linear(6, 64), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden),
                                  nn.ReLU(inplace=True), nn.Linear(hidden, pins.CHUNK * 6))
        # Normalization statistics of the training data (saved with the weights).
        self.register_buffer("q_mean", torch.zeros(6))
        self.register_buffer("q_std", torch.ones(6))
        self.register_buffer("a_mean", torch.zeros(6))
        self.register_buffer("a_std", torch.ones(6))

    def forward(self, imgs: list[torch.Tensor], q: torch.Tensor) -> torch.Tensor:
        """imgs: per camera (B, 3, H, W) float in [0, 1]; q: (B, 6) raw. Returns (B, CHUNK, 6) normalized."""
        f = [e(x) for e, x in zip(self.enc, imgs)]
        f.append(self.q_in((q - self.q_mean) / self.q_std))
        return self.head(torch.cat(f, 1)).view(-1, pins.CHUNK, 6)

    def act_chunk(self, imgs_uint8: list[torch.Tensor], q: torch.Tensor) -> torch.Tensor:
        """Raw actions (B, CHUNK, 6) from uint8 images (B, H, W, 3)."""
        imgs = [x.permute(0, 3, 1, 2).float() / 255.0 for x in imgs_uint8]
        return self(imgs, q) * self.a_std + self.a_mean


class TemporalEnsemble:
    """ACT temporal ensembling: the action for step t averages every chunk that covers t, weight exp(-m i), i = 0 for
    the oldest prediction (Zhao et al. 2023)."""

    def __init__(self, horizon: int, chunk: int = pins.CHUNK, m: float = pins.ENSEMBLE_M):
        self.buf = torch.full((horizon + chunk, horizon + chunk, 6), math.nan)
        self.m = m
        self.chunk = chunk

    def __call__(self, t: int, chunk: torch.Tensor) -> torch.Tensor:
        self.buf[t, t:t + self.chunk] = chunk
        preds = self.buf[:t + 1, t]
        preds = preds[~torch.isnan(preds[:, 0])]
        w = torch.exp(-self.m * torch.arange(len(preds), dtype=torch.float32))
        return (preds * (w / w.sum())[:, None]).sum(0)


def save(policy: Policy, path, meta: dict) -> None:
    torch.save({"state_dict": policy.state_dict(), "meta": meta}, path)


def load(path, device: str = "cpu") -> tuple[Policy, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    p = Policy().to(device)
    p.load_state_dict(ck["state_dict"])
    return p.eval(), ck["meta"]
