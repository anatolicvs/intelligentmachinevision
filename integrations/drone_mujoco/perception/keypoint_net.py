"""Part 6, model: a gate-corner keypoint network.

ResNet-18 trunk (torchvision; stride 32) -> 3 transposed convolutions (stride 4) -> one heatmap per corner ->
soft-argmax. The decoder follows "Simple Baselines for Human Pose Estimation and Tracking" (Xiao et al.,
ECCV 2018, arXiv 1804.06208, Section 2); the soft-argmax (integral regression) follows "Integral Human Pose
Regression" (Sun et al., ECCV 2018, arXiv 1711.08229, Eq. 1-3). The output is sub-pixel and differentiable,
so an L1 loss on the pixel coordinates trains it end to end.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

IMAGENET_MEAN = (0.485, 0.456, 0.406)  # torchvision ResNet18_Weights.IMAGENET1K_V1 transforms
IMAGENET_STD = (0.229, 0.224, 0.225)
STRIDE = 4


class KeypointNet(nn.Module):
    def __init__(self, pretrained: bool, n_keypoints: int = 4, width: int = 128) -> None:
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        self.trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        layers, cin = [], 512
        for _ in range(3):  # stride 32 -> 4
            layers += [nn.ConvTranspose2d(cin, width, 4, stride=2, padding=1, bias=False), nn.BatchNorm2d(width),
                       nn.ReLU(inplace=True)]
            cin = width
        self.decoder = nn.Sequential(*layers)
        self.head = nn.Conv2d(width, n_keypoints, 1)
        self.beta = nn.Parameter(torch.tensor(1.0))  # softmax temperature, learned

    def heatmaps(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.decoder(self.trunk(x)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (N, 3, H, W), normalized. Returns corners (N, K, 2) in input pixels (u, v) and a score (N, K)."""
        h = self.heatmaps(x).float()
        n, k, hh, ww = h.shape
        p = F.softmax(h.reshape(n, k, -1) * self.beta.float(), dim=-1).reshape(n, k, hh, ww)
        ys = torch.arange(hh, device=x.device, dtype=p.dtype)
        xs = torch.arange(ww, device=x.device, dtype=p.dtype)
        u = (p.sum(2) * xs).sum(-1)
        v = (p.sum(3) * ys).sum(-1)
        # heatmap cell centre j maps to input pixel (j + 0.5) * STRIDE - 0.5 (pixel centres at integers)
        corners = torch.stack([(u + 0.5) * STRIDE - 0.5, (v + 0.5) * STRIDE - 0.5], -1)
        score = p.reshape(n, k, -1).amax(-1)
        return corners, score


def normalize(images_uint8_nhwc: torch.Tensor) -> torch.Tensor:
    """uint8 (N, H, W, 3) RGB -> float (N, 3, H, W), ImageNet mean and std."""
    x = images_uint8_nhwc.permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
