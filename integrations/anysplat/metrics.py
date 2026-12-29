"""Image metrics of the lesson: PSNR and SSIM written from their definitions, LPIPS from the lpips package.

PSNR = 10 log10(1 / MSE) for images in [0, 1].
SSIM (Wang et al. 2004): local means, variances and covariance under an 11 x 11 Gaussian window (sigma 1.5),
SSIM = (2 mu_x mu_y + C1)(2 s_xy + C2) / ((mu_x^2 + mu_y^2 + C1)(s_x^2 + s_y^2 + C2)), C1 = (0.01)^2,
C2 = (0.03)^2, averaged over the valid window positions and the colour channels. The settings match the
upstream metric (skimage structural_similarity with win_size 11 and gaussian_weights, upstream
src/evaluation/metrics.py:41-50); tests/test_metrics.py checks the match.
LPIPS (Zhang et al. 2018): distance of VGG-16 features, net="vgg" as upstream (src/evaluation/metrics.py:22-24).
"""

from __future__ import annotations

import math

import numpy as np


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR in dB of two images in [0, 1] (any shape)."""
    a = np.clip(np.asarray(a, np.float64), 0, 1)
    b = np.clip(np.asarray(b, np.float64), 0, 1)
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else -10.0 * math.log10(mse)


def _gauss_kernel(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    x = np.arange(size) - (size - 1) / 2
    g = np.exp(-(x**2) / (2 * sigma**2))
    return g / g.sum()


def _filter_valid(img: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Separable correlation of a 2D image with g, keeping only the positions where the window fits."""
    k = len(g)
    h, w = img.shape
    rows = sum(g[i] * img[i:h - k + 1 + i, :] for i in range(k))
    return sum(g[j] * rows[:, j:w - k + 1 + j] for j in range(k))


def ssim(a: np.ndarray, b: np.ndarray, win: int = 11, sigma: float = 1.5) -> float:
    """SSIM of two (H, W, 3) or (H, W) images in [0, 1], with the sample-covariance correction of skimage."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.ndim == 2:
        a, b = a[..., None], b[..., None]
    g = _gauss_kernel(win, sigma)
    c1, c2 = 0.01**2, 0.03**2
    n = win * win
    cov_norm = n / (n - 1)  # skimage uses the unbiased estimate
    vals = []
    for c in range(a.shape[-1]):
        x, y = a[..., c], b[..., c]
        mx, my = _filter_valid(x, g), _filter_valid(y, g)
        sxx = cov_norm * (_filter_valid(x * x, g) - mx * mx)
        syy = cov_norm * (_filter_valid(y * y, g) - my * my)
        sxy = cov_norm * (_filter_valid(x * y, g) - mx * my)
        s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sxx + syy + c2))
        # Only window positions inside the image: skimage filters the full image and then crops
        # (win - 1) / 2 pixels at each border, which leaves the same positions.
        vals.append(s.mean())
    return float(np.mean(vals))


class Lpips:
    """LPIPS with the VGG network; inputs (V, 3, H, W) torch tensors in [0, 1]."""

    def __init__(self, device):
        import lpips

        self.net = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()

    def __call__(self, a, b) -> np.ndarray:
        import torch

        with torch.no_grad():
            return self.net(a, b, normalize=True).flatten().cpu().numpy()
