"""Procedural table textures (ours). Only numpy.

RoboSplat paints new table and background planes with COCO images (augment_util.py:61-71 at commit 372c9c7). This
lesson uses no image data set: it draws one of four texture families (checker, stripes, blobs, smooth noise) with
random colours. The generator of the training edits and the generator of the evaluation use different seeds
(pins.GEN_SEED and pins.EVAL_SEED), so every evaluation texture is new to every policy.
"""

from __future__ import annotations

import numpy as np

FAMILIES = ("checker", "stripes", "blobs", "noise")


def _smooth_noise(rng: np.random.Generator, size: int, cells: int, channels: int) -> np.ndarray:
    """Bilinear upsampling of a random cells x cells grid: values in [0, 1]."""
    g = rng.uniform(0, 1, (cells + 1, cells + 1, channels))
    x = np.linspace(0, cells, size, endpoint=False)
    i = x.astype(int)
    f = (x - i)[:, None]
    rows = g[i] * (1 - f)[..., None] + g[i + 1] * f[..., None]          # (size, cells+1, C)
    cols = rows[:, i] * (1 - f.T)[..., None] + rows[:, i + 1] * f.T[..., None]
    return cols


def make(rng: np.random.Generator, size: int = 256, family: str | None = None) -> np.ndarray:
    """One texture image (size, size, 3) uint8."""
    family = family or FAMILIES[rng.integers(len(FAMILIES))]
    colors = rng.uniform(0, 1, (3, 3))
    yy, xx = np.mgrid[0:size, 0:size] / size
    if family == "checker":
        n = rng.integers(3, 16)
        idx = ((xx * n).astype(int) + (yy * n).astype(int)) % 2
        img = colors[idx]
    elif family == "stripes":
        n, ang = rng.integers(3, 20), rng.uniform(0, np.pi)
        u = xx * np.cos(ang) + yy * np.sin(ang)
        img = colors[(u * n).astype(int) % rng.integers(2, 4)]
    elif family == "blobs":
        v = _smooth_noise(rng, size, int(rng.integers(3, 9)), 1)[..., 0]
        img = colors[np.digitize(v, np.quantile(v, [0.33, 0.66]))]
    elif family == "noise":
        img = _smooth_noise(rng, size, int(rng.integers(4, 24)), 3)
    else:
        raise ValueError(family)
    img = img * rng.uniform(0.6, 1.0) + rng.normal(0, 0.03, img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)
