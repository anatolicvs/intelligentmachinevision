"""Sparse tracks into the dense term: bilinear splatting. Own implementation of paper Section 3.2.2. No upstream code.

ViPE does not give a sparse track its own residual. It spreads ("splats") the flow of each track onto the four
nearest pixels of the coarse grid. Then the dense term of Eq. 2 uses these splatted targets with their own weights
(third_party/vipe/vipe/slam/components/sparse_tracks/__init__.py:67-134). So the Hessian keeps its simple form:
one disparity for each residual.

Pixel centers sit at integer coordinates here: pixel (x, y) covers [x - 0.5, x + 0.5).
"""

from __future__ import annotations

import numpy as np


def splat(values: np.ndarray, uv: np.ndarray, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Spread values (K, C) at positions uv (K, 2) onto a (height, width) grid with bilinear weights.

    Returns the weighted mean (height, width, C) and the weight sum (height, width). Each weight is in [0, 1],
    and the four weights of one point add up to 1.
    """
    values = np.asarray(values, dtype=float)
    uv = np.asarray(uv, dtype=float)
    x0 = np.floor(uv[:, 0]).astype(int)
    y0 = np.floor(uv[:, 1]).astype(int)
    wx = uv[:, 0] - x0
    wy = uv[:, 1] - y0
    acc = np.zeros((height, width, values.shape[1]))
    wsum = np.zeros((height, width))
    for dx, dy, w in ((0, 0, (1 - wx) * (1 - wy)), (1, 0, wx * (1 - wy)), (0, 1, (1 - wx) * wy), (1, 1, wx * wy)):
        xs, ys = x0 + dx, y0 + dy
        ok = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        np.add.at(acc, (ys[ok], xs[ok]), values[ok] * w[ok, None])
        np.add.at(wsum, (ys[ok], xs[ok]), w[ok])
    mean = np.where(wsum[..., None] > 0, acc / np.maximum(wsum[..., None], 1e-12), 0.0)
    return mean, wsum

