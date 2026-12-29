"""3D Gaussian Splatting basics for the lesson (our own code, CPU, torch).

3DGS (Kerbl et al., SIGGRAPH 2023) stores a scene as N Gaussians. Gaussian i has a center mu_i, a covariance
Sigma_i = R_i diag(s_i)^2 R_i^T, an opacity o_i and a color c_i. VLSplat adds a 16-dim object feature f_i; the CUDA
rasterizer of the pinned commit renders it next to the color (submodules/diff-gaussian-rasterization,
render_object output).

Rendering a pixel p:
    1. Project each Gaussian to the image: 2D mean m_i, 2D covariance Sigma'_i = J W Sigma_i W^T J^T (EWA splatting,
       Zwicker et al. 2001; 3DGS Eq. 5). W is the world-to-camera rotation, J the Jacobian of the projection.
    2. alpha_i(p) = o_i exp(-0.5 (p - m_i)^T Sigma'_i^-1 (p - m_i)), clipped to 0.99.
    3. Sort by depth and composite front to back: C(p) = sum_i c_i alpha_i prod_{j<i} (1 - alpha_j).
The same weights give the feature image F(p) = sum_i f_i alpha_i prod_{j<i} (1 - alpha_j).
"""
from __future__ import annotations

import numpy as np
import torch


def project_covariance(mu_cam: np.ndarray, cov_world: np.ndarray, r_cw: np.ndarray, fx: float, fy: float):
    """2D covariance of a 3D Gaussian under a pinhole camera (first-order, EWA). mu_cam is in camera coordinates."""
    x, y, z = mu_cam
    j = np.array([[fx / z, 0.0, -fx * x / z ** 2], [0.0, fy / z, -fy * y / z ** 2]])
    t = j @ r_cw
    return t @ cov_world @ t.T


def composite(alpha: torch.Tensor, values: torch.Tensor, background: torch.Tensor | None = None):
    """Front-to-back alpha compositing.

    alpha: (N, P) per Gaussian and pixel, already sorted front (row 0) to back. values: (N, C).
    Returns (P, C) composited values and (P,) final transmittance T = prod_i (1 - alpha_i).
    """
    one_minus = 1.0 - alpha
    trans = torch.cumprod(torch.cat([torch.ones_like(alpha[:1]), one_minus[:-1]], dim=0), dim=0)
    weights = alpha * trans  # (N, P)
    out = weights.T @ values
    t_final = trans[-1] * one_minus[-1]
    if background is not None:
        out = out + t_final[:, None] * background[None, :]
    return out, t_final


def gaussian_alpha(means: torch.Tensor, cov2d: torch.Tensor, opacity: torch.Tensor, height: int, width: int):
    """alpha_i(p) of N 2D Gaussians on an H x W pixel grid (pixel centers at integer + 0.5), clipped to 0.99."""
    ys, xs = torch.meshgrid(torch.arange(height, dtype=means.dtype) + 0.5,
                            torch.arange(width, dtype=means.dtype) + 0.5, indexing="ij")
    p = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=1)  # (P, 2)
    d = p[None, :, :] - means[:, None, :]  # (N, P, 2)
    inv = torch.linalg.inv(cov2d)  # (N, 2, 2)
    q = torch.einsum("npi,nij,npj->np", d, inv, d)
    return torch.clamp(opacity[:, None] * torch.exp(-0.5 * q), max=0.99)


def render(means: torch.Tensor, cov2d: torch.Tensor, opacity: torch.Tensor, colors: torch.Tensor,
           depth: torch.Tensor, height: int, width: int, background: torch.Tensor | None = None):
    """Render N 2D Gaussians (already projected) to an (H, W, C) image; also returns the alpha map (H, W)."""
    order = torch.argsort(depth)
    a = gaussian_alpha(means[order], cov2d[order], opacity[order], height, width)
    img, t_final = composite(a, colors[order], background)
    return img.reshape(height, width, -1), (1.0 - t_final).reshape(height, width)
