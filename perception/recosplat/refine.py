"""Photometric refinement of camera poses on a fixed scene, for any differentiable renderer.

Pose-free models are scored with it: the target poses start at the aligned true poses, and 100 steps of Adam reduce
the colour error against the target pictures (paper, section "Metrics": 100 iterations with the rendering loss).
The refined value therefore uses the target pictures. It measures the scene, not the poses. Own code; the settings
(learning rate 0.005, MSE + 0.05 LPIPS) are those of the paper and of the upstream evaluation configuration.
"""

from __future__ import annotations

import torch


def se3_matrix(xi: torch.Tensor) -> torch.Tensor:
    """(V, 6) twists (translation, rotation) to (V, 4, 4) rigid motions, with the matrix exponential."""
    t, w = xi[:, :3], xi[:, 3:]
    zero = torch.zeros_like(w[:, 0])
    rows = [torch.stack([zero, -w[:, 2], w[:, 1], t[:, 0]], 1), torch.stack([w[:, 2], zero, -w[:, 0], t[:, 1]], 1),
            torch.stack([-w[:, 1], w[:, 0], zero, t[:, 2]], 1), torch.stack([zero] * 4, 1)]
    return torch.linalg.matrix_exp(torch.stack(rows, 1))


def refine_poses(render, T_wc: torch.Tensor, target: torch.Tensor, steps: int = 100, lr: float = 0.005,
                 lpips_net=None, lpips_weight: float = 0.05) -> torch.Tensor:
    """render(T_wc) -> (V, 3, H, W). Each step moves the camera in its own frame and restarts the twist at zero."""
    T = T_wc.detach().clone()
    xi = torch.zeros(len(T), 6, device=T.device, dtype=T.dtype, requires_grad=True)
    opt = torch.optim.Adam([xi], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        img = render(T @ se3_matrix(xi)).clamp(0, 1)
        loss = ((img - target) ** 2).mean()
        if lpips_net is not None:
            loss = loss + lpips_weight * lpips_net(img, target, normalize=True).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            T = T @ se3_matrix(xi)
            xi.zero_()
    return T.detach()
