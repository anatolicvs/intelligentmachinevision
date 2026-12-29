"""Differentiable SSIM for (B, 3, H, W) images (Gaussian window 11, sigma 1.5), as in integrations/anysplat."""
import torch
import torch.nn.functional as F


def ssim(x: torch.Tensor, y: torch.Tensor, win: int = 11, sigma: float = 1.5) -> torch.Tensor:
    g = torch.exp(-((torch.arange(win, device=x.device) - (win - 1) / 2) ** 2) / (2 * sigma**2))
    g = (g / g.sum()).float()
    k = (g[:, None] @ g[None, :]).expand(3, 1, win, win).contiguous()

    def f(z):
        return F.conv2d(z, k, groups=3)

    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx**2, f(y * y) - my**2, f(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sxx + syy + c2))
    return s.mean()
