"""The MuJoCo scenes of integrations/anysplat as streams, and one scoring function for every model.

The scenes come from `integrations.anysplat.scenes` (448 x 448 pixels, true K, true poses, true depth). Views with
index % 5 == 2 are held out. A stream takes N of the other views, evenly spaced, in the order of the camera path.
ReCoSplat reads 224 x 224 pixels, so each 2 x 2 block becomes one pixel. All scores use the 224 x 224 pictures.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from integrations.anysplat import geometry as G
from integrations.anysplat import metrics as M
from perception.recosplat.refine import refine_poses

SKY_DEPTH = 100.0


@dataclass
class Views:
    name: str
    path: str
    texture: str
    seed: int
    rgb448: np.ndarray  # (V, 448, 448, 3) uint8
    rgb: np.ndarray  # (V, 224, 224, 3) float32 in [0, 1]
    depth: np.ndarray  # (V, 224, 224) metres
    T_wc: np.ndarray  # (V, 4, 4)
    K: np.ndarray  # (3, 3) normalized by the image size


def halve(a: np.ndarray) -> np.ndarray:
    """Mean of each 2 x 2 block of (V, H, W, ...)."""
    v, h, w = a.shape[:3]
    return a.reshape(v, h // 2, 2, w // 2, 2, *a.shape[3:]).mean((2, 4))


def load_views(file: Path) -> Views:
    d = np.load(file)
    rgb = d["rgb"]
    K = d["K"].copy()
    K[0] /= rgb.shape[2]
    K[1] /= rgb.shape[1]
    return Views(file.stem, str(d["path"]), str(d["texture"]), int(d["seed"]), rgb,
                 halve(rgb.astype(np.float32) / 255.0), halve(d["depth"]), d["T_wc"], K)


def split(total: int, every: int = 5, offset: int = 2) -> tuple[list[int], list[int]]:
    """(views for the stream, held-out views)"""
    held = [i for i in range(total) if i % every == offset]
    return [i for i in range(total) if i % every != offset], held


def pick(pool: list[int], n: int) -> list[int]:
    return [pool[i] for i in np.round(np.linspace(0, len(pool) - 1, n)).astype(int)]


def held_out_sample(held: list[int], n: int = 16) -> list[int]:
    return held if len(held) <= n else pick(held, n)


def to_tensor(rgb: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))).float().to(device)


def image_scores(pred: torch.Tensor, gt: torch.Tensor, lp: M.Lpips | None) -> dict[str, float]:
    """PSNR, SSIM and (with a network) LPIPS (VGG), each the mean over the views. `psnr_views` keeps each view."""
    pred, gt = pred.clamp(0, 1).float(), gt.float()
    p, g = (x.cpu().numpy().transpose(0, 2, 3, 1) for x in (pred, gt))
    each = [M.psnr(a, b) for a, b in zip(p, g)]
    out = {"psnr": float(np.mean(each)), "psnr_views": each,
           "ssim": float(np.mean([M.ssim(a, b) for a, b in zip(p, g)]))}
    return out if lp is None else out | {"lpips": float(np.mean(lp(pred, gt)))}


def pose_scores(T_true: np.ndarray, T_pred: np.ndarray) -> dict[str, float]:
    """Absolute errors after one Sim(3) alignment of the camera centres, and scale-free pair errors."""
    pe = G.pose_errors_after_sim3(T_true, T_pred)
    rre, rta = G.relative_pose_errors(T_true, T_pred)
    extent = np.linalg.norm(T_true[:, None, :3, 3] - T_true[None, :, :3, 3], axis=-1).max()
    return {"rot_err_deg": pe["rot_err_mean_deg"], "ate_m": pe["ate_rmse_m"], "ate_rel": pe["ate_rmse_m"] / extent,
            "rre_deg": float(rre.mean()), "rta_deg": float(rta.mean()),
            **{f"auc{k}": G.pose_auc(rre, rta, k) for k in (5, 10, 20)}}


def depth_scores(true: np.ndarray, pred: np.ndarray, scale: float) -> dict[str, float]:
    """AbsRel with one scale for the whole stream, and with the best scale of each picture."""
    one = [G.depth_errors(t, p, t < SKY_DEPTH, scale=scale)["absrel"] for t, p in zip(true, pred)]
    own = [G.depth_errors(t, p, t < SKY_DEPTH)["absrel"] for t, p in zip(true, pred)]
    return {"depth_absrel": float(np.nanmean(one)), "depth_absrel_median": float(np.nanmean(own))}


def map_targets(T_true: np.ndarray, T_pred: np.ndarray, T_targets: np.ndarray) -> tuple[float, np.ndarray]:
    """True target poses in the world of the model, through the Sim(3) of the stream views. Returns its scale too."""
    s, R, t = G.umeyama_sim3(T_true[:, :3, 3], T_pred[:, :3, 3])
    return s, np.stack([G.apply_sim3_to_pose(s, R, t, T) for T in T_targets])


def held_out_scores(render, T_targets: np.ndarray, gt: torch.Tensor, lp: M.Lpips | None, refine: bool,
                    batch: int = 4) -> dict:
    """render(T) -> (V, 3, 224, 224). "known" scores the mapped true poses, "refined" 100 photometric steps later.

    The views go through in batches: a scene of 256 views holds about 10 million Gaussians, and each view of one
    rasterizer call needs its own copy of their projections. The pose of one view does not depend on another view."""
    T = torch.tensor(T_targets, dtype=torch.float32, device=gt.device)

    def draw(poses):
        with torch.no_grad():
            return torch.cat([render(p) for p in poses.split(batch)])

    row = {f"known_{k}": v for k, v in image_scores(draw(T), gt, lp).items()}
    if refine:
        net = None if lp is None else lp.net
        Tr = torch.cat([refine_poses(render, p, g, lpips_net=net) for p, g in zip(T.split(batch), gt.split(batch))])
        row |= {f"refined_{k}": v for k, v in image_scores(draw(Tr), gt, lp).items()}
    return row
