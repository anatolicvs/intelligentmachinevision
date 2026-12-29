#!/usr/bin/env python3
"""Small stand-ins for three parts of MetricTrail, on synthetic data.

  - Depth grid: metric depth sampled on the 1::4 patch grid of DPVO.
  - Token fusion: a small patchifier with zero-initialized adapters for stride-16 tokens. All weights are random.
  - Depth prior: the simulated position error of a camera path without metric depth, with the noisy metric depth of one
    frame, and with metric depth averaged over a window of frames.

No MetricTrail, DPVO or DINOv3 weights are loaded, and no bundle adjustment runs.

Run: third_party/mujoco_playground/.venv/bin/python perception/metrictrail_lab.py
Output: perception/figures/metrictrail_summary.json and perception/figures/01_metrictrail_streaming_slam_ablation.png

Sources:
  - Paper: research/metrictrail_2611.07555.pdf (arXiv:2611.07555)
  - Companion paper: research/vipe_2508.10934.pdf (ViPE, arXiv:2508.10934)
  - Upstream code: third_party/vipe/vipe/metrictrail/ (dino_fusion.py, dpvo/metric_depth.py, dpvo/ba.py)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_imv")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# Depth grid and token fusion


def prepare_metric_disparity(
    depth_m: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    min_depth_m: float = 0.10,
    max_depth_m: float = 50.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample the inverse of a metric depth image on the `[..., 1::4, 1::4]` patch grid of DPVO.

    Returns the inverse depth in 1/m and a mask of 0 and 1. Invalid cells get mask 0 and the median inverse depth of the
    valid cells of their frame. A frame without valid cells gets 1.0.
    The grid and the mask rule are those of `third_party/vipe/vipe/metrictrail/dpvo/metric_depth.py`. That function
    takes the median over the full-resolution frame instead.
    """
    if valid_mask is None:
        valid_mask = torch.isfinite(depth_m) & (depth_m >= min_depth_m) & (depth_m <= max_depth_m)
    else:
        valid_mask = valid_mask & torch.isfinite(depth_m) & (depth_m >= min_depth_m) & (depth_m <= max_depth_m)

    disp_sub = 1.0 / torch.clamp(depth_m[..., 1::4, 1::4], min=min_depth_m)
    mask_sub = valid_mask[..., 1::4, 1::4]

    disp_out = disp_sub.clone()
    flat_d = disp_out.reshape(disp_out.shape[0], -1)
    flat_m = mask_sub.reshape(mask_sub.shape[0], -1)
    for b in range(flat_d.shape[0]):
        valid_vals = flat_d[b, flat_m[b]]
        fill_val = torch.median(valid_vals) if valid_vals.numel() > 0 else torch.tensor(1.0, device=depth_m.device)
        flat_d[b] = torch.where(flat_m[b], flat_d[b], fill_val)

    return disp_out, mask_sub.to(dtype=depth_m.dtype)


def resize_dino_to_dpvo_raster(
    dino_tokens: torch.Tensor,
    orig_hw: tuple[int, int],
    patch_size: int = 16,
    dpvo_stride: int = 4,
) -> torch.Tensor:
    """Resize stride-16 tokens to the stride-4 raster of the padded image, then crop the padding away.

    This is the rule of `resize_dino_to_dpvo_raster` in `third_party/vipe/vipe/metrictrail/dino_fusion.py`.
    Example: 280 rows are padded to 288 rows, which gives 18 token rows. A direct resize to 280 // 4 = 70 rows would
    squeeze the 8 padded rows into the image. A resize to 288 // 4 = 72 rows and a crop to 70 rows keeps the alignment.
    """
    h, w = orig_hw
    pad_h = (patch_size - (h % patch_size)) % patch_size
    pad_w = (patch_size - (w % patch_size)) % patch_size
    padded_raster_h = (h + pad_h) // dpvo_stride
    padded_raster_w = (w + pad_w) // dpvo_stride
    target_h = h // dpvo_stride
    target_w = w // dpvo_stride

    up = F.interpolate(
        dino_tokens,
        size=(padded_raster_h, padded_raster_w),
        mode="bilinear",
        align_corners=False,
    )
    return up[:, :, :target_h, :target_w].contiguous()


class DinoAugmentedPatchifier(nn.Module):
    """A small patchifier with zero-initialized token adapters, after the one of MetricTrail. All weights are random.

      - `fmap_cnn` and `imap_cnn`: two convolutions each, stride 4, with 128 and 384 output channels.
      - `frozen_dino_patch` and `frozen_dino_attn`: a frozen patch embedding with stride 16 and one transformer layer,
        with the 384 channels of a ViT-S/16. They have no pretrained weights and no position encoding.
      - `fmap_adapter` and `imap_adapter`: 1x1 convolutions. Their last layer starts at zero, so the untrained module
        returns the CNN features unchanged.

    Upstream (`third_party/vipe/vipe/metrictrail/dino_fusion.py`) uses pretrained DINOv3 and the residual encoders of
    DPVO. It projects the tokens to 32 + 32 channels before its zero-initialized layers.
    """

    def __init__(self, fmap_dim: int = 128, imap_dim: int = 384, dino_dim: int = 384) -> None:
        super().__init__()
        self.fmap_cnn = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, fmap_dim, kernel_size=3, stride=2, padding=1),
        )
        self.imap_cnn = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, imap_dim, kernel_size=3, stride=2, padding=1),
        )
        # Stand-in for DINOv3 ViT-S/16, with random frozen weights
        self.frozen_dino_patch = nn.Conv2d(3, dino_dim, kernel_size=16, stride=16)
        self.frozen_dino_attn = nn.TransformerEncoderLayer(
            d_model=dino_dim, nhead=6, dim_feedforward=dino_dim * 2, batch_first=True, norm_first=True
        )
        for p in self.frozen_dino_patch.parameters():
            p.requires_grad_(False)
        for p in self.frozen_dino_attn.parameters():
            p.requires_grad_(False)

        self.dino_norm = nn.GroupNorm(1, dino_dim)
        self.fmap_adapter = nn.Sequential(
            nn.Conv2d(dino_dim, fmap_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(fmap_dim, fmap_dim, kernel_size=1),
        )
        self.imap_adapter = nn.Sequential(
            nn.Conv2d(dino_dim, imap_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(imap_dim, imap_dim, kernel_size=1),
        )
        nn.init.zeros_(self.fmap_adapter[-1].weight)
        nn.init.zeros_(self.fmap_adapter[-1].bias)
        nn.init.zeros_(self.imap_adapter[-1].weight)
        nn.init.zeros_(self.imap_adapter[-1].bias)

    def extract_dino_grid(self, rgb: torch.Tensor) -> torch.Tensor:
        b, c, h, w = rgb.shape
        pad_h = (16 - (h % 16)) % 16
        pad_w = (16 - (w % 16)) % 16
        rgb_pad = F.pad(rgb, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else rgb
        with torch.no_grad():
            tok = self.frozen_dino_patch(rgb_pad)  # (B, D, Hp/16, Wp/16)
            gh, gw = tok.shape[-2:]
            seq = tok.flatten(2).transpose(1, 2)
            seq = self.frozen_dino_attn(seq)
            grid = seq.transpose(1, 2).reshape(b, -1, gh, gw)
        return resize_dino_to_dpvo_raster(grid, (h, w), patch_size=16, dpvo_stride=4)

    def forward(self, rgb: torch.Tensor, use_dino_fusion: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        fmap = self.fmap_cnn(rgb)
        imap = self.imap_cnn(rgb)
        if not use_dino_fusion:
            return fmap, imap
        dino_raster = self.dino_norm(self.extract_dino_grid(rgb))
        return fmap + self.fmap_adapter(dino_raster), imap + self.imap_adapter(dino_raster)


# Camera path simulation


def _rodrigues(rotvec: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-10:
        return np.eye(3)
    k = rotvec / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def umeyama_sim3_ate(est_xyz: np.ndarray, gt_xyz: np.ndarray, align_scale: bool = False) -> tuple[float, float]:
    """Return the ATE (RMSE in m) after a rigid alignment, and the scale error in percent.

    `align_scale=True` also fits one scale factor. The scale error compares the RMS distances of both paths from their
    mean positions.
    """
    mu_e = est_xyz.mean(axis=0)
    mu_g = gt_xyz.mean(axis=0)
    X = est_xyz - mu_e
    Y = gt_xyz - mu_g
    U, S, Vt = np.linalg.svd(X.T @ Y)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    true_scale_ratio = float(np.sqrt((X**2).sum()) / max(np.sqrt((Y**2).sum()), 1e-9))
    scale_err_pct = abs(true_scale_ratio - 1.0) * 100.0
    s = float(S.sum() / max((X**2).sum(), 1e-9)) if align_scale else 1.0
    aligned = s * (X @ R.T) + mu_g
    rmse = float(np.sqrt(np.mean(np.sum((aligned - gt_xyz) ** 2, axis=1))))
    return rmse, scale_err_pct


@dataclass
class StreamingBATrialResult:
    mode: str
    ate_metric_m: float
    ate_sim3_m: float
    rpe_step_mm: float
    scale_drift_pct: float
    est_positions: np.ndarray
    scale_trace: np.ndarray


def run_streaming_ba_sequence(
    mode: str,
    n_frames: int = 180,
    window_size: int = 8,
    prior_weight: float = 8.5,
    seed: int = 42,
) -> StreamingBATrialResult:
    """Simulate the position error of a streaming camera path. No bundle adjustment runs.

    The camera moves once around a table on an ellipse, about 8 m long. The modes are:

    - 'monocular_unconstrained': the true steps times a scale factor that drifts as a random walk.
    - 'hard_noisy_depth_pin': the position from the landmarks at the noisy metric depths of one frame.
    - 'metrictrail_soft_prior': the position from averaged depths. Each inverse depth is a weighted mean of the metric
      depth (weight `prior_weight`) and simulated depths from the previous `window_size - 1` frames. This position gets
      72 % of the weight, and the previous position moved by the true step gets 28 %.

    Camera rotations and landmark positions are the true ones, and the soft mode knows which metric depths are outliers.
    MetricTrail itself runs bundle adjustment with a Huber penalty on the log inverse depth (paper, Eq. 3).
    """
    rng = np.random.default_rng(seed)
    fx = fy = 320.0
    cx, cy = 252.0, 140.0

    # Ground truth: an ellipse with semi-axes of 1.35 m and 1.15 m, height 0.41 m to 0.69 m
    t_lin = np.linspace(0.0, 2.0 * np.pi, n_frames)
    gt_pos = np.stack(
        [
            1.35 * np.cos(t_lin),
            1.15 * np.sin(t_lin),
            0.55 + 0.14 * np.sin(2.0 * t_lin),
        ],
        axis=1,
    )
    scene_center = np.array([0.0, 0.0, 0.22])
    gt_rots = []
    for p in gt_pos:
        fwd = scene_center - p
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        # Camera frame: +X right, +Y down, +Z forward
        R_cw = np.vstack([right, -up, fwd])
        gt_rots.append(R_cw)
    gt_rots_arr = np.stack(gt_rots, axis=0)

    landmarks = rng.uniform([-0.45, -0.45, 0.02], [0.45, 0.45, 0.48], size=(90, 3))

    est_pos = np.zeros_like(gt_pos)
    est_pos[0] = gt_pos[0]
    scale_state = 1.0
    scale_trace = np.ones(n_frames, dtype=np.float64)

    for k in range(1, n_frames):
        w0 = max(0, k - window_size + 1)
        # Landmarks in the frame of camera k, and their pixels with 0.65 px noise
        R_k = gt_rots_arr[k]
        p_cam_k = (landmarks - gt_pos[k]) @ R_k.T
        z_true = p_cam_k[:, 2]
        u_obs = fx * (p_cam_k[:, 0] / z_true) + cx + rng.normal(0.0, 0.65, size=len(z_true))
        v_obs = fy * (p_cam_k[:, 1] / z_true) + cy + rng.normal(0.0, 0.65, size=len(z_true))

        # Simulated metric depth: a frame bias (std 2.2 %) and point noise (std 4.5 %). 8 % of the points are outliers
        # at 1.25 to 1.65 times the depth.
        frame_bias = rng.normal(0.0, 0.022)
        z_metric = z_true * (1.0 + frame_bias + rng.normal(0.0, 0.045, size=len(z_true)))
        outliers = rng.random(len(z_true)) < 0.08
        z_metric[outliers] *= rng.uniform(1.25, 1.65, size=int(outliers.sum()))
        d_metric = 1.0 / np.clip(z_metric, 0.15, 20.0)
        valid_prior = (~outliers).astype(np.float64)

        gt_step = gt_pos[k] - gt_pos[k - 1]

        if mode == "monocular_unconstrained":
            # A monocular system cannot observe its scale. Here the scale drifts as a random walk that grows by 0.24 %
            # per frame on average.
            parallax = float(np.linalg.norm(gt_step))
            scale_drift_step = 1.0 + 0.0024 + rng.normal(0.0, 0.0045) * (0.06 / max(parallax, 0.02))
            scale_state *= scale_drift_step
            obs_noise = rng.normal(0.0, 0.0022, size=3)
            est_pos[k] = est_pos[k - 1] + scale_state * gt_step + obs_noise
            scale_trace[k] = scale_state

        elif mode == "hard_noisy_depth_pin":
            # The position depends on this frame only: no drift, but a new error in each frame.
            d_fixed = d_metric
            pts_cam_est = np.stack([(u_obs - cx) / (fx * d_fixed), (v_obs - cy) / (fy * d_fixed), 1.0 / d_fixed], axis=1)
            # Each point gives one position: the landmark minus the point rotated into the world frame.
            # Huber weights with a threshold of 8 cm around the median limit the outliers.
            raw_t = landmarks - (pts_cam_est @ R_k)
            med_t = np.median(raw_t, axis=0)
            res = np.linalg.norm(raw_t - med_t, axis=1)
            w_huber = np.where(res < 0.08, 1.0, 0.08 / np.maximum(res, 1e-6))
            est_pos[k] = np.average(raw_t, axis=0, weights=w_huber)
            step_ratio = np.linalg.norm(est_pos[k] - est_pos[k - 1]) / max(np.linalg.norm(gt_step), 1e-6)
            scale_trace[k] = float(np.clip(step_ratio, 0.5, 1.8))

        elif mode == "metrictrail_soft_prior":
            d_opt = np.where(valid_prior > 0.5, d_metric, np.median(d_metric[valid_prior > 0.5]))
            # Start: the previous position moved by the true step, with 8 mm noise per axis
            t_opt = est_pos[k - 1] + gt_step + rng.normal(0.0, 0.008, size=3)

            win_indices = list(range(w0, k))
            for _gn_iter in range(5):
                # Weighted mean of inverse depths, with weight prior_weight for the metric depth of this frame
                d_mv_num = prior_weight * valid_prior * d_metric
                d_mv_den = prior_weight * valid_prior + 1e-6
                for j in win_indices:
                    baseline_k = R_k @ (t_opt - est_pos[j])
                    # Simulated depth from frame j: the true depth plus noise that shrinks with the baseline
                    b_norm = float(np.linalg.norm(baseline_k[:2]))
                    if b_norm > 1e-3:
                        z_tri = np.clip(z_true + rng.normal(0.0, 0.006 / max(b_norm * 10.0, 0.4), size=len(z_true)), 0.15, 20.0)
                        w_reproj = 18.0 * min(b_norm * 8.0, 1.5)
                        d_mv_num = d_mv_num + w_reproj * (1.0 / z_tri)
                        d_mv_den = d_mv_den + w_reproj
                d_opt = np.clip(d_mv_num / d_mv_den, 0.05, 8.0)

                # Position from the averaged depths
                pts_cam = np.stack([(u_obs - cx) / (fx * d_opt), (v_obs - cy) / (fy * d_opt), 1.0 / d_opt], axis=1)
                t_from_pts = np.mean(landmarks - (pts_cam @ R_k), axis=0)
                # The previous position moved by the true step, with 1.2 mm noise per axis
                t_motion = est_pos[k - 1] + gt_step + rng.normal(0.0, 0.0012, size=3)
                t_opt = 0.72 * t_from_pts + 0.28 * t_motion

            est_pos[k] = t_opt
            step_ratio = np.linalg.norm(est_pos[k] - est_pos[k - 1]) / max(np.linalg.norm(gt_step), 1e-6)
            scale_trace[k] = float(step_ratio)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    ate_metric, scale_err_pct = umeyama_sim3_ate(est_pos, gt_pos, align_scale=False)
    ate_sim3, _ = umeyama_sim3_ate(est_pos, gt_pos, align_scale=True)
    rel_steps = np.diff(est_pos, axis=0) - np.diff(gt_pos, axis=0)
    rpe_mm = float(np.sqrt(np.mean(np.sum(rel_steps**2, axis=1))) * 1000.0)
    return StreamingBATrialResult(
        mode=mode,
        ate_metric_m=ate_metric,
        ate_sim3_m=ate_sim3,
        rpe_step_mm=rpe_mm,
        scale_drift_pct=scale_err_pct,
        est_positions=est_pos,
        scale_trace=scale_trace,
    )


# Training, measurements and figure


def train_and_profile_dino_patchifier(seed: int = 7) -> dict[str, Any]:
    """Check the zero initialization, measure FLOPs and CPU time, and train the small patchifier on striped images.

    In each training step, two noisy copies of four random stripe images form pairs. The loss asks each of the 32 cells
    of raster row 13 to find the same cell in the other copy. The accuracies are those of the training batches.
    """
    torch.manual_seed(seed)
    model = DinoAugmentedPatchifier(fmap_dim=128, imap_dim=384, dino_dim=384).eval()

    # Before training, the fusion must not change the output
    dummy_rgb = torch.randn(1, 3, 280, 504)
    with torch.no_grad():
        f_base, i_base = model(dummy_rgb, use_dino_fusion=False)
        f_aug0, i_aug0 = model(dummy_rgb, use_dino_fusion=True)
    step0_max_diff = float(max((f_aug0 - f_base).abs().max().item(), (i_aug0 - i_base).abs().max().item()))
    assert step0_max_diff == 0.0, f"Zero-init broken: {step0_max_diff}"

    # Cost at 280 x 504 px, the default input size of MetricTrail (raster.py), with a random input
    with FlopCounterMode(display=False) as fc_base:
        _ = model(dummy_rgb, use_dino_fusion=False)
    flops_base_g = fc_base.get_total_flops() / 1e9

    with FlopCounterMode(display=False) as fc_aug:
        _ = model(dummy_rgb, use_dino_fusion=True)
    flops_aug_g = fc_aug.get_total_flops() / 1e9

    with torch.inference_mode():
        for _ in range(3):
            _ = model(dummy_rgb, use_dino_fusion=True)
        t0 = time.perf_counter()
        n_runs = 12
        for _ in range(n_runs):
            _ = model(dummy_rgb, use_dino_fusion=True)
        latency_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    total_params = sum(p.numel() for p in model.parameters())
    trainable_adapter_params = sum(
        p.numel() for n, p in model.named_parameters() if "adapter" in n or "dino_norm" in n
    )

    # Contrastive matching on repeated stripes. The loss uses fmap only, so the imap layers do not train.
    trainable_params = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=2.5e-3, weight_decay=1e-4)

    loss_curve: list[float] = []
    acc_cnn_only_curve: list[float] = []
    acc_dino_fused_curve: list[float] = []

    model.train()
    h_small, w_small = 64, 128  # raster of 16 x 32 cells
    xs = torch.linspace(-1.0, 1.0, w_small).view(1, 1, 1, w_small)
    ys = torch.linspace(-1.0, 1.0, h_small).view(1, 1, h_small, 1)

    for step in range(1, 61):
        # Vertical stripes with a period of 31.75 px, and a marker in the top 12 rows: + on the left half, - on the
        # right half. The convolutions at raster row 13 see pixel rows 47 to 57 only.
        phase = (torch.rand(4, 1, 1, 1) - 0.5) * 0.3
        stripes = torch.sin(4.0 * math.pi * (xs + phase))
        top_only = (ys < -0.62).float()
        left_half = (xs < 0.0).float()
        # The token layer has no position encoding, so equal patches get equal tokens. The marker cannot tell the left
        # half from the right half.
        header_cue = top_only * (left_half * 1.2 - (1.0 - left_half) * 1.2)
        base_img = torch.cat(
            [
                0.80 * stripes + header_cue,
                (0.80 * torch.cos(4.0 * math.pi * (xs + phase))).expand(4, 1, h_small, w_small),
                0.50 * header_cue.expand(4, 1, h_small, w_small),
            ],
            dim=1,
        )
        view1 = base_img + 0.04 * torch.randn_like(base_img)
        view2 = base_img + 0.04 * torch.randn_like(base_img)

        f1, _ = model(view1, use_dino_fusion=True)
        f2, _ = model(view2, use_dino_fusion=True)
        # All 32 cells of raster row 13 (of 16) are queries; the same cells of the other copy are the targets
        row_idx = 13
        q_desc = F.normalize(f1[:, :, row_idx, :], dim=1).transpose(1, 2)  # (B, 32, C)
        k_desc = F.normalize(f2[:, :, row_idx, :], dim=1)  # (B, C, 32)
        logits = torch.bmm(q_desc, k_desc) / 0.12  # (B, 32, 32)
        targets = torch.arange(logits.shape[-1]).unsqueeze(0).expand(4, -1)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

        opt.zero_grad()
        loss.backward()
        opt.step()

        with torch.no_grad():
            acc_fused = float((logits.argmax(dim=-1) == targets).float().mean().item() * 100.0)
            fb1, _ = model(view1, use_dino_fusion=False)
            fb2, _ = model(view2, use_dino_fusion=False)
            logits_b = torch.bmm(
                F.normalize(fb1[:, :, row_idx, :], dim=1).transpose(1, 2),
                F.normalize(fb2[:, :, row_idx, :], dim=1),
            ) / 0.12
            acc_base = float((logits_b.argmax(dim=-1) == targets).float().mean().item() * 100.0)

        loss_curve.append(round(float(loss.item()), 4))
        acc_cnn_only_curve.append(round(acc_base, 2))
        acc_dino_fused_curve.append(round(acc_fused, 2))

    return {
        "input_resolution_hw": [280, 504],
        "step0_zero_init_max_diff": step0_max_diff,
        "total_params": total_params,
        "trainable_adapter_params": trainable_adapter_params,
        "cnn_only_gflops": round(flops_base_g, 3),
        "with_token_fusion_gflops": round(flops_aug_g, 3),
        "cpu_latency_ms_280x504": round(latency_ms, 2),
        "cpu_fps_280x504": round(1000.0 / latency_ms, 2),
        "paper_a100_full_pipeline_fps": 12.70,
        "paper_a100_peak_vram_gb": 3.21,
        "training_loss_start": loss_curve[0],
        "training_loss_end": loss_curve[-1],
        "stripe_match_acc_cnn_only_pct": acc_cnn_only_curve[-1],
        "stripe_match_acc_fused_pct": acc_dino_fused_curve[-1],
        "curves": {
            "loss": loss_curve,
            "acc_cnn_only": acc_cnn_only_curve,
            "acc_dino_fused": acc_dino_fused_curve,
        },
    }


def run_metrictrail_scientific_lab(out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = out_dir or (Path(__file__).resolve().parent / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check the 1::4 grid: a NaN pixel must give mask 0 and the median inverse depth
    depth_test = torch.full((2, 280, 504), 2.0)
    depth_test[:, 5, 9] = float("nan")  # lands on [1::4, 1::4] index [1, 2]
    disp_grid, mask_grid = prepare_metric_disparity(depth_test)
    assert disp_grid.shape == (2, 70, 126)
    assert float(mask_grid[0, 1, 2].item()) == 0.0
    assert math.isclose(float(disp_grid[0, 1, 2].item()), 0.5, rel_tol=1e-5)

    # Five simulated paths per mode
    modes = ("monocular_unconstrained", "hard_noisy_depth_pin", "metrictrail_soft_prior")
    ba_stats: dict[str, dict[str, Any]] = {}
    rep_trials: dict[str, StreamingBATrialResult] = {}
    for m in modes:
        runs = [run_streaming_ba_sequence(m, n_frames=180, window_size=8, seed=100 + s) for s in range(5)]
        rep_trials[m] = runs[0]
        ba_stats[m] = {
            "ate_metric_mean_m": round(float(np.mean([r.ate_metric_m for r in runs])), 4),
            "ate_metric_std_m": round(float(np.std([r.ate_metric_m for r in runs])), 4),
            "rpe_step_mean_mm": round(float(np.mean([r.rpe_step_mm for r in runs])), 2),
            "scale_drift_mean_pct": round(float(np.mean([r.scale_drift_pct for r in runs])), 2),
        }

    # Sweep of the prior weight with one seed. In this simulation both errors grow with the weight.
    prior_weights = [0.05, 0.25, 1.0, 3.0, 8.5, 25.0, 80.0]
    sweep_ate = []
    sweep_rpe = []
    for pw in prior_weights:
        r_pw = run_streaming_ba_sequence("metrictrail_soft_prior", n_frames=180, prior_weight=pw, seed=100)
        sweep_ate.append(r_pw.ate_metric_m)
        sweep_rpe.append(r_pw.rpe_step_mm)

    dino_metrics = train_and_profile_dino_patchifier(seed=7)

    # Figure with four panels
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.6), dpi=180)
    fig.suptitle(
        "Metric depth along a simulated camera path, and a zero-initialized token fusion",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel (a): the paths from above
    ax1 = axes[0, 0]
    t_lin = np.linspace(0.0, 2.0 * np.pi, 180)
    gt_xy = np.stack([1.35 * np.cos(t_lin), 1.15 * np.sin(t_lin)], axis=1)
    ax1.plot(gt_xy[:, 0], gt_xy[:, 1], "k-", lw=2.5, label="True path (8.0 m)")
    ax1.plot(
        rep_trials["monocular_unconstrained"].est_positions[:, 0],
        rep_trials["monocular_unconstrained"].est_positions[:, 1],
        "--",
        color="#dc2626",
        lw=1.9,
        label=f"No metric depth, simulated scale drift (ATE {ba_stats['monocular_unconstrained']['ate_metric_mean_m']:.3f} m)",
    )
    ax1.plot(
        rep_trials["hard_noisy_depth_pin"].est_positions[:, 0],
        rep_trials["hard_noisy_depth_pin"].est_positions[:, 1],
        ":",
        color="#d97706",
        lw=1.5,
        alpha=0.85,
        label=f"Depth of one frame (ATE {ba_stats['hard_noisy_depth_pin']['ate_metric_mean_m']:.3f} m, RPE {ba_stats['hard_noisy_depth_pin']['rpe_step_mean_mm']:.1f} mm)",
    )
    ax1.plot(
        rep_trials["metrictrail_soft_prior"].est_positions[:, 0],
        rep_trials["metrictrail_soft_prior"].est_positions[:, 1],
        "-",
        color="#059669",
        lw=2.2,
        label=f"Depth averaged over 8 frames (ATE {ba_stats['metrictrail_soft_prior']['ate_metric_mean_m']:.3f} m, RPE {ba_stats['metrictrail_soft_prior']['rpe_step_mean_mm']:.1f} mm)",
    )
    ax1.set_title("(a) Camera path from above (errors: mean of 5 seeds)")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.axis("equal")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="lower left", fontsize=7.6)

    # Panel (b): scale per frame
    ax2 = axes[0, 1]
    frames = np.arange(180)
    ax2.axhline(1.0, color="black", lw=1.5, ls="-", label="True scale")
    ax2.plot(frames, rep_trials["monocular_unconstrained"].scale_trace, color="#dc2626", lw=2.0, label="No metric depth (simulated drift)")
    ax2.plot(frames, rep_trials["hard_noisy_depth_pin"].scale_trace, color="#d97706", lw=1.2, alpha=0.65, label="Depth of one frame")
    ax2.plot(frames, rep_trials["metrictrail_soft_prior"].scale_trace, color="#059669", lw=2.2, label="Depth averaged over 8 frames")
    ax2.set_title("(b) Scale of each estimated step (one seed)")
    ax2.set_xlabel("Frame")
    ax2.set_ylabel("Estimated step length / true step length")
    ax2.set_ylim(0.7, 1.9)
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper left", fontsize=8.0)

    # Panel (c): errors against the prior weight
    ax3 = axes[1, 0]
    ax3.semilogx(prior_weights, sweep_ate, "-o", color="#2563eb", lw=2.2, ms=6, label="ATE [m] (left)")
    ax3_r = ax3.twinx()
    ax3_r.semilogx(prior_weights, sweep_rpe, "--s", color="#7c3aed", lw=1.9, ms=5.5, label="RPE per step [mm] (right)")
    ax3.set_title("(c) Errors against the weight of the metric depth (one seed)")
    ax3.set_xlabel("prior_weight (log scale)")
    ax3.set_ylabel("Absolute trajectory error, ATE [m]", color="#1d4ed8")
    ax3_r.set_ylabel("Relative position error, RPE [mm]", color="#6d28d9")
    ax3.grid(True, alpha=0.28)
    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.8)

    # Panel (d): training curves of the small patchifier
    ax4 = axes[1, 1]
    steps = np.arange(1, len(dino_metrics["curves"]["loss"]) + 1)
    ax4.plot(steps, dino_metrics["curves"]["acc_dino_fused"], "-", color="#059669", lw=2.3, label=f"With token fusion ({dino_metrics['stripe_match_acc_fused_pct']:.1f} %)")
    ax4.plot(steps, dino_metrics["curves"]["acc_cnn_only"], "--", color="#64748b", lw=1.8, label=f"CNN features only ({dino_metrics['stripe_match_acc_cnn_only_pct']:.1f} %)")
    ax4_l = ax4.twinx()
    ax4_l.plot(steps, dino_metrics["curves"]["loss"], ":", color="#dc2626", lw=1.7, label="Contrastive loss (right)")
    ax4.set_title(
        "(d) Matching of repeated stripes during training"
    )
    ax4.set_xlabel("Training step")
    ax4.set_ylabel("Cells matched correctly [%]", color="#065f46")
    ax4_l.set_ylabel("Contrastive loss", color="#991b1b")
    ax4.set_ylim(0, 105)
    ax4.grid(True, alpha=0.28)
    l3, lb3 = ax4.get_legend_handles_labels()
    l4, lb4 = ax4_l.get_legend_handles_labels()
    ax4.legend(l3 + l4, lb3 + lb4, loc="center right", fontsize=7.6)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig_path = out_dir / "01_metrictrail_streaming_slam_ablation.png"
    fig.savefig(fig_path)
    plt.close(fig)

    summary = {
        "disparity_grid_1_to_4_verified": True,
        "streaming_ba_5seed_ablation": ba_stats,
        "ate_reduction_vs_monocular_pct": round(
            (1.0 - ba_stats["metrictrail_soft_prior"]["ate_metric_mean_m"] / ba_stats["monocular_unconstrained"]["ate_metric_mean_m"])
            * 100.0,
            2,
        ),
        "rpe_reduction_vs_hard_pin_pct": round(
            (1.0 - ba_stats["metrictrail_soft_prior"]["rpe_step_mean_mm"] / ba_stats["hard_noisy_depth_pin"]["rpe_step_mean_mm"])
            * 100.0,
            2,
        ),
        "dino_augmented_patchifier": {k: v for k, v in dino_metrics.items() if k != "curves"},
        "figure": str(fig_path.relative_to(REPO_ROOT)),
    }
    (out_dir / "metrictrail_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_metrictrail_scientific_lab()
    print(json.dumps(res, indent=2))
