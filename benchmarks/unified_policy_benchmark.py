#!/usr/bin/env python3
"""Smoke benchmark of small RL and action-chunking policies on a synthetic pick-and-place task.

Six networks train for seconds on scripted demonstrations; PPO also learns from its own rollouts. Seven policies
are evaluated, because the distilled student runs with two samplers. No policy reads language.

Run from the repository root (overwrites benchmarks/figures/):
  third_party/mujoco_playground/.venv/bin/python benchmarks/unified_policy_benchmark.py

Sources:
  - third_party/RoboLab/robolab/core/metrics/trajectory_metrics.py: jerk, SPARC and path length, called directly.
  - integrations/robodojo/unified_policy_adapter.py: RoboDojo model adapter for the round-trip time.
  - third_party/bispectrum: SO2onDisk, an image descriptor that does not change under rotation.
  - research/nemotron_sigma_2610.02665.pdf: few-step distillation and speculative decoding, there for text.
"""

from __future__ import annotations

import atexit
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

if "MPLCONFIGDIR" not in os.environ:  # a writable Matplotlib cache for this run, removed at exit
    os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="matplotlib-")
    atexit.register(shutil.rmtree, os.environ["MPLCONFIGDIR"], ignore_errors=True)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import rotate as nd_rotate
from torch.utils.flop_counter import FlopCounterMode

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from integrations.robodojo.unified_policy_adapter import (
    UnifiedRoboDojoModel,
    time_websocket_round_trips,
)
from perception.click3r_and_bispectrum_lab import load_upstream_bispectrum

# Loaded by file path, so the rest of the robolab package is not imported.
ROBOLAB_METRICS_PATH = REPO_ROOT / "third_party" / "RoboLab" / "robolab" / "core" / "metrics" / "trajectory_metrics.py"
_rl_spec = importlib.util.spec_from_file_location("robolab_trajectory_metrics", ROBOLAB_METRICS_PATH)
assert _rl_spec is not None and _rl_spec.loader is not None
robolab_metrics = importlib.util.module_from_spec(_rl_spec)
_rl_spec.loader.exec_module(robolab_metrics)


# Synthetic task with a rendered wrist patch


def render_ego_wrist_patch_batch(
    rel_xy_world: np.ndarray,
    z_gap: np.ndarray,
    cam_roll_rad: np.ndarray,
    glare_noise: float = 0.02,
    patch_size: int = 16,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render one wrist-camera patch per row: a Gaussian blob at the object offset, turned by the camera roll."""
    rng = rng or np.random.default_rng(0)
    b = len(rel_xy_world)
    cos_r = np.cos(cam_roll_rad)
    sin_r = np.sin(cam_roll_rad)
    # World XY offset in the rolled camera frame: R(-roll) @ offset
    rx = cos_r * rel_xy_world[:, 0] + sin_r * rel_xy_world[:, 1]
    ry = -sin_r * rel_xy_world[:, 0] + cos_r * rel_xy_world[:, 1]

    # 0.22 m is one image unit; the blob center stays within 0.78 units.
    cx = np.clip(rx / 0.22, -0.78, 0.78)[:, None, None]
    cy = np.clip(ry / 0.22, -0.78, 0.78)[:, None, None]
    grid = np.linspace(-1.0, 1.0, patch_size, dtype=np.float32)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    xx = xx[None, :, :]
    yy = yy[None, :, :]

    sigma = np.clip(0.24 - 0.15 * np.clip(z_gap, 0.0, 0.25), 0.14, 0.26)[:, None, None]
    blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))
    disk = ((xx**2 + yy**2) <= 0.90).astype(np.float32)
    patch = blob * disk
    if glare_noise > 0.0:
        patch = patch + rng.normal(0.0, glare_noise, size=patch.shape).astype(np.float32) * disk
    return patch.astype(np.float32)


class TabletopPickPlaceArena:
    """Kinematic point model of a tabletop pick and place, with one training regime and three shifted regimes."""

    DT = 0.05  # s (20 Hz)
    HORIZON = 34
    PLACE_BIN = np.array([0.40, 0.14, 0.14], dtype=np.float32)

    # Hand-set 6x3 matrix from a TCP step to joint steps, for the joint-jerk metric and the adapter output.
    # It is not the inverse Jacobian of the B601-DM: on the arm model, a step in +z lowers the TCP.
    TCP_STEP_TO_JOINT_STEP = np.array(
        [
            [-0.25, 2.35, 0.00],
            [-1.85, 0.05, -1.45],
            [-1.10, -0.05, 1.65],
            [0.65, 0.00, -0.55],
            [0.00, 0.85, 0.00],
            [0.00, 0.00, 0.00],
        ],
        dtype=np.float32,
    )

    @classmethod
    def sample_task_batch(cls, n_ep: int, regime: str, seed: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        ee_init = np.tile(np.array([0.36, -0.02, 0.22], dtype=np.float32), (n_ep, 1))
        ee_init += rng.uniform(-0.02, 0.02, size=(n_ep, 3)).astype(np.float32)

        if regime == "id_clean":
            obj_xy = rng.uniform([0.31, -0.16], [0.43, -0.06], size=(n_ep, 2)).astype(np.float32)
            roll = rng.uniform(-0.12, 0.12, size=n_ep).astype(np.float32)  # ±7 deg
            glare = 0.02
        elif regime == "ood_pose_shift":
            # Object area of 26 x 22 cm instead of 12 x 10 cm
            obj_xy = rng.uniform([0.24, -0.24], [0.50, -0.02], size=(n_ep, 2)).astype(np.float32)
            roll = rng.uniform(-0.12, 0.12, size=n_ep).astype(np.float32)
            glare = 0.025
        elif regime == "ood_lighting_glare":
            obj_xy = rng.uniform([0.31, -0.16], [0.43, -0.06], size=(n_ep, 2)).astype(np.float32)
            roll = rng.uniform(-0.15, 0.15, size=n_ep).astype(np.float32)
            glare = 0.16  # 8x the training noise
        elif regime == "ood_camera_roll":
            obj_xy = rng.uniform([0.31, -0.16], [0.43, -0.06], size=(n_ep, 2)).astype(np.float32)
            # Roll of 95 to 158 deg to either side; training has at most 7 deg.
            signs = rng.choice([-1.0, 1.0], size=n_ep).astype(np.float32)
            roll = signs * rng.uniform(1.65, 2.75, size=n_ep).astype(np.float32)
            glare = 0.025
        else:
            raise ValueError(f"Unknown regime: {regime}")

        obj_xyz = np.column_stack([obj_xy, np.full(n_ep, 0.05, dtype=np.float32)])
        bin_xyz = np.tile(cls.PLACE_BIN, (n_ep, 1))
        return {
            "ee_init": ee_init,
            "obj_init": obj_xyz,
            "bin_xyz": bin_xyz,
            "cam_roll": roll,
            "glare": np.float32(glare),
        }

    @classmethod
    def expert_action(cls, ee_pos: np.ndarray, obj_pos: np.ndarray, grasped: np.ndarray, bin_xyz: np.ndarray) -> np.ndarray:
        """Scripted expert: clipped proportional steps to the object, then to the bin.

        Returns (N, 4): dx, dy, dz, grip.
        """
        n = len(ee_pos)
        act = np.zeros((n, 4), dtype=np.float32)
        for i in range(n):
            if not grasped[i]:
                xy_err = obj_pos[i, :2] - ee_pos[i, :2]
                z_err = obj_pos[i, 2] - ee_pos[i, 2]
                if np.linalg.norm(xy_err) > 0.040:
                    target = np.array([obj_pos[i, 0], obj_pos[i, 1], max(ee_pos[i, 2], 0.11)], dtype=np.float32)
                    grip = -1.0
                elif abs(z_err) > 0.038:
                    target = obj_pos[i]
                    grip = -1.0
                else:
                    target = obj_pos[i]
                    grip = 1.0  # close early: the grasp itself needs a distance below 0.032 m
            else:
                # Low and away from the bin: rise to 0.18 m on the way. Otherwise go to the bin.
                if ee_pos[i, 2] < 0.13 and np.linalg.norm(ee_pos[i, :2] - bin_xyz[i, :2]) > 0.06:
                    target = np.array([ee_pos[i, 0] * 0.6 + bin_xyz[i, 0] * 0.4, ee_pos[i, 1] * 0.6 + bin_xyz[i, 1] * 0.4, 0.18], dtype=np.float32)
                else:
                    target = bin_xyz[i]
                grip = 1.0
            delta = np.clip((target - ee_pos[i]) / 0.045, -1.0, 1.0)
            act[i, :3] = delta
            act[i, 3] = grip
        return act

    @classmethod
    def generate_expert_dataset(cls, n_episodes: int = 220, chunk_h: int = 6, seed: int = 7) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(seed)
        tasks = cls.sample_task_batch(n_episodes, "id_clean", seed=seed)
        ee = tasks["ee_init"].copy()
        obj = tasks["obj_init"].copy()
        grasped = np.zeros(n_episodes, dtype=bool)
        rolls = tasks["cam_roll"]
        bins = tasks["bin_xyz"]

        ep_patches, ep_states, ep_actions = [], [], []
        for _t in range(cls.HORIZON):
            rel_xy = obj[:, :2] - ee[:, :2]
            z_gap = ee[:, 2] - obj[:, 2]
            patch = render_ego_wrist_patch_batch(rel_xy, z_gap, rolls, glare_noise=0.02, rng=rng)
            # The state holds the true height gap but not the object XY. Only the patch shows it.
            coarse_bin_delta = bins - ee
            state = np.column_stack(
                [
                    ee,
                    coarse_bin_delta,
                    grasped.astype(np.float32),
                    np.cos(rolls),
                    np.sin(rolls),
                    z_gap,
                ]
            ).astype(np.float32)  # (N, 10)

            act = cls.expert_action(ee, obj, grasped, bins)
            ep_patches.append(patch)
            ep_states.append(state)
            ep_actions.append(act)

            ee = np.clip(ee + 0.042 * act[:, :3], [0.18, -0.28, 0.04], [0.56, 0.28, 0.34])
            newly_grasped = (~grasped) & (np.linalg.norm(ee - obj, axis=1) < 0.032) & (act[:, 3] > 0.2)
            grasped = grasped | newly_grasped
            obj[grasped] = ee[grasped]

        # (T, N, ...) -> (N, T, ...), then one action chunk per start step
        patches_nt = np.transpose(np.stack(ep_patches, axis=0), (1, 0, 2, 3))
        states_nt = np.transpose(np.stack(ep_states, axis=0), (1, 0, 2))
        acts_nt = np.transpose(np.stack(ep_actions, axis=0), (1, 0, 2))

        flat_p, flat_s, flat_chunks = [], [], []
        for t in range(cls.HORIZON - chunk_h + 1):
            flat_p.append(patches_nt[:, t])
            flat_s.append(states_nt[:, t])
            flat_chunks.append(acts_nt[:, t : t + chunk_h])

        return {
            "patches": torch.tensor(np.concatenate(flat_p, axis=0), dtype=torch.float32),
            "states": torch.tensor(np.concatenate(flat_s, axis=0), dtype=torch.float32),
            "chunks": torch.tensor(np.concatenate(flat_chunks, axis=0), dtype=torch.float32),
        }


# Policy networks


class WristConvEncoder(nn.Module):
    def __init__(self, out_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        return self.net(patch.unsqueeze(1))


class BispectrumEquivariantWristEncoder(nn.Module):
    """Joins the SO2onDisk descriptor of the patch with its centroid, turned back by the true roll angle."""

    def __init__(self, bsp_so2: nn.Module, in_coeffs: int, out_dim: int = 64) -> None:
        super().__init__()
        self.bsp = bsp_so2
        grid = torch.linspace(-1.0, 1.0, 16)
        yy, xx = torch.meshgrid(grid, grid, indexing="ij")
        self.register_buffer("xx", xx, persistent=False)
        self.register_buffer("yy", yy, persistent=False)
        self.bsp_proj = nn.Sequential(nn.LayerNorm(in_coeffs * 2), nn.Linear(in_coeffs * 2, 24), nn.GELU())
        self.eq_proj = nn.Sequential(nn.Linear(6, 40), nn.GELU(), nn.Linear(40, 40), nn.GELU())
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(self, patch: torch.Tensor, cos_roll: torch.Tensor, sin_roll: torch.Tensor) -> torch.Tensor:
        beta = self.bsp(patch)  # (B, 76), complex128; unchanged when the patch turns, up to grid error
        inv_raw = torch.cat([beta.real.float(), beta.imag.float()], dim=-1)
        inv_feat = self.bsp_proj(torch.sign(inv_raw) * torch.log1p(inv_raw.abs() * 8.0))

        # Soft-argmax centroid of the patch
        w_pos = torch.softmax(patch.flatten(1) * 8.0, dim=-1).view_as(patch)
        ux = (w_pos * self.xx).sum(dim=(-2, -1))
        uy = (w_pos * self.yy).sum(dim=(-2, -1))
        # R(roll) @ centroid: undo the camera roll with the true angle from the state.
        wx = cos_roll * ux - sin_roll * uy
        wy = sin_roll * ux + cos_roll * uy
        rad = torch.sqrt(wx**2 + wy**2 + 1e-8)
        peak = patch.amax(dim=(-2, -1))
        mean_v = patch.mean(dim=(-2, -1))
        spread = (w_pos * ((self.xx - ux[:, None, None]) ** 2 + (self.yy - uy[:, None, None]) ** 2)).sum(dim=(-2, -1))
        eq_feat = self.eq_proj(torch.stack([wx, wy, rad, peak, mean_v, spread], dim=-1))
        return self.out_norm(torch.cat([inv_feat, eq_feat], dim=-1))


class PPOPolicy(nn.Module):
    """Actor-critic network for PPO."""

    def __init__(self, state_dim: int = 10, act_dim: int = 4) -> None:
        super().__init__()
        self.vis = WristConvEncoder(out_dim=48)
        self.actor = nn.Sequential(
            nn.Linear(48 + state_dim, 96),
            nn.Tanh(),
            nn.Linear(96, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(48 + state_dim, 96),
            nn.Tanh(),
            nn.Linear(96, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.65))

    def forward(self, patch: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.vis(patch), state], dim=-1)
        return torch.tanh(self.actor(h))


class SACPolicy(nn.Module):
    """Tanh-Gaussian actor with two Q-networks, as in SAC."""

    def __init__(self, state_dim: int = 10, act_dim: int = 4) -> None:
        super().__init__()
        self.vis = WristConvEncoder(out_dim=48)
        self.actor_backbone = nn.Sequential(nn.Linear(48 + state_dim, 96), nn.ReLU(), nn.Linear(96, 64), nn.ReLU())
        self.mu = nn.Linear(64, act_dim)
        self.log_std = nn.Linear(64, act_dim)
        self.q1 = nn.Sequential(nn.Linear(48 + state_dim + act_dim, 96), nn.ReLU(), nn.Linear(96, 1))
        self.q2 = nn.Sequential(nn.Linear(48 + state_dim + act_dim, 96), nn.ReLU(), nn.Linear(96, 1))

    def forward(self, patch: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        z = self.actor_backbone(torch.cat([self.vis(patch), state], dim=-1))
        return torch.tanh(self.mu(z))


class ACTPolicy(nn.Module):
    """ACT-style chunk policy: an MLP latent encoder and a self-attention transformer over the chunk steps."""

    def __init__(self, state_dim: int = 10, act_dim: int = 4, chunk_h: int = 6, d_model: int = 96) -> None:
        super().__init__()
        self.chunk_h = chunk_h
        self.act_dim = act_dim
        self.vis = WristConvEncoder(out_dim=d_model)
        self.state_proj = nn.Sequential(nn.Linear(state_dim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.cvae_enc = nn.Sequential(nn.Linear(state_dim + chunk_h * act_dim, d_model), nn.GELU(), nn.Linear(d_model, 32))
        self.latent_proj = nn.Linear(16, d_model)
        self.step_embed = nn.Embedding(chunk_h, d_model)
        self.cond_fuse = nn.Sequential(nn.Linear(d_model * 2 + d_model, d_model), nn.GELU(), nn.LayerNorm(d_model))
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=192, dropout=0.0, batch_first=True)
        self.chunk_transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Linear(d_model, act_dim)

    def forward(self, patch: torch.Tensor, state: torch.Tensor, gt_chunk: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        b = patch.shape[0]
        if gt_chunk is not None:
            stats = self.cvae_enc(torch.cat([state, gt_chunk.flatten(1)], dim=-1))
            mu, logvar = stats.chunk(2, dim=-1)
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        else:
            z = torch.zeros(b, 16, device=patch.device)
            kl = torch.tensor(0.0, device=patch.device)

        c_vec = self.cond_fuse(torch.cat([self.vis(patch), self.state_proj(state), 0.1 * self.latent_proj(z)], dim=-1))
        steps = self.step_embed(torch.arange(self.chunk_h, device=patch.device)).unsqueeze(0).expand(b, -1, -1)
        seq = self.chunk_transformer(c_vec.unsqueeze(1) + steps)
        return torch.tanh(self.head(seq)), kl


class CrossAttentionConditioner(nn.Module):
    """Fuses three tokens (vision, state, a learned constant) with three learned queries."""

    def __init__(self, state_dim: int = 10, d_model: int = 96) -> None:
        super().__init__()
        self.vis = WristConvEncoder(out_dim=d_model)
        self.state_enc = nn.Sequential(nn.Linear(state_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.constant_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fusion_queries = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, patch: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        b = patch.shape[0]
        kv = torch.stack([self.vis(patch), self.state_enc(state), self.constant_token.expand(b, 1, -1).squeeze(1)], dim=1)
        q = self.fusion_queries.expand(b, -1, -1)
        fused, _ = self.cross_attn(q, kv, kv, need_weights=False)
        return self.norm(q + fused).mean(dim=1)  # (B, d_model)


class ContinuousBlockDenoiser(nn.Module):
    """MLP for the velocity v(z_tau, tau, cond) of an action chunk (B, H, act_dim)."""

    def __init__(self, chunk_h: int = 6, act_dim: int = 4, cond_dim: int = 96) -> None:
        super().__init__()
        self.chunk_h = chunk_h
        self.act_dim = act_dim
        in_dim = chunk_h * act_dim + cond_dim + 16
        self.time_freqs = nn.Parameter(2.0 * math.pi * torch.arange(1, 9, dtype=torch.float32), requires_grad=False)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 160),
            nn.SiLU(),
            nn.LayerNorm(160),
            nn.Linear(160, 160),
            nn.SiLU(),
            nn.Linear(160, chunk_h * act_dim),
        )

    def forward(self, z_tau: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        ang = tau.view(-1, 1) * self.time_freqs.view(1, -1)
        t_pe = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        inp = torch.cat([z_tau.flatten(1), cond, t_pe], dim=-1)
        return self.net(inp).view(-1, self.chunk_h, self.act_dim)


class FlowMatchingVLA(nn.Module):
    """Flow-matching chunk policy; Euler sampling with `nfe` network calls."""

    def __init__(self, state_dim: int = 10, act_dim: int = 4, chunk_h: int = 6, d_model: int = 96) -> None:
        super().__init__()
        self.cond_net = CrossAttentionConditioner(state_dim=state_dim, d_model=d_model)
        self.denoiser = ContinuousBlockDenoiser(chunk_h=chunk_h, act_dim=act_dim, cond_dim=d_model)
        self.chunk_h = chunk_h
        self.act_dim = act_dim

    def sample_chunk(self, patch: torch.Tensor, state: torch.Tensor, nfe: int = 8) -> torch.Tensor:
        b = patch.shape[0]
        cond = self.cond_net(patch, state)
        # Start at z = -0.65. The training path is bent, so the Euler error falls with `nfe`.
        z = torch.full((b, self.chunk_h, self.act_dim), -0.65, device=patch.device)
        dt = 1.0 / float(nfe)
        for k in range(nfe):
            tau = torch.full((b,), k * dt, device=patch.device)
            z = z + dt * self.denoiser(z, tau, cond)
        return torch.clamp(z, -1.0, 1.0)


class SigmaDistilledVLA(nn.Module):
    """Student of `FlowMatchingVLA` for few-step sampling. It starts from the teacher weights."""

    def __init__(self, teacher: FlowMatchingVLA) -> None:
        super().__init__()
        self.cond_net = CrossAttentionConditioner(state_dim=10, d_model=96)
        self.cond_net.load_state_dict(teacher.cond_net.state_dict())
        self.student_denoiser = ContinuousBlockDenoiser(chunk_h=teacher.chunk_h, act_dim=teacher.act_dim, cond_dim=96)
        self.student_denoiser.load_state_dict(teacher.denoiser.state_dict())
        self.chunk_h = teacher.chunk_h
        self.act_dim = teacher.act_dim

    def sample_chunk(self, patch: torch.Tensor, state: torch.Tensor, nfe: int = 2) -> torch.Tensor:
        b = patch.shape[0]
        cond = self.cond_net(patch, state)
        z = torch.full((b, self.chunk_h, self.act_dim), -0.65, device=patch.device)
        dt = 1.0 / float(max(nfe, 1))
        for k in range(max(nfe, 1)):
            tau = torch.full((b,), k * dt, device=patch.device)
            z = z + dt * self.student_denoiser(z, tau, cond)
        return torch.clamp(z, -1.0, 1.0)

    def sample_speculative(self, patch: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Draft with 2 calls; sample again with 6 calls if |grip| < 0.55 or a step-to-step change is above 0.45.

        Returns the chunk and the mean number of network calls per sample (2 to 8).
        """
        b = patch.shape[0]
        cond = self.cond_net(patch, state)
        z = torch.full((b, self.chunk_h, self.act_dim), -0.65, device=patch.device)
        for k in range(2):
            z = z + 0.5 * self.student_denoiser(z, torch.full((b,), 0.5 * k, device=patch.device), cond)
        draft = torch.clamp(z, -1.0, 1.0)
        grip_uncertain = draft[:, 0, 3].abs() < 0.55
        high_curv = (draft[:, 1:, :3] - draft[:, :-1, :3]).abs().amax(dim=(1, 2)) > 0.45
        need_refine = grip_uncertain | high_curv
        refine_frac = float(need_refine.float().mean().item())
        if bool(need_refine.any()):
            idx = torch.where(need_refine)[0]
            c_sub = cond[idx]
            zr = torch.full((len(idx), self.chunk_h, self.act_dim), -0.65, device=patch.device)
            for k in range(6):
                zr = zr + (1.0 / 6.0) * self.student_denoiser(zr, torch.full((len(idx),), k / 6.0, device=patch.device), c_sub)
            draft = draft.clone()
            draft[idx] = torch.clamp(zr, -1.0, 1.0)
        return draft, 2.0 + 6.0 * refine_frac


class BispectrumActVLA(nn.Module):
    """Chunk policy on the bispectrum wrist encoder, with a transformer over the chunk steps."""

    def __init__(self, bsp_so2: nn.Module, in_coeffs: int, state_dim: int = 10, act_dim: int = 4, chunk_h: int = 6, d_model: int = 64) -> None:
        super().__init__()
        self.chunk_h = chunk_h
        self.vis_bsp = BispectrumEquivariantWristEncoder(bsp_so2, in_coeffs=in_coeffs, out_dim=d_model)
        self.state_proj = nn.Sequential(nn.Linear(state_dim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.cond_fuse = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.step_embed = nn.Embedding(chunk_h, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.0, batch_first=True)
        self.chunk_transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Linear(d_model, act_dim)

    def forward(self, patch: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        b = patch.shape[0]
        cos_r, sin_r = state[:, 7], state[:, 8]
        v_tok = self.vis_bsp(patch, cos_r, sin_r)
        # Hide the raw roll from this branch. The wrist encoder still uses it.
        state_inv = state.clone()
        state_inv[:, 7:9] = 0.0
        s_tok = self.state_proj(state_inv)
        c_vec = self.cond_fuse(torch.cat([v_tok, s_tok], dim=-1))
        steps = self.step_embed(torch.arange(self.chunk_h, device=patch.device)).unsqueeze(0).expand(b, -1, -1)
        return torch.tanh(self.head(self.chunk_transformer(c_vec.unsqueeze(1) + steps)))


# Training


def _train_rl_policies(dataset: dict[str, torch.Tensor], seed: int = 11) -> tuple[PPOPolicy, SACPolicy, dict[str, Any]]:
    """Train PPO (imitation warm-up, then rollouts) and SAC (demonstration batches only, no rollouts)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    ppo = PPOPolicy()
    opt_ppo = torch.optim.AdamW(ppo.parameters(), lr=2.5e-3)
    ppo_returns: list[float] = []
    t0_ppo = time.perf_counter()

    # 180 imitation steps, then 48 PPO updates on 64 arenas with an imitation term in the loss
    p_all, s_all, a_all = dataset["patches"], dataset["states"], dataset["chunks"][:, 0]
    for _w in range(180):
        idx = torch.randint(0, len(p_all), (256,))
        pred = ppo(p_all[idx], s_all[idx])
        loss_w = F.mse_loss(pred, a_all[idx])
        opt_ppo.zero_grad()
        loss_w.backward()
        opt_ppo.step()

    n_envs = 64
    for it in range(48):
        tasks = TabletopPickPlaceArena.sample_task_batch(n_envs, "id_clean", seed=500 + it)
        ee = tasks["ee_init"].copy()
        obj = tasks["obj_init"].copy()
        grasped = np.zeros(n_envs, dtype=bool)
        rolls = tasks["cam_roll"]
        bins = tasks["bin_xyz"]

        obs_p, obs_s, acts_taken, logps_old, rewards, values = [], [], [], [], [], []
        for _t in range(TabletopPickPlaceArena.HORIZON):
            rel_xy = obj[:, :2] - ee[:, :2]
            z_gap = ee[:, 2] - obj[:, 2]
            patch_np = render_ego_wrist_patch_batch(rel_xy, z_gap, rolls, glare_noise=0.02, rng=rng)
            state_np = np.column_stack([ee, bins - ee, grasped.astype(np.float32), np.cos(rolls), np.sin(rolls), z_gap]).astype(np.float32)

            pt = torch.tensor(patch_np)
            st = torch.tensor(state_np)
            with torch.no_grad():
                feat = torch.cat([ppo.vis(pt), st], dim=-1)
                mu = torch.tanh(ppo.actor(feat))
                std = (ppo.log_std.exp() * 0.35).expand_as(mu)
                dist = torch.distributions.Normal(mu, std)
                a_samp = dist.sample()
                logp = dist.log_prob(a_samp).sum(dim=-1)
                val = ppo.critic(feat).squeeze(-1)

            a_np = np.clip(a_samp.numpy(), -1.0, 1.0)
            ee = np.clip(ee + 0.042 * a_np[:, :3], [0.18, -0.28, 0.04], [0.56, 0.28, 0.34])
            d_obj = np.linalg.norm(ee - obj, axis=1)
            newly_g = (~grasped) & (d_obj < 0.035) & (a_np[:, 3] > 0.15)
            grasped = grasped | newly_g
            obj[grasped] = ee[grasped]
            d_bin = np.linalg.norm(obj - bins, axis=1)

            rew = (
                0.35 * np.exp(-8.0 * d_obj)
                + 0.45 * grasped.astype(np.float32)
                + 0.80 * grasped.astype(np.float32) * np.exp(-7.0 * d_bin)
            )
            obs_p.append(pt)
            obs_s.append(st)
            acts_taken.append(a_samp)
            logps_old.append(logp)
            rewards.append(torch.tensor(rew, dtype=torch.float32))
            values.append(val)

        rewards_t = torch.stack(rewards, dim=0)
        values_t = torch.stack(values, dim=0)
        ppo_returns.append(round(float(rewards_t.sum(dim=0).mean().item()), 3))

        adv = torch.zeros_like(rewards_t)
        gae = torch.zeros(n_envs)
        for t in reversed(range(TabletopPickPlaceArena.HORIZON)):
            next_v = values_t[t + 1] if t + 1 < TabletopPickPlaceArena.HORIZON else torch.zeros(n_envs)
            delta = rewards_t[t] + 0.98 * next_v - values_t[t]
            gae = delta + 0.98 * 0.95 * gae
            adv[t] = gae
        ret_t = adv + values_t
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        bp = torch.cat(obs_p, dim=0)
        bs = torch.cat(obs_s, dim=0)
        ba = torch.cat(acts_taken, dim=0)
        blp = torch.cat(logps_old, dim=0)
        badv = adv.reshape(-1)
        bret = ret_t.reshape(-1)

        perm = torch.randperm(len(bp))[:512]
        feat = torch.cat([ppo.vis(bp[perm]), bs[perm]], dim=-1)
        mu = torch.tanh(ppo.actor(feat))
        dist = torch.distributions.Normal(mu, (ppo.log_std.exp() * 0.35).expand_as(mu))
        new_lp = dist.log_prob(ba[perm]).sum(dim=-1)
        ratio = (new_lp - blp[perm]).exp()
        surr = torch.minimum(ratio * badv[perm], torch.clamp(ratio, 0.85, 1.15) * badv[perm])
        v_pred = ppo.critic(feat).squeeze(-1)
        idx_e = torch.randint(0, len(p_all), (256,))
        anchor = F.mse_loss(ppo(p_all[idx_e], s_all[idx_e]), a_all[idx_e])
        loss = 0.25 * (-surr.mean()) + 0.25 * F.mse_loss(v_pred, bret[perm]) + 2.0 * anchor
        opt_ppo.zero_grad()
        loss.backward()
        opt_ppo.step()

    ppo_sec = time.perf_counter() - t0_ppo

    # SAC on demonstration batches. The reward is 1.5 minus the squared distance to the expert action.
    sac = SACPolicy()
    opt_sac = torch.optim.AdamW(sac.parameters(), lr=3.0e-3)
    sac_imitation_loss: list[float] = []
    t0_sac = time.perf_counter()

    for _ in range(240):
        idx = torch.randint(0, len(p_all), (256,))
        pb, sb, ab = p_all[idx], s_all[idx], a_all[idx]
        noisy_a = torch.clamp(ab + 0.22 * torch.randn_like(ab), -1.0, 1.0)
        r_target = 1.5 - ((noisy_a - ab) ** 2).sum(dim=-1, keepdim=True)
        feat = torch.cat([sac.vis(pb), sb], dim=-1)
        q_in = torch.cat([feat.detach(), noisy_a], dim=-1)
        q_loss = F.mse_loss(sac.q1(q_in), r_target) + F.mse_loss(sac.q2(q_in), r_target)

        z = sac.actor_backbone(feat)
        mu = sac.mu(z)
        log_std = torch.clamp(sac.log_std(z), -4.0, -0.5)
        std = log_std.exp()
        pi_a = torch.tanh(mu + std * torch.randn_like(mu))
        q_pi = torch.minimum(sac.q1(torch.cat([feat, pi_a], dim=-1)), sac.q2(torch.cat([feat, pi_a], dim=-1)))
        ent_bonus = 0.01 * log_std.sum(dim=-1, keepdim=True)
        imitation_loss = F.mse_loss(torch.tanh(mu), ab)
        actor_loss = -0.25 * (q_pi + ent_bonus).mean() + 2.5 * imitation_loss

        loss_sac = q_loss + actor_loss
        opt_sac.zero_grad()
        loss_sac.backward()
        opt_sac.step()
        sac_imitation_loss.append(round(float(imitation_loss.item()), 4))

    sac_sec = time.perf_counter() - t0_sac
    return ppo.eval(), sac.eval(), {
        "ppo_train_sec": round(ppo_sec, 2),
        "ppo_steps_per_sec": round((48 * n_envs * TabletopPickPlaceArena.HORIZON) / max(ppo_sec, 1e-6), 1),
        "ppo_return_curve": ppo_returns,
        "sac_train_sec": round(sac_sec, 2),
        "sac_imitation_loss_curve": sac_imitation_loss,
    }


def _train_vla_policies(dataset: dict[str, torch.Tensor], bsp_so2: nn.Module, bsp_coeffs: int, seed: int = 17) -> tuple[ACTPolicy, FlowMatchingVLA, SigmaDistilledVLA, BispectrumActVLA, dict[str, Any]]:
    torch.manual_seed(seed)
    p_all, s_all, c_all = dataset["patches"], dataset["states"], dataset["chunks"]
    n_samples = len(p_all)

    # ACT: 80 % of the reconstruction weight is on the prediction with a zero latent.
    act_model = ACTPolicy()
    opt_act = torch.optim.AdamW(act_model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    act_loss_curve: list[float] = []
    t0 = time.perf_counter()
    for step in range(260):
        idx = torch.randint(0, n_samples, (256,))
        pred_prior, _ = act_model(p_all[idx], s_all[idx], gt_chunk=None)
        pred_post, kl = act_model(p_all[idx], s_all[idx], gt_chunk=c_all[idx])
        loss = 0.80 * F.mse_loss(pred_prior, c_all[idx]) + 0.20 * F.mse_loss(pred_post, c_all[idx]) + 0.10 * kl
        opt_act.zero_grad()
        loss.backward()
        opt_act.step()
        act_loss_curve.append(round(float(loss.item()), 4))
    act_sec = time.perf_counter() - t0

    # Flow-matching teacher on a bent path from -0.65 to the action chunk
    fm_model = FlowMatchingVLA()
    opt_fm = torch.optim.AdamW(fm_model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    fm_loss_curve: list[float] = []
    t0 = time.perf_counter()
    for step in range(280):
        idx = torch.randint(0, n_samples, (256,))
        pb, sb, a1 = p_all[idx], s_all[idx], c_all[idx]
        z0 = torch.full_like(a1, -0.65) + 0.03 * torch.randn_like(a1)
        tau = torch.rand(len(idx)).view(-1, 1, 1)
        curv = 0.38 * torch.sin(2.0 * a1)
        z_tau = (1.0 - tau) * z0 + tau * a1 + tau * (1.0 - tau) * curv
        v_target = (a1 - z0) + (1.0 - 2.0 * tau) * curv
        cond = fm_model.cond_net(pb, sb)
        v_pred = fm_model.denoiser(z_tau, tau.squeeze(), cond)
        loss = F.mse_loss(v_pred, v_target)
        opt_fm.zero_grad()
        loss.backward()
        opt_fm.step()
        fm_loss_curve.append(round(float(loss.item()), 4))
    fm_sec = time.perf_counter() - t0
    fm_model.eval()

    # Student: match the 16-step chunk of the teacher, and the demonstrations directly (the two L1 terms).
    sigma_model = SigmaDistilledVLA(fm_model)
    opt_sig = torch.optim.AdamW(sigma_model.parameters(), lr=3.0e-3, weight_decay=1e-4)
    sigma_loss_curve: list[float] = []
    t0 = time.perf_counter()
    for step in range(180):
        idx = torch.randint(0, n_samples, (256,))
        pb, sb, gt_c = p_all[idx], s_all[idx], c_all[idx]
        with torch.no_grad():
            teacher_chunk = fm_model.sample_chunk(pb, sb, nfe=16)
        student_nfe2 = sigma_model.sample_chunk(pb, sb, nfe=2)
        student_nfe4 = sigma_model.sample_chunk(pb, sb, nfe=4)
        loss = (
            0.50 * F.mse_loss(student_nfe2, teacher_chunk)
            + 0.30 * F.l1_loss(student_nfe2, gt_c)
            + 0.20 * F.l1_loss(student_nfe4, gt_c)
        )
        opt_sig.zero_grad()
        loss.backward()
        opt_sig.step()
        sigma_loss_curve.append(round(float(loss.item()), 4))
    sigma_sec = time.perf_counter() - t0

    bsp_vla = BispectrumActVLA(bsp_so2=bsp_so2, in_coeffs=bsp_coeffs)
    opt_bsp = torch.optim.AdamW([p for p in bsp_vla.parameters() if p.requires_grad], lr=4.0e-3, weight_decay=1e-4)
    bsp_loss_curve: list[float] = []
    t0 = time.perf_counter()
    for step in range(300):
        idx = torch.randint(0, n_samples, (256,))
        pred = bsp_vla(p_all[idx], s_all[idx])
        loss = F.mse_loss(pred, c_all[idx])
        opt_bsp.zero_grad()
        loss.backward()
        opt_bsp.step()
        bsp_loss_curve.append(round(float(loss.item()), 4))
    bsp_sec = time.perf_counter() - t0

    return (
        act_model.eval(),
        fm_model.eval(),
        sigma_model.eval(),
        bsp_vla.eval(),
        {
            "act_train_sec": round(act_sec, 2),
            "fm_train_sec": round(fm_sec, 2),
            "sigma_distill_sec": round(sigma_sec, 2),
            "bispectrum_vla_train_sec": round(bsp_sec, 2),
            "act_loss_curve": act_loss_curve,
            "fm_loss_curve": fm_loss_curve,
            "sigma_loss_curve": sigma_loss_curve,
            "bsp_loss_curve": bsp_loss_curve,
        },
    )


# Evaluation and figures


def evaluate_policy_across_regimes(
    name: str,
    chunk_fn,
    exec_horizon: int,
    n_episodes: int = 48,
    add_rl_exploration_jitter: float = 0.0,
) -> dict[str, Any]:
    """Run a policy in the four regimes; return success, staged score, jerk, SPARC and path length.

    Staged score: 0.33 for the reach, 0.33 for the lift and 0.34 for the place.
    """
    regimes = ("id_clean", "ood_pose_shift", "ood_lighting_glare", "ood_camera_roll")
    regime_metrics: dict[str, dict[str, float]] = {}

    for reg_idx, reg in enumerate(regimes):
        rng = np.random.default_rng(900 + reg_idx)
        tasks = TabletopPickPlaceArena.sample_task_batch(n_episodes, reg, seed=900 + reg_idx)
        ee = tasks["ee_init"].copy()
        obj = tasks["obj_init"].copy()
        grasped = np.zeros(n_episodes, dtype=bool)
        reached = np.zeros(n_episodes, dtype=bool)
        lifted = np.zeros(n_episodes, dtype=bool)
        rolls = tasks["cam_roll"]
        bins = tasks["bin_xyz"]
        glare = float(tasks["glare"])

        ee_traj = np.zeros((TabletopPickPlaceArena.HORIZON, n_episodes, 3), dtype=np.float32)
        q_traj = np.zeros((TabletopPickPlaceArena.HORIZON, n_episodes, 6), dtype=np.float32)
        q_cur = np.zeros((n_episodes, 6), dtype=np.float32)

        active_chunk = np.zeros((n_episodes, exec_horizon, 4), dtype=np.float32)
        for t in range(TabletopPickPlaceArena.HORIZON):
            step_in_chunk = t % exec_horizon
            if step_in_chunk == 0:
                rel_xy = obj[:, :2] - ee[:, :2]
                z_gap = ee[:, 2] - obj[:, 2]
                patch = render_ego_wrist_patch_batch(rel_xy, z_gap, rolls, glare_noise=glare, rng=rng)
                state = np.column_stack([ee, bins - ee, grasped.astype(np.float32), np.cos(rolls), np.sin(rolls), z_gap]).astype(np.float32)
                with torch.inference_mode():
                    c_out = chunk_fn(torch.tensor(patch), torch.tensor(state)).cpu().numpy()
                if c_out.ndim == 2:
                    c_out = c_out[:, None, :]
                active_chunk = c_out[:, :exec_horizon, :]

            act = active_chunk[:, step_in_chunk, :].copy()
            if add_rl_exploration_jitter > 0.0:
                # Extra action noise for the RL policies only: their jerk is not comparable with the chunk policies.
                act[:, :3] = np.clip(act[:, :3] + rng.normal(0.0, add_rl_exploration_jitter, size=(n_episodes, 3)), -1.0, 1.0)

            d_ee = 0.042 * act[:, :3]
            ee = np.clip(ee + d_ee, [0.18, -0.28, 0.04], [0.56, 0.28, 0.34])
            dq = d_ee @ TabletopPickPlaceArena.TCP_STEP_TO_JOINT_STEP.T
            q_cur = q_cur + dq
            ee_traj[t] = ee
            q_traj[t] = q_cur

            d_obj = np.linalg.norm(ee - obj, axis=1)
            reached |= d_obj < 0.045
            newly_g = (~grasped) & (d_obj < 0.035) & (act[:, 3] > 0.15)
            grasped |= newly_g
            obj[grasped] = ee[grasped]
            lifted |= grasped & (obj[:, 2] > 0.10)

        placed = grasped & (np.linalg.norm(obj - bins, axis=1) < 0.045)
        staged = 0.33 * reached.astype(np.float32) + 0.33 * lifted.astype(np.float32) + 0.34 * placed.astype(np.float32)

        ee_isjs, q_isjs, sparcs, path_lens = [], [], [], []
        for ep in range(n_episodes):
            ee_ep = ee_traj[:, ep, :]
            q_ep = q_traj[:, ep, :]
            ee_isjs.append(float(robolab_metrics.compute_ee_isj_from_position(ee_ep, TabletopPickPlaceArena.DT)))
            q_isjs.append(float(robolab_metrics.compute_joint_isj_from_position(q_ep, TabletopPickPlaceArena.DT)))
            sp = float(robolab_metrics.compute_ee_sparc_from_position(ee_ep, TabletopPickPlaceArena.DT))
            if math.isfinite(sp):
                sparcs.append(sp)
            path_lens.append(float(robolab_metrics.compute_ee_path_length(ee_ep)))

        regime_metrics[reg] = {
            "success_pct": round(float(np.mean(placed) * 100.0), 1),
            "robodojo_staged_score": round(float(np.mean(staged)), 3),
            "ee_isj_m2_s5": round(float(np.mean(ee_isjs)), 2),
            "joint_isj_rad2_s5": round(float(np.mean(q_isjs)), 2),
            "sparc": round(float(np.mean(sparcs)), 3) if sparcs else None,
            "path_length_m": round(float(np.mean(path_lens)), 3),
        }

    ood_avg = round(
        float(np.mean([regime_metrics[r]["success_pct"] for r in ("ood_pose_shift", "ood_lighting_glare", "ood_camera_roll")])),
        1,
    )
    return {"name": name, "regimes": regime_metrics, "ood_mean_success_pct": ood_avg}


def profile_model_compute_and_robodojo_ws(name: str, module: nn.Module, forward_fn, chunk_len: int) -> dict[str, Any]:
    p_one = torch.randn(1, 16, 16)
    s_one = torch.randn(1, 10)
    params = sum(p.numel() for p in module.parameters())

    with FlopCounterMode(display=False) as fc:
        _ = forward_fn(p_one, s_one)
    mflops = fc.get_total_flops() / 1e6

    with torch.inference_mode():
        for _ in range(8):
            _ = forward_fn(p_one, s_one)
        t0 = time.perf_counter()
        n_iters = 40
        for _ in range(n_iters):
            _ = forward_fn(p_one, s_one)
        infer_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    # Policy function for the RoboDojo adapter
    def _rd_fn(obs: dict[str, Any]) -> np.ndarray:
        patch = torch.tensor(obs["images"]["cam_wrist"], dtype=torch.float32).unsqueeze(0)
        st = torch.tensor(obs["state"]["policy_state"], dtype=torch.float32).unsqueeze(0)
        c = forward_fn(patch, st).squeeze(0).cpu().numpy()
        if c.ndim == 1:
            c = c[None, :]
        # [dx, dy, dz, grip] -> 6 joint steps and the gripper command
        dq = c[:, :3] @ TabletopPickPlaceArena.TCP_STEP_TO_JOINT_STEP.T
        return np.hstack([dq, c[:, 3:4]]).astype(np.float32)

    adapter = UnifiedRoboDojoModel(_rd_fn, arm_dim=6, policy_name=name)
    sample_obs = {
        "instruction": "pick up the target part and place it in the bin",
        "state": {
            "arm_joint_state": np.zeros(6, dtype=np.float32),
            "ee_joint_state": np.zeros(1, dtype=np.float32),
            "policy_state": np.zeros(10, dtype=np.float32),
        },
        "images": {"cam_wrist": np.zeros((16, 16), dtype=np.float32)},
    }
    ws_stats = time_websocket_round_trips(adapter, sample_obs, n_calls=15)

    return {
        "params": params,
        "mflops_per_call": round(mflops, 3),
        "mflops_per_env_step": round(mflops / max(chunk_len, 1), 3),
        "inference_latency_ms": round(infer_ms, 3),
        "effective_control_hz": round((1000.0 / infer_ms) * max(chunk_len, 1), 1),
        "robodojo_websocket_roundtrip_ms": ws_stats["mean_roundtrip_ms"],
    }


def run_unified_policy_benchmark(out_dir: Path | None = None) -> dict[str, Any]:
    # The seeds alone do not fix the result: float sums change with the number of threads, and training amplifies that.
    torch.set_num_threads(4)
    out_dir = out_dir or (Path(__file__).resolve().parent / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    bsp_pkg = load_upstream_bispectrum()
    bsp_so2 = bsp_pkg.SO2onDisk(L=16)
    with torch.no_grad():
        bsp_coeffs = int(bsp_so2(torch.zeros(1, 16, 16)).shape[-1])

    dataset = TabletopPickPlaceArena.generate_expert_dataset(n_episodes=240, chunk_h=6, seed=7)
    ppo, sac, rl_train_info = _train_rl_policies(dataset, seed=11)
    act, fm_vla, sigma_vla, bsp_vla, vla_train_info = _train_vla_policies(dataset, bsp_so2, bsp_coeffs, seed=17)

    speculative_calls: list[float] = []  # mean network calls per sample, one value for each policy call

    def speculative_chunk(p: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        chunk, calls = sigma_vla.sample_speculative(p, s)
        speculative_calls.append(calls)
        return chunk

    # Label, module, chunk function, executed steps per call, extra action noise
    model_specs = [
        ("PPO (RL)", ppo, lambda p, s: ppo(p, s), 1, 0.045),
        ("SAC (RL)", sac, lambda p, s: sac(p, s), 1, 0.035),
        ("ACT (Chunk H=6)", act, lambda p, s: act(p, s)[0], 3, 0.0),
        ("FlowMatchingVLA (NFE=8)", fm_vla, lambda p, s: fm_vla.sample_chunk(p, s, nfe=8), 3, 0.0),
        ("SigmaDistilledVLA (NFE=2)", sigma_vla, lambda p, s: sigma_vla.sample_chunk(p, s, nfe=2), 3, 0.0),
        ("SigmaDistilledVLA-Spec", sigma_vla, speculative_chunk, 3, 0.0),
        ("BispectrumActVLA (SO2)", bsp_vla, lambda p, s: bsp_vla(p, s), 3, 0.0),
    ]

    leaderboard: dict[str, Any] = {}
    for label, mod, fn, exec_h, jitter in model_specs:
        ev = evaluate_policy_across_regimes(label, fn, exec_horizon=exec_h, n_episodes=48, add_rl_exploration_jitter=jitter)
        prof = profile_model_compute_and_robodojo_ws(label, mod, fn, chunk_len=exec_h)
        leaderboard[label] = {**prof, **ev}

    # The evaluation starts with the regime `id_clean`: one policy call for every 3 steps.
    speculative_nfe = round(float(np.mean(speculative_calls[: math.ceil(TabletopPickPlaceArena.HORIZON / 3)])), 2)

    # Teacher against student for 1 to 16 network calls, 36 episodes per point
    nfe_values = [1, 2, 4, 8, 16]
    teacher_nfe_succ, student_nfe_succ, student_nfe_ms, student_nfe_mflops = [], [], [], []
    p1, s1 = torch.randn(1, 16, 16), torch.randn(1, 10)
    for nfe in nfe_values:
        ev_t = evaluate_policy_across_regimes(f"Teacher_NFE{nfe}", lambda p, s, k=nfe: fm_vla.sample_chunk(p, s, nfe=k), 3, n_episodes=36)
        ev_s = evaluate_policy_across_regimes(f"Student_NFE{nfe}", lambda p, s, k=nfe: sigma_vla.sample_chunk(p, s, nfe=k), 3, n_episodes=36)
        teacher_nfe_succ.append(ev_t["regimes"]["id_clean"]["success_pct"])
        student_nfe_succ.append(ev_s["regimes"]["id_clean"]["success_pct"])
        with FlopCounterMode(display=False) as fc_n:
            _ = sigma_vla.sample_chunk(p1, s1, nfe=nfe)
        student_nfe_mflops.append(round(fc_n.get_total_flops() / 1e6, 3))
        with torch.inference_mode():
            t0 = time.perf_counter()
            for _ in range(25):
                _ = sigma_vla.sample_chunk(p1, s1, nfe=nfe)
            student_nfe_ms.append(round((time.perf_counter() - t0) * 1000.0 / 25.0, 3))

    # Figure 1: training, network calls and latency
    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.4, "axes.labelsize": 9.3})
    fig1, axes1 = plt.subplots(2, 2, figsize=(15.6, 9.8), dpi=180)
    fig1.suptitle(
        "Small policies on a synthetic pick-and-place task: training, network calls and latency",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )

    # Panel a: return of the PPO rollouts, and the imitation losses of the other networks
    ax = axes1[0, 0]
    rl_x = np.arange(1, len(rl_train_info["ppo_return_curve"]) + 1)
    ax.plot(rl_x, rl_train_info["ppo_return_curve"], "-", color="#2563eb", lw=2.2, label="PPO: return of the rollouts (left)")
    ax_r = ax.twinx()
    for curve, style, color, text in (
        (rl_train_info["sac_imitation_loss_curve"], "--", "#0891b2", "SAC: imitation part of the loss (right)"),
        (vla_train_info["act_loss_curve"], "-", "#d97706", "ACT: training loss (right)"),
        (vla_train_info["bsp_loss_curve"], ":", "#059669", "BispectrumActVLA: training loss (right)"),
    ):
        ax_r.plot(np.linspace(1, len(rl_x), len(curve)), curve, style, color=color, lw=1.9, label=text)
    ax.set_title("(a) Training curves")
    ax.set_xlabel("PPO update (the other curves are stretched to the same width)")
    ax.set_ylabel("Mean return of the PPO rollouts", color="#1d4ed8")
    ax_r.set_ylabel("Loss (squared error)", color="#0f172a")
    ax.grid(True, alpha=0.28)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=7.6)

    # Panel b: success against the number of network calls
    ax2 = axes1[0, 1]
    ax2.plot(nfe_values, student_nfe_succ, "-o", color="#059669", lw=2.4, ms=6, label="Student (SigmaDistilledVLA)")
    ax2.plot(nfe_values, teacher_nfe_succ, "--s", color="#dc2626", lw=2.0, ms=5.5, label="Teacher (FlowMatchingVLA)")
    spec_succ = leaderboard["SigmaDistilledVLA-Spec"]["regimes"]["id_clean"]["success_pct"]
    ax2.scatter([speculative_nfe], [spec_succ], s=130, marker="*", color="#7c3aed", zorder=6, label=f"Student, speculative (mean {speculative_nfe:.1f} calls)")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(nfe_values)
    ax2.set_xticklabels([str(k) for k in nfe_values])
    ax2.set_xlabel("Network calls per action chunk (NFE)")
    ax2.set_ylabel("Success in the training regime [%]")
    ax2.set_ylim(0, 105)
    ax2.set_title("(b) Success against the number of network calls")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", fontsize=8.0)

    # Panel c: latency against the mean success in the three shifted regimes
    ax3 = axes1[1, 0]
    palette = {
        "PPO (RL)": "#2563eb",
        "SAC (RL)": "#0891b2",
        "ACT (Chunk H=6)": "#d97706",
        "FlowMatchingVLA (NFE=8)": "#dc2626",
        "SigmaDistilledVLA (NFE=2)": "#10b981",
        "SigmaDistilledVLA-Spec": "#7c3aed",
        "BispectrumActVLA (SO2)": "#059669",
    }
    for label, info in leaderboard.items():
        x_ms = info["inference_latency_ms"]
        y_ood = info["ood_mean_success_pct"]
        sz = max(info["mflops_per_call"] * 55.0, 55.0)
        ax3.scatter(x_ms, y_ood, s=min(sz, 380.0), color=palette[label], alpha=0.85, edgecolors="#0f172a", lw=1.0, label=f"{label} ({info['mflops_per_call']:.2f} MFLOPs)")
    ax3.set_xlabel("Time of one policy call [ms]")
    ax3.set_ylabel("Mean success in the three shifted regimes [%]")
    ax3.set_ylim(-4, 105)
    ax3.set_title("(c) Time per call against success under a shift (bubble size: MFLOPs)")
    ax3.grid(True, alpha=0.28)
    ax3.legend(loc="upper right", fontsize=7.3)

    # Panel d: direct call against the round trip through the adapter
    ax4 = axes1[1, 1]
    short_names = ["PPO", "SAC", "ACT", "Flow\n(NFE=8)", "Sigma\n(NFE=2)", "Sigma\nSpec", "Bispec\nVLA"]
    raw_ms = [leaderboard[k]["inference_latency_ms"] for k, *_ in model_specs]
    ws_ms = [leaderboard[k]["robodojo_websocket_roundtrip_ms"] for k, *_ in model_specs]
    x_idx = np.arange(len(short_names))
    ax4.bar(x_idx - 0.18, raw_ms, width=0.34, color="#3b82f6", label="Direct call")
    ax4.bar(x_idx + 0.18, ws_ms, width=0.34, color="#0f766e", label="Round trip through the RoboDojo server (WebSocket, localhost)")
    ax4.axhline(20.0, color="#dc2626", ls=":", lw=1.5, label="20 ms: period of a 50 Hz loop")
    ax4.set_xticks(x_idx)
    ax4.set_xticklabels(short_names)
    ax4.set_ylabel("Time [ms]")
    ax4.set_title("(d) Time of one policy call")
    ax4.grid(True, axis="y", alpha=0.28)
    ax4.legend(loc="upper left", fontsize=7.8)

    fig1.tight_layout(rect=[0, 0, 1, 0.955])
    fig1_path = out_dir / "01_unified_rl_vla_training_and_pareto.png"
    fig1.savefig(fig1_path)
    plt.close(fig1)

    # Figure 2: shifted regimes and smoothness
    fig2, axes2 = plt.subplots(2, 2, figsize=(15.6, 9.8), dpi=180)
    fig2.suptitle(
        "Small policies on a synthetic pick-and-place task: shifted regimes and smoothness",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )

    # Panel a: success per regime
    ax_a = axes2[0, 0]
    reg_keys = ["id_clean", "ood_pose_shift", "ood_lighting_glare", "ood_camera_roll"]
    reg_labels = ["Training\nregime", "Object area\n26 × 22 cm", "Patch noise\n8 ×", "Camera roll\n95° to 158°"]
    xg = np.arange(len(reg_keys))
    width_g = 0.12
    for m_i, (m_name, info) in enumerate(leaderboard.items()):
        vals = [info["regimes"][rk]["success_pct"] for rk in reg_keys]
        ax_a.bar(xg + (m_i - 3) * width_g, vals, width=width_g, color=palette[m_name], label=m_name)
    ax_a.set_xticks(xg)
    ax_a.set_xticklabels(reg_labels)
    ax_a.set_ylim(0, 110)
    ax_a.set_ylabel("Success [%]")
    ax_a.set_title("(a) Success per regime, 48 episodes each")
    ax_a.grid(True, axis="y", alpha=0.28)
    ax_a.legend(loc="upper left", fontsize=7.4, ncol=2)

    # Panel b: integrated squared jerk of the end effector (lower is smoother)
    ax_b = axes2[0, 1]
    isj_vals = [leaderboard[k]["regimes"]["id_clean"]["ee_isj_m2_s5"] for k, *_ in model_specs]
    bars_isj = ax_b.bar(x_idx, isj_vals, width=0.52, color=[palette[k] for k, *_ in model_specs])
    for b_item in bars_isj:
        ax_b.text(b_item.get_x() + b_item.get_width() / 2.0, b_item.get_height() * 1.02, f"{b_item.get_height():.0f}", ha="center", fontsize=8.0, fontweight="bold")
    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels(short_names)
    ax_b.set_ylabel("EE-ISJ [m²/s⁵]")
    ax_b.set_title("(b) Integrated squared jerk of the gripper path in the training regime (lower is smoother)")
    ax_b.grid(True, axis="y", alpha=0.28)

    # Panel c: SPARC in the training regime against the staged score under camera roll
    ax_c = axes2[1, 0]
    for label, info in leaderboard.items():
        sp_val = info["regimes"]["id_clean"]["sparc"]
        if sp_val is None:
            continue
        st_val = info["regimes"]["ood_camera_roll"]["robodojo_staged_score"]
        ax_c.scatter(sp_val, st_val, s=140, color=palette[label], edgecolors="#0f172a", lw=1.0, label=label)
    ax_c.set_xlabel("SPARC in the training regime (closer to 0 is smoother)")
    ax_c.set_ylabel("Staged score under camera roll [0 to 1]")
    ax_c.set_ylim(0, 1.05)
    ax_c.set_title("(c) Smoothness against the staged score under camera roll")
    ax_c.grid(True, alpha=0.28)
    ax_c.legend(loc="upper left", fontsize=7.5)

    # Panel d: table
    ax_d = axes2[1, 1]
    ax_d.axis("off")
    col_labels = ["Policy", "Parameters", "MFLOPs", "Time [ms]", "ID [%]", "Roll [%]", "EE-ISJ"]
    table_rows = []
    for k, *_ in model_specs:
        inf = leaderboard[k]
        table_rows.append(
            [
                k,
                f"{inf['params']/1e3:.0f}K",
                f"{inf['mflops_per_call']:.2f}",
                f"{inf['inference_latency_ms']:.2f}",
                f"{inf['regimes']['id_clean']['success_pct']:.0f}",
                f"{inf['regimes']['ood_camera_roll']['success_pct']:.0f}",
                f"{inf['regimes']['id_clean']['ee_isj_m2_s5']:.0f}",
            ]
        )
    tbl = ax_d.table(cellText=table_rows, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    tbl.scale(1.04, 1.55)
    for (row_i, col_i), cell in tbl.get_celld().items():
        if row_i == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="white", fontweight="bold")
    tbl.auto_set_column_width(range(len(col_labels)))
    ax_d.set_title("(d) Values of the results file", pad=12)

    fig2.tight_layout(rect=[0, 0, 1, 0.955])
    fig2_path = out_dir / "02_robolab_ood_and_smoothness_radar.png"
    fig2.savefig(fig2_path)
    plt.close(fig2)

    summary = {
        "training": {
            "ppo_train_sec": rl_train_info["ppo_train_sec"],
            "ppo_steps_per_sec": rl_train_info["ppo_steps_per_sec"],
            "sac_train_sec": rl_train_info["sac_train_sec"],
            "act_train_sec": vla_train_info["act_train_sec"],
            "flow_matching_train_sec": vla_train_info["fm_train_sec"],
            "sigma_distillation_sec": vla_train_info["sigma_distill_sec"],
            "bispectrum_vla_train_sec": vla_train_info["bispectrum_vla_train_sec"],
        },
        "sigma_nfe_sweep": {
            "nfe": nfe_values,
            "teacher_id_success_pct": teacher_nfe_succ,
            "student_id_success_pct": student_nfe_succ,
            "speculative_mean_nfe_id": speculative_nfe,
            "student_mflops": student_nfe_mflops,
            "student_latency_ms": student_nfe_ms,
        },
        "leaderboard": leaderboard,
        "figures": [str(p.relative_to(REPO_ROOT)) for p in (fig1_path, fig2_path)],
    }
    (out_dir / "benchmark_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_unified_policy_benchmark()
    print(json.dumps({"training": res["training"], "sigma_nfe_sweep": res["sigma_nfe_sweep"]}, indent=2))
