"""Two small PyTorch policies that map camera images, joint state and a task index to an action chunk.

  - ``ActionChunkingVLA`` predicts the chunk in one pass and learns with an L1 loss, as in ACT.
  - ``FlowMatchingVLA`` learns a velocity from noise to actions and follows it in Euler steps, as in GR00T and pi0.

``ActionStats`` normalizes the actions. Arm actions are relative to the current joint angles, and the gripper is
absolute, as in ``urdf2vla/gr00t/modality.py``. ``TemporalEnsembleBuffer`` averages overlapping chunks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def select_device(requested: str = "auto") -> Tuple[torch.device, str]:
    """Return the device and a short text about it.

    "auto" takes the GPU only if a small computation runs on it. ``torch.cuda.is_available()`` is also True for a GPU
    that the PyTorch build does not support. An example is a V100 with a build for CUDA 13.0.
    """
    if requested == "cpu":
        return torch.device("cpu"), f"cpu (torch {torch.__version__})"

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        try:
            _ = float(torch.ones(4, device="cuda").sum().item())
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            return torch.device("cuda"), f"cuda:{gpu_name} ({vram_gb:.1f} GB, torch {torch.__version__})"
        except Exception as exc:  # noqa: BLE001
            if requested == "cuda":
                raise RuntimeError(
                    f"CUDA requested on {gpu_name}, but kernel execution failed ({type(exc).__name__}: {exc}). "
                    "Use a GPU with compute capability 8.0 or higher (A100, L40S, H100, H200), not a V100: "
                    "give sbatch the GPU type of your cluster with --constraint."
                ) from exc
            return (
                torch.device("cpu"),
                f"cpu ({gpu_name} is visible, but the test computation failed with {type(exc).__name__})",
            )

    if requested == "cuda":
        raise RuntimeError(
            "CUDA explicitly requested, but no GPU is visible. "
            "Give sbatch the GPU partition of your cluster with -p, and the GPU type with --constraint."
        )
    return torch.device("cpu"), f"cpu (no CUDA device, torch {torch.__version__})"


@dataclass
class ActionStats:
    """Mean and standard deviation of each state and action dimension. The first ``n_arm`` dimensions are the arm."""

    state_mean: np.ndarray
    state_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray
    n_arm: int
    relative_arm: bool = True

    def encode_action_chunk(self, state: np.ndarray, action_chunk: np.ndarray) -> np.ndarray:
        """Turn absolute targets ``(H, D)`` into normalized training targets (relative arm, absolute gripper)."""
        target = action_chunk.astype(np.float32).copy()
        if self.relative_arm:
            target[..., : self.n_arm] = target[..., : self.n_arm] - state[..., None, : self.n_arm]
        return (target - self.action_mean) / self.action_std

    def decode_action_chunk(self, state: np.ndarray, norm_chunk: np.ndarray) -> np.ndarray:
        """Turn a predicted chunk back into absolute joint targets and the gripper value."""
        raw = norm_chunk * self.action_std + self.action_mean
        if self.relative_arm:
            raw = raw.copy()
            raw[..., : self.n_arm] = raw[..., : self.n_arm] + state[..., None, : self.n_arm]
        return raw

    def normalize_state(self, state: np.ndarray) -> np.ndarray:
        return (state.astype(np.float32) - self.state_mean) / self.state_std

    def to_dict(self) -> Dict[str, object]:
        return {
            "state_mean": self.state_mean.tolist(),
            "state_std": self.state_std.tolist(),
            "action_mean": self.action_mean.tolist(),
            "action_std": self.action_std.tolist(),
            "n_arm": int(self.n_arm),
            "relative_arm": bool(self.relative_arm),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "ActionStats":
        return cls(
            state_mean=np.asarray(d["state_mean"], dtype=np.float32),
            state_std=np.asarray(d["state_std"], dtype=np.float32),
            action_mean=np.asarray(d["action_mean"], dtype=np.float32),
            action_std=np.asarray(d["action_std"], dtype=np.float32),
            n_arm=int(d["n_arm"]),
            relative_arm=bool(d.get("relative_arm", True)),
        )


class TinyConvEncoder(nn.Module):
    """Image encoder that finds where 14 fixed colours are in the image. It has no convolution.

    The colours are 12 hues, one dark and one bright colour. Each pixel is compared with each colour. A softmax over all
    pixels gives the mean position (x, y) of the colour. The best similarity is the third number. An MLP maps these 42
    numbers to ``out_dim``. Only the MLP is trained.
    """

    def __init__(self, out_dim: int = 64, n_hues: int = 12, beta: float = 25.0):
        super().__init__()
        protos: List[List[float]] = []
        for i in range(n_hues):
            h = (i / float(n_hues)) * 6.0
            c = 0.85 * 0.85
            x = c * (1.0 - abs(h % 2.0 - 1.0))
            m = 0.85 - c
            sector = int(h) % 6
            rgb = [(c, x, 0.0), (x, c, 0.0), (0.0, c, x), (0.0, x, c), (x, 0.0, c), (c, 0.0, x)][sector]
            protos.append([rgb[0] + m, rgb[1] + m, rgb[2] + m])
        protos.append([0.12, 0.16, 0.30])  # dark / navy
        protos.append([0.92, 0.93, 0.95])  # bright / white
        p_t = torch.tensor(protos, dtype=torch.float32)  # (K, 3)
        self.register_buffer("prototypes", p_t)
        self.register_buffer("proto_norm2", p_t.pow(2).sum(dim=-1).view(1, -1, 1, 1))
        self.beta = float(beta)
        k = len(protos)
        self.proj = nn.Sequential(
            nn.Linear(k * 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    @torch.no_grad()
    def extract_spatial_tokens(self, img: torch.Tensor) -> torch.Tensor:
        """Return x, y (-1 to 1 across the image) and the best similarity of each colour, shape ``(B, 3 K)``."""
        b, _, h, w = img.shape
        # -||p - c||^2 = 2 p.c - ||p||^2 - ||c||^2 needs no array of size B x K x 3 x H x W
        dot = torch.einsum("bchw,kc->bkhw", img, 2.0 * self.prototypes)
        img_norm2 = img.pow(2).sum(dim=1, keepdim=True)
        sim = dot - img_norm2 - self.proto_norm2  # (B, K, H, W) in [-3, 0]
        wt = F.softmax((sim * self.beta).reshape(b, -1, h * w), dim=-1).reshape(b, -1, h, w)
        ys = torch.linspace(-1.0, 1.0, h, device=img.device, dtype=img.dtype).view(1, 1, h, 1)
        xs = torch.linspace(-1.0, 1.0, w, device=img.device, dtype=img.dtype).view(1, 1, 1, w)
        ex = (wt * xs).sum(dim=(2, 3))
        ey = (wt * ys).sum(dim=(2, 3))
        peak = sim.amax(dim=(2, 3))
        return torch.cat([ex, ey, peak], dim=-1)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        tokens = self.extract_spatial_tokens(img)
        return self.proj(tokens)


class MultimodalVLAContext(nn.Module):
    """Combine camera images, joint state and task index into one context vector."""

    def __init__(
        self,
        state_dim: int,
        n_cameras: int = 3,
        vocab_size: int = 16,
        cam_feat_dim: int = 48,
        context_dim: int = 192,
    ):
        super().__init__()
        self.n_cameras = n_cameras
        self.cam_encoders = nn.ModuleList([TinyConvEncoder(cam_feat_dim) for _ in range(n_cameras)])
        self.state_enc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.lang_emb = nn.Embedding(max(vocab_size, 4), 32)
        in_dim = n_cameras * cam_feat_dim + 64 + 32
        self.fuse = nn.Sequential(
            nn.Linear(in_dim, context_dim),
            nn.LayerNorm(context_dim),
            nn.SiLU(),
            nn.Linear(context_dim, context_dim),
            nn.LayerNorm(context_dim),
            nn.SiLU(),
        )
        self.context_dim = context_dim

    def forward(self, images: torch.Tensor, state: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        """Return the context vector, shape ``(B, context_dim)``.

        Args:
            images: ``(B, N_cam, 3, H, W)``, float in [0, 1].
            state: ``(B, state_dim)``, normalized.
            task_id: ``(B,)``, index of the instruction.
        """
        cam_feats = [enc(images[:, i]) for i, enc in enumerate(self.cam_encoders)]
        s_feat = self.state_enc(state)
        l_feat = self.lang_emb(task_id.clamp(0, self.lang_emb.num_embeddings - 1))
        return self.fuse(torch.cat([*cam_feats, s_feat, l_feat], dim=-1))


class ActionChunkingVLA(nn.Module):
    """Predict the whole chunk in one pass, with an L1 loss as in ACT.

    ACT uses a transformer and a variational autoencoder. This policy has only an MLP after the context vector.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int = 16,
        n_cameras: int = 3,
        vocab_size: int = 16,
        context_dim: int = 192,
        gripper_loss_weight: float = 2.0,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.gripper_loss_weight = gripper_loss_weight
        self.backbone = MultimodalVLAContext(state_dim, n_cameras=n_cameras, vocab_size=vocab_size, context_dim=context_dim)
        self.head = nn.Sequential(
            nn.Linear(context_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, chunk_size * action_dim),
        )

    def forward(self, images: torch.Tensor, state: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        ctx = self.backbone(images, state, task_id)
        return self.head(ctx).view(-1, self.chunk_size, self.action_dim)

    def compute_loss(
        self, images: torch.Tensor, state: torch.Tensor, task_id: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        pred = self.forward(images, state, task_id)
        err = torch.abs(pred - action_chunk)
        arm_loss = err[..., :-1].mean()
        grip_loss = err[..., -1:].mean()
        return arm_loss + self.gripper_loss_weight * grip_loss

    @torch.no_grad()
    def sample_actions(self, images: torch.Tensor, state: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        return self.forward(images, state, task_id)


class SinusoidalTimeEmb(nn.Module):
    """Sine and cosine features of the flow time tau in [0, 1]."""

    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            torch.linspace(0.0, math.log(1000.0), half, device=tau.device, dtype=tau.dtype)
        )
        args = tau[:, None] * freqs[None, :] * (2.0 * math.pi)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class DiTActionBlock(nn.Module):
    """Transformer block over the steps of the chunk. The condition sets scale and shift after each LayerNorm (AdaLN)."""

    def __init__(self, d_model: int, n_heads: int, cond_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 4 * d_model))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        s1, b1, s2, b2 = self.ada(cond).chunk(4, dim=-1)
        h = self.norm1(x) * (1.0 + s1[:, None, :]) + b1[:, None, :]
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        h2 = self.norm2(x) * (1.0 + s2[:, None, :]) + b2[:, None, :]
        return x + self.ffn(h2)


class FlowMatchingVLA(nn.Module):
    """Flow-matching policy: a small transformer over the steps of the chunk, in the style of GR00T and pi0.

    Training: draw tau uniformly from [0, 1] and noise eps from N(0, I). The input is
    ``A^tau = (1 - tau) * eps + tau * A``, and the target velocity is ``A - eps``. GR00T N1 and pi0 draw tau from a
    Beta distribution instead.

    Sampling: start with noise and take K Euler steps ``A <- A + v / K``. The default is K = 8. GR00T N1 uses K = 4
    (arXiv 2503.14734, Sec. 2.1).
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int = 16,
        n_cameras: int = 3,
        vocab_size: int = 16,
        context_dim: int = 192,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        denoise_steps: int = 8,
        gripper_loss_weight: float = 2.0,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.denoise_steps = denoise_steps
        self.gripper_loss_weight = gripper_loss_weight

        self.backbone = MultimodalVLAContext(state_dim, n_cameras=n_cameras, vocab_size=vocab_size, context_dim=context_dim)
        self.time_emb = SinusoidalTimeEmb(64)
        self.cond_proj = nn.Sequential(
            nn.Linear(context_dim + 64, context_dim),
            nn.SiLU(),
            nn.Linear(context_dim, context_dim),
        )
        self.action_in = nn.Linear(action_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)
        self.blocks = nn.ModuleList([DiTActionBlock(d_model, n_heads, context_dim) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.action_out = nn.Linear(d_model, action_dim)

    def predict_velocity(
        self,
        noisy_chunk: torch.Tensor,
        tau: torch.Tensor,
        ctx: torch.Tensor,
    ) -> torch.Tensor:
        cond = self.cond_proj(torch.cat([ctx, self.time_emb(tau)], dim=-1))
        h = self.action_in(noisy_chunk) + self.pos_emb
        for blk in self.blocks:
            h = blk(h, cond)
        return self.action_out(self.out_norm(h))

    def compute_loss(
        self, images: torch.Tensor, state: torch.Tensor, task_id: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        b = action_chunk.shape[0]
        ctx = self.backbone(images, state, task_id)
        tau = torch.rand(b, device=action_chunk.device, dtype=action_chunk.dtype)
        eps = torch.randn_like(action_chunk)
        # Each sample is used twice, with +eps and with -eps, for one pass through the image encoder. Both are samples
        # of N(0, I), so the expected loss is the same.
        ctx2 = torch.cat([ctx, ctx], dim=0)
        tau2 = torch.cat([tau, tau], dim=0)
        eps2 = torch.cat([eps, -eps], dim=0)
        act2 = torch.cat([action_chunk, action_chunk], dim=0)
        tau_view = tau2[:, None, None]
        noisy = (1.0 - tau_view) * eps2 + tau_view * act2
        target_v = act2 - eps2
        pred_v = self.predict_velocity(noisy, tau2, ctx2)
        sq = (pred_v - target_v).pow(2)
        return sq[..., :-1].mean() + self.gripper_loss_weight * sq[..., -1:].mean()

    @torch.no_grad()
    def sample_actions(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        task_id: torch.Tensor,
        steps: Optional[int] = None,
        return_trajectory: bool = False,
        deterministic: bool = True,
    ) -> torch.Tensor | Tuple[torch.Tensor, List[torch.Tensor]]:
        k_steps = steps or self.denoise_steps
        b = state.shape[0]
        ctx = self.backbone(images, state, task_id)
        if deterministic:
            # Fixed noise gives repeatable results. Zeros are no typical noise: samples of N(0, I) in H * D dimensions
            # have a norm near sqrt(H * D). The output is the mean of the paths from +eps and from -eps.
            gen = torch.Generator(device="cpu").manual_seed(0)
            eps = torch.randn((b, self.chunk_size, self.action_dim), generator=gen, dtype=state.dtype).to(state.device)
            x = torch.cat([eps, -eps], dim=0)
            ctx_run = torch.cat([ctx, ctx], dim=0)
            b_run = 2 * b
        else:
            x = torch.randn(b, self.chunk_size, self.action_dim, device=state.device, dtype=state.dtype)
            ctx_run = ctx
            b_run = b
        traj = [x[:b].clone()] if return_trajectory else []
        dt = 1.0 / float(k_steps)
        for i in range(k_steps):
            tau = torch.full((b_run,), i * dt, device=state.device, dtype=state.dtype)
            v = self.predict_velocity(x, tau, ctx_run)
            x = x + dt * v
            if return_trajectory:
                traj.append((0.5 * (x[:b] + x[b:])).clone() if deterministic else x.clone())
        out = 0.5 * (x[:b] + x[b:]) if deterministic else x
        if return_trajectory:
            return out, traj
        return out


class TemporalEnsembleBuffer:
    """Temporal ensembling of ACT: the weighted mean of all chunks that cover the current step.

    The weights are ``exp(-m * i)``, divided by their sum. i = 0 is the oldest chunk in the buffer, so it counts most
    (Algorithm 2 in arXiv 2304.13705).
    """

    def __init__(self, chunk_size: int, action_dim: int, decay_m: float = 0.05):
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.decay_m = decay_m
        self.reset()

    def reset(self) -> None:
        self._step = 0
        self._history: List[Tuple[int, np.ndarray]] = []  # (start_step, (H, D) chunk)

    def push_chunk(self, chunk: np.ndarray) -> None:
        self._history.append((self._step, np.asarray(chunk, dtype=np.float64)))
        # Drop the chunks that ended before the current step
        self._history = [(t0, ch) for t0, ch in self._history if t0 + len(ch) > self._step]

    def pop_action(self) -> np.ndarray:
        preds: List[np.ndarray] = []
        weights: List[float] = []
        for age_idx, (t0, ch) in enumerate(self._history):
            offset = self._step - t0
            if 0 <= offset < len(ch):
                preds.append(ch[offset])
                weights.append(math.exp(-self.decay_m * age_idx))
        if not preds:
            raise RuntimeError("TemporalEnsembleBuffer is empty; call push_chunk() first.")
        w = np.asarray(weights, dtype=np.float64)
        w /= w.sum()
        out = np.tensordot(w, np.stack(preds, axis=0), axes=(0, 0))
        self._step += 1
        return out.astype(np.float32)
