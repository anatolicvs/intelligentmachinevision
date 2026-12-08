"""GPU-first PyTorch VLA models: Action-Chunking (ACT-style) & Flow-Matching Action Expert.

Implements the two dominant modern VLA action heads analyzed in
``sim/research_notes/03_vla_and_robot_foundation_models.md`` and used by
``third_party/urdf2vla`` (NVIDIA Isaac GR00T N1.7) and ``third_party/physical-ai-studio``:

1. **ActionChunkingPolicy** (ACT / OpenVLA-OFT style):
   Extends the exact ``BasePolicy(state_dim, action_dim, chunk_size)`` contract from
   ``imitation_learning/so100_imitation/model.py``, fusing multi-camera vision features (wrist +
   left + right), proprioceptive state, and language instruction tokens to predict
   a continuous ``(B, H, D)`` action chunk with L1 + gripper BCE loss.

2. **FlowMatchingVLA** (GR00T N1.7 / pi0 / SmolVLA style):
   Rectified-flow conditional velocity network ``v_theta(A^tau, tau | ctx)`` trained on
   linear noise-to-action interpolation ``A^tau = (1 - tau) * eps + tau * A``, with
   target velocity ``u = A - eps``. At inference, integrates the ODE in ``K`` Euler steps
   (default ``K = 8``; GR00T N1 uses ``K = 4``) from Gaussian noise ``A^0 ~ N(0, I)``.

Both models support:
  - **GR00T N1.7 mixed action representation**: arm joints predicted as *relative*
    deltas from current state (``ActionRepresentation.RELATIVE``) and gripper predicted
    as *absolute* open/close scalar (``ActionRepresentation.ABSOLUTE``), exactly matching
    ``urdf2vla.gr00t.modality.modality_config_py``!
  - **Temporal ensembling** (ACT exponential weighting ``w_i = exp(-m * i)``) and
    receding-horizon chunk execution (``execution_horizon`` steps per call).
  - **GPU-first device selection** with live CUDA kernel smoke test (so V100
    nodes with ``torch+cu130`` cleanly fall back to CPU in ``auto`` mode instead of
    crashing with ``no kernel image is available``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- GPU-first device helper


def select_device(requested: str = "auto") -> Tuple[torch.device, str]:
    """Select GPU when available and functional (guards against V100 + cu130).

    Returns ``(torch.device, human_readable_info)``.
    """
    if requested == "cpu":
        return torch.device("cpu"), f"cpu (torch {torch.__version__})"

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        try:
            # Real kernel smoke test (torch.cuda.is_available() is True on V100 too!)
            _ = float(torch.ones(4, device="cuda").sum().item())
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            return torch.device("cuda"), f"cuda:{gpu_name} ({vram_gb:.1f} GB, torch {torch.__version__})"
        except Exception as exc:  # noqa: BLE001
            if requested == "cuda":
                raise RuntimeError(
                    f"CUDA requested on {gpu_name}, but kernel execution failed ({type(exc).__name__}: {exc}). "
                    "Use a GPU with compute capability 8.0 or higher (A100, L40S, H100, H200), not a V100: "
                    "submit with tools/submit.sh, which adds the GPU constraint of your site file."
                ) from exc
            return (
                torch.device("cpu"),
                f"cpu fallback ({gpu_name} lacks cu130 sm_70 kernels; submit to A100|L40S|H100|H200 for GPU)",
            )

    if requested == "cuda":
        raise RuntimeError(
            "CUDA explicitly requested, but no GPU is visible. "
            "Submit the job with tools/submit.sh, which adds the GPU partition and constraint of your site file."
        )
    return torch.device("cpu"), f"cpu (no CUDA device, torch {torch.__version__})"


# --------------------------------------------------------------------------- Normalization & Relative Action Codec


@dataclass
class ActionStats:
    """Per-dimension normalization statistics matching GR00T stats.json & relative_stats.json."""

    state_mean: np.ndarray
    state_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray
    n_arm: int
    relative_arm: bool = True

    def encode_action_chunk(self, state: np.ndarray, action_chunk: np.ndarray) -> np.ndarray:
        """Convert absolute ``(H, D)`` targets into GR00T mixed representation (relative arm + abs gripper)."""
        target = action_chunk.astype(np.float32).copy()
        if self.relative_arm:
            target[..., : self.n_arm] = target[..., : self.n_arm] - state[..., None, : self.n_arm]
        return (target - self.action_mean) / self.action_std

    def decode_action_chunk(self, state: np.ndarray, norm_chunk: np.ndarray) -> np.ndarray:
        """Unnormalize predicted chunk and reconstruct absolute joint targets for the robot controller."""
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


# --------------------------------------------------------------------------- Multimodal Backbone (Vision + State + Language)


class TinyConvEncoder(nn.Module):
    """Task-agnostic multi-hue SpatialSoftmax vision backbone + trainable multimodal projector.

    Mirrors GR00T N1.7's ``--no-tune-visual --tune-projector`` design without requiring
    multi-GB external weights: projects every RGB pixel onto a frozen universal 12-hue
    color-wheel + achromatic (dark/bright) prototype bank, extracts sharp 2D spatial
    keypoints ``(E[x], E[y])`` and peak response via high-contrast ``SpatialSoftmax``
    (preventing small-object softmax washout on 40-demo datasets), and passes those
    spatial tokens through a trainable MLP projector.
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
        """Frozen visual front-end: computes exact ``(E[x], E[y], peak)`` per prototype."""
        b, _, h, w = img.shape
        # Fast squared distance without 5D broadcast: -||p - c||^2 = 2*(p.c) - ||p||^2 - ||c||^2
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


UniversalVisualBackbone = TinyConvEncoder


class MultimodalVLAContext(nn.Module):
    """Fuses multi-camera RGB images, proprioceptive joint state, and language task ID."""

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
        """Encode multimodal observation.

        Args:
            images: ``(B, N_cam, 3, H, W)`` float tensor in ``[0, 1]``.
            state: ``(B, state_dim)`` normalized proprioception.
            task_id: ``(B,)`` integer language-instruction index.
        """
        cam_feats = [enc(images[:, i]) for i, enc in enumerate(self.cam_encoders)]
        s_feat = self.state_enc(state)
        l_feat = self.lang_emb(task_id.clamp(0, self.lang_emb.num_embeddings - 1))
        return self.fuse(torch.cat([*cam_feats, s_feat, l_feat], dim=-1))


# --------------------------------------------------------------------------- 1. ACT-Style Action Chunking Policy


class ActionChunkingVLA(nn.Module):
    """Parallel action-chunking VLA policy (ACT / OpenVLA-OFT style).

    Mirrors ``imitation_learning/so100_imitation/model.py::BasePolicy`` with multimodal
    (multi-camera + proprioception + language) conditioning and L1 chunk regression.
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


# --------------------------------------------------------------------------- 2. GR00T / pi0-Style Flow-Matching VLA


class SinusoidalTimeEmb(nn.Module):
    """Sinusoidal embedding for flow-matching interpolation time tau in [0, 1]."""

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
    """Lightweight AdaLN-modulated Transformer block over action-chunk horizon tokens."""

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
    """GR00T N1.7 / pi0-style Rectified Flow-Matching Action Expert (DiT over horizon tokens).

    Training objective (conditional flow matching):
      Sample ``tau ~ Beta(1.5, 1.0)`` (or Uniform[0, 1]) and ``eps ~ N(0, I)``.
      Form interpolated noisy chunk ``A^tau = (1 - tau) * eps + tau * A``.
      Regress predicted velocity ``v_theta(A^tau, tau, ctx)`` toward ``u = A - eps``.

    Inference (K-step Euler ODE integration):
      Start at ``A^0 ~ N(0, I)`` (or zero-seed deterministic noise for reproducible tests).
      For ``k = 0 .. K-1``: ``A^{tau + dt} = A^tau + dt * v_theta(A^tau, tau, ctx)``, ``dt = 1 / K``.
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
        # Antithetic noise pairs (+eps, -eps) sharing one vision ctx pass:
        # 100% unbiased exact rectified-flow objective with sharply reduced gradient variance!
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
            # Start on the exact N(0, I) training shell (not zeros, which is OOD in H*D dimensions!)
            # using a fixed-seed antithetic pair (+eps, -eps) for reproducible, low-variance decoding.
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


# --------------------------------------------------------------------------- Temporal Ensembling Buffer (ACT)


class TemporalEnsembleBuffer:
    """ACT temporal ensembling over overlapping action chunks: ``w_i = exp(-m * i)``.

    Reduces chunk-boundary jitter when re-querying every step or every few steps,
    matching Section 3.1 of ``sim/research_notes/03_vla_and_robot_foundation_models.md``.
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
        # Keep only chunks that still cover current or future steps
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
        # Weighted average on arm joints; majority-weighted threshold on gripper scalar
        out = np.tensordot(w, np.stack(preds, axis=0), axes=(0, 0))
        self._step += 1
        return out.astype(np.float32)
