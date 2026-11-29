"""Discrete diffusion against autoregressive decoding of action tokens: one small transformer, two ways to fill a chunk.

Plain words. An action chunk is L tokens. An autoregressive (AR) decoder writes them one by one: L forward passes.
A masked discrete diffusion decoder starts with L [MASK] tokens. Each pass predicts all of them, keeps the surest
ones, and asks again: T forward passes, with T much smaller than L. The catch: tokens that are fixed in the same pass
cannot see each other. If they depend on each other, they can disagree. This module measures that trade.

Sources:
  Post: M. Reuss, "State of VLA Research at ICLR 2026", trend 1 "Discrete Diffusion VLAs".
  Discrete Diffusion VLA, Liang et al., arXiv 2508.20072:
    Sec. 3.4 training: draw a mask ratio from a cosine schedule, cross-entropy on the masked positions only.
    Sec. 3.4 / 3.5 inference: T rounds, keep the top (1 - gamma) * L positions by max confidence, cosine schedule,
      sampled candidates with a temperature that decays.
    Sec. 4.5: AR needs L sequential passes (L = 56 on LIBERO), the diffusion decoder T (T = 12).
  MaskGIT-style decoding is the common root of these decoders; MDLM (arXiv 2406.07524) gives the masked diffusion loss.
Ours: the toy task `TwoWayReach`, the model size, the validity test. Not implemented: the secondary re-masking of
Sec. 3.5 (the paper's main text gives no threshold values), images, language.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def pick_device(requested: str = "auto") -> torch.device:
    """CUDA if it really runs a kernel (the V100 login nodes report CUDA but have no kernels for this torch), else CPU."""
    if requested == "cpu" or (requested == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    try:
        torch.zeros(2, device="cuda").add_(1.0).sum().item()
        return torch.device("cuda")
    except Exception:  # noqa: BLE001  (any CUDA failure means: use the CPU)
        return torch.device("cpu")


# ---------------------------------------------------------------------------------------------------------------------
# Toy task (ours): reach a goal, pass an obstacle on the left or on the right
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TwoWayReach:
    """Chunks with two equally good answers per context.

    Context: the goal g in [-0.5, 0.5]^D. Action at step t, dimension d:
        a[t, d] = g[d] * tau_t + c * sign[d] * sin(pi * tau_t),   tau_t = t / (H - 1)
    The hidden number c = m * A picks the side (m = +1 or -1) and the width of the detour (A in [0.15, 0.45]).
    Every token of a chunk shares the same c. A decoder must keep the tokens consistent with ONE value of c.
    Tokens: `bins` uniform bins on [-1, 1], flattened as index t * D + d (the H x D layout of arXiv 2508.20072 Sec. 3.3).
    """

    horizon: int = 8
    dim: int = 4
    bins: int = 64
    amp_low: float = 0.15
    amp_high: float = 0.45

    @property
    def length(self) -> int:
        return self.horizon * self.dim

    def _shape(self) -> tuple[np.ndarray, np.ndarray]:
        tau = np.linspace(0.0, 1.0, self.horizon)
        sign = np.where(np.arange(self.dim) % 2 == 0, 1.0, -1.0)
        return tau, np.sin(np.pi * tau)[:, None] * sign[None, :]  # tau [H], detour direction q [H, D]

    def trajectory(self, goal: np.ndarray, c: np.ndarray) -> np.ndarray:
        """goal [N, D], c [N] -> actions [N, H, D]."""
        tau, q = self._shape()
        return goal[:, None, :] * tau[None, :, None] + c[:, None, None] * q[None]

    def to_tokens(self, actions: np.ndarray) -> np.ndarray:
        unit = (np.clip(actions, -1.0, 1.0) + 1.0) * 0.5
        return np.minimum((unit * self.bins).astype(np.int64), self.bins - 1).reshape(len(actions), -1)

    def to_actions(self, tokens: np.ndarray) -> np.ndarray:
        """Bin centers, [N, H, D]."""
        return ((np.asarray(tokens, dtype=np.float64) + 0.5) / self.bins * 2.0 - 1.0).reshape(-1, self.horizon, self.dim)

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (goal [n, D] float32, tokens [n, L] int64, c [n])."""
        goal = rng.uniform(-0.5, 0.5, size=(n, self.dim))
        c = rng.choice([-1.0, 1.0], size=n) * rng.uniform(self.amp_low, self.amp_high, size=n)
        return goal.astype(np.float32), self.to_tokens(self.trajectory(goal, c)), c

    def off_manifold(self, goal: np.ndarray, tokens: np.ndarray) -> dict:
        """How far is each decoded chunk from the nearest chunk that the task can produce?

        Fit c by least squares on the detour direction, move it into the allowed set, and measure the rest.
        Returns per-chunk arrays: `max_bins` and `rms_bins` (error in bin widths), `c` (the fitted value) and
        `valid` (max error of at most 1 bin; true data stays below 1 bin, see the tests).
        """
        tau, q = self._shape()
        actions = self.to_actions(tokens)
        rest = actions - goal[:, None, :].astype(np.float64) * tau[None, :, None]
        c = (rest * q[None]).sum(axis=(1, 2)) / (q * q).sum()
        c = np.sign(np.where(c == 0.0, 1.0, c)) * np.clip(np.abs(c), self.amp_low, self.amp_high)
        err = np.abs(actions - self.trajectory(goal.astype(np.float64), c)) / (2.0 / self.bins)
        max_bins = err.max(axis=(1, 2))
        return {"max_bins": max_bins, "rms_bins": np.sqrt((err ** 2).mean(axis=(1, 2))), "c": c, "valid": max_bins <= 1.0}


# ---------------------------------------------------------------------------------------------------------------------
# One transformer, two attention patterns
# ---------------------------------------------------------------------------------------------------------------------


class ChunkTransformer(nn.Module):
    """Context token + L action positions -> logits [B, L, vocab]. `causal=True` gives the AR model.

    Input ids: 0..vocab-1 are action bins, id `vocab` is the special token ([MASK] for diffusion, [BOS] for AR).
    """

    def __init__(self, vocab: int, length: int, ctx_dim: int, causal: bool, d_model: int = 128, layers: int = 4, heads: int = 4,
                 ctx_frequencies: int = 6):
        super().__init__()
        self.vocab, self.length, self.causal = vocab, length, causal
        self.special = vocab
        self.token_emb = nn.Embedding(vocab + 1, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, length + 1, d_model))
        # The context is a few real numbers. Sine and cosine features let the network place them on a fine bin grid.
        self.register_buffer("ctx_freq", math.pi * 2.0 ** torch.arange(ctx_frequencies, dtype=torch.float32))
        self.ctx_proj = nn.Sequential(nn.Linear(ctx_dim * (1 + 2 * ctx_frequencies), d_model), nn.GELU(), nn.Linear(d_model, d_model))
        block = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab)
        nn.init.normal_(self.pos_emb, std=0.02)
        self.forward_passes = 0  # counted by the decoders: the "number of function evaluations" (NFE)

    def forward(self, ctx: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        self.forward_passes += 1
        angle = ctx[:, :, None] * self.ctx_freq
        features = torch.cat([ctx, angle.sin().flatten(1), angle.cos().flatten(1)], dim=1)
        x = torch.cat([self.ctx_proj(features)[:, None, :], self.token_emb(ids)], dim=1) + self.pos_emb
        mask = None
        if self.causal:
            n = x.shape[1]
            mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=x.device), diagonal=1)
        return self.head(self.norm(self.blocks(x, mask=mask)))[:, 1:, :]


def cosine_mask_ratio(u: torch.Tensor | float) -> torch.Tensor | float:
    """gamma(u) = cos(pi / 2 * u): 1 at u = 0 (all masked), 0 at u = 1 (none masked). arXiv 2508.20072 Sec. 3.5."""
    return torch.cos(0.5 * math.pi * u) if isinstance(u, torch.Tensor) else math.cos(0.5 * math.pi * u)


def ar_loss(model: ChunkTransformer, ctx: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Teacher forcing: position i sees [BOS] and tokens 0..i-1 and predicts token i."""
    bos = torch.full_like(tokens[:, :1], model.special)
    logits = model(ctx, torch.cat([bos, tokens[:, :-1]], dim=1))
    return F.cross_entropy(logits.reshape(-1, model.vocab), tokens.reshape(-1))


def masked_loss(model: ChunkTransformer, ctx: torch.Tensor, tokens: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Masked diffusion training (arXiv 2508.20072 Sec. 3.4): mask ratio from the cosine schedule, loss on masked positions."""
    batch, length = tokens.shape
    ratio = cosine_mask_ratio(torch.rand(batch, 1, device=tokens.device, generator=generator))
    masked = torch.rand(batch, length, device=tokens.device, generator=generator) < ratio
    first = torch.zeros_like(masked)
    first[:, 0] = True
    masked = torch.where(masked.any(dim=1, keepdim=True), masked, first)  # at least one masked position per row
    logits = model(ctx, torch.where(masked, torch.full_like(tokens, model.special), tokens))
    return F.cross_entropy(logits[masked], tokens[masked])


def train(model: ChunkTransformer, task: TwoWayReach, steps: int, batch: int = 256, lr: float = 1e-3, seed: int = 0,
          device: torch.device | None = None) -> list[float]:
    """Train on fresh samples of the task. Returns the loss every 100 steps."""
    device = device or next(model.parameters()).device
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    history = []
    model.train()
    for step in range(steps):
        goal, tokens, _ = task.sample(batch, rng)
        ctx, tok = torch.from_numpy(goal).to(device), torch.from_numpy(tokens).to(device)
        loss = ar_loss(model, ctx, tok) if model.causal else masked_loss(model, ctx, tok, gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps - 1:
            history.append(float(loss.item()))
    model.eval()
    return history


# ---------------------------------------------------------------------------------------------------------------------
# Decoders
# ---------------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def decode_autoregressive(model: ChunkTransformer, ctx: torch.Tensor, greedy: bool = False,
                          generator: torch.Generator | None = None) -> torch.Tensor:
    """L sequential passes. No key-value cache: every pass runs the full sequence (the count of passes is what we compare)."""
    batch, length = ctx.shape[0], model.length
    ids = torch.full((batch, length), model.special, dtype=torch.long, device=ctx.device)  # ids[:, 0] is [BOS]
    out = torch.zeros((batch, length), dtype=torch.long, device=ctx.device)
    for i in range(length):
        logits = model(ctx, ids)[:, i, :]
        nxt = logits.argmax(dim=-1) if greedy else torch.multinomial(F.softmax(logits, dim=-1), 1, generator=generator)[:, 0]
        out[:, i] = nxt
        if i + 1 < length:
            ids[:, i + 1] = nxt
    return out


@torch.no_grad()
def decode_masked(model: ChunkTransformer, ctx: torch.Tensor, rounds: int, order: str = "confidence", greedy: bool = False,
                  temperature: float = 1.0, generator: torch.Generator | None = None) -> torch.Tensor:
    """`rounds` parallel passes from an all-[MASK] chunk (arXiv 2508.20072 Sec. 3.4 and 3.5, without re-masking).

    Round t of T: predict every masked position, draw one candidate token for each, then keep the surest candidates so
    that L * cos(pi / 2 * t / T) positions stay masked. A kept token never changes. The last round keeps everything.
    order: "confidence" ranks by the highest class probability (the paper's Max Confidence); "random" ranks by chance.
    greedy: candidates are the argmax (rounds = 1 with greedy = True is one-shot parallel decoding, as in OpenVLA-OFT).
    temperature: candidates are sampled at temperature * (masked ratio before the round); it decays as in the paper.
    Each round fixes at least one new token, so rounds = L fixes one token per pass.
    """
    batch, length = ctx.shape[0], model.length
    ids = torch.full((batch, length), model.special, dtype=torch.long, device=ctx.device)
    masked = torch.ones((batch, length), dtype=torch.bool, device=ctx.device)
    for t in range(1, rounds + 1):
        probs = F.softmax(model(ctx, ids), dim=-1)
        if greedy:
            cand = probs.argmax(dim=-1)
        else:
            temp = max(temperature * cosine_mask_ratio((t - 1) / rounds), 0.05)
            sharp = F.softmax(torch.log(probs.clamp_min(1e-20)) / temp, dim=-1)
            cand = torch.multinomial(sharp.reshape(-1, model.vocab), 1, generator=generator).reshape(batch, length)
        if order == "confidence":
            score = probs.max(dim=-1).values
        elif order == "random":
            score = torch.rand(batch, length, device=ctx.device, generator=generator)
        else:
            raise ValueError(f"unknown order {order!r}")
        score = score.masked_fill(~masked, float("inf"))  # tokens that are already fixed stay
        still = masked.sum(dim=1)  # per row; equal for all rows
        target = 0 if t == rounds else int(math.floor(length * cosine_mask_ratio(t / rounds)))
        n_keep_masked = min(target, int(still[0].item()) - 1)  # fix at least one new token
        n_fix = int(still[0].item()) - max(n_keep_masked, 0)
        # Among masked positions, fix the n_fix best scores.
        masked_score = score.masked_fill(~masked, float("-inf"))
        fix_idx = masked_score.topk(n_fix, dim=1).indices
        fix = torch.zeros_like(masked)
        fix.scatter_(1, fix_idx, True)
        ids = torch.where(fix, cand, ids)
        masked = masked & ~fix
    return ids


@torch.no_grad()
def measure(model: ChunkTransformer, task: TwoWayReach, goal: np.ndarray, decoder, repeats: int = 3, **kwargs) -> dict:
    """Run one decoder on the contexts `goal`. Returns forward passes per chunk, validity, error and latency."""
    device = next(model.parameters()).device
    ctx = torch.from_numpy(goal).to(device)
    gen = torch.Generator(device=device).manual_seed(1234)
    model.forward_passes = 0
    tokens = decoder(model, ctx, generator=gen, **kwargs)
    passes = model.forward_passes
    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        decoder(model, ctx, generator=gen, **kwargs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    off = task.off_manifold(goal, tokens.cpu().numpy())
    return {
        "forward_passes": passes,
        "valid_rate": float(off["valid"].mean()),
        "rms_error_bins": float(off["rms_bins"].mean()),
        "max_error_bins_median": float(np.median(off["max_bins"])),
        "share_left": float((off["c"] < 0).mean()),  # both sides should appear: about 0.5
        "batch_seconds": float(np.median(times)),
        "batch": int(len(goal)),
    }
