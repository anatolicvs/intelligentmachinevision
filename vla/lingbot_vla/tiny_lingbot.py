"""TinyLingBot: a small model with the structure of LingBot-VLA, in PyTorch, for training on CPU cores.

Each part names the upstream lines it mirrors (M = lingbotvla/models/vla/pi0/modeling_lingbot_vla.py,
third_party/lingbot-vla at commit 4eb34b7):

    image tokens        patches, then 2 x 2 patches merged into one token (Qwen2.5-VL merger)   M:1165-1206
    prefix              [image tokens of 3 views, depth queries, prompt tokens]                  M:1549-1614
    suffix              [state token, H action tokens mixed with the time by an MLP]             M:1616-1664
    two experts         VLM expert and action expert, one attention over all tokens per layer   M:1240-1349
    AdaRMSNorm          the norms of the action expert get a scale and shift from the time       M:1043-1086
    rotary positions    1D RoPE at cumsum(pad) - 1 over the joint sequence                       M:1709, U:177
    attention mask      three blocks; the depth queries read only their own view                M:1662, 1830-1849
    loss                flow matching, L1 (released configs) or squared (paper), joint mask      M:1691-1740, 1425
    depth alignment     learned rows read the view and its queries; smooth L1 to the teacher    M:1851-1902
    sampling            prefix pass one time, then Euler steps of the suffix with the cache      M:1744-1828

The masks, the time features and the positions come from mechanisms.py (NumPy), the same functions that the
tests compare with upstream. What it leaves out: the pretrained Qwen2.5-VL, the vision transformer layers, bfloat16,
FSDP, the LayerNorm of the depth head output. vla/lingbot_vla/README.md lists the sizes next to the real ones.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vla.lingbot_vla import mechanisms as mech
from vla.lingbot_vla import toy_task


@dataclasses.dataclass(frozen=True)
class TinyConfig:
    image: int = toy_task.IMAGE
    patch: int = 2
    merge: int = 2
    channels: int = 3
    views: int = 3
    vocab: int = len(toy_task.VOCAB)
    text: int = toy_task.MAX_PROMPT
    horizon: int = toy_task.HORIZON
    max_dim: int = toy_task.MAX_DIM
    width_vlm: int = 48          # LingBot: 2048 (Qwen2.5-VL-3B)
    width_expert: int = 32       # LingBot: 768
    layers: int = 3              # LingBot: 36 in both experts
    heads: int = 4               # LingBot: 16
    kv_heads: int = 2            # LingBot: 2 (grouped-query attention)
    head_dim: int = 8            # LingBot: 128, the same in both experts
    mlp_vlm: int = 96            # LingBot: 11008
    mlp_expert: int = 64         # LingBot: 2752
    patch_width: int = 24
    ada_norm: bool = True        # adanorm_time of lingbotvla_cli.yaml
    depth_queries: int = 0       # queries for each view; LingBot-VLA-4B-Depth: 8. 0 is the model without depth.
    depth_grid: int = 6          # teacher tokens for each view: 6 x 6 = 36; LingBot: 16 x 16 = 256

    @property
    def patches_per_side(self) -> int:
        return self.image // self.patch

    @property
    def tokens_per_view(self) -> int:
        return (self.patches_per_side // self.merge) ** 2

    @property
    def prefix(self) -> int:
        return self.views * self.tokens_per_view + self.views * self.depth_queries + self.text

    @property
    def depth_rows(self) -> int:
        return self.depth_grid**2


# ------------------------------------------------------------------------------------------------ pieces

class RMSNorm(nn.Module):
    """Qwen2RMSNorm: weight * x / rms(x), weight starts at 1 (M:227-243)."""

    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x, cond=None):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class AdaRMSNorm(nn.Module):
    """(1 + gamma(cond)) * weight * rms(x) + beta(cond); gamma and beta start at zero (M:1043-1076)."""

    def __init__(self, width: int, cond_width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.gamma = nn.Linear(cond_width, width)
        self.beta = nn.Linear(cond_width, width)
        for layer in (self.gamma, self.beta):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, cond):
        normed = self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        return (1 + self.gamma(cond)[:, None]) * normed + self.beta(cond)[:, None]


class GatedMLP(nn.Module):
    """Qwen2MLP: down(silu(gate(x)) * up(x)) (M:64-77)."""

    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


def rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """mechanisms.apply_rope in torch, so that gradients pass. x [B, L, H, D], pos [B, L] (U:177-206)."""
    half = x.shape[-1] // 2
    timescale = 10_000.0 ** ((2.0 / x.shape[-1]) * torch.arange(half, dtype=x.dtype))
    radians = pos.to(x.dtype)[..., None] / timescale
    sin, cos = torch.sin(radians)[..., None, :], torch.cos(radians)[..., None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Expert(nn.Module):
    """The weights of one expert in one layer: norms, q k v (with bias), o, MLP."""

    def __init__(self, width: int, mlp: int, c: TinyConfig, ada: bool):
        super().__init__()
        norm = (lambda: AdaRMSNorm(width, c.width_expert)) if ada else (lambda: RMSNorm(width))
        self.input_norm, self.post_norm = norm(), norm()
        self.q = nn.Linear(width, c.heads * c.head_dim)
        self.k = nn.Linear(width, c.kv_heads * c.head_dim)
        self.v = nn.Linear(width, c.kv_heads * c.head_dim)
        self.o = nn.Linear(c.heads * c.head_dim, width, bias=False)
        self.mlp = GatedMLP(width, mlp)


class JointLayer(nn.Module):
    """One layer: each expert makes its q, k, v; one attention over all tokens; each expert its o and MLP.

    The loop of QwenvlWithExpertModel.forward (M:1276-1332). Index 0 VLM expert, index 1 action expert.
    """

    def __init__(self, c: TinyConfig):
        super().__init__()
        self.c = c
        self.experts = nn.ModuleList([Expert(c.width_vlm, c.mlp_vlm, c, False),
                                      Expert(c.width_expert, c.mlp_expert, c, c.ada_norm)])

    def forward(self, tokens, mask, pos, cond=None, cache=None):
        c = self.c
        present = [i for i, x in enumerate(tokens) if x is not None]
        qs, ks, vs = [], [], []
        for i in present:
            e = self.experts[i]
            h = e.input_norm(tokens[i], cond)
            b, n, _ = h.shape
            qs.append(e.q(h).view(b, n, c.heads, c.head_dim))
            ks.append(e.k(h).view(b, n, c.kv_heads, c.head_dim))
            vs.append(e.v(h).view(b, n, c.kv_heads, c.head_dim))
        q, k, v = rope(torch.cat(qs, 1), pos), rope(torch.cat(ks, 1), pos), torch.cat(vs, 1)
        if cache is not None:  # handle_kv_cache (M:1212-1238): the stored prefix comes first
            k, v = torch.cat([cache[0], k], 1), torch.cat([cache[1], v], 1)
        group = c.heads // c.kv_heads
        kr, vr = k.repeat_interleave(group, dim=2), v.repeat_interleave(group, dim=2)
        logits = torch.einsum("bqhd,bkhd->bhqk", q, kr) / math.sqrt(c.head_dim)
        logits = logits.masked_fill(~mask[:, None], float("-inf"))
        weights = torch.nan_to_num(torch.softmax(logits, dim=-1))
        mixed = torch.einsum("bhqk,bkhd->bqhd", weights, vr).flatten(2)
        out, start = [None, None], 0
        for i in present:
            e, n = self.experts[i], tokens[i].shape[1]
            x = tokens[i] + e.o(mixed[:, start:start + n])
            out[i] = x + e.mlp(e.post_norm(x, cond))
            start += n
        return out, (k, v)


# ------------------------------------------------------------------------------------------------ the model

class TinyLingBot(nn.Module):
    def __init__(self, c: TinyConfig = TinyConfig()):
        super().__init__()
        self.c = c
        p = c.patches_per_side
        self.patch_embed = nn.Linear(c.channels * c.patch * c.patch, c.patch_width)
        self.patch_pos = nn.Parameter(torch.randn(p * p, c.patch_width) * 0.02)
        self.merger = nn.Sequential(nn.Linear(c.merge * c.merge * c.patch_width, 2 * c.width_vlm), nn.GELU(),
                                    nn.Linear(2 * c.width_vlm, c.width_vlm))
        self.word_embed = nn.Embedding(c.vocab, c.width_vlm)
        self.layers = nn.ModuleList([JointLayer(c) for _ in range(c.layers)])
        self.norm_vlm = RMSNorm(c.width_vlm)
        self.norm_expert = RMSNorm(c.width_expert)        # final_norm_adanorm is false in the released config
        self.state_proj = nn.Linear(c.max_dim, c.width_expert)
        self.action_in_proj = nn.Linear(c.max_dim, c.width_expert)
        self.action_time_mlp_in = nn.Linear(2 * c.width_expert, c.width_expert)
        self.action_time_mlp_out = nn.Linear(c.width_expert, c.width_expert)
        self.action_out_proj = nn.Linear(c.width_expert, c.max_dim)
        if c.depth_queries:
            self.depth_align_embs = nn.Parameter(torch.randn(c.depth_rows, c.width_vlm) * 0.02)
            w = c.width_expert
            self.depth_in_rows = nn.Linear(c.width_vlm, w)
            self.depth_in_feats = nn.Linear(c.width_vlm, w)
            self.depth_attn = nn.MultiheadAttention(w, 2, batch_first=True)
            self.depth_ff = nn.Sequential(nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w))
            self.depth_out = nn.Linear(w, 1)

    # -- tokens

    def image_tokens(self, images: torch.Tensor) -> torch.Tensor:
        """[B, V, C, S, S] -> [B, V * tokens_per_view, width_vlm]: patches, then 2 x 2 merged (M:1165-1206)."""
        c = self.c
        b, v = images.shape[:2]
        p, m = c.patches_per_side, c.merge
        x = images.reshape(b * v, c.channels, p, c.patch, p, c.patch).permute(0, 2, 4, 1, 3, 5)
        x = self.patch_embed(x.reshape(b * v, p, p, -1)) + self.patch_pos.view(p, p, -1)
        x = x.reshape(b * v, p // m, m, p // m, m, -1).permute(0, 1, 3, 2, 4, 5).reshape(b * v, (p // m) ** 2, -1)
        return self.merger(x).reshape(b, v * c.tokens_per_view, c.width_vlm)

    def queries(self) -> torch.Tensor:
        """The queries of one view: mean over groups of rows of depth_align_embs (M:1579-1583)."""
        c = self.c
        return self.depth_align_embs.view(c.depth_queries, -1, c.width_vlm).mean(1)

    def embed_prefix(self, batch: dict):
        """[images, queries of view 1..3, prompt] with their pad mask (M:1549-1614)."""
        c = self.c
        img = self.image_tokens(batch["images"])
        img_masks = batch["img_masks"]
        b = img.shape[0]
        parts = [img]
        pads = [img_masks.repeat_interleave(c.tokens_per_view, dim=1)]
        if c.depth_queries:
            parts.append(self.queries().repeat(c.views, 1)[None].expand(b, -1, -1))
            pads.append(img_masks.repeat_interleave(c.depth_queries, dim=1))
        parts.append(self.word_embed(batch["lang_tokens"]))
        pads.append(batch["lang_masks"])
        return torch.cat(parts, 1), torch.cat(pads, 1)

    def embed_suffix(self, state: torch.Tensor, x_t: torch.Tensor, time: torch.Tensor):
        """[state, actions mixed with the time] and the time features for AdaRMSNorm (M:1616-1664)."""
        c = self.c
        temb = torch.as_tensor(mech.sinusoidal_time(time.detach().cpu().numpy(), c.width_expert), dtype=x_t.dtype)
        a = self.action_in_proj(x_t)
        a = torch.cat([a, temb[:, None].expand(-1, c.horizon, -1)], dim=-1)
        a = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(a)))
        return torch.cat([self.state_proj(state)[:, None], a], 1), temb

    def mask(self, prefix_pad: np.ndarray, img_masks: np.ndarray, with_suffix: bool) -> np.ndarray:
        """The three blocks, then the rules of the depth queries."""
        c = self.c
        b, n = prefix_pad.shape
        if with_suffix:
            pad = np.concatenate([prefix_pad, np.ones((b, 1 + c.horizon), bool)], 1)
            att = np.broadcast_to(mech.block_flags(n, c.horizon), pad.shape)
        else:
            pad, att = prefix_pad, np.zeros_like(prefix_pad, dtype=np.int64)
        allowed = mech.make_att_2d_masks(pad, att)
        if c.depth_queries:
            allowed = mech.depth_query_mask(allowed, c.tokens_per_view, c.depth_queries, n, img_masks, c.views)
        return allowed

    # -- the three ways through the layers

    def joint(self, batch: dict, x_t: torch.Tensor, time: torch.Tensor):
        """All tokens in one pass (training, M:1666-1742). Returns the velocity and the prefix outputs."""
        prefix, ppad = self.embed_prefix(batch)
        suffix, temb = self.embed_suffix(batch["state"], x_t, time)
        allowed = self.mask(ppad.numpy(), batch["img_masks"].numpy(), True)
        pad = torch.cat([ppad, torch.ones(suffix.shape[:2], dtype=torch.bool)], 1)
        pos = torch.as_tensor(mech.positions(pad.numpy()))
        tokens = [prefix, suffix]
        for layer in self.layers:
            tokens, _ = layer(tokens, torch.as_tensor(allowed), pos, temb)
        v = self.action_out_proj(self.norm_expert(tokens[1])[:, -self.c.horizon:])
        return v, self.norm_vlm(tokens[0])

    def prefix_pass(self, batch: dict):
        prefix, ppad = self.embed_prefix(batch)
        allowed = torch.as_tensor(self.mask(ppad.numpy(), batch["img_masks"].numpy(), False))
        pos = torch.as_tensor(mech.positions(ppad.numpy()))
        tokens, cache = [prefix, None], []
        for layer in self.layers:
            tokens, kv = layer(tokens, allowed, pos)
            cache.append(kv)
        return ppad, cache

    def suffix_step(self, batch: dict, ppad: torch.Tensor, cache: list, x_t: torch.Tensor, time: torch.Tensor):
        """predict_velocity (M:1796-1828): the suffix reads all real prefix tokens through the cache."""
        c = self.c
        suffix, temb = self.embed_suffix(batch["state"], x_t, time)
        b, n = ppad.shape
        flags = mech.block_flags(0, c.horizon)[None].repeat(b, 0)
        smask = mech.make_att_2d_masks(np.ones((b, 1 + c.horizon), bool), flags)
        allowed = np.concatenate([np.broadcast_to(ppad.numpy()[:, None, :], (b, 1 + c.horizon, n)), smask], 2)
        pos = torch.as_tensor(ppad.sum(1, keepdim=True).numpy() + np.arange(1 + c.horizon)[None])
        tokens = [None, suffix]
        for layer, kv in zip(self.layers, cache):
            tokens, _ = layer(tokens, torch.as_tensor(allowed), pos, temb, cache=kv)
        return self.action_out_proj(self.norm_expert(tokens[1])[:, -c.horizon:])

    # -- losses and sampling

    def depth_predictions(self, vlm_out: torch.Tensor, img_masks: torch.Tensor) -> torch.Tensor:
        """Each view: the learned rows read [image tokens, queries] of the view (M:1851-1874). [B, V, rows, 1]."""
        c = self.c
        t, q = c.tokens_per_view, c.depth_queries
        q0 = c.views * t
        preds = []
        rows = self.depth_in_rows(self.depth_align_embs)[None]
        for v in range(c.views):
            feats = torch.cat([vlm_out[:, v * t:(v + 1) * t], vlm_out[:, q0 + v * q:q0 + (v + 1) * q]], 1)
            feats = self.depth_in_feats(feats)
            r = rows.expand(feats.shape[0], -1, -1)
            r = r + self.depth_attn(r, feats, feats, need_weights=False)[0]
            r = r + self.depth_ff(r)
            preds.append(self.depth_out(r))
        return torch.stack(preds, 1)

    def loss(self, batch: dict, noise: torch.Tensor, time: torch.Tensor, kind: str = "L1_fm",
             depth_weight: float = 0.0) -> dict:
        actions = batch["actions"]
        t = time[:, None, None]
        x_t = t * noise + (1 - t) * actions                 # M:1691
        target = noise - actions                            # M:1692
        v, vlm_out = self.joint(batch, x_t, time)
        diff = v - target
        per = diff.abs() if kind == "L1_fm" else diff.pow(2)
        keep = batch["joint_mask"][:, None, :].expand_as(per)   # M:1425-1428
        out = {"flow": per[keep].mean()}
        out["total"] = out["flow"]
        if self.c.depth_queries and depth_weight:
            pred = self.depth_predictions(vlm_out, batch["img_masks"])
            present = batch["img_masks"]
            out["depth"] = F.smooth_l1_loss(pred[present], batch["depth"][present])   # M:1896-1898
            out["total"] = out["total"] + depth_weight * out["depth"]
        return out

    @torch.no_grad()
    def sample(self, batch: dict, noise: torch.Tensor, steps: int = 10, use_cache: bool = True,
               return_path: bool = False):
        """Euler steps from time 1 to 0 (M:1744-1794)."""
        b = noise.shape[0]
        if use_cache:
            ppad, cache = self.prefix_pass(batch)

        def velocity(x, t):
            x = torch.as_tensor(x, dtype=torch.float32)
            time = torch.full((b,), float(t))
            if use_cache:
                return self.suffix_step(batch, ppad, cache, x, time).double().numpy()
            return self.joint(batch, x, time)[0].double().numpy()
        return mech.euler_sample(velocity, noise.double().numpy(), steps, return_path)


def to_torch(batch: dict) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.as_tensor(v.astype(np.float32) if v.dtype.kind == "f" else v)
    return out


def count_parameters(model: TinyLingBot) -> dict:
    groups = {"vision and words": 0, "VLM expert": 0, "action expert": 0, "action expert AdaRMSNorm": 0,
              "projections": 0, "depth head": 0}
    for name, p in model.named_parameters():
        if name.startswith("layers."):
            expert = name.split(".")[3]
            key = "VLM expert" if expert == "0" else (
                "action expert AdaRMSNorm" if (".gamma." in name or ".beta." in name) else "action expert")
        elif name.startswith(("patch_", "merger", "word_embed", "norm_vlm")):
            key = "vision and words"
        elif name.startswith("depth"):
            key = "depth head"
        else:
            key = "projections"
        groups[key] += p.numel()
    groups["total"] = sum(groups.values())
    return groups


def export_weights(model: TinyLingBot) -> dict:
    """Float32 NumPy arrays for tiny_numpy.py and the notebook."""
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
