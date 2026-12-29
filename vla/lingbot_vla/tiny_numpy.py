"""TinyLingBot inference in NumPy: the prefix pass one time, then Euler steps of the suffix with the stored keys.

The same computation as tiny_lingbot.TinyLingBot.sample (PyTorch), with the weights of results/tiny_lingbot_base.npz.
The marimo notebook explore.py runs this file, because its environment has no PyTorch. A test checks that both give
the same chunk. Needs NumPy and SciPy (erf for GELU).
"""

from __future__ import annotations

import pathlib

import numpy as np
from scipy.special import erf

from vla.lingbot_vla import mechanisms as mech
from vla.lingbot_vla import toy_task as T

WEIGHTS = pathlib.Path(__file__).resolve().parent / "results" / "tiny_lingbot_base.npz"
# The defaults of tiny_lingbot.TinyConfig (a test checks that they are the same).
CONFIG = {"image": T.IMAGE, "patch": 2, "merge": 2, "channels": 3, "views": 3, "text": T.MAX_PROMPT,
          "horizon": T.HORIZON, "max_dim": T.MAX_DIM, "heads": 4, "kv_heads": 2, "head_dim": 8, "depth_queries": 0}


def linear(w: dict, name: str, x: np.ndarray) -> np.ndarray:
    y = x @ w[f"{name}.weight"].T
    return y + w[f"{name}.bias"] if f"{name}.bias" in w else y


def silu(x):
    return x / (1.0 + np.exp(-x))


def gelu(x):
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def norm(w: dict, name: str, x: np.ndarray, cond: np.ndarray | None) -> np.ndarray:
    """RMSNorm, or AdaRMSNorm when the weights hold gamma and beta (M:1043-1076)."""
    out = mech.rms_norm(x, w[f"{name}.weight"])
    if f"{name}.gamma.weight" in w:
        gamma = linear(w, f"{name}.gamma", cond)[:, None]
        beta = linear(w, f"{name}.beta", cond)[:, None]
        out = (1.0 + gamma) * out + beta
    return out


class TinyNumpy:
    def __init__(self, path: str | pathlib.Path = WEIGHTS):
        with np.load(path) as data:
            self.w = {k: data[k].astype(np.float64) for k in data.files}
        self.c = dict(CONFIG)
        self.layers = 1 + max(int(k.split(".")[1]) for k in self.w if k.startswith("layers."))
        self.ada = "layers.0.experts.1.input_norm.gamma.weight" in self.w
        self.stats = T.Stats(self.w["stats.q01"], self.w["stats.q99"])
        self.width_vlm = self.w["word_embed.weight"].shape[1]
        self.width_expert = self.w["state_proj.weight"].shape[0]
        p = self.c["image"] // self.c["patch"]
        self.tokens_per_view = (p // self.c["merge"]) ** 2

    # -- tokens

    def image_tokens(self, images: np.ndarray) -> np.ndarray:
        c, w = self.c, self.w
        b, v = images.shape[:2]
        p, m, k = c["image"] // c["patch"], c["merge"], c["patch"]
        x = images.reshape(b * v, c["channels"], p, k, p, k).transpose(0, 2, 4, 1, 3, 5).reshape(b * v, p, p, -1)
        x = linear(w, "patch_embed", x) + w["patch_pos"].reshape(p, p, -1)
        x = x.reshape(b * v, p // m, m, p // m, m, -1).transpose(0, 1, 3, 2, 4, 5).reshape(b * v, (p // m) ** 2, -1)
        x = linear(w, "merger.2", gelu(linear(w, "merger.0", x)))
        return x.reshape(b, v * self.tokens_per_view, -1)

    def embed_prefix(self, batch: dict):
        img_masks = np.asarray(batch["img_masks"], bool)
        emb = np.concatenate([self.image_tokens(np.asarray(batch["images"], np.float64)),
                              self.w["word_embed.weight"][batch["lang_tokens"]]], axis=1)
        pad = np.concatenate([np.repeat(img_masks, self.tokens_per_view, axis=1),
                              np.asarray(batch["lang_masks"], bool)], axis=1)
        return emb, pad

    def embed_suffix(self, state: np.ndarray, x_t: np.ndarray, time: float):
        b = x_t.shape[0]
        temb = mech.sinusoidal_time(np.full(b, time), self.width_expert)
        a = linear(self.w, "action_in_proj", x_t)
        a = np.concatenate([a, np.repeat(temb[:, None], a.shape[1], axis=1)], axis=-1)
        a = linear(self.w, "action_time_mlp_out", silu(linear(self.w, "action_time_mlp_in", a)))
        return np.concatenate([linear(self.w, "state_proj", state)[:, None], a], axis=1), temb

    # -- one layer

    def attend(self, i: int, tokens: list, allowed: np.ndarray, pos: np.ndarray, cond=None, cache=None,
               keep_weights: bool = False):
        c, w = self.c, self.w
        present = [e for e, x in enumerate(tokens) if x is not None]
        qs, ks, vs = [], [], []
        for e in present:
            name = f"layers.{i}.experts.{e}"
            h = norm(w, f"{name}.input_norm", tokens[e], cond)
            b, n, _ = h.shape
            qs.append(linear(w, f"{name}.q", h).reshape(b, n, c["heads"], c["head_dim"]))
            ks.append(linear(w, f"{name}.k", h).reshape(b, n, c["kv_heads"], c["head_dim"]))
            vs.append(linear(w, f"{name}.v", h).reshape(b, n, c["kv_heads"], c["head_dim"]))
        q = mech.apply_rope(np.concatenate(qs, 1), pos)
        k = mech.apply_rope(np.concatenate(ks, 1), pos)
        v = np.concatenate(vs, 1)
        if cache is not None:
            k, v = np.concatenate([cache[0], k], 1), np.concatenate([cache[1], v], 1)
        group = c["heads"] // c["kv_heads"]
        kr, vr = np.repeat(k, group, axis=2), np.repeat(v, group, axis=2)
        logits = np.einsum("bqhd,bkhd->bhqk", q, kr) / np.sqrt(c["head_dim"])
        logits = np.where(allowed[:, None], logits, -np.inf)
        top = np.max(logits, axis=-1, keepdims=True)
        top = np.where(np.isfinite(top), top, 0.0)
        weights = np.exp(logits - top)
        weights = weights / np.maximum(weights.sum(-1, keepdims=True), 1e-300)
        mixed = np.einsum("bhqk,bkhd->bqhd", weights, vr).reshape(q.shape[0], q.shape[1], -1)
        out, start = [None, None], 0
        for e in present:
            name = f"layers.{i}.experts.{e}"
            n = tokens[e].shape[1]
            x = tokens[e] + linear(w, f"{name}.o", mixed[:, start:start + n])
            h = norm(w, f"{name}.post_norm", x, cond)
            mlp = linear(w, f"{name}.mlp.down", silu(linear(w, f"{name}.mlp.gate", h)) * linear(w, f"{name}.mlp.up", h))
            out[e] = x + mlp
            start += n
        return out, (k, v), (weights if keep_weights else None)

    # -- inference

    def prefix_pass(self, batch: dict):
        emb, pad = self.embed_prefix(batch)
        allowed = mech.make_att_2d_masks(pad, np.zeros(pad.shape, np.int64))
        pos = mech.positions(pad)
        tokens, cache = [emb, None], []
        for i in range(self.layers):
            tokens, kv, _ = self.attend(i, tokens, allowed, pos)
            cache.append(kv)
        return pad, cache

    def velocity(self, batch: dict, pad: np.ndarray, cache: list, x_t: np.ndarray, time: float,
                 keep_weights: bool = False):
        h = self.c["horizon"]
        suffix, temb = self.embed_suffix(np.asarray(batch["state"], np.float64), x_t, time)
        b, n = pad.shape
        flags = np.repeat(mech.block_flags(0, h)[None], b, 0)
        smask = mech.make_att_2d_masks(np.ones((b, 1 + h), bool), flags)
        allowed = np.concatenate([np.broadcast_to(pad[:, None, :], (b, 1 + h, n)), smask], axis=2)
        pos = pad.sum(1, keepdims=True) + np.arange(1 + h)[None]
        tokens, weights = [None, suffix], []
        for i in range(self.layers):
            tokens, _, wts = self.attend(i, tokens, allowed, pos, temb, cache[i], keep_weights)
            weights.append(wts)
        out = mech.rms_norm(tokens[1], self.w["norm_expert.weight"])[:, -h:]
        v = linear(self.w, "action_out_proj", out)
        return (v, weights) if keep_weights else v

    def sample(self, batch: dict, noise: np.ndarray, steps: int = 10, return_path: bool = False):
        pad, cache = self.prefix_pass(batch)
        return mech.euler_sample(lambda x, t: self.velocity(batch, pad, cache, x, t), noise, steps, return_path)

    # -- the toy task

    def act(self, batch: dict, noise: np.ndarray, steps: int = 10, return_path: bool = False):
        """Robot units in, a chunk in robot units out (and the path in model units)."""
        nb = T.normalized(batch, self.stats)
        out = self.sample(nb, noise, steps, return_path)
        if return_path:
            x, path, times = out
            return self.stats.unnorm(x), path, times
        return self.stats.unnorm(out)

    def prefix_length(self, batch: dict) -> int:
        return 3 * self.tokens_per_view + np.asarray(batch["lang_tokens"]).shape[1]

    def look(self, batch: dict, noise: np.ndarray, time: float = 1.0) -> np.ndarray:
        """Share of attention that the action tokens give to each token, mean over layers, heads and actions.

        Returns [B, prefix + 1 + H]: image tokens of the three views, words, the state token, the action tokens.
        Each row sums to 1.
        """
        nb = T.normalized(batch, self.stats)
        pad, cache = self.prefix_pass(nb)
        _, weights = self.velocity(nb, pad, cache, noise, time, keep_weights=True)
        return np.mean([w[:, :, 1:, :].mean(axis=(1, 2)) for w in weights], axis=0)
