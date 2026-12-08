"""A small model with the structure of pi0, in PyTorch. It trains on one CPU core in about 8 minutes.

It keeps the parts that make pi0 what it is, and each part names the openpi lines it mirrors
(paths relative to third_party/openpi/src/openpi, commit 215abfb):

    prefix tokens      image patches and prompt tokens                      models/pi0.py:106-137
    suffix tokens      one state token, then one token for each noisy
                       action, mixed with the time                          models/pi0.py:140-186
    two experts        two weight sets, one attention over all tokens       models/gemma.py:158-249
    attention mask     blocks from a cumulative sum                         models/pi0.py:19-44
    loss               flow matching, time 1 is noise, time 0 is the action models/pi0.py:189-214
    sampling           prefix pass one time, then Euler steps of the suffix models/pi0.py:217-279

What it leaves out: the pretrained image encoder and language model, rotary positions, the bfloat16
numbers, LoRA, and the pi0.5 form of the suffix. The README lists these.
"""

from __future__ import annotations

import dataclasses
import math

import torch
from torch import nn

from fundamentals.flow_matching import paths as fm_paths


# ----------------------------------------------------------------------------------------- pure functions


def make_attention_mask(input_mask: torch.Tensor, ar_mask: torch.Tensor) -> torch.Tensor:
    """allowed[b, i, j] is True when token i can read token j. Mirror of `make_attn_mask` (pi0.py:19-44).

    input_mask [B, N] bool: False for padding. ar_mask [N] or [B, N] bool: True starts a new block.
    A token reads its own block and all blocks before it, and only real tokens.
    """
    ar_mask = torch.broadcast_to(ar_mask.to(torch.int64), input_mask.shape)
    block = torch.cumsum(ar_mask, dim=1)
    allowed = block[:, None, :] <= block[:, :, None]
    valid = input_mask[:, None, :] & input_mask[:, :, None]
    return allowed & valid


def time_embedding(t: torch.Tensor, width: int, min_period: float = 4e-3, max_period: float = 4.0) -> torch.Tensor:
    """Sine and cosine features of the time. Mirror of `posemb_sincos` (pi0.py:48-63), called at pi0.py:161."""
    if width % 2:
        raise ValueError("width must be even")
    fraction = torch.linspace(0.0, 1.0, width // 2, dtype=torch.float64, device=t.device)
    period = min_period * (max_period / min_period) ** fraction
    angle = t.to(torch.float64)[:, None] / period[None, :] * 2 * math.pi
    return torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1).to(t.dtype)


def noisy_actions(noise: torch.Tensor, actions: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """x_t = t * noise + (1 - t) * actions (pi0.py:199). t has one value for each sample."""
    t = t[:, None, None]
    return t * noise + (1 - t) * actions


def flow_target(noise: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """u = noise - actions (pi0.py:200): the direction from the action to the noise."""
    return noise - actions


def flow_loss(velocity: torch.Tensor, noise: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Mean squared error over the action dimensions, one value for each step of the chunk (pi0.py:214)."""
    return torch.mean((velocity - flow_target(noise, actions)) ** 2, dim=-1)


def sample_time(count: int, rng) -> torch.Tensor:
    """Training times as in pi0.py:197: Beta(1.5, 1) * 0.999 + 0.001. Noisy times come more often.

    The draw is the one of the flow matching lesson, turned to the time direction of openpi.
    """
    return torch.as_tensor(fm_paths.to_openpi_time(fm_paths.sample_pi0_time(count, rng)), dtype=torch.float32)


def euler_sample(velocity_fn, noise: torch.Tensor, num_steps: int = 10, return_path: bool = False):
    """From noise (time 1) to an action chunk (time 0) with `num_steps` Euler steps (pi0.py:226-228 and 271-278).

    velocity_fn(x, t) gives the velocity for the chunk x [B, H, D] at the time t (a float).
    """
    dt = -1.0 / num_steps
    x, t = noise, 1.0
    path = [x]
    while t >= -dt / 2:  # the same stop rule as pi0.py:276: robust to rounding
        x = x + dt * velocity_fn(x, t)
        t = t + dt
        path.append(x)
    return (x, torch.stack(path)) if return_path else x


# ----------------------------------------------------------------------------------------- the network


@dataclasses.dataclass(frozen=True)
class TinyPiConfig:
    image_size: int = 16
    patch: int = 4
    channels: int = 3
    vocab: int = 16
    max_prompt: int = 5
    state_dim: int = 2
    action_dim: int = 2
    horizon: int = 8
    width_vlm: int = 64      # pi0: 2048 (gemma_2b)
    width_action: int = 32   # pi0: 1024 (gemma_300m)
    depth: int = 3           # pi0: 18
    heads: int = 4           # pi0: 8
    head_dim: int = 16       # pi0: 256. Both experts use the same heads, so one attention can join them.

    @property
    def image_tokens(self) -> int:
        return (self.image_size // self.patch) ** 2

    @property
    def prefix_tokens(self) -> int:
        return self.image_tokens + self.max_prompt

    @property
    def suffix_tokens(self) -> int:
        return 1 + self.horizon


class RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + self.scale)


class JointBlock(nn.Module):
    """One transformer layer with two weight sets and one attention. Mirror of gemma.py:158-249 and 284-333.

    Index 0 is the VLM expert (prefix tokens), index 1 is the action expert (suffix tokens).
    Each expert has its own norms, projections and MLP. The keys and values of both experts go
    into one attention, so an action token can read the image and the prompt.
    """

    def __init__(self, widths: tuple[int, int], heads: int, head_dim: int):
        super().__init__()
        inner = heads * head_dim
        self.heads, self.head_dim = heads, head_dim
        self.norm_attention = nn.ModuleList([RMSNorm(w) for w in widths])
        self.q = nn.ModuleList([nn.Linear(w, inner, bias=False) for w in widths])
        self.k = nn.ModuleList([nn.Linear(w, inner, bias=False) for w in widths])
        self.v = nn.ModuleList([nn.Linear(w, inner, bias=False) for w in widths])
        self.out = nn.ModuleList([nn.Linear(inner, w, bias=False) for w in widths])
        self.norm_mlp = nn.ModuleList([RMSNorm(w) for w in widths])
        self.mlp = nn.ModuleList([nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(), nn.Linear(4 * w, w)) for w in widths])

    def _split(self, x):
        return x.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)  # [B, heads, N, head_dim]

    def forward(self, tokens, mask, cache=None):
        """tokens: [prefix or None, suffix or None]. mask [B, queries, keys]. cache: keys and values of the prefix.

        Returns the new tokens and the keys and values of all tokens that the attention saw.
        """
        present = [i for i, x in enumerate(tokens) if x is not None]
        normed = {i: self.norm_attention[i](tokens[i]) for i in present}
        q = torch.cat([self.q[i](normed[i]) for i in present], dim=1)
        k = torch.cat([self.k[i](normed[i]) for i in present], dim=1)
        v = torch.cat([self.v[i](normed[i]) for i in present], dim=1)
        if cache is not None:  # gemma.py:211-214: the stored prefix comes first
            k = torch.cat([cache[0], k], dim=1)
            v = torch.cat([cache[1], v], dim=1)
        logits = self._split(q) @ self._split(k).transpose(-1, -2) / math.sqrt(self.head_dim)
        logits = logits.masked_fill(~mask[:, None], float("-inf"))
        weights = torch.softmax(logits, dim=-1)
        weights = torch.nan_to_num(weights)  # a padded query reads nothing: its row is all -inf
        mixed = (weights @ self._split(v)).transpose(1, 2).flatten(-2)
        out, start = [None, None], 0
        for i in present:
            n = tokens[i].shape[1]
            x = tokens[i] + self.out[i](mixed[:, start:start + n])
            out[i] = x + self.mlp[i](self.norm_mlp[i](x))
            start += n
        return out, (k, v)


class TinyPi(nn.Module):
    def __init__(self, config: TinyPiConfig = TinyPiConfig()):
        super().__init__()
        c = self.config = config
        self.patch_embed = nn.Linear(c.channels * c.patch * c.patch, c.width_vlm)  # the place of SigLIP
        self.word_embed = nn.Embedding(c.vocab, c.width_vlm)                       # the place of the Gemma embedder
        self.prefix_position = nn.Parameter(torch.zeros(c.prefix_tokens, c.width_vlm))
        self.state_proj = nn.Linear(c.state_dim, c.width_action)                   # pi0.py:97, used at 153
        self.action_in_proj = nn.Linear(c.action_dim, c.width_action)              # pi0.py:92, used at 159
        self.action_time_mlp = nn.Sequential(                                      # pi0.py:98-99, used at 172-176
            nn.Linear(2 * c.width_action, c.width_action), nn.SiLU(), nn.Linear(c.width_action, c.width_action))
        self.suffix_position = nn.Parameter(torch.zeros(c.suffix_tokens, c.width_action))
        self.blocks = nn.ModuleList(
            [JointBlock((c.width_vlm, c.width_action), c.heads, c.head_dim) for _ in range(c.depth)])
        self.final_norm = RMSNorm(c.width_action)
        self.action_out_proj = nn.Linear(c.width_action, c.action_dim)             # pi0.py:100, used at 212 and 269
        nn.init.normal_(self.prefix_position, std=0.02)
        nn.init.normal_(self.suffix_position, std=0.02)

    # -- tokens

    def embed_prefix(self, image: torch.Tensor, prompt: torch.Tensor, prompt_mask: torch.Tensor):
        """Image [B, C, S, S] and prompt ids [B, L] -> tokens [B, P, width_vlm], mask [B, P], ar_mask [P]."""
        c = self.config
        patches = image.unfold(2, c.patch, c.patch).unfold(3, c.patch, c.patch)      # [B, C, n, n, p, p]
        patches = patches.permute(0, 2, 3, 1, 4, 5).flatten(3).flatten(1, 2)         # [B, n * n, C * p * p]
        tokens = torch.cat([self.patch_embed(patches), self.word_embed(prompt)], dim=1) + self.prefix_position
        image_mask = torch.ones(image.shape[0], c.image_tokens, dtype=torch.bool, device=image.device)
        mask = torch.cat([image_mask, prompt_mask], dim=1)
        ar_mask = torch.zeros(c.prefix_tokens, dtype=torch.bool, device=image.device)  # one block: full attention
        return tokens, mask, ar_mask

    def embed_suffix(self, state: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor):
        """State [B, S], noisy actions [B, H, D] and time [B] -> tokens [B, 1 + H, width_action]."""
        c = self.config
        state_token = self.state_proj(state)[:, None]
        time_tokens = time_embedding(t, c.width_action)[:, None].expand(-1, c.horizon, -1)
        action_tokens = self.action_time_mlp(torch.cat([self.action_in_proj(x_t), time_tokens], dim=-1))
        tokens = torch.cat([state_token, action_tokens], dim=1) + self.suffix_position
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        # pi0.py:157 and 182: the state starts a block, the first action starts the next block.
        ar_mask = torch.tensor([True, True] + [False] * (c.horizon - 1), device=tokens.device)
        return tokens, mask, ar_mask

    # -- the three ways through the layers

    def joint_velocity(self, obs: dict, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """All tokens in one pass. Training uses this (pi0.py:203-212)."""
        prefix, prefix_mask, prefix_ar = self.embed_prefix(obs["image"], obs["prompt"], obs["prompt_mask"])
        suffix, suffix_mask, suffix_ar = self.embed_suffix(obs["state"], x_t, t)
        mask = make_attention_mask(torch.cat([prefix_mask, suffix_mask], dim=1), torch.cat([prefix_ar, suffix_ar]))
        tokens = [prefix, suffix]
        for block in self.blocks:
            tokens, _ = block(tokens, mask)
        return self.action_out_proj(self.final_norm(tokens[1])[:, -self.config.horizon:])

    def prefix_pass(self, obs: dict):
        """The image and the prompt alone. Returns their mask and the keys and values of each layer (pi0.py:233-237)."""
        prefix, prefix_mask, prefix_ar = self.embed_prefix(obs["image"], obs["prompt"], obs["prompt_mask"])
        mask = make_attention_mask(prefix_mask, prefix_ar)
        tokens, cache = [prefix, None], []
        for block in self.blocks:
            tokens, keys_values = block(tokens, mask)
            cache.append(keys_values)
        return prefix_mask, cache

    def suffix_step(self, obs: dict, prefix_mask: torch.Tensor, cache: list, x_t: torch.Tensor, t: torch.Tensor):
        """Only the state and action tokens. They read the stored prefix (pi0.py:239-271)."""
        suffix, suffix_mask, suffix_ar = self.embed_suffix(obs["state"], x_t, t)
        suffix_attention = make_attention_mask(suffix_mask, suffix_ar)                       # pi0.py:246
        prefix_attention = prefix_mask[:, None, :].expand(-1, suffix.shape[1], -1)           # pi0.py:249
        mask = torch.cat([prefix_attention, suffix_attention], dim=-1)                       # pi0.py:252
        tokens = [None, suffix]
        for block, keys_values in zip(self.blocks, cache):
            tokens, _ = block(tokens, mask, cache=keys_values)
        return self.action_out_proj(self.final_norm(tokens[1])[:, -self.config.horizon:])

    # -- loss and sampling

    def compute_loss(self, obs: dict, actions: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Flow-matching loss [B, H] for given noise and times (pi0.py:189-214)."""
        velocity = self.joint_velocity(obs, noisy_actions(noise, actions, t), t)
        return flow_loss(velocity, noise, actions)

    @torch.no_grad()
    def sample_actions(self, obs: dict, noise: torch.Tensor, num_steps: int = 10, use_cache: bool = True,
                       return_path: bool = False):
        """An action chunk [B, H, D] from noise. With the cache the prefix runs one time (pi0.py:217-279)."""
        batch = noise.shape[0]
        if use_cache:
            prefix_mask, cache = self.prefix_pass(obs)

            def velocity(x, t):
                return self.suffix_step(obs, prefix_mask, cache, x, torch.full((batch,), t, dtype=x.dtype))
        else:
            def velocity(x, t):
                return self.joint_velocity(obs, x, torch.full((batch,), t, dtype=x.dtype))
        return euler_sample(velocity, noise, num_steps, return_path)


def count_parameters(model: TinyPi) -> dict:
    """Weights of each expert. In a block, the module list index 0 is the VLM expert and 1 the action expert."""
    groups = {"VLM expert and its embeddings": 0, "action expert and its projections": 0}
    for name, parameter in model.named_parameters():
        parts = name.split(".")
        vlm = parts[3] == "0" if parts[0] == "blocks" else parts[0] in ("patch_embed", "word_embed", "prefix_position")
        groups["VLM expert and its embeddings" if vlm else "action expert and its projections"] += parameter.numel()
    groups["total"] = sum(groups.values())
    return groups
