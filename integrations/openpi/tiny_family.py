"""Small models with the structure of pi0-FAST and pi0.5, beside the small pi0 of tiny_pi.py. PyTorch, one CPU core.

All three models solve the toy task of toy_task.py: a picture, a sentence and a hand position in, a chunk of 8 steps out.
Each part names the openpi lines that it mirrors (paths relative to third_party/openpi/src/openpi, commit 215abfb):

    pi0-FAST   one transformer, the chunk is a short text of action tokens     models/pi0_fast.py:134-313
               state as 256 bins in the prompt                                 models/tokenizer.py:69-70
               prefix reads in both directions, action tokens only backward    models/tokenizer.py:94-96
               next-token loss on the action tokens only                       models/pi0_fast.py:198-233
               prefix pass, then one pass for each token, with a cache         models/pi0_fast.py:236-313
    pi0.5      no state token in the suffix: the state is in the prompt        models/pi0.py:151, models/tokenizer.py:24-29
               the time sets scale, shift and gate of each norm                models/pi0.py:162-169, models/gemma.py:113-131
               flow loss and Euler sampler of pi0                              models/pi0.py:189-279

One part of pi0.5 is in the papers and not in openpi: the training with knowledge insulation (Driess et al. 2025,
arXiv 2505.23705). The VLM part learns from the token loss. The action expert learns from the flow loss and reads the
keys and values of the VLM part behind a gradient stop (equations 4, 5 and 6 of that paper). `TinyPi05.losses` has both forms.

The action tokens come from vla/vla_lab/action_chunk_tokenizers.py: cosine transform, rounding, byte-pair encoding
(Pertsch et al. 2025, arXiv 2501.09747, algorithm 1), with the scale 10 of the paper and 48 tokens in place of 1024.

All three models get the same picture tokens (patches of 8 x 8 pixels) and the same start of the position vectors, so a
difference between them is not a difference of these settings. `small_pi0` gives the model of tiny_pi.py this form.

What the models leave out: pretrained weights, rotary positions, the words "Action:" and "|" around the action tokens,
the weight sharing between the token embedding and the output layer, and web data for the VLM part.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch
from torch import nn

from vla.vla_lab.action_chunk_tokenizers import FastStyleTokenizer, denormalize, normalize, quantile_bounds

from . import toy_task
from .tiny_pi import (JointBlock, RMSNorm, TinyPi, TinyPiConfig, euler_sample, flow_loss, make_attention_mask,
                      noisy_actions, time_embedding)

STATE_BINS = 256      # tokenizer.py:70
STATE_DIM = 2
WORDS = len(toy_task.VOCAB)
PATCH = 8             # 4 picture tokens of 8 x 8 pixels. tiny_pi.py has 16 tokens of 4 x 4 pixels
POSITION_STD = 0.5    # spread of the position vectors at the start, near the spread of the token vectors. tiny_pi.py: 0.02


# ------------------------------------------------------------------------------------- text of the prompt and the actions


def state_bins(state: np.ndarray) -> np.ndarray:
    """State numbers in [-1, 1] -> integers 0 to 255. The formula of tokenizer.py:70, with a floor at 0 (ours)."""
    return np.maximum(np.digitize(state, bins=np.linspace(-1, 1, STATE_BINS + 1)[:-1]) - 1, 0)


def with_state_text(inputs: dict) -> dict:
    """The inputs of toy_task.model_inputs with the state as two more prompt tokens, and without the state numbers."""
    tokens = WORDS + state_bins(inputs["state"])
    return {"image": inputs["image"], "prompt": np.concatenate([inputs["prompt"], tokens], axis=1),
            "prompt_mask": np.concatenate([inputs["prompt_mask"], np.ones(tokens.shape, dtype=bool)], axis=1)}


@dataclasses.dataclass(frozen=True)
class ActionText:
    """Action chunks in table units <-> token ids of the shared vocabulary.

    The vocabulary holds the 8 words, then 256 state bins, then the action tokens, then one end token.
    """
    fast: FastStyleTokenizer
    low: np.ndarray
    high: np.ndarray
    horizon: int = toy_task.HORIZON

    @classmethod
    def fit(cls, actions: np.ndarray, scale: float = 10.0, vocab_size: int = 48) -> ActionText:
        """Learn the value range (1 % and 99 % quantiles) and the byte-pair merges from chunks [N, H, D]."""
        low, high = quantile_bounds(actions.reshape(-1, actions.shape[-1]))
        fast = FastStyleTokenizer.fit(normalize(actions, low, high, clip=False), scale, vocab_size)
        return cls(fast, low, high, actions.shape[1])

    @property
    def first(self) -> int:
        return WORDS + STATE_BINS

    @property
    def end(self) -> int:
        return self.first + self.fast.bpe.vocab_size

    @property
    def vocab_size(self) -> int:
        return self.end + 1

    @property
    def max_tokens(self) -> int:
        return self.horizon * len(self.low) + 1  # no pair merged, and the end token

    def encode(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Chunks [N, H, D] -> ids [N, T] with the end token, and a mask that is False for the padding."""
        texts = self.fast.encode_many(normalize(actions, self.low, self.high, clip=False))
        ids = np.zeros((len(texts), max(len(t) for t in texts) + 1), dtype=np.int64)
        mask = np.zeros(ids.shape, dtype=bool)
        for i, text in enumerate(texts):
            ids[i, :len(text)], ids[i, len(text)], mask[i, :len(text) + 1] = self.first + text, self.end, True
        return ids, mask

    def decode(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ids [N, T] -> chunks [N, H, D] in table units, and a flag that is False for a text that is no chunk.

        A text without the end token, with a word in it, or with the wrong number of coefficients is no chunk. The
        published FAST code returns a chunk of zeros in normalized units for a wrong number. We do the same.
        """
        chunks, good = np.zeros((len(ids), self.horizon, len(self.low))), np.zeros(len(ids), dtype=bool)
        for i, row in enumerate(ids):
            stop = np.nonzero(row == self.end)[0]
            if stop.size == 0:
                continue
            try:
                chunks[i] = self.fast.decode(row[:stop[0]] - self.first, self.horizon, len(self.low))
                good[i] = True
            except ValueError:
                pass
        return denormalize(chunks, self.low, self.high), good


def family_config(text: ActionText) -> TinyPiConfig:
    """The sizes of the small pi0, with the larger vocabulary and two more prompt slots for the state."""
    return TinyPiConfig(vocab=text.vocab_size, max_prompt=toy_task.MAX_PROMPT + STATE_DIM, horizon=text.horizon,
                        image_size=toy_task.IMAGE_SIZE, patch=PATCH)


def small_pi0() -> TinyPi:
    """The model of tiny_pi.py with the picture tokens and the start of the position vectors of the other two models."""
    model = TinyPi(TinyPiConfig(vocab=WORDS, max_prompt=toy_task.MAX_PROMPT, horizon=toy_task.HORIZON,
                                image_size=toy_task.IMAGE_SIZE, patch=PATCH))
    nn.init.normal_(model.prefix_position, std=POSITION_STD)
    nn.init.normal_(model.suffix_position, std=POSITION_STD)
    return model


# ------------------------------------------------------------------------------------------------------- pi0-FAST


class TinyPiFast(nn.Module):
    """One transformer that continues its input: picture, sentence and state, then the action tokens.

    The blocks are those of TinyPi with one weight set in place of two. There is no action expert.
    """

    def __init__(self, config: TinyPiConfig, max_tokens: int, end: int):
        super().__init__()
        c = self.config = config
        self.max_tokens, self.end = max_tokens, end
        self.patch_embed = nn.Linear(c.channels * c.patch * c.patch, c.width_vlm)
        self.word_embed = nn.Embedding(c.vocab, c.width_vlm)
        self.prefix_position = nn.Parameter(torch.randn(c.prefix_tokens, c.width_vlm) * POSITION_STD)
        self.action_position = nn.Parameter(torch.randn(max_tokens, c.width_vlm) * POSITION_STD)
        self.blocks = nn.ModuleList([JointBlock((c.width_vlm,), c.heads, c.head_dim) for _ in range(c.depth)])
        self.final_norm = RMSNorm(c.width_vlm)
        self.to_logits = nn.Linear(c.width_vlm, c.vocab)

    embed_prefix = TinyPi.embed_prefix  # the same image and prompt tokens as pi0

    def read(self, obs: dict, tokens: torch.Tensor | None = None, token_mask: torch.Tensor | None = None):
        """One pass over the prefix and, if given, action tokens [B, T]. Returns hidden states, prefix mask, cache."""
        x, prefix_mask, ar_mask = self.embed_prefix(obs["image"], obs["prompt"], obs["prompt_mask"])
        mask = prefix_mask
        if tokens is not None:
            x = torch.cat([x, self.word_embed(tokens) + self.action_position[:tokens.shape[1]]], dim=1)
            mask = torch.cat([prefix_mask, token_mask], dim=1)
            # tokenizer.py:95: 0 on the prefix, 1 on each action token. Each action token starts its own block.
            ar_mask = torch.cat([ar_mask, torch.ones(tokens.shape[1], dtype=torch.bool)])
        allowed, cache = make_attention_mask(mask, ar_mask), []
        for block in self.blocks:
            (x, _), keys_values = block([x, None], allowed)
            cache.append(keys_values)
        return x, prefix_mask, cache

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.to_logits(self.final_norm(hidden))

    def token_loss(self, hidden: torch.Tensor, tokens: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        """Mean cross-entropy of the action tokens of each sample [B] (pi0_fast.py:224-233).

        `hidden` comes from `read` with tokens[:, :-1]. Each place predicts the next token, so the last prefix token
        predicts the first action token. The prefix itself gives no loss.
        """
        logits = self.logits(hidden[:, -tokens.shape[1]:])
        loss = nn.functional.cross_entropy(logits.transpose(1, 2), tokens, reduction="none")
        return (loss * token_mask).sum(dim=1) / token_mask.sum(dim=1).clamp(min=1)

    def compute_loss(self, obs: dict, tokens: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        hidden, _, _ = self.read(obs, tokens[:, :-1], token_mask[:, :-1])
        return self.token_loss(hidden, tokens, token_mask)

    @torch.no_grad()
    def sample_tokens(self, obs: dict, temperature: float = 0.0, generator: torch.Generator | None = None,
                      use_cache: bool = True) -> torch.Tensor:
        """Action tokens [B, T], one after the other. Temperature 0 takes the best token, as pi0_fast.py:242 does."""
        hidden, prefix_mask, cache = self.read(obs)
        batch = hidden.shape[0]
        tokens = torch.zeros((batch, 0), dtype=torch.long)
        done = torch.zeros(batch, dtype=torch.bool)
        while True:
            logits = self.logits(hidden[:, -1])
            if temperature > 0:
                token = torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=generator)[:, 0]
            else:
                token = logits.argmax(-1)
            token = torch.where(done, torch.zeros_like(token), token)  # padding after the end token
            tokens, done = torch.cat([tokens, token[:, None]], dim=1), done | (token == self.end)
            count = tokens.shape[1]
            if bool(done.all()) or count == self.max_tokens:
                return tokens
            if use_cache:  # only the new token runs. It reads the stored keys and values.
                x = self.word_embed(token)[:, None] + self.action_position[count - 1]
                allowed = torch.cat([prefix_mask, torch.ones(batch, count, dtype=torch.bool)], dim=1)[:, None]
                for i, block in enumerate(self.blocks):
                    (x, _), cache[i] = block([x, None], allowed, cache=cache[i])
                hidden = x
            else:
                hidden, _, _ = self.read(obs, tokens, torch.ones_like(tokens, dtype=torch.bool))


# ---------------------------------------------------------------------------------------------------------- pi0.5


class AdaptiveRMSNorm(nn.Module):
    """RMS norm with scale, shift and gate from a condition vector. Mirror of gemma.py:113-131.

    The weights start at 0. So the gate is 0, and each block of the action expert starts as the identity.
    """

    def __init__(self, width: int):
        super().__init__()
        self.modulation = nn.Linear(width, 3 * width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor):
        scale, shift, gate = self.modulation(condition)[:, None].chunk(3, dim=-1)
        normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        return normed * (1 + scale) + shift, gate


class ActionBlock(nn.Module):
    """One layer of the action expert. It reads the keys and values of the VLM part of the same layer."""

    def __init__(self, width: int, heads: int, head_dim: int):
        super().__init__()
        inner = heads * head_dim
        self.heads, self.head_dim = heads, head_dim
        self.norm_attention, self.norm_mlp = AdaptiveRMSNorm(width), AdaptiveRMSNorm(width)
        self.q, self.k, self.v = (nn.Linear(width, inner, bias=False) for _ in range(3))
        self.out = nn.Linear(inner, width, bias=False)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

    def forward(self, x, allowed, vlm_keys, vlm_values, condition):
        normed, gate = self.norm_attention(x, condition)
        k = torch.cat([vlm_keys, self.k(normed)], dim=1)
        v = torch.cat([vlm_values, self.v(normed)], dim=1)
        logits = self._split(self.q(normed)) @ self._split(k).transpose(-1, -2) / math.sqrt(self.head_dim)
        mixed = torch.softmax(logits.masked_fill(~allowed[:, None], float("-inf")), dim=-1) @ self._split(v)
        x = x + gate * self.out(mixed.transpose(1, 2).flatten(-2))  # gemma.py:453-459: the gated residual
        normed, gate = self.norm_mlp(x, condition)
        return x + gate * self.mlp(normed)


class TinyPi05(nn.Module):
    """The small pi0-FAST as the VLM part, and an action expert that reads its keys and values.

    The open code trains the form without token loss and without gradient stop. The papers add the token loss
    (pi0.5) and the gradient stop (knowledge insulation).
    """

    def __init__(self, config: TinyPiConfig, max_tokens: int, end: int):
        super().__init__()
        c = self.config = config
        self.vlm = TinyPiFast(config, max_tokens, end)
        self.action_in_proj = nn.Linear(c.action_dim, c.width_action)
        self.time_mlp = nn.Sequential(nn.Linear(c.width_action, c.width_action), nn.SiLU(),  # pi0.py:162-167
                                      nn.Linear(c.width_action, c.width_action), nn.SiLU())
        self.suffix_position = nn.Parameter(torch.randn(c.horizon, c.width_action) * POSITION_STD)
        self.blocks = nn.ModuleList([ActionBlock(c.width_action, c.heads, c.head_dim) for _ in range(c.depth)])
        self.final_norm = AdaptiveRMSNorm(c.width_action)
        self.action_out_proj = nn.Linear(c.width_action, c.action_dim)

    def vlm_parameters(self):
        return self.vlm.parameters()

    def action_parameters(self):
        return (p for name, p in self.named_parameters() if not name.startswith("vlm."))

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, prefix_mask: torch.Tensor, cache: list) -> torch.Tensor:
        """The velocity [B, H, D]. The tokens are the noisy actions alone: no state token, no time in the tokens."""
        c = self.config
        condition = self.time_mlp(time_embedding(t, c.width_action))
        x = self.action_in_proj(x_t) + self.suffix_position
        # Each action token reads the real prefix tokens and all action tokens (pi0.py:246-252). It never reads the
        # action text: the cache holds the prefix part only (pi0.5 paper, appendix E).
        batch, horizon = x.shape[:2]
        allowed = torch.cat([prefix_mask, torch.ones(batch, horizon, dtype=torch.bool)], dim=1)
        allowed = allowed[:, None].expand(-1, horizon, -1)
        for block, (keys, values) in zip(self.blocks, cache):
            x = block(x, allowed, keys, values, condition)
        return self.action_out_proj(self.final_norm(x, condition)[0])

    def losses(self, obs: dict, actions: torch.Tensor, noise: torch.Tensor, t: torch.Tensor,
               tokens: torch.Tensor | None = None, token_mask: torch.Tensor | None = None,
               stop_gradient: bool = False) -> dict:
        """The flow loss [B, H], and the token loss [B] if `tokens` are given.

        `stop_gradient` cuts the gradient of the flow loss at the keys and values of the VLM part.
        """
        out = {}
        if tokens is None:
            _, prefix_mask, cache = self.vlm.read(obs)
        else:
            hidden, prefix_mask, cache = self.vlm.read(obs, tokens[:, :-1], token_mask[:, :-1])
            out["token"] = self.vlm.token_loss(hidden, tokens, token_mask)
        p = prefix_mask.shape[1]
        cache = [(keys[:, :p], values[:, :p]) for keys, values in cache]
        if stop_gradient:
            cache = [(keys.detach(), values.detach()) for keys, values in cache]
        out["flow"] = flow_loss(self.velocity(noisy_actions(noise, actions, t), t, prefix_mask, cache), noise, actions)
        return out

    @torch.no_grad()
    def sample_actions(self, obs: dict, noise: torch.Tensor, num_steps: int = 10) -> torch.Tensor:
        """An action chunk from noise: one prefix pass, then Euler steps of the action expert (pi0.py:217-279)."""
        _, prefix_mask, cache = self.vlm.read(obs)

        def velocity(x, t):
            return self.velocity(x, torch.full((x.shape[0],), t, dtype=x.dtype), prefix_mask, cache)
        return euler_sample(velocity, noise, num_steps)


def count_parameters(model: nn.Module) -> dict:
    """Weights of the VLM part and of the action expert for each of the three small models."""
    if isinstance(model, TinyPi):
        from .tiny_pi import count_parameters as count_pi0
        groups = count_pi0(model)
        return {"vlm": groups["VLM expert and its embeddings"], "action_expert": groups["action expert and its projections"]}
    if isinstance(model, TinyPi05):
        return {"vlm": sum(p.numel() for p in model.vlm_parameters()),
                "action_expert": sum(p.numel() for p in model.action_parameters())}
    return {"vlm": sum(p.numel() for p in model.parameters()), "action_expert": 0}
