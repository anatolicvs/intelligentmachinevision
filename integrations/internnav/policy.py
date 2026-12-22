"""Small vision-language navigation policies for the InternData-N1 lesson (ours, PyTorch).

ActionPolicy (VLN-CE, discrete): a recurrent policy in the style of the Seq2Seq baseline of VLN-CE
(Krantz et al., ECCV 2020, arXiv 2004.02857), written from the paper, with attention over the words as in its
cross-modal (CMA) baseline. Inputs per frame: 512 RGB features, 256 depth cells, the previous action.
Output: logits of STOP, FORWARD, LEFT, RIGHT.

WaypointPolicy (VLN-N1, continuous): one frame plus the instruction -> the next H ground positions.

Ablations switch inputs off: use_text=False feeds an empty instruction, use_vision=False zeroes RGB and depth,
use_depth=False zeroes depth only.
"""

from __future__ import annotations

import re
from collections import Counter

import torch
from torch import nn

PAD, UNK = 0, 1


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


class Vocab:
    """Words seen at least `min_count` times in the training instructions; others map to UNK."""

    def __init__(self, texts, min_count: int = 2, max_len: int = 80):
        counts = Counter(w for t in texts for w in tokenize(t))
        self.words = ["<pad>", "<unk>"] + sorted(w for w, c in counts.items() if c >= min_count)
        self.index = {w: i for i, w in enumerate(self.words)}
        self.max_len = max_len

    def __len__(self):
        return len(self.words)

    def encode(self, text: str) -> list[int]:
        ids = [self.index.get(w, UNK) for w in tokenize(text)][: self.max_len]
        return ids or [UNK]

    def batch(self, texts) -> torch.Tensor:
        ids = [self.encode(t) for t in texts]
        out = torch.zeros(len(ids), max(map(len, ids)), dtype=torch.long)
        for i, x in enumerate(ids):
            out[i, : len(x)] = torch.tensor(x)
        return out


class TextEncoder(nn.Module):
    """Word ids (B, L) through an embedding learned from scratch, or frozen token features (B, L, feat_dim),
    for example the CLIP text states, through a linear layer. A bidirectional GRU follows in both cases.
    Padding: id 0, or a feature row of zeros."""

    def __init__(self, vocab_size: int, dim: int = 128, feat_dim: int | None = None):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=PAD) if feat_dim is None else None
        self.proj = nn.Linear(feat_dim, dim) if feat_dim is not None else None
        self.rnn = nn.GRU(dim, dim, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * dim, dim)

    def forward(self, ids):
        if ids.is_floating_point():
            mask = ids.abs().sum(-1) > 0
            x = self.proj(ids)
        else:
            mask = ids != PAD
            x = self.emb(ids)
        # Pack the sequences, so that the backward GRU starts at the last real token, not in the padding.
        lengths = mask.sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        h = self.out(h)  # (B, L, dim)
        pooled = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return h, mask, pooled


class ActionPolicy(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 128, use_text=True, use_vision=True, use_depth=True, n_actions=4,
                 text_feat_dim: int | None = None):
        super().__init__()
        self.use_text, self.use_vision, self.use_depth = use_text, use_vision, use_depth
        self.text = TextEncoder(vocab_size, dim, text_feat_dim)
        self.rgb = nn.Sequential(nn.Linear(512, dim), nn.ReLU())
        self.depth = nn.Sequential(nn.Linear(256, dim), nn.ReLU())
        self.prev = nn.Embedding(n_actions + 1, 32)  # index n_actions = "no previous action"
        self.rnn = nn.GRU(2 * dim + 32 + dim, dim, batch_first=True)
        self.query = nn.Linear(dim + 2 * dim, dim)
        self.head = nn.Sequential(nn.Linear(3 * dim, dim), nn.ReLU(), nn.Linear(dim, n_actions))
        self.n_actions = n_actions

    def forward(self, ids, rgb, depth, prev):
        """ids (B, L), rgb (B, T, 512), depth (B, T, 256), prev (B, T) -> logits (B, T, n_actions)."""
        if not self.use_text:
            ids = torch.full_like(ids[:, :1], 1)  # one UNK token (or one constant feature row): no information
        if not self.use_vision:
            rgb, depth = torch.zeros_like(rgb), torch.zeros_like(depth)
        if not self.use_depth:
            depth = torch.zeros_like(depth)
        words, mask, pooled = self.text(ids)
        v = torch.cat([self.rgb(rgb), self.depth(depth)], -1)  # (B, T, 2 dim)
        T = v.shape[1]
        x = torch.cat([v, self.prev(prev), pooled[:, None].expand(-1, T, -1)], -1)
        h, _ = self.rnn(x)  # (B, T, dim)
        q = self.query(torch.cat([h, v], -1))  # attention over words, conditioned on state and view
        att = torch.einsum("btd,bld->btl", q, words) / words.shape[-1] ** 0.5
        att = att.masked_fill(~mask[:, None], -1e4).softmax(-1)
        ctx = torch.einsum("btl,bld->btd", att, words)
        return self.head(torch.cat([h, ctx, v[..., : h.shape[-1]]], -1))


class WaypointPolicy(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 128, horizon: int = 8, use_text=True, use_vision=True,
                 text_feat_dim: int | None = None):
        super().__init__()
        self.use_text, self.use_vision, self.horizon = use_text, use_vision, horizon
        self.text = TextEncoder(vocab_size, dim, text_feat_dim)
        self.vis = nn.Sequential(nn.Linear(512 + 256, dim), nn.ReLU())
        self.motion = nn.Sequential(nn.Linear(4, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * dim + 32, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, 2 * horizon))

    def forward(self, ids, rgb, depth, past):
        """ids (B, L), rgb (B, 512), depth (B, 256), past (B, 4) = last two ground steps -> (B, H, 2)."""
        if not self.use_text:
            ids = torch.full_like(ids[:, :1], 1)
        if not self.use_vision:
            rgb, depth = torch.zeros_like(rgb), torch.zeros_like(depth)
        _, _, pooled = self.text(ids)
        z = torch.cat([pooled, self.vis(torch.cat([rgb, depth], -1)), self.motion(past)], -1)
        return self.head(z).view(-1, self.horizon, 2)
