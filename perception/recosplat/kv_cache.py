"""Count what a streaming transformer keeps, and prove on a small model that the cache changes no number.

Own NumPy code for perception/recosplat/README.md, section "The KV cache and its compression". Two parts:

1. `Stream`, `Policy`, `cached_views`, `cache_bytes`, `policy_table`: exact counts of the key/value cache of
   ReCoSplat for a stream of N views. The default sizes are those of the released model at 224 x 224 pixels:
   16 x 16 patch tokens and 5 register tokens for each view, 18 global attention layers, width 1024, bfloat16.
2. `ChunkAttention`: one global attention layer on chunks of views. `full` computes the whole stream in one pass
   with a chunkwise causal mask. `stream` computes it chunk by chunk with a cache. Without retention, both give the
   same output. With retention, later chunks see only the kept views.

    python3 -m perception.recosplat.kv_cache
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Stream:
    """Sizes of the stream and of the model. The first chunk holds `first` views, each later chunk `chunk`."""

    views: int
    first: int = 8
    chunk: int = 8
    tokens_per_view: int = 16 * 16 + 5
    layers: int = 18
    width: int = 1024
    bytes_per_number: int = 2

    def chunks(self) -> list[tuple[int, int]]:
        """Half-open view ranges of the chunks."""
        out, start = [], 0
        while start < self.views:
            end = min(start + (self.first if start == 0 else self.chunk), self.views)
            out.append((start, end))
            start = end
        return out


@dataclass(frozen=True)
class Policy:
    """skip_layers: the first global layers that keep nothing. retain_last: keep one view of each later chunk."""

    name: str
    skip_layers: int = 0
    retain_last: bool = False


NONE = Policy("no compression")
TRUNCATION = Policy("early-layer truncation", skip_layers=10)
RETENTION = Policy("selective retention", retain_last=True)
BOTH = Policy("both", skip_layers=10, retain_last=True)
POLICIES = (NONE, TRUNCATION, RETENTION, BOTH)


def cached_views(s: Stream, retain_last: bool) -> int:
    """Views whose tokens one caching layer holds after the whole stream."""
    if not retain_last:
        return s.views
    return sum(end - start if start == 0 else 1 for start, end in s.chunks())


def cache_bytes(s: Stream, p: Policy) -> int:
    """Keys and values (factor 2) of all caching layers."""
    layers = s.layers - p.skip_layers
    return 2 * layers * cached_views(s, p.retain_last) * s.tokens_per_view * s.width * s.bytes_per_number


def attention_pairs(s: Stream, p: Policy) -> int:
    """Query-key pairs of all global layers over the stream: the part of the cost that grows with the history."""
    total, history = 0, 0
    for start, end in s.chunks():
        n = end - start
        with_cache = n * (history + n)
        without = n * n
        total += (s.layers - p.skip_layers) * with_cache + p.skip_layers * without
        history += n if (start == 0 or not p.retain_last) else 1
    return total * s.tokens_per_view**2


def gaussian_store_bytes(s: Stream, side: int = 224, feature_channels: int = 9) -> int:
    """The other state: one Gaussian for each pixel, float32. Mean 3, covariance 9, colour 3, opacity 1, features."""
    return s.views * side * side * (3 + 9 + 3 + 1 + feature_channels) * 4


def policy_table(views=(8, 16, 32, 64, 100, 128, 256, 512)) -> list[dict]:
    rows = []
    for n in views:
        s = Stream(n)
        full = cache_bytes(s, NONE)
        row = {"views": n, "gaussian_store_mb": gaussian_store_bytes(s) / 1e6}
        for p in POLICIES:
            b = cache_bytes(s, p)
            row[p.name] = {"mb": b / 1e6, "saved": 1 - b / full,
                           "pairs_ratio": attention_pairs(s, p) / attention_pairs(s, NONE)}
        rows.append(row)
    return rows


class ChunkAttention:
    """Single-head attention on view tokens, the smallest model that shows the cache."""

    def __init__(self, width: int = 12, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.q, self.k, self.v = (rng.normal(0, width**-0.5, (width, width)) for _ in range(3))
        self.scale = width**-0.5

    def _attend(self, q, k, v, mask=None):
        a = q @ k.T * self.scale
        if mask is not None:
            a = np.where(mask, a, -np.inf)
        a = np.exp(a - a.max(1, keepdims=True))
        return a / a.sum(1, keepdims=True) @ v

    def full(self, x: np.ndarray, s: Stream) -> np.ndarray:
        """One pass over the stream, x of shape (views, tokens, width). A token sees its own and earlier chunks."""
        n, t, d = x.shape
        chunk_of = np.empty(n, int)
        for i, (a, b) in enumerate(s.chunks()):
            chunk_of[a:b] = i
        c = np.repeat(chunk_of, t)
        z = x.reshape(n * t, d)
        return self._attend(z @ self.q, z @ self.k, z @ self.v, c[:, None] >= c[None, :]).reshape(n, t, d)

    def stream(self, x: np.ndarray, s: Stream, retain_last: bool = False, cache: bool = True):
        """Chunk by chunk. Returns the output and the number of cached tokens after each chunk."""
        d = x.shape[-1]
        keys, values = np.empty((0, d)), np.empty((0, d))
        out, sizes = np.empty_like(x), []
        for start, end in s.chunks():
            z = x[start:end].reshape(-1, d)
            k, v = z @ self.k, z @ self.v
            y = self._attend(z @ self.q, np.vstack([keys, k]), np.vstack([values, v]))
            out[start:end] = y.reshape(end - start, -1, d)
            if cache:
                kept = slice(None) if start == 0 or not retain_last else slice(-x.shape[1], None)
                keys, values = np.vstack([keys, k[kept]]), np.vstack([values, v[kept]])
            sizes.append(len(keys))
        return out, sizes


def main() -> None:
    print(f"{'views':>6} {'none MB':>9} {'trunc MB':>9} {'retain MB':>10} {'both MB':>8} {'saved':>7} {'pairs':>7} "
          f"{'Gaussians MB':>13}")
    for r in policy_table():
        b = r[BOTH.name]
        print(f"{r['views']:>6} {r[NONE.name]['mb']:>9.1f} {r[TRUNCATION.name]['mb']:>9.1f} "
              f"{r[RETENTION.name]['mb']:>10.1f} {b['mb']:>8.1f} {b['saved']:>7.1%} {b['pairs_ratio']:>7.1%} "
              f"{r['gaussian_store_mb']:>13.1f}")


if __name__ == "__main__":
    main()
