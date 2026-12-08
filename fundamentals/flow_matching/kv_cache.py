"""Stage 7b: read the observation once, then reuse it at each integration step.

A tiny transformer shows why the reuse is exact. The tokens form three blocks:
prefix (image and language), state, action. A token reads only its own block and
the blocks before it. So the prefix never sees an action token.
Source: the post, section 2 and its "Go deeper" box.
"""

import numpy as np


def block_mask(blocks):
    """allowed[q, k] is True when the query token q may read the key token k."""
    blocks = np.asarray(blocks)
    return blocks[None, :] <= blocks[:, None]


def init_layers(rng, dim=16, layers=2):
    """Random weights of `layers` transformer layers with one attention head."""
    def mat(a, b):
        return rng.standard_normal((a, b)) / np.sqrt(a)
    return [{"q": mat(dim, dim), "k": mat(dim, dim), "v": mat(dim, dim), "o": mat(dim, dim),
             "m1": mat(dim, 2 * dim), "m2": mat(2 * dim, dim)} for _ in range(layers)]


def _norm(h):
    return (h - h.mean(axis=1, keepdims=True)) / (h.std(axis=1, keepdims=True) + 1e-6)


def _attend(queries, keys, values, allowed):
    logits = queries @ keys.T / np.sqrt(queries.shape[1])
    logits = np.where(allowed, logits, -np.inf)
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    return (weights / weights.sum(axis=1, keepdims=True)) @ values


def forward_full(layers, tokens, allowed):
    """All tokens through all layers. Returns the last hidden states (n, dim)."""
    h = np.array(tokens, dtype=float)
    for layer in layers:
        n = _norm(h)
        h = h + _attend(n @ layer["q"], n @ layer["k"], n @ layer["v"], allowed) @ layer["o"]
        h = h + np.tanh(_norm(h) @ layer["m1"]) @ layer["m2"]
    return h


def cache_prefix(layers, prefix_tokens, allowed_prefix):
    """Runs the first tokens alone. Returns their keys and values of each layer."""
    h = np.array(prefix_tokens, dtype=float)
    cache = []
    for layer in layers:
        n = _norm(h)
        keys, values = n @ layer["k"], n @ layer["v"]
        cache.append((keys, values))
        h = h + _attend(n @ layer["q"], keys, values, allowed_prefix) @ layer["o"]
        h = h + np.tanh(_norm(h) @ layer["m1"]) @ layer["m2"]
    return cache


def forward_suffix(layers, suffix_tokens, cache, allowed_rows):
    """Runs only the last tokens. They read the stored keys and values of the first tokens.

    `allowed_rows` holds the mask rows of the last tokens: (suffix, prefix + suffix).
    """
    h = np.array(suffix_tokens, dtype=float)
    for layer, (prefix_keys, prefix_values) in zip(layers, cache):
        n = _norm(h)
        keys = np.vstack((prefix_keys, n @ layer["k"]))
        values = np.vstack((prefix_values, n @ layer["v"]))
        h = h + _attend(n @ layer["q"], keys, values, allowed_rows) @ layer["o"]
        h = h + np.tanh(_norm(h) @ layer["m1"]) @ layer["m2"]
    return h


def attention_pairs(prefix, suffix, steps):
    """Query-key pairs of one inference call: (all tokens again at each step, with the cache)."""
    return steps * (prefix + suffix) ** 2, prefix**2 + steps * suffix * (prefix + suffix)
