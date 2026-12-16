"""The cache counts against a brute-force stream, and the cached attention against one full pass."""

import numpy as np
import pytest

from perception.recosplat import kv_cache as C


@pytest.mark.parametrize("views", [8, 9, 16, 37, 100, 256])
@pytest.mark.parametrize("chunk", [4, 8])
def test_counts_match_the_small_model(views, chunk):
    """The small model really stores the number of view tokens that the formula states."""
    s = C.Stream(views, chunk=chunk, tokens_per_view=3, width=12)
    x = np.random.default_rng(0).normal(size=(views, 3, 12))
    for retain in (False, True):
        _, sizes = C.ChunkAttention().stream(x, s, retain_last=retain)
        assert sizes[-1] == 3 * C.cached_views(s, retain)


def test_paper_numbers():
    """Paper, section "Memory Footprint": 39 of 256 views and 93 % less; over 90 % from 100 views on."""
    s = C.Stream(256)
    assert C.cached_views(s, True) == 39
    assert 1 - C.cache_bytes(s, C.BOTH) / C.cache_bytes(s, C.NONE) == pytest.approx(0.932, abs=5e-4)
    for n in range(100, 601):
        s = C.Stream(n)
        assert C.cache_bytes(s, C.BOTH) < 0.1 * C.cache_bytes(s, C.NONE)


def test_one_view_costs_one_megabyte_per_layer():
    s = C.Stream(1, layers=1)
    assert C.cache_bytes(s, C.NONE) == 2 * 261 * 1024 * 2 == 1_069_056


def test_cache_changes_no_number():
    """Chunk by chunk with the full cache = one pass with the chunkwise causal mask."""
    s = C.Stream(29, chunk=5, tokens_per_view=4, width=12)
    x = np.random.default_rng(1).normal(size=(29, 4, 12))
    net = C.ChunkAttention()
    out, _ = net.stream(x, s)
    np.testing.assert_allclose(out, net.full(x, s), atol=1e-12)


def test_past_output_does_not_see_the_future():
    s = C.Stream(24, tokens_per_view=4, width=12)
    x = np.random.default_rng(2).normal(size=(24, 4, 12))
    y = x.copy()
    y[16:] += 1.0
    net = C.ChunkAttention()
    a, b = net.stream(x, s)[0], net.stream(y, s)[0]
    np.testing.assert_array_equal(a[:16], b[:16])
    assert np.abs(a[16:] - b[16:]).max() > 1e-3


def test_retention_changes_only_later_chunks():
    """The second chunk still sees the complete first chunk. The third one misses seven views of the second."""
    s = C.Stream(24, tokens_per_view=4, width=12)
    x = np.random.default_rng(3).normal(size=(24, 4, 12))
    net = C.ChunkAttention()
    full, kept = net.stream(x, s)[0], net.stream(x, s, retain_last=True)[0]
    np.testing.assert_array_equal(full[:16], kept[:16])
    assert np.abs(full[16:] - kept[16:]).max() > 1e-4


def test_attention_pairs_brute_force():
    s = C.Stream(27, chunk=5, tokens_per_view=3, layers=4)
    for p in (C.NONE, C.Policy("x", 2, True)):
        total = 0
        for layer in range(s.layers):
            kept = 0
            for i, (a, b) in enumerate(s.chunks()):
                q = (b - a) * 3
                if layer < p.skip_layers:
                    total += q * q
                    continue
                total += q * (q + kept)
                kept += 3 * ((b - a) if i == 0 or not p.retain_last else 1)
        assert C.attention_pairs(s, p) == total
