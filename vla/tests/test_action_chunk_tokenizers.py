"""Tests of vla/vla_lab/action_chunk_tokenizers.py (lesson B of third_party/_digests/iclr26_vla.md).

Run from the repository root:
  pixi run --frozen python -m pytest -q vla/tests/test_action_chunk_tokenizers.py
The two tests against the official FAST code need `transformers` and the files of Hugging Face
`physical-intelligence/fast`. They run in the openpi environment and skip elsewhere:
  $IMV_DATA/openpi/venv/bin/python -m pytest -q vla/tests/test_action_chunk_tokenizers.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_lab import action_chunk_tokenizers as act  # noqa: E402

IMV_DATA = Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()
FAST_DIR = Path(os.environ.get("FAST_TOKENIZER_DIR", IMV_DATA / "openpi" / "hf_fast"))


def smooth_chunks(n=64, horizon=10, dim=7, seed=0):
    """Random smooth chunks in [-1, 1]: a line plus one slow sine per dimension."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, horizon)[None, :, None]
    start, slope = rng.uniform(-0.6, 0.6, (n, 1, dim)), rng.uniform(-0.3, 0.3, (n, 1, dim))
    amp, phase = rng.uniform(0.0, 0.1, (n, 1, dim)), rng.uniform(0.0, np.pi, (n, 1, dim))
    return np.clip(start + slope * t + amp * np.sin(np.pi * t + phase), -1.0, 1.0)


# --- shared steps -----------------------------------------------------------------------------------------------------


def test_normalize_maps_bounds_to_unit_range_and_back():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(2000, 3)) * [1.0, 5.0, 0.1] + [0.0, 10.0, -3.0]
    low, high = act.quantile_bounds(a, 1.0)
    x = act.normalize(a, low, high, clip=False)
    assert np.allclose(act.normalize(low, low, high), -1.0) and np.allclose(act.normalize(high, low, high), 1.0)
    assert np.allclose(act.denormalize(x, low, high), a)
    assert np.mean(np.abs(x) > 1.0) == pytest.approx(0.02, abs=0.005)  # 1 % below and 1 % above by construction
    assert np.abs(act.normalize(a, low, high)).max() <= 1.0


def test_wrap_angle_removes_the_jump_at_pi():
    angle = np.array([3.10, 3.13, -3.13, -3.10])  # a tool that turns through pi
    assert np.abs(np.diff(angle)).max() > 6.0
    assert np.abs(np.diff(act.wrap_angle_positive(angle))).max() < 0.05


def test_chunks_never_cross_an_episode_border():
    actions = np.arange(25, dtype=float)[:, None].repeat(2, axis=1)
    episodes = np.array([0] * 12 + [1] * 13)
    chunks, owner = act.make_chunks(actions, episodes, horizon=5, stride=5)
    assert chunks.shape == (4, 5, 2) and owner.tolist() == [0, 0, 1, 1]
    assert all(np.all(np.diff(c[:, 0]) == 1.0) for c in chunks)
    assert chunks[2][0, 0] == 12.0  # the first chunk of episode 1 starts at its first frame


def test_bin_tokenizer_error_is_at_most_half_a_bin():
    chunks = smooth_chunks()
    tok = act.BinTokenizer(bins=256)
    for c in chunks[:8]:
        tokens = tok.encode(c)
        assert tokens.shape == (70,) and tokens.min() >= 0 and tokens.max() <= 255
        assert np.abs(tok.decode(tokens, 10, 7) - c).max() <= 1.0 / 255 + 1e-12


def test_bin_tokenizer_subsampling_is_exact_on_a_straight_line():
    line = np.linspace(-1.0, 1.0, 11)[:, None] * np.ones((1, 3))
    tok = act.BinTokenizer(bins=4097, keep_every=5)
    tokens = tok.encode(line)
    assert tokens.size == 3 * 3  # steps 0, 5, 10
    assert np.abs(tok.decode(tokens, 11, 3) - line).max() < 1e-3


# --- byte-pair merge --------------------------------------------------------------------------------------------------


def reference_bpe(sequences, alphabet, vocab_size, min_frequency=2):
    """Plain Python byte-pair training and encoding, written separately as an independent check."""
    seqs = [list(map(int, s)) for s in sequences]
    merges = []
    for new in range(alphabet, vocab_size):
        counts = {}
        for s in seqs:
            for pair in zip(s[:-1], s[1:]):
                counts[pair] = counts.get(pair, 0) + 1
        if not counts:
            break
        top = max(counts.values())
        if top < min_frequency:
            break
        pair = min(p for p, c in counts.items() if c == top)
        merges.append(pair)
        merged = []
        for s in seqs:
            out, i = [], 0
            while i < len(s):
                if i + 1 < len(s) and (s[i], s[i + 1]) == pair:
                    out.append(new)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            merged.append(out)
        seqs = merged
    return merges, seqs


def test_merge_pair_handles_runs_of_one_symbol():
    seq = np.array([0, 0, 0, 0, 0, -1, 0, 0, 0, 5, 0, 0])
    assert act._merge_pair(seq, 0, 0, 9).tolist() == [9, 9, 0, -1, 9, 0, 5, 9]
    assert act._merge_pair(np.array([1, 2, 1, 2, 2, 1]), 1, 2, 7).tolist() == [7, 7, 2, 1]


def test_bpe_matches_the_plain_python_reference():
    """Note: the reference counts overlapping pairs in a run (a a a has 2 pairs), like the NumPy code."""
    rng = np.random.default_rng(3)
    sequences = [rng.choice(6, size=rng.integers(5, 40), p=[0.55, 0.15, 0.1, 0.1, 0.05, 0.05]) for _ in range(60)]
    enc = act.BytePairEncoder.train(sequences, alphabet=6, vocab_size=40)
    ref_merges, ref_encoded = reference_bpe(sequences, alphabet=6, vocab_size=40)
    assert enc.merges == ref_merges
    assert [e.tolist() for e in enc.encode_many(sequences)] == ref_encoded


def test_bpe_is_lossless_and_compresses_repetition():
    rng = np.random.default_rng(4)
    train = [np.tile(rng.integers(0, 4, size=6), 5) for _ in range(40)]
    enc = act.BytePairEncoder.train(train, alphabet=4, vocab_size=64)
    assert 4 < enc.vocab_size <= 64
    fresh = [rng.integers(0, 4, size=30) for _ in range(20)] + train[:5]
    for seq, tokens in zip(fresh, enc.encode_many(fresh)):
        assert np.array_equal(enc.decode(tokens), seq)
    assert sum(len(t) for t in enc.encode_many(train)) < 0.4 * sum(len(s) for s in train)
    assert np.array_equal(enc.encode(train[0]), enc.encode_many(train[:3])[0])


def test_bpe_rejects_unknown_symbols_and_tokens():
    enc = act.BytePairEncoder.train([np.array([0, 1, 0, 1, 0, 1])], alphabet=2, vocab_size=4)
    with pytest.raises(ValueError):
        enc.encode(np.array([0, 2]))
    with pytest.raises(ValueError):
        enc.decode(np.array([enc.vocab_size]))
    with pytest.raises(ValueError):
        act.BytePairEncoder.train([np.array([0, 1])], alphabet=8, vocab_size=4)


# --- FAST style -------------------------------------------------------------------------------------------------------


def test_fast_style_round_trip_error_is_bounded_by_the_rounding():
    """The DCT is orthonormal, so a coefficient error of at most 0.5 / scale gives an RMSE of at most 0.5 / scale."""
    chunks = smooth_chunks(n=200)
    for scale in (5.0, 10.0, 50.0):
        tok = act.FastStyleTokenizer.fit(chunks[:150], scale=scale, vocab_size=512)
        result = act.evaluate(tok, chunks[:150])
        assert result["rmse"] <= 0.5 / scale + 1e-9
        assert result["tokens_mean"] < 70


def test_fast_style_low_frequencies_come_first():
    chunk = np.full((10, 7), 0.5)  # a constant chunk has only the frequency-0 coefficient
    tok = act.FastStyleTokenizer(scale=10.0)
    coeff = tok.coefficients(chunk)
    assert np.all(coeff[0] == round(0.5 * np.sqrt(10) * 10)) and np.all(coeff[1:] == 0)
    assert np.all(coeff.ravel()[:7] != 0) and np.all(coeff.ravel()[7:] == 0)


def test_fast_style_scale_trades_tokens_for_error():
    chunks = smooth_chunks(n=300, seed=1)
    train, test = chunks[:240], chunks[240:]
    coarse = act.evaluate(act.FastStyleTokenizer.fit(train, scale=2.0, vocab_size=512), test)
    fine = act.evaluate(act.FastStyleTokenizer.fit(train, scale=50.0, vocab_size=512), test)
    assert coarse["tokens_mean"] < fine["tokens_mean"]
    assert coarse["mae"] > fine["mae"]


def test_fast_style_decode_rejects_a_wrong_length():
    chunks = smooth_chunks(n=50)
    tok = act.FastStyleTokenizer.fit(chunks, scale=10.0, vocab_size=256)
    tokens = tok.encode(chunks[0])
    with pytest.raises(ValueError):
        tok.decode(tokens, horizon=9, dim=7)


def _official_fast():
    pytest.importorskip("transformers")
    if not (FAST_DIR / "processing_action_tokenizer.py").exists():
        pytest.skip(f"no copy of physical-intelligence/fast in {FAST_DIR}")
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(str(FAST_DIR), trust_remote_code=True)


def test_our_coefficients_equal_the_official_fast_coefficients():
    """Official encode: DCT, round(scale * C), row-major flatten, BPE (processing_action_tokenizer.py:52-57)."""
    official = _official_fast()
    chunks = smooth_chunks(n=32, seed=5)
    ours = act.FastStyleTokenizer(scale=float(official.scale))
    for chunk, tokens in zip(chunks, official(chunks)):
        symbols = np.array([ord(ch) for ch in official.bpe_tokenizer.decode(tokens)]) + official.min_token
        assert np.array_equal(symbols, ours.coefficients(chunk).ravel())


def test_our_decode_equals_the_official_fast_decode():
    official = _official_fast()
    chunks = smooth_chunks(n=16, seed=6)
    ours = act.FastStyleTokenizer(scale=float(official.scale))
    decoded = official.decode(official(chunks), time_horizon=10, action_dim=7)
    for chunk, ref in zip(chunks, decoded):
        assert np.allclose(ours.from_coefficients(ours.coefficients(chunk)), ref, atol=1e-9)


# --- BEAST style ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n_basis,degree,steps", [(5, 3, 10), (10, 3, 10), (4, 3, 20), (3, 2, 10), (5, 0, 10), (7, 4, 50)])
def test_bspline_basis_properties(n_basis, degree, steps):
    phi = act.clamped_bspline_basis(n_basis, degree, steps)
    assert phi.shape == (steps, n_basis)
    assert np.all(phi >= -1e-12) and np.allclose(phi.sum(axis=1), 1.0)   # non-negative, partition of unity
    assert phi[0, 0] == pytest.approx(1.0) and phi[-1, -1] == pytest.approx(1.0)  # clamped: hits both end points


@pytest.mark.parametrize("n_basis,degree,steps", [(5, 3, 10), (8, 3, 20), (6, 2, 15), (7, 4, 50)])
def test_bspline_basis_matches_scipy(n_basis, degree, steps):
    """Independent implementation: scipy.interpolate.BSpline.design_matrix on the same clamped knots."""
    from scipy.interpolate import BSpline

    inner = np.linspace(0.0, 1.0, n_basis - degree + 1)[1:-1]
    knots = np.concatenate([np.zeros(degree + 1), inner, np.ones(degree + 1)])
    ref = BSpline.design_matrix(np.linspace(0.0, 1.0, steps), knots, degree).toarray()
    assert np.allclose(act.clamped_bspline_basis(n_basis, degree, steps), ref, atol=1e-12)


def test_bspline_basis_rejects_a_degree_that_is_too_high():
    with pytest.raises(ValueError):
        act.clamped_bspline_basis(3, 3, 10)


def test_bspline_tokenizer_has_a_fixed_length_and_recovers_a_spline():
    rng = np.random.default_rng(7)
    tok = act.BSplineTokenizer(n_basis=5, degree=3)
    points = rng.uniform(-0.8, 0.8, size=(40, 5, 7))
    chunks = np.stack([tok.from_control_points(p, 20) for p in points])  # chunks that ARE cubic splines
    tok = act.BSplineTokenizer.fit(chunks, n_basis=5, degree=3)
    for chunk, p in zip(chunks, points):
        assert np.allclose(tok.control_points(chunk), p, atol=1e-4)
        tokens = tok.encode(chunk)
        assert tokens.shape == (35,) and tokens.min() >= 0 and tokens.max() <= 255
        assert np.abs(tok.decode(tokens, 20, 7) - chunk).max() <= (tok.high - tok.low).max() / 255 / 2 + 1e-3


def test_bspline_more_basis_functions_give_less_error():
    chunks = smooth_chunks(n=120, horizon=20, seed=8)
    errors = [act.evaluate(act.BSplineTokenizer.fit(chunks, n_basis=n), chunks)["mae"] for n in (2, 3, 5, 10)]
    assert errors[0] > errors[1] > errors[2]
    assert errors[3] < 0.01
    assert act.evaluate(act.BSplineTokenizer.fit(chunks, n_basis=5), chunks)["tokens_mean"] == 35.0


def test_bspline_cannot_follow_a_jump_but_bins_can():
    """The edge case of the lesson: an angle that wraps at pi is a step inside the chunk."""
    chunk = np.zeros((10, 1))
    chunk[5:] = 1.0
    chunk[:5] = -1.0
    spline = act.BSplineTokenizer.fit(chunk[None], n_basis=5)
    bins = act.BinTokenizer()
    assert act.reconstruction_error(chunk, spline.decode(spline.encode(chunk), 10, 1))["max"] > 0.2
    assert act.reconstruction_error(chunk, bins.decode(bins.encode(chunk), 10, 1))["max"] < 0.01


def test_evaluate_reports_compression_against_one_token_per_value():
    chunks = smooth_chunks(n=30)
    result = act.evaluate(act.BinTokenizer(bins=256, keep_every=5), chunks)
    assert result["tokens_mean"] == 21.0 and result["compression_vs_one_token_per_value"] == pytest.approx(70 / 21)
    assert result["bits_mean"] == pytest.approx(21 * 8)
