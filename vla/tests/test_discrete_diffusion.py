"""Tests of vla/vla_lab/discrete_diffusion.py (lesson C of third_party/_digests/iclr26_vla.md). CPU, about 20 s.

Run from the repository root:
  pixi run --frozen python -m pytest -q vla/tests/test_discrete_diffusion.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vla_lab import discrete_diffusion as dd  # noqa: E402

CPU = torch.device("cpu")


# --- the toy task -----------------------------------------------------------------------------------------------------


def test_true_chunks_are_valid_and_the_hidden_number_is_recovered():
    task = dd.TwoWayReach()
    goal, tokens, c = task.sample(2000, np.random.default_rng(0))
    assert tokens.shape == (2000, 32) and tokens.min() >= 0 and tokens.max() < task.bins
    off = task.off_manifold(goal, tokens)
    assert off["valid"].all() and off["max_bins"].max() < 1.0
    assert np.abs(off["c"] - c).max() < 0.02
    assert 0.45 < (c < 0).mean() < 0.55  # both sides appear


def test_a_chunk_that_mixes_both_sides_is_not_valid():
    task = dd.TwoWayReach()
    goal = np.zeros((1, task.dim), dtype=np.float32)
    left = task.to_tokens(task.trajectory(goal.astype(float), np.array([-0.3]))).reshape(task.horizon, task.dim)
    right = task.to_tokens(task.trajectory(goal.astype(float), np.array([0.3]))).reshape(task.horizon, task.dim)
    mixed = left.copy()
    mixed[4:] = right[4:]  # first half passes on the left, second half on the right
    assert task.off_manifold(goal, left.reshape(1, -1))["valid"][0]
    off = task.off_manifold(goal, mixed.reshape(1, -1))
    assert not off["valid"][0] and off["max_bins"][0] > 3.0


def test_end_points_do_not_depend_on_the_side():
    """Step 0 and the last step have no detour: these tokens are certain, the others are not."""
    task = dd.TwoWayReach()
    goal = np.random.default_rng(1).uniform(-0.5, 0.5, size=(50, task.dim))
    a = task.to_tokens(task.trajectory(goal, np.full(50, 0.4))).reshape(50, task.horizon, task.dim)
    b = task.to_tokens(task.trajectory(goal, np.full(50, -0.4))).reshape(50, task.horizon, task.dim)
    assert np.array_equal(a[:, 0], b[:, 0]) and np.abs(a[:, -1] - b[:, -1]).max() <= 1
    assert np.abs(a[:, 3] - b[:, 3]).min() > 10


# --- schedule, losses, attention pattern --------------------------------------------------------------------------------


def test_cosine_schedule_end_points():
    assert dd.cosine_mask_ratio(0.0) == pytest.approx(1.0)
    assert dd.cosine_mask_ratio(1.0) == pytest.approx(0.0, abs=1e-12)
    u = torch.linspace(0, 1, 11)
    assert torch.all(torch.diff(dd.cosine_mask_ratio(u)) < 0)


def small_model(causal: bool, task: dd.TwoWayReach):
    torch.manual_seed(0)
    return dd.ChunkTransformer(task.bins, task.length, task.dim, causal, d_model=32, layers=1, heads=2).eval()


def test_causal_model_cannot_see_later_tokens_but_the_other_model_can():
    task = dd.TwoWayReach(horizon=4, dim=2, bins=16)
    goal, tokens, _ = task.sample(3, np.random.default_rng(2))
    ctx, ids = torch.from_numpy(goal), torch.from_numpy(tokens)
    changed = ids.clone()
    changed[:, -1] = (changed[:, -1] + 5) % task.bins
    with torch.no_grad():
        ar = small_model(True, task)
        assert torch.allclose(ar(ctx, ids)[:, :-1], ar(ctx, changed)[:, :-1], atol=1e-6)
        both = small_model(False, task)
        assert not torch.allclose(both(ctx, ids)[:, 0], both(ctx, changed)[:, 0], atol=1e-6)


def test_losses_are_finite_and_start_near_log_vocab():
    task = dd.TwoWayReach(horizon=4, dim=2, bins=16)
    goal, tokens, _ = task.sample(64, np.random.default_rng(3))
    ctx, ids = torch.from_numpy(goal), torch.from_numpy(tokens)
    for causal, loss_fn in ((True, dd.ar_loss), (False, dd.masked_loss)):
        loss = loss_fn(small_model(causal, task), ctx, ids)
        assert torch.isfinite(loss) and abs(float(loss.detach()) - np.log(16)) < 1.0


def test_short_training_lowers_both_losses():
    task = dd.TwoWayReach(horizon=4, dim=2, bins=16)
    for causal in (True, False):
        model = small_model(causal, task)
        history = dd.train(model, task, steps=120, batch=64, lr=3e-3, seed=0, device=CPU)
        assert history[-1] < 0.8 * history[0]


# --- decoders, with a stand-in model that knows the answer --------------------------------------------------------------


class Oracle(torch.nn.Module):
    """A perfect model of a tiny two-answer task: every token of a chunk is 3, or every token is 7.

    All masked: each position says 50 % for 3 and 50 % for 7. One token known: all positions agree with it.
    This is what a perfectly trained masked model outputs, so it tests the decoders alone.
    """

    vocab, special, causal = 10, 10, False

    def __init__(self, length: int):
        super().__init__()
        self.length, self.forward_passes = length, 0
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, ctx, ids):
        self.forward_passes += 1
        logits = torch.full((ids.shape[0], self.length, self.vocab), -30.0)
        for row in range(ids.shape[0]):
            known = ids[row][ids[row] != self.special]
            if known.numel():
                logits[row, :, int(known[0])] = 30.0
            else:
                logits[row, :, 3] = 0.0
                logits[row, :, 7] = 0.0
        return logits


def consistent(tokens: torch.Tensor) -> float:
    return float((tokens == tokens[:, :1]).all(dim=1).float().mean())


def test_one_pass_sampling_mixes_the_two_answers():
    model, ctx = Oracle(16), torch.zeros(200, 1)
    tokens = dd.decode_masked(model, ctx, rounds=1, generator=torch.Generator().manual_seed(0))
    assert model.forward_passes == 1
    assert set(tokens.unique().tolist()) == {3, 7}
    assert consistent(tokens) < 0.02  # 2 * 0.5^16 by theory


def test_one_pass_argmax_hides_the_problem():
    """Argmax breaks the 50/50 tie the same way at every position, so the chunk looks fine but one answer never appears."""
    tokens = dd.decode_masked(Oracle(16), torch.zeros(200, 1), rounds=1, greedy=True)
    assert consistent(tokens) == 1.0
    assert tokens.unique().tolist() == [3]


def test_one_token_per_pass_is_always_consistent_and_keeps_both_answers():
    model, ctx = Oracle(16), torch.zeros(200, 1)
    tokens = dd.decode_masked(model, ctx, rounds=16, generator=torch.Generator().manual_seed(0))
    assert model.forward_passes == 16
    assert consistent(tokens) == 1.0
    assert 0.35 < float((tokens[:, 0] == 3).float().mean()) < 0.65


def test_consistency_grows_with_the_number_of_passes():
    """Cosine schedule on 16 tokens: the first pass of T fixes 16 - floor(16 * cos(pi / (2 T))) tokens (at least 1).

    T = 2 fixes 5 tokens at once in pass 1: they agree with probability 2 * 0.5^5 = 1/16.
    T = 4 fixes 2 tokens in pass 1: 1/2.  T = 8 fixes 1 token in pass 1: always consistent.
    """
    ctx = torch.zeros(4000, 1)
    rates = {t: consistent(dd.decode_masked(Oracle(16), ctx, rounds=t, generator=torch.Generator().manual_seed(t))) for t in (2, 4, 8)}
    assert rates[2] == pytest.approx(1 / 16, abs=0.02)
    assert rates[4] == pytest.approx(1 / 2, abs=0.04)
    assert rates[8] == 1.0


def test_decoders_count_passes_and_leave_no_mask():
    task = dd.TwoWayReach(horizon=4, dim=2, bins=16)
    goal, _, _ = task.sample(5, np.random.default_rng(4))
    ctx = torch.from_numpy(goal)
    ar, md = small_model(True, task), small_model(False, task)
    ar.forward_passes = md.forward_passes = 0
    out = dd.decode_autoregressive(ar, ctx, generator=torch.Generator().manual_seed(0))
    assert ar.forward_passes == task.length and out.shape == (5, task.length) and int(out.max()) < task.bins
    for rounds in (1, 3, task.length):
        md.forward_passes = 0
        for order in ("confidence", "random"):
            out = dd.decode_masked(md, ctx, rounds=rounds, order=order, generator=torch.Generator().manual_seed(0))
            assert int(out.max()) < task.bins and int(out.min()) >= 0  # no [MASK] id left
        assert md.forward_passes == 2 * rounds
    with pytest.raises(ValueError):
        dd.decode_masked(md, ctx, rounds=2, order="alphabetical")


def test_measure_reports_passes_and_rates():
    task = dd.TwoWayReach(horizon=4, dim=2, bins=16)
    goal, _, _ = task.sample(16, np.random.default_rng(5))
    result = dd.measure(small_model(False, task), task, goal, dd.decode_masked, repeats=1, rounds=4)
    assert result["forward_passes"] == 4 and result["batch"] == 16
    assert 0.0 <= result["valid_rate"] <= 1.0 and result["batch_seconds"] > 0.0
