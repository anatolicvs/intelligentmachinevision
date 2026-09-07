"""Tests for ex05_action_chunking_bc.

Runnable both ways:
    python test_exercise.py                 # tests solution.py
    SIM_IMPL=exercise python test_exercise.py  # tests your exercise.py attempt
    pytest test_exercise.py

All test_* functions are plain functions using ``assert`` so pytest can also
collect them directly.
"""

from __future__ import annotations

import importlib
import os
import sys
import time

import numpy as np
import torch

_IMPL_NAME = "exercise" if os.environ.get("SIM_IMPL") == "exercise" else "solution"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
impl = importlib.import_module(_IMPL_NAME)


# ──────────────────────────────────────────────────────────────────────────
# build_valid_indices
# ──────────────────────────────────────────────────────────────────────────
def test_build_valid_indices_hand_example():
    # Episodes: [0,5) len 5, [5,8) len 3, [8,30) len 22. chunk_size=4.
    episode_ends = np.array([5, 8, 30], dtype=np.int64)
    chunk_size = 4
    idx = impl.build_valid_indices(episode_ends, chunk_size)

    # Episode 1 [0,5): valid starts 0,1 (last_start = 5-4=1) -> [0,1]
    # Episode 2 [5,8): length 3 < chunk_size=4 -> dropped entirely (short episode)
    # Episode 3 [8,30): valid starts 8..26 (last_start = 30-4=26) -> [8..26]
    expected = np.concatenate([np.arange(0, 2), np.arange(8, 27)])
    assert idx.dtype == np.int64
    assert np.array_equal(idx, expected), f"{idx} != {expected}"


def test_build_valid_indices_all_short_episodes_dropped():
    episode_ends = np.array([2, 4], dtype=np.int64)  # both length 2
    idx = impl.build_valid_indices(episode_ends, chunk_size=5)
    assert idx.shape == (0,)


def test_build_valid_indices_exact_fit():
    # Episode length exactly equals chunk_size -> exactly 1 valid start.
    episode_ends = np.array([4], dtype=np.int64)
    idx = impl.build_valid_indices(episode_ends, chunk_size=4)
    assert np.array_equal(idx, np.array([0]))


# ──────────────────────────────────────────────────────────────────────────
# Normalizer
# ──────────────────────────────────────────────────────────────────────────
def test_normalizer_round_trip():
    rng = np.random.default_rng(0)
    states = rng.normal(loc=3.0, scale=2.0, size=(200, 4)).astype(np.float32)
    actions = rng.normal(loc=-1.0, scale=0.5, size=(200, 2)).astype(np.float32)
    norm = impl.Normalizer.from_data(states, actions)

    a = actions[10]
    a_n = norm.normalize_action(a)
    a_back = norm.denormalize_action(a_n)
    assert np.allclose(a, a_back, atol=1e-4)

    # normalized actions should be ~zero mean, ~unit std over the full set
    all_norm = norm.normalize_action(actions)
    assert abs(all_norm.mean()) < 0.05
    assert abs(all_norm.std() - 1.0) < 0.05


def test_normalizer_safe_std_floor():
    # Constant-valued dimension: raw std is 0, must not divide by zero / produce inf or nan.
    states = np.zeros((10, 3), dtype=np.float32)
    states[:, 0] = 1.0  # column 0 is perfectly constant
    actions = np.ones((10, 2), dtype=np.float32) * 5.0  # constant actions too
    norm = impl.Normalizer.from_data(states, actions)

    assert np.all(norm.state_std >= 1e-6)
    assert np.all(norm.action_std >= 1e-6)
    normed = norm.normalize_state(states[0])
    assert np.all(np.isfinite(normed))


# ──────────────────────────────────────────────────────────────────────────
# compute_delta_actions
# ──────────────────────────────────────────────────────────────────────────
def test_compute_delta_actions_correct():
    # Two episodes: [0,3) len 3, [3,4) len 1 (degenerate, must be dropped).
    states = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.5],
            [3.0, 1.5],
            [9.0, 9.0],  # lone state of episode 2, length 1 -> dropped
        ],
        dtype=np.float32,
    )
    episode_ends = np.array([3, 4], dtype=np.int64)

    out_states, out_actions, out_ends = impl.compute_delta_actions(states, episode_ends)

    expected_states = states[:2]  # last state of episode 1 dropped
    expected_actions = np.array([[1.0, 0.5], [2.0, 1.0]], dtype=np.float32)

    assert np.allclose(out_states, expected_states)
    assert np.allclose(out_actions, expected_actions)
    assert np.array_equal(out_ends, np.array([2], dtype=np.int64))


def test_compute_delta_actions_multi_episode():
    ep1 = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]], dtype=np.float32)
    ep2 = np.array([[5.0, 5.0], [5.0, 6.0]], dtype=np.float32)
    states = np.concatenate([ep1, ep2], axis=0)
    episode_ends = np.array([3, 5], dtype=np.int64)

    out_states, out_actions, out_ends = impl.compute_delta_actions(states, episode_ends)

    assert out_states.shape == (3, 2)  # (3-1) + (2-1)
    assert out_actions.shape == (3, 2)
    assert np.allclose(out_actions[0], [2.0, 0.0])
    assert np.allclose(out_actions[1], [0.0, 2.0])
    assert np.allclose(out_actions[2], [0.0, 1.0])
    assert np.array_equal(out_ends, np.array([2, 3], dtype=np.int64))


# ──────────────────────────────────────────────────────────────────────────
# ChunkDataset
# ──────────────────────────────────────────────────────────────────────────
def test_chunk_dataset_len_and_shapes():
    rng = np.random.default_rng(1)
    states = rng.normal(size=(20, 4)).astype(np.float32)
    actions = rng.normal(size=(20, 2)).astype(np.float32)
    episode_ends = np.array([12, 20], dtype=np.int64)
    chunk_size = 5
    norm = impl.Normalizer.from_data(states, actions)

    ds = impl.ChunkDataset(states, actions, episode_ends, chunk_size, normalizer=norm)
    expected_len = len(impl.build_valid_indices(episode_ends, chunk_size))
    assert len(ds) == expected_len
    assert expected_len > 0

    state_t, action_chunk_t = ds[0]
    assert isinstance(state_t, torch.Tensor)
    assert isinstance(action_chunk_t, torch.Tensor)
    assert state_t.shape == (4,)
    assert action_chunk_t.shape == (chunk_size, 2)


def test_chunk_dataset_normalizes():
    states = np.array([[0.0], [2.0], [4.0], [6.0]], dtype=np.float32)
    actions = np.array([[1.0], [1.0], [1.0], [1.0]], dtype=np.float32)
    episode_ends = np.array([4], dtype=np.int64)
    norm = impl.Normalizer.from_data(states, actions)

    ds = impl.ChunkDataset(states, actions, episode_ends, chunk_size=2, normalizer=norm)
    state_t, _ = ds[0]
    expected = norm.normalize_state(states[0])
    assert np.allclose(state_t.numpy(), expected, atol=1e-5)


# ──────────────────────────────────────────────────────────────────────────
# ObstaclePolicy
# ──────────────────────────────────────────────────────────────────────────
def test_policy_output_shape():
    torch.manual_seed(0)
    state_dim, action_dim, chunk_size, batch = 4, 2, 6, 5
    model = impl.ObstaclePolicy(state_dim, action_dim, chunk_size)
    state = torch.randn(batch, state_dim)

    out = model.sample_actions(state)
    assert out.shape == (batch, chunk_size, action_dim)

    fwd = model.forward(state)
    assert fwd.shape == (batch, chunk_size, action_dim)


def test_policy_compute_loss_scalar_and_gradients_flow():
    torch.manual_seed(0)
    state_dim, action_dim, chunk_size, batch = 3, 2, 4, 8
    model = impl.ObstaclePolicy(state_dim, action_dim, chunk_size)
    state = torch.randn(batch, state_dim)
    target = torch.randn(batch, chunk_size, action_dim)

    loss = model.compute_loss(state, target)
    assert loss.dim() == 0
    assert loss.item() >= 0.0

    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert len(grads) > 0
    assert all(g is not None for g in grads)


# ──────────────────────────────────────────────────────────────────────────
# train_one_epoch / evaluate
# ──────────────────────────────────────────────────────────────────────────
def test_training_reduces_validation_loss():
    torch.manual_seed(0)
    states, actions, ep_ends = impl.generate_demonstrations(n_episodes=60, seed=0)
    norm = impl.Normalizer.from_data(states, actions)
    chunk_size = 4
    ds = impl.ChunkDataset(states, actions, ep_ends, chunk_size, normalizer=norm)

    n = len(ds)
    n_val = max(1, n // 10)
    items = [ds[i] for i in range(n)]

    def make_loader(items_subset, batch_size=32):
        s = torch.stack([x[0] for x in items_subset])
        a = torch.stack([x[1] for x in items_subset])

        class _L:
            def __iter__(self_inner):
                for start in range(0, len(items_subset), batch_size):
                    yield s[start : start + batch_size], a[start : start + batch_size]

        return _L()

    train_loader = make_loader(items[:-n_val])
    val_loader = make_loader(items[-n_val:])

    device = torch.device("cpu")
    model = impl.ObstaclePolicy(states.shape[1], actions.shape[1], chunk_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)

    val_before = impl.evaluate(model, val_loader, device)
    for _ in range(15):
        impl.train_one_epoch(model, train_loader, optimizer, device)
    val_after = impl.evaluate(model, val_loader, device)

    assert val_after < val_before, f"val loss did not decrease: {val_before} -> {val_after}"


# ──────────────────────────────────────────────────────────────────────────
# temporal_ensemble
# ──────────────────────────────────────────────────────────────────────────
def test_temporal_ensemble_weights_sum_to_one():
    rng = np.random.default_rng(2)
    chunks = rng.normal(size=(6, 3))
    for k in [0.0, 0.1, 1.0, 5.0, 50.0]:
        blended, weights = impl.temporal_ensemble(chunks, k)
        assert abs(weights.sum() - 1.0) < 1e-5
        assert blended.shape == (3,)


def test_temporal_ensemble_uniform_when_k_zero():
    chunks = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    blended, weights = impl.temporal_ensemble(chunks, k=0.0)
    assert np.allclose(weights, np.array([1 / 3, 1 / 3, 1 / 3]), atol=1e-5)
    assert np.allclose(blended, chunks.mean(axis=0), atol=1e-5)


def test_temporal_ensemble_reduces_to_newest_as_k_to_inf():
    chunks = np.array([[5.0, -5.0], [0.0, 0.0], [1.0, 1.0], [2.0, -2.0]])
    blended, weights = impl.temporal_ensemble(chunks, k=500.0)
    # Newest is index 0 -> its weight should dominate almost completely.
    assert weights[0] > 0.999
    assert np.allclose(blended, chunks[0], atol=1e-2)


# ──────────────────────────────────────────────────────────────────────────
# Closed-loop success rate
# ──────────────────────────────────────────────────────────────────────────
def test_closed_loop_success_rate_above_90_percent():
    device = torch.device("cpu")
    model, norm, history = impl.train_point_mass_policy(seed=0)
    assert history["val"][-1] < history["val"][0], "training did not reduce validation loss"

    sr = impl.evaluate_success_rate(model, norm, n_episodes=150, seed=999, device=device)
    assert sr > 0.9, f"closed-loop success rate too low: {sr}"


# ──────────────────────────────────────────────────────────────────────────
# __main__ runner: discover & run every test_* function
# ──────────────────────────────────────────────────────────────────────────
def _discover_tests():
    mod = sys.modules[__name__]
    return [
        (name, obj)
        for name, obj in sorted(vars(mod).items())
        if name.startswith("test_") and callable(obj)
    ]


if __name__ == "__main__":
    print(f"Running tests against implementation: {_IMPL_NAME}\n")
    tests = _discover_tests()
    n_pass = 0
    n_fail = 0
    t_start = time.time()
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            n_fail += 1
            dt = time.time() - t0
            print(f"FAIL {name} ({dt:.2f}s): {type(exc).__name__}: {exc}")
        else:
            n_pass += 1
            dt = time.time() - t0
            print(f"PASS {name} ({dt:.2f}s)")
    total_dt = time.time() - t_start
    print(f"\n{n_pass} passed, {n_fail} failed in {total_dt:.2f}s")
    sys.exit(1 if n_fail else 0)
