"""Tests for ex08_data_valuation_curation.

Runnable both ways:
    python test_exercise.py                    # tests solution.py
    SIM_IMPL=exercise python test_exercise.py   # tests your exercise.py attempt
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

_IMPL_NAME = "exercise" if os.environ.get("SIM_IMPL") == "exercise" else "solution"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
impl = importlib.import_module(_IMPL_NAME)


# ──────────────────────────────────────────────────────────────────────────
# Shared fixture (fixed seed -- empirically verified to give clean
# near-duplicate groups and unambiguous top-10% value rankings)
# ──────────────────────────────────────────────────────────────────────────
DATASET_SEED = 0
DUP_COSINE_THRESHOLD = 0.999


def _dataset():
    return impl.generate_synthetic_dataset(seed=DATASET_SEED)


# ──────────────────────────────────────────────────────────────────────────
# diversity_score
# ──────────────────────────────────────────────────────────────────────────
def test_diversity_higher_for_spread_than_clustered():
    rng = np.random.default_rng(0)
    clustered = rng.normal(loc=np.array([1.0, 1.0, 1.0]), scale=0.01, size=(30, 3))
    spread = rng.normal(loc=0.0, scale=1.0, size=(30, 3))

    d_clustered = impl.diversity_score(clustered)
    d_spread = impl.diversity_score(spread)

    assert d_spread.mean_pairwise_distance > d_clustered.mean_pairwise_distance
    assert d_spread.vendi_score > d_clustered.vendi_score
    # A tightly clustered set should be close to "1 effective sample".
    assert d_clustered.vendi_score < 1.5


def test_vendi_score_bounds():
    rng = np.random.default_rng(1)
    identical = np.tile(rng.normal(size=(1, 4)), (10, 1))
    vs_identical = impl.vendi_score(identical)
    assert abs(vs_identical - 1.0) < 1e-3

    orthogonal = np.eye(5)
    vs_orthogonal = impl.vendi_score(orthogonal)
    assert abs(vs_orthogonal - 5.0) < 1e-3


def test_mean_pairwise_distance_simple():
    # Three points on a line: 0, 1, 3 -> pairwise dists 1, 3, 2 -> mean = 2.
    pts = np.array([[0.0], [1.0], [3.0]])
    assert abs(impl.mean_pairwise_distance(pts) - 2.0) < 1e-9


# ──────────────────────────────────────────────────────────────────────────
# coverage
# ──────────────────────────────────────────────────────────────────────────
def test_coverage_is_one_when_target_is_subset_of_dataset():
    ds = _dataset()
    target = ds.embeddings[[0, 5, 10, 20]]
    cov = impl.coverage(ds.embeddings, target, radius=1e-9)
    assert cov == 1.0


def test_coverage_partial_and_zero():
    dataset_emb = np.array([[0.0, 0.0]])
    target_emb = np.array([[0.0, 0.0], [0.05, 0.0], [10.0, 10.0]])
    cov = impl.coverage(dataset_emb, target_emb, radius=0.1)
    assert abs(cov - (2.0 / 3.0)) < 1e-9

    cov_zero = impl.coverage(dataset_emb, target_emb, radius=0.0)
    assert abs(cov_zero - (1.0 / 3.0)) < 1e-9


# ──────────────────────────────────────────────────────────────────────────
# find_near_duplicates / redundancy_fraction
# ──────────────────────────────────────────────────────────────────────────
def test_duplicates_found_exactly():
    ds = _dataset()
    groups = impl.find_near_duplicates(ds.embeddings, DUP_COSINE_THRESHOLD)

    # Exactly 4 planted clusters of size 5 each, by construction.
    sizes = sorted(len(g) for g in groups)
    assert sizes == [5, 5, 5, 5], f"unexpected group sizes: {sizes}"

    found = set()
    for g in groups:
        found.update(g)
        cluster_ids_in_group = set(int(ds.cluster_id[i]) for i in g)
        assert len(cluster_ids_in_group) == 1, "a group must not mix two planted clusters"
        assert next(iter(cluster_ids_in_group)) != -1, "a group must not include non-duplicate episodes"

    expected = set(np.where(ds.cluster_id >= 0)[0].tolist())
    assert found == expected, "found duplicate indices must exactly match the planted cluster members"

    # No rare episode should ever be flagged as a near-duplicate of anything.
    rare_idx = set(np.where(ds.is_rare_high_value)[0].tolist())
    assert found.isdisjoint(rare_idx)


def test_redundancy_fraction_matches_groups():
    ds = _dataset()
    n = ds.embeddings.shape[0]
    groups = impl.find_near_duplicates(ds.embeddings, DUP_COSINE_THRESHOLD)
    expected = sum(len(g) - 1 for g in groups) / n
    assert abs(impl.redundancy_fraction(ds.embeddings, DUP_COSINE_THRESHOLD) - expected) < 1e-9
    # 16 extra copies (4 clusters x 4 extras) out of 50 episodes.
    assert abs(expected - 16 / 50) < 1e-9


def test_no_duplicates_below_threshold_on_random_data():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(20, 5))
    groups = impl.find_near_duplicates(x, cosine_threshold=0.999999)
    assert groups == []
    assert impl.redundancy_fraction(x, cosine_threshold=0.999999) == 0.0


# ──────────────────────────────────────────────────────────────────────────
# k_center_greedy
# ──────────────────────────────────────────────────────────────────────────
def test_k_center_greedy_covers_all_well_separated_blobs():
    rng = np.random.default_rng(42)
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    points, labels = [], []
    for i, c in enumerate(centers):
        pts = c + rng.normal(scale=0.3, size=(8, 2))
        points.append(pts)
        labels += [i] * 8
    points = np.vstack(points)
    labels = np.array(labels)

    for kc_seed in range(4):
        selected = impl.k_center_greedy(points, k=4, seed=kc_seed)
        assert len(selected) == 4
        assert len(set(selected)) == 4, "k-center must not repeat an index"
        covered = set(labels[i] for i in selected)
        assert covered == {0, 1, 2, 3}, f"seed {kc_seed}: missing blob(s), covered={covered}"


def test_k_center_greedy_k_geq_n_returns_everything():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(6, 3))
    selected = impl.k_center_greedy(x, k=10, seed=0)
    assert sorted(selected) == list(range(6))


def test_k_center_greedy_no_duplicate_indices():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(30, 4))
    selected = impl.k_center_greedy(x, k=12, seed=1)
    assert len(selected) == 12
    assert len(set(selected)) == 12


# ──────────────────────────────────────────────────────────────────────────
# ridge_fit / ridge_predict
# ──────────────────────────────────────────────────────────────────────────
def test_ridge_fit_recovers_linear_relationship_at_low_lambda():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(200, 3))
    w_true = np.array([1.5, -2.0, 0.5])
    y = x @ w_true + 3.0  # bias = 3.0, no noise
    w = impl.ridge_fit(x, y, ridge_lambda=1e-6)
    pred = impl.ridge_predict(x, w)
    assert np.allclose(pred, y, atol=1e-2)
    assert np.allclose(w[:3], w_true, atol=1e-2)
    assert abs(w[-1] - 3.0) < 1e-2


def test_ridge_fit_shrinks_toward_zero_as_lambda_grows():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(50, 4))
    y = x @ np.array([2.0, -1.0, 0.5, 0.5]) + rng.normal(scale=0.1, size=50)
    w_small = impl.ridge_fit(x, y, ridge_lambda=1e-3)
    w_large = impl.ridge_fit(x, y, ridge_lambda=1e4)
    assert np.linalg.norm(w_large[:-1]) < np.linalg.norm(w_small[:-1])


# ──────────────────────────────────────────────────────────────────────────
# loo_value_ridge -- planted rare episodes must rank in the top 10%
# ──────────────────────────────────────────────────────────────────────────
def test_loo_value_ranks_rare_episodes_in_top_10_percent():
    ds = _dataset()
    n = ds.embeddings.shape[0]
    values = impl.loo_value_ridge(
        ds.embeddings, ds.targets, ds.probe_embeddings, ds.probe_targets, ridge_lambda=1.0
    )
    assert values.shape == (n,)

    top_k = max(1, n // 10)
    order = np.argsort(-values)
    top_set = set(order[:top_k].tolist())
    rare_idx = set(np.where(ds.is_rare_high_value)[0].tolist())

    assert rare_idx.issubset(top_set), (
        f"rare episodes {rare_idx} not all in top {top_k} by LOO value; "
        f"top set was {top_set}, rare values were {values[list(rare_idx)]}"
    )
    # And their raw values should be clearly positive (removing them hurts).
    assert np.all(values[list(rare_idx)] > 0)


def test_loo_value_near_duplicate_is_low():
    # Removing one member of a 5-way near-duplicate cluster should barely
    # move the probe loss -- the other four members still carry the signal.
    ds = _dataset()
    values = impl.loo_value_ridge(
        ds.embeddings, ds.targets, ds.probe_embeddings, ds.probe_targets, ridge_lambda=1.0
    )
    dup_idx = np.where(ds.cluster_id >= 0)[0]
    rare_idx = np.where(ds.is_rare_high_value)[0]
    assert np.median(values[dup_idx]) < np.median(values[rare_idx])


# ──────────────────────────────────────────────────────────────────────────
# LinearProbe / train_linear_probe_with_checkpoints / tracin_influence
# ──────────────────────────────────────────────────────────────────────────
def test_linear_probe_forward_shape():
    import torch

    model = impl.LinearProbe(dim=5)
    x = torch.randn(7, 5)
    out = model(x)
    assert out.shape == (7,)


def test_train_linear_probe_reduces_loss_and_returns_checkpoints():
    ds = _dataset()
    model, checkpoints, lr = impl.train_linear_probe_with_checkpoints(
        ds.embeddings, ds.targets, lr=0.05, epochs=80, n_checkpoints=4, seed=0
    )
    assert lr == 0.05
    assert len(checkpoints) == 4

    import torch

    x_t = torch.tensor(ds.embeddings, dtype=torch.float32)
    y_t = torch.tensor(ds.targets, dtype=torch.float32)

    model.load_state_dict(checkpoints[0])
    with torch.no_grad():
        loss_first = float((((model(x_t) - y_t)) ** 2).mean())

    model.load_state_dict(checkpoints[-1])
    with torch.no_grad():
        loss_last_ckpt = float((((model(x_t) - y_t)) ** 2).mean())

    with torch.no_grad():
        loss_final = float((((model(x_t) - y_t)) ** 2).mean())

    assert loss_last_ckpt < loss_first
    assert loss_final <= loss_last_ckpt + 1e-6


def test_tracin_influence_ranks_rare_episodes_in_top_10_percent():
    ds = _dataset()
    n = ds.embeddings.shape[0]
    model, checkpoints, lr = impl.train_linear_probe_with_checkpoints(
        ds.embeddings, ds.targets, lr=0.05, epochs=80, n_checkpoints=4, seed=0
    )
    values = impl.tracin_influence(
        checkpoints, lr, ds.embeddings, ds.targets, ds.probe_embeddings, ds.probe_targets
    )
    assert values.shape == (n,)

    top_k = max(1, n // 10)
    order = np.argsort(-values)
    top_set = set(order[:top_k].tolist())
    rare_idx = set(np.where(ds.is_rare_high_value)[0].tolist())

    assert rare_idx.issubset(top_set), (
        f"rare episodes {rare_idx} not all in top {top_k} by TracIn value; "
        f"top set was {top_set}, rare values were {values[list(rare_idx)]}"
    )


# ──────────────────────────────────────────────────────────────────────────
# active_learning_acquisition / select_next_batch
# ──────────────────────────────────────────────────────────────────────────
def test_acquisition_pure_uncertainty_when_diversity_weight_zero():
    rng = np.random.default_rng(8)
    cand = rng.normal(size=(10, 3))
    selected = np.zeros((0, 3))
    uncertainty = np.arange(10, dtype=float)  # strictly increasing

    scores = impl.active_learning_acquisition(uncertainty, cand, selected, diversity_weight=0.0)
    assert np.argmax(scores) == 9  # highest uncertainty wins outright


def test_acquisition_diversity_prefers_far_points_when_selected_nonempty():
    cand = np.array([[0.0, 0.0], [0.01, 0.0], [5.0, 5.0]])
    selected = np.array([[0.0, 0.0]])
    uncertainty = np.zeros(3)  # no uncertainty signal at all

    scores = impl.active_learning_acquisition(uncertainty, cand, selected, diversity_weight=1.0)
    assert np.argmax(scores) == 2  # farthest from the already-selected point


def test_select_next_batch_returns_distinct_indices_and_respects_size():
    rng = np.random.default_rng(9)
    cand = rng.normal(size=(15, 4))
    uncertainty = rng.uniform(size=15)
    selected = np.zeros((0, 4))

    batch = impl.select_next_batch(uncertainty, cand, selected, batch_size=5, diversity_weight=0.5)
    assert len(batch) == 5
    assert len(set(batch)) == 5
    assert all(0 <= i < 15 for i in batch)


def test_select_next_batch_diversity_only_spreads_across_blobs():
    rng = np.random.default_rng(10)
    centers = np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 20.0]])
    pts, labels = [], []
    for i, c in enumerate(centers):
        p = c + rng.normal(scale=0.2, size=(5, 2))
        pts.append(p)
        labels += [i] * 5
    pts = np.vstack(pts)
    labels = np.array(labels)
    uncertainty = np.zeros(15)

    batch = impl.select_next_batch(uncertainty, pts, np.zeros((0, 2)), batch_size=3, diversity_weight=1.0)
    assert set(labels[i] for i in batch) == {0, 1, 2}


# ──────────────────────────────────────────────────────────────────────────
# curate
# ──────────────────────────────────────────────────────────────────────────
def test_curate_returns_one_decision_per_episode_in_order():
    ds = _dataset()
    n = ds.embeddings.shape[0]
    decisions = impl.curate(ds, budget=n, cosine_threshold=DUP_COSINE_THRESHOLD, seed=0)
    assert len(decisions) == n
    assert [d.episode_id for d in decisions] == ds.episode_ids
    for d in decisions:
        assert isinstance(d.justification, str) and len(d.justification) > 0


def test_curate_dedup_only_keeps_one_exemplar_per_cluster():
    ds = _dataset()
    n = ds.embeddings.shape[0]
    n_dup_extra = sum(len(g) - 1 for g in impl.find_near_duplicates(ds.embeddings, DUP_COSINE_THRESHOLD))
    budget = n - n_dup_extra  # exactly enough to keep one exemplar per cluster + everything else

    decisions = impl.curate(ds, budget=budget, cosine_threshold=DUP_COSINE_THRESHOLD, seed=0)
    kept = [i for i, d in enumerate(decisions) if d.keep]
    discarded = [i for i, d in enumerate(decisions) if not d.keep]

    assert len(kept) == budget
    assert len(discarded) == n_dup_extra
    # Every discarded episode must be a duplicate-cluster member.
    assert all(ds.cluster_id[i] >= 0 for i in discarded)
    # Every rare episode must survive (it's never a duplicate).
    rare_idx = set(np.where(ds.is_rare_high_value)[0].tolist())
    assert rare_idx.issubset(set(kept))


def test_curate_budget_geq_pool_keeps_every_non_duplicate():
    # A budget at least as large as the de-duplicated pool should discard
    # *only* the redundant duplicate-cluster members -- de-dup always runs
    # regardless of how generous the budget is, since it's free.
    ds = _dataset()
    n = ds.embeddings.shape[0]
    decisions = impl.curate(ds, budget=n * 2, cosine_threshold=DUP_COSINE_THRESHOLD, seed=0)
    for i, d in enumerate(decisions):
        if ds.cluster_id[i] < 0:
            assert d.keep, f"non-duplicate episode {i} was discarded despite an ample budget"
    kept = sum(d.keep for d in decisions)
    n_dup_extra = sum(len(g) - 1 for g in impl.find_near_duplicates(ds.embeddings, DUP_COSINE_THRESHOLD))
    assert kept == n - n_dup_extra


def test_curate_discards_hurt_less_than_random_removal():
    """The core end-to-end claim: curate()'s discard set is safer to remove
    than a random same-size discard set, judged by a proxy ridge-regression
    eval loss on the probe set."""
    ds = _dataset()
    n = ds.embeddings.shape[0]
    n_dup_extra = sum(len(g) - 1 for g in impl.find_near_duplicates(ds.embeddings, DUP_COSINE_THRESHOLD))
    budget = n - n_dup_extra

    decisions = impl.curate(ds, budget=budget, cosine_threshold=DUP_COSINE_THRESHOLD, seed=0)
    discard_idx = [i for i, d in enumerate(decisions) if not d.keep]
    assert len(discard_idx) == n_dup_extra

    def eval_loss(remove_idx):
        mask = np.ones(n, dtype=bool)
        mask[remove_idx] = False
        w = impl.ridge_fit(ds.embeddings[mask], ds.targets[mask], ridge_lambda=1.0)
        pred = impl.ridge_predict(ds.probe_embeddings, w)
        return float(np.mean((pred - ds.probe_targets) ** 2))

    loss_full = eval_loss([])
    loss_curated = eval_loss(discard_idx)

    rng = np.random.default_rng(123)
    random_losses = [
        eval_loss(rng.choice(n, size=len(discard_idx), replace=False)) for _ in range(20)
    ]
    mean_random_loss = float(np.mean(random_losses))

    tol = 0.1  # curated removal should stay close to the full-data loss
    assert loss_curated <= loss_full + tol, f"curated removal hurt too much: {loss_curated} vs {loss_full}"
    assert loss_curated < mean_random_loss, (
        f"curated removal ({loss_curated}) should hurt less than the mean random "
        f"removal ({mean_random_loss}) of the same size"
    )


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
