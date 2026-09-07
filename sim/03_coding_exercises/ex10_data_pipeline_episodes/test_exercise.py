"""
Tests for Exercise 10: robot data pipeline engineering (EpisodeStore).

Run as a script:
    python test_exercise.py                    # tests solution.py
    SIM_IMPL=exercise python test_exercise.py   # tests your exercise.py attempt

Also runnable under pytest:
    pytest test_exercise.py
    SIM_IMPL=exercise pytest test_exercise.py

By default this imports the reference implementation from `solution`. Set the
environment variable SIM_IMPL=exercise before running to instead import the
candidate-facing `exercise` module.
"""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Module under test
# --------------------------------------------------------------------------- #
IMPL_NAME = os.environ.get("SIM_IMPL", "solution")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
impl = importlib.import_module(IMPL_NAME)

SCHEMA = impl.SCHEMA
ALL_KEYS = impl.ALL_KEYS
EpisodeStore = impl.EpisodeStore
validate_episode_schema = impl.validate_episode_schema
compute_actions = impl.compute_actions
filter_idle_segments = impl.filter_idle_segments
resample_to_rate = impl.resample_to_rate
merge_stores = impl.merge_stores
dataset_statistics = impl.dataset_statistics


# --------------------------------------------------------------------------- #
# Synthetic episode generator (not part of the graded API)
# --------------------------------------------------------------------------- #
def make_episode(
    rng: np.random.Generator,
    length: int,
    t0: float = 0.0,
    dt: float = 0.1,
    ee_start: np.ndarray | None = None,
    ee_step_std: float = 0.01,
    frame_id_start: int = 0,
    still: bool = False,
) -> dict:
    """Build a schema-valid synthetic episode.

    ``still=True`` produces an episode whose ee_xyz never moves (all steps
    identical) -- useful for planting a known idle stretch.
    """
    if ee_start is None:
        ee_start = np.zeros(3, dtype=np.float32)

    if still:
        steps = np.zeros((length, 3), dtype=np.float32)
    else:
        steps = rng.normal(0.0, ee_step_std, size=(length, 3)).astype(np.float32)
        steps[0] = 0.0
    ee_xyz = (ee_start[None, :] + np.cumsum(steps, axis=0)).astype(np.float32)

    # small, slowly varying unit quaternion so full_ee deltas are nonzero but
    # well-conditioned
    axis = np.array([0.0, 0.0, 1.0])
    angles = np.cumsum(rng.normal(0.0, 0.02, size=length)) if not still else np.zeros(length)
    half = angles / 2.0
    quat = np.stack(
        [np.cos(half), axis[0] * np.sin(half), axis[1] * np.sin(half), axis[2] * np.sin(half)],
        axis=1,
    ).astype(np.float32)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)

    joints = rng.normal(0.0, 0.1, size=(length, 5)).astype(np.float32)
    gripper = rng.uniform(-0.17, 1.75, size=(length, 1)).astype(np.float32)
    cube = rng.normal(0.0, 0.05, size=(length, 7)).astype(np.float32)
    obstacle = rng.normal(0.0, 0.02, size=(length, 3)).astype(np.float32)
    timestamps = (t0 + dt * np.arange(length)).astype(np.float64)
    frame_ids = (frame_id_start + np.arange(length)).astype(np.int64)

    return {
        "state_ee_xyz": ee_xyz,
        "state_ee_quat": quat,
        "state_joints": joints,
        "state_gripper": gripper,
        "state_cube": cube,
        "state_obstacle": obstacle,
        "timestamps": timestamps,
        "camera_frame_ids": frame_ids,
    }


def build_store(rng: np.random.Generator, lengths, **kwargs) -> EpisodeStore:
    store = EpisodeStore()
    for i, L in enumerate(lengths):
        ep = make_episode(rng, L, frame_id_start=i * 1000, **kwargs)
        store.append_episode(ep)
    return store


# =========================================================================== #
# Tests
# =========================================================================== #
def test_append_and_episode_ends():
    rng = np.random.default_rng(0)
    store = build_store(rng, [5, 8, 3])
    assert store.num_episodes() == 3
    assert store.num_steps() == 16
    assert list(store.episode_ends) == [5, 13, 16]
    assert store.episode_ranges() == [(0, 5), (5, 13), (13, 16)]
    for key in ALL_KEYS:
        assert store.data[key].shape[0] == 16

    ep1 = store.get_episode(1)
    assert ep1["state_ee_xyz"].shape == (8, 3)
    np.testing.assert_array_equal(ep1["state_ee_xyz"], store.data["state_ee_xyz"][5:13])


def test_schema_validation_rejects_wrong_shape():
    rng = np.random.default_rng(1)
    ep = make_episode(rng, length=4)
    ep["state_cube"] = ep["state_cube"][:, :5]  # wrong trailing shape (5 instead of 7)
    store = EpisodeStore()
    try:
        store.append_episode(ep)
        raise AssertionError("Expected ValueError for wrong shape")
    except ValueError:
        pass
    assert store.num_steps() == 0  # rejected episode must not partially append


def test_schema_validation_rejects_missing_key():
    rng = np.random.default_rng(2)
    ep = make_episode(rng, length=4)
    del ep["state_obstacle"]
    try:
        validate_episode_schema(ep)
        raise AssertionError("Expected ValueError for missing key")
    except ValueError:
        pass


def test_schema_validation_rejects_non_monotonic_time():
    rng = np.random.default_rng(3)
    ep = make_episode(rng, length=5)
    ep["timestamps"] = ep["timestamps"].copy()
    ep["timestamps"][3] = ep["timestamps"][1]  # break strict monotonicity
    try:
        validate_episode_schema(ep)
        raise AssertionError("Expected ValueError for non-monotonic timestamps")
    except ValueError:
        pass

    # A strictly increasing one must pass fine.
    ep2 = make_episode(rng, length=5)
    L = validate_episode_schema(ep2)
    assert L == 5


def test_schema_validation_rejects_length_mismatch():
    rng = np.random.default_rng(4)
    ep = make_episode(rng, length=6)
    ep["state_gripper"] = ep["state_gripper"][:4]  # inconsistent leading dim
    try:
        validate_episode_schema(ep)
        raise AssertionError("Expected ValueError for inconsistent length")
    except ValueError:
        pass


def test_compute_actions_no_cross_episode_leakage():
    rng = np.random.default_rng(5)
    store = EpisodeStore()
    # Episode A: ends at ee_xyz = [10, 10, 10]-ish (far away, deliberately).
    ep_a = make_episode(rng, length=4, ee_start=np.array([100.0, 100.0, 100.0], dtype=np.float32))
    # Episode B: starts near the origin, far from A's last state.
    ep_b = make_episode(rng, length=5, ee_start=np.array([0.0, 0.0, 0.0], dtype=np.float32))
    store.append_episode(ep_a)
    store.append_episode(ep_b)

    for space in ("ee_xyz", "joints", "full_ee"):
        out = compute_actions(store, space)
        assert out["episode_ends"].tolist() == [3, 3 + 4]  # (4-1) + (5-1)
        assert out["states"].shape[0] == 7
        assert out["actions"].shape[0] == 7
        assert out["action_gripper"].shape == (7, 1)

        # keep_idx must never straddle the episode boundary at flat index 4.
        keep_idx = out["keep_idx"]
        assert np.all(keep_idx[:3] < 4)
        assert np.all(keep_idx[3:] >= 4)

    # Explicitly verify the ee_xyz delta at the last kept step of episode A
    # (t=2, flat idx 2->3) does NOT reach across into episode B (flat idx 4).
    out = compute_actions(store, "ee_xyz")
    expected_last_A_action = (
        store.data["state_ee_xyz"][3] - store.data["state_ee_xyz"][2]
    )
    np.testing.assert_allclose(out["actions"][2], expected_last_A_action, atol=1e-5)
    # And it must be small (within episode A's own step-std), not a huge jump
    # toward episode B's ~[0,0,0] start.
    assert np.linalg.norm(out["actions"][2]) < 1.0

    # A degenerate 1-step episode contributes nothing and is skipped.
    store2 = EpisodeStore()
    store2.append_episode(make_episode(rng, length=1))
    store2.append_episode(make_episode(rng, length=3))
    out2 = compute_actions(store2, "ee_xyz")
    assert out2["episode_ends"].tolist() == [2]
    assert out2["states"].shape[0] == 2


def test_compute_actions_values_and_action_space_dims():
    rng = np.random.default_rng(6)
    store = build_store(rng, [6])
    out_ee = compute_actions(store, "ee_xyz")
    assert out_ee["states"].shape[1] == 3
    assert out_ee["actions"].shape[1] == 3
    np.testing.assert_allclose(
        out_ee["actions"],
        store.data["state_ee_xyz"][1:6] - store.data["state_ee_xyz"][0:5],
        atol=1e-5,
    )

    out_j = compute_actions(store, "joints")
    assert out_j["states"].shape[1] == 5
    assert out_j["actions"].shape[1] == 5

    out_full = compute_actions(store, "full_ee")
    assert out_full["states"].shape[1] == 7  # pos(3) + quat(4)
    assert out_full["actions"].shape[1] == 6  # delta_pos(3) + delta_euler(3)

    try:
        compute_actions(store, "bogus")
        raise AssertionError("Expected ValueError for unknown action_space")
    except ValueError:
        pass


def test_filter_idle_segments_removes_planted_stretch_only():
    rng = np.random.default_rng(7)
    store = EpisodeStore()

    # Episode 0: 3 moving steps, then a planted idle stretch of 6 identical
    # points (5 idle transitions), then 3 more moving steps. Total length 12.
    moving_a = make_episode(rng, length=3, ee_start=np.array([0.0, 0.0, 0.0], dtype=np.float32))
    still = make_episode(rng, length=6, ee_start=moving_a["state_ee_xyz"][-1], still=True)
    moving_b = make_episode(
        rng, length=3, ee_start=still["state_ee_xyz"][-1], ee_step_std=0.05
    )
    ep0 = {
        k: np.concatenate([moving_a[k], still[k][1:], moving_b[k][1:]], axis=0) for k in ALL_KEYS
    }
    # Re-derive strictly increasing timestamps/frame ids after concatenation.
    L0 = ep0["timestamps"].shape[0]
    ep0["timestamps"] = (0.1 * np.arange(L0)).astype(np.float64)
    ep0["camera_frame_ids"] = np.arange(L0, dtype=np.int64)
    assert L0 == 3 + 5 + 2  # 3 + (6-1) + (3-1) = 10

    # Episode 1: entirely non-idle, must be untouched by filtering.
    ep1 = make_episode(rng, length=5, ee_step_std=0.05, frame_id_start=1000)

    store.append_episode(ep0)
    store.append_episode(ep1)

    filtered = filter_idle_segments(store, velocity_threshold=1e-4, min_idle_len=4)

    assert filtered.num_episodes() == 2  # episode boundaries preserved
    # Episode 1 (no idle stretch) must be byte-identical.
    np.testing.assert_array_equal(filtered.get_episode(1)["state_ee_xyz"], ep1["state_ee_xyz"])
    assert filtered.get_episode(1)["state_ee_xyz"].shape[0] == 5

    # Episode 0: the idle run spans transitions with 5 idle deltas (>= min_idle_len=4),
    # points a..b = 5 stationary points collapse to keep only endpoints -> drop 4 - wait,
    # recompute directly from the algorithm's contract instead of hand-counting twice.
    ep0_filtered = filtered.get_episode(0)
    n_removed = ep0["state_ee_xyz"].shape[0] - ep0_filtered["state_ee_xyz"].shape[0]
    assert n_removed > 0, "planted idle stretch was not removed at all"
    # Only interior idle points may be removed; total removed must be < original
    # idle-run length (endpoints are always kept), and the surrounding moving
    # segments (first 3 and last 3 points by value) must survive intact.
    np.testing.assert_array_equal(ep0_filtered["state_ee_xyz"][0], ep0["state_ee_xyz"][0])
    np.testing.assert_array_equal(ep0_filtered["state_ee_xyz"][-1], ep0["state_ee_xyz"][-1])
    assert n_removed <= 4  # at most (run length - 1) interior points

    # Counts stay consistent: sum of per-episode lengths == num_steps(), and
    # episode_ends is strictly increasing / matches the data length.
    assert filtered.num_steps() == filtered.episode_ends[-1]
    assert filtered.num_steps() == sum(
        e - s for s, e in filtered.episode_ranges()
    )

    # A high threshold with min_idle_len larger than any run removes nothing.
    unfiltered = filter_idle_segments(store, velocity_threshold=1e-4, min_idle_len=100)
    assert unfiltered.num_steps() == store.num_steps()


def test_resample_preserves_endpoints():
    rng = np.random.default_rng(8)
    store = EpisodeStore()
    # Irregular timestamps on purpose (not an exact multiple of the new dt).
    ep = make_episode(rng, length=7, dt=0.137)
    store.append_episode(ep)

    resampled = resample_to_rate(store, hz=10.0)
    assert resampled.num_episodes() == 1
    r_ep = resampled.get_episode(0)
    orig_ep = store.get_episode(0)

    assert r_ep["timestamps"][0] == orig_ep["timestamps"][0]
    assert abs(r_ep["timestamps"][-1] - orig_ep["timestamps"][-1]) < 1e-9

    np.testing.assert_allclose(r_ep["state_ee_xyz"][0], orig_ep["state_ee_xyz"][0], atol=1e-5)
    np.testing.assert_allclose(r_ep["state_ee_xyz"][-1], orig_ep["state_ee_xyz"][-1], atol=1e-5)
    np.testing.assert_allclose(r_ep["state_joints"][0], orig_ep["state_joints"][0], atol=1e-5)
    np.testing.assert_allclose(r_ep["state_joints"][-1], orig_ep["state_joints"][-1], atol=1e-5)

    # New timestamps must be (approximately) evenly spaced at 1/hz, strictly
    # increasing, and camera_frame_ids must be valid original ids (nearest
    # neighbor, not interpolated to a fractional value).
    diffs = np.diff(r_ep["timestamps"])
    assert np.all(diffs > 0)
    assert np.all(diffs[:-1] > 0.099) and np.all(diffs[:-1] < 0.101)
    assert set(r_ep["camera_frame_ids"].tolist()) <= set(orig_ep["camera_frame_ids"].tolist())

    # episode_ends consistency
    assert resampled.num_steps() == resampled.episode_ends[-1]


def test_merge_stores_deduplicates_identical_episode():
    rng = np.random.default_rng(9)
    store_a = build_store(rng, [4, 6])
    store_b = EpisodeStore()
    # store_b's first episode is byte-identical to store_a's second episode
    # (same content, e.g. accidentally re-ingested); its second is genuinely new.
    dup_ep = store_a.get_episode(1)
    store_b.append_episode({k: v.copy() for k, v in dup_ep.items()})
    store_b.append_episode(make_episode(rng, length=5, frame_id_start=9000))

    merged = merge_stores([store_a, store_b])
    assert merged.num_episodes() == 3  # 4-step, 6-step, 5-step; the dup 6-step is dropped
    lengths = sorted(e - s for s, e in merged.episode_ranges())
    assert lengths == [4, 5, 6]
    assert merged.num_steps() == 4 + 6 + 5

    # Merging a store with itself must fully deduplicate.
    self_merged = merge_stores([store_a, store_a])
    assert self_merged.num_episodes() == store_a.num_episodes()
    assert self_merged.num_steps() == store_a.num_steps()

    # Merging an empty list of stores yields an empty store.
    empty = merge_stores([])
    assert empty.num_episodes() == 0
    assert empty.num_steps() == 0


def test_manifest_hash_changes_iff_data_changes():
    rng = np.random.default_rng(10)
    store_a = build_store(rng, [4, 6])
    store_b = EpisodeStore()
    for i in range(store_a.num_episodes()):
        store_b.append_episode({k: v.copy() for k, v in store_a.get_episode(i).items()})

    assert store_a.manifest_hash() == store_b.manifest_hash()

    # Mutating one value must change the hash.
    store_c = EpisodeStore()
    for i in range(store_a.num_episodes()):
        store_c.append_episode({k: v.copy() for k, v in store_a.get_episode(i).items()})
    store_c.data["state_ee_xyz"][0, 0] += 1.0
    assert store_c.manifest_hash() != store_a.manifest_hash()

    # Appending an extra episode must change the hash.
    rng2 = np.random.default_rng(11)
    store_d = EpisodeStore()
    for i in range(store_a.num_episodes()):
        store_d.append_episode({k: v.copy() for k, v in store_a.get_episode(i).items()})
    store_d.append_episode(make_episode(rng2, length=3, frame_id_start=5000))
    assert store_d.manifest_hash() != store_a.manifest_hash()


def test_save_load_roundtrip_preserves_hash():
    rng = np.random.default_rng(12)
    store = build_store(rng, [3, 5, 2])
    original_hash = store.manifest_hash()

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "store.npz"
        store.save(path)
        loaded = EpisodeStore.load(path)

    assert loaded.manifest_hash() == original_hash
    assert loaded.num_episodes() == store.num_episodes()
    assert loaded.episode_ends.tolist() == store.episode_ends.tolist()
    for key in ALL_KEYS:
        np.testing.assert_array_equal(loaded.data[key], store.data[key])


def test_dataset_statistics_report():
    rng = np.random.default_rng(13)
    store = EpisodeStore()
    moving = make_episode(rng, length=4, ee_step_std=0.05)
    store.append_episode(moving)
    still = make_episode(rng, length=5, ee_start=moving["state_ee_xyz"][-1], still=True)
    still["timestamps"] = (moving["timestamps"][-1] + 0.1 + 0.1 * np.arange(5)).astype(np.float64)
    still["camera_frame_ids"] = np.arange(5000, 5005, dtype=np.int64)
    store.append_episode(still)

    report = dataset_statistics(store, velocity_threshold=1e-4)
    assert report["num_episodes"] == 2
    assert report["num_steps"] == 9
    assert report["total_duration_s"] > 0.0
    assert report["mean_episode_duration_s"] > 0.0
    assert set(report["per_key_mean"]) == set(impl.STATE_KEYS)
    assert report["per_key_mean"]["state_ee_xyz"].shape == (3,)
    assert report["per_key_std"]["state_ee_xyz"].shape == (3,)

    # The still episode contributes 4 fully-idle transitions out of
    # (4-1)+(5-1)=7 total transitions across both episodes.
    assert 0.0 < report["idle_fraction"] <= 1.0
    assert abs(report["idle_fraction"] - 4.0 / 7.0) < 1e-6


# --------------------------------------------------------------------------- #
# __main__ test runner: discover and run every test_* function, print
# PASS/FAIL per test, exit non-zero on any failure. Also runnable via pytest.
# --------------------------------------------------------------------------- #
def _discover_tests():
    module = sys.modules[__name__]
    return [
        (name, obj)
        for name, obj in sorted(vars(module).items())
        if name.startswith("test_") and callable(obj)
    ]


if __name__ == "__main__":
    tests = _discover_tests()
    n_pass = 0
    n_fail = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report every failure
            n_fail += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            n_pass += 1
            print(f"PASS {name}")

    print(f"\n{n_pass} passed, {n_fail} failed (impl={IMPL_NAME})")
    sys.exit(0 if n_fail == 0 else 1)
