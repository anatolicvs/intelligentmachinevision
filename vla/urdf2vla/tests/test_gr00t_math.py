"""gr00t_math.py: flow matching of the GR00T N1.7 action head and the release-timing rule of the data gate."""
import os
from pathlib import Path

import numpy as np
import pytest

from vla.urdf2vla import gr00t_math as G


def test_time_distribution_prefers_noise():
    t = G.sample_time(np.random.default_rng(0), 200_000)
    assert 0.0 <= t.min() and t.max() <= G.NOISE_S
    # mean of Beta(1.5, 1) is 0.6, so the mean of t is 0.4 * 0.999
    assert abs(t.mean() - 0.4 * G.NOISE_S) < 0.003
    assert (t < 0.5).mean() > 0.6  # more training samples in the noisy half
    b = G.time_bucket(t)
    assert b.min() >= 0 and b.max() <= G.NUM_TIMESTEP_BUCKETS - 1


def test_training_pair_is_a_straight_line():
    rng = np.random.default_rng(1)
    a, n = rng.normal(size=(3, 40, 8)), rng.normal(size=(3, 40, 8))
    x0, v = G.training_pair(a, n, np.zeros(3))
    x1, _ = G.training_pair(a, n, np.ones(3))
    np.testing.assert_allclose(x0, n)
    np.testing.assert_allclose(x1, a)
    xh, _ = G.training_pair(a, n, np.full(3, 0.5))
    np.testing.assert_allclose(x1 - xh, 0.5 * v)  # constant velocity actions - noise


@pytest.mark.parametrize("steps", [1, 4, 10])
def test_euler_reaches_the_chunk_with_the_true_velocity(steps):
    rng = np.random.default_rng(2)
    a, n = rng.normal(size=(1, 40, 8)), rng.normal(size=(1, 40, 8))
    # on the straight path the velocity is (a - x) / (1 - t): Euler is exact for any number of steps
    out = G.euler_sample(lambda x, t: (a - x) / (1.0 - t), n, steps)
    assert np.abs(out - a).max() < 1e-12


def test_euler_with_an_averaged_velocity_lands_between_two_modes():
    # Two equally likely chunks (+1, -1). A network that sees only x and t learns their average velocity at t = 0.
    # One Euler step then lands at the mean (0), which is neither chunk: this is why GR00T runs 4 steps.
    n = np.zeros((1, 1, 1))
    one = G.euler_sample(lambda x, t: np.zeros_like(x) if t == 0 else np.sign(x) - x, n, 1)
    assert float(one.squeeze()) == 0.0


def test_release_rule_matches_upstream_gripper_timing():
    ep = pytest.importorskip("urdf2vla.gr00t.episodes")
    rng = np.random.default_rng(3)
    for _ in range(300):
        n = int(rng.integers(60, 260))
        c = int(rng.integers(1, n))
        g = np.r_[np.zeros(c), np.ones(n - c)]
        for horizon in (16, 40):
            for padded in (False, True):
                up = ep.gripper_timing([g], horizon, padded)
                assert up["ok"] == G.release_learnable(n, G.last_change(g), horizon, padded)


def test_upstream_story_droid_needs_hold_tail():
    # DEVELOPMENT.md: the scripted demo ends 13 steps after the gripper opens; DROID horizon 40, 16 executed steps
    n = 200
    c = n - 1 - 13
    assert G.release_learnable(n, c, horizon=16, padded=False)  # native layout: learnable even without padding
    assert not G.release_learnable(n, c, horizon=40, padded=False)  # "open" only at index 26 or later of the chunk
    assert G.release_learnable(n, c, horizon=40, padded=True)  # hold_tail fixes it


def _dataset() -> Path | None:
    root = os.environ.get("URDF2VLA_DATA") or (os.environ.get("IMV_DATA") and Path(os.environ["IMV_DATA"]) / "urdf2vla")
    p = Path(root) / "datasets" / "franka_pickplace_08294ab" / "raw" / "demos.hdf5" if root else None
    return p if p and p.exists() else None


@pytest.mark.skipif(_dataset() is None, reason="upstream Franka dataset not downloaded (gr00t_track/install_env.sh)")
def test_upstream_franka_demos_need_hold_tail_for_droid():
    h5py = pytest.importorskip("h5py")
    after, droid_bad, native_bad = [], 0, 0
    with h5py.File(_dataset()) as f:
        for k in f["data"]:
            g = f["data"][k]["actions"][:, -1]  # main_gripper.scalar, 1 = open
            n, c = len(g), G.last_change(g)
            after.append(n - 1 - c)
            droid_bad += not G.release_learnable(n, c, 40, padded=False)
            native_bad += not G.release_learnable(n, c, 16, padded=False)
    assert len(after) == 50
    assert native_bad == 0 and droid_bad == 50
    # measured: every Franka demo ends 11 steps after the gripper opens (upstream text: 13 steps for its CRX demo)
    assert min(after) == max(after) == 11
