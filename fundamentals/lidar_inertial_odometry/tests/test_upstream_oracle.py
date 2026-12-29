"""Checks against the upstream GenZ-LIO program. They skip when its wheel is not installed.

The wheel is GPL-2.0 and not a part of this repository. Install it in an environment of
your own (`pip install genz-lio pytest`), then run from the repository root:

    /path/to/that/python -m pytest -q fundamentals/lidar_inertial_odometry/tests/test_upstream_oracle.py
"""

import numpy as np
import pytest

genz_lio = pytest.importorskip("genz_lio")

from fundamentals.lidar_inertial_odometry import oracle, scene, voxelize  # noqa: E402


@pytest.fixture(scope="module")
def narrow_wide_run():
    sequence = scene.narrow_wide_sequence(0, distance=12.0)
    outs = oracle.run_upstream(sequence, oracle.upstream_config(True, True, threads=2), keep_clouds=True)
    return sequence, outs


def test_upstream_defaults_are_the_numbers_of_our_controller():
    theirs = genz_lio.Config().adaptive_voxelization
    ours = voxelize.VoxelizerConfig()
    assert (theirs.window_size, theirs.min_points, theirs.max_points) == (ours.window, ours.n_min, ours.n_max)
    assert (theirs.scale_threshold, theirs.setpoint_exponent) == (ours.scale_threshold, ours.exponent)
    assert (theirs.error_sensitivity, theirs.error_rate_sensitivity) == pytest.approx((ours.lambda_p, ours.lambda_d))
    assert (theirs.p_gain_min, theirs.p_gain_max) == pytest.approx(ours.kp)
    assert (theirs.d_gain_min, theirs.d_gain_max) == pytest.approx(ours.kd)
    assert genz_lio.Config().mapping.down_sample_size == ours.d_init
    assert genz_lio.Config().hybrid_metric.lambda_po == pytest.approx(0.05)


def test_setpoint_formula_equals_the_upstream_setpoint(narrow_wide_run):
    _, outs = narrow_wide_run
    rows = [o for o in outs if o["valid"] and o["leaf"] > 0]
    assert len(rows) > 100
    ours = np.array([voxelize.setpoint(o["scale"], voxelize.VoxelizerConfig()) for o in rows])
    np.testing.assert_allclose(ours, [o["setpoint"] for o in rows], rtol=1e-9)


def test_our_controller_follows_the_upstream_leaf_size(narrow_wide_run):
    """Both controllers get the clouds that the upstream program deskewed. The path goes from a room into a hall."""
    _, outs = narrow_wide_run
    rows = [o for o in outs if o["valid"] and o["leaf"] > 0]
    vox = voxelize.ScaleAwareVoxelizer()
    steps = [vox.step(o["deskewed"], 0.1) for o in rows]
    theirs = np.array([o["leaf"] for o in rows])
    assert theirs.max() - theirs.min() > 0.05                         # the leaf size did move
    np.testing.assert_allclose([s.leaf for s in steps], theirs, atol=2e-3)
    np.testing.assert_allclose([s.scale for s in steps], [o["scale"] for o in rows], rtol=0.02)
    np.testing.assert_allclose([len(s.estimation) for s in steps], [o["points"] for o in rows], rtol=0.03)


def test_upstream_follows_the_path_in_a_room():
    sequence = scene.record(scene.room_scene((8.0, 6.0, 3.0)),
                            scene.Motion(start=(-1.5, 0.0, 1.2), distance=3.0, speed=1.0), scene.Lidar(), seed=0)
    outs = oracle.run_upstream(sequence, oracle.upstream_config(True, True, threads=2))
    _, error = scene.position_errors(outs, sequence)
    assert np.sqrt((error**2).sum(axis=1).mean()) < 0.10
