"""The up direction of metric.mono_depth from hand-held cameras (camera_up)."""
import numpy as np
import pytest

from real2sim2real.core import geometry as G
from real2sim2real.fixtures.tabletop import handheld_path
from real2sim2real.plugins.metric_mono import camera_up


def _error_deg(up, true):
    return float(np.degrees(np.arccos(np.clip(up @ true, -1, 1))))


def _mean_up(T):
    m = -T[:, :3, 1].mean(0)
    return m / np.linalg.norm(m)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("sweep,limit", [(73.0, 5.0), (220.0, 5.0), (360.0, 5.0)])
def test_up_from_photos_of_one_side_and_all_around(seed, sweep, limit):
    T = handheld_path(17, sweep_deg=sweep, seed=seed)
    Q = np.eye(4)
    Q[:3, :3] = G.gravity_alignment(np.array([0.3, -0.5, 0.8])).T  # the pose world knows no gravity
    up, rule = camera_up(Q @ T)
    assert rule == "level" and _error_deg(up, Q[:3, 2]) < limit
    if sweep < 90:  # the rule before: the downward tilt of the cameras stays in the mean
        assert _error_deg(_mean_up(Q @ T), Q[:3, 2]) > 15


def test_nearly_parallel_cameras_keep_the_mean_axis():
    T = handheld_path(5, sweep_deg=2.0, seed=0)
    up, rule = camera_up(T)
    assert rule == "mean" and np.allclose(up, _mean_up(T))


def test_a_rolling_camera_keeps_the_mean_axis():
    """A camera that rolls about its viewing direction: its x axes lie in one plane, but that plane is vertical."""
    roll = np.radians(np.linspace(-40, 40, 20))
    T = np.tile(np.eye(4), (20, 1, 1))
    T[:, :3, 0] = np.stack([np.cos(roll), np.zeros(20), np.sin(roll)], 1)
    T[:, :3, 1] = np.stack([np.sin(roll), np.zeros(20), -np.cos(roll)], 1)
    T[:, :3, 2] = [0.0, 1.0, 0.0]
    up, rule = camera_up(T)
    assert rule == "mean" and _error_deg(up, np.array([0.0, 0.0, 1.0])) < 1
