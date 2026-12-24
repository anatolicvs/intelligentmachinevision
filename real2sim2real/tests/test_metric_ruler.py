"""The ruler of metric.mono_depth: one measured edge sets the size of the room. CPU only."""
import numpy as np
import pytest

from real2sim2real.plugins.metric_mono import ruler_correction

K = np.array([[500.0, 0, 200], [0, 500.0, 150], [0, 0, 1]])


def _ruler(length_m, frame=5):
    return {"frame": frame, "a": [100, 150], "b": [300, 150], "length_m": length_m}


def test_a_room_that_is_twice_too_large_is_halved():
    depth = np.full((300, 400), 1.0)  # the edge spans 200 px at 1 m: 0.4 m in the estimate
    r = ruler_correction(_ruler(0.2), [0, 4], np.stack([K, K]), [depth * 9, depth])  # frame 5 is index 4
    assert r["estimated_m"] == pytest.approx(0.4)
    assert r["correction"] == pytest.approx(0.5)


def test_one_bad_pixel_at_the_end_does_not_change_the_size():
    depth = np.full((300, 400), 1.0)
    depth[150, 100] = 30.0
    assert ruler_correction(_ruler(0.4), [4], K[None], [depth])["correction"] == pytest.approx(1.0)


def test_a_ruler_without_depth_or_length_is_refused():
    with pytest.raises(ValueError, match="no depth"):
        ruler_correction(_ruler(0.2), [4], K[None], [np.zeros((300, 400))])
    with pytest.raises(ValueError, match="positive"):
        ruler_correction(_ruler(0.0), [4], K[None], [np.ones((300, 400))])
