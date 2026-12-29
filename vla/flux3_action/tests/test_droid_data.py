"""The DROID windows of the offline measurement (pinned Cosmos3-DROID sample)."""

from __future__ import annotations

import numpy as np
import pytest

from vla.flux3_action import pins

pytest.importorskip("av")
pytestmark = pytest.mark.skipif(not (pins.DATA_DIR / pins.FILTER_FILE).exists(), reason="sample not downloaded")


@pytest.fixture(scope="module")
def episodes():
    from vla.flux3_action import droid_data

    return droid_data.episodes()


def test_episodes_and_window_starts(episodes):
    assert len(episodes) == 27
    # flux-action docs/prepare.md: episode 0 has 471 frames and 379 allowed starts; episode 1 457 and 383
    assert (episodes[0].length, len(episodes[0].starts())) == (471, 379)
    assert (episodes[1].length, len(episodes[1].starts())) == (457, 383)
    assert episodes[0].caption == "Pour the contents of the yellow cup into the bowl"
    assert all(" | " not in e.caption for e in episodes)


def test_window_is_state_now_and_the_next_32_commands(episodes):
    from vla.flux3_action import droid_data

    ep = episodes[0]
    s = ep.starts()[0]
    (o,) = droid_data.observations(ep, [s])
    assert set(o["images"]) == set(pins.CAMERA_KEYS)
    assert all(img.shape == (360, 640, 3) and img.dtype == np.uint8 for img in o["images"].values())
    np.testing.assert_array_equal(o["state"], ep.state[s])
    np.testing.assert_array_equal(o["target"], ep.action[s:s + 32])
    assert np.all((ep.state[:, 7] >= 0) & (ep.state[:, 7] <= 1))  # gripper closed fraction


def test_seek_decoding_equals_sequential_decoding(episodes):
    import av

    from vla.flux3_action import droid_data

    ep = episodes[1]  # starts at frame 471 of the shared video file
    key, stream = pins.CAMERA_KEYS[1], droid_data.CAMERAS[pins.CAMERA_KEYS[1]]
    path = pins.DATA_DIR / f"success/videos/{stream}/chunk-000/file-000.mp4"
    target = ep.first_frame[key] + 37
    got = droid_data.decode_frames(path, [target])[target]
    with av.open(str(path)) as c:
        for i, frame in enumerate(c.decode(video=0)):
            if i == target:
                expect = frame.to_ndarray(format="rgb24")
                break
    np.testing.assert_array_equal(got, expect)
