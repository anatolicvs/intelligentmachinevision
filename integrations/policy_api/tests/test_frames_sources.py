# SPDX-License-Identifier: Apache-2.0
"""Shot cuts, splits, sampling and the abstract frame source."""

import json
import random

import numpy as np
import pytest

from integrations.policy_api import frames, pins, sources


def test_detect_cuts_finds_spikes_and_ignores_fast_motion():
    rng = random.Random(0)
    d = [rng.uniform(1, 4) for _ in range(300)]
    for i in range(100, 130):                 # a fast camera pan: high but even differences
        d[i] = rng.uniform(25, 35)
    d[60] = 80.0                              # hard cuts
    d[200], d[201] = 60.0, 40.0               # a cut spread over two frames counts once
    assert frames.detect_cuts(d) == [60, 200]


def test_shot_ids_and_split():
    assert frames.shot_ids(6, [2, 4]) == [0, 0, 1, 1, 2, 2]
    blocks = ((10.0, 20.0),)
    assert frames.split_of(blocks, 9.5) == "gap"
    assert frames.split_of(blocks, 10.0) == "test"
    assert frames.split_of(blocks, 20.0) == "train"
    assert frames.split_of(blocks, 3.0) == "train"


def test_sample_indices():
    assert frames.sample_indices(31, 30.0, 5.0) == [0, 6, 12, 18, 24, 30]
    idx = frames.sample_indices(300, 29.97, 5.0)
    assert all(abs(i / 29.97 - k / 5.0) <= 0.5 / 29.97 + 1e-9 for k, i in enumerate(idx))


def test_replay_due_times():
    r = frames.Replay(fps=30.0, start=100.0)
    assert r.due(0) == 100.0
    assert r.due(45) == pytest.approx(101.5)


def test_image_list_source_from_json(tmp_path):
    from PIL import Image

    d = tmp_path / "clip"
    d.mkdir()
    for i in range(4):
        Image.fromarray(np.full((36, 64, 3), 40 * i, np.uint8)).save(d / f"{i:03d}.png")
    spec = [{"name": "synthetic", "machine": "excavator", "paths": [f"clip/{i:03d}.png" for i in range(4)],
             "fps": 8, "test_blocks": [[0.25, 0.5]]}]
    (tmp_path / "sources.json").write_text(json.dumps(spec))
    (src,) = sources.load_sources(tmp_path / "sources.json")
    assert src.is_images and src.rate() == 8.0
    got = list(src.frames(size=(32, 18)))
    assert [(i, t) for i, t, _ in got] == [(0, 0.0), (1, 0.125), (2, 0.25), (3, 0.375)]
    assert got[2][2].shape == (18, 32, 3) and int(got[2][2][0, 0, 0]) == 80
    assert src.test_blocks == ((0.25, 0.5),)


def test_source_validation(tmp_path):
    with pytest.raises(ValueError, match="machine"):
        sources.Source("x", "crane", (tmp_path / "a.mp4",))
    with pytest.raises(ValueError, match="fps"):
        sources.Source("x", "excavator", (tmp_path / "a.png",))
    spec = [{"name": "a", "machine": "excavator", "paths": ["v.mp4"]}] * 2
    (tmp_path / "s.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="duplicate"):
        sources.load_sources(tmp_path / "s.json")


def test_default_sources_are_the_pinned_videos():
    names = [s.name for s in sources.default_sources()]
    assert names == list(pins.VIDEOS)


def test_site_video_source_helper(tmp_path):
    clip = tmp_path / "bulldozer.mp4"
    src = sources.site_video_source(clip)
    assert src.name == "bulldozer" and src.machine == "bulldozer"
    assert src.paths == (clip,) and src.test_blocks == ((40.0, 60.0),)
    assert pins.EXTERNAL_SITE_VIDEO["youtube_id"] == "Qxo5OFgVT4M"
