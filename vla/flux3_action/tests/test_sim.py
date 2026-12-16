# SPDX-License-Identifier: Apache-2.0
"""The Franka bowl task: determinism, the DROID observation and action contract, the expert, the dataset writer."""
from __future__ import annotations

import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from vla.flux3_action import pins  # noqa: E402

if not (pins.ROOT / "menagerie" / "franka_emika_panda" / "panda.xml").exists():
    pytest.skip("MuJoCo Menagerie Franka model not installed (run install_env.sh)", allow_module_level=True)

from vla.flux3_action import collect, sim  # noqa: E402


def test_reset_is_deterministic():
    a, b = sim.FrankaBowlEnv("red", 11, render=False), sim.FrankaBowlEnv("red", 11, render=False)
    assert np.array_equal(a.data.qpos, b.data.qpos)
    assert np.array_equal(a.bowl_pos, b.bowl_pos)
    a.step(np.append(sim.HOME, 0.0))
    assert not np.array_equal(a.data.qpos, b.data.qpos)
    a.reset()
    assert np.array_equal(a.data.qpos, b.data.qpos)
    c = sim.FrankaBowlEnv("red", 12, render=False)
    assert not np.array_equal(a.bowl_pos, c.bowl_pos)


def test_layout_is_valid_for_many_seeds():
    for seed in range(200):
        lay = sim.sample_layout(seed)
        for key in ("bowl", "red", "green"):
            assert sim.WORKSPACE_X[0] <= lay[key][0] <= sim.WORKSPACE_X[1]
            assert sim.WORKSPACE_Y[0] <= lay[key][1] <= sim.WORKSPACE_Y[1]
        assert np.linalg.norm(lay["red"] - lay["bowl"]) >= sim.MIN_CUBE_BOWL
        assert np.linalg.norm(lay["green"] - lay["bowl"]) >= sim.MIN_CUBE_BOWL
        assert np.linalg.norm(lay["red"] - lay["green"]) >= sim.MIN_CUBE_CUBE


def test_observation_contract():
    env = sim.FrankaBowlEnv("green", 3)
    obs = env.reset()
    assert set(obs) == {"wrist", "left", "right", "state"}
    for cam in sim.CAMERAS:
        assert obs[cam].shape == (360, 640, 3) and obs[cam].dtype == np.uint8
        assert obs[cam].std() > 10  # a scene, not a blank buffer
    assert obs["state"].shape == (8,) and obs["state"].dtype == np.float32
    assert np.allclose(obs["state"][:7], sim.HOME, atol=1e-3)
    # same seed, same image; the GPU rasterizer may change single pixels by one level even for the same data
    again = sim.FrankaBowlEnv("green", 3).reset()
    for c in sim.CAMERAS:
        diff = np.abs(obs[c].astype(int) - again[c].astype(int))
        assert diff.max() <= 2 and (diff.max(-1) > 0).mean() < 1e-3
    assert env.instruction == sim.TASKS["green"] == "put the green cube in the bowl"


def test_gripper_fraction_open_and_closed_on_nothing():
    env = sim.FrankaBowlEnv("red", 0, render=False)
    assert env.state()[7] < 0.01
    for _ in range(15):  # 1 s, hand in the air above the table
        obs, _ = env.step(np.append(sim.HOME, 1.0))
    assert obs["state"][7] > 0.95
    for _ in range(15):
        obs, _ = env.step(np.append(sim.HOME, 0.0))
    assert obs["state"][7] < 0.02


def test_joint_targets_are_held():
    env = sim.FrankaBowlEnv("red", 0, render=False)
    target = sim.HOME + np.array([0.3, 0.2, -0.2, 0.3, 0.25, -0.3, 0.4])
    for _ in range(30):  # 2 s
        obs, _ = env.step(np.append(target, 0.0))
    assert np.abs(obs["state"][:7] - target).max() < 5e-3
    # targets beyond the joint range are clipped to it
    for _ in range(30):
        obs, _ = env.step(np.append(env.joint_high + 1.0, 0.0))
    assert np.all(obs["state"][:7] <= env.joint_high + 1e-3)
    assert np.allclose(env.data.ctrl[:7], env.joint_high)


@pytest.mark.parametrize("task", ["red", "green"])
def test_expert_succeeds(task):
    for seed in range(4):
        env = sim.FrankaBowlEnv(task, seed, render=False)
        actions, observations, ok = sim.run_expert(env)
        assert ok, (task, seed)
        assert len(actions) == len(observations) == env.t < 150
        assert all(a.shape == (8,) and a.dtype == np.float32 for a in actions)


def test_expert_is_deterministic_and_noise_is_seeded():
    runs = [sim.run_expert(sim.FrankaBowlEnv("red", 5, render=False), noise=n, seed=s)[0]
            for n, s in ((0.0, None), (0.0, None), (0.5, 1), (0.5, 1), (0.5, 2))]
    assert np.array_equal(np.array(runs[0]), np.array(runs[1]))
    assert np.array_equal(np.array(runs[2]), np.array(runs[3]))
    assert len(runs[2]) != len(runs[0]) or not np.array_equal(np.array(runs[2]), np.array(runs[0]))
    assert len(runs[4]) != len(runs[2]) or not np.array_equal(np.array(runs[4]), np.array(runs[2]))


def test_expert_takes_over_from_any_state():
    env = sim.FrankaBowlEnv("green", 7, render=False)
    rng = np.random.default_rng(0)
    q = sim.HOME.copy()
    for _ in range(25):  # a wandering policy: random joint steps, random gripper
        q = np.clip(q + rng.normal(0, 0.05, 7), env.joint_low, env.joint_high)
        env.step(np.append(q, rng.uniform()))
    _, _, ok = sim.run_expert(env, reset=False)
    assert ok
    # restore() returns to a snapshot; the expert then finishes from there
    env.reset()
    expert = sim.ScriptedExpert(env)
    for _ in range(40):
        env.step(expert.act())
    snap = env.snapshot()
    _, _, ok = sim.run_expert(env, reset=False)
    assert ok
    env.restore(snap)
    assert env.t == 40 and not env.success()
    _, _, ok = sim.run_expert(env, reset=False)
    assert ok


def test_success_needs_the_target_cube_at_rest_in_the_bowl():
    env = sim.FrankaBowlEnv("red", 2, render=False)
    assert not env.success()
    for color, expect in (("green", False), ("red", True)):
        env.reset()
        a = env._cube_qadr[color]
        env.data.qpos[a:a + 3] = env.bowl_pos + [0, 0, sim.BOWL_BASE + sim.CUBE_HALF + 0.002]
        env.data.qvel[env._cube_dadr[color]:env._cube_dadr[color] + 6] = 0
        for _ in range(8):
            _, done = env.step(np.append(sim.HOME, 0.0))
        assert env.in_bowl(color)
        assert env.success() == expect and done == expect


def test_parse_jobs(tmp_path):
    extra = tmp_path / "extra.txt"
    extra.write_text("red 3\n# a comment\n\ngreen 9\nred 3\nred 0\n")
    jobs = collect.parse_jobs(["red", "green"], "0:2", str(extra))
    assert jobs == [("red", 0), ("green", 0), ("red", 1), ("green", 1), ("red", 3), ("green", 9)]
    assert collect.parse_jobs(["green"], None, str(extra)) == [("red", 3), ("green", 9), ("red", 0)]
    extra.write_text("blue 1\n")
    with pytest.raises(SystemExit):
        collect.parse_jobs(["red"], None, str(extra))


def test_dataset_writer_roundtrip(tmp_path):
    pytest.importorskip("lerobot")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "ds"
    assert collect.main(["--out", str(root), "--repo-id", "local/flux3_test", "--task", "red",
                         "--seeds", "1:2", "--workers", "1"]) == 0
    report = json.loads((root / "collect_report.json").read_text())
    assert report["episodes"] == 1 and report["skipped"] == []
    ds = LeRobotDataset("local/flux3_test", root=root)
    assert ds.num_episodes == 1 and ds.num_frames == report["frames"] and ds.fps == sim.FPS
    info = json.loads((root / "meta" / "info.json").read_text())
    for key in pins.CAMERA_KEYS:
        assert info["features"][key]["dtype"] == "video" and info["features"][key]["shape"] == [360, 640, 3]
    for key in ("observation.state", "action"):
        assert info["features"][key]["dtype"] == "float32" and info["features"][key]["shape"] == [8]
    assert collect.video_frame_mismatches(root, decode=True) == []
    env = sim.FrankaBowlEnv("red", 1)
    actions, observations, _ = sim.run_expert(env)
    for t in (0, len(actions) - 1):
        item = ds[t]
        assert item["task"] == sim.TASKS["red"]
        assert np.array_equal(item["observation.state"].numpy(), observations[t]["state"])
        assert np.array_equal(item["action"].numpy(), actions[t])
        for cam, key in collect.CAMERA_KEYS.items():
            img = item[key].numpy()
            assert img.shape == (3, 360, 640)
            # lossy AV1: mean pixel error below 4 of 255
            assert np.abs(img.transpose(1, 2, 0) * 255.0 - observations[t][cam]).mean() < 4.0


def test_frame_check_catches_a_dropped_frame(tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    from lerobot.datasets import video_utils

    feed = video_utils.StreamingVideoEncoder.feed_frame
    seen = {"n": 0}

    def drop_fifth_wrist_frame(self, key, image):
        if key == pins.CAMERA_KEYS[0]:
            seen["n"] += 1
            if seen["n"] == 5:
                return
        feed(self, key, image)

    monkeypatch.setattr(video_utils.StreamingVideoEncoder, "feed_frame", drop_fifth_wrist_frame)
    root = tmp_path / "lossy"
    with pytest.raises(RuntimeError, match="video frames differ from rows"):
        collect.collect_part([("red", 1)], str(root), "local/flux3_lossy", 0.0, 300, 2)
    for decode in (True, False):
        bad = collect.video_frame_mismatches(root, decode=decode)
        assert bad == [{"episode_index": 0, "camera": pins.CAMERA_KEYS[0], "rows": bad[0]["rows"],
                        "frames": bad[0]["rows"] - 1}]
