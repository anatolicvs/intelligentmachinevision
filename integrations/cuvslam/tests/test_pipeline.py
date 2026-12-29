# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the cuVSLAM lesson: no GPU, no cuVSLAM, no MuJoCo."""
import json

import numpy as np
import pytest

from integrations.cuvslam import evaluate, metrics, render, track
from integrations.cuvslam.euroc import _yaml


def test_rig_pose_is_a_rotation_and_looks_level():
    for t in np.linspace(0, 30, 31):
        pose = render.rig_pose(t, seed=3)
        rot = pose[:3, :3]
        assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(rot), 1.0)
        # Camera y points down, up to the small pitch and roll of the path (< 0.13 rad).
        assert rot[:, 1] @ np.array([0, 0, -1.0]) > np.cos(0.2)


def test_seeds_fly_different_loops_inside_the_room():
    a, b = render.rig_pose(5.0, 0), render.rig_pose(5.0, 1)
    assert np.linalg.norm(a[:3, 3] - b[:3, 3]) > 0.1
    for seed in range(5):
        for t in np.linspace(0, 90, 91):
            p = render.rig_pose(t, seed)[:3, 3]
            assert np.hypot(p[0], p[1]) < 3.5 and 1.0 < p[2] < 1.8  # objects start at a radius of 3.8 m


def test_exact_imu_integrates_back_to_the_path():
    # Noise-free gyro and specific force from imu_truth, integrated from the true start: the path comes back.
    speed, seed, hz, dur = 2.0, 1, 1000, 5.0
    t = np.arange(0, dur + 1e-9, 1 / hz)
    gyro, accel = np.zeros((len(t), 3)), np.zeros((len(t), 3))
    for k, tk in enumerate(t):
        gyro[k], accel[k] = render.imu_truth(tk, speed, seed)
    h = 1e-5
    vel0 = (render.rig_pose(speed * h, seed)[:3, 3] - render.rig_pose(-speed * h, seed)[:3, 3]) / (2 * h)
    poses = metrics.imu_dead_reckoning(t, gyro, accel, render.rig_pose(0.0, seed), vel0)
    end = render.rig_pose(speed * dur, seed)
    assert np.linalg.norm(poses[-1][:3, 3] - end[:3, 3]) < 0.02
    assert np.linalg.norm(poses[-1][:3, :3] - end[:3, :3]) < 1e-3


def test_imu_noise_has_the_euroc_white_noise_level():
    imu = render.imu_stream(20.0, 1.0, seed=0)
    d = imu["gyro"] - imu["gyro_true"]
    white = np.diff(d, axis=0).std() / np.sqrt(2)  # the slow bias walk cancels in a difference of neighbours
    expected = render.IMU_NOISE["gyroscope_noise_density"] * np.sqrt(render.IMU_HZ)
    assert abs(white / expected - 1) < 0.05


def test_longest_valid_run_and_score_ignore_lost_frames():
    valid = np.array([0, 1, 1, 0, 1, 1, 1, 1, 0], bool)
    assert track.longest_valid_run(valid) == (4, 8)
    gt = np.stack([render.rig_pose(t) for t in np.linspace(0, 10, 60)])
    est = gt.copy()
    est[10] = np.nan
    est[30:, :3, 3] += 5.0  # a new world frame after a loss: a jump
    est[30] = np.nan
    s = track.score(est, gt)
    assert s["runs"] == 3 and np.isclose(s["tracked_frac"], 58 / 60)
    assert np.isclose(s["scored_frac"], 29 / 60) and s["ate_se3_m"] < 1e-9


def test_euroc_yaml_reads_values_comments_and_matrix(tmp_path):
    f = tmp_path / "sensor.yaml"
    f.write_text("sensor_type: camera\nrate_hz: 20\nresolution: [752, 480]\n"
                 "intrinsics: [458.654, 457.296, 367.215, 248.375] #fu, fv, cu, cv\n"
                 "gyroscope_noise_density: 1.6968e-04     # [ rad / s / sqrt(Hz) ]\n"
                 "T_BS:\n  cols: 4\n  rows: 4\n  data: [1.0, 0.0, 0.0, 0.1,\n         0.0, 1.0, 0.0, 0.2,\n"
                 "         0.0, 0.0, 1.0, 0.3,\n         0.0, 0.0, 0.0, 1.0]\n")
    y = _yaml(f)
    assert y["intrinsics"] == [458.654, 457.296, 367.215, 248.375] and y["resolution"] == [752.0, 480.0]
    assert float(y["gyroscope_noise_density"]) == 1.6968e-04 and float(y["rate_hz"]) == 20
    assert np.allclose(y["T_BS"][:3, 3], [0.1, 0.2, 0.3])


def test_evaluate_summarizes_and_formats(tmp_path):
    runs = [{"sequence": f"rich-s{s}", "mode": m, "tracked_frac": 1.0, "runs": 1, "ate_se3_m": 0.01 * (s + 1),
             "ate_sim3_m": 0.005, "drift_pct": 0.1, "ms_mean": 0.5, "gt_path_m": 10.0}
            for s in range(3) for m in ("stereo", "mono")]
    runs.append({"sequence": "rich-s3", "mode": "stereo", "error": "RuntimeError: x"})
    summ = evaluate.summarize_room(runs)
    st = summ["rich/stereo"]
    assert st["runs"] == 4 and st["errors"] == 1 and st["full_track"] == 3
    assert np.isclose(st["ate_m"]["mean"], 0.02) and np.isclose(summ["rich/mono"]["ate_m"]["mean"], 0.005)
    table = evaluate.room_table(summ, runs)
    assert "| rich | 10 m | stereo | 3/4 | 2.0 (1.0 to 3.0) |" in table and "Sim(3)" in table
    assert evaluate.median_range([1.0, 1e6, 2.0]) == "2.0 (1.0 to 1000000.0)"
    assert evaluate.fmt({"n": 0, "mean": float("nan")}) == "no run"
    json.dumps(summ)


@pytest.mark.parametrize("name", sorted(render.CONDITIONS))
def test_every_condition_builds_a_scene(name):
    xml = render.scene_xml(render.CONDITIONS[name].texture)
    assert '<camera name="left"' in xml and f'pos="{render.BASELINE_M} 0 0"' in xml
