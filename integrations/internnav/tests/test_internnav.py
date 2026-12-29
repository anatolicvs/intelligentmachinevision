"""Tests of the InternData-N1 lesson (ours). CPU only.

Tests marked `real` read the downloaded subset under $IMV_DATA/interndata_n1/extracted and skip without it.
Every other test builds its own data and checks a closed form against an independent computation.
"""

from __future__ import annotations

import json
import math
import os
import pathlib

import numpy as np
import pytest
import torch

from integrations.internnav import bench, data, features, policy

IMV_DATA = pathlib.Path(os.environ.get("IMV_DATA", pathlib.Path.home() / "imv_data"))
CE = IMV_DATA / "interndata_n1" / "extracted" / "vln_ce_r2r"
N1 = IMV_DATA / "interndata_n1" / "extracted" / "vln_n1_replica_zed"


def pose(x, y, yaw, convention=+1.0, height=1.25):
    """A camera-to-world pose at ground point (x, y), heading yaw, world z up.

    convention +1: camera x right, y down, z forward (VLN-CE). -1: x right, y up, z backward (OpenGL, VLN-N1).
    """
    f = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(f, up)
    p = np.eye(4)
    if convention > 0:
        p[:3, 0], p[:3, 1], p[:3, 2] = right, -up, f
    else:
        p[:3, 0], p[:3, 1], p[:3, 2] = right, up, -f
    p[:3, 3] = [x, y, height]
    return p


def rollout(actions, convention=+1.0):
    """Poses of a VLN-CE agent: FORWARD 0.25 m, LEFT +15 deg, RIGHT -15 deg, from the origin facing +x."""
    x = y = yaw = 0.0
    out = [pose(x, y, yaw, convention)]
    for a in actions:
        if a == 1:
            x, y = x + 0.25 * math.cos(yaw), y + 0.25 * math.sin(yaw)
        elif a == 2:
            yaw += math.radians(15)
        elif a == 3:
            yaw -= math.radians(15)
        out.append(pose(x, y, yaw, convention))
    return np.stack(out)


def test_next_actions_follow_the_internnav_shift():
    # internvla_n1_lerobot_dataset.py line 861: actions[1:] + [0]
    stored = [-1, 1, 1, 3, 2, 1]
    assert data.next_actions(stored).tolist() == [1, 1, 3, 2, 1, 0]


def test_step_motion_recovers_the_actions_of_a_synthetic_rollout():
    rng = np.random.default_rng(0)
    acts = rng.integers(1, 4, size=60)
    d, t = data.step_motion(rollout(acts))
    assert np.allclose(d[acts == 1], 0.25, atol=1e-9) and np.allclose(d[acts != 1], 0.0, atol=1e-9)
    assert np.allclose(t[acts == 2], 15.0, atol=1e-9) and np.allclose(t[acts == 3], -15.0, atol=1e-9)
    assert np.allclose(t[acts == 1], 0.0, atol=1e-9)


def test_future_waypoints_in_the_robot_frame():
    # Robot at (2, 1) facing 90 degrees, driving straight with 0.1 m per frame: waypoints lie on the +x axis.
    yaw = math.pi / 2
    P = np.stack([pose(2.0, 1.0 + 0.1 * k, yaw, -1.0) for k in range(40)])
    w = data.future_waypoints(P, 5, horizon=8, stride=3)
    assert np.allclose(w[:, 0], 0.3 * np.arange(1, 9), atol=1e-6) and np.allclose(w[:, 1], 0.0, atol=1e-6)
    # Independent check with a turn: compare with an explicit rotation by -yaw of the world offsets.
    P = np.stack([pose(math.cos(0.05 * k), math.sin(0.05 * k), 0.05 * k + math.pi / 2, -1.0) for k in range(60)])
    t = 10
    w = data.future_waypoints(P, t, horizon=4, stride=5)
    yaw0 = 0.05 * t + math.pi / 2
    for j in range(4):
        off = P[t + 5 * (j + 1)][:2, 3] - P[t][:2, 3]
        expected = [math.cos(yaw0) * off[0] + math.sin(yaw0) * off[1], -math.sin(yaw0) * off[0] + math.cos(yaw0) * off[1]]
        assert np.allclose(w[j], expected, atol=1e-6)
    assert np.all(w[:, 1] > 0)  # a left turn ends on the left side


def test_past_motion_of_a_straight_drive():
    P = np.stack([pose(0.2 * k, 0.0, 0.0, -1.0) for k in range(5)])
    assert np.allclose(bench.past_motion(P, 3), [0.2, 0.0, 0.2, 0.0], atol=1e-6)
    assert np.allclose(bench.past_motion(P, 0), 0.0, atol=1e-9)


def test_depth_grid_matches_a_loop():
    rng = np.random.default_rng(1)
    d = rng.uniform(0, 7, size=(480, 640)).astype(np.float32)
    g = features.depth_grid(d, 16)
    c = np.clip(d, 0, features.DEPTH_MAX_M)
    ref = [c[i * 30 : (i + 1) * 30, j * 40 : (j + 1) * 40].mean() for i in range(16) for j in range(16)]
    assert np.allclose(g, ref, atol=1e-5)


def test_macro_f1_matches_a_confusion_matrix():
    rng = np.random.default_rng(2)
    y, p = rng.integers(0, 4, 500), rng.integers(0, 4, 500)
    cm = np.zeros((4, 4))
    for a, b in zip(y, p):
        cm[a, b] += 1
    f1 = [2 * cm[c, c] / (cm[c].sum() + cm[:, c].sum()) for c in range(4)]
    assert abs(bench.macro_f1(y, p) - np.mean(f1)) < 1e-12


def test_stop_success_proxy():
    acts = [1] * 20  # 5 m straight
    P = rollout(acts)
    ok, d = bench.stop_success([1] * 19 + [0] + [1], P)  # stop at frame 19: 0.25 m before the goal
    assert ok and abs(d - 0.25) < 1e-9
    ok, d = bench.stop_success([0] + [1] * 20, P)  # stop at the start: 5 m away
    assert not ok and abs(d - 5.0) < 1e-9
    assert bench.stop_success([1] * 21, P) == (False, float("inf"))


def test_t_interval_matches_the_textbook_quantile():
    r = bench.t_interval([1.0, 2.0, 3.0, 4.0, 5.0])
    half = 2.776 * np.std([1, 2, 3, 4, 5], ddof=1) / math.sqrt(5)
    assert abs(r["mean"] - 3.0) < 1e-12 and abs(r["ci95"][1] - 3.0 - half) < 1e-12


def test_merge_creates_the_folder_and_writes_strict_json(tmp_path):
    # Two parallel runs; in the second the agent never stops, so its median STOP distance is infinite.
    paths = []
    for seed, dist in ((1, math.inf), (0, 2.0)):
        part = {"runs": {"full": [{"seed": seed, "test": {"accuracy": 0.5 + 0.1 * seed, "stop_dist_median_m": dist}}]},
                "seconds": 1.0, "config": {}}
        paths.append(tmp_path / f"{seed}.json")
        paths[-1].write_text(json.dumps(part))
    out = tmp_path / "results" / "all.json"
    bench.merge(paths, out)
    res = json.loads(out.read_text(), parse_constant=lambda c: pytest.fail(f"not strict JSON: {c}"))
    assert [r["seed"] for r in res["runs"]["full"]] == [0, 1]
    s = res["summary"]["full"]["test"]
    assert abs(s["accuracy"]["mean"] - 0.55) < 1e-12 and s["stop_dist_median_m"]["mean"] is None


def test_policy_is_causal_and_ablations_cut_inputs():
    torch.manual_seed(0)
    m = policy.ActionPolicy(50).eval()
    ids = torch.randint(2, 50, (2, 7))
    rgb, dep = torch.randn(2, 9, 512), torch.randn(2, 9, 256)
    prev = torch.randint(0, 5, (2, 9))
    out = m(ids, rgb, dep, prev)
    rgb2 = rgb.clone()
    rgb2[:, 5:] += 3.0  # change only the future
    out2 = m(ids, rgb2, dep, prev)
    assert torch.allclose(out[:, :5], out2[:, :5], atol=1e-6) and not torch.allclose(out[:, 5:], out2[:, 5:])
    blind = policy.ActionPolicy(50, use_text=False).eval()
    assert torch.allclose(blind(ids, rgb, dep, prev), blind(torch.randint(2, 50, (2, 3)), rgb, dep, prev))
    novis = policy.ActionPolicy(50, use_vision=False).eval()
    assert torch.allclose(novis(ids, rgb, dep, prev), novis(ids, rgb2, dep, prev))


def test_a_tiny_policy_learns_actions_that_only_the_instruction_explains():
    # Synthetic episodes: the instruction says "turn left" or "turn right"; all frames are equal (no information).
    # At frame 0 there is no previous action either, so only the instruction tells the side.
    # The full policy must learn it; without text, the output at frame 0 is the same for all test episodes: 50 %.
    eps = []
    for k in range(64):
        side = ("left", 2) if k % 2 == 0 else ("right", 3)
        e = data.CEEpisode("s", k, f"please turn {side[0]} now", np.array([side[1]] * 6 + [0]), np.zeros((7, 4, 4)), pathlib.Path("."))
        e.rgb = np.ones((7, 512), np.float32)
        e.dep = np.ones((7, 256), np.float32)
        eps.append(e)
    vocab = policy.Vocab([e.instruction for e in eps], min_count=1)

    class A:
        device, lr, epochs, batch, feat_noise = "cpu", 3e-3, 12, 16, 0.0

    scores = {}
    for variant in ("full", "no_text"):
        model, _ = bench.train_ce(variant, 0, eps[:48], eps[48:], vocab, A, torch)
        pred = bench.ce_predict(model, eps[48:], vocab, torch, "cpu", False)
        y = np.array([e.actions[0] for e in eps[48:]])
        scores[variant] = float(np.mean(np.array([p[0] for p in pred]) == y))
    assert scores["full"] == 1.0 and abs(scores["no_text"] - 0.5) < 1e-9


@pytest.mark.skipif(not CE.exists(), reason="VLN-CE subset not downloaded")
def test_real_vlnce_steps_are_25cm_and_15deg():
    scene = data.ce_scenes(CE)[0]
    eps = data.load_ce_scene(scene)
    n = 0
    for e in eps[:20]:
        d, t = data.step_motion(e.poses)
        a = e.actions[:-1]
        assert np.allclose(d[a == 1], 0.25, atol=2e-3) and np.allclose(np.abs(t[a >= 2]), 15.0, atol=0.1)
        assert np.all(np.sign(t[a == 2]) > 0) and np.all(np.sign(t[a == 3]) < 0)
        assert e.actions[-1] == 0 and set(np.unique(e.actions)) <= {0, 1, 2, 3}
        n += 1
    assert n > 0


@pytest.mark.skipif(not N1.exists() or not any(N1.iterdir()), reason="VLN-N1 subset not downloaded")
def test_real_vln_n1_heading_follows_the_travel_direction():
    scene = sorted(p for p in N1.iterdir() if (p / "meta").is_dir())[0]
    cos = []
    for e in data.load_n1_scene(scene)[:10]:
        for t in range(0, e.length - 3):
            step = e.poses[t + 3][:2, 3] - e.poses[t][:2, 3]
            if np.linalg.norm(step) < 0.05:
                continue
            yaw, _ = data.yaw_and_xy(e.poses[t], data.N1_FORWARD)
            cos.append((step @ [math.cos(yaw), math.sin(yaw)]) / np.linalg.norm(step))
    assert len(cos) > 50 and np.median(cos) > 0.95


def test_frozen_text_features_path():
    # CLIP-style token states (B, L, 512) with zero padding: padding must not change the output,
    # and the no-text policy must ignore the sentence.
    torch.manual_seed(1)
    m = policy.ActionPolicy(2, text_feat_dim=512).eval()
    feats = torch.randn(2, 6, 512)
    padded = torch.cat([feats, torch.zeros(2, 4, 512)], 1)
    rgb, dep, prev = torch.randn(2, 5, 512), torch.randn(2, 5, 256), torch.randint(0, 5, (2, 5))
    assert torch.allclose(m(feats, rgb, dep, prev), m(padded, rgb, dep, prev), atol=1e-5)
    blind = policy.ActionPolicy(2, text_feat_dim=512, use_text=False).eval()
    assert torch.allclose(blind(feats, rgb, dep, prev), blind(torch.randn(2, 9, 512), rgb, dep, prev))


def test_word_padding_does_not_change_the_output():
    # A sentence gives the same actions alone and in a batch with a longer sentence (padding with id 0).
    torch.manual_seed(2)
    m = policy.ActionPolicy(30).eval()
    short, long_ = torch.tensor([[5, 6, 7]]), torch.tensor([[5, 6, 7, 8, 9, 10, 11]])
    rgb, dep, prev = torch.randn(1, 4, 512), torch.randn(1, 4, 256), torch.randint(0, 5, (1, 4))
    alone = m(short, rgb, dep, prev)
    both = m(torch.cat([torch.cat([short, torch.zeros(1, 4, dtype=torch.long)], 1), long_]),
             rgb.repeat(2, 1, 1), dep.repeat(2, 1, 1), prev.repeat(2, 1))
    assert torch.allclose(alone[0], both[0], atol=1e-5)
