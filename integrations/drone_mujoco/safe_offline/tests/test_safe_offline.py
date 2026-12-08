"""Tests of the safe offline pipeline: the labels of data.py, the ONNX export and the scripted pilot."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from integrations.drone_mujoco.safe_offline import data as D


def _write(path, **cols):
    import h5py

    with h5py.File(path, "w") as f:
        for k, v in cols.items():
            f.create_dataset(k, data=v)
        f.attrs["meta"] = json.dumps({"test": True})


def test_return_to_go_with_interleaved_episodes():
    r = np.array([1.0, 10.0, 2.0, 20.0, 3.0, 30.0])
    e = np.array([0, 1, 0, 1, 0, 1])
    g = D.discounted_return_to_go(r, e, 0.5)
    np.testing.assert_allclose(g, [2.75, 27.5, 3.5, 35.0, 3.0, 30.0])


def test_ell_labels_fold_the_terminal_state(tmp_path):
    # rows: a safe step, a crash by contact, a crash out of bounds (h > 0), a finish, a timeout
    n = 5
    cols = {
        "obs": np.zeros((n, 46), np.float32), "next_obs": np.zeros((n, 46), np.float32),
        "action": np.zeros((n, 4), np.float32), "reward": np.array([0.1, -5, -5, 1.0, 0.0], np.float32),
        "cost": np.array([0, 1, 1, 0, 0], np.float32), "terminal": np.array([0, 1, 1, 1, 0], bool),
        "timeout": np.array([0, 0, 0, 0, 1], bool), "h_obs": np.array([2.0, 0.05, 0.3, 0.8, 0.4], np.float32),
        "h": np.array([1.5, -0.01, 0.4, 0.9, 0.4], np.float32), "episode": np.arange(n, dtype=np.int32),
    }
    p = tmp_path / "d.hdf5"
    _write(p, **cols)
    d = D.load(str(p), gamma=0.9)
    np.testing.assert_allclose(d["ell"], [D.L_CAP, 0.9 * D.L_FAIL, 0.9 * D.L_FAIL, 0.8, 0.4], rtol=1e-6)
    assert d["terminal"].tolist() == [0, 1, 1, 1, 0]  # the timeout bootstraps
    assert d["stats"]["cost_steps"] == 2


def test_onnx_export_matches_torch(tmp_path):
    pytest.importorskip("onnxruntime")
    from integrations.drone_mujoco.safe_offline.export import export_all
    from reinforcement_learning.epiflow import baselines as B
    from reinforcement_learning.epiflow import epiflow as ef

    rng = np.random.default_rng(0)
    mean, std = rng.normal(size=46).astype(np.float32), rng.uniform(0.5, 2, 46).astype(np.float32)
    cfg = ef.EpiFlowConfig(critic_hidden=(16,), actor_hidden=(16,), normalize_obs=True)
    agent = ef.EpiFlow(46, 4, cfg, (-3.0, 2.0), mean, std)
    rep = export_all("epiflow", agent, str(tmp_path / "e"))
    assert set(rep) == {"policy", "safety_value", "epigraph_value"}
    assert max(v for r in rep.values() for v in r.values()) < 1e-4
    meta = json.loads((tmp_path / "e" / "policy.json").read_text())
    assert meta["opset"] == 17 and meta["inputs"][0]["name"] == "obs" and len(meta["normalization"]["obs_mean"]) == 46
    bc = B.FlowBC(46, 4, B.BaselineConfig(actor_hidden=(16,), flow_steps=3, normalize_obs=True), mean, std)
    assert max(export_all("bc", bc, str(tmp_path / "b"))["policy"].values()) < 1e-4
    iql = B.IQL(46, 4, B.BaselineConfig(critic_hidden=(16,), actor_hidden=(16,), normalize_obs=True), mean, std)
    assert max(export_all("iql", iql, str(tmp_path / "i"))["policy"].values()) < 1e-4


def test_baseline_checkpoint_round_trip():
    from integrations.drone_mujoco.safe_offline.run import build_baseline
    from reinforcement_learning.epiflow import baselines as B

    cfg = B.BaselineConfig(critic_hidden=(8,), actor_hidden=(8,), normalize_obs=True)
    m = B.IQL(46, 4, cfg, np.zeros(46), np.ones(46))
    ck = {"kind": "iql", "config": cfg.to_dict(), "obs_dim": 46, "act_dim": 4, "obs_mean": m.norm.mean,
          "obs_std": m.norm.std, "state": m.state_dict()}
    m2 = build_baseline(ck)
    x = torch.randn(3, 46)
    assert torch.equal(m.act(x), m2.act(x))


def test_scripted_pilot_flies_the_fixed_track():
    pytest.importorskip("mujoco")
    from integrations.drone_mujoco.rl import x2_gate_env as X
    from integrations.drone_mujoco.safe_offline.scripted import GatePilot

    env = X.BatchX2GateEnv(1, X.eval_config("nominal"), seed=1, auto_reset=False)
    obs, pilot = env.reset(seed=1), GatePilot()
    for _ in range(env.cfg.max_steps):
        obs, _, term, trunc, info = env.step(pilot(obs))
        if term[0] or trunc[0]:
            break
    assert info["success"][0], (info["gates"][0], info["crash_kind"][0])


def test_qs_filter_keeps_safe_actions_and_never_lowers_q_s(tmp_path):
    from integrations.drone_mujoco.safe_offline.heldout import load_policy
    from reinforcement_learning.epiflow import epiflow as ef

    torch.manual_seed(0)
    cfg = ef.EpiFlowConfig(critic_hidden=(16,), actor_hidden=(16,))
    agent = ef.EpiFlow(46, 4, cfg, (-3.0, 2.0))
    torch.save(ef.checkpoint(agent), tmp_path / "agent.pt")
    plain = load_policy("epiflow", str(tmp_path / "agent.pt"))
    filt = load_policy("epiflow_qs_filter", str(tmp_path / "agent.pt"))
    x = np.random.default_rng(1).normal(size=(256, 46)).astype(np.float32)
    a0, a1 = plain(x), filt(x)
    with torch.no_grad():
        q0, q1 = (agent.q_s(agent.norm(torch.as_tensor(x)), torch.as_tensor(a)).min(0).values.numpy() for a in (a0, a1))
    assert 0 < (q0 < 0).sum() < len(x)  # both cases occur
    np.testing.assert_allclose(a1[q0 >= 0], a0[q0 >= 0])
    assert np.all(q1 >= q0 - 1e-6)


def test_teacher_policy_is_the_flow_teacher_of_the_checkpoint(tmp_path):
    from integrations.drone_mujoco.safe_offline.heldout import load_policy
    from reinforcement_learning.epiflow import epiflow as ef

    torch.manual_seed(0)
    cfg = ef.EpiFlowConfig(critic_hidden=(16,), actor_hidden=(16,))
    agent = ef.EpiFlow(46, 4, cfg, (-3.0, 2.0), np.full(46, 0.5), np.full(46, 2.0))
    torch.save(ef.checkpoint(agent), tmp_path / "agent.pt")
    teacher = load_policy("epiflow_teacher", str(tmp_path / "agent.pt"))
    x = np.random.default_rng(2).normal(size=(64, 46)).astype(np.float32)
    with torch.no_grad():
        want = ef.euler_sample(agent.teacher, agent.norm(torch.as_tensor(x)), torch.zeros(64, 4), cfg.flow_steps)
    np.testing.assert_allclose(teacher(x), want.clamp(-1, 1).numpy(), atol=1e-6)
    assert not np.allclose(teacher(x), load_policy("epiflow", str(tmp_path / "agent.pt"))(x))
