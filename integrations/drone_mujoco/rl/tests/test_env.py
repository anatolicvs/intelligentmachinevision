"""Tests of the gate environment, the PID baseline and the evaluation statistics.

    python -m pytest -q integrations/drone_mujoco/rl/tests/test_env.py
"""

import math

import numpy as np
import pytest

from integrations.drone_mujoco.rl import x2_gate_env as E
from integrations.drone_mujoco.rl.evaluate import bootstrap_ci, wilson
from integrations.drone_mujoco.rl.pid_baseline import CascadePID, split_obs
from integrations.drone_mujoco.scene import course as C


def _env(name="nominal", **kw):
    cfg = E.eval_config(name)
    for k, v in kw.items():
        setattr(cfg, k, v)
    env = E.BatchX2GateEnv(1, cfg, seed=0, auto_reset=False)
    env.reset(seed=0)
    return env


def test_gymnasium_api():
    from gymnasium.utils.env_checker import check_env

    env = E.X2GateEnv(E.stage_config("randomized"))
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=3)
    assert obs.shape == (E.OBS_DIM,)
    assert len(info["layout"]) == 3


def test_hover_action_holds_altitude():
    env = _env()
    for _ in range(100):
        env.step(np.zeros((1, 4)))
    np.testing.assert_allclose(env.datas[0].qpos[:3], C.GATE_SPEC["start_pos"], atol=0.01)


def test_observation_frames():
    """At the start the nose (x_F) points at the first gate: its centre lies ahead (+x_F) in the observation."""
    env = _env()
    o = split_obs(env.obs[0])
    centre = o["gate1_f"].mean(0)
    assert centre[0] > 1.5
    np.testing.assert_allclose(o["R_wf"][:, 0], [-1.0, 0.0, 0.0], atol=1e-12)  # nose = world -x


def _place(env, pos, vel):
    d = env.datas[0]
    d.qpos[0:3] = pos
    d.qvel[0:3] = vel
    import mujoco

    mujoco.mj_forward(env.models[0], d)
    env.prev_dist[0] = np.linalg.norm(env.tgt_pos[0, env.next_idx[0]] - pos)  # a teleport is no progress


def test_gate_pass_detection():
    env = _env()
    gp, gR = env.tgt_pos[0, 0], env.tgt_R[0, 0]
    _place(env, gp + 0.04 * gR[:, 0], -3.0 * gR[:, 0])
    _, _, term, _, info = env.step(np.zeros((1, 4)))
    assert info["gate_passed"][0] and not term[0]
    assert env.next_idx[0] == 1


def test_missed_gate_and_contact():
    env = _env()
    gp, gR = env.tgt_pos[0, 0], env.tgt_R[0, 0]
    _place(env, gp + 0.04 * gR[:, 0] + 1.5 * gR[:, 1], -3.0 * gR[:, 0])
    _, r, term, _, info = env.step(np.zeros((1, 4)))
    assert term[0] and info["crash_kind"][0] == "missed_gate" and r[0] < -4
    env = _env()
    post = env.models[0].geom("red_gate_post_left").id
    _place(env, env.datas[0].geom_xpos[post] + np.array([0.22, 0.0, 0.0]), np.array([-3.0, 0.0, 0.0]))
    _, _, term, _, info = env.step(np.zeros((1, 4)))
    assert term[0] and info["crash_kind"][0] == "contact"


def test_latency_delays_the_response():
    def first_response(latency):
        env = _env()
        env.conditions[0]["latency_s"] = latency
        env.lat_sub[0] = round(latency * env.cfg.rate_hz)
        rates = []
        for t in range(6):
            a = np.zeros((1, 4))
            a[0, 1] = 0.4
            env.step(a)
            rates.append(env.datas[0].qvel[3])
        return np.abs(np.array(rates))

    fast, slow = first_response(0.0), first_response(0.04)
    assert fast[0] > 0.05 and slow[0] < 1e-9  # 40 ms = two control periods of delay
    assert slow[3] > 0.05


def test_same_seed_same_rollout():
    def roll():
        env = E.BatchX2GateEnv(2, E.stage_config("randomized"), seed=5)
        env.reset(seed=5)
        out = []
        for _ in range(20):
            o, *_ = env.step(np.full((2, 4), 0.05))
            out.append(o)
        return np.array(out)

    np.testing.assert_array_equal(roll(), roll())


def test_pid_flies_the_nominal_course():
    env = _env()
    pid = CascadePID(1)
    obs = env.obs.copy()
    for _ in range(env.cfg.max_steps):
        obs, _, term, trunc, info = env.step(pid.act(obs))
        if term[0] or trunc[0]:
            break
    assert info["success"][0], info["crash_kind"][0]


def test_wilson_and_bootstrap():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson(0, 10)[0] == 0.0
    lo, hi = bootstrap_ci(np.arange(100))
    assert lo < 49.5 < hi and hi - lo < 15
    assert math.isnan(wilson(0, 0)[0])
