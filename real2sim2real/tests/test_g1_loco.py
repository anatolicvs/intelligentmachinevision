"""The G1 walking controller: model, observation layout, standing, and the rule that the player never sets qpos.

The tests that need a trained policy skip when policy.onnx is missing (folder $R2S_G1_LOCO,
default $IMV_DATA/real2sim2real/g1_loco; slurms/r2s_g1_loco.sh writes it).
"""
import copy
import inspect
import json
import re

import mujoco
import numpy as np
import pytest

from real2sim2real.robots.g1_loco import arms as A
from real2sim2real.robots.g1_loco import layout as L
from real2sim2real.robots.g1_loco import model as M
from real2sim2real.robots.g1_loco import player as P

ONNX = P.default_onnx()
needs_policy = pytest.mark.skipif(not ONNX.exists(), reason=f"no trained policy at {ONNX}")


@pytest.fixture(scope="module")
def model():
    return M.build_model()


def test_model_groups_and_default_key(model):
    ix = M.Index(model)
    assert (model.nu, model.nq, model.nv) == (43, 50, 49)
    assert len(ix.a_pol) == 15 and len(ix.a_arm) == 14 and len(ix.a_hand) == 14
    assert len(set(ix.a_pol) | set(ix.a_arm) | set(ix.a_hand)) == 43
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, model.key("knees_bent").id)
    for i in range(model.nu):  # ctrl of the key = default angle of the joint that the actuator drives
        j = model.joint(model.actuator_trnid[i, 0]).name
        assert d.ctrl[i] == pytest.approx(L.DEFAULT_POSE[j])
        assert d.qpos[model.joint(j).qposadr[0]] == pytest.approx(L.DEFAULT_POSE[j])
    lo, hi = model.jnt_range[1:].T
    q = d.qpos[7:]
    assert np.all(q >= lo - 1e-9) and np.all(q <= hi + 1e-9)
    # Contacts only through the three explicit pairs.
    assert model.npair == 3 and not np.any(model.geom_contype) and not np.any(model.geom_conaffinity)


def test_payload_adds_mass_at_the_palm():
    m0, m1 = M.build_model(), M.build_model(("right", 0.3))
    assert m1.body_subtreemass[0] - m0.body_subtreemass[0] == pytest.approx(0.3)
    assert m1.body("right_payload").parentid == m1.body("right_wrist_yaw_link").id


def test_gait_clock_stand_and_walk():
    dt = 2 * np.pi * L.CTRL_DT * L.PLAYER_GAIT_FREQ
    walk, stand = np.array([0.4, 0.0, 0.0]), np.zeros(3)
    assert np.array_equal(L.initial_phase(stand), L.STAND_PHASE)
    p = L.advance_phase(L.STAND_PHASE, walk, dt)          # leaving stand: restart at (0, pi) + dt
    assert p == pytest.approx(np.fmod(L.WALK_PHASE0 + dt + np.pi, 2 * np.pi) - np.pi)
    assert np.array_equal(L.advance_phase(p, stand, dt), L.STAND_PHASE)
    q = L.WALK_PHASE0.copy()
    for _ in range(1000):
        q = L.advance_phase(q, walk, dt)
    assert np.all(np.abs(q) <= np.pi) and abs(abs(q[0] - q[1]) - np.pi) < 1e-6  # legs stay half a cycle apart


def test_arm_targets_smooth_and_inside_limits(model):
    ix = M.Index(model)
    seq = A.TargetSequence(ix.default_arm, ix.arm_range, np.random.default_rng(0))
    prev, steps = seq.current(), []
    for _ in range(3000):
        seq.advance(L.CTRL_DT)
        cur = seq.current()
        steps.append(np.max(np.abs(cur - prev)))
        prev = cur
        assert np.all(cur >= ix.arm_range[:, 0]) and np.all(cur <= ix.arm_range[:, 1])
    # Largest target change per 20 ms step: bounded by 1.5 x range / (1 s / 20 ms) for a 1 s segment.
    assert max(steps) < 1.5 * np.max(np.ptp(ix.arm_range, axis=1)) * L.CTRL_DT / A.SEGMENT_S[0] + 1e-9


def test_observation_pack_order():
    parts = {name: np.full(n, i, float) for i, (name, n) in enumerate(L.OBS_FIELDS)}
    o = L.pack_obs(parts)
    assert o.shape == (L.OBS_SIZE,) == (89,)
    for i, (name, _) in enumerate(L.OBS_FIELDS):
        assert np.all(o[L.obs_slices()[name]] == i)


@needs_policy
def test_observation_layout_matches_training():
    meta = json.loads((ONNX.parent / "policy_meta.json").read_text())
    assert [tuple(f) for f in meta["obs_fields"]] == list(L.OBS_FIELDS)
    assert tuple(meta["policy_joints"]) == L.POLICY_JOINTS and tuple(meta["arm_joints"]) == L.ARM_JOINTS
    assert meta["action_scale"] == L.ACTION_SCALE and meta["ctrl_dt"] == L.CTRL_DT
    assert meta["check_onnx_vs_jax_max_abs"] < 1e-4
    import onnxruntime as ort
    s = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    assert s.get_inputs()[0].shape[1] == L.OBS_SIZE and s.get_outputs()[0].shape[1] == len(L.POLICY_JOINTS)
    # States and observations saved from the MJX training task (noise off), replayed through the player.
    assert P.crosscheck_from_npz(ONNX.parent / "obs_crosscheck.npz") < 1e-4


@needs_policy
def test_standing_five_seconds_does_not_fall():
    p = P.G1LocoPlayer(ONNX)
    p.reset(command=(0.0, 0.0, 0.0))
    xy0 = p.data.qpos[:2].copy()
    for _ in range(int(5.0 / L.CTRL_DT)):
        p.step((0.0, 0.0, 0.0))
        assert not p.fallen()
    assert p.data.qpos[2] > 0.6
    assert np.linalg.norm(p.data.qpos[:2] - xy0) < 0.5


@needs_policy
def test_player_never_writes_qpos_after_reset():
    # Static: in the player source, qpos is assigned only inside reset().
    src = inspect.getsource(P.G1LocoPlayer)
    for name, fn in inspect.getmembers(P.G1LocoPlayer, inspect.isfunction):
        if name != "reset":
            assert not re.search(r"qpos\[[^\]]*\]\s*=(?!=)|\.qpos\s*=(?!=)", inspect.getsource(fn)), name
    assert "qpos" in src
    # Dynamic: each control step equals 10 plain mj_step calls on a copy with the same ctrl.
    p = P.G1LocoPlayer(ONNX)
    rng = np.random.default_rng(1)
    arm = A.TargetSequence(p.ix.default_arm, p.ix.arm_range, rng)
    p.reset(command=(0.4, 0.0, 0.2), arm_pose=arm.current())
    for t in range(100):
        shadow = copy.copy(p.data)
        p.step((0.4, 0.0, 0.2) if t < 60 else (0.0, 0.0, 0.0), arm.current())
        arm.advance(L.CTRL_DT)
        shadow.ctrl[:] = p.data.ctrl
        for _ in range(L.N_SUBSTEPS):
            mujoco.mj_step(p.model, shadow)
        assert np.array_equal(shadow.qpos, p.data.qpos) and np.array_equal(shadow.qvel, p.data.qvel)


def test_push_gap_interval():
    """Equal policies give a gap of exactly 0. A policy that wins every fourth trial more gives a gap near 0.25."""
    from real2sim2real.robots.g1_loco import push_test as P
    a = np.random.default_rng(0).random((P.DIRECTIONS, len(P.SPEEDS), 40)) < 0.5
    assert P.gap_ci95(a, a) == [0.0, 0.0]
    b = a.copy()
    b[..., ::4] = True
    c = a.copy()
    c[..., ::4] = False
    lo, hi = P.gap_ci95(b, c)
    assert lo < 0.25 < hi and hi - lo < 0.08


def test_strongest_survived_push():
    """The last push before the first fall counts, also when a stronger push is survived again."""
    from real2sim2real.robots.g1_loco import push_test as P
    ok = np.ones((len(P.FORCES), 3), bool)
    ok[4, 1] = False                       # one fall at the fifth force
    ok[0:, 2] = False                      # falls at every force
    assert P.strongest_survived(ok).tolist() == [P.FORCES[-1], P.FORCES[3], 0]
