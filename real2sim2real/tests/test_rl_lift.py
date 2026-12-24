"""The lift task of real2sim2real/rl: observation, controller, reward and curriculum on the CPU; both engines on a GPU."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the dexrl environment (real2sim2real/envs/dexrl.sh)")
from real2sim2real.rl import task as K  # noqa: E402

ROOT = Path(os.environ.get("R2S_ROOT", Path(os.environ.get("IMV_DATA", Path.home() / "imv_data")) / "real2sim2real"))
ROBOT = ROOT / "openarm_release" / "video" / "robot.openarm"
needs_scene = pytest.mark.skipif(not (ROBOT / "task.json").exists(), reason="needs the OpenArm scene of the release")


def frame(yaw: float = 0.0, origin=(0.0, 0.0, 0.0)) -> K.Frame:
    c, s = math.cos(yaw), math.sin(yaw)
    return K.Frame(base_pos=torch.tensor(origin), base_mat=torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]),
                   ready=torch.zeros(8), lo=-torch.ones(8), hi=torch.ones(8), kp=torch.full((7,), 100.0), open_sign=1.0,
                   lift_ok_m=0.03, hold_radius_m=0.06)


def state(n: int = 1, **change) -> K.State:
    eye = torch.eye(3).expand(n, 3, 3)
    s = dict(q=torch.zeros(n, 8), qd=torch.zeros(n, 8), target=torch.zeros(n, 8), action=torch.zeros(n, 8), grip_pos=torch.zeros(n, 3),
             grip_mat=eye, obj_pos=torch.zeros(n, 3), obj_mat=eye, obj_vel=torch.zeros(n, 6), grasp_point=torch.zeros(n, 3),
             z0=torch.zeros(n), step=torch.zeros(n), touch=torch.zeros(n, 2), other=torch.zeros(n), neighbours_m=torch.zeros(n),
             friction=torch.ones(n), mass=torch.ones(n))
    return K.State(**{**s, **change})


def test_observation_does_not_depend_on_where_the_scan_put_the_origin():
    rng = np.random.default_rng(0)
    R = torch.linalg.qr(torch.tensor(rng.normal(size=(2, 1, 3, 3)), dtype=torch.float32)).Q
    p = torch.tensor(rng.normal(size=(3, 1, 3)), dtype=torch.float32)
    v = torch.tensor(rng.normal(size=(1, 6)), dtype=torch.float32)
    a = K.observe(state(grip_pos=p[0], grip_mat=R[0], obj_pos=p[1], obj_mat=R[1], obj_vel=v, grasp_point=p[2], z0=p[1][:, 2] - 0.02), frame())
    moved, shift = frame(0.8, (1.0, -2.0, 0.3)), torch.tensor([1.0, -2.0, 0.3])
    B = moved.base_mat
    q = [x @ B.T + shift for x in p]
    b = K.observe(state(grip_pos=q[0], grip_mat=B @ R[0], obj_pos=q[1], obj_mat=B @ R[1], grasp_point=q[2], z0=q[1][:, 2] - 0.02,
                        obj_vel=torch.cat([v[:, :3] @ B.T, v[:, 3:]], 1)), moved)
    assert a[0].shape == (1, K.N_POLICY) and a[1].shape == (1, K.N_CRITIC)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-5)


def test_policy_does_not_see_friction_mass_or_contacts():
    hidden = dict(friction=torch.tensor([0.05]), mass=torch.tensor([1.3]), touch=torch.ones(1, 2), neighbours_m=torch.tensor([0.1]))
    (p0, c0), (p1, c1) = K.observe(state(), frame()), K.observe(state(**hidden), frame())
    assert torch.equal(p0, p1) and not torch.equal(c0, c1)


def test_controller_step_leash_limits_and_gravity():
    f = frame()
    a = torch.full((1, 8), 5.0)                                 # clipped to 1
    t = K.next_target(a, torch.zeros(1, 8), torch.zeros(1, 8), f)
    assert torch.allclose(t[0, :7], torch.full((7,), K.ARM_STEP_RAD)) and math.isclose(float(t[0, 7]), K.FINGER_STEP_RAD, rel_tol=1e-6)
    for _ in range(100):
        t = K.next_target(a, t, torch.zeros(1, 8), f)
    assert torch.allclose(t[0, :7], torch.full((7,), K.LEASH_RAD)) and float(t[0, 7]) == 1.0
    u = K.motor_command(torch.zeros(1, 8), torch.full((1, 7), 10.0), f)
    assert torch.allclose(u[0, :7], torch.full((7,), 0.1)) and float(u[0, 7]) == 0.0


def test_a_knocked_object_earns_no_lift_and_the_success_rule_is_the_one_of_the_script():
    f, up = frame(), torch.tensor([[0.0, 0.0, 0.08]])
    held = state(obj_pos=up, grip_pos=up, grasp_point=up, touch=torch.ones(1, 2))
    flying = state(obj_pos=up, grip_pos=torch.tensor([[0.3, 0.0, 0.0]]), grasp_point=up)
    zero = torch.zeros(1, 8)
    assert K.reward(held, f, zero)[1]["lift"] == pytest.approx(4.0) and K.reward(flying, f, zero)[1]["lift"] == 0
    assert bool(K.success(held, f)) and not bool(K.success(flying, f))
    propped = state(obj_pos=up, grip_pos=up, grasp_point=up, touch=torch.ones(1, 2), other=torch.ones(1))
    assert not bool(K.success(propped, f))


def test_curriculum_opens_a_level_only_after_enough_wins():
    c = K.Curriculum(levels=2)
    assert c.ranges()["friction_low"] == pytest.approx(0.8)
    c.record(50, 60, need=100)
    assert c.level == 0                                         # not enough episodes yet
    c.record(30, 40, need=100)
    assert c.level == 1 and c.success_rate == pytest.approx(0.8)
    c.record(10, 100, need=100)
    assert c.level == 1
    c.record(100, 100, need=100), c.record(100, 100, need=100)
    assert c.level == 2 and c.ranges()["friction_low"] == pytest.approx(0.04) and c.ranges()["jitter_m"] == pytest.approx(0.04)


@needs_scene
def test_the_same_actions_move_the_arm_alike_in_both_engines():
    """Fixed actions in free space: Warp with the training settings against MuJoCo C with the settings of the file."""
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("gymnasium")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from real2sim2real.rl.evaluate import Rollout
    from real2sim2real.rl.lift_env import LiftEnv
    env = LiftEnv(ROBOT, 4, curriculum=K.Curriculum(jitter_m=(0.0, 0.0), friction_low=(1.0, 1.0)))
    env.reset()
    one = Rollout(ROBOT, 0, 0.0, None)
    env.qpos[:, env.q_adr[:7]] = one._t(one.d.qpos[one.sc.q_adr[:7]]).to(env.device)   # no noise of the reset
    env.target.copy_(one.target.to(env.device).expand(4, -1))
    rng = np.random.default_rng(0)
    a = torch.tensor(rng.uniform(-0.5, 0.5, 8), dtype=torch.float32)[None]
    a[:, 3] = 0.6                                               # elbow: away from the table
    for _ in range(12):
        obs, *_ = env.step(a.to(env.device).expand(4, -1))
        one.step(a)
    p, _ = K.observe(one.state(), one.sc.frame)
    x, y = env.state(), one.state()
    assert float((x.grip_pos[0].cpu() - y.grip_pos[0]).norm()) < 0.003
    assert float((x.q[0].cpu() - y.q[0]).abs().max()) < 0.01
    assert float((obs["policy"][0].cpu() - p[0]).abs().max()) < 0.1
    assert float((obs["policy"][0] - obs["policy"][3]).abs().max()) < 1e-3
