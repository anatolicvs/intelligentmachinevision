"""G1 robot and demos stages on the synthetic truth scene (assets.truth chain): walk, friction grasp, no shortcuts.

The tests that drive the walking policy skip when policy.onnx is missing (folder $R2S_G1_LOCO,
default $IMV_DATA/real2sim2real/g1_loco; slurms/r2s_g1_loco.sh writes it).
"""
import inspect
import json
import os
import re

import numpy as np
import pytest

from real2sim2real.core import audit as A
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle
from real2sim2real.core.registry import PluginSpec
from real2sim2real.plugins import robot_g1 as P
from real2sim2real.robots import g1 as G
from real2sim2real.robots.g1_loco import layout as L
from real2sim2real.robots.g1_loco import model as M
from real2sim2real.robots.g1_loco import player as LP

os.environ.setdefault("MUJOCO_GL", "egl")
ONNX = LP.default_onnx()
needs_policy = pytest.mark.skipif(not ONNX.exists(), reason=f"no trained walking policy at {ONNX}")
ROBOT = PluginSpec(name="robot.g1", stage="robot", env="core", entry="real2sim2real.plugins.robot_g1:robot",
                   defaults={"lift_m": 0.08, "fovy": 70.0})
DEMOS = PluginSpec(name="demos.g1_expert", stage="demos", env="core", entry="real2sim2real.plugins.robot_g1:demos",
                   defaults={"n_episodes": 50, "seed": 0, "record": True})
MOVABLE = ["tea_tin", "mug", "box", "block"]


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    b = SceneBundle(tmp_path_factory.mktemp("g1") / "tabletop").create()
    dispatch.run(b, "capture.synthetic", {"n_frames": 4, "width": 160, "height": 120})
    for p in ("assets.truth", "physics.truth", "curate.truth", "export.mujoco_urdf"):
        dispatch.run(b, p)
    dispatch.run(b, ROBOT)
    return b


@pytest.fixture(scope="module")
def task(scene):
    return G.Task.from_json(json.loads((scene.stage_dir("robot") / "task.json").read_text()))


@pytest.fixture(scope="module")
def env(scene, task):
    if not ONNX.exists():
        pytest.skip(f"no trained walking policy at {ONNX}")
    e = G.G1Env(scene.stage_dir("robot") / task.raw["scene_xml"], task)
    yield e
    e.close()


def _collide(m, g1, g2) -> bool:
    return bool((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1]))


def _hold_action() -> np.ndarray:
    """Stand still with the default arm pose and open hands."""
    return np.r_[np.zeros(3), [L.DEFAULT_POSE[j] for j in G.JOINTS]]


def test_composition_loads_and_audit_is_clean(scene, task):
    import mujoco
    rdir = scene.stage_dir("robot")
    raw = task.raw
    m = mujoco.MjModel.from_xml_path(str(rdir / "scene_robot.xml"))
    assert A.audit_model(m, raw["movable"]).ok and raw["audit"]["ok"]
    assert raw["target"] == "tea_tin" and set(raw["distractors"]) == {"mug", "box", "block"}
    assert raw["actuators"] == list(G.ACTION_NAMES) and len(raw["actuators"]) == len(raw["state"]) == 31
    # The pelvis is a free body at qpos[0:7]; nothing holds it or an object.
    j = m.body_jntadr[m.body("pelvis").id]
    assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.jnt_qposadr[j] == 0
    assert m.neq == 0 and m.nmocap == 0
    # The legs see the walking model of training: same actuators, gains and joint damping.
    ref = M.build_model()
    assert [m.actuator(i).name for i in range(m.nu)] == [ref.actuator(i).name for i in range(ref.nu)]
    assert np.allclose(m.actuator_gainprm, ref.actuator_gainprm) and np.allclose(m.actuator_biasprm, ref.actuator_biasprm)
    assert np.allclose(m.dof_damping[:ref.nv], ref.dof_damping) and np.allclose(m.dof_armature[:ref.nv], ref.dof_armature)
    assert m.npair == ref.npair == 3 and m.opt.timestep == raw["physics_timestep"] == 0.002 and raw["substeps"] == 50
    # Contacts: the fingers touch the target with physical friction; no robot geom touches the floor.
    robot = {g for g in range(m.ngeom) if m.geom_contype[g] == G.ROBOT_CONTYPE}
    fingers = [g for g in robot if m.body(m.geom_bodyid[g]).name.startswith("right_hand_")]
    tin = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("tea_tin").id and m.geom_contype[g]]
    assert len(fingers) == 7 and all(m.geom_friction[g, 0] <= 1.2 and m.geom_condim[g] == 4 for g in fingers)
    assert all(_collide(m, f, t) for f in fingers for t in tin)
    table = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("table").id and m.geom_contype[g]]
    assert all(_collide(m, f, t) for f in fingers for t in table)
    assert not any(_collide(m, g, m.geom("floor").id) for g in robot)
    assert not any(_collide(m, a, b) for a in fingers for b in robot)  # no self contact, as in training
    # The goal disk lies on the table top, on the place side.
    top = G.TableTop.from_json(raw["table_top"])
    assert top.contains(task.goal_center, task.goal_radius) and abs(raw["goal_region"]["z"] - top.z) < 1e-6
    n2, _, _, h2 = G.side_frame(top, task.place_normal)
    assert (task.goal_center - top.center) @ n2 > h2 - 0.2


def test_injected_shortcuts_are_caught(scene):
    import mujoco
    xml = str(scene.stage_dir("robot") / "scene_robot.xml")
    spec = mujoco.MjSpec.from_file(xml)
    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1="right_hand_index_1_link", name2="tea_tin",
                      objtype=mujoco.mjtObj.mjOBJ_BODY)
    m = spec.compile()
    rep = A.audit_model(m, MOVABLE)
    assert any("weld" in v for v in rep.violations), rep.violations
    with pytest.raises(A.ShortcutError, match="weld"):
        A.GuardedSim(m, mujoco.MjData(m), MOVABLE)
    sticky = mujoco.MjSpec.from_file(xml)
    pad = next(g for g in sticky.geoms if g.parent.name == "right_hand_index_1_link" and g.contype)
    pad.friction = [200, 0.005, 0.0001]  # the OpenReal2Sim pad value
    assert any("friction" in v for v in A.audit_model(sticky.compile(), MOVABLE).violations)


def test_cameras_render_and_see_the_table(scene, task):
    """Exterior and wrist views with the robot at the grasp stance and the right hand raised (a fresh MjData)."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(scene.stage_dir("robot") / "scene_robot.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("knees_bent").id)
    tin = d.xpos[m.body("tea_tin").id][:2]
    xy, yaw = G.stance_for(tin, task.grasp_normal, task.reach)
    d.qpos[:2], d.qpos[3:7] = xy, [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    for names, q in ((G.ARM_R, task.ready_right), (G.ARM_L, task.ready_left)):
        for jn, v in zip(names, q):
            d.qpos[m.joint(jn).qposadr[0]] = v
    mujoco.mj_forward(m, d)
    table = m.body("table").id
    with mujoco.Renderer(m, G.IMAGE_SIZE, G.IMAGE_SIZE) as r:
        for cam in ("exterior", "wrist"):
            r.update_scene(d, camera=cam)
            img = r.render()
            assert img.shape == (G.IMAGE_SIZE, G.IMAGE_SIZE, 3) and img.dtype == np.uint8 and img.std() > 10
            r.enable_segmentation_rendering()
            r.update_scene(d, camera=cam)
            seg = r.render()
            r.disable_segmentation_rendering()
            geoms = set(np.unique(seg[..., 0][seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)]).tolist())
            bodies = {int(m.geom_bodyid[g]) for g in geoms}
            assert table in bodies, cam
            if cam == "exterior":
                assert m.body("tea_tin").id in bodies and m.geom("goal_region").id in geoms
                assert m.body("pelvis").id in bodies or m.body("torso_link").id in bodies


@needs_policy
def test_robot_stands_five_seconds(env):
    env.reset(0)
    xy0 = env.base_pose()[:2]
    for _ in range(int(5 * G.CONTROL_HZ)):
        env.step(_hold_action())
        assert not env.fell
    assert env.d.qpos[2] > 0.6 and np.linalg.norm(env.base_pose()[:2] - xy0) < 0.2
    assert env.state()["state"].shape == (31,)


@needs_policy
def test_guard_is_active_and_refuses_teleport(env):
    env.reset(3)
    assert isinstance(env.sim, A.GuardedSim) and env.player.sim is env.sim
    env.step(_hold_action())
    a = env.m.jnt_qposadr[env.m.joint("tea_tin_free").id]
    env.d.qpos[a + 2] += 0.05
    with pytest.raises(A.ShortcutError, match="outside step"):
        env.step(_hold_action())
    env.reset(3)
    env.d.xfrc_applied[env.body["tea_tin"], 2] = 1.0
    with pytest.raises(A.ShortcutError, match="external force"):
        env.step(_hold_action())


@needs_policy
def test_every_physics_step_goes_through_the_guard(env, monkeypatch):
    import mujoco
    calls = {"guard": 0, "mj_step": 0}
    guard_step, mj_step = A.GuardedSim.step, mujoco.mj_step

    def counted_guard(self, ctrl):
        calls["guard"] += 1
        return guard_step(self, ctrl)

    def counted_mj_step(*args, **kw):
        calls["mj_step"] += 1
        return mj_step(*args, **kw)
    monkeypatch.setattr(A.GuardedSim, "step", counted_guard)
    monkeypatch.setattr(mujoco, "mj_step", counted_mj_step)
    r = G.run_episode(env, 11)
    assert r["ticks"] > 100
    assert calls["guard"] == r["ticks"] * G.WALK_TICKS * L.N_SUBSTEPS == calls["mj_step"]
    # The robot state is written only in reset: no qpos assignment in step, the expert or the player step.
    pattern = r"qpos\[[^\]]*\]\s*=(?!=)|\.qpos\s*=(?!=)"
    for fn in (G.G1Env.step, G.Expert.run, LP.G1LocoPlayer.step, LP.G1LocoPlayer._physics):
        assert not re.search(pattern, inspect.getsource(fn)), fn.__qualname__


@needs_policy
def test_expert_succeeds_on_fixed_seeds(scene):
    rows = P.run_many(scene.stage_dir("robot"), list(range(10)), None, workers=10)
    wins = sum(r["success"] for r in rows)
    assert wins >= 6, [(r["seed"], r["failure_mode"]) for r in rows]
    assert not any(r["fell"] for r in rows)
    held = [r for r in rows if "slip_mm" in r]
    assert held and max(r["slip_mm"] for r in held) < 10.0  # friction holds the target while the robot walks
    assert min(r["carry_force_min_N"] for r in held) > held[0]["weight_N"]


@needs_policy
def test_demos_record_episodes(scene):
    stats = dispatch.run(scene, DEMOS, {"n_episodes": 2, "seed": 100, "workers": 2})
    out = scene.stage_dir("demos")
    index = json.loads((out / "dataset_index.json").read_text())
    assert stats["episodes"] == 2 and stats["guard"].startswith("GuardedSim") and len(index["episodes"]) == 2
    assert index["control_hz"] == 10.0 and index["cameras"] == ["exterior", "wrist"]
    assert json.loads((out / "demo_stats.json").read_text())["episodes"] == 2
    ep = np.load(out / index["episodes"][0]["file"])
    n = ep["actions"].shape[0]
    assert n == index["episodes"][0]["steps"]
    assert ep["exterior_rgb"].shape == ep["wrist_rgb"].shape == (n, 224, 224, 3) and ep["wrist_rgb"].dtype == np.uint8
    assert ep["state"].shape == ep["actions"].shape == (n, 31) and ep["state"].dtype == np.float32
    assert list(ep["actuators"]) == list(G.ACTION_NAMES) and list(ep["state_names"]) == list(G.STATE_NAMES)
    assert ep["base_pose"].shape == (n, 3) and ep["target_pose"].shape == (n, 7) and ep["phase"].shape == (n,)
    assert str(ep["instruction"]) == index["instruction"]
    assert np.allclose(np.diff(ep["timestamp"]), 0.1, atol=1e-4) and float(ep["physics_dt"]) == 0.002
    lo, hi = L.CMD_LOW, L.CMD_HIGH
    assert np.all(ep["actions"][:, :3] >= lo - 1e-6) and np.all(ep["actions"][:, :3] <= hi + 1e-6)
    assert bool(ep["success"]) == index["episodes"][0]["success"]
