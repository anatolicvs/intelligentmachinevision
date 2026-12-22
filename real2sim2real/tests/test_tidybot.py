"""TidyBot robot and demos stages on the synthetic truth scene (assets.truth chain)."""
import json
import os

import numpy as np
import pytest
import yaml

from real2sim2real.core import audit as A
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle
from real2sim2real.core.registry import PACKAGE_DIR, Registry
from real2sim2real.plugins import robot_tidybot as P
from real2sim2real.robots import tidybot as T

os.environ.setdefault("MUJOCO_GL", "egl")

ENTRIES = [
    {"name": "robot.tidybot", "stage": "robot", "env": "core",
     "entry": "real2sim2real.plugins.robot_tidybot:robot", "license": "Apache-2.0 (own code)"},
    {"name": "demos.tidybot_expert", "stage": "demos", "env": "core",
     "entry": "real2sim2real.plugins.robot_tidybot:demos", "license": "Apache-2.0 (own code)"},
]
MOVABLE = ["tea_tin", "mug", "box", "block"]


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    """The registry of the repository plus the TidyBot entries, if plugins.yaml does not list them yet."""
    items = yaml.safe_load((PACKAGE_DIR / "plugins.yaml").read_text())
    known = {i["name"] for i in items}
    items += [e for e in ENTRIES if e["name"] not in known]
    path = tmp_path_factory.mktemp("registry") / "plugins.yaml"
    path.write_text(yaml.safe_dump(items))
    return Registry.load(path)


@pytest.fixture(scope="module")
def scene(tmp_path_factory, registry):
    b = SceneBundle(tmp_path_factory.mktemp("r2s") / "tabletop").create()
    dispatch.run(b, "capture.synthetic", {"n_frames": 4, "width": 160, "height": 120}, registry=registry)
    for p in ("assets.truth", "physics.truth", "curate.truth", "export.mujoco_urdf", "robot.tidybot"):
        dispatch.run(b, p, registry=registry)
    return b


@pytest.fixture(scope="module")
def env(scene):
    rdir = scene.stage_dir("robot")
    task = T.Task.from_json(json.loads((rdir / "task.json").read_text()))
    e = T.TidyBotEnv(rdir / task.raw["scene_xml"], task)
    yield e
    e.close()


def test_composition_loads_and_audit_is_clean(scene):
    import mujoco
    rdir = scene.stage_dir("robot")
    task = json.loads((rdir / "task.json").read_text())
    m = mujoco.MjModel.from_xml_path(str(rdir / "scene_robot.xml"))
    assert [m.actuator(i).name for i in range(m.nu)] == task["actuators"] == [T.PREFIX + a for a in T.ACTUATORS]
    assert A.audit_model(m, task["movable"]).ok and task["audit"]["ok"]
    assert task["target"] == "tea_tin" and set(task["distractors"]) == {"mug", "box", "block"}
    assert task["instruction"] == "put the tea tin in the goal area"
    # The goal disk lies on the table top, inside the reach band of the arm.
    top = T.TableTop.from_json(task["table_top"])
    goal = task["goal_region"]
    assert abs(top.z - 0.74) < 1e-3 and abs(goal["z"] - top.z) < 1e-6
    assert top.contains(goal["center"], goal["radius"])
    r = np.linalg.norm(np.array(goal["center"]) - task["arm_xy"])
    assert task["reach"]["radius_m"][0] <= r <= task["reach"]["radius_m"][1]
    # The base stands on the floor beside the table, not under it.
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    loc = np.abs(top.local(task["arm_xy"]))
    assert np.max(loc - top.half) >= T.BASE_RADIUS_M
    assert abs(d.xpos[m.body(T.PREFIX + "base_link").id][2]) < 1e-9
    assert m.opt.timestep == task["physics_timestep"] == 0.002 and task["substeps"] == 50


def test_cameras_render_and_see_the_task(env):
    import mujoco
    env.reset(None, randomize=False)
    ext, wrist = env.render()
    for img in (ext, wrist):
        assert img.shape == (T.IMAGE_SIZE, T.IMAGE_SIZE, 3) and img.dtype == np.uint8 and img.std() > 10
    # The exterior camera sees the target, the goal marker and the arm.
    with mujoco.Renderer(env.m, T.IMAGE_SIZE, T.IMAGE_SIZE) as r:
        r.enable_segmentation_rendering()
        r.update_scene(env.d, camera="exterior")
        seg = r.render()
    geoms = set(np.unique(seg[..., 0][seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)]).tolist())
    bodies = {env.m.body(env.m.geom_bodyid[g]).name for g in geoms}
    assert "tea_tin" in bodies and env.m.geom("goal_region").id in geoms
    assert any(b.startswith(T.PREFIX) for b in bodies)


def test_injected_shortcuts_are_caught(scene):
    import mujoco
    rdir = scene.stage_dir("robot")
    spec = mujoco.MjSpec.from_file(str(rdir / "scene_robot.xml"))
    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1=T.PREFIX + "right_pad", name2="tea_tin",
                      objtype=mujoco.mjtObj.mjOBJ_BODY)
    m = spec.compile()
    rep = A.audit_model(m, MOVABLE)
    assert any("weld" in v for v in rep.violations), rep.violations
    with pytest.raises(A.ShortcutError, match="weld"):
        A.GuardedSim(m, mujoco.MjData(m), MOVABLE)
    sticky = mujoco.MjSpec.from_file(str(rdir / "scene_robot.xml"))
    sticky.geom(T.PREFIX + "left_pad1").friction = [200, 0.005, 0.0001]  # the OpenReal2Sim pad value
    assert any("friction" in v for v in A.audit_model(sticky.compile(), MOVABLE).violations)


def test_guard_refuses_teleport_after_reset(env):
    env.reset(3)
    hold = np.r_[np.zeros(3), env.ik.ctrl(env.task.ready_qpos), 0.0]
    env.step(hold)
    a = env.m.jnt_qposadr[env.m.joint("tea_tin_free").id]
    env.d.qpos[a + 2] += 0.05
    with pytest.raises(A.ShortcutError, match="outside step"):
        env.step(hold)
    env.reset(3)
    env.d.xfrc_applied[env.body["tea_tin"], 2] = 1.0
    with pytest.raises(A.ShortcutError, match="external force"):
        env.step(hold)


def test_every_physics_step_of_an_episode_goes_through_the_guard(env, monkeypatch):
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
    r = T.run_episode(env, 11)
    assert r["ticks"] > 50 and calls["guard"] == r["ticks"] * env.n_sub == calls["mj_step"]
    assert isinstance(env.sim, A.GuardedSim)


def test_expert_succeeds_on_fixed_seeds(scene):
    rows = P.run_many(scene.stage_dir("robot"), list(range(10)), None, workers=5)
    wins = sum(r["success"] for r in rows)
    assert wins >= 8, [(r["seed"], r["failure_mode"]) for r in rows]
    held = [r for r in rows if "slip_mm" in r]
    assert held and max(r["slip_mm"] for r in held) < 5.0  # friction holds the target in the hand


def test_demos_record_episodes(scene, registry):
    stats = dispatch.run(scene, "demos.tidybot_expert", {"n_episodes": 2, "seed": 100, "workers": 2},
                         registry=registry)
    out = scene.stage_dir("demos")
    index = json.loads((out / "dataset_index.json").read_text())
    assert stats["episodes"] == 2 and stats["guard"].startswith("GuardedSim") and len(index["episodes"]) == 2
    assert index["control_hz"] == 10.0 and index["cameras"] == ["exterior", T.PREFIX + "wrist"]
    ep = np.load(out / index["episodes"][0]["file"])
    n = ep["actions"].shape[0]
    assert n == index["episodes"][0]["steps"]
    assert ep["exterior_rgb"].shape == ep["wrist_rgb"].shape == (n, 224, 224, 3) and ep["wrist_rgb"].dtype == np.uint8
    assert ep["state"].shape == ep["actions"].shape == (n, 11)
    assert ep["arm_qpos"].shape == (n, 7) and ep["gripper_opening_m"].shape == (n, 1) and ep["base_pose"].shape == (n, 3)
    assert str(ep["instruction"]) == "put the tea tin in the goal area"
    assert np.allclose(np.diff(ep["timestamp"]), 0.1) and float(ep["physics_dt"]) == 0.002
    assert ep["actions"][:, -1].min() >= 0 and ep["actions"][:, -1].max() <= 255
    assert np.allclose(ep["state"][:, 3:10], ep["arm_qpos"], atol=1e-6)
    assert bool(ep["success"]) == index["episodes"][0]["success"]
