"""OpenArm 2.0: model, kinematics against the URDF, composition into a scene, video capture, robot and demos stages."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from real2sim2real.core import audit as A
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle
from real2sim2real.openarm import urdf as U
from real2sim2real.robots import openarm as O
from real2sim2real.robots import tidybot as T

os.environ.setdefault("MUJOCO_GL", "egl")
REPO = Path(__file__).resolve().parents[2]
DESCRIPTION = REPO / "third_party" / "openarm_description"
MOVABLE = ["tea_tin", "mug", "box", "block"]
pytestmark = pytest.mark.skipif(not (O.OPENARM_DIR / "pedestal" / "assembly.xml").exists(),
                                reason="submodule third_party/openarm_mujoco is not checked out")


@pytest.fixture(scope="module")
def model():
    return O.robot_spec().compile()


@pytest.fixture(scope="module")
def urdfs(tmp_path_factory):
    """URDFs of the two one-arm presets, expanded with xacro in a throwaway uv environment."""
    if not DESCRIPTION.joinpath("urdf", "openarm.urdf.xacro").exists() or not shutil.which("pixi"):
        pytest.skip("needs third_party/openarm_description and pixi (for `pixi exec uv`)")
    out = tmp_path_factory.mktemp("urdf")
    paths = {}
    for side in O.SIDES:
        path = out / f"{side}.urdf"
        cmd = ["pixi", "exec", "uv", "run", "-q", "--no-project", "--with", U.XACRO_PIN, "--with", "pyyaml",
               "--with", "numpy", "python", "-I", str(REPO / "real2sim2real/openarm/urdf.py"), str(DESCRIPTION),
               f"v2/{side}_arm_with_pinch_gripper", str(path)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            pytest.skip(f"xacro expansion failed (offline?): {r.stderr[-300:]}")
        paths[side] = path
    return paths


def _pose(d, body):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = d.body(body).xmat.reshape(3, 3), d.body(body).xpos
    return M


def test_model_has_the_upstream_size_and_options(model):
    assert (model.nq, model.nu) == (18, 16)
    assert model.opt.timestep == pytest.approx(0.001) and model.opt.impratio == pytest.approx(10.0)
    assert int(model.opt.cone) == 1 and model.opt.noslip_iterations == 3
    for a in O.ACTUATORS:
        assert model.actuator(a).id >= 0


def test_forward_kinematics_of_mjcf_matches_the_urdf(model, urdfs):
    # Two descriptions written separately by the vendor: URDF (xacro) and MJCF. 200 random joint sets per arm.
    import mujoco
    d = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    for side in O.SIDES:
        J = U.read_joints(urdfs[side])
        worst = 0.0
        for _ in range(200):
            q = {}
            for jn in O.ARM_JOINTS[side]:
                lo, hi = model.jnt_range[model.joint(jn).id]
                q[jn] = rng.uniform(lo, hi)
                d.qpos[model.jnt_qposadr[model.joint(jn).id]] = q[jn]
            mujoco.mj_kinematics(model, d)
            mj = np.linalg.inv(_pose(d, f"openarm_{side}_base_link")) @ _pose(d, O.EE_BODY[side])
            worst = max(worst, float(np.abs(mj - U.fk(J, f"openarm_{side}_base_link", O.EE_BODY[side], q)).max()))
        assert worst < 1e-9, (side, worst)


def test_joint_limits_of_mjcf_match_the_urdf(model, urdfs):
    for side in O.SIDES:
        J = U.read_joints(urdfs[side])
        for jn in O.ARM_JOINTS[side]:
            lo, hi = model.jnt_range[model.joint(jn).id]
            assert abs(lo - J[jn]["lower"]) < 1e-4 and abs(hi - J[jn]["upper"]) < 1e-4, jn


def test_urdf_reader_on_a_hand_made_chain(tmp_path):
    # Two links, one revolute joint about z after a 0.5 m shift: the tip of a 90 degree turn lies at (0.5, 0.3).
    p = tmp_path / "toy.urdf"
    p.write_text('<robot name="toy"><link name="a"/><link name="b"/><link name="c"/>'
                 '<joint name="j" type="revolute"><parent link="a"/><child link="b"/><origin xyz="0.5 0 0" rpy="0 0 0"/>'
                 '<axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="1" velocity="1"/></joint>'
                 '<joint name="f" type="fixed"><parent link="b"/><child link="c"/><origin xyz="0.3 0 0" rpy="0 0 0"/></joint>'
                 '</robot>')
    tip = U.fk(U.read_joints(p), "a", "c", {"j": np.pi / 2})
    assert np.allclose(tip[:3, 3], [0.5, 0.3, 0.0], atol=1e-12)
    # rpy convention: yaw only equals a turn about z.
    assert np.allclose(U.rpy_matrix(0, 0, 0.7), U.axis_angle([0, 0, 1], 0.7), atol=1e-12)


def test_grasp_frame_is_a_rotation_and_points_down_at_tilt_zero():
    for tilt in (0.0, 0.3, 0.8):
        R = O.grasp_frame([1.0, 0.5], tilt)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and np.linalg.det(R) == pytest.approx(1.0)
        assert R[2, 2] == pytest.approx(-np.cos(tilt)) and abs(R[2, 1]) < 1e-12  # closing axis stays level


def test_pedestal_faces_the_table_and_lines_up_a_shoulder():
    top = T.TableTop(0.74, np.zeros(2), np.eye(2), np.array([0.45, 0.35]))
    for target in ([0.10, -0.05], [-0.30, 0.20], [0.40, 0.0]):
        xy, yaw, side = O.place_pedestal(top, target)
        fwd = np.array([np.cos(yaw), np.sin(yaw)])
        loc = top.local(xy)
        assert np.any(np.abs(loc) > top.half)  # outside the table
        left = np.array([-fwd[1], fwd[0]])
        shoulder = xy + left * (O.SHOULDER_Y_M if side == "left" else -O.SHOULDER_Y_M)
        offset = np.asarray(target) - shoulder
        assert abs(offset @ left) < 1e-9 and offset @ fwd > 0  # the target lies straight ahead of that shoulder
    assert O.frame_height(0.74) == pytest.approx(0.74 + O.SHOULDER_ABOVE_M - O.SHOULDER_LOCAL_Z)


def test_synthetic_video_round_trips_through_capture_images(tmp_path):
    from real2sim2real.openarm import synthetic_video as V
    truth = V.make(tmp_path / "tabletop.mp4", n_frames=12, width=160, height=120)
    assert truth["table_height_m"] == pytest.approx(0.74) and truth["frames"] == 12
    b = SceneBundle(tmp_path / "scene").create()
    r = dispatch.run(b, "capture.images", {"path": str(tmp_path / "tabletop.mp4"), "max_frames": 12})
    assert (r["frames"], r["width"], r["height"]) == (12, 160, 120)
    assert len(list((b.stage_dir("capture") / "images").glob("Image_*.jpg"))) == 12


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    b = SceneBundle(tmp_path_factory.mktemp("r2s") / "tabletop").create()
    dispatch.run(b, "capture.synthetic", {"n_frames": 4, "width": 160, "height": 120})
    for p in ("assets.truth", "physics.truth", "curate.truth", "export.mujoco_urdf"):
        dispatch.run(b, p)
    dispatch.run(b, "robot.openarm", {"reach_step_m": 0.15, "settle_s": 1.0, "view_size": 96})
    return b


def test_robot_stage_composes_a_clean_scene(scene):
    import mujoco
    rdir = scene.stage_dir("robot")
    task = json.loads((rdir / "task.json").read_text())
    rep = json.loads((rdir / "openarm_report.json").read_text())
    m = mujoco.MjModel.from_xml_path(str(rdir / task["scene_xml"]))
    assert A.audit_model(m, MOVABLE).ok and rep["audit_ok"]
    assert m.opt.timestep == pytest.approx(0.001) and m.nu == 16
    assert rep["target_reachable"] and rep["robot_scene_contacts_at_rest"] == []
    assert rep["object_drift_max_m"] < 0.002 and rep["ready_tracking_error_max_rad"] < 0.05
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    shoulder_z = d.body(O.name("openarm_left_base_link")).xpos[2]
    assert shoulder_z - task["table_top"]["z"] == pytest.approx(O.SHOULDER_ABOVE_M, abs=1e-6)


def test_the_guard_refuses_a_teleport_in_the_openarm_scene(scene):
    import mujoco
    rdir = scene.stage_dir("robot")
    task = json.loads((rdir / "task.json").read_text())
    m = mujoco.MjModel.from_xml_path(str(rdir / task["scene_xml"]))
    d = mujoco.MjData(m)
    sim = A.GuardedSim(m, d, MOVABLE)
    sim.step(np.zeros(m.nu))
    d.qpos[m.jnt_qposadr[m.body("tea_tin").jntadr[0]] + 2] += 0.1
    with pytest.raises(A.ShortcutError):
        sim.step(np.zeros(m.nu))


def test_scripted_pick_lifts_the_target_by_friction(scene):
    from real2sim2real.plugins import robot_openarm as P
    row = P.run_episode(scene.stage_dir("robot"), seed=0)
    assert row["success"], row
    assert row["lift_m"] >= P.LIFT_OK_M
    assert all("finger" in b for b in row["touching_at_end"])  # only the two fingers hold it


def test_a_slippery_hand_cannot_lift_the_target(scene):
    # The control: with sliding friction 0.01 on every hand geom, two pads would need 122 N to hold 2.45 N.
    from real2sim2real.plugins import robot_openarm as P
    row = P.run_episode(scene.stage_dir("robot"), seed=0, finger_friction=0.01)
    assert not row["success"] and row["lift_m"] < P.LIFT_OK_M
