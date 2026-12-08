"""Tests of Task 11 of the ViPE lesson: the drone videos with exact MuJoCo ground truth (integrations/vipe/drone/).

    PYTHONNOUSERSITE=1 MUJOCO_GL=egl .pixi/envs/pora/bin/python -m pytest -q integrations/vipe/tests/test_vipe_drone.py

The camera-convention tests need MuJoCo and the Menagerie submodule. The render tests also need an OpenGL
context (MUJOCO_GL=egl); without one they skip.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest

from integrations.vipe.drone import conventions as CV
from integrations.vipe.drone import gt_metrics as G

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
RESULT = HERE / "results" / "drone_vipe.json"


def _rot(axis: str, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def _course():
    mujoco = pytest.importorskip("mujoco")
    from integrations.drone_mujoco.scene import course as C

    if not (C.menagerie_dir() / "scene.xml").is_file():
        pytest.skip("submodule third_party/mujoco_menagerie is not checked out")
    return mujoco, C


# ------------------------------------------------------------------------- camera conventions


def test_mujoco_to_opencv_axes():
    """The change of axes is a proper rotation: forward -z_mj = +z_cv, up +y_mj = -y_cv, right stays."""
    R = CV.R_MJ_FROM_CV
    assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1.0)
    assert np.allclose(R @ [0, 0, 1], [0, 0, -1])  # OpenCV forward, written in the MuJoCo camera frame
    assert np.allclose(R @ [0, 1, 0], [0, -1, 0])  # OpenCV down = MuJoCo -up
    assert np.allclose(R @ [1, 0, 0], [1, 0, 0])
    assert np.allclose(R, _rot("x", 180.0))


def test_focal_from_fovy():
    assert CV.focal_from_fovy(90.0, 480) == pytest.approx(240.0)
    assert CV.focal_from_fovy(60.0, 1088) == pytest.approx(942.24, abs=0.01)  # Task 1 of the README
    K = CV.intrinsics(90.0, 640, 480)
    assert K.tolist() == pytest.approx([240.0, 240.0, 319.5, 239.5])


def test_unproject_then_project_is_identity():
    rng = np.random.default_rng(0)
    c2w = np.eye(4)
    c2w[:3, :3] = _rot("z", 30) @ _rot("x", -100)
    c2w[:3, 3] = [1.0, -2.0, 0.5]
    K = CV.intrinsics(70.0, 320, 240)
    uv = rng.uniform([0, 0], [320, 240], (50, 2))
    z = rng.uniform(0.5, 9.0, 50)
    X = CV.unproject_opencv(z, K, c2w, uv)
    uv2, z2 = CV.project_opencv(X, c2w, K)
    assert np.max(np.abs(uv2 - uv)) < 1e-9 and np.max(np.abs(z2 - z)) < 1e-9


def test_opencv_pose_reproduces_mujoco_projection():
    """Gate corners: course.project_points (MuJoCo axes) equals the OpenCV projection with c2w_opencv, plus 0.5 px.

    course.project_points puts the left edge of pixel 0 at u = 0. OpenCV puts its centre there.
    """
    mujoco, C = _course()
    model = C.build_course("fixed", rotated=True)
    data = mujoco.MjData(model)
    data.qpos[:3] = [0.7, 0.2, 1.1]
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (_rot("z", 12) @ _rot("y", -8) @ _rot("x", 5)).ravel())
    data.qpos[3:7] = q
    mujoco.mj_forward(model, data)
    pts = C.gate_opening_corners(model, data).reshape(-1, 3)
    uv_mj, depth_mj = C.project_points(model, data, C.FRONT_CAMERA, pts, 640, 480)
    cam = model.camera(C.FRONT_CAMERA).id
    c2w = CV.c2w_opencv(data.cam_xpos[cam], data.cam_xmat[cam])
    uv_cv, z_cv = CV.project_opencv(pts, c2w, CV.intrinsics(float(model.cam_fovy[cam]), 640, 480))
    assert np.max(np.abs(uv_cv + 0.5 - uv_mj)) < 1e-9
    assert np.max(np.abs(z_cv - depth_mj)) < 1e-12


# ------------------------------------------------------------------------- the renderer itself

_BALL_XML = """
<mujoco>
  <visual><global offwidth="320" offheight="240"/><map znear="0.01" zfar="50"/><headlight ambient="1 1 1"/></visual>
  <worldbody>
    <camera name="cam" pos="0 0 0" xyaxes="1 0 0 0 1 0" fovy="60"/>
    <geom type="sphere" size="0.02" pos="0.31 -0.17 -2.5" rgba="1 1 1 1"/>
    <geom type="box" size="20 20 0.01" pos="0 0 -3.01" rgba="0 0 0 1"/>
  </worldbody>
</mujoco>
"""


def _render_ball(depth: bool):
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(_BALL_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    try:
        r = mujoco.Renderer(model, 240, 320)
    except Exception as e:  # noqa: BLE001  (no OpenGL context on this machine)
        pytest.skip(f"no MuJoCo renderer: {e}")
    if depth:
        r.enable_depth_rendering()
    r.update_scene(data, camera="cam")
    img = r.render().copy()
    r.close()
    return model, data, img


def test_rendered_ball_sits_at_the_projected_pixel():
    """A small white ball in a black scene: the centroid of its pixels is the OpenCV projection of its centre."""
    model, data, img = _render_ball(depth=False)
    c2w = CV.c2w_opencv(data.cam_xpos[0], data.cam_xmat[0])
    K = CV.intrinsics(float(model.cam_fovy[0]), 320, 240)
    (uv,), _ = CV.project_opencv(np.array([[0.31, -0.17, -2.5]]), c2w, K)
    w = img.astype(float).sum(axis=2)
    w = np.where(w > 0.5 * w.max(), w, 0.0)
    v_idx, u_idx = np.mgrid[0:240, 0:320]
    centroid = np.array([(w * u_idx).sum(), (w * v_idx).sum()]) / w.sum()
    assert np.linalg.norm(centroid - uv) < 0.3


def test_depth_render_is_planar_depth_along_the_axis():
    """The floor box is a plane at z = -3 in front of the camera: every pixel has depth 3, also in the corners.

    The distance along the ray would be 3 / cos(angle): 3.46 m in a corner of a 60 degree view.
    """
    _, _, depth = _render_ball(depth=True)
    floor = depth[np.abs(depth - 3.0) < 0.1]
    assert floor.size > 0.9 * depth.size
    assert abs(float(depth[0, 0]) - 3.0) < 2e-3 and abs(float(depth[-1, -1]) - 3.0) < 2e-3


# ------------------------------------------------------------------------- flights and scenes


def test_front_camera_offset_matches_course():
    _, C = _course()
    from integrations.vipe.drone import flights as FL

    assert np.allclose(FL.FRONT_CAMERA_POS_BODY, C.FRONT_CAMERA_POS)


@pytest.mark.parametrize("motion,length", [("yaw", 0.0), ("forward", 2.5), ("sideways", 2.0)])
def test_scripted_camera_paths(motion, length):
    """The MuJoCo front camera follows the scripted path: a turn on the spot keeps the optical centre fixed."""
    mujoco, C = _course()
    from integrations.vipe.drone import flights as FL

    fl = FL.scripted(motion, seed=3)
    model = C.build_course(layout=fl.layout)
    data = mujoco.MjData(model)
    cam = model.camera(C.FRONT_CAMERA).id
    pos, yaw = [], []
    for q in fl.qpos:
        data.qpos[:7] = q
        mujoco.mj_forward(model, data)
        pos.append(data.cam_xpos[cam].copy())
        mat = data.cam_xmat[cam].reshape(3, 3)
        yaw.append(math.atan2(-mat[1, 2], -mat[0, 2]))  # view axis = -z of the camera
    pos, yaw = np.array(pos), np.degrees(np.unwrap(yaw))
    assert np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)) == pytest.approx(length, abs=1e-9)
    span = max(yaw) - min(yaw)
    assert span == pytest.approx(FL.YAW_SPAN_DEG if motion == "yaw" else 0.0, abs=1e-6)


def test_hover_stays_within_its_drift():
    from integrations.vipe.drone import flights as FL

    fl = FL.scripted("hover", seed=0)
    cams = fl.qpos[:, :3] + np.array([FL.yaw_matrix(2 * math.atan2(q[6], q[3])) @ FL.FRONT_CAMERA_POS_BODY for q in fl.qpos])
    assert np.max(np.abs(cams - cams.mean(axis=0))) <= 2 * FL.HOVER_M + 1e-12


def test_noise_texture_wraps_without_a_seam():
    from integrations.vipe.drone import scenes

    tex = scenes.noise_texture(size=256, seed=4).astype(float)
    assert tex.shape == (256, 256, 3)
    inner = np.mean(np.abs(np.diff(tex, axis=1)))
    seam = np.mean(np.abs(tex[:, 0] - tex[:, -1]))
    assert seam < 2.0 * inner  # the edge step is like any step inside the tile


# ------------------------------------------------------------------------- error measures


def _path(n=40, seed=0):
    rng = np.random.default_rng(seed)
    c2w = np.repeat(np.eye(4)[None], n, axis=0)
    yaw = np.cumsum(rng.normal(0, 2.0, n))
    for k in range(n):
        c2w[k, :3, :3] = _rot("z", yaw[k]) @ _rot("x", -90)
        c2w[k, :3, 3] = [0.1 * k, np.sin(0.2 * k), 1.0 + 0.05 * k]
    return c2w


def test_sim3_alignment_removes_a_similarity():
    gt = _path()
    s0, R0, t0 = 0.37, _rot("y", 40) @ _rot("z", -20), np.array([3.0, -1.0, 2.0])
    est = gt.copy()
    est[:, :3, :3] = np.einsum("ab,nbc->nac", R0, gt[:, :3, :3])
    est[:, :3, 3] = s0 * gt[:, :3, 3] @ R0.T + t0
    e = G.trajectory_errors(est, gt)
    assert e["ate_sim3_m"] < 1e-9 and e["rot_err_deg"] < 1e-4 and e["rot_err_fit_deg"] < 1e-4
    assert e["scale_ratio"] == pytest.approx(s0)  # ViPE path 0.37 times the true size
    assert e["ate_se3_m"] > 0.1  # without the scale, the error is large
    assert e["rpe_trans_m"] < 1e-9 and e["rpe_rot_deg"] < 1e-4


def test_position_fit_leaves_the_roll_of_a_straight_path_free():
    # A straight path along x: a turn of 60 degrees about x moves no camera centre. The position fit cannot see
    # it, so rot_err_deg reports 60 degrees for a perfect estimate; the fit of the orientations reports 0.
    gt = _path()
    gt[:, :3, 3] = np.outer(np.arange(len(gt)) * 0.1, [1.0, 0.0, 0.0])
    est = gt.copy()
    est[:, :3, :3] = np.einsum("ab,nbc->nac", _rot("x", 60), gt[:, :3, :3])
    e = G.trajectory_errors(est, gt)
    assert e["ate_se3_m"] < 1e-9
    assert e["rot_err_deg"] == pytest.approx(60.0, abs=1e-6)
    assert e["rot_err_fit_deg"] < 1e-4


def test_rpe_sees_a_rotation_drift():
    gt = _path()
    est = gt.copy()
    for k in range(len(est)):
        est[k, :3, :3] = est[k, :3, :3] @ _rot("y", 0.5 * k)  # 0.5 degrees more turn per frame
    r = G.rpe(est, gt, delta=5)
    assert r["rot_mean_deg"] == pytest.approx(2.5, abs=1e-6)


def test_scale_is_undefined_for_a_turn_on_the_spot():
    gt = _path()
    gt[:, :3, 3] = 0.0
    e = G.trajectory_errors(gt, gt)
    assert not e["scale_defined"] and math.isnan(e["scale_ratio"])


def test_depth_measures():
    rng = np.random.default_rng(1)
    g = rng.uniform(0.5, 15.0, (60, 80)).astype(np.float32)
    g[0, :] = 500.0  # sky: outside the protocol range
    m = G.depth_frame(1.1 * g, g)
    assert m["abs_rel"] == pytest.approx(0.1, rel=1e-5)
    assert m["delta1"] == 1.0
    assert m["abs_rel_median_scaled"] < 1e-6
    assert m["scale"] == pytest.approx(1.1, rel=1e-5)
    assert m["valid_fraction"] == pytest.approx(59 / 60)


def _upstream_depth_functions():
    torch = pytest.importorskip("torch")
    path = REPO / "third_party" / "vipe" / "vipe" / "utils" / "geometry.py"
    if not path.exists():
        pytest.skip("submodule third_party/vipe is not checked out")
    tree = ast.parse(path.read_text())
    names = ("depth_abs_relative_difference", "depth_delta1_accuracy")
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns: dict = {"torch": torch}
    exec(compile(ast.Module(body=fn, type_ignores=[]), str(path), "exec"), ns)  # noqa: S102  (pinned upstream code)
    return torch, ns


def test_depth_measures_match_upstream():
    """AbsRel and delta1 of one frame against the functions of the pinned ViPE commit (vipe/utils/geometry.py)."""
    torch, up = _upstream_depth_functions()
    rng = np.random.default_rng(2)
    g = rng.uniform(0.5, 15.0, (60, 80))
    p = g * np.exp(rng.normal(0.0, 0.3, g.shape))
    g[:5] = 100.0  # beyond 20 m: out of the protocol
    m = G.depth_frame(p, g)
    valid = torch.tensor((g >= G.DEPTH_MIN_M) & (g <= G.DEPTH_MAX_M))
    pt, gt = torch.tensor(p), torch.tensor(g)
    assert m["abs_rel"] == pytest.approx(up["depth_abs_relative_difference"](pt, gt, valid), rel=1e-9)
    assert m["delta1"] == pytest.approx(up["depth_delta1_accuracy"](pt, gt, valid), rel=1e-6)


def test_t_interval():
    r = G.t_interval([1.0, 2.0, 3.0, 4.0, 5.0])
    half = 2.7764451 * math.sqrt(2.5) / math.sqrt(5)
    assert r["mean"] == 3.0 and r["hi"] - r["mean"] == pytest.approx(half, rel=1e-6) and r["n"] == 5
    assert G.t_interval([float("nan"), 2.0])["n"] == 1


# ------------------------------------------------------------------------- lesson BA and feature tracks on a known wall


def _wall_flight(n=20, z_wall=5.0, step=0.05):
    """A camera that slides to the image right, 5 m in front of a wall: every pixel has depth 5."""
    c2w = np.repeat(np.eye(4)[None], n, axis=0)
    c2w[:, 0, 3] = step * np.arange(n)
    depth = np.full((n, 480, 640), z_wall, dtype=np.float32)
    return c2w, depth, CV.intrinsics(90.0, 640, 480)


def test_lesson_scene_has_the_true_flow():
    from integrations.vipe.drone import lesson_ba

    c2w, depth, K = _wall_flight()
    sc = lesson_ba.build_scene(c2w, depth, K, zfar=100.0)
    keys = lesson_ba.keyframes(len(c2w))
    assert sc.cfg.focal == pytest.approx(60.0) and sc.cx == 80.0
    for e, (i, j) in enumerate(sc.edges):
        shift = -sc.cfg.focal * (c2w[keys[j], 0, 3] - c2w[keys[i], 0, 3]) / 5.0
        ok = sc.weight[e] > 0
        assert ok.sum() > 0
        assert np.allclose(sc.true_target[e][ok, 0] - sc.uv[ok, 0], shift)
        assert np.allclose(sc.true_target[e][ok, 1], sc.uv[ok, 1])


def test_true_next_frame_positions():
    from integrations.vipe.drone import features

    c2w, depth, K = _wall_flight()
    pts = np.array([[100.0, 50.0], [320.0, 240.0], [600.0, 400.0]])
    uv, ok, surface = features.true_next(pts, depth[0], depth[1], K, c2w[0], c2w[1], zfar=100.0)
    assert ok.all() and surface.all()
    assert np.allclose(uv[:, 0], pts[:, 0] - 240.0 * 0.05 / 5.0) and np.allclose(uv[:, 1], pts[:, 1])


# ------------------------------------------------------------------------- the results file that the README quotes


def test_results_file_has_every_cell():
    if not RESULT.exists():
        pytest.skip("run slurms/vipe_drone.sh")
    res = json.loads(RESULT.read_text())
    for s in ("dense", "fixedK", "gtK"):
        cells = res["settings"][s]["focal_err_pct"]
        assert set(cells) == {f"{v}/{m}" for v in ("plain", "textured") for m in ("ppo", "yaw", "forward", "sideways", "hover")}
    videos = json.loads(RESULT.with_name(res["per_video_file"]).read_text())
    assert res["videos"] == len(videos["vipe"]) == len(videos["lesson"])
