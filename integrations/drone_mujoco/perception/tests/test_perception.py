"""Tests of the perception lesson (integrations/drone_mujoco/perception/README.md).

    MUJOCO_GL=egl $IMV_DATA/drone_mujoco/perception/venv/bin/python -m pytest -q integrations/drone_mujoco/perception

Tests that render need MUJOCO_GL=egl (or osmesa) and skip without it.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from integrations.drone_mujoco.perception import camera as cam
from integrations.drone_mujoco.perception import features, gate_pose, scenes
from integrations.drone_mujoco.perception import transforms as tf
from integrations.drone_mujoco.scene import course

HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / "results"
render = pytest.mark.skipif(os.environ.get("MUJOCO_GL") not in ("egl", "osmesa"), reason="needs MUJOCO_GL=egl")


def random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=4)
    return tf.quat_to_mat(q / np.linalg.norm(q))


# ----------------------------------------------------------------------------------------------- part 1: camera


def test_intrinsics_from_fovy():
    K = cam.intrinsics(90.0, 640, 480)
    assert K[0, 0] == pytest.approx(240.0) and K[1, 1] == pytest.approx(240.0)
    assert (K[0, 2], K[1, 2]) == (319.5, 239.5)
    assert cam.focal_from_fovy(60.0, 480) == pytest.approx(240.0 / math.tan(math.radians(30.0)))


def test_mujoco_to_opencv_rotation_is_180_about_x():
    R = cam.R_CV_FROM_MJ
    assert np.allclose(R @ R, np.eye(3)) and np.linalg.det(R) == pytest.approx(1.0)
    # a point 2 m in front of a MuJoCo camera has z = -2 there and z = +2 for OpenCV
    assert np.allclose(R @ np.array([0.1, 0.2, -2.0]), [0.1, -0.2, 2.0])


def test_extrinsics_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        R_wc, p = random_rotation(rng), rng.normal(size=3)
        R, t = cam.extrinsics_from_mj(p, R_wc)
        p2, R_wc2 = cam.pose_from_extrinsics(R, t)
        assert np.allclose(p, p2) and np.allclose(R_wc, R_wc2)


@render
def test_projection_matches_segmentation_subpixel():
    from integrations.drone_mujoco.perception import exp_geometry

    r = exp_geometry.part1_camera(25, 640, 480, seed=3)
    e = r["error_px"]
    assert r["markers_measured"] > 30
    assert e["opencv_centres_cx=(W-1)/2"]["mean"] < 0.25  # sub-pixel
    assert 0.55 < e["pixel_edge_cx=W/2"]["mean"] < 0.9  # half a pixel on each axis: 0.5 * sqrt(2)
    assert abs(r["bias_px_opencv"]["du_mean"]) < 0.06 and abs(r["bias_px_opencv"]["dv_mean"]) < 0.06
    assert e["fovy_read_as_horizontal"]["mean"] > 10
    assert r["no_axis_flip_fraction_of_corners_with_positive_z"] == 0.0


# --------------------------------------------------------------------------------------- part 2: lens distortion


def test_distortion_round_trip_and_opencv():
    from integrations.drone_mujoco.perception import calibration

    K = calibration.true_K()
    d = calibration.TRUE_DIST
    rng = np.random.default_rng(1)
    uv = rng.uniform([0, 0], [640, 480], (500, 2))
    xn = cam.undistort_pixels(uv, K, d)
    back = cam.distort_normalized(xn, d) @ K[:2, :2].T + K[:2, 2]
    assert np.abs(back - uv).max() < 1e-9
    X = np.c_[rng.uniform(-1, 1, (50, 2)), np.ones(50)]
    a, _ = cam.project(K, np.eye(3), np.zeros(3), X, d)
    b, _ = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, np.append(d, 0.0))
    assert np.abs(a - b.reshape(-1, 2)).max() < 1e-9


def test_distortion_maps_without_distortion_are_a_shift():
    K = cam.intrinsics(90.0, 64, 48)
    mx, my = cam.distortion_maps(K, np.zeros(4), 64, 48, pad=5)
    u, v = np.meshgrid(np.arange(64), np.arange(48))
    assert np.abs(mx - (u + 5)).max() < 1e-4 and np.abs(my - (v + 5)).max() < 1e-4


def test_ray_error_zero_for_true_model():
    from integrations.drone_mujoco.perception import calibration

    K = calibration.true_K()
    e = cam.ray_error_px(K, calibration.TRUE_DIST, K, calibration.TRUE_DIST, 640, 480, step=32)
    assert e.max() < 1e-9


@render
def test_board_render_detects_corners_subpixel():
    from integrations.drone_mujoco.perception import calibration

    vs = calibration._render_pool(("good", 3, 11))
    ok = [v for v in vs if v["found"]]
    assert len(ok) >= 2
    err = np.concatenate([np.linalg.norm(v["corners"] - v["truth"], axis=1) for v in ok])
    assert np.median(err) < 0.4


# ------------------------------------------------------------------------------------------- part 3: transforms


def test_quaternion_orders():
    rng = np.random.default_rng(2)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        M = np.zeros(9)
        mujoco.mju_quat2Mat(M, q)
        M = M.reshape(3, 3)
        assert np.allclose(tf.quat_to_mat(q), M)
        assert np.allclose(Rotation.from_quat(tf.wxyz_to_xyzw(q)).as_matrix(), M)
    q = np.array([math.cos(0.3), math.sin(0.3), 0.0, 0.0])  # 34.4 deg about x
    wrong = Rotation.from_quat(q).as_matrix()  # read as (x, y, z, w): another rotation
    assert tf.rotation_angle_deg(wrong, tf.quat_to_mat(q)) > 90


def test_quat_mul_matches_matrix_product():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=4), rng.normal(size=4)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    assert np.allclose(tf.quat_to_mat(tf.quat_mul(a, b)), tf.quat_to_mat(a) @ tf.quat_to_mat(b))


def test_se3_inverse_and_composition():
    rng = np.random.default_rng(5)
    A = tf.se3(random_rotation(rng), rng.normal(size=3))
    B = tf.se3(random_rotation(rng), rng.normal(size=3))
    assert np.allclose(tf.se3_inv(A) @ A, np.eye(4))
    assert np.allclose(tf.se3_inv(A @ B), tf.se3_inv(B) @ tf.se3_inv(A))
    assert not np.allclose(A @ B, B @ A)


def test_chain_matches_mujoco_cam_xpos_xmat():
    model = course.build_course()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(6)
    cid = model.camera(course.FRONT_CAMERA).id
    for _ in range(50):
        q = rng.normal(size=4)
        scenes.set_drone_pose(model, data, np.concatenate([rng.uniform(-5, 5, 3), q / np.linalg.norm(q)]))
        T = tf.camera_pose_chain(model, data, course.FRONT_CAMERA)
        assert np.allclose(T[:3, 3], data.cam_xpos[cid], atol=1e-12)
        assert np.allclose(T[:3, :3], data.cam_xmat[cid].reshape(3, 3), atol=1e-12)


def test_body_pose_for_camera_inverts_the_chain():
    model = course.build_course()
    data = mujoco.MjData(model)
    T_WC = tf.look_at(np.array([1.0, 2.0, 1.5]), np.array([-2.0, 0.0, 1.0]), roll_deg=12.0)
    scenes.set_drone_pose(model, data, tf.freejoint_qpos(tf.body_pose_for_camera(model, course.FRONT_CAMERA, T_WC)))
    assert np.allclose(tf.camera_pose_chain(model, data, course.FRONT_CAMERA), T_WC, atol=1e-9)


# --------------------------------------------------------------------------------------------- part 4: geometry


def _two_views(rng, n=60, planar=False):
    K = cam.intrinsics(90.0, 640, 480)
    R2 = tf.quat_to_mat(np.array([1.0, *rng.normal(0, 0.05, 3)]))
    t2 = np.array([0.3, 0.05, -0.1])
    X = np.c_[rng.uniform(-2, 2, (n, 2)), rng.uniform(3, 8, n) if not planar else np.full(n, 5.0)]
    a, _ = cam.project(K, np.eye(3), np.zeros(3), X)
    b, _ = cam.project(K, R2, t2, X)
    return K, R2, t2, a, b


def test_essential_matrix_has_rank_two_with_equal_singular_values():
    rng = np.random.default_rng(7)
    K, R, t, a, b = _two_views(rng)
    x1 = cv2.undistortPoints(a.reshape(-1, 1, 2), K, None).reshape(-1, 2)
    x2 = cv2.undistortPoints(b.reshape(-1, 1, 2), K, None).reshape(-1, 2)
    E = features.eight_point_E(x1, x2)
    s = np.linalg.svd(E, compute_uv=False)
    assert s[2] / s[0] < 1e-8 and abs(s[0] - s[1]) / s[0] < 1e-6
    Rl, tl = features.pose_from_E(E, x1, x2)
    assert tf.rotation_angle_deg(Rl, R) < 1e-6
    assert features.angle_deg(tl, t) < 1e-3  # arccos near 1 limits the precision
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])  # [t]x has rank 2
    s2 = np.linalg.svd(tx @ R, compute_uv=False)  # E = [t]x R: singular values (|t|, |t|, 0)
    assert s2[2] < 1e-12 and abs(s2[0] - np.linalg.norm(t)) < 1e-12 and abs(s2[1] - np.linalg.norm(t)) < 1e-12


def test_homography_from_four_points_is_exact_for_a_plane():
    rng = np.random.default_rng(8)
    K, R, t, a, b = _two_views(rng, n=40, planar=True)
    H, _ = cv2.findHomography(a[:4], b[:4], 0)
    pred = cv2.perspectiveTransform(a[4:].reshape(-1, 1, 2), H).reshape(-1, 2)
    assert np.abs(pred - b[4:]).max() < 1e-2  # 8 unknowns, 8 equations: exact up to round-off


def test_monocular_scale_is_free():
    rng = np.random.default_rng(9)
    K, R, t, a, b = _two_views(rng)
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    for s in (1.0, 3.7):
        P2 = K @ np.hstack([R, (s * t).reshape(3, 1)])
        X = cv2.triangulatePoints(P1, P2, a.T, b.T)
        X = (X[:3] / X[3]).T
        ra, _ = cam.project(K, np.eye(3), np.zeros(3), X)
        rb, _ = cam.project(K, R, s * t, X)
        assert np.abs(ra - a).max() < 1e-6 and np.abs(rb - b).max() < 1e-6  # every scale fits the images


# --------------------------------------------------------------------------------------------- part 5: gate pose


def test_pnp_four_coplanar_corners_exact_and_p3p_ambiguous():
    K = cam.intrinsics(90.0, 640, 480)
    R = tf.quat_to_mat(np.array([0.2, 0.1, 0.9, 0.3]))
    obj = scenes.GATE_CORNERS_LOCAL
    t = np.array([0.2, -0.1, 4.0])
    uv, z = cam.project(K, R, t, obj)
    assert (z > 0).all()
    s = gate_pose.pnp(uv, K)
    assert tf.rotation_angle_deg(s["R"], R) < 1e-4 and np.linalg.norm(s["t"] - t) < 1e-5
    n, rv, tv = cv2.solveP3P(obj[:3].astype(np.float64), uv[:3], K, None, flags=cv2.SOLVEPNP_P3P)
    assert n >= 2  # three points leave more than one pose


@render
def test_gate_detector_frontal_view():
    sc = gate_pose.GateScene()
    rng = np.random.default_rng(10)
    v = sc.view(3.0, 0.0, rng)
    q = gate_pose.detect_gate(v["rgb"], gate_pose.GATE_HUE["red_gate"])
    assert q is not None
    assert np.linalg.norm(q - v["gt_uv"], axis=1).mean() < 1.5


# ---------------------------------------------------------------------------------------------- part 6: network


def test_augmentation_moves_keypoints_with_the_image():
    from integrations.drone_mujoco.perception import train_keypoints as T

    H, W, n = 96, 128, 16
    x = torch.zeros(n, 3, H, W)
    kp = torch.zeros(n, 1, 2)
    rng = np.random.default_rng(11)
    for i in range(n):  # one bright 3 x 3 blob for each image, its centre is the keypoint
        u, v = int(rng.integers(25, W - 25)), int(rng.integers(25, H - 25))
        x[i, :, v - 1 : v + 2, u - 1 : u + 2] = 1.0
        kp[i, 0] = torch.tensor([u, v], dtype=torch.float)
    g = torch.Generator()
    g.manual_seed(0)
    theta, A, b = T._affine(n, W, H, g, "cpu")
    grid = torch.nn.functional.affine_grid(theta, [n, 3, H, W], align_corners=False)
    y = torch.nn.functional.grid_sample(x, grid, align_corners=False)
    kp2 = torch.einsum("nij,nkj->nki", A, kp) + b[:, None, :]
    ys, xs = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    for i in range(n):
        w = y[i, 0]
        assert abs(float((w * xs).sum() / w.sum()) - kp2[i, 0, 0].item()) < 0.1
        assert abs(float((w * ys).sum() / w.sum()) - kp2[i, 0, 1].item()) < 0.1


def test_soft_argmax_pixel_mapping():
    from integrations.drone_mujoco.perception.keypoint_net import STRIDE, KeypointNet

    net = KeypointNet(pretrained=False).eval()
    h = torch.full((1, 4, 48, 64), -1e4)
    cells = [(3, 5), (60, 40), (10, 30), (33, 2)]
    for k, (j, i) in enumerate(cells):
        h[0, k, i, j] = 0.0
    net.heatmaps = lambda x: h
    with torch.no_grad():
        c, s = net(torch.zeros(1, 3, 192, 256))
    for k, (j, i) in enumerate(cells):
        assert c[0, k, 0].item() == pytest.approx((j + 0.5) * STRIDE - 0.5, abs=1e-3)
        assert c[0, k, 1].item() == pytest.approx((i + 0.5) * STRIDE - 0.5, abs=1e-3)
    assert torch.allclose(s, torch.ones_like(s))


def test_onnx_export_parity(tmp_path):
    from integrations.drone_mujoco.perception import export_onnx
    from integrations.drone_mujoco.perception.keypoint_net import KeypointNet

    torch.manual_seed(0)
    net = KeypointNet(pretrained=False).eval()
    p = tmp_path / "m.onnx"
    export_onnx.export(net, p, dynamic=True)
    imgs = np.random.default_rng(0).integers(0, 256, (3, 192, 256, 3), dtype=np.uint8)
    par = export_onnx.parity(net, p, imgs, [1, 3])
    assert par["3"]["corners_max_abs_px"] < 1e-2


@render
def test_background_provider_replaces_the_sky():
    from integrations.drone_mujoco.perception import keypoint_data as kd

    class Magenta:
        name = "magenta"

        def __call__(self, rng, h, w):
            img = np.zeros((h, w, 3), np.uint8)
            img[..., 0] = 255
            img[..., 2] = 255
            return img

    s = kd.GateSampler()
    rng = np.random.default_rng(12)
    sample = s.sample_dr(rng, "train", "train")
    img = s.render(rng, Magenta(), sensor=False)
    s.renderer.enable_segmentation_rendering()
    s.renderer.update_scene(s.data, camera=course.FRONT_CAMERA)
    seg = s.renderer.render()
    sky = seg[..., 0] < 0
    assert sky.any() and (img[sky] == [255, 0, 255]).all()
    assert kd.GateSampler._inside(sample["uv"], np.ones(4))


def test_near_distractors_keep_the_target_the_nearest_gate():
    from integrations.drone_mujoco.perception import keypoint_data as kd

    s = kd.GateSampler()
    rng = np.random.default_rng(14)
    near = 0
    for _ in range(40):
        sample = s.sample_dr(rng, "train", "train", distractor="near")
        z_t = s._corners(sample["target"])[1].mean()
        for g in course.GATE_NAMES:
            if g == sample["target"] or scenes.gate_pose(s.model, s.data, g)[2, 3] < -5:  # hidden below the floor
                continue
            z = s._corners(g)[1].mean()
            assert z >= z_t + 0.2
            near += z < z_t + 3.5
    assert near > 0  # some other gates are within 3.5 m of the target depth


def test_dataset_splits_hold_out_the_cyan_hues():
    from integrations.drone_mujoco.perception import keypoint_data as kd

    rng = np.random.default_rng(13)
    tr = np.array([kd.sample_hue(rng, "train") for _ in range(5000)])
    ho = np.array([kd.sample_hue(rng, "held_out") for _ in range(500)])
    lo, hi = kd.HELD_OUT_HUE
    assert not ((tr >= lo) & (tr <= hi)).any() and ((ho >= lo) & (ho <= hi)).all()


# ------------------------------------------------------------------------------------------- results in the repo


def _load(name):
    p = RESULTS / name
    if not p.exists():
        pytest.skip(f"{name} not in results/")
    return json.loads(p.read_text())


def test_results_geometry_quoted_in_readme():
    r = _load("geometry.json")
    assert r["part1_camera_1280x960"]["error_px"]["opencv_centres_cx=(W-1)/2"]["mean"] < 0.25
    assert r["part3_transforms"]["chain_position_error_m_max"] < 1e-12


def test_results_calibration_low_rms_does_not_prove_a_good_model():
    r = _load("calibration.json")
    fronto = [row for row in r["table"] if row["set"] == "fronto_parallel" and row["n_views"] == 30][0]
    good = [row for row in r["table"] if row["set"] == "good" and row["n_views"] == 30 and not row["k3_free"]][0]
    assert fronto["rms"]["median"] < 0.15  # the fit looks fine ...
    assert abs(fronto["f_err_pct"]["median"]) > 10 * abs(good["f_err_pct"]["median"])  # ... the model is wrong


def _t_upper(m):
    return m["ci95"][1]


def test_results_pretraining_helps_in_distribution_and_hurts_the_course():
    k = _load("keypoints.json")
    for n in (250, 1000, 4000, 16000, 64000):
        pre, scr = k[f"size_n{n}_pre"]["best_val"], k[f"size_n{n}_scratch"]["best_val"]
        assert pre["test_iid"]["corner_err_px"]["mean"] < scr["test_iid"]["corner_err_px"]["mean"]
    pre, scr = k["size_n16000_pre"]["best_val"]["course"], k["size_n16000_scratch"]["best_val"]["course"]
    assert _t_upper(scr["corner_err_px"]) < pre["corner_err_px"]["ci95"][0]


def test_results_near_distractors_fix_the_course_split():
    k = _load("keypoints.json")
    far, near = k["size_n16000_pre"]["best_val"]["course"], k["near_n16000_pre"]["best_val"]["course"]
    assert _t_upper(near["corner_err_px"]) < far["corner_err_px"]["ci95"][0]


def test_results_augmentation_beats_weight_decay_on_small_data():
    k = _load("keypoints.json")
    for n in (250, 1000):
        aug = k[f"reg_n{n}_aug"]["best_val_err_px"]
        assert _t_upper(aug) < k[f"reg_n{n}_none"]["best_val_err_px"]["ci95"][0]
        assert _t_upper(aug) < k[f"reg_n{n}_wd"]["best_val_err_px"]["ci95"][0]


def test_results_onnx_matches_torch():
    for name in ("onnx_onnx_near_pre.json", "onnx_onnx_near_scratch.json"):
        r = _load(name)
        par = r["parity_onnxruntime_cpu_vs_torch_cpu"]
        assert max(v["corners_max_abs_px"] for p in par.values() for k, v in p.items() if k[0].isdigit()) < 0.01
