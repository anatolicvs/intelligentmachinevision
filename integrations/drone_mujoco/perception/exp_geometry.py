"""Parts 1 and 3: the camera model and the transform chain, measured against MuJoCo.

    MUJOCO_GL=egl python -m integrations.drone_mujoco.perception.exp_geometry --out DIR

Part 1: corner markers at the 4 outer face corners of each gate; a segmentation render that shows only
the markers; the centroid of each marker against the projection of its centre with K and (R, t).
Part 3: T_WC = T_WB T_BC against cam_xpos and cam_xmat; the quaternion order of MuJoCo and scipy.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from integrations.drone_mujoco.perception import camera as cam
from integrations.drone_mujoco.perception import scenes
from integrations.drone_mujoco.perception import transforms as tf
from integrations.drone_mujoco.scene import course


def random_view(rng: np.random.Generator, gate_T: np.ndarray, dist=(1.5, 6.0), max_angle=50.0, roll=20.0):
    """T_WC of a camera on the +x side of a gate, looking near the gate centre."""
    d = rng.uniform(*dist)
    yaw = math.radians(rng.uniform(-max_angle, max_angle))
    elev = math.radians(rng.uniform(-15.0, 15.0))
    local = np.array([math.cos(yaw) * math.cos(elev), math.sin(yaw) * math.cos(elev), math.sin(elev)]) * d
    eye = gate_T[:3, :3] @ local + gate_T[:3, 3]
    target = gate_T[:3, 3] + rng.normal(0.0, 0.15, 3)
    return tf.look_at(eye, target, roll_deg=rng.uniform(-roll, roll))


def marker_centroids(seg: np.ndarray, marker_ids: dict, min_px: int = 12) -> dict:
    """Centroid (u, v) of each marker geom in a segmentation render; skips markers that touch the border."""
    out = {}
    ids = seg[..., 0]
    types = seg[..., 1]
    H, W = ids.shape
    for gid, key in marker_ids.items():
        mask = (ids == gid) & (types == int(mujoco.mjtObj.mjOBJ_GEOM))
        n = int(mask.sum())
        if n < min_px:
            continue
        ys, xs = np.nonzero(mask)
        if xs.min() == 0 or ys.min() == 0 or xs.max() == W - 1 or ys.max() == H - 1:
            continue
        out[key] = (float(xs.mean()), float(ys.mean()), n)
    return out


def part1_camera(n_views: int, width: int, height: int, seed: int = 0) -> dict:
    spec = scenes.course_spec(track="fixed", rotated=True)
    scenes.add_corner_markers(spec, radius=0.02)
    scenes.offscreen(spec, width, height)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    marker_ids = {}
    for g in course.GATE_NAMES:
        for k in range(4):
            marker_ids[model.geom(f"{g}_marker_{k}").id] = (g, k)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[scenes.MARKER_GROUP] = 1
    renderer = mujoco.Renderer(model, height, width)
    renderer.enable_segmentation_rendering()
    K = cam.camera_intrinsics(model, course.FRONT_CAMERA, width, height)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_views):
        g = course.GATE_NAMES[rng.integers(3)]
        T_WC = random_view(rng, scenes.gate_pose(model, data, g))
        T_WB = tf.body_pose_for_camera(model, course.FRONT_CAMERA, T_WC)
        scenes.set_drone_pose(model, data, tf.freejoint_qpos(T_WB))
        renderer.update_scene(data, camera=course.FRONT_CAMERA, scene_option=opt)
        seg = renderer.render()
        cents = marker_centroids(seg, marker_ids)
        R, t = cam.camera_extrinsics(model, data, course.FRONT_CAMERA)
        for (gname, k), (u, v, n) in cents.items():
            X = data.geom_xpos[model.geom(f"{gname}_marker_{k}").id]
            Xc = R @ X + t
            uv_cv, _ = cam.project(K, R, t, X[None])
            # the variants that a reader can get wrong
            K_gl = K.copy()
            K_gl[0, 2], K_gl[1, 2] = width / 2.0, height / 2.0
            uv_gl, _ = cam.project(K_gl, R, t, X[None])
            K_h = K.copy()
            K_h[0, 0] = K_h[1, 1] = (width / 2.0) / math.tan(math.radians(course.FRONT_CAMERA_FOVY) / 2.0)
            uv_h, _ = cam.project(K_h, R, t, X[None])
            uv_course, _ = course.project_points(model, data, course.FRONT_CAMERA, X[None], width, height)
            rows.append(
                {
                    "u": u, "v": v, "npx": n, "depth": float(Xc[2]),
                    "err_cv": float(np.linalg.norm(uv_cv[0] - (u, v))),
                    "du_cv": float(uv_cv[0, 0] - u), "dv_cv": float(uv_cv[0, 1] - v),
                    "err_gl": float(np.linalg.norm(uv_gl[0] - (u, v))),
                    "err_fovx": float(np.linalg.norm(uv_h[0] - (u, v))),
                    "err_course_helper": float(np.linalg.norm(uv_course[0] - (u, v))),
                }
            )
        # without the axis flip, the OpenCV formula sees every point behind the camera
    renderer.close()
    e = {k: np.array([r[k] for r in rows]) for k in rows[0]}

    boot = np.random.default_rng(seed + 1000)

    def ci(a):  # 95 % bootstrap interval of the mean, 2000 resamples of the markers
        m = a[boot.integers(0, len(a), (2000, len(a)))].mean(axis=1)
        return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

    def stats(a):
        return {"mean": float(a.mean()), "mean_ci95": ci(a), "median": float(np.median(a)),
                "p95": float(np.percentile(a, 95)), "max": float(a.max())}

    # the missing flip: X_c = R_wc^T (X - p) used as if it were an OpenCV point
    bad_depth = []
    for _ in range(200):
        g = course.GATE_NAMES[rng.integers(3)]
        T_WC = random_view(rng, scenes.gate_pose(model, data, g))
        Xc_mj = tf.apply(tf.se3_inv(T_WC), scenes.gate_corners_world(model, data, g))
        bad_depth.append(float(np.mean(Xc_mj[:, 2] > 0)))
    return {
        "width": width, "height": height, "fovy_deg": course.FRONT_CAMERA_FOVY, "K": K.tolist(),
        "views": n_views, "markers_measured": len(rows), "marker_radius_m": 0.02,
        "depth_m": stats(e["depth"]), "pixels_per_marker": stats(e["npx"].astype(float)),
        "error_px": {
            "opencv_centres_cx=(W-1)/2": stats(e["err_cv"]),
            "pixel_edge_cx=W/2": stats(e["err_gl"]),
            "fovy_read_as_horizontal": stats(e["err_fovx"]),
            "course.project_points (drone RL helper, cx=W/2)": stats(e["err_course_helper"]),
        },
        "bias_px_opencv": {"du_mean": float(e["du_cv"].mean()), "du_mean_ci95": ci(e["du_cv"]),
                           "dv_mean": float(e["dv_cv"].mean()), "dv_mean_ci95": ci(e["dv_cv"])},
        "no_axis_flip_fraction_of_corners_with_positive_z": float(np.mean(bad_depth)),
    }


def part3_transforms(n: int = 500, seed: int = 1) -> dict:
    model = course.build_course(track="fixed", rotated=True)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    cid = model.camera(course.FRONT_CAMERA).id
    errs_p, errs_R, errs_inv, errs_O = [], [], [], []
    for _ in range(n):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        p = rng.uniform(-5, 5, 3)
        scenes.set_drone_pose(model, data, np.concatenate([p, q]))
        T_WC = tf.camera_pose_chain(model, data, course.FRONT_CAMERA)
        errs_p.append(np.linalg.norm(T_WC[:3, 3] - data.cam_xpos[cid]))
        errs_R.append(np.abs(T_WC[:3, :3] - data.cam_xmat[cid].reshape(3, 3)).max())
        errs_inv.append(np.abs(tf.se3_inv(T_WC) @ T_WC - np.eye(4)).max())
        R, t = tf.world_to_opencv(T_WC)
        R2, t2 = cam.camera_extrinsics(model, data, course.FRONT_CAMERA)
        errs_O.append(max(np.abs(R - R2).max(), np.abs(t - t2).max()))
    # quaternion order: MuJoCo (w, x, y, z) against scipy (x, y, z, w)
    right, wrong, own = [], [], []
    for _ in range(n):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        M = np.zeros(9)
        mujoco.mju_quat2Mat(M, q)
        M = M.reshape(3, 3)
        right.append(tf.rotation_angle_deg(Rotation.from_quat(tf.wxyz_to_xyzw(q)).as_matrix(), M))
        wrong.append(tf.rotation_angle_deg(Rotation.from_quat(q).as_matrix(), M))
        own.append(tf.rotation_angle_deg(tf.quat_to_mat(q), M))
    # composition order: T_WB T_BC is right; T_BC T_WB is not
    T_BC = tf.camera_in_body(model, cid)
    swapped = []
    for _ in range(n):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        scenes.set_drone_pose(model, data, np.concatenate([rng.uniform(-5, 5, 3), q]))
        T_WB = tf.body_pose(data, model.body("x2").id)
        swapped.append(np.linalg.norm((T_BC @ T_WB)[:3, 3] - data.cam_xpos[cid]))
    return {
        "samples": n,
        "chain_position_error_m_max": float(np.max(errs_p)),
        "chain_rotation_entry_error_max": float(np.max(errs_R)),
        "inverse_identity_error_max": float(np.max(errs_inv)),
        "opencv_extrinsics_two_paths_max_diff": float(np.max(errs_O)),
        "scipy_with_xyzw_angle_error_deg_max": float(np.max(right)),
        "scipy_fed_wxyz_angle_error_deg": {"mean": float(np.mean(wrong)), "min": float(np.min(wrong)),
                                           "max": float(np.max(wrong))},
        "own_quat_to_mat_angle_error_deg_max": float(np.max(own)),
        "swapped_composition_position_error_m_mean": float(np.mean(swapped)),
        "T_BC": T_BC.tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--views", type=int, default=300)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = {
        "part1_camera_1280x960": part1_camera(args.views, 1280, 960),
        "part1_camera_640x480": part1_camera(args.views, 640, 480, seed=5),
        "part3_transforms": part3_transforms(),
        "mujoco": mujoco.__version__,
    }
    res["wall_s"] = time.time() - t0
    (args.out / "geometry.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
