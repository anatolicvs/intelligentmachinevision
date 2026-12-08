"""Lesson 03: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e newton python physical_ai/lesson03_frames/run.py                     # our solution
  pixi run --frozen -e newton python physical_ai/lesson03_frames/run.py --target exercise   # your exercise.py
  pixi run --frozen -e newton python physical_ai/lesson03_frames/run.py --quick             # no Isaac Lab, short GIF

Parts:
  1. Ex 1: the yaw tuple of LAB arm/02 read in both orders; the place quaternion of ROS lab/04 and two misreads;
     our product and rotation against MuJoCo, OpenUSD (Gf) and SciPy on random cases.
  2. Ex 2: the camera rotations of the Isaac Sim course under three orders; the upper and lower case of SciPy and
     MuJoCo; the rotate op of a camera that Kit wrote (Newton's test asset).
  3. Ex 3: a turn in the tool frame and in the world frame (GIF); the named poses of the bootcamp; the random
     camera turn of S2R 09 on either side.
  Oracle: Isaac Lab 3.0 (quat_mul, quat_apply, quat_from_euler_xyz, combine_frame_transforms) on 100 cases.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402


def r6(v) -> list[float]:
    return [round(float(x), 6) for x in np.ravel(v)]


def quaternions_part(m, h, rng) -> dict:
    import mujoco
    from pxr import Gf
    from scipy.spatial.transform import Rotation
    yaw = {}
    for order in ("xyzw", "wxyz"):
        angle, axis = m.angle_axis(m.to_wxyz(h.YAW_TUPLE, order))
        yaw[f"as_{order}"] = {"angle_deg": round(angle, 4), "axis": r6(axis)}
    f = h.PLACE_FIELDS
    q = np.array([f["w"], f["x"], f["y"], f["z"]])
    norm = float(np.linalg.norm(q))
    unit = q / norm

    def reading(qq):
        qq = np.asarray(qq, dtype=float)
        angle, axis = m.angle_axis(qq)
        rel = m.quat_mul(unit * [1, -1, -1, -1], qq / np.linalg.norm(qq))
        return {"angle_deg": round(angle, 4), "axis": r6(axis), "tool_z": r6(m.quat_rotate(qq, [0, 0, 1])),
                "error_deg": round(m.angle_axis(rel)[0], 4)}
    place = {"fields": dict(f), "norm": round(norm, 6), "named": reading(q),
             "positional_xyzw": reading(m.to_wxyz(h.PLACE_PRINTED, "xyzw")),
             "w_x_swapped": reading([f["x"], f["w"], f["y"], f["z"]])}
    a, b = h.random_quats(rng, 1000), h.random_quats(rng, 1000)
    v = rng.normal(size=(1000, 3))
    ours, turned = m.quat_mul(a, b), m.quat_rotate(a, v)
    err = {"mujoco": 0.0, "openusd_gf": 0.0, "scipy": 0.0}
    for i in range(1000):
        mj = np.zeros(4)
        mujoco.mju_mulQuat(mj, a[i], b[i])
        gp = Gf.Quatd(a[i, 0], Gf.Vec3d(*a[i, 1:])) * Gf.Quatd(b[i, 0], Gf.Vec3d(*b[i, 1:]))
        sp = (Rotation.from_quat(a[i], scalar_first=True) * Rotation.from_quat(b[i], scalar_first=True)).as_quat(
            scalar_first=True)
        sv = Rotation.from_quat(a[i], scalar_first=True).apply(v[i])
        err["mujoco"] = max(err["mujoco"], float(np.max(np.abs(ours[i] - mj))))
        err["openusd_gf"] = max(err["openusd_gf"], float(np.max(np.abs(ours[i] - [gp.GetReal(), *gp.GetImaginary()]))))
        err["scipy"] = max(err["scipy"], float(min(np.max(np.abs(ours[i] - sp)), np.max(np.abs(ours[i] + sp)))),
                           float(np.max(np.abs(turned[i] - sv))))
    return {"yaw_tuple": {"numbers": list(h.YAW_TUPLE), **yaw}, "place": place,
            "page_orders": {"LAB arm/02": "x, y, z, w (a comment names XYZW)",
                            "GFR multi/07": "w, x, y, z (a comment names the order)",
                            "ROS lab/04": "fields by name, printed w, x, y, z"},
            "library_agreement": {"cases": 1000, "max_abs_diff": err}}


def euler_part(m, h, rng) -> dict:
    import mujoco
    from scipy.spatial.transform import Rotation
    cameras = {}
    for name, angles in h.CAMERAS.items():
        cameras[name] = {o: {k: r6(v) for k, v in m.camera_axes(m.euler_to_matrix(angles, o)).items()
                             if k in ("look", "up")} for o in ("XYZ", "YXZ", "ZYX")}
    worst_usd, lower, upper_mj, upper_sp = 0.0, 0.0, 0.0, np.inf
    for _ in range(100):
        angles = rng.uniform(-170, 170, 3)
        for order in h.ORDERS:
            worst_usd = max(worst_usd, float(np.max(np.abs(m.euler_to_matrix(angles, order) -
                                                            h.usd_rotation(order, angles)))))
        ours = m.euler_to_matrix(angles, "XYZ")
        lower = max(lower, float(np.max(np.abs(ours - Rotation.from_euler("xyz", angles, degrees=True).as_matrix()))))
        upper_sp = min(upper_sp, float(np.max(np.abs(ours - Rotation.from_euler("XYZ", angles,
                                                                                  degrees=True).as_matrix()))))
        q = np.zeros(4)
        mujoco.mju_euler2Quat(q, np.radians(angles), "XYZ")
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, q)
        upper_mj = max(upper_mj, float(np.max(np.abs(ours - mat.reshape(3, 3)))))
    cam = h.kit_camera()
    R = m.euler_to_matrix(cam["value"], "YXZ")
    kit = {"file": "newton/" + h.KIT_CAMERA_FILE, "op": cam["op"], "op_order": cam["op_order"],
           "value_deg": r6(cam["value"]), **{k: r6(v) for k, v in m.camera_axes(R).items()},
           "max_abs_diff_to_openusd": float(np.max(np.abs(R - cam["world_row_major"][:3, :3].T)))}
    return {"cameras": cameras,
            "usd_rotate_ops": {"orders": len(h.ORDERS), "cases": 100, "max_abs_diff": worst_usd},
            "case_convention": {"scipy_lower_xyz_max_diff": lower, "mujoco_upper_XYZ_max_diff": upper_mj,
                                "scipy_upper_XYZ_min_diff": upper_sp},
            "kit_camera": kit}


def frames_part(m, h, rng, out: pathlib.Path, quick: bool) -> dict:
    from scipy.spatial.transform import Rotation
    theta = 30.0
    T = m.pose(m.to_wxyz(Rotation.from_euler("xyz", [20, -35, 50], degrees=True).as_quat(), "xyzw"),
               [0.6, 0.3, 0.5])
    D = h.turn_x(theta)
    p = T[:3, 3]
    p_perp = p - np.dot(p, [1, 0, 0]) * np.array([1, 0, 0])
    tool = {"theta_deg": theta, "tcp_m": r6(p),
            "local_shift_m": float(np.linalg.norm(m.compose_local(T, D)[:3, 3] - p)),
            "world_shift_m": round(float(np.linalg.norm(m.compose_world(T, D)[:3, 3] - p)), 6),
            "chord_closed_form_m": round(float(2 * np.sin(np.radians(theta) / 2) * np.linalg.norm(p_perp)), 6)}
    home = m.pose(m.to_wxyz(Rotation.from_euler("xyz", [0, 0, 35], degrees=True).as_quat(), "xyzw"),
                  [40.0, 10.0, 75.0])
    shift = np.eye(4)
    shift[0, 3] = -h.NAMED_OFFSET
    left = m.compose_world(home, shift)
    named = {"home_yaw_deg": 35.0, "home_position": r6(home[:3, 3]), "left_position": r6(left[:3, 3]),
             "left_again_identical": bool(np.array_equal(m.compose_world(home, shift), left)),
             "jog_twice_position": r6(m.compose_world(left, shift)[:3, 3]),
             "own_frame_position": r6(m.compose_local(home, shift)[:3, 3])}
    base = m.to_wxyz(Rotation.from_euler("xyz", [60, 0, 90], degrees=True).as_quat(), "xyzw")
    gaps, deltas = [], []
    for _ in range(1000):
        delta = m.to_wxyz(Rotation.from_euler("xyz", rng.uniform(-h.S2R_ROT_RANGE, h.S2R_ROT_RANGE, 3)).as_quat(),
                          "xyzw")
        local, world = m.quat_mul(base, delta), m.quat_mul(delta, base)
        gaps.append(m.angle_axis(m.quat_mul(local * [1, -1, -1, -1], world))[0])
        deltas.append(m.angle_axis(delta)[0])
    camera = {"base_euler_xyz_deg": [60, 0, 90], "range_rad": h.S2R_ROT_RANGE, "samples": 1000,
              "max_delta_deg": round(max(deltas), 4), "max_gap_local_world_deg": round(max(gaps), 4),
              "mean_gap_local_world_deg": round(float(np.mean(gaps)), 4)}
    start = m.pose(m.to_wxyz(Rotation.from_euler("xyz", [0, 25, 0], degrees=True).as_quat(), "xyzw"),
                   [0.2, 0.55, 0.35])
    gif = h.gif_local_world(m, out / "lesson03_local_world.gif", start, n_frames=12 if quick else 30, step_deg=12.0)
    return {"tool_point": tool, "named_poses": named, "camera_delta": camera, "gif": gif}


def isaaclab_part(m, h) -> dict | None:
    if course.interpreter("isaaclab") is None:
        return None
    rng = np.random.default_rng(course.seed("lesson03 run isaaclab"))
    a, b = h.random_quats(rng, 100), h.random_quats(rng, 100)
    v, e = rng.normal(size=(100, 3)), rng.uniform(-3, 3, size=(100, 3))
    t01, t12 = rng.uniform(-2, 2, size=(100, 3)), rng.uniform(-1, 1, size=(100, 3))
    out = h.isaaclab_oracle(a[:, [1, 2, 3, 0]], b[:, [1, 2, 3, 0]], v, e, t01, t12)
    qm = m.to_wxyz(np.array(out["quat_mul"]), "xyzw")
    ours = m.quat_mul(a, b)
    sign = np.sign(np.sum(qm * ours, axis=1, keepdims=True))
    euler = max(float(np.max(np.abs(m.euler_to_matrix(np.degrees(e[i]), "XYZ") - np.array(out["matrix_from_quat"][i]))))
                for i in range(100))
    comb = max(float(np.max(np.abs(m.compose_local(m.pose(a[i], t01[i]), m.pose(b[i], t12[i]))[:3, 3] -
                                   np.array(out["t02"][i])))) for i in range(100))
    return {"isaaclab": out["version"], "cases": 100,
            "max_abs_diff": {"quat_mul": float(np.max(np.abs(qm * sign - ours))),
                             "quat_apply": float(np.max(np.abs(m.quat_rotate(a, v) - np.array(out["quat_apply"])))),
                             "quat_from_euler_xyz": euler, "combine_frame_transforms": comb}}


def main() -> None:
    args = course.run_parser(__doc__).parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE, quick=args.quick, target=target)
    rng = np.random.default_rng(course.seed("lesson03 run"))

    quats = quaternions_part(m, h, rng)
    euler = euler_part(m, h, rng)
    frames = frames_part(m, h, rng, out, args.quick)
    oracle = None if args.quick else isaaclab_part(m, h)
    results = {"quaternions": quats, "euler": euler, "frames": frames, "isaaclab_oracle": oracle}
    sources = {
        "quaternions.yaw_tuple": "LAB train-a-robot-arm/02-so101-robot, SO-101 Robot Configuration; test "
                                 "test_ex1_the_yaw_tuple_read_two_ways",
        "quaternions.place": "ROS lab/04-pick-and-place-simulation, Launch the Core Stack; closed forms; test "
                             "test_ex1_the_place_quaternion_and_two_misreads",
        "quaternions.page_orders": "the comments and field names of LAB arm/02, GFR multi/07 and ROS lab/04",
        "quaternions.library_agreement": "MuJoCo mju_mulQuat, OpenUSD Gf.Quatd, SciPy Rotation; test "
                                         "test_ex1_three_libraries_agree_after_the_right_permutation",
        "euler.cameras": "SIM building/03 and ingesting/03, camera rotations; closed forms; test "
                         "test_ex2_the_course_camera_rotations",
        "euler.usd_rotate_ops": "UsdGeom rotate ops of 6 orders; test test_ex2_euler_equals_the_rotate_ops_of_openusd",
        "euler.case_convention": "SciPy from_euler and MuJoCo mju_euler2Quat; test test_ex2_same_letters_opposite_case",
        "euler.kit_camera": "newton/tests/assets/cube_cylinder.usda (Newton 1.8.0, Apache-2.0); test "
                            "test_ex2_kit_writes_cameras_with_rotate_yxz",
        "frames.tool_point": "closed form 2 sin(theta/2) |p_perp|; test test_ex3_a_tool_frame_turn_keeps_the_tool_point",
        "frames.named_poses": "BOOT lab-1/establish-the-cube-link, named poses; test "
                              "test_ex3_named_poses_repeat_and_jogs_add_up",
        "frames.camera_delta": "S2R 09, randomize_camera_pose (rotation ranges 0.05 rad); test "
                               "test_ex3_a_delta_turn_on_either_side",
        "frames.gif": "helpers.gif_local_world on compose_local and compose_world",
    }
    if oracle is not None:
        sources["isaaclab_oracle"] = "isaaclab.utils.math in the Isaac Lab venv ($IMV_DATA, course.ORACLES); tests " \
                                     "test_oracle_isaaclab_*"
    versions = course.versions("numpy", "scipy", "usd-core", "mujoco", "newton", "matplotlib")
    path = course.write_results(HERE, results, sources, target=target, quick=args.quick, device="cpu",
                                versions=versions)

    f = h.PLACE_FIELDS
    q_named = np.array([f["w"], f["x"], f["y"], f["z"]])
    panels = [("yaw tuple read as x, y, z, w\n90 deg about z", m.to_wxyz(h.YAW_TUPLE, "xyzw")),
              ("the same numbers read as w, x, y, z\n180 deg about (0, 1, 1)", m.to_wxyz(h.YAW_TUPLE, "wxyz")),
              ("place pose by field names\ntool z points down", q_named),
              ("place pose, labels w and x swapped\ntool z stays near up", np.array([f["x"], f["w"], f["y"], f["z"]]))]
    h.plot_quaternion_order([(t, m.pose(q, [0, 0, 0])[:3, :3]) for t, q in panels],
                            out / "lesson03_quaternion_order.png")
    cams = [("(0, -90, 0), any order:\nlooks along +X, up along +Y", m.euler_to_matrix((0, -90, 0), "XYZ"), False),
            ("(90, -90, 0), rotateXYZ:\nlooks along +Y, up along -X", m.euler_to_matrix((90, -90, 0), "XYZ"), False),
            ("(90, -90, 0), rotateYXZ:\nlooks along +X, up along +Z", m.euler_to_matrix((90, -90, 0), "YXZ"), True)]
    h.plot_camera_orders(cams, out / "lesson03_camera_orders.png")

    print(f"wrote {path.relative_to(course.REPO)} and the figures in {out.relative_to(course.REPO)}/")
    print(f"  yaw tuple: {quats['yaw_tuple']}")
    print(f"  place: {quats['place']}")
    print(f"  libraries: {quats['library_agreement']}")
    print(f"  cameras: {euler['cameras']}")
    print(f"  usd ops: {euler['usd_rotate_ops']}, case: {euler['case_convention']}")
    print(f"  kit camera: {euler['kit_camera']}")
    print(f"  frames: {frames['tool_point']}\n  named: {frames['named_poses']}\n  camera delta: {frames['camera_delta']}")
    print(f"  gif: {frames['gif']}")
    print(f"  isaac lab: {oracle}")


if __name__ == "__main__":
    main()
