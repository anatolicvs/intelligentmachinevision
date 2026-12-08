"""Lesson 05: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e newton python physical_ai/lesson05_urdf_to_usd/run.py                     # our solution
  pixi run --frozen -e newton python physical_ai/lesson05_urdf_to_usd/run.py --target exercise   # your exercise.py
  pixi run --frozen -e newton python physical_ai/lesson05_urdf_to_usd/run.py --quick             # no Lime robot

Parts:
  1. Ex 1: the joint frames of the SimpleRobot of the Isaac Sim course, before and after the fix of localRot1;
     pxr's reading of localPos0; where Newton puts each wheel.
  2. Ex 2: four robots converted from URDF to USD (SimpleRobot, our arm, Newton's cartpole, the TurtleBot3 Lime),
     each read by Newton's URDF importer and by Newton's USD importer.
  3. Ex 3: the audit of a correct conversion and of four conversions with one fault each.
  4. Source pitfalls: a joint inside a link; the two places of the articulation root.
"""

from __future__ import annotations

import math
import pathlib
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402

def bodies(h):
    chassis = {"pos": np.array([0.0, 0.0, h.ROBOT_HEIGHT]), "rot": np.array([1.0, 0, 0, 0]),
               "scale": np.array(h.CHASSIS_SCALE)}
    rx90 = h.quat_from_axis_angle((1, 0, 0), math.pi / 2)
    wheels = {n: {"pos": np.array([x, y, h.ROBOT_HEIGHT]), "rot": rx90, "scale": np.array(h.WHEEL_SCALE)}
              for n, (x, y) in h.WHEELS.items()}
    return chassis, wheels


def euler_xyz_deg(q) -> list[float]:
    from scipy.spatial.transform import Rotation
    return [round(float(v), 9) for v in Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_euler("xyz", degrees=True)]


def frames_part(m, h) -> tuple[dict, dict]:
    import warnings
    from pxr import UsdPhysics
    from scipy.spatial.transform import Rotation
    chassis, wheels = bodies(h)
    good = {n: m.local_frames(chassis, w, {"pos": w["pos"], "rot": np.array([1.0, 0, 0, 0])}) for n, w in wheels.items()}
    bad = {n: (f[0], f[1], f[2], np.array([1.0, 0, 0, 0])) for n, f in good.items()}
    out, plot = {}, {}
    for key, frames in (("before", bad), ("after", good)):
        stage = h.simple_robot_stage(frames)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            descs = {str(p): d for p, d in zip(*UsdPhysics.LoadUsdPhysicsFromRange(stage, ["/"])[
                UsdPhysics.ObjectType.RevoluteJoint])}
        model = h.newton_model(stage, urdf=False)
        poses = h.newton_fk(model)
        fl = poses["Front_Left_Wheel"]
        axis = Rotation.from_quat(fl[3:]).apply([0.0, 0.0, 1.0])
        angle, dist = m.frame_gap(chassis, wheels["Front_Left"], frames["Front_Left"])
        f = frames["Front_Left"]
        out[key] = {"local_pos0": [round(float(v), 9) for v in f[0]], "local_rot1_xyz_deg": euler_xyz_deg(f[3]),
                    "pxr_local_pose0_m": [round(float(v), 7) for v in descs["/World/SimpleRobot/Front_Left_Joint"]
                                          .localPose0Position],
                    "gap_deg": round(angle, 9), "gap_m": round(dist, 9),
                    "newton_wheel_pos": [round(float(v), 6) for v in fl[:3]],
                    "newton_wheel_axis": [round(float(v), 6) for v in axis]}
        r0 = h.quat_to_matrix(chassis["rot"])
        frame0 = {"pos": chassis["pos"] + r0 @ (chassis["scale"] * f[0]), "rot": h.quat_mul(chassis["rot"], f[1])}
        w = wheels["Front_Left"]
        frame1 = {"pos": w["pos"] + h.quat_to_matrix(w["rot"]) @ (w["scale"] * f[2]), "rot": h.quat_mul(w["rot"], f[3])}
        x, y, z = (round(v) + 0.0 for v in out[key]["local_rot1_xyz_deg"])
        plot[f"localRot1 = ({x:.0f}, {y:.0f}, {z:.0f}), {key} the fix"] = {
            "chassis": chassis, "wheel": {"pos": fl[:3], "rot": np.array([fl[6], fl[3], fl[4], fl[5]])},
            "authored": {"pos": w["pos"], "rot": w["rot"]},
            "frame0": frame0, "frame1": frame1, "gap_deg": angle}
    return out, plot


def compare(h, urdf, usd, floating, rng, samples=50) -> tuple[dict, dict, dict]:
    t0 = time.perf_counter()
    ma = h.newton_model(urdf, urdf=True, floating=floating)
    t1 = time.perf_counter()
    mb = h.newton_model(usd, urdf=False)
    t2 = time.perf_counter()
    a, b = h.model_table(ma), h.model_table(mb)
    pos, rot = 0.0, 0.0
    for _ in range(samples):
        q = h.random_q(a, rng)
        pa, pb = h.newton_fk(ma, q), h.newton_fk(mb, q)
        for name in a["bodies"]:
            pos = max(pos, float(np.linalg.norm(pa[name][:3] - pb[name][:3])))
            qa, qb = pa[name][[6, 3, 4, 5]], pb[name][[6, 3, 4, 5]]
            r = h.quat_mul(h.quat_conj(qa), qb)
            rot = max(rot, 2 * math.atan2(float(np.linalg.norm(r[1:])), abs(float(r[0]))))
    kinds: dict[str, int] = {}
    for j in b["joints"].values():
        kinds[j["type"]] = kinds.get(j["type"], 0) + 1
    return {"bodies": len(b["bodies"]), "dof": b["dof"], "joint_types_usd": kinds, "colliders": b["colliders"],
            "shapes_urdf_import": a["shapes"], "same_bodies": set(a["bodies"]) == set(b["bodies"]),
            "same_dof": a["dof"] == b["dof"], "max_position_gap_m": pos, "max_rotation_gap_rad": rot,
            "samples": samples, "mimic": {n: j["mimic"] for n, j in b["joints"].items() if j["mimic"]},
            "add_urdf_s": round(t1 - t0, 2), "add_usd_s": round(t2 - t1, 2)}, a, b


def conversions_part(m, h, rng, tmp: pathlib.Path, quick: bool) -> tuple[dict, list]:
    import newton.examples
    robots = {"simple_robot": (h.simple_robot_urdf(), True), "arm": (h.arm_urdf(), False),
              "cartpole": (pathlib.Path(newton.examples.get_asset("cartpole.urdf")), False)}
    if not quick:
        robots["lime"] = (h.LIME_URDF, True)
    out, table_rows = {}, []
    for name, (src, floating) in robots.items():
        if isinstance(src, str):
            path = tmp / f"{name}.urdf"
            path.write_text(src)
        else:
            path = src
        robot = h.parse_urdf(path)
        usd = tmp / f"{name}.usdc"
        t0 = time.perf_counter()
        h.convert(robot, usd, m.usd_joint, m.mass_spec, floating=floating)
        seconds = time.perf_counter() - t0
        result, a, b = compare(h, path, str(usd), floating, rng, samples=10 if name == "lime" else 50)
        kinds: dict[str, int] = {}
        for j in robot["joints"]:
            kinds[j["type"]] = kinds.get(j["type"], 0) + 1
        out[name] = {"links": len(robot["links"]), "urdf_joint_types": kinds, "floating": floating,
                     "convert_s": round(seconds, 2), **result}
        if name == "arm":
            for jn, ja in a["joints"].items():
                jb = b["joints"].get(jn)
                if jb is None or ja["type"] == "free":
                    continue
                lim = lambda j: "none" if not j["lower"] else f"{j['lower'][0]:.4f} .. {j['upper'][0]:.4f}"  # noqa: E731
                mim = lambda j: "-" if not j["mimic"] else f"{j['mimic'][0]}: {j['mimic'][1]:.3f} + {j['mimic'][2]:.3f} q"  # noqa: E731
                same = (ja["type"], lim(ja), mim(ja)) == (jb["type"], lim(jb), mim(jb))
                table_rows.append({"joint": jn, "type (URDF import)": ja["type"], "type (USD import)": jb["type"],
                                   "limits (URDF import)": lim(ja), "limits (USD import)": lim(jb),
                                   "mimic (USD import)": mim(jb), "same": "yes" if same else "no"})
    return out, table_rows


def audit_part(m, h, rng, solution) -> dict:
    urdf_text = h.arm_urdf()
    with tempfile.TemporaryDirectory() as tmp:
        urdf = pathlib.Path(tmp) / "arm.urdf"
        urdf.write_text(urdf_text)
        robot = h.parse_urdf(urdf)
        ma = h.newton_model(urdf, urdf=True, floating=False)
        ta = h.model_table(ma)
        qs = [h.random_q(ta, rng) for _ in range(20)]
        poses_a = [h.newton_fk(ma, q) for q in qs]

        def frames_identity(j):
            return dict(solution.usd_joint(j), local_rot1=np.array([1.0, 0, 0, 0]))

        def radians(j):
            s = solution.usd_joint(j)
            if s["type"] == "revolute" and s["lower"] is not None:
                s = dict(s, lower=math.radians(s["lower"]), upper=math.radians(s["upper"]))
            return s

        def no_tilt(inertial):
            return solution.mass_spec(dict(inertial, rpy=np.zeros(3)))

        cases = {"correct": {}, "localRot1 = 1": dict(joint_fn=frames_identity), "limits in radians":
                 dict(joint_fn=radians), "inertia without rpy": dict(mass_fn=no_tilt), "floating base":
                 dict(floating=True), "root on the link": dict(root_on="link")}
        out = {}
        for name, kw in cases.items():
            stage = h.convert(robot, None, kw.get("joint_fn", m.usd_joint), kw.get("mass_fn", m.mass_spec),
                              floating=kw.get("floating", False), root_on=kw.get("root_on", "robot"))
            mb = h.newton_model(stage, urdf=False)
            rows = m.audit(ta, h.model_table(mb), poses_a, [h.newton_fk(mb, q) for q in qs])
            out[name] = [{"check": r["check"], "ok": r["ok"], "worst": (None if not math.isfinite(r["worst"])
                                                                        else float(r["worst"]))} for r in rows]
    return out


def pitfall_part(h, tmp: pathlib.Path) -> dict:
    text = h.arm_urdf().replace('</link>\n  <joint name="mount_joint"', '<joint name="mount_joint"', 1)
    text = text.replace('</joint>\n  <joint name="yaw"', '</joint></link>\n  <joint name="yaw"', 1)
    path = tmp / "nested.urdf"
    path.write_text(text)
    robot = h.parse_urdf(path)
    table = h.model_table(h.newton_model(path, urdf=True, floating=False))
    lime = h.parse_urdf(h.LIME_URDF)
    kinds = [j["type"] for j in lime["joints"]]
    return {"nested_joint": {"joints_parsed": len(robot["joints"]), "root_links": robot["roots"],
                             "newton_joints": sorted(table["joints"]), "newton_dof": table["dof"]},
            "lime_fixed_joints": kinds.count("fixed")}


def main() -> None:
    args = course.run_parser(__doc__).parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    solution = course.load(HERE, "solution")
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE, quick=args.quick, target=target)
    rng = np.random.default_rng(course.seed("lesson05 run.py"))
    t0 = time.perf_counter()
    frames, frame_plot = frames_part(m, h)
    with tempfile.TemporaryDirectory() as tmp:
        conversions, table_rows = conversions_part(m, h, rng, pathlib.Path(tmp), args.quick)
        pitfalls = pitfall_part(h, pathlib.Path(tmp))
    audits = audit_part(m, h, rng, solution)
    results = {"frames": frames, "conversions": conversions, "audit": audits, "pitfalls": pitfalls,
               "run_seconds": round(time.perf_counter() - t0, 1)}
    sources = {
        "frames": "local_frames and frame_gap on the SimpleRobot of SIM building/01; pxr's physics parser "
                  "(localPose0Position); Newton add_usd and eval_fk; tests test_ex1_*",
        "conversions": "helpers.convert with usd_joint and mass_spec; Newton add_urdf against add_usd of the file; "
                       "body poses at random joint values; tests test_ex2_newton_reads_our_usd_like_the_urdf and "
                       "test_ex2_the_lime_robot",
        "audit": "audit() of the arm of helpers.arm_urdf against conversions with one fault each; tests test_ex3_*",
        "pitfalls": "a URDF with one joint inside a link; tests test_ex2_source_pitfall_a_joint_inside_a_link_is_no_joint"
                    " and test_ex3_source_pitfall_both_places_of_the_articulation_root_work",
        "run_seconds": "wall time of this run.py",
    }
    versions = course.versions("newton", "warp-lang", "usd-core", "numpy", "scipy", "trimesh")
    path = course.write_results(HERE, results, sources, target=target, quick=args.quick, device="cpu",
                                versions=versions)
    h.plot_frames(frame_plot, out / "lesson05_frames.png")
    h.plot_joint_table(table_rows, out / "lesson05_joints.png",
                       "Ex 2: the joints of our arm, as Newton reads the URDF and our USD")
    h.plot_audit({k: v for k, v in audits.items()}, out / "lesson05_audit.png")
    print(f"wrote {path.relative_to(course.REPO)} and 3 figures in {out.relative_to(course.REPO)}/")
    for k, v in frames.items():
        print(f"  frames {k}: {v}")
    for k, v in conversions.items():
        print(f"  {k}: {v}")
    for k, rows in audits.items():
        print(f"  audit {k}: failing {[r['check'] for r in rows if not r['ok']]}")
    print(f"  pitfalls: {pitfalls}")
    print(f"  run.py: {results['run_seconds']} s")


if __name__ == "__main__":
    main()
