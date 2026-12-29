"""Lesson 07: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e newton python physical_ai/lesson07_sensors/run.py                     # our solution
  pixi run --frozen -e newton python physical_ai/lesson07_sensors/run.py --target exercise   # your exercise.py
  pixi run --frozen -e newton python physical_ai/lesson07_sensors/run.py --quick             # smaller images
  pixi run --frozen -e newton python physical_ai/lesson07_sensors/run.py --gpu               # the GPU part

Parts:
  1. Ex 1: the bootcamp camera (focal length 50, aperture 36) with two vertical apertures; Gf.Camera; Newton's rays.
  2. Ex 2: depth and shape index of the room, our caster against Newton (CPU) and MuJoCo; the disk of a sphere.
  3. Ex 3: a PhysX-style lidar and a camera-style lidar in the same room; ROS REP 117; a low lidar sees its wheels.
  --gpu: Newton renders 1 to 4096 copies of the room in one call on cuda:0. Output: figures/results_gpu.json.
"""

from __future__ import annotations

import math
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402
from physical_ai.common import plots  # noqa: E402

EPS32 = float(np.finfo(np.float32).eps)
LIDAR_ORIGIN = (0.6, 0.0, 0.5)


def K_of(m, cam) -> dict:
    return m.intrinsics(cam.focal_length, cam.horizontal_aperture, cam.vertical_aperture, cam.width, cam.height,
                        cam.h_offset, cam.v_offset)


def camera_part(m, h) -> dict:
    out = {}
    for name, va in (("square", 27.0), ("usd_default", h.USD_DEFAULT_APERTURE[1])):
        K = m.intrinsics(50.0, 36.0, va, 640, 480)
        gf_h, gf_v = h.gf_field_of_view(50.0, 36.0, va)
        out[name] = {"vertical_aperture": va, "fx": K["fx"], "fy": K["fy"], "fy_over_fx": K["fy"] / K["fx"],
                     "hfov_deg": K["hfov_deg"], "vfov_deg": K["vfov_deg"], "gf_hfov_deg": gf_h, "gf_vfov_deg": gf_v}
    cam = h.Camera(50.0, 36.0, 20.25, 64, 48, h_offset=1.2, v_offset=-0.8)
    ours = m.camera_rays(K_of(m, cam), cam.width, cam.height)
    theirs = h.newton_usd_rays(cam)
    theirs /= np.linalg.norm(theirs, axis=-1, keepdims=True)
    angle = np.arccos(np.clip(np.einsum("ijk,ijk->ij", ours, theirs), -1.0, 1.0))
    out["newton_usd_rays"] = {"width": cam.width, "height": cam.height, "max_angle_rad": float(angle.max())}
    return out


def edge_pixels(ids: np.ndarray) -> np.ndarray:
    e = np.zeros(ids.shape, bool)
    e[:-1] |= ids[:-1] != ids[1:]
    e[1:] |= ids[1:] != ids[:-1]
    e[:, :-1] |= ids[:, :-1] != ids[:, 1:]
    e[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    return e


def compare_newton(m, h, scene, cam, ours: dict, depth: np.ndarray, ids: np.ndarray) -> dict:
    differ = ours["ids"] != ids
    same = ~differ & (ours["ids"] >= 0)
    dirs = (m.camera_rays(K_of(m, cam), cam.width, cam.height).reshape(-1, 3) @ cam.rot.T)[same.ravel()]
    points = cam.pos + ours["depth"][same][:, None] * dirs
    cos_inc = np.abs(np.einsum("ij,ij->i", h.surface_normals(scene, points, ours["ids"][same]), dirs))
    rel = np.abs(depth[same] - ours["depth"][same]) / ours["depth"][same]
    return {"id_mismatch": int(differ.sum()), "id_mismatch_on_outlines": bool(np.all(edge_pixels(ours["ids"])[differ])),
            "max_abs_m": float(np.abs(depth[same] - ours["depth"][same]).max()), "max_rel": float(rel.max()),
            "max_rel_cos_over_eps32": float((rel * cos_inc).max() / EPS32), "min_cos_incidence": float(cos_inc.min())}


def depth_part(m, h, quick: bool) -> tuple[dict, dict]:
    scene = h.room_scene()
    w, hh = (96, 72) if quick else (160, 120)
    cam = h.room_camera(w, hh)
    start = time.perf_counter()
    ours = m.render(scene, cam)
    ours_s = time.perf_counter() - start
    newton = h.newton_render(scene, cam, "cpu", repeat=5)
    K = K_of(m, cam)
    dirs = m.camera_rays(K, cam.width, cam.height).reshape(-1, 3) @ cam.rot.T
    mj_dist, mj_ids = h.mujoco_cast(scene, cam.pos, dirs, "visual")
    same = (ours["ids"].ravel() == mj_ids) & (mj_ids >= 0)
    labels = [scene[k].label for k in np.unique(ours["ids"][ours["ids"] >= 0])]
    counts = {scene[k].label: int((ours["ids"] == k).sum()) for k in range(len(scene))}
    result = {
        "width": w, "height": hh, "pixels": w * hh, "hit_pixels": int((ours["ids"] >= 0).sum()),
        "labels_seen": labels, "pixels_per_label": counts,
        "mujoco": {"id_mismatch": int((ours["ids"].ravel() != mj_ids).sum()),
                   "max_abs_m": float(np.abs(ours["depth"].ravel()[same] - mj_dist[same]).max())},
        "newton_cpu": compare_newton(m, h, scene, cam, ours, newton["depth"][0], newton["ids"][0]),
        "seconds": {"ours_numpy": round(ours_s, 4), "newton_cpu_warm": round(newton["seconds"], 5)},
        "forward_over_depth_center": float(ours["forward"][hh // 2, w // 2] / ours["depth"][hh // 2, w // 2]),
    }
    # The disk of a sphere: count against the closed form f r / sqrt(z^2 - r^2)
    disk = h.Camera(50.0, 36.0, 27.0, 320, 240)
    f = K_of(m, disk)["fx"]
    rows = []
    for r, z in ((0.2, 3.0), (0.5, 4.0), (0.1, 1.0)):
        count = int((m.render([h.Shape("sphere", (0.0, 0.0, -z), (r,))], disk)["ids"] == 0).sum())
        R = f * r / math.sqrt(z * z - r * r)
        rows.append({"r_m": r, "z_m": z, "R_px": R, "count": count, "area_px": math.pi * R * R,
                     "low": math.pi * (R - math.sqrt(0.5)) ** 2, "high": math.pi * (R + math.sqrt(0.5)) ** 2})
    result["sphere_disk"] = rows
    return result, {"scene": scene, "cam": cam, "ours": ours, "newton": newton}


def aperture_images(m, h, quick: bool) -> dict:
    scene = h.room_scene()
    w, hh = (96, 72) if quick else (160, 120)
    base = h.room_camera(w, hh)
    out = {}
    for name, va in (("square", 36.0 * hh / w), ("usd_default", h.USD_DEFAULT_APERTURE[1])):
        cam = h.Camera(50.0, 36.0, va, w, hh, base.rot, base.pos)
        out[name] = m.render(scene, cam)["ids"]
    return out


def scan_part(m, h) -> tuple[dict, dict]:
    scene = h.room_scene()
    n = 720
    result, scans = {"n_beams": n, "origin": list(LIDAR_ORIGIN), "range_min_m": 0.05, "range_max_m": 30.0}, {}
    for surfaces in ("collision", "visual"):
        angles, ranges = m.scan(scene, LIDAR_ORIGIN, 0.0, n, 0.05, 30.0, surfaces)
        dirs = np.stack([np.cos(angles), np.sin(angles), np.zeros(n)], axis=1)
        _, ids = m.cast(np.asarray(LIDAR_ORIGIN), dirs, scene, surfaces)
        mj_dist, mj_ids = h.mujoco_cast(scene, LIDAR_ORIGIN, dirs, surfaces)
        hit = np.isfinite(ranges)
        result[surfaces] = {
            "labels_hit": sorted({scene[k].label for k in ids[ids >= 0]}),
            "beams_per_label": {scene[k].label: int((ids == k).sum()) for k in np.unique(ids[ids >= 0])},
            "finite": int(hit.sum()), "plus_inf": int((ranges == math.inf).sum()),
            "minus_inf": int((ranges == -math.inf).sum()),
            "mujoco_id_mismatch": int((ids != mj_ids).sum()),
            "mujoco_max_abs_m": float(np.abs(ranges[hit] - mj_dist[hit]).max()) if hit.any() else 0.0}
        scans[surfaces] = (angles, ranges)
    return result, scans


def self_hit_part(m, h) -> dict:
    """Beams that hit the own wheels against the lidar height. Inside the body plate every beam hits the plate."""
    r = 0.1
    body_low, body_high = 2 * r, 2 * r + 0.05
    heights = [round(x, 3) for x in np.arange(0.0, 0.301, 0.01) if not body_low <= x <= body_high]
    counts, closed = [], []
    for z in heights:
        origin, robot = h.robot_parts(z, r)
        _, ranges = m.scan(robot, origin, 0.0, 360, 0.05, 10.0)
        wheels = [tuple(s.pos[:2]) for s in robot if s.label == "robot_wheel"]
        counts.append(int(np.isfinite(ranges).sum()))
        closed.append(h.wheel_beams(z, 360, wheels, r))
    origin, robot = h.robot_parts(r, r)
    _, ranges = m.scan(robot, origin, 0.0, 360, 0.05, 10.0)
    _, near = m.scan(robot, origin, 0.0, 360, 0.2, 10.0)
    origin, robot = h.robot_parts(0.5 * (body_low + body_high), r)
    _, inside = m.scan(robot, origin, 0.0, 360, 0.05, 10.0)
    return {"wheel_radius_m": r, "wheel_top_m": body_low, "body_plate_m": [body_low, body_high], "n_beams": 360,
            "heights_m": heights, "beams_on_wheels": counts, "closed_form": closed,
            "equal_to_closed_form": counts == closed, "max_beams": max(counts),
            "at_wheel_center": {"height_m": r, "finite": int(np.isfinite(ranges).sum()),
                                "min_range_m": float(np.min(ranges[np.isfinite(ranges)])),
                                "minus_inf_with_range_min_0_2": int((near == -math.inf).sum())},
            "inside_body_plate": {"height_m": 0.5 * (body_low + body_high), "finite": int(np.isfinite(inside).sum()),
                                  "max_range_m": float(np.max(inside[np.isfinite(inside)]))}}


def plot_aperture(ids: dict, scene, path) -> None:
    import matplotlib.colors as mcolors
    fig, ax = plots.figure(8.6, 3.4, ncols=2)
    palette = ["#3078db", "#bd601c", "#168874", "#c05192", "#7d6cc4", "#e0b000", "#606060"]
    cmap = mcolors.ListedColormap(["#ffffff"] + palette[:len(scene)])
    titles = {"square": "vertical aperture 27: square pixels",
              "usd_default": "vertical aperture 15.2908 (USD fallback)"}
    for a, (name, img) in zip(ax, ids.items()):
        a.imshow(img + 1, cmap=cmap, vmin=0, vmax=len(scene), interpolation="nearest")
        a.set_title(titles[name], fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("Focal length 50, horizontal aperture 36, the same 160 x 120 image", fontsize=9)
    plots.save(fig, path)


def plot_self_hits(sh: dict, path) -> None:
    fig, ax = plots.figure(6.0, 3.4)
    low, high = sh["body_plate_m"]
    heights = np.asarray(sh["heights_m"])
    closed = np.asarray(sh["closed_form"])
    for part in (heights < low, heights > high):
        ax.plot(heights[part], closed[part], "-", color=plots.COLORS["model"],
                label="closed form" if part[0] else None)
    ax.plot(sh["heights_m"], sh["beams_on_wheels"], "o", color=plots.COLORS["data"], markersize=4,
            label="our scan, 360 beams")
    ax.axvspan(low, high, color="#dddddd", linewidth=0)
    ax.text(low + 0.002, max(sh["closed_form"]) * 0.55, "inside the\nbody plate:\nall 360 beams\nhit the plate",
            fontsize=7, color="#555555")
    ax.set_xlabel("lidar height above the floor [m]")
    ax.set_ylabel("beams that hit the own wheels")
    ax.legend(fontsize=8)
    plots.save(fig, path)


def gpu_part(m, h, quick: bool) -> dict:
    scene, cam = h.room_scene(), h.room_camera(160, 120)
    ours = m.render(scene, cam)
    rows = []
    for worlds in ((1, 64, 256) if quick else (1, 64, 1024, 4096)):
        out = h.newton_render(scene, cam, "cuda:0", worlds=worlds, repeat=5)
        same_all = bool(np.array_equal(out["depth"], np.broadcast_to(out["depth"][0], out["depth"].shape)))
        rows.append({"worlds": worlds, "seconds": out["seconds"],
                     "rays_per_second": worlds * cam.width * cam.height / out["seconds"],
                     "all_worlds_equal": same_all,
                     **{k: v for k, v in compare_newton(m, h, scene, cam, ours, out["depth"][0], out["ids"][0]).items()
                        if k in ("id_mismatch", "id_mismatch_on_outlines", "max_rel_cos_over_eps32")}})
    cpu = h.newton_render(scene, cam, "cpu", repeat=5)
    return {"width": cam.width, "height": cam.height, "rows": rows,
            "newton_cpu_one_world_seconds": cpu["seconds"]}


def main() -> None:
    args = course.run_parser(__doc__, gpu=True).parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE, quick=args.quick, target=target)
    versions = course.versions("numpy", "newton", "warp-lang", "mujoco", "usd-core")

    if args.gpu:
        devices = course.cuda_devices()
        results = {"devices": [{"name": d["name"], "cc": "%d.%d" % d["cc"]} for d in devices],
                   "many_worlds": gpu_part(m, h, args.quick)}
        sources = {"many_worlds": "helpers.newton_render on cuda:0 with Newton replicate(); seconds: the fifth of 5 "
                                  "renders (warm); test test_gpu_many_worlds_give_the_cpu_image"}
        path = course.write_results(HERE, results, sources, target=target, quick=args.quick, gpu=True,
                                    device="cuda:0", versions=versions)
        print(f"wrote {path.relative_to(course.REPO)}")
        for r in results["many_worlds"]["rows"]:
            print(f"  {r['worlds']:5d} worlds: {r['seconds'] * 1e3:8.2f} ms, {r['rays_per_second']:.3e} rays/s, "
                  f"mismatch {r['id_mismatch']}, rel*cos/eps {r['max_rel_cos_over_eps32']:.1f}")
        return

    camera = camera_part(m, h)
    depth, keep = depth_part(m, h, args.quick)
    scan, scans = scan_part(m, h)
    self_hits = self_hit_part(m, h)
    results = {"camera": camera, "depth": depth, "scan": scan, "self_hits": self_hits}
    sources = {
        "camera": "intrinsics() for the bootcamp camera at 640 x 480; Gf.Camera.GetFieldOfView; Newton "
                  "compute_camera_rays_pinhole_usd on a USD camera prim; tests test_ex1_field_of_view_equals_gf_camera, "
                  "test_ex1_rays_equal_newton_rays_of_a_usd_camera, test_ex1_two_numbers_do_not_fix_the_vertical_view",
        "depth": "render() of helpers.room_scene() against Newton SensorCamera (cpu, float32) and MuJoCo mj_multiRay; "
                 "tests test_ex2_newton_camera_agrees and test_ex2_equals_mujoco_on_random_scenes",
        "depth.sphere_disk": "closed form R = f r / sqrt(z^2 - r^2); test test_ex2_a_sphere_covers_its_disk",
        "scan": "scan() of the room from (0.6, 0, 0.5), 720 beams, against MuJoCo geom groups; test "
                "test_ex3_physics_lidar_and_camera_lidar_see_other_surfaces",
        "self_hits": "scan() of helpers.robot_parts() against helpers.wheel_beams (closed form); test "
                     "test_ex3_a_low_lidar_sees_its_own_wheels",
    }
    path = course.write_results(HERE, results, sources, target=target, quick=args.quick, device="cpu",
                                versions=versions)
    plot_aperture(aperture_images(m, h, args.quick), h.room_scene(), out / "lesson07_aperture.png")
    h.plot_images(keep["ours"]["depth"], keep["ours"]["ids"], keep["scene"], out / "lesson07_depth.png",
                  "Our ray caster: the room seen by the bootcamp camera (focal length 50, aperture 36)")
    h.plot_scan_top(keep["scene"], LIDAR_ORIGIN, scans, out / "lesson07_scan.png",
                    title="One scan position, two sensor models. Short grey lines: beams without a return (+inf)")
    plot_self_hits(self_hits, out / "lesson07_self_hits.png")

    print(f"wrote {path.relative_to(course.REPO)} and 4 figures in {out.relative_to(course.REPO)}/")
    for k, v in camera.items():
        print(f"  camera {k}: {v}")
    print(f"  depth: labels {depth['labels_seen']}, mujoco {depth['mujoco']}, newton {depth['newton_cpu']}")
    print(f"  seconds {depth['seconds']}")
    for row in depth["sphere_disk"]:
        print(f"  sphere disk {row}")
    for s in ("collision", "visual"):
        print(f"  scan {s}: {scan[s]}")
    print(f"  self hits: max {self_hits['max_beams']}, at wheel center {self_hits['at_wheel_center']}, "
          f"inside the plate {self_hits['inside_body_plate']}, equal to closed form: "
          f"{self_hits['equal_to_closed_form']}")


if __name__ == "__main__":
    main()
