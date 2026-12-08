"""Lesson 15: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pai python physical_ai/lesson15_catheter_twin/run.py                     # our solution
  pixi run --frozen -e pai python physical_ai/lesson15_catheter_twin/run.py --target exercise   # your exercise.py
  pixi run --frozen -e pai python physical_ai/lesson15_catheter_twin/run.py --quick             # fewer voxel sizes
  pixi run --frozen -e pai python physical_ai/lesson15_catheter_twin/run.py --gpu               # the GPU part

Parts:
  1. Ex 1: the groups of the phantom labels; the affine of a normal and of a mirrored volume.
  2. Ex 2: closed meshes of four groups; the body label alone; the volume error against the voxel size.
  3. Ex 3: the USD stage in $IMV_DATA/physical_ai/lesson15/; pxr reads it back; Newton drops a sphere on it; the
     same stage in millimetres.
  4. Ex 4 (extension): an X-ray image (DRR) of the phantom; our walk against a Warp kernel; the magnification.
  --gpu: the Warp kernel on cuda:0 against the CPU, for detectors of 256 and 1024 pixels a side. Output:
         figures/results_gpu.json.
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

EPS32 = float(np.finfo(np.float32).eps)
PARTS = ("Body", "Spine", "Kidney", "Veins")


def group_part(m, h, ph) -> tuple[dict, dict]:
    g = m.group_labels(ph["labels"], h.GROUPS)
    affines = {}
    for name, mirror in (("normal", False), ("mirrored", True)):
        p = h.phantom(mirror=mirror)
        A = m.affine(p["spacing"], p["origin"], p["direction"])
        affines[name] = {"determinant": float(np.linalg.det(A[:3, :3])), "voxel_mm3": float(abs(np.linalg.det(A[:3, :3]))),
                         "center_mm": (A @ np.r_[(np.asarray(p["labels"].shape) - 1) / 2.0, 1.0])[:3].tolist()}
    values = [v for members in h.GROUPS.values() for v in members]
    result = {"shape": list(ph["labels"].shape), "spacing_mm": ph["spacing"].tolist(),
              "counts": {k: v for k, v in g["counts"].items() if v},
              "groups_present": [k for k, v in g["counts"].items() if v],
              "groups_absent": sum(1 for v in g["counts"].values() if not v),
              "unexpected": g["unexpected"], "stray_voxels": int((ph["labels"] == h.STRAY_LABEL).sum()),
              "missing_in_present_groups": {k: len(g["missing"][k]) for k, v in g["counts"].items() if v},
              "table": {"groups": len(h.GROUPS), "label_values": len(values), "page_says": h.PAGE_LABEL_COUNT},
              "affine": affines}
    return result, g


def mesh_part(m, h, ph, g, quick: bool) -> tuple[dict, dict]:
    import trimesh
    A = m.affine(ph["spacing"], ph["origin"], ph["direction"])
    masks = {"Body": ph["labels"] != 0}
    for name in PARTS[1:]:
        masks[name] = g["map"] == 1 + g["names"].index(name)
    masks["Body label 200 alone"] = ph["labels"] == 200
    voxel_m3 = float(np.prod(ph["spacing"])) * 1e-9
    rows, parts = {}, {}
    for name, mask in masks.items():
        start = time.perf_counter()
        v, f = m.mask_to_mesh(mask, A)
        seconds = time.perf_counter() - start
        topo = m.mesh_topology(f)
        tm = trimesh.Trimesh(v, f, process=False)
        rows[name] = {**topo, "components": len(tm.split(only_watertight=False)), "volume_m3": m.mesh_volume(v, f),
                      "voxel_volume_m3": float(mask.sum()) * voxel_m3, "trimesh_volume_m3": float(tm.volume),
                      "trimesh_watertight": bool(tm.is_watertight), "trimesh_euler": int(tm.euler_number),
                      "seconds": round(seconds, 4)}
        if name in PARTS:
            parts[name] = (v, f)
    kidney = ph["truth"]["kidneys"][0]["semi_axes"]
    rows["Kidney"]["analytic_volume_m3"] = 2 * 4.0 / 3.0 * math.pi * float(np.prod(kidney)) * 1e-9
    mirrored = h.phantom(mirror=True)
    vm, fm = m.mask_to_mesh(mirrored["labels"] != 0, m.affine(mirrored["spacing"], mirrored["origin"],
                                                              mirrored["direction"]))
    rows["Body"]["mirrored_volume_m3"] = m.mesh_volume(vm, fm)
    from skimage import measure                                  # the mesher alone, before the orientation step
    raw_v, raw_f, _, _ = measure.marching_cubes(np.pad(masks["Body"], 1).astype(np.float32), 0.5)
    A_mirror = m.affine(mirrored["spacing"], mirrored["origin"], mirrored["direction"])
    rows["Body"]["raw_volume_sign"] = {
        "index_space": int(np.sign(m.mesh_volume(raw_v, raw_f))),
        "after_mirrored_affine": int(np.sign(m.mesh_volume(raw_v @ A_mirror[:3, :3].T, raw_f)))}
    convergence = []
    exact = 4.0 / 3.0 * math.pi * 5.0 * 4.0 * 10.0 * 1e-9
    for spacing in ((2.0, 1.0, 0.5) if quick else (2.0, 1.0, 0.5, 0.25)):
        mask, Ae = h.ellipsoid_mask(spacing)
        v, f = m.mask_to_mesh(mask, Ae)
        convergence.append({"spacing_mm": spacing, "mesh_rel_err": (m.mesh_volume(v, f) - exact) / exact,
                            "voxel_rel_err": (float(mask.sum()) * spacing ** 3 * 1e-9 - exact) / exact,
                            "faces": len(f)})
    for a, b in zip(convergence, convergence[1:]):
        b["ratio_to_previous"] = abs(b["mesh_rel_err"]) / abs(a["mesh_rel_err"])
    return {"parts": rows, "ellipsoid_convergence": convergence}, parts


def usd_part(m, h, parts: dict, target: str, quick: bool) -> dict:
    folder = course.data_dir(15)
    folder.mkdir(parents=True, exist_ok=True)
    suffix = ("" if target == "solution" else f"_{target}") + ("_quick" if quick else "")
    path = folder / f"phantom{suffix}.usda"
    T = h.patient_to_table()
    m.write_usd(parts, path, T)
    st = h.read_stage(path)
    meshes = {k: {"labels": v["labels"], "collision": v["collision"], "points": int(len(v["points"])),
                  "world_z_m": [float(v["world_min"][2]), float(v["world_max"][2])],
                  "extent_equal_to_pxr": bool(np.allclose(v["extent"], v["computed_extent"], atol=1e-9))}
              for k, v in st["meshes"].items()}
    world = parts["Body"][0] @ T[:3, :3].T + T[:3, 3]
    top = float(world[np.abs(world[:, 0]) < 0.005, 2].max())
    start = time.perf_counter()
    drop = h.newton_drop(path, (0.0, 0.0, top + 0.01), radius=0.004)
    drop_s = time.perf_counter() - start
    # the same body in millimetres with metersPerUnit 0.001: valid USD, but Newton reads the numbers as metres
    from pxr import Usd, UsdGeom
    with tempfile.TemporaryDirectory() as tmp:
        mm = pathlib.Path(tmp) / "body_mm.usda"
        v, f = parts["Body"]
        m.write_usd({"Body": (v * 1e3, f)}, mm, np.eye(4))
        stage = Usd.Stage.Open(str(mm))
        UsdGeom.SetStageMetersPerUnit(stage, 0.001)
        stage.Save()
        metre = pathlib.Path(tmp) / "body_m.usda"
        m.write_usd({"Body": (v, f)}, metre, np.eye(4))
        n_mm = h.newton_drop(mm, (0.0, 0.0, 100.0), seconds=0.01)
        n_m = h.newton_drop(metre, (0.0, 0.0, 0.1), seconds=0.01)
    return {"path": str(path), "size_bytes": path.stat().st_size, "meters_per_unit": st["meters_per_unit"],
            "up_axis": st["up_axis"], "default_prim": st["default_prim"], "meshes": meshes,
            "table_top_m": h.TABLE_TOP_M,
            "newton_drop": {"radius_m": 0.004, "belly_top_m": top, "expected_rest_z_m": top + 0.004,
                            "rest_z_m": drop["rest_z"], "gap_m": drop["rest_z"] - (top + 0.004),
                            "shapes": drop["shapes"], "seconds": round(drop_s, 2)},
            "millimetre_stage": {"newton_warning": (n_mm["warnings"] or [""])[0],
                                 "max_vertex_mm_stage": n_mm["max_vertex"], "max_vertex_metre_stage": n_m["max_vertex"],
                                 "ratio": n_mm["max_vertex"] / n_m["max_vertex"]}}


def drr_part(m, h, ph) -> tuple[dict, dict]:
    A = m.affine(ph["spacing"], ph["origin"], ph["direction"])
    mu = m.hu_to_mu(ph["hu"])
    geo = h.detector()
    start = time.perf_counter()
    image = m.drr(mu, A, geo)
    ours_s = time.perf_counter() - start
    warp = h.drr_warp(mu, A, geo, "cpu", repeat=3)
    diff = float(np.max(np.abs(warp["image"] - image)))
    z = np.linspace(-38.0, 38.0, 60)
    center = h.vessel_centerline(z)
    overlay = np.array([h.project_point(geo, c) for c in center])
    wired = m.drr(m.hu_to_mu(h.with_wire(ph)), A, geo)
    tip = h.project_point(geo, h.vessel_centerline(10.0))
    plain = ph["hu"].copy()
    plain[np.isin(ph["labels"], (6, 7))] = h.HU["body"]              # the same volume, the vessel without contrast
    vessel_part = image - m.drr(m.hu_to_mu(plain), A, geo)
    wire_part = wired - image
    result = {"detector_px": geo["n"], "pixel_mm": geo["pixel_mm"], "sod_mm": geo["sod"], "sid_mm": geo["sid"],
              "magnification": geo["sid"] / geo["sod"], "mu_water_per_mm": h.MU_WATER,
              "max_line_integral": float(image.max()), "min_transmission": float(np.exp(-image.max())),
              "warp_cpu_max_abs_diff": diff, "warp_cpu_diff_over_eps32_max": diff / (EPS32 * float(image.max())),
              "seconds": {"ours_numpy": round(ours_s, 3), "warp_cpu_warm": round(warp["seconds"], 5)},
              "vessel": {"hu": h.HU["vessel"], "radius_mm": 3.5, "max_added_line_integral": float(vessel_part.max()),
                         "max_transmission_drop": float(1.0 - np.exp(-vessel_part.max()))},
              "wire": {"hu": 3000.0, "radius_mm": 1.0, "tip_z_mm": 10.0, "tip_px": tip.tolist(),
                       "max_added_line_integral": float(wire_part.max()),
                       "max_transmission_drop": float(1.0 - np.exp(-wire_part.max()))}}
    # a 3 mm ball at the isocenter and moved by (6, 0, -4) mm: the image moves by the magnification
    spacing, n = 0.5, 120
    ax = (np.arange(n) - (n - 1) / 2) * spacing
    x, y, zz = np.meshgrid(ax, ax, ax, indexing="ij")
    Ab = np.eye(4)
    Ab[:3, :3] *= spacing
    Ab[:3, 3] = ax[0]
    rows, cols = np.mgrid[0:geo["n"], 0:geo["n"]]
    centers = []
    for c in ((0.0, 0.0, 0.0), (6.0, 0.0, -4.0)):
        img = m.drr((((x - c[0]) ** 2 + (y - c[1]) ** 2 + (zz - c[2]) ** 2) <= 9.0).astype(float), Ab, geo)
        centers.append([float((img * cols).sum() / img.sum()), float((img * rows).sum() / img.sum())])
    result["moved_ball"] = {"centroid_px": centers, "shift_px": [centers[1][0] - centers[0][0],
                                                                 centers[1][1] - centers[0][1]],
                            "expected_shift_px": [6.0 * geo["sid"] / geo["sod"], 4.0 * geo["sid"] / geo["sod"]]}
    return result, {"image": image, "wired": wired, "geo": geo, "overlay": overlay, "tip": tip}


def gpu_part(m, h, ph, quick: bool) -> dict:
    A = m.affine(ph["spacing"], ph["origin"], ph["direction"])
    mu = m.hu_to_mu(ph["hu"])
    rows = []
    for n in ((256,) if quick else (256, 1024)):
        geo = h.detector(n=n, pixel_mm=96.0 / n)
        gpu = h.drr_warp(mu, A, geo, "cuda:0", repeat=5)
        cpu = h.drr_warp(mu, A, geo, "cpu", repeat=2)
        row = {"detector_px": n, "rays": n * n, "gpu_seconds": gpu["seconds"], "cpu_seconds": cpu["seconds"],
               "speedup": cpu["seconds"] / gpu["seconds"],
               "gpu_cpu_max_abs_diff": float(np.max(np.abs(gpu["image"] - cpu["image"]))),
               "max_line_integral": float(cpu["image"].max())}
        if n <= 256:
            ours = m.drr(mu, A, geo)
            row["gpu_ours_diff_over_eps32_max"] = float(np.max(np.abs(gpu["image"] - ours)) / (EPS32 * ours.max()))
        rows.append(row)
    return {"rows": rows}


def main() -> None:
    args = course.run_parser(__doc__, gpu=True).parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE, quick=args.quick, target=target)
    versions = course.versions("numpy", "scikit-image", "trimesh", "usd-core", "newton", "warp-lang")
    ph = h.phantom()

    if args.gpu:
        devices = course.cuda_devices()
        results = {"devices": [{"name": d["name"], "cc": "%d.%d" % d["cc"]} for d in devices],
                   "drr": gpu_part(m, h, ph, args.quick)}
        sources = {"drr": "helpers.drr_warp on cuda:0 against the same kernel on the CPU and against drr() (float64); "
                          "seconds: the fifth of 5 launches (warm); test test_gpu_drr_equals_the_cpu_image"}
        path = course.write_results(HERE, results, sources, target=target, quick=args.quick, gpu=True,
                                    device="cuda:0", versions=versions)
        print(f"wrote {path.relative_to(course.REPO)}")
        for r in results["drr"]["rows"]:
            print(f"  {r}")
        return

    groups, g = group_part(m, h, ph)
    meshes, parts = mesh_part(m, h, ph, g, args.quick)
    usd = usd_part(m, h, parts, target, args.quick)
    xray, keep = drr_part(m, h, ph)
    results = {"groups": groups, "meshes": meshes, "usd": usd, "drr": xray}
    sources = {
        "groups": "group_labels() and affine() on helpers.phantom(); tests test_ex1_group_counts_are_sums_of_member_labels, "
                  "test_ex1_reports_missing_and_unexpected_labels, test_ex1_affine_maps_voxel_centers",
        "groups.table": "helpers.GROUPS restates the label list of the page Converter Script Fixes; test "
                        "test_ex1_the_label_table_of_the_page",
        "meshes.parts": "mask_to_mesh(), mesh_topology(), mesh_volume() against trimesh; tests "
                        "test_ex2_meshes_are_closed_and_outward and test_ex2_a_mirrored_affine_keeps_the_volume",
        "meshes.ellipsoid_convergence": "helpers.ellipsoid_mask against 4/3 pi a b c; test "
                                        "test_ex2_volume_error_falls_with_the_voxel_size",
        "usd": "write_usd() read back by pxr (helpers.read_stage); Newton add_usd and an XPBD drop on the CPU "
               "(helpers.newton_drop); tests test_ex3_the_stage_reads_back_in_metres, "
               "test_ex3_newton_rests_a_sphere_on_the_body, test_ex3_a_millimetre_stage_misleads_newton",
        "drr": "drr() of hu_to_mu(phantom HU) against helpers.drr_warp (float32, cpu); the moved ball against the "
               "closed form SID/SOD; tests test_ext_warp_kernel_equals_the_exact_walk and "
               "test_ext_the_image_of_a_point_moves_by_the_magnification",
    }
    path = course.write_results(HERE, results, sources, target=target, quick=args.quick, device="cpu",
                                versions=versions)
    names = [n for n in g["names"] if g["counts"][n]]
    gmap = np.zeros(ph["labels"].shape, np.int16)
    for k, name in enumerate(names, start=1):
        gmap[g["map"] == 1 + g["names"].index(name)] = k
    gmap[ph["labels"] == h.STRAY_LABEL] = len(names) + 1
    h.plot_slices(ph, gmap, names + ["stray"], out / "lesson15_slices.png")
    h.plot_meshes(parts, out / "lesson15_mesh.png", h.patient_to_table())
    h.plot_convergence(meshes["ellipsoid_convergence"], out / "lesson15_volume.png")
    h.plot_drr({"the phantom": keep["image"], "with a guide wire in the vessel": keep["wired"]}, keep["geo"],
               out / "lesson15_drr.png", keep["overlay"], keep["tip"])

    print(f"wrote {path.relative_to(course.REPO)} and 4 figures in {out.relative_to(course.REPO)}/")
    print(f"  groups: {groups['counts']}, unexpected {groups['unexpected']}, table {groups['table']}")
    print(f"  affine: {groups['affine']}")
    for name, row in meshes["parts"].items():
        print(f"  mesh {name}: {row}")
    for row in meshes["ellipsoid_convergence"]:
        print(f"  ellipsoid {row}")
    print(f"  usd: {usd}")
    print(f"  drr: {xray}")


if __name__ == "__main__":
    main()
