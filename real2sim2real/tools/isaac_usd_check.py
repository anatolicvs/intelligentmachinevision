"""Load the export.isaac_usd stage in Isaac Sim, render the held-out cameras, and let the objects settle.

Runs only inside the Isaac Sim 6.2 image (slurms/r2s_isaac_usd.sh starts it after ACCEPT_EULA=Y):

    /isaac-sim/python.sh real2sim2real/tools/isaac_usd_check.py --usd-dir SCENE/export/export.isaac_usd/simulation_isaac_usd \
        --out OUT --variant particle_field

Rendering uses the NuRec helpers that ship with Isaac Sim 6.2 (extension isaacsim.replicator.nurec_utils:
stage detection, render setup before the first Hydra sync, one render product on a camera prim, the LdrColor
annotator). The physics part plays the stage with PhysX for `--settle-seconds` and reports the shift and the
turn of each rigid body, with the thresholds of plugins/export.py.
Output: OUT/<variant>/<camera>.png and OUT/isaac_<variant>.json. The record holds no absolute path.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time

MAX_SHIFT_M, MAX_TURN_DEG = 0.005, 3.0   # plugins/export.py:24-25


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--usd-dir", required=True, type=pathlib.Path, help="the simulation_isaac_usd folder")
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--variant", default="particle_field", choices=["particle_field", "nurec", "none"])
    p.add_argument("--warmup", type=int, default=800, help="RTX accumulation ticks for each frame (nurec_config.yaml)")
    p.add_argument("--settle-seconds", type=float, default=5.0)
    p.add_argument("--dt", type=float, default=1.0 / 200.0, help="physics step in seconds")
    p.add_argument("--physics-device", default="cpu")
    p.add_argument("--drop-height", type=float, default=0.05, help="lift of the drop test after the settle; 0: off")
    p.add_argument("--skip-render", action="store_true")
    p.add_argument("--extra-splat", type=pathlib.Path, default=None, help="add this splat file at /World/SplatExtra")
    p.add_argument("--tag", default="", help="suffix of the output names, for example nvidia")
    p.add_argument("--rendermode", default=None, help="override rtx:rendermode of the stage, for example PathTracing")
    p.add_argument("--settle-frames", type=int, default=120, help="app updates after the stage opens, before rendering")
    p.add_argument("--skip-physics", action="store_true")
    return p.parse_args(argv)


def root_layer(usd_dir: pathlib.Path, variant: str, out: pathlib.Path, rendermode: str | None = None,
               extra_splat: pathlib.Path | None = None) -> pathlib.Path:
    """A small root layer: scene.usda as sublayer, the splat variant chosen, the render settings repeated."""
    from pxr import Sdf
    src = Sdf.Layer.FindOrOpen(str(usd_dir / "scene.usda"))
    layer = Sdf.Layer.CreateNew(str(out / f"root_{variant}.usda"))
    layer.subLayerPaths.append(str((usd_dir / "scene.usda").resolve()))
    data = dict(src.customLayerData)
    if rendermode:
        data["renderSettings"] = {**dict(data.get("renderSettings", {})), "rtx:rendermode": rendermode}
    layer.customLayerData = data
    layer.defaultPrim = "World"
    for key in ("upAxis", "metersPerUnit", "kilogramsPerUnit"):
        if src.pseudoRoot.HasInfo(key):
            layer.pseudoRoot.SetInfo(key, src.pseudoRoot.GetInfo(key))
    world = Sdf.CreatePrimInLayer(layer, "/World")
    world.specifier = Sdf.SpecifierOver
    splat = Sdf.CreatePrimInLayer(layer, "/World/Splat")
    splat.specifier = Sdf.SpecifierOver
    splat.variantSelections["splat"] = variant
    if extra_splat is not None:       # a splat file of another writer, for example the converter of Isaac Sim
        extra = Sdf.CreatePrimInLayer(layer, "/World/SplatExtra")
        extra.specifier = Sdf.SpecifierDef
        extra.referenceList.Prepend(Sdf.Reference(str(extra_splat.resolve())))
    layer.Save()
    return pathlib.Path(layer.realPath)


def tum_pose(T) -> list[float]:
    """[tx, ty, tz, qx, qy, qz, qw] of a 4 x 4 world-from-camera matrix (column-vector form)."""
    import numpy as np
    from pxr import Gf
    T = np.asarray(T, float)
    q = Gf.Matrix4d(*T.T.flatten().tolist()).ExtractRotationQuat()
    im = q.GetImaginary()
    return [float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), float(im[0]), float(im[1]), float(im[2]), float(q.GetReal())]


def render_cameras(app, stage, cams, out: pathlib.Path, warmup: int) -> list[dict]:
    from isaacsim.replicator.nurec_utils.render import CameraRenderer, RenderTargetFactory
    from isaacsim.replicator.nurec_utils.usd_utils import save_image
    rows = []
    for c in cams:
        t = time.perf_counter()
        target = RenderTargetFactory(False, resolution=(c["width"], c["height"])).create(
            stage, c["name"], camera_path=f"/World/Cameras/{c['name']}")
        cap = CameraRenderer.open(stage, c["name"], app, target, warmup_steps=warmup, force_identity_exposure=False)
        try:
            rgb = cap.render_at_pose(tum_pose(c["world_from_usd_camera"]))
        finally:
            cap.close()
        row = {"camera": c["name"], "frame": c["frame"], "seconds": time.perf_counter() - t}
        if rgb is None:
            row["error"] = "no frame"
        else:
            save_image(str(out / f"{c['name']}.png"), rgb)
            row.update(file=f"{c['name']}.png", shape=list(rgb.shape), mean=float(rgb.mean()))
        rows.append(row)
    return rows


def drop_test(app, stage, body: str, read, timeline, SimulationManager, height: float = 0.05,
              seconds: float = 1.0) -> dict:
    """Lift the body by `height` in the session layer, play `seconds`, and measure how far it falls.

    A body that rests in the settle test could also be a body that PhysX never moves; this test tells them apart.
    """
    from pxr import Gf, Usd, UsdGeom
    timeline.stop()
    app.update()
    prim = stage.GetPrimAtPath(body)
    op = next(o for o in UsdGeom.Xformable(prim).GetOrderedXformOps() if o.GetOpType() == UsdGeom.XformOp.TypeTranslate)
    start = op.Get()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        op.Set(Gf.Vec3d(start[0], start[1], start[2] + height))
    timeline.play()
    app.update()
    z0 = float(read(body)[0][2])
    t0 = float(SimulationManager.get_simulation_time())
    for _ in range(2000):
        app.update()
        if float(SimulationManager.get_simulation_time()) - t0 >= seconds:
            break
    z1 = float(read(body)[0][2])
    timeline.stop()
    app.update()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        op.Set(start)
    return {"body": body.rsplit("/", 1)[-1], "lift_m": height, "seconds": seconds, "z_start_m": z0, "z_end_m": z1,
            "fall_m": z0 - z1}


def settle(app, stage, bodies: list[str], seconds: float, dt: float, device: str, drop_height: float = 0.05) -> dict:
    import numpy as np
    import omni.timeline
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import Usd, UsdGeom

    def pose(path):
        M = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        q = M.ExtractRotationQuat()
        return np.array(M.ExtractTranslation()), np.array([q.GetReal(), *q.GetImaginary()])

    readers = {}
    try:
        from omni.physx import get_physx_interface
        physx = get_physx_interface()

        def read_physx(path):
            tr = physx.get_rigidbody_transformation(path)
            p, r = np.array(tr["position"], float), np.array(tr["rotation"], float)   # rotation: x, y, z, w
            return p, np.array([r[3], r[0], r[1], r[2]])
        readers["omni.physx"] = read_physx
    except Exception:
        pass
    readers["usd"] = pose
    SimulationManager.setup_simulation(dt=dt, device=device)
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_auto_update(True)       # the NuRec CameraRenderer turns it off (nurec_utils render.py, line 425)
    timeline.play()
    app.update()
    used, read = None, None
    for name, fn in readers.items():
        try:
            fn(bodies[0])
            used, read = name, fn
            break
        except Exception:
            continue
    start = {b: read(b) for b in bodies}
    updates = 0
    t0 = time.perf_counter()
    while updates < int(math.ceil(seconds / dt)) + 10:
        app.update()
        updates += 1
        if float(SimulationManager.get_simulation_time()) >= seconds:
            break
    end = {b: read(b) for b in bodies}
    sim_time = float(SimulationManager.get_simulation_time())
    timeline.pause()
    app.update()
    rows = []
    for b in bodies:
        shift = float(np.linalg.norm(end[b][0] - start[b][0]))
        turn = float(np.degrees(2 * np.arccos(min(1.0, abs(float(end[b][1] @ start[b][1]))))))
        rows.append({"body": b.rsplit("/", 1)[-1], "shift_m": shift, "turn_deg": turn,
                     "start_z_m": float(start[b][0][2]), "end_z_m": float(end[b][0][2]),
                     "stable": bool(shift < MAX_SHIFT_M and turn < MAX_TURN_DEG)})
    drop = drop_test(app, stage, bodies[0], read, timeline, SimulationManager, drop_height) if drop_height > 0 else None
    return {"seconds_requested": seconds, "sim_time_s": sim_time, "dt_s": float(SimulationManager.get_physics_dt()),
            "drop_test": drop,
            "updates": updates, "physics_steps": int(SimulationManager.get_num_physics_steps()), "reader": used,
            "engine": str(SimulationManager.get_active_physics_engine()), "device": device,
            "wall_s": time.perf_counter() - t0, "bodies": rows, "all_stable": all(r["stable"] for r in rows),
            "thresholds": {"shift_m": MAX_SHIFT_M, "turn_deg": MAX_TURN_DEG}}


def main(argv=None) -> int:
    args = parse_args(argv)
    name = args.variant + (f"_{args.tag}" if args.tag else "")
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((args.usd_dir.parent / "isaac_usd.json").read_text())
    record = {"variant": args.variant, "tag": args.tag, "job": os.environ.get("SLURM_JOB_ID", ""), "gpu": os.environ.get("CHECK_GPU", ""),
              "driver": os.environ.get("CHECK_DRIVER", ""), "image": os.environ.get("CHECK_IMAGE", ""),
              "warmup": args.warmup, "rendermode": args.rendermode, "settle_frames": args.settle_frames}
    t = time.perf_counter()
    extra = ["--enable", "isaacsim.replicator.nurec_utils", "--/renderer/multiGpu/enabled=false"]
    from isaacsim import SimulationApp
    app = SimulationApp(launch_config={"headless": True, "multi_gpu": False, "extra_args": extra})
    record["startup_s"] = time.perf_counter() - t
    status = 1
    try:
        import omni.usd
        from isaacsim.replicator.nurec_utils.rendering_setup import (classify_stage, enable_omni_rtx_spg,
                                                                     setup_for_rendering)
        record["versions"] = {"isaac_sim_file": pathlib.Path("/isaac-sim/VERSION").read_text().strip()
                              if pathlib.Path("/isaac-sim/VERSION").is_file() else "", "python": sys.version.split()[0]}
        app.update()
        enable_omni_rtx_spg(app)
        root = root_layer(args.usd_dir, args.variant, args.out, args.rendermode, args.extra_splat)
        ctx = omni.usd.get_context()
        if not ctx.open_stage(str(root)):
            raise RuntimeError(f"cannot open {root.name}")
        stage = ctx.get_stage()
        kinds = classify_stage(stage)
        record["stage_kinds"] = {"particle_field": kinds.particle_field, "nurec_volume": kinds.volume, "spg": kinds.spg}
        ok, nurec, spg, problems = setup_for_rendering(stage)
        record["render_setup"] = {"ok": ok, "nurec": nurec, "spg": spg, "problems": problems}
        for _ in range(args.settle_frames):     # let the splat reach the renderer before the first frame
            app.update()
        cams = json.loads((args.usd_dir / "cameras.json").read_text())["cameras"]
        if not args.skip_render:
            record["renders"] = render_cameras(app, stage, cams, out, args.warmup)
        if not args.skip_physics:
            bodies = [f"/World/Objects/{o['id']}" for o in info["objects"] if o["role"] == "Movable"]
            record["settle"] = settle(app, stage, bodies, args.settle_seconds, args.dt, args.physics_device,
                                      args.drop_height) if bodies \
                else {"bodies": [], "all_stable": True}
        status = 0
    except Exception as exc:  # the record names the failure
        import traceback
        record["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        record["traceback"] = traceback.format_exc()[-4000:]
    finally:
        record["total_s"] = time.perf_counter() - t
        (args.out / f"isaac_{name}.json").write_text(json.dumps(record, indent=1) + "\n")
        app.close()
    return status


if __name__ == "__main__":
    sys.exit(main())
