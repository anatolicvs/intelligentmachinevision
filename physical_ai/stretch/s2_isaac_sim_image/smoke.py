"""Headless smoke test of the official Isaac Sim image (stretch item S2, ours). It runs only inside the image:

    /isaac-sim/python.sh smoke.py --out DIR [--portable-root DIR]

slurms/physical_ai_isaacsim_smoke.sh starts it, and only after you accept the NVIDIA license (ACCEPT_EULA=Y).
Steps: start Isaac Sim without a window, build the scene of scene.py, drop the cube with PhysX, save one RGB image
of the resting cube, apply the rules of checks.py, write smoke.json. Exit status 0 only when every rule holds.
The record holds no absolute path and no host name.

API of Isaac Sim 6.2 (read in the Apache-2.0 source, tag v6.2.0): isaacsim.SimulationApp,
isaacsim.core.simulation_manager.SimulationManager, isaacsim.core.experimental.prims.RigidPrim,
omni.replicator.core (render product, rgb annotator, orchestrator.step).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Headless smoke test of the Isaac Sim image (stretch item S2).")
    p.add_argument("--out", required=True, help="output folder for smoke.json and smoke_rgb.png")
    p.add_argument("--portable-root", default=None, help="writable Kit folder for data, logs and caches")
    p.add_argument("--seconds", type=float, default=2.0, help="simulated time of the drop")
    p.add_argument("--dt", type=float, default=1.0 / 60.0, help="physics step in seconds")
    p.add_argument("--physics-device", default="cpu", help="cpu or cuda:0")
    p.add_argument("--renderer", default="RaytracedLighting", help="RTX mode of SimulationApp")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--captures", type=int, default=4, help="Replicator steps before the image is read")
    p.add_argument("--rt-subframes", type=int, default=8, help="render subframes for each Replicator step")
    p.add_argument("--max-updates", type=int, default=2000, help="stop the drop after this many app updates")
    return p.parse_args(argv)


def versions() -> dict:
    """Versions of Isaac Sim, Kit, Python and NumPy, as far as the image reports them."""
    out = {"python": sys.version.split()[0]}
    try:
        from isaacsim.core.version import get_version
        out["isaac_sim"] = [str(x) for x in get_version()]
    except Exception as exc:  # the record names the failure instead of a version
        out["isaac_sim"] = f"unknown ({type(exc).__name__})"
    version_file = pathlib.Path("/isaac-sim/VERSION")
    if version_file.is_file():
        out["isaac_sim_file"] = version_file.read_text().strip()
    try:
        import omni.kit.app
        out["kit"] = omni.kit.app.get_app().get_build_version()
    except Exception as exc:
        out["kit"] = f"unknown ({type(exc).__name__})"
    import numpy
    out["numpy"] = numpy.__version__
    return out


def pose_readers(path: str, stage):
    """Readers of the cube position, in order of preference: Isaac Sim core API, PhysX, USD."""
    import numpy as np

    def core():
        from isaacsim.core.experimental.prims import RigidPrim
        prim = RigidPrim(paths=path)

        def read():
            positions, _ = prim.get_world_poses()
            p = positions.numpy() if hasattr(positions, "numpy") else positions
            return [float(x) for x in np.asarray(p).reshape(-1)[:3]]
        return read

    def physx():
        from omni.physx import get_physx_interface
        interface = get_physx_interface()

        def read():
            p = interface.get_rigidbody_transformation(path)["position"]
            return [float(p[0]), float(p[1]), float(p[2])]
        return read

    def usd():
        from pxr import Usd, UsdGeom

        def read():
            m = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            t = m.ExtractTranslation()
            return [float(t[0]), float(t[1]), float(t[2])]
        return read

    return [("isaacsim.core.experimental.prims.RigidPrim", core), ("omni.physx", physx), ("usd", usd)]


def run(app, args, out: pathlib.Path, timing: dict) -> dict:
    """Scene, drop, image and checks. Returns the part of the record that depends on Isaac Sim."""
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from isaacsim.core.simulation_manager import SimulationManager

    from physical_ai.stretch.s2_isaac_sim_image import checks, scene

    spec = scene.Spec(width=args.width, height=args.height)
    record = {"spec": spec.as_dict(), "versions": versions()}

    t = time.perf_counter()
    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    paths = scene.build(stage, spec)
    rep.orchestrator.set_capture_on_play(False)
    app.update()
    SimulationManager.setup_simulation(dt=args.dt, device=args.physics_device)
    timing["scene_s"] = time.perf_counter() - t
    record["physics"] = {"engine": SimulationManager.get_active_physics_engine(),
                         "dt_s": SimulationManager.get_physics_dt(), "device": args.physics_device}

    # Drop: play the timeline and record (t, z) after each app update.
    t = time.perf_counter()
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    app.update()
    reader_name, read, failures = None, None, {}
    for name, factory in pose_readers(paths["cube"], stage):
        try:
            candidate = factory()
            candidate()
            reader_name, read = name, candidate
            break
        except Exception as exc:
            failures[name] = f"{type(exc).__name__}: {exc}"[:300]
    if read is None:
        raise RuntimeError(f"no pose reader works: {failures}")
    record["pose_reader"] = {"used": reader_name, "failed": failures}

    # Two clocks: the physics time of SimulationManager and the timeline time. The rules use the physics time;
    # if it does not advance, they use the timeline time, and the record says so.
    rows, updates = [], 0
    while updates < args.max_updates:
        app.update()
        updates += 1
        sim_t = float(SimulationManager.get_simulation_time())
        line_t = float(timeline.get_current_time())
        rows.append((sim_t, line_t, read()[2]))
        if max(sim_t, line_t) >= args.seconds:
            break
    final = read()
    timeline.pause()
    app.update()
    timing["drop_s"] = time.perf_counter() - t
    clock = "physics" if rows and rows[-1][0] > 0.0 else "timeline"
    samples = [(s if clock == "physics" else tl, z) for s, tl, z in rows]
    record["drop"] = {"updates": updates, "physics_steps": int(SimulationManager.get_num_physics_steps()),
                      "clock": clock, "sim_time_s": rows[-1][0] if rows else None,
                      "timeline_time_s": rows[-1][1] if rows else None, "final_position_m": final,
                      "samples_t_timeline_z": [[round(a, 6), round(b, 6), round(c, 6)] for a, b, c in rows]}

    # Image: one render product on the scene camera, the rgb annotator, a few Replicator steps.
    t = time.perf_counter()
    product = rep.create.render_product(paths["camera"], (spec.width, spec.height), name="smoke")
    rgb = rep.annotators.get("rgb")
    rgb.attach(product)
    for _ in range(args.captures):
        try:
            rep.orchestrator.step(rt_subframes=args.rt_subframes)
        except TypeError:  # an orchestrator without the rt_subframes keyword
            rep.orchestrator.step()
    data = rgb.get_data()
    data = np.asarray(data["data"] if isinstance(data, dict) else data)
    rep.orchestrator.wait_until_complete()
    timing["capture_s"] = time.perf_counter() - t
    if data.ndim != 3 or data.shape[0] != spec.height or data.shape[1] != spec.width or data.shape[2] < 3:
        raise RuntimeError(f"rgb annotator returned shape {data.shape}, expected ({spec.height}, {spec.width}, 4)")
    image = data[..., :3].astype(np.uint8)
    checks.write_png(out / "smoke_rgb.png", image)
    record["after_capture_position_m"] = read()

    # Rules.
    cam = scene.look_at(spec.camera_eye, spec.target)
    try:
        cube_px = scene.pixel(final, cam, spec)
    except ValueError:
        cube_px = (float("nan"), float("nan"))
    ground_px = scene.pixel(spec.ground_probe, cam, spec)
    result = checks.evaluate(samples, final[2], image, cube_px, ground_px, spec, record["physics"]["dt_s"])
    result["image"]["file"] = "smoke_rgb.png"
    record.update(result)
    rgb.detach()
    product.destroy()
    return record


def main() -> int:
    args = parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # SimulationApp hands every argument in sys.argv to Kit. Keep only the Kit arguments.
    sys.argv = [sys.argv[0]] + (["--portable-root", args.portable_root] if args.portable_root else [])
    record = {"kind": "isaac_sim_image_smoke", "passed": False,
              "meta": {"slurm_job": os.environ.get("SLURM_JOB_ID"), "gpu": os.environ.get("SMOKE_GPU"),
                       "driver": os.environ.get("SMOKE_DRIVER"), "image": os.environ.get("SMOKE_IMAGE"),
                       "date": time.strftime("%Y-%m-%d")},
              "settings": {k: v for k, v in vars(args).items() if k not in ("out", "portable_root")}}
    timing: dict = {}
    code, app = 1, None
    t0 = time.perf_counter()
    try:
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": True, "width": args.width, "height": args.height,
                             "renderer": args.renderer, "multi_gpu": False, "max_gpu_count": 1,
                             "enable_crashreporter": False})
        timing["app_start_s"] = time.perf_counter() - t0
        record.update(run(app, args, out, timing))
        code = 0 if record["passed"] else 1
    except Exception:
        record["error"] = traceback.format_exc(limit=12)
    record["timing"] = {k: round(v, 3) for k, v in timing.items()}
    (out / "smoke.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"[smoke] passed={record['passed']} checks={record.get('checks')} timing={record['timing']}", flush=True)
    if app is not None:
        app.close(exit_code=code)   # with fast shutdown, Kit ends the process here with this exit status
    return code


if __name__ == "__main__":
    sys.exit(main())
