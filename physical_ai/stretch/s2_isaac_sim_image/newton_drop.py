"""Reference drop of the S2 scene in Newton (ours): the same USD stage, a second physics engine, on the CPU.

It shows that the UsdPhysics scene of scene.py works outside Isaac Sim, and it gives the reference curve for the
PhysX run of smoke.py. Environment `newton` (Newton, Warp, usd-core):

    pixi run --frozen -e newton python physical_ai/stretch/s2_isaac_sim_image/newton_drop.py

Output: results/newton_drop.json (no absolute path).
"""

from __future__ import annotations

import datetime
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from physical_ai.stretch.s2_isaac_sim_image import checks, scene  # noqa: E402


def simulate(spec: scene.Spec | None = None, seconds: float = 2.0, frame_dt: float = 1.0 / 60.0,
             substeps: int = 10, iterations: int = 10) -> dict:
    """Drop the cube with Newton's XPBD solver on the CPU. One (t, z) sample at the end of each frame."""
    import newton
    import warp as wp
    from pxr import Usd

    wp.config.quiet = True
    spec = spec or scene.Spec()
    stage = Usd.Stage.CreateInMemory()
    scene.build(stage, spec)
    builder = newton.ModelBuilder()
    builder.add_usd(stage)
    model = builder.finalize(device="cpu")
    solver = newton.solvers.SolverXPBD(model, iterations=iterations)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()
    dt = frame_dt / substeps
    samples = []
    start = time.perf_counter()
    for frame in range(1, int(round(seconds / frame_dt)) + 1):
        for _ in range(substeps):
            state_0.clear_forces()
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0
        samples.append((frame * frame_dt, float(state_0.body_q.numpy()[0][2])))
    return {"samples": samples, "final_position_m": [float(x) for x in state_0.body_q.numpy()[0][:3]],
            "step_dt_s": dt, "frame_dt_s": frame_dt, "substeps": substeps, "iterations": iterations,
            "bodies": int(model.body_count), "shapes": int(model.shape_count),
            "gravity": [float(x) for x in model.gravity.numpy().reshape(-1)[:3]],
            "wall_s": time.perf_counter() - start, "newton": newton.__version__, "warp": wp.__version__}


def discrete_free_fall_deviation(run: dict, spec: scene.Spec) -> dict:
    """Largest |z - z_n| before 0.8 x contact time, with z_n = z0 - g dt^2 n (n + 1) / 2 (semi-implicit Euler)."""
    dt, substeps = run["step_dt_s"], run["substeps"]
    t_end = checks.FREE_FALL_SHARE * scene.contact_time(spec)
    devs = [abs(z - (spec.start_height - spec.gravity * dt * dt * (k * substeps) * (k * substeps + 1) / 2))
            for k, (t, z) in enumerate(run["samples"], start=1) if t <= t_end]
    return {"n": len(devs), "max_dev_m": max(devs) if devs else None}


def main() -> None:
    spec = scene.Spec()
    run = simulate(spec)
    record = {
        "kind": "isaac_sim_image_newton_reference", "date": datetime.date.today().isoformat(),
        "engine": "newton", "solver": "SolverXPBD", "device": "cpu",
        "versions": {"newton": run["newton"], "warp": run["warp"]},
        "model": {k: run[k] for k in ("bodies", "shapes", "gravity")},
        "settings": {k: run[k] for k in ("frame_dt_s", "substeps", "step_dt_s", "iterations")},
        "free_fall": checks.free_fall(run["samples"], spec, run["step_dt_s"]),
        "discrete_free_fall": discrete_free_fall_deviation(run, spec),
        "rest": checks.rest(run["final_position_m"][2], spec),
        "final_position_m": run["final_position_m"],
        "wall_s": round(run["wall_s"], 3),
        "samples_t_z": [[round(t, 6), round(z, 6)] for t, z in run["samples"]],
    }
    out = HERE / "results" / "newton_drop.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {out.relative_to(HERE)}: free fall {record['free_fall']}, rest {record['rest']}")


if __name__ == "__main__":
    main()
