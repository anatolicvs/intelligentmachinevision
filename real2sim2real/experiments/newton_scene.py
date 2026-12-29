"""How far the things of a MuJoCo scene move and turn in the physics library Newton while nothing touches them, for three solvers.

    python -m real2sim2real.experiments.newton_scene SCENE.xml OUT.json [SECONDS]     # in the environment of Isaac Lab 3.1

It writes OUT.json. tutorial_results.py copies its rows into results/newton_table.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import newton
import numpy as np
import warp as wp

# By default SolverMuJoCo gives a pair of shapes one touch point, with enable_multiccd up to four.
# On one point the things creep, on up to four they stay (results/newton_table.json).
SOLVERS = {"MuJoCo Warp, one touch point for each pair": lambda m: newton.solvers.SolverMuJoCo(m),
           "MuJoCo Warp, up to four": lambda m: newton.solvers.SolverMuJoCo(m, enable_multiccd=True), "XPBD": newton.solvers.SolverXPBD}


def rest(xml: Path, name: str, seconds: float = 5.0, dt: float = 0.002) -> dict:
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    own = name.startswith("MuJoCo")                                                      # finds its contacts itself
    if own:
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.add_mjcf(str(xml), enable_self_collisions=True)
    model = builder.finalize()
    solver = SOLVERS[name](model)
    now, then, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, now)
    before = now.body_q.numpy().copy()
    finder = None if own else newton.CollisionPipeline(model)
    contacts = None if own else finder.contacts()
    start = time.time()
    for _ in range(round(seconds / dt)):
        now.clear_forces()
        if not own:
            finder.collide(now, contacts)
        solver.step(now, then, control, contacts, dt)
        now, then = then, now
    after = now.body_q.numpy()
    if not np.isfinite(after).all():
        raise SystemExit(f"{name}: positions are not finite")
    mass = model.body_mass.numpy()
    turn = np.degrees(2 * np.arccos(np.clip(np.abs((before[:, 3:] * after[:, 3:]).sum(1)), 0, 1)))
    rows = [{"thing": str(label).split("/")[-1], "grams": round(1000 * float(m), 1), "moved_mm": round(1000 * float(np.linalg.norm(a[:3] - b[:3])), 3),
             "turned_deg": round(float(t), 2)} for label, m, a, b, t in zip(model.body_label, mass, after, before, turn) if m > 0]
    return {"solver": name, "seconds_of_computing": round(time.time() - start, 1), "things": rows}


if __name__ == "__main__":
    wp.config.quiet = True
    seconds, rows = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0, []
    for solver in SOLVERS:
        try:
            rows.append(rest(Path(sys.argv[1]), solver, seconds))
        except Exception as e:                                                           # one solver may not know a part of the file
            rows.append({"solver": solver, "failed": f"{type(e).__name__}: {str(e)[:300]}"})
    out = {"newton": newton.__version__, "seconds": seconds, "rows": rows}
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
