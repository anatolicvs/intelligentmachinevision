"""Run the parts of the upstream Real2Worlds2Real release that need no GPU, no Blender and no simulator license.

Run from the repository root. The interpreter needs NumPy, SciPy, OpenCV, jsonschema and MuJoCo.
The part "released twins" also needs `usd-core`; without it the script skips that part and says so.

  python -m integrations.real2worlds2real.upstream_check

The script imports the upstream packages from the submodule `third_party/real2worlds2real` (MIT license).
It copies no upstream code. It writes `results/upstream.json`.

Parts:
  commands   the four upstream commands print their help; the schema commands print their contracts
  skills     the upstream skill registry: catalog, search, start-up layers
  estimator  the upstream slide estimator on the tracks of this lesson
  optimizer  the upstream parameter space and CMA-ES search with the MuJoCo twin of this lesson as the simulator
  cousins    the upstream structure contract of a cousin
  ledger     the upstream experience ledger: propose, check, promote, recall, and the detection of a stale entry
  twins      the five released USDZ scenes: bodies, mass, friction, and the stability rule of the paper in MuJoCo
"""

from __future__ import annotations

import os

# One math thread for each process: the matrices are small, and the worker processes share the cores.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import collections  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
COMMANDS = {"real2sim-harness": "real2sim_harness", "calibrated-scene-reconstruction": "calibrated_scene_reconstruction",
            "astra-station": "astra_station", "astra-e2e": "astra_e2e"}


def source_roots(upstream: Path):
    return [str(upstream / part / "src") for part in ("real2sim", "policy_development", "end_to_end")]


def run_command(upstream, module, *args, timeout=120):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(source_roots(upstream)), ASTRA_REPO=str(upstream))
    done = subprocess.run([sys.executable, "-m", module, *args], cwd=upstream, env=env, capture_output=True,
                          text=True, timeout=timeout)
    return done.returncode, done.stdout, done.stderr


# ------------------------------------------------------------------------------------------------ commands

def check_commands(upstream):
    out = {}
    for name, module in COMMANDS.items():
        code, text, _ = run_command(upstream, module, "--help")
        out[name + " --help"] = {"exit": code, "subcommands": text[text.find("{") + 1:text.find("}")].split(",")
                                 if "{" in text else []}
    code, text, _ = run_command(upstream, "calibrated_scene_reconstruction", "schemas")
    out["calibrated-scene-reconstruction schemas"] = {"exit": code, "contracts": len(json.loads(text)) if code == 0 else 0}
    code, text, _ = run_command(upstream, "astra_e2e", "schemas")
    out["astra-e2e schemas"] = {"exit": code, "contracts": sorted(json.loads(text)) if code == 0 else []}
    code, text, _ = run_command(upstream, "astra_e2e", "catalog")
    out["astra-e2e catalog"] = {"exit": code, "bytes": len(text)}
    code, text, _ = run_command(upstream, "real2sim_harness", "doctor")
    out["real2sim-harness doctor"] = {"exit": code, "report": json.loads(text) if text.strip().startswith("{") else text[-300:]}
    return out


# -------------------------------------------------------------------------------------------------- skills

def check_skills():
    from real2sim_harness.skills import SkillRegistry

    registry = SkillRegistry()
    catalog = registry.catalog()
    return {"skills": len(catalog), "names": sorted(s["name"] for s in catalog),
            "search 'friction from a video'": registry.search("friction from a video", limit=5)["results"],
            "startup layers for a twin": [row["layer"] + ": " + row["name"] for row in registry.startup("twin")["layers"]]}


# ----------------------------------------------------------------------------------- estimator and optimizer

def slide_cases(count, seed=7):
    from integrations.real2worlds2real import worlds

    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(count):
        friction, speed = float(rng.uniform(0.15, 0.60)), float(rng.uniform(0.8, 1.4))
        t, x = worlds.rollout_slide(worlds.slide_model(worlds.real_slide(friction)), speed, 1.5)
        cases.append((friction, speed, t, worlds.observe(x, 0.001, rng)))
    return cases


def check_estimator(cases):
    from calibrated_scene_reconstruction.physics.video.fit import fit_slide
    from calibrated_scene_reconstruction.physics.video.scene import G as upstream_g

    from integrations.real2worlds2real import calibration

    rows = []
    for friction, _, t, x in cases:
        fit = fit_slide(t, np.stack([x, np.zeros_like(x)], 1))          # the upstream function wants 2D positions
        rows.append({"friction": friction, "upstream": float(fit["p"][4] / upstream_g),
                     "ours": calibration.closed_form_slide(t, x)["friction"], "stopped": bool(fit["stopped"])})
    return {"function": "calibrated_scene_reconstruction.physics.video.fit.fit_slide", "rows": rows,
            "median_error_percent": {k: float(np.median([100 * abs(r[k] - r["friction"]) / r["friction"] for r in rows]))
                                     for k in ("upstream", "ours")},
            "largest_difference_upstream_ours": float(max(abs(r["upstream"] - r["ours"]) for r in rows))}


def check_optimizer(cases, generations=100):
    from calibrated_scene_reconstruction.physics.replay.optim import CMAES, minimize
    from calibrated_scene_reconstruction.physics.replay.params import Param, Space

    from integrations.real2worlds2real import calibration, worlds

    bank = [Param("support.kinetic_friction", *calibration.FRICTION_RANGE, calibration.FRICTION_PRIOR, log=True),
            Param("release.speed", 0.0, 3.0, 1.0)]
    space = Space(active=[p.name for p in bank], params=bank)
    rows = []
    for friction, _, t, x in cases:
        model = worlds.slide_model(worlds.SlideSpec(friction=calibration.FRICTION_PRIOR))
        rollouts = [0]

        def losses(points):
            values = space.to_values(points)
            out = []
            for mu, speed in values:
                calibration.set_and_verify_friction(model, float(mu))
                out.append(calibration._rms(worlds.rollout_slide(model, float(speed), float(t[-1]))[1], x - x[0]))
                rollouts[0] += 1
            return out

        best, loss, _ = minimize(losses, CMAES(space.default_unit(), seed=0), iters=generations)
        ours = calibration.twin_fit_slide(t, x)
        rows.append({"friction": friction, "upstream_cmaes": float(space.to_values(best)[0]), "upstream_loss_m": loss,
                     "upstream_rollouts": rollouts[0], "ours": ours.values["friction"], "ours_loss_m": ours.loss,
                     "ours_rollouts": ours.evaluations})
    return {"classes": "physics.replay.params.Param, Space; physics.replay.optim.CMAES, minimize", "rows": rows,
            "median_error_percent": {k: float(np.median([100 * abs(r[k] - r["friction"]) / r["friction"] for r in rows]))
                                     for k in ("upstream_cmaes", "ours")},
            "mean_rollouts": {"upstream_cmaes": float(np.mean([r["upstream_rollouts"] for r in rows])),
                              "ours": float(np.mean([r["ours_rollouts"] for r in rows]))}}


# ------------------------------------------------------------------------------------------------- cousins

def check_cousin_contract():
    from real2sim_harness.cousin_contract import validate_cousin

    parent = {"joints": [{"name": "door", "joint_type": "revolute", "parent_joint": None},
                         {"name": "drawer", "joint_type": "prismatic", "parent_joint": None}],
              "controlled_joints": ["door", "drawer"], "geometry_fingerprint": "parent"}
    wider = dict(parent, geometry_fingerprint="wider cabinet")
    sliding_door = dict(wider, joints=[dict(parent["joints"][0], joint_type="prismatic"), parent["joints"][1]])
    return {"function": "real2sim_harness.cousin_contract.validate_cousin",
            "new geometry, same joints": validate_cousin(parent, wider)["failures"],
            "same geometry": validate_cousin(parent, dict(parent))["failures"],
            "door joint changed to prismatic": validate_cousin(parent, sliding_door)["failures"]}


# -------------------------------------------------------------------------------------------------- ledger

SKILL_FILE = '''"""A reusable method: kinetic friction from a slide to rest (deceleration = friction * g)."""
import sys
import numpy as np

def friction_from_slide(t, x, g=9.81):
    moving = np.flatnonzero(np.abs(np.gradient(x, t)) > 0.02)
    a = -2 * np.polyfit(t[moving[0]:moving[-1] + 1], x[moving[0]:moving[-1] + 1], 2)[0]
    return a / g

if __name__ == "__main__":
    t = np.arange(0, 1.0, 0.02)
    x = np.where(t < 0.4, 1.2 * t - 1.5 * t**2, 0.24)
    sys.exit(0 if abs(friction_from_slide(t, x) - 3.0 / 9.81) < 0.02 else 1)
'''


def check_ledger(upstream):
    from calibrated_scene_reconstruction.agent import evolution

    work = Path(tempfile.mkdtemp(prefix="real2worlds2real_ledger_"))
    try:
        skill = work / "slide_friction.py"
        skill.write_text(SKILL_FILE)
        note = work / "baseline.txt"
        note.write_text("Before: the friction of a new object is the prior 0.5.\n")
        request = {
            "id": "slide-friction", "module": "physics", "context": {"motion": "slide", "simulator": "mujoco"},
            "change_kind": "procedure", "gap": "No method to get the friction from a slide video.",
            "hypothesis": "The deceleration of a free slide gives the kinetic friction.",
            "acceptance": ["The method finds a friction of 0.306 within 0.02 on a synthetic slide."],
            "baseline": [str(note)], "implementation": [str(skill)], "native_required": False,
            "checks": [{"id": "selftest", "kind": "regression", "argv": [sys.executable, str(skill)], "cwd": str(work),
                        "inputs": [str(skill)], "artifacts": [], "timeout_seconds": 120},
                       {"id": "import", "kind": "integration",
                        "argv": [sys.executable, "-c", "import slide_friction; print(slide_friction.__doc__)"],
                        "cwd": str(work), "inputs": [str(skill)], "artifacts": [], "timeout_seconds": 120}]}
        steps = {"propose": evolution.propose(work / "ledger", request)["status"]}
        run = work / "ledger" / "slide-friction"
        steps["checks"] = {c: evolution.check(run, c)["passed"] for c in ("selftest", "import")}
        review = {"summary": "Friction from the deceleration of a free slide.",
                  "applicability": "A rigid object that slides to rest on a level support in view.",
                  "limitations": "The mass and the static friction stay priors.", "negative_results": [],
                  "reuse_procedure": "Track the object, call friction_from_slide, verify in the simulator.",
                  "entrypoints": [str(skill)]}
        steps["promote"] = evolution.promote(run, review)["status"]
        steps["recall for a slide"] = [row["status"] for row in evolution.recall(work / "ledger", {"motion": "slide"})]
        steps["recall for a pendulum"] = [row["status"] for row in evolution.recall(work / "ledger", {"motion": "pendulum"})]
        skill.write_text(SKILL_FILE + "# edited after the adoption\n")
        steps["status after an edit of the file"] = evolution.status(run)["status"]
        return {"module": "calibrated_scene_reconstruction.agent.evolution", **steps}
    finally:
        shutil.rmtree(work, ignore_errors=True)


# --------------------------------------------------------------------------------------------------- twins

def _triangles(mesh):
    counts, indices = np.array(mesh.GetFaceVertexCountsAttr().Get()), np.array(mesh.GetFaceVertexIndicesAttr().Get())
    out, k = [], 0
    for count in counts:
        out += [(indices[k], indices[k + j], indices[k + j + 1]) for j in range(1, count - 1)]
        k += count
    return np.array(out)


def read_twin(path):
    """Bodies, masses, collision meshes in world coordinates and physics materials of one USDZ scene."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    bodies, materials, statics = [], [], []
    approximations, joints = collections.Counter(), 0
    for prim in stage.Traverse():
        schemas = prim.GetAppliedSchemas()
        if "Joint" in prim.GetTypeName():
            joints += 1
        if "PhysicsMaterialAPI" in schemas:
            api = UsdPhysics.MaterialAPI(prim)
            materials.append({"name": prim.GetName(), "static_friction": api.GetStaticFrictionAttr().Get(),
                              "dynamic_friction": api.GetDynamicFrictionAttr().Get(),
                              "restitution": api.GetRestitutionAttr().Get()})
        if "PhysicsCollisionAPI" in schemas:
            approximations[str(prim.GetAttribute("physics:approximation").Get())] += 1
        if "PhysicsRigidBodyAPI" in schemas:
            meshes = []
            for child in Usd.PrimRange(prim):
                if child.IsA(UsdGeom.Mesh) and "PhysicsCollisionAPI" in child.GetAppliedSchemas():
                    matrix = np.array(cache.GetLocalToWorldTransform(child))
                    points = np.array(UsdGeom.Mesh(child).GetPointsAttr().Get(), float) @ matrix[:3, :3] + matrix[3, :3]
                    meshes.append((points, _triangles(UsdGeom.Mesh(child))))
            bodies.append({"name": prim.GetParent().GetName() + "/" + prim.GetName() if prim.GetName() == "model"
                           else prim.GetName(), "mass": UsdPhysics.MassAPI(prim).GetMassAttr().Get(), "meshes": meshes})
        elif prim.GetTypeName() == "Cube" and "PhysicsCollisionAPI" in schemas:
            matrix = np.array(cache.GetLocalToWorldTransform(prim))
            size = prim.GetAttribute("size").Get()
            corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * size
            statics.append(corners @ matrix[:3, :3] + matrix[3, :3])
    return {"bodies": bodies, "materials": materials, "statics": statics, "joints": joints,
            "collision_approximations": dict(approximations)}


def implied_density(body):
    """Mass divided by the volume of the collision mesh. The upstream function checks that the mesh is closed."""
    from real2sim_harness.solid_mass_properties import from_mesh

    if len(body["meshes"]) != 1:
        return None
    points, triangles = body["meshes"][0]
    try:
        volume = from_mesh(points, triangles, density_kg_m3=1.0, source="volume check")["volume_m3"]
    except ValueError:
        return None
    return {"volume_cm3": 1e6 * volume, "density_kg_m3": body["mass"] / volume}


def settle_twin(twin, friction):
    """The stability rule of the paper in MuJoCo. Each collision mesh becomes its convex hull."""
    import mujoco

    from integrations.real2worlds2real import world_quality

    assets, bodies = [], []
    for i, body in enumerate(twin["bodies"]):
        geoms = []
        for j, (points, _) in enumerate(body["meshes"]):
            assets.append(f'<mesh name="m{i}_{j}" vertex="{" ".join(f"{v:.6f}" for v in points.ravel())}"/>')
            geoms.append(f'<geom type="mesh" mesh="m{i}_{j}" mass="{body["mass"] / len(body["meshes"])}"/>')
        bodies.append(f'<body name="{body["name"]}"><freejoint/>{"".join(geoms)}</body>')
    for corners in twin["statics"]:
        center, half = (corners.max(0) + corners.min(0)) / 2, (corners.max(0) - corners.min(0)) / 2
        bodies.append(f'<geom type="box" pos="{center[0]} {center[1]} {center[2]}" size="{half[0]} {half[1]} {half[2]}"/>')
    xml = (f'<mujoco><option integrator="implicitfast"/><default><geom friction="{friction} 0.005 0.0001"/></default>'
           f'<asset>{"".join(assets)}</asset><worldbody>{"".join(bodies)}</worldbody></mujoco>')
    return world_quality.settle_test(mujoco.MjModel.from_xml_string(xml))


def check_twins(upstream):
    try:
        import pxr  # noqa: F401
    except ImportError:
        return {"skipped": "usd-core is not installed in this environment"}
    from integrations.real2worlds2real import world_quality

    out = {}
    for path in sorted((upstream / "examples" / "assets").glob("*.usdz")):
        twin = read_twin(path)
        entry = {"megabytes": round(path.stat().st_size / 1e6, 2), "rigid_bodies": len(twin["bodies"]),
                 "joints": twin["joints"], "collision_approximations": twin["collision_approximations"],
                 "materials": twin["materials"],
                 "bodies": [{"name": b["name"], "mass_kg": b["mass"], "collision_meshes": len(b["meshes"]),
                             **(implied_density(b) or {})} for b in twin["bodies"]]}
        simple = twin["statics"] and all(len(b["meshes"]) == 1 for b in twin["bodies"])
        if simple:
            friction = max(m["dynamic_friction"] for m in twin["materials"])
            rows = settle_twin(twin, friction)
            entry["settle_test"] = {"rows": rows, "stability": world_quality.stability(rows),
                                    "rule": "300 steps at 240 Hz; a stable body moves less than 1 cm and turns less than 5 degrees"}
        out[path.name] = entry
    return out


# ---------------------------------------------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", type=Path, default=REPO / "third_party" / "real2worlds2real")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "upstream.json")
    parser.add_argument("--cases", type=int, default=10, help="slide worlds for the estimator and the optimizer")
    args = parser.parse_args(argv)
    upstream = args.upstream.resolve()
    if not (upstream / "real2sim" / "src").is_dir():
        parser.exit(2, f"No upstream checkout at {upstream}. Run: git submodule update --init third_party/real2worlds2real\n")
    sys.path[:0] = source_roots(upstream)
    start = time.time()
    commit = subprocess.run(["git", "-C", str(upstream), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cases = slide_cases(args.cases)
    result = {"upstream_commit": commit, "python": platform.python_version(),
              "commands": check_commands(upstream), "skills": check_skills(), "estimator": check_estimator(cases),
              "optimizer": check_optimizer(cases), "cousins": check_cousin_contract(), "ledger": check_ledger(upstream),
              "twins": check_twins(upstream)}
    result["seconds"] = time.time() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("skills", "twins", "estimator", "optimizer")}, indent=1))
    print("estimator", result["estimator"]["median_error_percent"])
    print("optimizer", result["optimizer"]["median_error_percent"], result["optimizer"]["mean_rollouts"])
    print("skills", result["skills"]["skills"])
    for name, twin in result["twins"].items():
        print(name, twin if isinstance(twin, str) else {k: twin.get(k) for k in ("rigid_bodies", "joints", "collision_approximations")},
              twin.get("settle_test", {}).get("stability") if isinstance(twin, dict) else "")
    print(f"{result['seconds']:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
