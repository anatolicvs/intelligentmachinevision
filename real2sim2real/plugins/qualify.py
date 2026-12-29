"""Stage "qualify": may a robot use this scene? Drop and grip tests of every movable object, and a stricter settle test.

Output qualify/qualify.r2s2r/qualification.json with status PASS or REWORK and the SHA-256 of the tested scene file.
require_pass() refuses a scene without a PASS, or a scene file that changed after the test.
The checks are in real2sim2real/r2s2r/gates.py. The thresholds are constants there on purpose: a parameter would invite
someone to relax a gate until a scene passes.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path

from ..core.bundle import SceneBundle
from ..r2s2r import gates
from .export import settle

SCHEMA = "imv.qualification.v1"
# Upstream (src/r2s2r/real2sim/qc/audit.py) allows 0.5 mm sideways and 0.5 mm in height. objects_r2s2r.add_distractors puts each
# product 0.5 mm above its support, so a sound product falls by a little more than that. Hence 0.5 + 0.5 mm in height.
SETTLE_S, SETTLE_SIDEWAYS_M, PLACEMENT_GAP_M = 4.0, 0.0005, 0.0005
SETTLE_HEIGHT_M, SETTLE_PENETRATION_M, SETTLE_TURN_DEG = 0.0005 + PLACEMENT_GAP_M, 0.002, 1.0


class NotQualified(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _job(args) -> dict:
    return gates.qualify_object(*args)


def scene_file(scene: Path) -> Path:
    return SceneBundle(scene).stage_dir("export") / "simulation_mujoco" / "scene.xml"


def qualify(scene: Path, out: Path, params: dict) -> dict:
    xml = scene_file(scene)
    roles = json.loads((xml.parents[1] / "sim_curation.json").read_text())["objects"]
    movable = [o for o in roles if o["sim_role"] == "Movable"]
    targets = {o["id"] for o in movable if o.get("task_role") == "target"}
    jobs = [(xml, o["id"], o["id"] in targets) for o in movable]
    workers = min(int(params.get("workers") or os.cpu_count() or 1), max(1, len(jobs)))
    if workers > 1:
        with mp.get_context("spawn").Pool(workers) as pool:
            rows = pool.map(_job, jobs, chunksize=1)
    else:
        rows = [_job(j) for j in jobs]
    rest = settle(xml, SETTLE_S)
    unstable = [b["body"] for b in rest["bodies"] if b["sideways_m"] > SETTLE_SIDEWAYS_M
                or b["height_change_m"] > SETTLE_HEIGHT_M or b["turn_deg"] > SETTLE_TURN_DEG
                or b["start_penetration_m"] > SETTLE_PENETRATION_M]
    reasons = [f"{r['body']} {f}" for r in rows for f in r["failed"]] + [f"{b} settle" for b in unstable]
    if not targets:
        reasons.append("no target object: the grip test has nothing to prove")
    status = "REWORK" if reasons else "PASS"
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "qualification.json").write_text(json.dumps({
        "schema": SCHEMA, "status": status, "reasons": reasons, "scene_sha256": _sha256(xml), "limits": gates.LIMITS,
        "settle": {"seconds": SETTLE_S, "max_sideways_m": SETTLE_SIDEWAYS_M, "max_height_change_m": SETTLE_HEIGHT_M,
                   "max_turn_deg": SETTLE_TURN_DEG, "unstable": unstable, "bodies": rest["bodies"]},
        "objects": rows}, indent=1) + "\n")
    return {"status": status, "reasons": reasons, "objects": len(rows), "passed": sum(r["status"] == "PASS" for r in rows)}


def require_pass(scene: Path) -> dict:
    """The qualification of the scene, or NotQualified."""
    try:
        q = json.loads((SceneBundle(scene).stage_dir("qualify") / "qualification.json").read_text())
    except (LookupError, FileNotFoundError):
        raise NotQualified(f"{scene}: run the plugin qualify.r2s2r first") from None
    if q["scene_sha256"] != _sha256(scene_file(scene)):
        raise NotQualified(f"{scene}: scene.xml changed after the qualification")
    if q["status"] != "PASS":
        raise NotQualified(f"{scene}: {q['status']}: {'; '.join(q['reasons'])}")
    return q
