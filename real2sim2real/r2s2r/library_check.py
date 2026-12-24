"""Do published assets stay good after OUR conversion? Drop and grip tests of the 32 converted R2S2R products.

    python -m real2sim2real.r2s2r.library_check

The authors tested each product in their own fixture, with their own colliders and friction. plugins/objects_r2s2r.py makes new
convex parts (CoACD) and maps the friction to MuJoCo. So the published check does not cover our copy, and it runs again.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

from ..plugins.export import build_mjcf
from ..plugins.objects_r2s2r import library_root
from . import gates

RESULTS = Path(__file__).resolve().parents[1] / "results"


def scene_of(obj_dir: Path, out: Path) -> Path:
    """A scene.xml with this one product, written by the exporter that every scene of the testbed uses."""
    o = json.loads((obj_dir / "object.json").read_text())
    inst = {"objects": [{**o, "position": [0, 0, 0], "quaternion_wxyz": [1, 0, 0, 0]}]}
    xml, _ = build_mjcf(inst, {o["id"]: o["physics"]}, {o["id"]: {"sim_role": "Movable"}}, obj_dir, mesh_prefix=str(obj_dir.resolve()))
    path = out / f"{o['id']}.xml"
    path.write_text(xml)
    return path


def _job(d: str) -> dict:
    d = Path(d)
    o = json.loads((d / "object.json").read_text())
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as t:
        r = gates.qualify_object(scene_of(d, Path(t)), o["id"], required=True)
    return {"id": o["id"], "label": o["label"], "mass_kg": o["physics"]["mass_kg"], "parts": len(o["collision"]), **r}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--library", type=Path, default=library_root() / "library")
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--out", type=Path, default=RESULTS / "r2s2r_library.json")
    a = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    dirs = sorted(str(p.parent) for p in a.library.glob("*/object.json"))
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(_job, dirs, chunksize=1)
    a.out.write_text(json.dumps({"objects": len(rows), "passed": sum(r["status"] == "PASS" for r in rows), "rows": rows}, indent=1) + "\n")
    for r in rows:
        print(r["id"], f"{r['label'][:22]:22s}", f"{r['mass_kg']:.3f} kg", r["status"], "; ".join(r["failed"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
