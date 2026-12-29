"""One table of the qualification of several scenes.

    python -m real2sim2real.r2s2r.scenes_check SCENE [SCENE ...]

Reads the output of the stage qualify and writes results/r2s2r_scenes.json. Run the plugin qualify.r2s2r on each scene first.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from ..core.bundle import SceneBundle

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main(argv=None) -> int:
    rows = []
    for s in map(Path, argv or sys.argv[1:]):
        q = json.loads((SceneBundle(s).stage_dir("qualify") / "qualification.json").read_text())
        targets = [o for o in q["objects"] if o["grip_required"]]
        rows.append({"scene": s.name, "status": q["status"], "reasons": q["reasons"], "movable": len(q["objects"]),
                     "drop_passed": sum(all(d["passed"] for d in o["drops"]) for o in q["objects"]),
                     "targets": [{"id": o["body"], "grips_passed": o["grips_passed"], "grips": len(o["grips"])} for o in targets],
                     "max_sideways_mm": 1000 * max(b["sideways_m"] for b in q["settle"]["bodies"]),
                     "max_height_change_mm": 1000 * max(b["height_change_m"] for b in q["settle"]["bodies"]),
                     "scene_sha256": q["scene_sha256"]})
    (RESULTS / "r2s2r_scenes.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
