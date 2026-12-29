"""The full chain on a public photo scan without ARKit or LiDAR: photos to a settled MuJoCo scene,
with the result and the seconds of each stage.

    python -m real2sim2real.experiments.public_scan --root DIR

It writes results/public_scan_kitchen.json. Default scan: third_party/vggt/examples/kitchen/images, 25 photos of a toy
bulldozer on a table (the scene "kitchen" of Mip-NeRF 360, as VGGT ships it).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ..core import dispatch
from ..core.bundle import SceneBundle

REPO = Path(__file__).resolve().parents[2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--images", type=Path, default=REPO / "third_party/vggt/examples/kitchen/images")
    ap.add_argument("--labels", nargs="+", default=["wooden table", "yellow lego bulldozer"])
    ap.add_argument("--target", default="bulldozer")
    ap.add_argument("--recon-steps", type=int, default=7000)
    ap.add_argument("--out", type=Path, default=REPO / "real2sim2real/results/public_scan_kitchen.json")
    a = ap.parse_args(argv)
    b, source = SceneBundle(a.root), str(a.images.relative_to(REPO)) if a.images.is_relative_to(REPO) else a.images.name
    if not b.manifest_path.exists():
        b.create(meta={"source": source})
    chain = [("capture.images", {"path": str(a.images)}), ("poses.colmap", {}), ("metric.mono_depth", {}),
             ("recon.gsplat", {"steps": a.recon_steps, "depth_weight": 0.05}),
             ("segment.florence_sam2", {"labels": a.labels}), ("assets.hull", {}), ("physics.table", {}),
             ("curate.geometric", {"target": a.target}), ("export.mujoco_urdf", {})]
    res = {}
    for plugin, params in chain:
        t = time.time()
        res[plugin] = {"result": dispatch.run(b, plugin, params), "seconds": round(time.time() - t, 1)}
        print(plugin, json.dumps(res[plugin])[:300], flush=True)
    assets = json.loads((b.stage_dir("assets") / "assets_report.json").read_text())
    report = json.loads((b.stage_dir("export") / "sim_report.json").read_text())
    summary = {"scan": source, "stages": res, "assets": assets, "settle": report}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
