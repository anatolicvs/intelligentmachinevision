"""From a phone video to OpenArm in the filmed scene: one command for the whole chain.

    python -m real2sim2real.openarm.run --video my_room.mp4 --labels "wooden table" "red mug" --target mug
    python -m real2sim2real.openarm.run --photos my_photos/ --poses poses.vggt --labels "wooden table" "red mug" --target mug

Stages (each one is a plugin of real2sim2real/plugins.yaml; the dispatcher starts the right Python environment):
  capture.images       video frames, evenly sampled, or a folder of photos, into capture/images
  poses.colmap         camera poses from the frames (structure from motion)
                       (--poses poses.lingbot: a network finds the first path, for videos where COLMAP fails;
                       --poses poses.vggt: a network for 3 to 20 photos in any order, weights for research only)
  metric.mono_depth    metres and "up": Depth Anything 3 metric depth against the COLMAP points (GPU);
                       the floor is the lowest large plane (--no-floor: the table height sets it)
  recon.gsplat         Gaussian splat of the room (GPU)
  recon.splat_depth    one consistent depth map per frame, rendered from the splat (GPU)
  segment.florence_sam2  one mask per label (GPU)
  assets.hull_visible  one convex body per object, carved with the splat depth
  physics.table        mass and friction from the label words
  curate.geometric     table = support, small objects = movable, the --target label = target
  export.mujoco_urdf   scene.xml and a 5 s settle test
  robot.openarm        OpenArm 2.0 at the table, reach map, settle, camera views
  demos.openarm_pick   scripted picks under the no-shortcut guard

--truth-scene skips the video. It renders the synthetic tabletop with exact assets (CPU only, a few minutes).
The summary JSON goes to --out (default real2sim2real/results/openarm_<scene name>.json).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from ..core import dispatch
from ..core.bundle import SceneBundle

REPO = Path(__file__).resolve().parents[2]
VIDEO_CHAIN = ("capture.images", "poses.colmap", "metric.mono_depth", "recon.gsplat", "recon.splat_depth",
               "segment.florence_sam2", "assets.hull_visible", "physics.table", "curate.geometric", "export.mujoco_urdf")
NOT_SELECTED = ("recon.splat_depth",)  # the splat stays the selected recon output (as in experiments/mipnerf360_hold.py)
TRUTH_CHAIN = ("capture.synthetic", "poses.arkit", "metric.gravity_floor", "segment.truth", "assets.truth",
               "physics.truth", "curate.truth", "export.mujoco_urdf")
ROBOT_CHAIN = ("robot.openarm", "demos.openarm_pick")


FEW_PHOTOS = 24  # up to this number every photo trains the splat; above it every 8th photo is a test photo


def chain(video: Path | None, labels: list[str], target: str, max_frames: int, recon_steps: int,
          episodes: int, table_height: float = 0.75, floor: bool = True, poses: str = "poses.colmap") -> list[tuple[str, dict]]:
    if video is None:
        steps = [(p, {}) for p in TRUTH_CHAIN]
    else:
        params = {"capture.images": {"path": str(video), "max_frames": max_frames},
                  # A room video shows the floor: the lowest large plane is the floor, the table stands on it.
                  # Without the floor, the table plane is the support, and table_height puts the floor under it.
                  "metric.mono_depth": {"table_height_m": table_height, "floor_plane": "lowest" if floor else "auto"},
                  "assets.hull_visible": {"depth_from": "recon/recon.splat_depth", "min_inside": 0.5},
                  "recon.gsplat": {"steps": recon_steps, "depth_weight": 0.05},
                  "segment.florence_sam2": {"labels": labels},
                  "curate.geometric": {"target": target}}
        if video.is_dir() and sum(f.suffix.lower() in (".jpg", ".jpeg", ".png") for f in video.iterdir()) <= FEW_PHOTOS:
            params["recon.gsplat"]["test_every"] = 0
        steps = [(p, params.get(p, {})) for p in (poses if q == "poses.colmap" else q for q in VIDEO_CHAIN)]
    return steps + [("robot.openarm", {}), ("demos.openarm_pick", {"n_episodes": episodes})]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phone video to OpenArm in the filmed scene")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path, help="MP4 of a slow walk around the table")
    src.add_argument("--photos", type=Path, dest="video", help="folder of JPG or PNG photos of one size")
    src.add_argument("--truth-scene", action="store_true", help="synthetic tabletop with exact assets, CPU only")
    ap.add_argument("--labels", nargs="+", default=None, help="what to cut out: the table first, then the objects")
    ap.add_argument("--target", default=None, help="a word of the label of the object to pick")
    ap.add_argument("--scene", type=Path, default=None, help="scene folder (default $IMV_DATA/real2sim2real/scenes/<video name>)")
    ap.add_argument("--table-height", type=float, default=0.75,
                    help="your table height in metres; sets the scale when the video shows no floor")
    ap.add_argument("--no-floor", action="store_true", help="the video does not show the floor")
    ap.add_argument("--poses", default="poses.colmap", choices=["poses.colmap", "poses.lingbot", "poses.vggt"], help="where the camera poses come from")
    ap.add_argument("--max-frames", type=int, default=150)
    ap.add_argument("--recon-steps", type=int, default=7000)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--from-stage", default=None, help="skip the stages before this plugin (they ran already)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    truth = {}
    if a.video is not None:
        tj = a.video.with_suffix(".truth.json")
        truth = json.loads(tj.read_text()) if tj.exists() else {}
        labels = a.labels or truth.get("labels")
        target = a.target or truth.get("target")
        if not labels or not target:
            ap.error("--labels and --target are needed for a real video")
    else:
        labels, target = [], ""
    name = a.video.stem if a.video is not None else "openarm_truth"
    data = Path(os.environ.get("IMV_DATA", Path.home() / "imv_data"))
    scene = a.scene or data / "real2sim2real" / "scenes" / name
    b = SceneBundle(scene)
    if not b.manifest_path.exists():
        b.create(meta={"source": str(a.video.name) if a.video else "fixtures/tabletop.py"})
    steps = chain(a.video, labels, target, a.max_frames, a.recon_steps, a.episodes, a.table_height, not a.no_floor, a.poses)
    if a.from_stage:
        steps = steps[[p for p, _ in steps].index(a.from_stage):]
    res = {}
    for plugin, params in steps:
        t = time.time()
        r = dispatch.run(b, plugin, params, select=plugin not in NOT_SELECTED)
        res[plugin] = {"result": r, "seconds": round(time.time() - t, 1)}
        print(f"[openarm] {plugin} {res[plugin]['seconds']} s {json.dumps(r)[:240]}", flush=True)
    report = json.loads((b.stage_dir("robot") / "openarm_report.json").read_text())
    demos = json.loads((b.stage_dir("demos") / "demo_stats.json").read_text())
    task = json.loads((b.stage_dir("robot") / "task.json").read_text())
    summary = {"scene": name, "source": "truth" if a.video is None else "photos" if a.video.is_dir() else "video", "stages": res,
               "table_height_m": task["table_top"]["z"], "truth": truth, "robot": report,
               "demos": {k: v for k, v in demos.items() if k != "rows"}}
    if truth.get("table_height_m"):
        summary["table_height_error_m"] = task["table_top"]["z"] - truth["table_height_m"]
    stem = name if name.startswith("openarm") else f"openarm_{name}"
    out = a.out or REPO / "real2sim2real" / "results" / f"{stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(f"[openarm] summary {out}")
    print(json.dumps({"target_reachable": report["target_reachable"], "reach_either": report["reach_coverage"]["either"],
                      "picks": f"{demos['successes']} of {demos['episodes']}"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
