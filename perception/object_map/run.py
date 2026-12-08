"""Run the lab: scene -> detector -> object map -> 3D map -> one Rerun recording (.rrd).

Usage (from the repository root, with the python of the Rerun venv, see README.md):
    python -m perception.object_map.run --seed 0 --out $IMV_DATA/rerun_env/recordings/local
    python -m perception.object_map.run --seed 0 --confirm-hits 1 --name naive --out DIR    # trust each detection
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import rerun as rr

from fundamentals.tsdf_mapping import scenes, tsdf
from fundamentals.tsdf_mapping.mesh import extract_mesh
from perception.object_map.detector import Detector, DetectorConfig, detection_mask
from perception.object_map.evaluation import precision_recall
from perception.object_map.rerun_log import APPLICATION_ID, MapLogger, blueprint
from perception.object_map.scene import WORKSPACE, Scene, SceneConfig
from perception.object_map.tracker import ObjectMap, TrackerConfig, TrackState

DEFAULT_OUT = Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "rerun_env" / "recordings" / "local"
DEPTH_SIGMA_AT_1M = 0.003  # depth noise for the surface map [m]; model: fundamentals/tsdf_mapping/scenes.py


def run_scenario(seed: int, path: Path, scene_config: SceneConfig | None = None,
                 detector_config: DetectorConfig | None = None, tracker_config: TrackerConfig | None = None,
                 voxel_size: float = 0.015, mesh_every: int = 10, name: str | None = None,
                 flush_seconds: float = 5.0) -> dict:
    """Run all frames and write the recording to `path`. Returns the numbers that the program counted itself."""
    scene = Scene(scene_config)
    detector = Detector(detector_config, seed)
    object_map = ObjectMap(tracker_config)
    grid = tsdf.VoxelGrid.from_bounds(*WORKSPACE, voxel_size)
    depth_rng = np.random.default_rng(seed + 1000)
    frames = scene.config.frames
    recording_id = name or f"seed{seed}"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    started = time.time()
    totals = {"true_positives": 0, "false_positives": 0, "false_negatives": 0, "events": 0, "detections": 0}
    # An offline run needs no low latency. A long flush period gives few, large chunks: a smaller file.
    batcher = rr.ChunkBatcherConfig(flush_tick=flush_seconds)
    with rr.RecordingStream(APPLICATION_ID, recording_id=recording_id, batcher_config=batcher) as rec:
        rec.set_log_time_enabled(False)  # the timelines are "frame" and "sim_time": a wall clock adds nothing
        rec.save(path)
        rec.send_recording_name(f"object map, {recording_id}")
        rec.send_property("run", rr.AnyValues(
            seed=seed, frames=frames, dt=scene.config.dt, confirm_hits=object_map.config.confirm_hits,
            confirm_window=object_map.config.confirm_window, gate=object_map.gate))
        rec.send_blueprint(blueprint())  # the layout travels in the file
        logger = MapLogger(rec, scene)
        logger.log_static()
        for frame in range(frames):
            obs = scene.observe(frame)
            detections = detector.detect(obs, scene.objects)
            report = object_map.step(frame, detections, obs)
            noisy_depth = scenes.add_depth_noise(obs.depth, DEPTH_SIGMA_AT_1M, depth_rng)
            tsdf.integrate(grid, noisy_depth, obs.intrinsic, obs.rotation, obs.position)
            mesh = extract_mesh(grid) if frame % mesh_every == 0 or frame == frames - 1 else None
            mask = detection_mask(obs, scene.objects, detections)
            score = logger.log_frame(obs, detections, mask, object_map, report, mesh)
            for key in ("true_positives", "false_positives", "false_negatives"):
                totals[key] += score[key]
            totals["events"] += len(report.events)
            totals["detections"] += len(detections)
        logger.close()
    precision, recall = precision_recall(totals["true_positives"], totals["false_positives"], totals["false_negatives"])
    return {
        "recording": str(path), "recording_id": recording_id, "seed": seed, "frames": frames,
        "seconds_to_run": round(time.time() - started, 2), "megabytes": round(path.stat().st_size / 1e6, 2),
        "tracks_total": object_map._next_id - 1, "events": totals["events"], "detections": totals["detections"],
        "confirmed_at_end": sum(t.state == TrackState.CONFIRMED for t in object_map.tracks),
        "precision_all_frames": round(precision, 4), "recall_all_frames": round(recall, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="directory for the .rrd file")
    parser.add_argument("--name", default=None, help="recording id and file name; default seedN")
    parser.add_argument("--frames", type=int, default=SceneConfig.frames)
    parser.add_argument("--confirm-hits", type=int, default=TrackerConfig.confirm_hits, help="M of the M-of-N rule")
    parser.add_argument("--confirm-window", type=int, default=TrackerConfig.confirm_window, help="N of the M-of-N rule")
    parser.add_argument("--mesh-every", type=int, default=10, help="log the surface mesh each N frames")
    parser.add_argument("--voxel", type=float, default=0.015, help="voxel size of the surface map [m]")
    args = parser.parse_args()
    name = args.name or f"seed{args.seed}"
    tracker = replace(TrackerConfig(), confirm_hits=args.confirm_hits, confirm_window=args.confirm_window)
    summary = run_scenario(args.seed, args.out / f"object_map_{name}.rrd", SceneConfig(frames=args.frames),
                           tracker_config=tracker, voxel_size=args.voxel, mesh_every=args.mesh_every, name=name)
    print("[object_map] " + ", ".join(f"{key}={value}" for key, value in summary.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
