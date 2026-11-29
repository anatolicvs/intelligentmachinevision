"""Write one Rerun recording of a study: the scene, the map of the SLAM node, the truth and the estimates.

Run from the repository root with the python of the Rerun venv (rerun-sdk 0.44.0, no ROS):

  /data/dust/group/it/crystalsfirst/aytac/rerun_env/venv/bin/python -m integrations.plain_slam.to_rerun \
      --runs /data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/runs/JOBID \
      --out /data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/recordings/plain_slam_JOBID.rrd

Entity tree (all in the world frame of the simulator, z up):
  world/scene/...           the true geometry (boxes, pillars)                         static
  world/map/slam            map points of the SLAM node, run serial_slam_err0.2        static
  world/truth/path|pose     true path and true position
  world/lio/path|pose       LIO estimate
  world/slam/path|pose      SLAM estimate with error_average_th 0.2
  world/slam_default/path   SLAM estimate with the upstream defaults (it breaks at the first revisit)
  plots/error/*             position error in metres, first pose aligned
  plots/loop_edges/*        accepted loop edges
  plots/latency_ms          time from the scan message to the pose message
An estimate lives in the odometry frame of its run. One rigid transform (the fit of the LIO path to the
truth) moves all estimates and the map of a run into the world.
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from . import metrics, rig, scene

APPLICATION_ID = "plain_slam"
SIM_TIME = "sim_time"


def to_world(points, rot, trans):
    return (np.asarray(points, dtype=np.float64) @ rot.T + trans).astype(np.float32)


def height_colors(z) -> np.ndarray:
    """Blue at the floor, yellow at the ceiling."""
    u = np.clip(np.asarray(z) / scene.CEILING, 0.0, 1.0)[:, None]
    low, high = np.array([40, 70, 200]), np.array([250, 220, 60])
    return ((1.0 - u) * low + u * high).astype(np.uint8)


def log_scene(rec) -> None:
    boxes = [p for p in scene.scene_primitives() if p.kind == "box" and p.name != "ceiling"]
    quats = [rig.quat_from_rot(rig.rot_x(0.0) @ rig.rot_y(p.tilt) @ rig.rot_z(p.yaw)) for p in boxes]
    rec.log("world/scene/boxes", rr.Boxes3D(centers=[p.pos for p in boxes], half_sizes=[p.size for p in boxes],
                                           quaternions=[rr.Quaternion(xyzw=q) for q in quats],
                                           colors=[(150, 150, 150)] * len(boxes), radii=0.01), static=True)
    pillars = [p for p in scene.scene_primitives() if p.kind == "cylinder"]
    rec.log("world/scene/pillars", rr.Cylinders3D(lengths=[2.0 * p.size[1] for p in pillars], radii=[p.size[0] for p in pillars],
                                                 centers=[p.pos for p in pillars], colors=[(150, 150, 150)] * len(pillars)),
            static=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=pathlib.Path, required=True, help="directory of the study (holds runs/)")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--good", default="serial_slam_err0.2")
    parser.add_argument("--bad", default="serial_slam_default")
    args = parser.parse_args()
    good_path = args.runs / "runs" / args.good / "run.npz"
    if not good_path.is_file():
        print(f"[plain_slam_rerun] {good_path} is missing")
        return 2
    good = np.load(good_path)
    bad_path = args.runs / "runs" / args.bad / "run.npz"
    bad = np.load(bad_path) if bad_path.is_file() else None
    rot, trans = metrics.rigid_align(good["lio_p"], good["truth_p"])
    t0 = float(good["t"][0])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with rr.RecordingStream(APPLICATION_ID, recording_id=args.out.stem) as rec:
        rec.save(str(args.out))
        rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        log_scene(rec)
        points = 0
        if "slam_map" in good:
            cloud = to_world(good["slam_map"], rot, trans)
            cloud = cloud[cloud[:, 2] < scene.CEILING - 0.25]          # hide the ceiling: it covers the view
            points = len(cloud)
            rec.log("world/map/slam", rr.Points3D(cloud, colors=height_colors(cloud[:, 2]), radii=0.015), static=True)
        truth = good["truth_all_p"].astype(np.float32)
        rec.log("world/truth/path", rr.LineStrips3D([truth], colors=[(255, 255, 255)], radii=0.02), static=True)
        lio_w = to_world(good["lio_p"], rot, trans)
        rec.log("world/lio/path", rr.LineStrips3D([lio_w], colors=[(60, 130, 255)], radii=0.02), static=True)
        slam_w = to_world(good["slam_p"], rot, trans) if "slam_p" in good else None
        if slam_w is not None:
            rec.log("world/slam/path", rr.LineStrips3D([slam_w], colors=[(60, 220, 90)], radii=0.02), static=True)
        if "graph_p" in good:
            rec.log("world/slam/keyframes", rr.Points3D(to_world(good["graph_p"], rot, trans), colors=[(60, 220, 90)],
                                                        radii=0.08), static=True)
        if bad is not None and "slam_p" in bad:
            r2, t2 = metrics.rigid_align(bad["lio_p"], bad["truth_p"])
            rec.log("world/slam_default/path", rr.LineStrips3D([to_world(bad["slam_p"], r2, t2)], colors=[(230, 60, 60)],
                                                               radii=0.02), static=True)
        for name, color, label in (("lio", (60, 130, 255), "LIO"), ("slam", (60, 220, 90), "SLAM, error_average_th 0.2"),
                                   ("slam_default", (230, 60, 60), "SLAM, upstream defaults")):
            rec.log(f"plots/error/{name}", rr.SeriesLines(colors=[color], names=[label], widths=[2.0]), static=True)
        rec.log("plots/latency_ms", rr.SeriesLines(colors=[(200, 200, 200)], names=["LIO latency [ms]"]), static=True)
        rec.log("plots/loop_edges/slam", rr.SeriesLines(colors=[(60, 220, 90)], names=["loop edges, 0.2"]), static=True)
        rec.log("plots/loop_edges/slam_default", rr.SeriesLines(colors=[(230, 60, 60)], names=["loop edges, defaults"]), static=True)

        slam_index = {round(float(t), 4): i for i, t in enumerate(good["slam_t"])} if slam_w is not None else {}
        for i, t in enumerate(good["t"]):
            rec.set_time(SIM_TIME, duration=float(t) - t0)
            rec.log("world/truth/pose", rr.Points3D([good["truth_p"][i]], colors=[(255, 255, 255)], radii=0.12))
            rec.log("world/lio/pose", rr.Points3D([lio_w[i]], colors=[(60, 130, 255)], radii=0.10))
            rec.log("plots/error/lio", rr.Scalars(float(good["lio_start_err"][i])))
            if np.isfinite(good["latency"][i]):
                rec.log("plots/latency_ms", rr.Scalars(1e3 * float(good["latency"][i])))
            j = slam_index.get(round(float(t), 4))
            if j is not None:
                rec.log("world/slam/pose", rr.Points3D([slam_w[j]], colors=[(60, 220, 90)], radii=0.10))
                rec.log("plots/error/slam", rr.Scalars(float(good["slam_start_err"][j])))
        if bad is not None and "slam_start_err" in bad:
            for t, e in zip(bad["slam_t"], bad["slam_start_err"]):
                rec.set_time(SIM_TIME, duration=float(t) - t0)
                rec.log("plots/error/slam_default", rr.Scalars(float(e)))
        for run, name in ((good, "slam"), (bad, "slam_default")):
            if run is not None and "loop_history_t" in run:
                for t, n in zip(run["loop_history_t"], run["loop_history_n"]):
                    rec.set_time(SIM_TIME, duration=float(t) - t0)
                    rec.log(f"plots/loop_edges/{name}", rr.Scalars(float(n)))
        rec.send_blueprint(rrb.Blueprint(
            rrb.Horizontal(
                rrb.Spatial3DView(origin="world", name="Map and trajectories"),
                rrb.Vertical(rrb.TimeSeriesView(origin="plots/error", name="Position error [m]"),
                             rrb.TimeSeriesView(origin="plots/loop_edges", name="Loop edges"),
                             rrb.TimeSeriesView(origin="plots/latency_ms", name="LIO latency [ms]")),
                column_shares=[3, 2]),
            collapse_panels=True))
    print(f"[plain_slam_rerun] wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB): {points} map points, "
          f"{len(good['t'])} poses")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
