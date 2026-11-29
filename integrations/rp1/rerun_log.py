"""Write a Rerun recording of RP1 that walks: the URDF model moved by the states of one episode (ours).

Input:  a trace file of eval_policy.py (--trace): base pose and joint angles for each policy step.
Output: one .rrd file. The URDF meshes go into the file one time. Each step adds one transform
        for the base and one for each joint, plus time series of the command and the base velocity.

Usage (from the repository root):
  PY=/data/dust/group/it/crystalsfirst/aytac/rp1/venv/bin/python
  REC=/data/dust/group/it/crystalsfirst/aytac/rp1/recordings
  $PY integrations/rp1/eval_policy.py --robot rp1_24dof --config default --episodes 2 --seconds 12 \
      --trace $REC/rp1_24dof_walk_trace.npz
  $PY integrations/rp1/rerun_log.py --trace $REC/rp1_24dof_walk_trace.npz --out $REC/rp1_24dof_walk.rrd

View it:
  $PY tools/serve_recordings.py $REC --port 9100      # then: ssh -L 9100:localhost:9100 LOGIN_NODE

Needs: rerun-sdk 0.44, numpy. No simulator. The pattern is the Rerun example `animated_urdf`
(third_party/_digests/rerun.md, section 12).
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

import rp1_common as rc

TIMELINE = "sim_time"
ROBOT = "robot"
WORLD = "world"          # name of the fixed frame. The URDF root frame moves in it.


def write_recording(trace_path: pathlib.Path, out: pathlib.Path) -> dict:
    import rerun as rr
    import rerun.blueprint as rrb

    trace = np.load(trace_path, allow_pickle=False)
    variant = rc.VARIANTS[str(trace["variant"])]
    names = [str(n) for n in trace["joint_names"]]
    address = trace["joint_qpos_address"]
    qpos, times = trace["qpos"], trace["time"]

    out.parent.mkdir(parents=True, exist_ok=True)
    rec = rr.RecordingStream("rp1_sim2sim_walk")
    rec.save(str(out))
    rec.set_time(TIMELINE, duration=0.0)

    tree = rr.urdf.UrdfTree.from_file_path(str(variant.urdf_path), entity_path_prefix=ROBOT)
    tree.log_to_recording(rec)
    joints = {joint.name: joint for joint in tree.joints()}
    missing = [name for name in names if name not in joints]
    if missing:
        raise ValueError(f"joints of the trace that the URDF does not have: {missing}")

    # The URDF loader gives each link a named frame. The root frame is the name of the root link.
    # We log the base pose as the transform from that frame to the fixed frame WORLD.
    # The 3D view and our own entities use WORLD too. Without this, the view takes the root link
    # as its fixed frame and the robot does not move through the scene.
    root_frame = tree.root_link().name
    rec.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rec.log("base_path", rr.CoordinateFrame(WORLD), static=True)
    rec.log("start", rr.CoordinateFrame(WORLD), static=True)
    rec.log("start", rr.Points3D([[qpos[0, 0], qpos[0, 1], 0.0]], radii=0.06, colors=[230, 140, 30], labels=["start"]),
            static=True)
    # A camera that sees the whole path from the side.
    center = 0.5 * (qpos[:, 0:2].min(axis=0) + qpos[:, 0:2].max(axis=0))
    span = float(np.linalg.norm(qpos[:, 0:2].max(axis=0) - qpos[:, 0:2].min(axis=0)))
    target = [float(center[0]), float(center[1]), 0.6]
    eye = [float(center[0]) + 0.25 * span, float(center[1]) - 0.75 * span - 3.0, 1.8]
    rec.send_blueprint(rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(name="RP1 in MuJoCo, policy from roboparty_inference", origin="/",
                              overrides={f"{ROBOT}/{tree.name}/collision_geometries": rrb.EntityBehavior(visible=False)},
                              spatial_information=rrb.SpatialInformation(target_frame=WORLD),
                              eye_controls=rrb.EyeControls3D(position=eye, look_target=target, eye_up=[0.0, 0.0, 1.0])),
            rrb.Vertical(
                rrb.TimeSeriesView(name="forward velocity [m/s]", origin="/velocity"),
                rrb.TimeSeriesView(name="largest torque / limit", origin="/torque"),
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    ))

    torque_limit = np.abs(trace["torque"]).max()
    model = rc.load_mjcf(variant, floor=False)
    limit = rc.joint_map(model).torque_limit
    path_points = []
    for step, t in enumerate(times):
        rec.set_time(TIMELINE, duration=float(t))
        w, x, y, z = qpos[step, 3:7]
        rec.log(f"{ROBOT}/base_transform", rr.Transform3D(
            translation=qpos[step, 0:3], quaternion=rr.Quaternion(xyzw=[x, y, z, w]),
            parent_frame=WORLD, child_frame=root_frame))
        for name, adr in zip(names, address):
            rec.log(f"{ROBOT}/joint_transforms", joints[name].compute_transform(float(qpos[step, adr]), clamp=True))
        path_points.append([qpos[step, 0], qpos[step, 1], 0.002])
        if step % 5 == 0 and len(path_points) > 1:
            rec.log("base_path", rr.LineStrips3D([path_points], colors=[60, 130, 240], radii=rr.Radius.ui_points(2.0)))
        rec.log("velocity/measured_vx", rr.Scalars(float(trace["base_velocity"][step, 0])))
        rec.log("velocity/command_vx", rr.Scalars(float(trace["command"][0])))
        rec.log("torque/largest_ratio", rr.Scalars(float(np.max(np.abs(trace["torque"][step]) / limit))))
    rec.flush()
    del rec
    return {"steps": int(len(times)), "seconds": float(times[-1]), "joints": len(names), "urdf": variant.urdf,
            "root_frame": root_frame, "largest_torque_nm": float(torque_limit), "out": str(out)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trace", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    info = write_recording(args.trace, args.out)
    size = args.out.stat().st_size / 1e6
    print(f"[rp1_rerun] {info['steps']} steps, {info['seconds']:.1f} s, {info['joints']} joints, {info['urdf']}")
    print(f"[rp1_rerun] wrote {args.out} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
