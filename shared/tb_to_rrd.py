"""Convert the TensorBoard scalars of one training run to a Rerun recording.

The Rerun LeRobot example logs loss, gradient norm and learning rate to Rerun
during training (rerun-io/lerobot, branch alexander/train_viz, train.py:194-199).
The playground trainer writes TensorBoard files only. This script gives the same
view after the run, or during the run if you start it again.

Usage (from the repository root):
  third_party/mujoco_playground/.venv/bin/python shared/tb_to_rrd.py RUN_DIR
  third_party/mujoco_playground/.venv/bin/rerun RUN_DIR/training.rrd --web-viewer

RUN_DIR holds events.out.tfevents.* files. The output is RUN_DIR/training.rrd,
or the path after --out. Each scalar tag becomes one entity path; the timeline
"iteration" is the TensorBoard step and "wall_clock" is the log time.
"""

import argparse
import pathlib
import sys

import rerun as rr
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--match", default="", help="keep only tags that contain this text")
    args = parser.parse_args()

    if not list(args.run_dir.glob("events.out.tfevents.*")):
        sys.stderr.write(f"[tb_to_rrd] no events.out.tfevents.* file in {args.run_dir}\n")
        return 2
    out = args.out or args.run_dir / "training.rrd"

    # size_guidance 0 keeps every point; the default keeps 10,000 for each tag.
    acc = EventAccumulator(str(args.run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    tags = [t for t in acc.Tags()["scalars"] if args.match in t]
    if not tags:
        sys.stderr.write(f"[tb_to_rrd] no scalar tag matches '{args.match}'\n")
        return 2

    rr.init(f"training-{args.run_dir.parent.name}-{args.run_dir.name}")
    rr.save(str(out))
    points = 0
    for tag in tags:
        events = acc.Scalars(tag)
        # One columnar call for each tag, not one log call for each point.
        rr.send_columns(
            tag,
            indexes=[
                rr.TimeColumn("iteration", sequence=[e.step for e in events]),
                rr.TimeColumn("wall_clock", timestamp=[e.wall_time for e in events]),
            ],
            columns=rr.Scalars.columns(scalars=[e.value for e in events]),
        )
        points += len(events)
    rr.disconnect()
    print(f"[tb_to_rrd] {len(tags)} tags, {points} points -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
