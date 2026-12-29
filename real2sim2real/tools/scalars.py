"""Read one curve from a TensorBoard folder and write it as JSON: [[step, value], ...].

Runs in any environment with tensorboardX, for example the one that trained the policy.

    python -m real2sim2real.tools.scalars FOLDER train/loss OUT.json
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path


def records(path: Path):
    """The raw records of an event file: length (8 bytes), checksum (4), data, checksum (4)."""
    raw, at = Path(path).read_bytes(), 0
    while at + 12 <= len(raw):
        size = struct.unpack("<Q", raw[at:at + 8])[0]
        if at + 16 + size > len(raw):  # the writer stopped in the middle of a record
            return
        yield raw[at + 12:at + 12 + size]
        at += 16 + size


def read(folder: Path, tag: str) -> list[list[float]]:
    from tensorboardX.proto import event_pb2
    curve = {}
    for f in sorted(Path(folder).glob("events.out.tfevents.*")):
        for data in records(f):
            event = event_pb2.Event.FromString(data)
            for v in event.summary.value:
                if v.tag == tag:
                    curve[event.step] = v.simple_value
    return [[s, curve[s]] for s in sorted(curve)]


if __name__ == "__main__":
    points = read(Path(sys.argv[1]), sys.argv[2])
    if not points:
        sys.exit(f"no curve {sys.argv[2]} in the folder")
    Path(sys.argv[3]).write_text(json.dumps(points))
    print(f"{len(points)} points")
