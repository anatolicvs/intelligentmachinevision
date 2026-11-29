"""Put two recordings side by side in one recording, for example two settings of the tracker with the same seed.

Plain words. The Viewer shows one recording at a time
(third_party/rerun/docs/content/logging-and-ingestion/data-model/recordings.md:79-80).
To see two runs in one window, we copy both into one new recording. Each run gets its own root: /a/... and /b/...
The chunk API reads each file, renames the entity paths and sends the chunks on. No data is computed again.

Usage (from the repository root, with the python of the Rerun venv):
    python -m perception.object_map.compare A.rrd B.rrd --names tracked naive --out compare.rrd
"""

from __future__ import annotations

import argparse
from pathlib import Path

import rerun as rr
from rerun.chunk import RrdReader

from perception.object_map.rerun_log import APPLICATION_ID, comparison_blueprint


def merge(path_a: Path, path_b: Path, out: Path, name_a: str = "a", name_b: str = "b") -> int:
    """Write `out` with the entities of A below /name_a and the entities of B below /name_b. Returns the chunk count."""
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with rr.RecordingStream(f"{APPLICATION_ID}_compare", recording_id=f"{name_a}_vs_{name_b}") as rec:
        rec.save(out)
        rec.send_recording_name(f"object map, {name_a} and {name_b}")
        rec.send_blueprint(comparison_blueprint(f"/{name_a}", f"/{name_b}"))
        for name, path in ((name_a, path_a), (name_b, path_b)):
            for chunk in RrdReader(str(path)).stream().to_chunks():
                if chunk.entity_path.startswith("/__"):
                    continue  # the properties of the source recording stay behind
                rec.send_chunks(chunk.with_entity_path(f"/{name}{chunk.entity_path}".rstrip("/")))
                count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--names", nargs=2, default=["a", "b"], help="the two root names in the new recording")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    count = merge(args.a, args.b, args.out, *args.names)
    print(f"[compare] {count} chunks -> {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
