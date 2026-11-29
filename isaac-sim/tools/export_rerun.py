#!/usr/bin/env python3
"""Convert ``isaac-sim`` ``.npz`` episode telemetry into interactive 3D Rerun ``.rrd`` files.

Uses ``rerun-sdk`` (already installed in ``third_party/mujoco_playground/.venv``
or inside ``isaac_sim_62.sif``) so recorded episodes from ANY tutorial open
immediately in your macOS browser via ``tools/serve_recordings.py``.

Examples (from repository root):
    third_party/mujoco_playground/.venv/bin/python isaac-sim/tools/export_rerun.py isaac-sim/outputs
    third_party/mujoco_playground/.venv/bin/python tools/serve_recordings.py isaac-sim/outputs --port 9100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ISAAC_SIM_DIR = Path(__file__).resolve().parents[1]
if str(ISAAC_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(ISAAC_SIM_DIR))

from lime_lab.rerun_logger import write_rrd_from_npz


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", type=Path, help="one .npz file or a directory searched recursively")
    parser.add_argument("--force", action="store_true", help="overwrite existing .rrd files")
    args = parser.parse_args()

    target = args.target.resolve()
    files = [target] if target.is_file() else sorted(target.rglob("*.npz"))
    if not files:
        print(f"[export_rerun] no .npz files found under {target}")
        return 1

    converted = 0
    for npz in files:
        rrd = npz.with_suffix(".rrd")
        if rrd.exists() and not args.force:
            print(f"[export_rerun] skip existing {rrd}")
            continue
        out = write_rrd_from_npz(npz, rrd, app_id=f"lime_{npz.stem}")
        print(f"[export_rerun] wrote {out} ({out.stat().st_size / 1024:.1f} KiB)")
        converted += 1
    print(f"[export_rerun] done ({converted} converted)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
