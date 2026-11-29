#!/usr/bin/env python3
"""Convert ``vla/`` episode telemetry ``.npz`` files into interactive 3D Rerun ``.rrd`` files.

Uses ``rerun-sdk`` (installed in ``third_party/mujoco_playground/.venv``) so all recorded
VLA demonstrations and closed-loop policy evaluations open immediately in your macOS
browser via ``tools/serve_recordings.py`` and ``vla/tools/vla_tunnel.sh``.

Examples (from repository root):
    third_party/mujoco_playground/.venv/bin/python vla/tools/export_rerun.py vla/outputs
    third_party/mujoco_playground/.venv/bin/python tools/serve_recordings.py vla/outputs --port 9100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

VLA_DIR = Path(__file__).resolve().parents[1]
if str(VLA_DIR) not in sys.path:
    sys.path.insert(0, str(VLA_DIR))

from vla_lab.rerun_logger import write_rrd_from_vla_npz


def _is_vla_episode_npz(path: Path) -> bool:
    try:
        with np.load(path) as z:
            return {"t", "states", "actions", "tcp_pos", "link_positions", "object_pos"}.issubset(z.files)
    except Exception:  # noqa: BLE001
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", type=Path, help="one .npz file or a directory searched recursively")
    parser.add_argument("--force", action="store_true", help="overwrite existing .rrd files")
    args = parser.parse_args()

    target = args.target.resolve()
    candidates = [target] if target.is_file() else sorted(target.rglob("*.npz"))
    files = [f for f in candidates if _is_vla_episode_npz(f)]
    if not files:
        print(f"[vla/export_rerun] no VLA episode .npz files found under {target}")
        return 1

    converted = 0
    for npz in files:
        rrd = npz.with_suffix(".rrd")
        if rrd.exists() and not args.force:
            print(f"[vla/export_rerun] skip existing {rrd}")
            continue
        out = write_rrd_from_vla_npz(npz, rrd, app_id=f"vla_{npz.stem}")
        print(f"[vla/export_rerun] wrote {out} ({out.stat().st_size / 1024:.1f} KiB)")
        converted += 1
    print(f"[vla/export_rerun] done ({converted} converted)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
