"""Run upstream urdf2vla's release_check on one GR00T checkpoint, in the GR00T venv (no simulator, 1 to 2 minutes).

The check asks the model at 4 and 10 steps before each demonstration opens the gripper, and counts how often the
predicted action opens it inside the first 16 steps (the part that evaluate_vla executes). Upstream needs >= 50 %.

    $IMV_DATA/urdf2vla/gr00t_venv/bin/python vla/urdf2vla/gr00t_track/release_check.py \
        --checkpoint RUN/checkpoints/checkpoint-N --dataset DATASET --out release.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from vla.urdf2vla.pins import UPSTREAM_COMMIT  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gripper-key", default="main_gripper")
    p.add_argument("--open-is-low", action="store_true", help="DROID layout: 1 = closed")
    p.add_argument("--tag", default="new_embodiment")
    p.add_argument("--episodes", type=int, default=5)
    a = p.parse_args()
    data = Path(os.environ.get("URDF2VLA_DATA") or Path(os.environ["IMV_DATA"]) / "urdf2vla")
    sys.path.insert(0, str(data / f"upstream_{UPSTREAM_COMMIT[:7]}" / "src"))
    ds = Path(a.dataset)
    sys.path.insert(0, str(ds))
    for mod in sorted(ds.glob("urdf2vla_modality_*.py")):
        importlib.import_module(mod.stem)  # registers the new_embodiment modality config
    from urdf2vla.gr00t import release_check

    d = release_check.run(Path(a.checkpoint), ds, a.tag, a.gripper_key, not a.open_is_low, episodes=a.episodes)
    Path(a.out).write_text(json.dumps(d, indent=1) + "\n")
    print(f"[release_check] {Path(a.checkpoint).name}: ok={d['ok']} release_rate={d['release_rate']} queries={d['queries']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
