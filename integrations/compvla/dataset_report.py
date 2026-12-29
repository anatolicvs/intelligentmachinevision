"""Facts of the converted CompVLA data sets as one JSON file (ours). Standard library only.

    python3 integrations/compvla/dataset_report.py [--home DIR] [--out JSON]

Reads meta/info.json of each data set below $COMPVLA_HOME/datasets (default $IMV_DATA/compvla/datasets) and writes
integrations/compvla/results/datasets.json. The file holds no absolute path.
It also compares the frame count of each training set with vla/figures/compvla/labels.json: both come from the
official conversion code, so the counts must be equal.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TASKS = ("Erase", "Pivot", "PnP", "Dispense")
SPLITS = {"train": "lerobot", "heldout": "lerobot_heldout"}


def default_home() -> Path:
    data = Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()
    return Path(os.environ.get("COMPVLA_HOME", data / "compvla"))


def disk_bytes(path: Path) -> int:
    return int(subprocess.run(["du", "-sb", str(path)], check=True, capture_output=True, text=True).stdout.split()[0])


def describe(folder: Path) -> dict | None:
    info_file = folder / "meta" / "info.json"
    if not info_file.is_file():
        return None
    info = json.loads(info_file.read_text())
    features = info["features"]
    return {
        "converted": (folder / ".converted").read_text().strip() if (folder / ".converted").is_file() else "not finished",
        "codebase_version": info["codebase_version"], "robot_type": info.get("robot_type"), "fps": info["fps"],
        "episodes": info["total_episodes"], "frames": info["total_frames"],
        "seconds": round(info["total_frames"] / info["fps"], 1),
        "state_size": features["observation.state"]["shape"][0], "action_size": features["action"]["shape"][0],
        "cameras": sorted(k for k, v in features.items() if v.get("dtype") == "video"),
        "image_shape": next(v["shape"] for v in features.values() if v.get("dtype") == "video"),
        "video_files": sum(1 for _ in (folder / "videos").rglob("*.mp4")),
        "gigabytes": round(disk_bytes(folder) / 1e9, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--home", type=Path, default=default_home())
    parser.add_argument("--out", type=Path, default=REPO / "integrations" / "compvla" / "results" / "datasets.json")
    args = parser.parse_args()
    out: dict = {"folder": "$IMV_DATA/compvla/datasets", "source": "CompVLA demonstrations, CC BY 4.0", "splits": {}}
    missing = []
    for split, name in SPLITS.items():
        out["splits"][split] = {"folder": name, "tasks": {}}
        for task in TASKS:
            facts = describe(args.home / "datasets" / name / task)
            if facts is None:
                missing.append(f"{split}/{task}")
                continue
            out["splits"][split]["tasks"][task] = facts
        tasks = out["splits"][split]["tasks"].values()
        out["splits"][split]["episodes"] = sum(t["episodes"] for t in tasks)
        out["splits"][split]["frames"] = sum(t["frames"] for t in tasks)
        out["splits"][split]["gigabytes"] = round(sum(t["gigabytes"] for t in tasks), 2)
    out["missing"] = missing
    labels_file = REPO / "vla" / "figures" / "compvla" / "labels.json"
    if labels_file.is_file():
        labels = json.loads(labels_file.read_text())["tasks"]
        train = out["splits"]["train"]["tasks"]
        out["train_frames_equal_label_lesson"] = {
            task: train[task]["frames"] == labels[task]["frames"] for task in TASKS if task in train and task in labels}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    shown = args.out.resolve().relative_to(REPO) if REPO in args.out.resolve().parents else args.out
    print(f"[compvla_datasets] wrote {shown}: "
          + ", ".join(f"{s} {v['episodes']} episodes, {v['frames']} frames" for s, v in out["splits"].items())
          + (f"; missing: {', '.join(missing)}" if missing else ""))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
