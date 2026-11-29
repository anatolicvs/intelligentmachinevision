"""The data step of the LIBERO post-training recipe, on the real LIBERO-10 data (ours).

Plain words: before a policy can learn, each recorded action must become a row of numbers that the
model accepts. This tool does that step on the real data and checks three things:

| Check | Question |
|---|---|
| ``dataset`` | What is in the 379 demonstrations? Frames, tasks, numbers in one action. |
| ``stats`` | Are the action statistics of the recipe the statistics of this data? |
| ``sample`` | Does the dataset class of the framework give one training sample from this data? |

Recipe: third_party/cosmos-framework/docs/action_policy_libero_posttrain.md:29-53.
Data: ``nvidia/LIBERO_LeRobot_v3``, folder ``libero_10`` (fetch_assets.py, item ``libero_10``).

    python integrations/cosmos3/libero_data_check.py --root $COSMOS_ROOT/data/LIBERO_LeRobot_v3/libero_10 --json OUT.json
    python integrations/cosmos3/libero_data_check.py --root ... --sample 0 --figure sample.png      # needs the cosmos environment

The first two checks need numpy and pyarrow. The third one needs cosmos-framework.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cosmos3_methods as methods  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BUNDLED_STATS = REPO / "third_party/cosmos-framework/cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json"
STAT_KEYS = ("q01", "q99", "mean", "std", "min", "max")
GROUPS = {"position": slice(0, 3), "rotation": slice(3, 9), "gripper": slice(9, 10)}


def load_dataset(root: Path) -> dict:
    """Read the action table of a LeRobot dataset directory: actions [N,7], states [N,8], episode of each row."""
    import pyarrow.parquet as pq

    tables = [pq.read_table(path, columns=["action", "observation.state", "episode_index", "task_index"])
              for path in sorted((root / "data").rglob("*.parquet"))]
    if not tables:
        raise FileNotFoundError(f"no parquet file below {root / 'data'}")
    column = lambda name: np.concatenate([np.asarray(table.column(name).to_pylist()) for table in tables])  # noqa: E731
    return {"action": column("action").astype(np.float64), "state": column("observation.state").astype(np.float64),
            "episode": column("episode_index"), "task": column("task_index"), "info": json.loads((root / "meta/info.json").read_text())}


def dataset_facts(data: dict) -> dict:
    """Counts that describe the dataset."""
    episodes, lengths = np.unique(data["episode"], return_counts=True)
    gripper = data["action"][:, 6]
    return {
        "episodes": int(len(episodes)), "frames": int(len(data["action"])), "tasks": int(len(np.unique(data["task"]))),
        "fps": data["info"].get("fps"), "robot_type": data["info"].get("robot_type"),
        "action_numbers": int(data["action"].shape[1]), "state_numbers": int(data["state"].shape[1]),
        "episode_frames_min": int(lengths.min()), "episode_frames_mean": float(lengths.mean()), "episode_frames_max": int(lengths.max()),
        "seconds_total": float(len(data["action"]) / data["info"]["fps"]),
        "gripper_values": sorted(float(value) for value in np.unique(gripper)), "gripper_share_of_1": float((gripper == 1.0).mean()),
    }


def to_lists(stats: dict) -> dict:
    return {key: [float(value) for value in stats[key]] for key in STAT_KEYS}


def compare_stats(ours: dict, theirs: dict) -> dict:
    """Largest absolute difference between two statistics sets, for each statistic and each action group."""
    result = {}
    for key in STAT_KEYS:
        difference = np.abs(np.asarray(ours[key], dtype=np.float64) - np.asarray(theirs[key], dtype=np.float64))
        result[key] = {name: float(difference[columns].max()) for name, columns in GROUPS.items()}
    return result


def clamp_share(actions: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> dict:
    """Share of the values that the scaling cuts, for each action group."""
    free = methods.normalize_action(actions, q01, q99, clamp=False)
    return {name: float((np.abs(free[:, columns]) > 1.0).mean()) for name, columns in GROUPS.items()}


def stats_check(data: dict, bundled_file: Path = BUNDLED_STATS) -> dict:
    """Compute the statistics of this data and compare them with the file that the recipe ships."""
    raw = data["action"]                                      # [N,7]: position change, axis-angle change, gripper
    model = methods.libero_action_to_model(raw)               # [N,10]: position change, 6 rotation numbers, gripper
    ours_raw, ours_model = methods.action_stats(raw), methods.action_stats(model)
    bundled = json.loads(bundled_file.read_text())
    recipe = bundled["global_raw"]                            # the key that quantile_rot reads (libero_lerobot_dataset.py:132)
    q01, q99 = np.asarray(recipe["q01"]), np.asarray(recipe["q99"])
    scaled = methods.normalize_action(model, q01, q99)
    return {
        "raw_7": to_lists(ours_raw), "model_10": to_lists(ours_model), "recipe_10": {key: recipe[key] for key in STAT_KEYS},
        "recipe_metadata": {key: bundled["metadata"].get(key) for key in ("embodiment_type", "pose_convention", "rotation_format", "action_dim", "num_samples_stats", "chunk_length")},
        "ours_minus_recipe_max_abs": compare_stats(ours_model, recipe),
        "share_cut_with_recipe_stats": clamp_share(model, q01, q99),
        "share_cut_with_own_stats": clamp_share(model, ours_model["q01"], ours_model["q99"]),
        "scaled_range": [float(scaled.min()), float(scaled.max())],
        "round_trip_max_abs_error": float(np.abs(methods.model_action_to_libero(model)[:, :6] - raw[:, :6]).max()),
    }


def sample_check(root: Path, index: int, figure: Path | None) -> dict:
    """Build one training sample with the dataset class of the framework (the class that the recipe uses)."""
    from cosmos_framework.data.generator.action.datasets.libero_lerobot_dataset import LIBEROLeRobotDataset

    dataset = LIBEROLeRobotDataset(
        root=str(root), image_size=256, chunk_length=16, fps=20, mode="wam", split="train", val_ratio=0.01, seed=0,
        camera_mode="concat_view", action_space="frame_wise_relative", rotation_space="6d",
        pose_coordinate_frame="native", action_normalization="quantile_rot",
    )
    item = dataset[index]
    result: dict = {"dataset_length": len(dataset), "keys": sorted(item)}
    for key, value in item.items():
        if hasattr(value, "shape"):
            result[f"shape_{key}"] = [int(size) for size in value.shape]
        elif isinstance(value, (str, int, float)):
            result[f"value_{key}"] = value if not isinstance(value, str) else value[:300]
    action = item.get("action")
    if action is not None:
        values = np.asarray(action, dtype=np.float64)
        result["action_min"], result["action_max"] = float(values.min()), float(values.max())
        result["first_action"] = [round(float(value), 4) for value in values[0]]
    video = item.get("video")
    if figure is not None and video is not None:
        from PIL import Image

        frames = np.asarray(video)
        if frames.shape[0] in (1, 3) and frames.ndim == 4:        # [C,T,H,W] -> [T,H,W,C]
            frames = frames.transpose(1, 2, 3, 0)
        elif frames.shape[1] in (1, 3) and frames.ndim == 4:      # [T,C,H,W] -> [T,H,W,C]
            frames = frames.transpose(0, 2, 3, 1)
        if frames.dtype != np.uint8:
            frames = (np.clip(frames, 0.0, 1.0) * 255).astype(np.uint8) if frames.max() <= 1.5 else np.clip(frames, 0, 255).astype(np.uint8)
        sheet = np.concatenate([frames[0], frames[len(frames) // 2], frames[-1]], axis=0)   # first, middle and last frame
        figure.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(sheet).save(figure)
        result["figure"] = str(figure)
        result["frame_size"] = [int(frames.shape[1]), int(frames.shape[2])]
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, required=True, help="the libero_10 directory with meta/, data/ and videos/")
    parser.add_argument("--sample", type=int, default=None, help="also build this training sample with the framework class")
    parser.add_argument("--figure", type=Path, default=None, help="write three frames of the sample to this PNG file")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    data = load_dataset(args.root)
    report = {"root": str(args.root), "dataset": dataset_facts(data), "stats": stats_check(data)}
    facts = report["dataset"]
    print(f"[libero_data_check] {facts['episodes']} episodes, {facts['frames']} frames, {facts['tasks']} tasks, {facts['fps']} frames for each second, "
          f"{facts['seconds_total'] / 3600:.2f} hours, {facts['action_numbers']} numbers in an action")
    print(f"[libero_data_check] largest difference to the statistics of the recipe: {json.dumps(report['stats']['ours_minus_recipe_max_abs'])}")
    print(f"[libero_data_check] share of values that the scaling cuts: recipe statistics {report['stats']['share_cut_with_recipe_stats']}, "
          f"own statistics {report['stats']['share_cut_with_own_stats']}")
    if args.sample is not None:
        report["sample"] = sample_check(args.root, args.sample, args.figure)
        print(f"[libero_data_check] sample {args.sample}: {json.dumps(report['sample'])[:900]}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
