"""Download the pinned GR00T-N1-2B weights and the CanSort episodes of the split; build the two split folders.

    python -m vla.gr00t_n1.fetch            # model, CanSort meta and split episodes, split folders, MANIFEST.json
    python -m vla.gr00t_n1.fetch --verify   # check the SHA-256 of each recorded file against MANIFEST.json

The model license (NVIDIA OneWay Noncommercial) allows no redistribution: the files stay in the data folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from vla.gr00t_n1 import pins

VIDEO_FOLDER = "videos/chunk-000/observation.images.ego_view"
DATA_FOLDER = "data/chunk-000"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fetch_model() -> dict:
    from huggingface_hub import snapshot_download

    out = pins.model_dir()
    snapshot_download(pins.MODEL_REPO, revision=pins.MODEL_REVISION, local_dir=out,
                      allow_patterns=list(pins.MODEL_FILES))
    return {name: sha256(out / name) for name in pins.MODEL_FILES}


def remote_episodes() -> tuple[int, list[int]]:
    """Number of parquet files of CanSort, and the episode indices that also have a video (two folder listings)."""
    from huggingface_hub import HfApi

    api = HfApi()

    def names(folder: str) -> set[str]:
        tree = api.list_repo_tree(pins.DATASET_REPO, path_in_repo=f"{pins.DATASET_SUBDIR}/{folder}",
                                  repo_type="dataset", revision=pins.DATASET_REVISION)
        return {Path(e.path).name for e in tree}

    parquet = sorted(n for n in names(DATA_FOLDER) if n.endswith(".parquet"))
    video = names(VIDEO_FOLDER)
    ids = [int(n[len("episode_"):-len(".parquet")]) for n in parquet]
    return len(parquet), sorted(i for i in ids if f"episode_{i:06d}.mp4" in video)


def fetch_data(episodes: list[int]) -> dict:
    """The meta folder and the parquet and video files of the given episodes."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import hf_hub_download

    files = [f"{pins.DATASET_SUBDIR}/meta/{n}"
             for n in ("info.json", "modality.json", "tasks.jsonl", "episodes.jsonl", "stats.json")]
    for i in episodes:
        files.append(f"{pins.DATASET_SUBDIR}/{DATA_FOLDER}/episode_{i:06d}.parquet")
        files.append(f"{pins.DATASET_SUBDIR}/{VIDEO_FOLDER}/episode_{i:06d}.mp4")

    def get(name: str) -> str:
        return hf_hub_download(pins.DATASET_REPO, name, repo_type="dataset", revision=pins.DATASET_REVISION,
                               local_dir=pins.root() / "data")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(get, files))
    meta = pins.cansort_dir() / "meta"
    return {p.name: sha256(p) for p in sorted(meta.iterdir()) if p.is_file()}


def split_indices(ids: list[int], n_train: int, n_heldout: int) -> tuple[list[int], list[int]]:
    """The first n_train indices train, the last n_heldout are held out. Raises if the two sets would overlap."""
    ids = sorted(ids)
    if n_train + n_heldout > len(ids):
        raise ValueError(f"{n_train} + {n_heldout} episodes requested, {len(ids)} available")
    return ids[:n_train], ids[len(ids) - n_heldout:]


def make_split(dataset: Path, out: Path, keep: list[int]) -> None:
    """A LeRobot folder with only the episodes in `keep`: links to the parquet and video files and a filtered
    episodes.jsonl. stats.json is left out, so upstream LeRobotSingleDataset computes it from these episodes only
    (gr00t/data/dataset.py:316-323)."""
    info = json.loads((dataset / "meta" / "info.json").read_text())
    chunk = info["chunks_size"]
    if out.exists():
        shutil.rmtree(out)
    (out / "meta").mkdir(parents=True)
    for name in ("info.json", "modality.json", "tasks.jsonl"):
        shutil.copy2(dataset / "meta" / name, out / "meta" / name)
    keep_set = set(keep)
    lines = [ln for ln in (dataset / "meta" / "episodes.jsonl").read_text().splitlines()
             if json.loads(ln)["episode_index"] in keep_set]
    assert len(lines) == len(keep), (len(lines), len(keep))
    (out / "meta" / "episodes.jsonl").write_text("\n".join(lines) + "\n")
    for i in keep:
        rels = [info["data_path"].format(episode_chunk=i // chunk, episode_index=i),
                info["video_path"].format(episode_chunk=i // chunk, episode_index=i,
                                          video_key="observation.images.ego_view")]
        for rel in rels:
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to((dataset / rel).resolve())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    manifest_path = pins.root() / "MANIFEST.json"
    if args.verify:
        manifest = json.loads(manifest_path.read_text())
        bad = [n for n, h in manifest["model_sha256"].items() if sha256(pins.model_dir() / n) != h]
        bad += [n for n, h in manifest["dataset_meta_sha256"].items()
                if sha256(pins.cansort_dir() / "meta" / n) != h]
        print(json.dumps({"mismatch": bad}))
        return 1 if bad else 0
    n_parquet, with_video = remote_episodes()
    train, heldout = split_indices(with_video, pins.TRAIN_EPISODES, pins.HELDOUT_EPISODES)
    manifest = {
        "upstream_commit": pins.UPSTREAM_COMMIT,
        "model": f"{pins.MODEL_REPO}@{pins.MODEL_REVISION}",
        "model_sha256": fetch_model(),
        "dataset": f"{pins.DATASET_REPO}@{pins.DATASET_REVISION}/{pins.DATASET_SUBDIR}",
        "dataset_meta_sha256": fetch_data(train + heldout),
        "split": {"episodes_with_parquet": n_parquet, "episodes_with_video": len(with_video),
                  "train": train, "heldout": heldout},
    }
    from vla.gr00t_n1 import common

    for name, ids in (("train", train), ("heldout", heldout)):
        make_split(pins.cansort_dir(), pins.split_dir(name), ids)
        # Upstream computes meta/stats.json on first use (dataset.py:316-323). Here, once, before parallel jobs.
        common.load_dataset(pins.split_dir(name))
        manifest["split"][f"{name}_stats_sha256"] = sha256(pins.split_dir(name) / "meta" / "stats.json")
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"[fetch] wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
