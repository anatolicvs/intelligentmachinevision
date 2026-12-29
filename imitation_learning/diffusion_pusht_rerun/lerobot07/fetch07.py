"""Download the inputs of the LeRobot 0.7 part at their pinned commits and check each pinned hash (ours).

    HF_HOME=$L07/hf_home $L07/venv/bin/python fetch07.py [--legacy-probe] [--fork-data DIR]

1. The data set lerobot/pusht at pins07.DATASET["revision"] into $L07/data/pusht (a plain folder: the job passes it
   as --dataset.root, so lerobot-train reads it without the Hub).
2. The published policy lerobot/diffusion_pusht at pins07.PUBLISHED["revision"] into the Hub cache $L07/hf_home.
3. $L07/FETCH_MANIFEST.json: commits, SHA-256 of each pinned file, the format fields of meta/info.json and the
   state and action ranges of meta/stats.json next to the fixed ranges of the fork.
With --legacy-probe, the script also tries to load the branch v1.1 of the fork part with LeRobot 0.7 and records
the outcome in the manifest. With --fork-data DIR (the data folder of the fork part, DIR = $DPR/data/lerobot/pusht),
it compares the video files of the formats v1.5 and v3.0 and measures the decoding cost of one sample.
Run on a machine with internet. A second run checks the hashes again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pins07  # noqa: E402

VIDEO = "videos/observation.image/chunk-000/file-000.mp4"
# The fixed normalization of the fork: override_dataset_stats in lerobot/configs/policy/diffusion.yaml
# lines 10 to 22 (fork commit 4e3c0ef). LeRobot 0.7 has no such key. It takes the state and action ranges
# of meta/stats.json, and the ImageNet mean and standard deviation for the images.
FORK_STATS = {
    "observation.image": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    "observation.state": {"min": [13.456424, 32.938293], "max": [496.14618, 510.9579]},
    "action": {"min": [12.0, 25.0], "max": [511.0, 511.0]},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def flat(values) -> list[float]:
    out = []
    for v in values:
        out.extend(flat(v) if isinstance(v, list) else [float(v)])
    return out


def stats_table(stats: dict) -> dict:
    """The ranges and image statistics of meta/stats.json, beside the fixed values of the fork."""
    table = {}
    for key, fixed in FORK_STATS.items():
        row = {}
        for kind, value in fixed.items():
            ours = flat(stats[key][kind])
            row[kind] = {"v3_0": ours, "fork": value,
                         "largest_abs_difference": max(abs(a - b) for a, b in zip(ours, value))}
        table[key] = row
    return table


def fetch_dataset(root: Path) -> dict:
    from huggingface_hub import snapshot_download

    data = root / "data" / "pusht"
    snapshot_download(pins07.DATASET["repo"], repo_type="dataset", revision=pins07.DATASET["revision"],
                      local_dir=data)
    files = {name: sha256(data / name) for name in sorted(pins07.DATASET["files"])}
    for name, want in pins07.DATASET["files"].items():
        if want and files[name] != want:
            raise SystemExit(f"[fetch] SHA-256 of {name} is {files[name]}, pins07.py says {want}")
    info = json.loads((data / "meta" / "info.json").read_text())
    if info["total_episodes"] != pins07.DATASET["episodes"] or info["total_frames"] != pins07.DATASET["frames"]:
        raise SystemExit(f"[fetch] info.json: {info['total_episodes']} episodes, {info['total_frames']} frames")
    stats = json.loads((data / "meta" / "stats.json").read_text())
    return {"repo": pins07.DATASET["repo"], "tag": pins07.DATASET["tag"], "revision": pins07.DATASET["revision"],
            "sha256": files, "codebase_version": info["codebase_version"], "fps": info["fps"],
            "total_episodes": info["total_episodes"], "total_frames": info["total_frames"],
            "features": {k: {"dtype": v["dtype"], "shape": v["shape"]} for k, v in info["features"].items()},
            "stats_against_fork": stats_table(stats)}


def video_info(path: Path) -> dict:
    """Codec, pixel format, size and frame count of the first video stream of an MP4 file (PyAV)."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return {"codec": stream.codec_context.name, "pix_fmt": stream.codec_context.pix_fmt,
                "width": stream.width, "height": stream.height, "frames": stream.frames}


def decode(path: Path, count: int):
    """The first COUNT frames of an MP4 file as an RGB uint8 array (PyAV)."""
    import av
    import numpy as np

    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == count:
                break
    return np.stack(frames)


def compare_videos(v30: Path, fork_data: Path) -> dict:
    """The video files of the format v1.5 (the fork part) and v3.0, and the pixel difference of episode 0.

    Episode 0 is the first video of v1.5 and the first frames of the one MP4 file of v3.0."""
    import numpy as np

    files = sorted((fork_data / "videos").glob("*.mp4"))
    first = video_info(files[0])
    old = decode(files[0], first["frames"]).astype(np.int16)
    new = decode(v30, first["frames"]).astype(np.int16)
    diff = np.abs(old - new)
    return {"v1_5": {"files": len(files), "episode_0": first}, "v3_0": {"files": 1, "file_000": video_info(v30)},
            "episode_0_frames": int(old.shape[0]), "mean_abs_pixel_difference": float(diff.mean()),
            "p99_abs_pixel_difference": float(np.percentile(diff, 99)), "max_abs_pixel_difference": int(diff.max())}


def decode_cost(video: Path, samples: int = 200) -> dict:
    """CPU and wall time of one training sample (2 frames, 0.1 s apart) with decode_video_frames_pyav of
    lerobot 0.7: FFmpeg's default number of decoder threads, then one thread (run07.one_decoder_thread)."""
    import os
    import random
    import resource
    import time

    import run07
    from lerobot.datasets import video_utils

    rng = random.Random(0)
    times = [rng.randrange(1, 25640) / 10 for _ in range(samples)]
    out = {"samples": samples, "cores": len(os.sched_getaffinity(0))}
    original = video_utils.av
    try:
        for name in ("default_threads", "one_thread"):
            if name == "one_thread":
                run07.one_decoder_thread()
            start, cpu = time.perf_counter(), resource.getrusage(resource.RUSAGE_SELF)
            for ts in times:
                video_utils.decode_video_frames_pyav(video, [ts - 0.1, ts], 1e-4)
            end = resource.getrusage(resource.RUSAGE_SELF)
            cpu_s = end.ru_utime - cpu.ru_utime + end.ru_stime - cpu.ru_stime
            out[name] = {"wall_ms": 1000 * (time.perf_counter() - start) / samples, "cpu_ms": 1000 * cpu_s / samples}
    finally:
        video_utils.av = original
    return out


def fetch_published() -> dict:
    from huggingface_hub import hf_hub_download

    paths = {name: Path(hf_hub_download(pins07.PUBLISHED["repo"], name, revision=pins07.PUBLISHED["revision"]))
             for name in pins07.PUBLISHED["files"]}
    model = paths["model.safetensors"]
    got = sha256(model)
    if got != pins07.PUBLISHED["model_sha256"] or model.stat().st_size != pins07.PUBLISHED["model_size"]:
        raise SystemExit(f"[fetch] model.safetensors: SHA-256 {got}, {model.stat().st_size} bytes")
    if paths["model.safetensors"].parent != pins07.published_snapshot():
        raise SystemExit(f"[fetch] snapshot folder {model.parent} is not {pins07.published_snapshot()}")
    return {"repo": pins07.PUBLISHED["repo"], "branch": pins07.PUBLISHED["branch"],
            "revision": pins07.PUBLISHED["revision"], "model_sha256": got,
            "sha256": {name: sha256(path) for name, path in sorted(paths.items())}}


def legacy_probe() -> dict:
    """Load the config of the branch v1.1 (the checkpoint of the fork part) with LeRobot 0.7."""
    from lerobot.configs.policies import PreTrainedConfig

    import lerobot.policies  # noqa: F401  (registers the policy types)

    try:
        PreTrainedConfig.from_pretrained(pins07.PUBLISHED["repo"], revision=pins07.LEGACY_REVISION)
    except Exception as error:  # the outcome is the result of the probe
        last = traceback.format_exception_only(type(error), error)[-1].strip()
        return {"revision": pins07.LEGACY_REVISION, "loads": False, "error_type": type(error).__name__,
                "error": last[:600]}
    return {"revision": pins07.LEGACY_REVISION, "loads": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--legacy-probe", action="store_true")
    parser.add_argument("--fork-data", type=Path, help="the DATA_DIR folder lerobot/pusht of the fork part")
    args = parser.parse_args()
    root = pins07.ROOT
    os.environ.setdefault("HF_HOME", str(root / "hf_home"))
    os.environ.setdefault("HF_HUB_CACHE", str(root / "hf_home" / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(root / "hf_home" / "datasets"))
    manifest = {"lerobot": pins07.LEROBOT_VERSION, "dataset": fetch_dataset(root), "published": fetch_published()}
    if args.fork_data is not None:
        manifest["videos"] = compare_videos(root / "data" / "pusht" / VIDEO, args.fork_data)
        manifest["videos"]["decode_cost"] = decode_cost(root / "data" / "pusht" / VIDEO)
    if args.legacy_probe:
        manifest["legacy_probe"] = legacy_probe()
    (root / "FETCH_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
