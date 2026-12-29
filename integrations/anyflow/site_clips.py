"""Construction-site clips from the AnyFlow 2.0 4-step Wan2.1 student, with a JSON manifest.

The prompt list is site_prompts.json: each scene with each condition and each seed gives one clip.
The manifest (format "anyflow-site-clips/1") is the input contract of a later synthetic-stream source:
see the section "Site clips" of README.md.

  python site_clips.py list                                   # the expanded prompts, no GPU
  python site_clips.py generate --models M --out DIR --shard 0 --num-shards 4 --batch-size 8   # one GPU, every 4th clip
  python site_clips.py merge --out DIR                        # manifest.json from the clip records
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC_FILE = HERE / "site_prompts.json"
FORMAT = "anyflow-site-clips/1"
SPEC_FORMAT = "anyflow-site-prompts/1"
_ID = re.compile(r"^[a-z0-9_]+$")
CLIP_KEYS = ("id", "file", "scene", "condition", "prompt", "seed", "steps", "guidance_scale", "height", "width",
             "num_frames", "fps", "sha256")


def load_spec(path: Path = SPEC_FILE) -> dict:
    spec = json.loads(Path(path).read_text())
    if spec.get("format") != SPEC_FORMAT:
        raise ValueError(f"{path}: format must be {SPEC_FORMAT!r}")
    for group in ("scenes", "conditions"):
        ids = [item["id"] for item in spec[group]]
        if len(ids) != len(set(ids)) or not all(_ID.match(i) for i in ids):
            raise ValueError(f"{path}: {group} ids must be unique and match {_ID.pattern}")
    return spec


def expand_prompts(spec: dict, seeds: list[int] | None = None) -> list[dict]:
    """Scene x condition x seed, in this order. Prompt = scene text, condition text, camera text."""
    seeds = list(spec["seeds"] if seeds is None else seeds)
    if len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be unique")
    items = []
    for scene in spec["scenes"]:
        for condition in spec["conditions"]:
            prompt = " ".join(part.strip() for part in (scene["text"], condition["text"], spec.get("camera", "")) if part.strip())
            for seed in seeds:
                items.append({
                    "id": f"{scene['id']}__{condition['id']}__s{seed}",
                    "scene": scene["id"],
                    "condition": condition["id"],
                    "prompt": prompt,
                    "seed": int(seed),
                })
    return items


def shard(items: list, index: int, count: int) -> list:
    if not 0 <= index < count:
        raise ValueError(f"shard index {index} is not in [0, {count})")
    return items[index::count]


def batches(items: list, size: int) -> list[list]:
    """Consecutive groups of `size` items; the last group can be smaller."""
    if size < 1:
        raise ValueError("batch size must be at least 1")
    return [items[i:i + size] for i in range(0, len(items), size)]


def batch_throughput(records: list[dict], gpus: int = 1) -> dict:
    """Clips per hour from clip records of one GPU. The first batch warms up the kernels and is left out."""
    by_batch: dict[int, dict] = {}
    for r in records:
        by_batch.setdefault(r["batch_index"], r)
    timed = [by_batch[i] for i in sorted(by_batch) if i > 0] or [by_batch[i] for i in sorted(by_batch)]
    clips = sum(r["batch_clips"] for r in timed)
    seconds = sum(r["batch_generation_seconds"] for r in timed)
    per_gpu = 3600.0 * clips / seconds
    return {
        "batch_size": max(r["batch_size"] for r in records),
        "clips_timed": clips,
        "seconds_timed": seconds,
        "seconds_per_clip": seconds / clips,
        "clips_per_hour_gpu": per_gpu,
        "clips_per_hour_node": per_gpu * gpus,
        "peak_allocated_mib": max(r["peak_allocated_mib"] for r in records),
    }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_manifest(manifest: dict, root: Path | None = None) -> None:
    """Raise ValueError for a manifest that breaks the contract. With `root`, also check each file and its hash."""
    if manifest.get("format") != FORMAT:
        raise ValueError(f"format must be {FORMAT!r}")
    for key in ("generator", "clips"):
        if key not in manifest:
            raise ValueError(f"missing key {key!r}")
    ids = set()
    for clip in manifest["clips"]:
        missing = [k for k in CLIP_KEYS if k not in clip]
        if missing:
            raise ValueError(f"clip {clip.get('id')!r} misses {missing}")
        if clip["id"] in ids:
            raise ValueError(f"duplicate clip id {clip['id']!r}")
        ids.add(clip["id"])
        if Path(clip["file"]).is_absolute() or ".." in Path(clip["file"]).parts:
            raise ValueError(f"clip file must be a path inside the manifest folder: {clip['file']!r}")
        if root is not None:
            path = Path(root) / clip["file"]
            if not path.is_file():
                raise ValueError(f"missing file {path}")
            if sha256_bytes(path.read_bytes()) != clip["sha256"]:
                raise ValueError(f"hash mismatch for {path}")


def write_manifest(out_dir: Path, generator: dict, clips: list[dict], prompt_spec: dict | None = None) -> Path:
    """Write out_dir/manifest.json (clips sorted by id) after a check of each file. Returns the path."""
    manifest = {"format": FORMAT, "generator": generator, "clips": sorted(clips, key=lambda c: c["id"])}
    if prompt_spec is not None:
        manifest["prompt_spec"] = prompt_spec
    validate_manifest(manifest, root=out_dir)
    path = Path(out_dir) / "manifest.json"
    partial = path.with_suffix(".json.partial")
    partial.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(partial, path)
    return path


def load_manifest(path: Path, check_files: bool = True) -> dict:
    """The consumer side of the contract: read and validate a manifest. File paths stay relative to its folder."""
    path = Path(path)
    manifest = json.loads(path.read_text())
    validate_manifest(manifest, root=path.parent if check_files else None)
    return manifest


def generator_info(models: Path, merge_lora: bool) -> dict:
    import diffusers
    import torch

    sys.path.insert(0, str(HERE))
    import wan_anyflow as wa

    revisions = json.loads((models / "REVISIONS.json").read_text())
    lora_path = models / "AnyFlow2-LoRA-Collections" / wa.LORA_RELPATH
    return {
        "method": "AnyFlow 2.0 flow-map student, 4 steps",
        "code": {"repo": "https://github.com/NVlabs/AnyFlow", "commit": os.environ.get("ANYFLOW_COMMIT", "unknown")},
        "base_model": {k: revisions["Wan2.1-T2V-14B-Diffusers"][k] for k in ("repo", "revision")},
        "lora": {**{k: revisions["AnyFlow2-LoRA-Collections"][k] for k in ("repo", "revision")},
                 "file": wa.LORA_RELPATH, "sha256": wa.sha256_file(lora_path), "merged": merge_lora},
        "scheduler": {"class": "FlowMapDiscreteScheduler", "shift": 10.0, "final_step_size_scale": 0.3},
        "dtype": "bfloat16",
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
    }


def cmd_generate(args) -> int:
    import torch

    sys.path.insert(0, str(HERE))
    import timing
    import wan_anyflow as wa

    spec = load_spec(args.spec)
    items = shard(expand_prompts(spec, args.seeds), args.shard, args.num_shards)
    args.out.mkdir(parents=True, exist_ok=True)
    pipe = wa.load_student(args.models / "Wan2.1-T2V-14B-Diffusers", args.models / "AnyFlow2-LoRA-Collections" / wa.LORA_RELPATH,
                           merge_lora=bool(args.merge_lora))
    if args.shard == 0:
        (args.out / "generator.json").write_text(json.dumps(generator_info(args.models, bool(args.merge_lora)), indent=2) + "\n")
    call = dict(wa.STUDENT_DEFAULTS, num_frames=args.num_frames)
    if args.limit is not None:
        items = items[:args.limit]
    for batch_index, group in enumerate(batches(items, args.batch_size)):
        timer = timing.StageTimer(f"site_b{args.batch_size}_{batch_index}", sync=wa.cuda_sync)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            videos = wa.generate_batch(pipe, [i["prompt"] for i in group], [i["seed"] for i in group], timer, **call)
        except torch.cuda.OutOfMemoryError:
            peak = wa.memory_snapshot()["peak_allocated_mib"]
            (args.out / f"oom_b{args.batch_size}.json").write_text(json.dumps(
                {"batch_size": args.batch_size, "batch_index": batch_index, "peak_allocated_mib": peak}, indent=2) + "\n")
            print(f"[site_clips] batch size {args.batch_size}: out of GPU memory at {peak:.0f} MiB", flush=True)
            return 3
        summary = timing.summarize_run(timer.events)
        peak = wa.memory_snapshot()["peak_allocated_mib"]
        for item, frames in zip(group, videos):
            video = args.out / f"{item['id']}.mp4"
            if video.exists():
                video.unlink()
            wa.write_video(frames, video, timer)
            record = {
                **item,
                "file": video.name,
                "steps": call["num_inference_steps"],
                "guidance_scale": call["guidance_scale"],
                "height": call["height"],
                "width": call["width"],
                "num_frames": int(frames.shape[0]),
                "fps": wa.FPS,
                "sha256": wa.sha256_file(video),
                "generation_seconds": summary["generation_seconds"] / len(group),
                "wall_seconds": (time.perf_counter() - start) / len(group),
                "peak_allocated_mib": peak,
                "batch_size": args.batch_size,
                "batch_index": batch_index,
                "batch_clips": len(group),
                "batch_generation_seconds": summary["generation_seconds"],
            }
            (args.out / f"{item['id']}.json").write_text(json.dumps(record, indent=2) + "\n")
        print(f"[site_clips] batch {batch_index} ({len(group)} clips): {summary['generation_seconds']:.1f} s, "
              f"peak {peak:.0f} MiB", flush=True)
    return 0


def cmd_merge(args) -> int:
    generator = json.loads((args.out / "generator.json").read_text())
    clips = [json.loads(p.read_text()) for p in sorted(args.out.glob("*.json"))
             if p.name not in ("generator.json", "manifest.json") and not p.name.startswith("oom_")]
    expected = {item["id"] for item in expand_prompts(load_spec(args.spec), args.seeds)}
    found = {clip["id"] for clip in clips}
    if found != expected:
        raise SystemExit(f"[site_clips] clip records differ from the prompt list: missing {sorted(expected - found)}, extra {sorted(found - expected)}")
    spec_bytes = Path(args.spec).read_bytes()
    path = write_manifest(args.out, generator, clips, prompt_spec={"file": Path(args.spec).name, "sha256": sha256_bytes(spec_bytes)})
    print(f"[site_clips] wrote {path}: {len(clips)} clips")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("list", "generate", "merge"):
        s = sub.add_parser(name)
        s.add_argument("--spec", type=Path, default=SPEC_FILE)
        s.add_argument("--seeds", type=int, nargs="+", default=None, help="override of the seeds of the spec")
        if name in ("generate", "merge"):
            s.add_argument("--out", type=Path, required=True)
        if name == "generate":
            s.add_argument("--models", type=Path, required=True)
            s.add_argument("--shard", type=int, default=0)
            s.add_argument("--num-shards", type=int, default=1)
            s.add_argument("--num-frames", type=int, default=81)
            s.add_argument("--merge-lora", type=int, default=1)
            s.add_argument("--batch-size", type=int, default=1, help="clips in one pipeline call")
            s.add_argument("--limit", type=int, default=None, help="only the first N clips of the shard (pilots)")
    args = p.parse_args(argv)
    if args.command == "list":
        for item in expand_prompts(load_spec(args.spec), args.seeds):
            print(json.dumps(item))
        return 0
    return cmd_generate(args) if args.command == "generate" else cmd_merge(args)


if __name__ == "__main__":
    raise SystemExit(main())
