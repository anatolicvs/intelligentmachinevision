"""Collect one reproduction run into results/repro_<RUN>.json and print the README tables. Standard library only.

  python summarize.py --run-dir $ANYFLOW_HOME/runs/<RUN>_<JOB> --name <RUN> [--job JOB] [--site-dir DIR]
Inputs in --run-dir: run_*.json (reproduce.py), clip_scores.json (clip_score.py), gpu.csv (nvidia-smi), host.csv (load and RAM).
The output holds no absolute path and no host name.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

import site_clips
import timing

HERE = Path(__file__).resolve().parent


def summarize_prompt(record: dict, clip: dict[str, float]) -> dict:
    runs = record["runs"]
    students = [r for r in runs if r["role"] == "student"]
    measured = [r for r in students if r["repeat"] > 0] or students
    teacher = next((r for r in runs if r["role"] == "teacher"), None)

    def stage(run: dict, name: str) -> float:
        return run["stage_seconds"].get(name, 0.0)

    def mean(values):
        return statistics.fmean(values) if values else None

    student = {
        "runs_measured": len(measured),
        "warmup_generation_seconds": students[0]["generation_seconds"] if len(students) > 1 else None,
        "nfe": measured[0]["nfe"],
        "text_encoding_seconds": mean([stage(r, "text_encoding") for r in measured]),
        "sampling_seconds": mean([stage(r, "sampling_step") for r in measured]),
        "seconds_per_nfe": mean([r["seconds_per_nfe"] for r in measured]),
        "vae_decode_seconds": mean([stage(r, "vae_decode") for r in measured]),
        "generation_seconds": mean([r["generation_seconds"] for r in measured]),
        "peak_allocated_mib": max(r["memory"]["peak_allocated_mib"] for r in measured),
        "peak_reserved_mib": max(r["memory"]["peak_reserved_mib"] for r in measured),
        "same_frames_in_measured_runs": len({r["frames_sha256"] for r in measured}) == 1,
        "clip_score": clip.get(measured[0]["run"]),
        "call": measured[0]["call"],
    }
    out = {"prompt_index": record["prompt_index"], "prompt_name": record["prompt_name"], "seed": record["seed"],
           "gpu": record["gpu"], "memory_after_load_mib": record["memory_after_load"]["allocated_mib"],
           "student": student}
    if teacher is not None:
        out["teacher"] = {
            "nfe": teacher["nfe"],
            "text_encoding_seconds": stage(teacher, "text_encoding"),
            "sampling_seconds": stage(teacher, "sampling_step"),
            "seconds_per_nfe": teacher["seconds_per_nfe"],
            "vae_decode_seconds": stage(teacher, "vae_decode"),
            "generation_seconds": teacher["generation_seconds"],
            "peak_allocated_mib": teacher["memory"]["peak_allocated_mib"],
            "clip_score": clip.get(teacher["run"]),
            "call": teacher["call"],
        }
        out["speedup_generation"] = teacher["generation_seconds"] / student["generation_seconds"]
        out["speedup_sampling"] = stage(teacher, "sampling_step") / student["sampling_seconds"]
    return out


def summarize_site(site_dir: Path) -> dict:
    manifest = json.loads((site_dir / "manifest.json").read_text())
    records = [json.loads((site_dir / f"{c['id']}.json").read_text()) for c in manifest["clips"]]
    return {
        "clips": len(records),
        "scenes": sorted({c["scene"] for c in manifest["clips"]}),
        "conditions": sorted({c["condition"] for c in manifest["clips"]}),
        "generation_seconds_mean": statistics.fmean(r["generation_seconds"] for r in records),
        "wall_seconds_mean": statistics.fmean(r["wall_seconds"] for r in records),
        "peak_allocated_mib_max": max(r["peak_allocated_mib"] for r in records),
        "batch_size": max(r.get("batch_size", 1) for r in records),
        "generator": manifest["generator"],
    }


def summarize_batch_pilot(run_dir: Path, gpus: int) -> list[dict]:
    """One row for each folder pilot_b<B>: clips per hour for one GPU and for the node, peak memory, or the OOM record."""
    rows = []
    for folder in sorted(run_dir.glob("pilot_b*"), key=lambda f: int(f.name[len("pilot_b"):])):
        oom = sorted(folder.glob("oom_b*.json"))
        records = [json.loads(p.read_text()) for p in folder.glob("*.json")
                   if p.name not in ("generator.json", "manifest.json") and not p.name.startswith("oom_")]
        if records:
            row = site_clips.batch_throughput(records, gpus=gpus)
        else:
            row = {"batch_size": int(folder.name[len("pilot_b"):])}
        if oom:
            row["out_of_memory"] = json.loads(oom[0].read_text())
        rows.append(row)
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--job", default=None)
    p.add_argument("--site-dir", type=Path, default=None)
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--gpus", type=int, default=4, help="GPUs of the node, for clips per hour of the node")
    args = p.parse_args(argv)

    clip_file = args.run_dir / "clip_scores.json"
    clip = {s["run"]: s["clip_score"] for s in json.loads(clip_file.read_text())["scores"]} if clip_file.exists() else {}
    prompts = [summarize_prompt(json.loads(f.read_text()), clip) for f in sorted(args.run_dir.glob("run_*.json"))]
    out = {"run": args.name, "job": args.job, "slurm_cpus_on_node": os.environ.get("SLURM_CPUS_ON_NODE"), "prompts": prompts}
    gpu_csv = args.run_dir / "gpu.csv"
    if gpu_csv.exists():
        out["nvidia_smi"] = {str(k): v for k, v in timing.parse_nvidia_smi_csv(gpu_csv.read_text()).items()}
    if any(args.run_dir.glob("pilot_b*")):
        out["batch_pilot"] = summarize_batch_pilot(args.run_dir, gpus=args.gpus)
        logs = args.run_dir / "pilot_logs"
        if (logs / "gpu.csv").exists():
            out["batch_pilot_nvidia_smi"] = {str(k): v for k, v in timing.parse_nvidia_smi_csv((logs / "gpu.csv").read_text()).items()}
        if (logs / "host.csv").exists():
            out["batch_pilot_host"] = timing.parse_host_csv((logs / "host.csv").read_text())
    if (args.run_dir / "host.csv").exists():
        out["host"] = timing.parse_host_csv((args.run_dir / "host.csv").read_text())
    if args.site_dir is not None and (args.site_dir / "manifest.json").exists():
        out["site_clips"] = summarize_site(args.site_dir)
        site_csv = args.site_dir / "gpu.csv"
        if site_csv.exists():
            out["site_clips"]["nvidia_smi"] = {str(k): v for k, v in timing.parse_nvidia_smi_csv(site_csv.read_text()).items()}
        if (args.site_dir / "host.csv").exists():
            out["site_clips"]["host"] = timing.parse_host_csv((args.site_dir / "host.csv").read_text())
    args.results.mkdir(parents=True, exist_ok=True)
    path = args.results / f"repro_{args.name}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[summarize] wrote {path.name}")

    def fmt(value):
        return "n/a" if value is None else f"{value:.2f}"

    print("| Prompt | Student s (4 NFE) | Teacher s | Speed-up | Student CLIP | Teacher CLIP | Peak MiB student / teacher |")
    print("|---|---|---|---|---|---|---|")
    for row in prompts:
        s, t = row["student"], row.get("teacher")
        if t is None:
            print(f"| {row['prompt_index']} | {s['generation_seconds']:.1f} | | | {fmt(s['clip_score'])} | | {s['peak_allocated_mib']:.0f} |")
            continue
        print(f"| {row['prompt_index']} {row['prompt_name']} | {s['generation_seconds']:.1f} | {t['generation_seconds']:.1f} "
              f"| {row['speedup_generation']:.1f} | {fmt(s['clip_score'])} | {fmt(t['clip_score'])} "
              f"| {s['peak_allocated_mib']:.0f} / {t['peak_allocated_mib']:.0f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
