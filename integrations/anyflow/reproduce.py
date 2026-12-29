"""Headless reproduction of the AnyFlow 2.0 Wan2.1 demo on one GPU: the 4-step student and the teacher, timed.

One process takes one prompt of the AnyFlow validation file and one seed. It loads the student and the teacher once,
then runs:
  1. the student `--student-runs` times (run 0 warms up the CUDA kernels; the later runs are the measurement),
  2. the teacher once, with the default arguments of diffusers.WanPipeline, on the same prompt and seed.
Each run prints ANYFLOW_TIME lines (timing.py), writes an MP4 and adds one record to run.json in --out.

  python integrations/anyflow/reproduce.py --models $ANYFLOW_HOME/models --prompt-index 8 --seed 1 --out DIR
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import timing  # noqa: E402
import wan_anyflow as wa  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", type=Path, required=True, help="folder with Wan2.1-T2V-14B-Diffusers/ and AnyFlow2-LoRA-Collections/")
    p.add_argument("--prompt-index", type=int, default=8, help="index into assets/validation/wan/eval_caption_t2v.json; demo.py uses 8")
    p.add_argument("--seed", type=int, default=1, help="demo.py and the Space use seed 1")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--student-runs", type=int, default=3, help="run 0 is the warm-up")
    p.add_argument("--teacher", type=int, default=1, help="1: run the teacher; 0: student only")
    p.add_argument("--teacher-steps", type=int, default=None, help="override of the teacher step count (smoke runs only)")
    p.add_argument("--num-frames", type=int, default=wa.STUDENT_DEFAULTS["num_frames"], help="smoke runs use fewer frames")
    p.add_argument("--merge-lora", type=int, default=1)
    return p.parse_args(argv)


def main(argv=None) -> int:
    import torch

    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(wa.PROMPT_FILE.read_text())
    entry = prompts[args.prompt_index]
    tag = f"p{args.prompt_index:02d}_s{args.seed}"
    record_path = args.out / f"run_{tag}.json"
    record = {
        "prompt_index": args.prompt_index,
        "prompt_name": entry["name"],
        "prompt": entry["prompt"],
        "seed": args.seed,
        "merge_lora": bool(args.merge_lora),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0),
        "runs": [],
    }

    def save() -> None:
        record_path.write_text(json.dumps(record, indent=2) + "\n")

    t0 = time.perf_counter()
    student = wa.load_student(args.models / "Wan2.1-T2V-14B-Diffusers", args.models / "AnyFlow2-LoRA-Collections" / wa.LORA_RELPATH, merge_lora=bool(args.merge_lora))
    record["load_seconds_student"] = time.perf_counter() - t0
    teacher = None
    if args.teacher:
        t0 = time.perf_counter()
        teacher = wa.load_teacher(args.models / "Wan2.1-T2V-14B-Diffusers", student)
        record["load_seconds_teacher"] = time.perf_counter() - t0
    record["memory_after_load"] = wa.memory_snapshot()
    save()

    student_kwargs = dict(wa.STUDENT_DEFAULTS, num_frames=args.num_frames)
    jobs = [("student", student, student_kwargs, i) for i in range(args.student_runs)]
    if teacher is not None:
        teacher_kwargs = dict(wa.teacher_defaults(), num_frames=args.num_frames)
        if args.teacher_steps is not None:
            teacher_kwargs["num_inference_steps"] = args.teacher_steps
        jobs.append(("teacher", teacher, teacher_kwargs, 0))

    for role, pipe, kwargs, repeat in jobs:
        run_id = f"{role}_{tag}_r{repeat}"
        timer = timing.StageTimer(run_id, sync=wa.cuda_sync)
        torch.cuda.reset_peak_memory_stats()
        frames = wa.generate(pipe, entry["prompt"], args.seed, timer, **kwargs)
        memory = wa.memory_snapshot()
        video = args.out / f"{run_id}.mp4"
        wa.write_video(frames, video, timer)
        summary = timing.summarize_run(timer.events)
        record["runs"].append({
            "run": run_id,
            "role": role,
            "repeat": repeat,
            "call": kwargs,
            "video": video.name,
            "frames_sha256": wa.frames_sha256(frames),
            "frames_shape": list(frames.shape),
            "memory": memory,
            **summary,
        })
        save()
        print(f"[reproduce] {run_id}: {summary['nfe']} NFE, generation {summary['generation_seconds']:.1f} s, "
              f"peak {memory['peak_allocated_mib']:.0f} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
