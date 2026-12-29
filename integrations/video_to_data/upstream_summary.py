"""Collect the outputs of slurms/video_to_data_upstream.sh into results/upstream_gpu.json.

The Slurm script calls this file at its end. It also runs by hand on the output folder of a job:

    python -m integrations.video_to_data.upstream_summary RUN_FOLDER

It needs the standard library only. Each path of the machine becomes a short placeholder in the output.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROGRESS = re.compile(r"training progress: ([\d,]+)/([\d,]+) environment steps \(([\d.]+)%\); ([\d,]+) env steps/s; elapsed ([\d:]+)")


def public(value, run: Path):
    """Take machine paths out of strings, lists and dictionaries."""
    if isinstance(value, dict):
        return {k: public(v, run) for k, v in value.items()}
    if isinstance(value, list):
        return [public(v, run) for v in value]
    if isinstance(value, str):
        for old, new in ((str(run), "$RUN"), (str(REPO), "."), (os.environ.get("IMV_DATA", "\0"), "$IMV_DATA")):
            value = value.replace(old, new)
        return re.sub(r"(?<![\w$.])/(?:[\w.+=-]+/)+[\w.+=-]*", "<path>", value)
    return value


def tests_summary(run: Path) -> dict:
    xml = run / "pytest_flash_chord.xml"
    if not xml.exists():
        return {}
    suite = ET.parse(xml).getroot()
    suite = suite if suite.tag == "testsuite" else suite[0]
    total, failed, errors, skipped = (int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
    reasons: dict[str, int] = {}
    for case in suite.iter("testcase"):
        skip = case.find("skipped")
        if skip is not None:
            reason = skip.get("message", "")[:120]
            reasons[reason] = reasons.get(reason, 0) + 1
    bad = [f"{c.get('classname')}::{c.get('name')}" for c in suite.iter("testcase")
           if c.find("failure") is not None or c.find("error") is not None]
    return {"total": total, "passed": total - failed - errors - skipped, "failed": failed, "errors": errors,
            "skipped": skipped, "seconds": round(float(suite.get("time", 0.0)), 1), "skip_reasons": reasons,
            "failed_names": bad[:40]}


def training_summary(run: Path) -> dict:
    log = run / "train.log"
    if not log.exists():
        return {}
    text = log.read_text(errors="replace")
    out: dict = {}
    progress = PROGRESS.findall(text)
    if progress:
        done, total, percent, rate, elapsed = progress[-1]
        out["last_progress"] = {"steps": int(done.replace(",", "")), "of": int(total.replace(",", "")),
                                "percent": float(percent), "env_steps_per_second": int(rate.replace(",", "")),
                                "elapsed": elapsed}
        rates = [int(p[3].replace(",", "")) for p in progress]
        out["env_steps_per_second_median"] = sorted(rates)[len(rates) // 2]
    compiled = re.findall(r"compiled FlashSAC JAX executables on (\S+) in ([\d.]+)s", text)
    if compiled:
        out["jax_compile_seconds"] = float(compiled[-1][1])
    finished = re.findall(r"completed (\d+) environment steps", text)
    out["completed_steps"] = int(finished[-1]) if finished else None
    out["last_lines"] = [line[:240] for line in text.strip().splitlines()[-4:]]
    folder = run / "sharpa_short"
    if folder.exists():
        out["output_files"] = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())[:40]
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    for name in ("test-exit", "test-seconds", "oracle-exit", "train-exit", "train-seconds", "eval-exit", "eval-seconds",
                 "steps", "worlds"):
        parser.add_argument(f"--{name}", type=int, default=None)
    parser.add_argument("--eval-checkpoint", default=None)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "upstream_gpu.json")
    args = parser.parse_args(argv)
    run = args.run.resolve()
    job = os.environ.get("SLURM_JOB_ID")
    # A later job can run one phase again in the same folder. The numbers of the other phases stay.
    before = json.loads((run / "job.json").read_text()) if (run / "job.json").exists() else {}

    def keep(section: str, **new) -> dict:
        old = {k: v for k, v in before.get(section, {}).items() if k in new or k in ("job_id", "gpu")}
        given = {k: v for k, v in new.items() if v is not None}
        if given:
            given.update({"job_id": job or run.name, "gpu": gpu})  # each phase names the job and the GPU it ran on
        return {**old, **given}

    commit = subprocess.run(["git", "-C", str(REPO / "third_party" / "video_to_data"), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    gpu = (run / "gpu.txt").read_text().strip() if (run / "gpu.txt").exists() else ""
    out = {"run": run.name, "upstream_commit": commit}
    out["flash_chord_tests"] = {**keep("flash_chord_tests", exit_code=args.test_exit, wall_seconds=args.test_seconds),
                                **tests_summary(run)}
    out["oracle_gpu"] = keep("oracle_gpu", exit_code=args.oracle_exit)
    oracle = run / "upstream_oracle_gpu.json"
    if oracle.exists():
        data = json.loads(oracle.read_text())
        out["oracle_gpu"].update({k: data[k] for k in ("device", "fingerprint", "reward_terms")})
    out["flash_sac_short_training"] = {
        **keep("flash_sac_short_training", exit_code=args.train_exit, wall_seconds=args.train_seconds,
               requested_steps=args.steps, worlds=args.worlds),
        **training_summary(run)}
    out["evaluation"] = keep("evaluation", exit_code=args.eval_exit, wall_seconds=args.eval_seconds,
                             checkpoint=args.eval_checkpoint)
    report = run / "evaluation.json"
    if report.exists():
        out["evaluation"]["report"] = json.loads(report.read_text())
    elif (run / "evaluate.log").exists():
        lines = (run / "evaluate.log").read_text(errors="replace").strip().splitlines()
        out["evaluation"]["last_lines"] = [line[:240] for line in lines[-6:]]
    out = public(out, run)
    (run / "job.json").write_text(json.dumps(out, indent=2) + "\n")
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", args.out.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
