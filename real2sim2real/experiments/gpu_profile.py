"""What the GPU did in two stages of this folder, on each GPU type: one table, and one MLflow run for each job.

    python -m real2sim2real.experiments.gpu_profile

Reads the summaries that real2sim2real/slurms/r2s_gpu_profile.sh wrote to results/gpu_profile/<job>/. Writes
results/gpu_profile.json and, for integrations/mlflow_tracking, event files to $TENSORBOARD_ROOT/real2sim2real/.
Needs torch with tensorboard, for example the environment of real2sim2real/envs/gsplat.sh.
"""
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RAW = HERE / "results" / "gpu_profile"
READ = {    # metric -> (unit, how to read it)
    "fit_seconds": ("s", "Time of the 7,000 training steps of the 3D Gaussians."),
    "psnr_db": ("dB", "Image quality on the hidden views. Equal values say that each GPU did the same work."),
    "answer_ms_p50": ("ms", "Half of the 30 answers of the policy come within this time."),
    "answer_ms_p95": ("ms", "95 of 100 answers come within this time."),
    "gpu_busy_percent": ("%", "Share of the time in which at least one kernel ran on the GPU. The rest is waiting for the processor."),
    "copy_megabytes": ("MB", "Data copied between the memory of the processor and the memory of the GPU."),
    "top_kernel_percent": ("%", "Share of the busy time in the kernel that took the most time. The row names the kernel."),
    "compute_percent_of_peak": ("%", "Nsight Compute: work of the compute units while this kernel runs, in percent of their peak rate."),
    "memory_percent_of_peak": ("%", "Nsight Compute: traffic of the GPU memory while this kernel runs, in percent of its peak rate."),
}


def repeat(folder: Path, workload: str, k: int) -> dict:
    """The numbers of one run: from the program itself and from Nsight Systems."""
    seen = json.loads((folder / f"{workload}_{k}.json").read_text())
    said = json.loads((folder / f"{workload}_{k}.result.json").read_text())
    common = {"gpu_busy_percent": 100 * seen["busy"], "copy_megabytes": seen["copies"]["megabytes"]}
    if workload == "policy":
        return {"answer_ms_p50": said["p50_ms"], "answer_ms_p95": said["p95_ms"]} | common
    return {"fit_seconds": said["runs"][0]["fit_seconds"], "psnr_db": said["runs"][0]["psnr_mean"]} | common | {
        "top_kernel_percent": 100 * seen["kernels"][0]["share_of_busy"], "kernel": seen["kernels"][0]["name"]}


def rows(folder: Path) -> list[dict]:
    """One row for each workload and metric of a job: mean, smallest and largest value of its repeats."""
    gpu, out = json.loads((folder / "machine.json").read_text())["gpu"], []

    def row(workload, metric, values, file, kernel=None):
        out.append({"workload": workload, "gpu": gpu, "metric": metric, "unit": READ[metric][0],
                    "mean": round(sum(values) / len(values), 3), "min": round(min(values), 3), "max": round(max(values), 3),
                    "repeats": len(values), "values": [round(v, 3) for v in values], "job": folder.name,
                    "raw": f"results/gpu_profile/{folder.name}/{file}"} | ({"kernel": kernel} if kernel else {}))

    for workload in ("splat", "policy"):
        runs = [repeat(folder, workload, k) for k in (1, 2, 3) if (folder / f"{workload}_{k}.json").is_file()]
        for metric in [m for m in runs[0] if m != "kernel"] if runs else []:
            row(workload, metric, [r[metric] for r in runs], f"{workload}_*.json", runs[0]["kernel"] if metric == "top_kernel_percent" else None)
    calls = json.loads(file.read_text()) if (file := folder / "splat_kernel.json").is_file() else []      # Nsight Compute, 5 calls
    for kernel in sorted({c["kernel"] for c in calls}):
        for metric in ("compute_percent_of_peak", "memory_percent_of_peak"):
            row("splat", metric, [c[metric] for c in calls if c["kernel"] == kernel], "splat_kernel.json", kernel)
    return out


def conditions(folder: Path) -> dict:
    """What every job of the stage `splat` shares: the scene, the training and the versions."""
    machine, run = (json.loads((folder / name).read_text()) for name in ("machine.json", "splat_1.result.json"))
    return {k: run[k] for k in ("scene", "frames", "image", "steps")} | {k: machine[k].split("+")[0] for k in ("torch", "gsplat")}


def events(folder: Path, table: list[dict], root: Path) -> None:
    """The same numbers as scalars, one step for each repeat, and the machine as settings."""
    from torch.utils.tensorboard import SummaryWriter
    machine = json.loads((folder / "machine.json").read_text())
    run = root / "real2sim2real" / f"gpu_profile_{re.sub(r'[^A-Za-z0-9]+', '-', machine['gpu'])}_{folder.name}"
    if run.exists():
        return
    with SummaryWriter(str(run)) as tb:
        tb.add_text("hparams", json.dumps(machine | {f"nsight_{f.stem.split('_')[0]}": f.read_text().strip() for f in folder.glob("*_nsight.txt")}))
        for r in table:
            for k, value in enumerate(r["values"], 1):
                tb.add_scalar(f"{r['workload']}/{r['metric']}" + (f"/{r['kernel']}" if "peak" in r["metric"] else ""), value, k)


if __name__ == "__main__":
    table = []
    board = Path(os.environ.get("TENSORBOARD_ROOT") or Path(os.environ.get("IMV_DATA", Path.home() / "imv_data")) / "tensorboard")
    folders = sorted(p for p in RAW.iterdir() if (p / "machine.json").is_file())
    shared = conditions(folders[0])
    if any(conditions(f) != shared for f in folders):
        raise SystemExit("the jobs differ in the scene, the training or the versions: do not compare them")
    for folder in folders:
        table += (mine := rows(folder))
        events(folder, mine, board)
    how = {metric: {"unit": unit, "read": text} for metric, (unit, text) in READ.items()}
    (HERE / "results" / "gpu_profile.json").write_text(json.dumps({"how_to_read": how, "splat_conditions": shared, "rows": table}, indent=1) + "\n")
    for r in table:
        print(f"{r['workload']:7}{r['gpu']:24}{r['metric']:25}{r['mean']:9.2f} {r['unit']:3}({r['min']:.2f} to {r['max']:.2f}, {r['repeats']} values) {r.get('kernel', '')}")
