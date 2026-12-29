"""Collect the results of the proof runs into imitation_learning/kaggle/proof/proof.json (ours).

    python imitation_learning/kaggle/collect_proof.py --bc RUN/il_out/bc_dagger_results.json \\
        --vla JOB=FOLDER [--vla JOB=FOLDER ...] --record SAMPLES/record_report.json \\
        --notebook NAME=RUN/vla_out/vla_results.json

--vla takes the Slurm job number and the folder that slurms/kaggle_imitation.sh wrote for it.
The output holds no path of the machine and no host name: each run is named by its job number and its GPU type.
With the default --out, the tool also writes the two proof tables of README.md, between their marker lines.
The model card (build_model_card.py) takes the cost on a 16 GB GPU and the repeated tests from the same file.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEEP = ("mode", "task", "source", "data", "gpu", "gpu_memory_gb", "cap_gb", "dtype", "torch", "denoising_steps", "frames",
        "batch", "load_seconds", "first_chunk_seconds", "chunk_seconds", "test_seconds", "peak_allocated_gb",
        "peak_reserved_gb", "peak_ram_gb", "out_of_memory", "tolerance", "pass", "heldout", "difference_to_reference",
        "errors_against_demonstration", "comparison")


def brief(result: dict, job: str) -> dict:
    row = {"slurm_job": job, **{key: result[key] for key in KEEP if key in result}}
    if "reference" in result:
        row["reference_gpu"] = result["reference"]["gpu"]
    return row


def gpu_label(run: dict) -> str:
    limit = f", limit {run['cap_gb']:.0f} GB" if run.get("cap_gb") else ""
    return f"{run['gpu']}, {run['gpu_memory_gb']:.0f} GB{limit}"


def samples_table(proof: dict) -> str:
    """The runs of the mode samples, and each run that ran out of memory, as a Markdown table."""
    lines = ["| GPU | Slurm job | Task | Number format | Peak GPU memory | Peak main memory | Load | 8 chunks | Mean difference | Largest difference | Test |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for run in proof["vla_runs"]:
        head = f"| {gpu_label(run)} | {run['slurm_job']} | {run['task']} | {run['dtype']} |"
        if run.get("out_of_memory"):
            lines.append(f"{head} out of memory at {run['peak_allocated_gb']:.2f} GB | {run['peak_ram_gb']:.1f} GB | | | | | does not fit |")
        elif run["mode"] == "samples":
            diff = run["difference_to_reference"]
            lines.append(f"{head} {run['peak_allocated_gb']:.2f} GB | {run['peak_ram_gb']:.1f} GB | {run['load_seconds']:.0f} s | "
                         f"{run['chunk_seconds']:.2f} s | {diff['mean']:.4f} | {diff['max']:.3f} | {'passed' if run['pass'] else 'failed'} |")
    return "\n".join(lines)


def heldout_table(proof: dict) -> str:
    """The runs of the mode heldout as a Markdown table, with the notebook runs of that mode."""
    lines = ["| GPU | Run | Task | Frames | Time of the test | Peak GPU memory | Force error, this run | Force error, repository | Largest relative difference of an error | All 9 errors in the interval |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    runs = [(f"Slurm job {run['slurm_job']}", run) for run in proof["vla_runs"]]
    runs += [(f"notebook, {name}", run) for name, run in proof.get("vla_notebook_runs", {}).items()]
    for label, run in runs:
        if run["mode"] != "heldout" or "comparison" not in run:
            continue
        force, comparison = run["comparison"]["errors"]["force"], run["comparison"]
        lines.append(f"| {gpu_label(run)} | {label} | {run['task']} | {run['heldout']['tested_frames']} | {run['test_seconds'] / 60:.1f} min | "
                     f"{run['peak_allocated_gb']:.2f} GB | {force['this_run']:.3f} N | {force['repository']:.3f} N | "
                     f"{100 * comparison['largest_relative_difference']:.2f} % | {'yes' if comparison['all_inside_interval'] else 'no'} |")
    return "\n".join(lines)


def readme_with_tables(readme: str, proof: dict) -> str:
    """The README with the two proof tables between their marker lines."""
    for name, table in (("samples", samples_table(proof)), ("heldout", heldout_table(proof))):
        start, end = f"<!-- proof:{name} -->", f"<!-- /proof:{name} -->"
        head, rest = readme.split(start, 1)
        readme = f"{head}{start}\n{table}\n{end}{rest.split(end, 1)[1]}"
    return readme


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bc", type=Path, help="results file of the BC against DAgger notebook")
    parser.add_argument("--bc-kaggle", type=Path, help="the same file from a run with the Python and NumPy of the Kaggle image")
    parser.add_argument("--vla", action="append", default=[], metavar="JOB=FOLDER")
    parser.add_argument("--record", type=Path, help="record_report.json of record_vla_samples.py")
    parser.add_argument("--read", action="append", default=[], metavar="NAME=JSON",
                        help="a fact that a person read from a log or an executed notebook, with its source")
    parser.add_argument("--notebook", action="append", default=[], metavar="NAME=FILE",
                        help="results file that an executed notebook wrote")
    parser.add_argument("--out", type=Path, default=HERE / "proof" / "proof.json")
    args = parser.parse_args()

    proof = json.loads(args.out.read_text()) if args.out.exists() else {}
    proof["collected"] = datetime.date.today().isoformat()
    for key, path in (("bc_dagger_notebook", args.bc), ("bc_dagger_notebook_kaggle_versions", args.bc_kaggle)):
        if path:
            result = json.loads(path.read_text())
            proof[key] = {"run": "headless with jupyter nbconvert, in an empty folder", **result["meta"],
                          "comparison": result["comparison"], "reproduced": result["reproduced"],
                          "repository_file": "imitation_learning/tutorials/icml2018_il/figures/compounding_error.json"}
    if args.record:
        proof["vla_samples_record"] = json.loads(args.record.read_text())
    runs = {(row["slurm_job"], row["mode"], row["task"], row.get("dtype")): row for row in proof.get("vla_runs", [])}
    for item in args.vla:
        job, folder = item.split("=", 1)
        for path in sorted(Path(folder).glob("*.json")):
            row = brief(json.loads(path.read_text()), job)
            runs[(job, row["mode"], row["task"], row.get("dtype"))] = row
    proof["vla_runs"] = [runs[key] for key in sorted(runs, key=str)]
    notebooks = proof.get("vla_notebook_runs", {})
    for item in args.notebook:
        name, path = item.split("=", 1)
        notebooks[name] = brief(json.loads(Path(path).read_text()), name)
    if notebooks:
        proof["vla_notebook_runs"] = notebooks
    for item in args.read:
        name, value = item.split("=", 1)
        proof.setdefault("read_from_logs", {})[name] = json.loads(value)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(proof, indent=1) + "\n")
    readme = HERE / "README.md"
    if args.out == HERE / "proof" / "proof.json" and readme.exists():
        readme.write_text(readme_with_tables(readme.read_text(), proof))
    print(f"[collect_proof] {args.out.name}: {len(proof['vla_runs'])} VLA runs, keys {sorted(proof)}")


if __name__ == "__main__":
    main()
