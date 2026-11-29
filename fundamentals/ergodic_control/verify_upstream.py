"""Runs the six upstream notebooks of third_party/ergodic-control-sandbox headless, and reports pass or fail.

The notebooks are GPL-3.0. This runner executes them unchanged. It copies nothing into this repository:
the executed copies and the report go to a directory outside the repository.

Run (the venv is outside the repository, see README.md section 4):
    "${IMV_DATA:-$HOME/imv_data}/ergodic/venv/bin/python" -m fundamentals.ergodic_control.verify_upstream

Output: OUT/report.json, OUT/<notebook>.executed.ipynb, and a table on stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SRC = REPO_ROOT / "third_party" / "ergodic-control-sandbox" / "notebooks"
DEFAULT_OUT = Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "ergodic" / "runs"
NOTEBOOKS = [
    "ergodic_metric",
    "smc_ergodic_control",
    "ilqr_ergodic_control",
    "hedac_ergodic_control",
    "kernel_ergodic_control",
    "kernel_ergodic_control_SO3",
]
NETWORK_PROBE = "https://raw.githubusercontent.com"


def network_available(timeout: float = 10.0) -> bool:
    """True if this node reaches the host that the HEDAC notebook downloads its target image from."""
    import urllib.request  # noqa: PLC0415

    try:
        urllib.request.urlopen(urllib.request.Request(NETWORK_PROBE, method="HEAD"), timeout=timeout)
        return True
    except Exception:  # noqa: BLE001  (any failure means "no network" for this report)
        return False


def run_notebook(path: Path, workdir: Path, timeout: int) -> dict:
    """Executes one notebook in `workdir`. Returns the status, the runtime and the first error."""
    import nbformat  # noqa: PLC0415
    from nbclient import NotebookClient  # noqa: PLC0415

    workdir.mkdir(parents=True, exist_ok=True)
    nb = nbformat.read(str(path), as_version=4)
    code_cells = [i for i, c in enumerate(nb.cells) if c.cell_type == "code" and c.source.strip()]
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3", allow_errors=True,
                            resources={"metadata": {"path": str(workdir)}})
    start = time.time()
    crash = None
    try:
        client.execute()
    except Exception as exc:  # noqa: BLE001  (a dead kernel or a cell timeout)
        crash = f"{type(exc).__name__}: {str(exc)[:300]}"
    seconds = time.time() - start

    errors = []
    for i, cell in enumerate(nb.cells):
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                errors.append({"cell": i, "ename": out.get("ename", ""), "evalue": str(out.get("evalue", ""))[:300]})
    executed = sum(1 for i in code_cells if nb.cells[i].get("execution_count") is not None)
    nbformat.write(nb, str(workdir.parent / f"{path.stem}.executed.ipynb"))
    return {
        "notebook": path.name,
        "status": "pass" if not errors and crash is None else "fail",
        "seconds": round(seconds, 1),
        "code_cells": len(code_cells),
        "code_cells_executed": executed,
        "n_errors": len(errors),
        "first_error": errors[0] if errors else None,
        "crash": crash,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC, help="directory with the upstream notebooks")
    parser.add_argument("--out", type=Path, default=None,
                        help="run directory (default: $IMV_DATA/ergodic/runs/upstream_<job or time stamp>)")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds for each cell")
    parser.add_argument("--only", nargs="*", default=None, help="notebook names without .ipynb")
    parser.add_argument("--strict", action="store_true", help="exit status 1 if a notebook fails")
    args = parser.parse_args(argv)

    tag = os.environ.get("SLURM_JOB_ID") or time.strftime("%Y%m%d_%H%M%S")
    out = args.out or (DEFAULT_OUT / f"upstream_{tag}")
    out.mkdir(parents=True, exist_ok=True)
    if REPO_ROOT in out.resolve().parents and "third_party" in out.resolve().parts:
        raise SystemExit("The output directory must not be inside third_party/.")
    os.environ.setdefault("MPLBACKEND", "agg")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    # The kernel of the notebook is this interpreter (jupyter_client replaces "python" with sys.executable).
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")

    names = args.only or NOTEBOOKS
    net = network_available()
    report = {
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "executable": sys.executable,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "network_raw_githubusercontent": net,
        "ffmpeg": shutil.which("ffmpeg"),
        "source": str(args.src),
        "out": str(out),
        "results": [],
    }
    print(f"[verify_upstream] host {report['host']}, network {net}, ffmpeg {report['ffmpeg']}, out {out}", flush=True)
    for name in names:
        result = run_notebook(args.src / f"{name}.ipynb", out / name, args.timeout)
        report["results"].append(result)
        first = result["first_error"]
        note = "" if first is None else f"  first error: cell {first['cell']} {first['ename']}: {first['evalue'][:120]}"
        if result["crash"]:
            note += f"  crash: {result['crash'][:120]}"
        print(f"[verify_upstream] {result['status']:4s} {result['seconds']:7.1f} s  "
              f"{result['code_cells_executed']}/{result['code_cells']} cells  {name}{note}", flush=True)
    passed = sum(r["status"] == "pass" for r in report["results"])
    report["passed"], report["total"] = passed, len(report["results"])
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"[verify_upstream] {passed}/{len(names)} notebooks pass. Report: {out / 'report.json'}", flush=True)
    return 1 if (args.strict and passed < len(names)) else 0


if __name__ == "__main__":
    raise SystemExit(main())
