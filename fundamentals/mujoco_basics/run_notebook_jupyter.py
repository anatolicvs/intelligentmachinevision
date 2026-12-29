#!/usr/bin/env python3
"""Execute tutorial.ipynb in a real Jupyter kernel, cell by cell, and report each cell (ours).

run_tutorial.py runs the code cells in one Python namespace and saves the media as files. This script checks the
other half of "the notebook works": the notebook itself, opened by Jupyter in the pixi environment, runs from the
first cell to the last without an error.

Usage, from the repository root (a GPU node renders with EGL; see slurms/mujoco_tutorial.sh):
  pixi run --frozen -e pora python fundamentals/mujoco_basics/run_notebook_jupyter.py [--out DIR] [--timeout S]
Output: DIR/tutorial_executed.ipynb (with outputs, never in git) and DIR/jupyter_report.json.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "tutorial.ipynb"
OUT_ROOT = Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "mujoco_tutorial"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None, help="run directory (default: $IMV_DATA/mujoco_tutorial/jupyter_<time>)")
    parser.add_argument("--timeout", type=int, default=900, help="seconds for each cell")
    args = parser.parse_args()
    out = args.out or OUT_ROOT / f"jupyter_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)

    nb = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(nb, timeout=args.timeout, kernel_name="python3", resources={"metadata": {"path": str(out)}})
    started = time.time()
    error = None
    try:
        client.execute()
    except CellExecutionError as exc:
        error = str(exc).splitlines()[-1] if str(exc) else repr(exc)
    cells = []
    for index, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        kinds = [o.get("output_type") for o in cell.get("outputs", [])]
        cells.append({"cell": index, "executed": cell.get("execution_count") is not None,
                      "error": "error" in kinds, "outputs": kinds})
    nbformat.write(nb, out / "tutorial_executed.ipynb")
    report = {
        "notebook": str(NOTEBOOK.relative_to(HERE.parents[1])), "kernel": "python3", "python": sys.version.split()[0],
        "mujoco_gl": os.environ.get("MUJOCO_GL"), "seconds": round(time.time() - started, 1),
        "code_cells": len(cells), "executed": sum(c["executed"] for c in cells),
        "errors": [c["cell"] for c in cells if c["error"]], "first_error": error, "cells": cells,
    }
    (out / "jupyter_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("code_cells", "executed", "errors", "seconds", "mujoco_gl")}))
    ok = error is None and report["executed"] == report["code_cells"] and not report["errors"]
    print(f"[run_notebook_jupyter] {'OK' if ok else 'FAILED'}: {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
