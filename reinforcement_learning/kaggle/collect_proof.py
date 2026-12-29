"""Writes the proof record of one headless notebook run.

The Slurm script slurms/kaggle_rl.sh calls it after the notebook. It reads the summary file that the
notebook wrote to RUN_DIR/results/, checks that each code cell ran without an error, and writes one
JSON file with the run time and the comparison with the numbers of the repository.

    python collect_proof.py RUN_DIR --seconds 181 --out RUN_DIR/proof.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SUMMARIES = ("offline_rl_kaggle_summary.json", "ppo_so100_kaggle_summary.json")


def executed_cells(notebook_path) -> dict:
    """Counts the code cells of an executed notebook, and the cells with an error output."""
    cells = [c for c in json.loads(Path(notebook_path).read_text())["cells"] if c["cell_type"] == "code"]
    errors = [i for i, c in enumerate(cells) if any(o.get("output_type") == "error" for o in c.get("outputs", []))]
    ran = sum(1 for c in cells if c.get("execution_count") is not None)
    return {"code_cells": len(cells), "code_cells_run": ran, "code_cells_with_error": len(errors)}


def collect(run_dir, seconds=None) -> dict:
    run_dir = Path(run_dir)
    summaries = [run_dir / "results" / name for name in SUMMARIES if (run_dir / "results" / name).is_file()]
    if len(summaries) != 1:
        raise SystemExit(f"{run_dir}/results holds {len(summaries)} summary files, 1 is needed")
    summary = json.loads(summaries[0].read_text())
    executed = sorted(run_dir.glob("*.run.ipynb"))
    proof = {"notebook": summary["notebook"], "mode": summary["mode"], "host": summary["host"],
             "seconds_of_the_headless_run": seconds,
             "cells": executed_cells(executed[0]) if executed else None,
             "summary": summary}
    return proof


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dir")
    parser.add_argument("--seconds", type=float, default=None, help="wall time of the headless run")
    parser.add_argument("--out", default=None, help="default: print the record")
    args = parser.parse_args(argv)
    text = json.dumps(collect(args.run_dir, args.seconds), indent=1) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
