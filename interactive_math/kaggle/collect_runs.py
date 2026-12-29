"""Collect the proof.json files of the Kaggle runs into kaggle_runs.json (ours, Apache-2.0).

    python interactive_math/kaggle/collect_runs.py OUTPUTS_DIR [STATUS_LOG]

OUTPUTS_DIR holds one folder for each Kaggle slug, with the files of `kaggle kernels output`.
STATUS_LOG (optional) has lines `status SLUG STATUS` from the push script.
"""

from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
OWNER = "aytacozkan"


def collect(outputs: pathlib.Path, statuses: dict) -> dict:
    index = json.loads((HERE / "notebooks" / "index.json").read_text())
    runs = {}
    for rel, facts in sorted(index.items()):
        slug = facts["slug"]
        proof_file = outputs / slug / "proof.json"
        row = {"slug": slug, "url": f"https://www.kaggle.com/code/{OWNER}/{slug}", "status": statuses.get(slug)}
        if proof_file.exists():
            proof = json.loads(proof_file.read_text())
            row |= {k: proof[k] for k in ("tests_passed", "tests_total", "values_same", "values_total", "seconds",
                                          "python", "numpy", "scipy", "machine")}
        runs[rel] = row
    with_proof = [r for r in runs.values() if "tests_total" in r]
    return {
        "notebooks": len(runs),
        "complete": sum(r["status"] == "COMPLETE" for r in runs.values()),
        "with_proof": len(with_proof),
        "all_tests_pass": sum(r["tests_passed"] == r["tests_total"] for r in with_proof),
        "all_values_agree": sum(r["values_same"] == r["values_total"] for r in with_proof),
        "tests": sum(r["tests_total"] for r in with_proof),
        "values": sum(r["values_total"] for r in with_proof),
        "runs": runs,
    }


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    statuses = {}
    if len(argv) > 1:
        for line in pathlib.Path(argv[1]).read_text().splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[0] == "status":
                statuses[parts[1]] = parts[2]
    summary = collect(pathlib.Path(argv[0]), statuses)
    (HERE / "kaggle_runs.json").write_text(json.dumps(summary, indent=1) + "\n")
    print({k: v for k, v in summary.items() if k != "runs"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
