"""Collect the measured numbers of this lesson into results/ (ours): episodes, reference outcomes, browser checks.

  python -m integrations.rerun_web.report --rrd RRD_DIR/episodes.json --eval EVAL_DIR --checks CHECK_DIR --out results

--eval is the eval folder of the Nemotron-VLA run ($IMV_DATA/nemotron_vla/runs/main/eval and .../expert): each
episode gets the outcome that the lesson's evaluation measured for the same checkpoint, instruction set, goal and
seed. The script writes no absolute path. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys


def reference(eval_dir: pathlib.Path, expert_json: pathlib.Path | None, row: dict) -> dict | None:
    """The outcome of the same episode in the evaluation of vla/nemotron_vla (None if it has none)."""
    if row["policy"] == "expert":
        if not expert_json or not expert_json.is_file():
            return None
        episodes = json.loads(expert_json.read_text())["episodes"]
    else:
        path = eval_dir / row["policy"] / "deploy.json"
        if not path.is_file():
            return None
        episodes = json.loads(path.read_text())["instruction_sets"][row["instruction_set"]]["episodes"]
    for e in episodes:
        if e["goal"] == row["goal"] and e["seed"] == row["seed"]:
            return {"success": e["success"], "nearest": e["nearest"], "dist_to_goal": e["dist"][row["goal"]]}
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rrd", type=pathlib.Path, required=True, help="episodes.json of write_rrd.py")
    parser.add_argument("--eval", type=pathlib.Path, required=True, help="eval folder of the Nemotron-VLA run")
    parser.add_argument("--expert-eval", type=pathlib.Path, default=None, help="expert_eval.json of that run")
    parser.add_argument("--checks", type=pathlib.Path, default=None, help="folder with check_browser.py reports")
    parser.add_argument("--extra", type=json.loads, default={}, help="JSON object merged into episodes.json")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.rrd.read_text())
    rows = []
    for row in manifest["episodes"]:
        ref = reference(args.eval, args.expert_eval, row)
        rows.append(dict(row, reference=ref,
                         same_outcome=None if ref is None else (ref["success"] == row["success"]
                                                               and ref["nearest"] == row["nearest"])))
    args.out.mkdir(parents=True, exist_ok=True)
    known = [r for r in rows if r["same_outcome"] is not None]
    summary = {"episodes": len(rows), "with_reference": len(known),
               "same_outcome": sum(r["same_outcome"] for r in known),
               "total_bytes": sum(r["bytes"] for r in rows)}
    (args.out / "episodes.json").write_text(json.dumps(dict(args.extra, rerun_sdk=manifest["rerun_sdk"],
                                                            summary=summary, episodes=rows), indent=1) + "\n")
    print(f"[report] {summary}")
    if args.checks:
        checks = []
        for path in sorted(args.checks.rglob("*.json")):
            r = json.loads(path.read_text())
            keep = ("url", "browser", "flags", "load_seconds", "change_3d", "change_cameras", "verdict", "responses",
                    "console_errors", "shots", "state")
            checks.append({"tag": path.stem} | {k: r.get(k) for k in keep})
        (args.out / "browser_checks.json").write_text(json.dumps({"checks": checks}, indent=1) + "\n")
        print(f"[report] {len(checks)} browser checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
