"""Summary of one GR00T fine-tune run of the lesson as a small JSON file for results/ (no weights, no paths).

    python vla/urdf2vla/gr00t_track/summarize_train.py RUN_DIR --out vla/urdf2vla/results/train_<run>.json

Reads train_args.json, probe.json, train.log (Hugging Face Trainer lines), the trainer_state.json of the last
checkpoint, nvidia_smi.csv (written by slurms/urdf2vla_gr00t_train.sh) and release_check_*.json.
The GPU numbers count only the training window: train_window.txt (written by train.sh) or --since/--until.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from vla.urdf2vla.pins import scrub  # noqa: E402

DICT_RE = re.compile(r"\{'(?:loss|train_runtime)'[^{}]*\}")


def trainer_lines(log: Path) -> tuple[list[dict], dict]:
    """The loss dictionaries and the final summary dictionary that the Trainer prints."""
    losses, final = [], {}
    for m in DICT_RE.finditer(log.read_text(errors="replace") if log.exists() else ""):
        try:
            d = ast.literal_eval(m.group(0))
        except (ValueError, SyntaxError):
            continue
        (final.update(d) if "train_runtime" in d else losses.append(d))
    return losses, final


def gpu_use(csv: Path, since: str = "", until: str = "") -> dict:
    """Peak memory and mean utilization of each GPU over the rows where the GPU did work (utilization > 0).

    since and until are nvidia-smi time stamps ("2026/12/09 02:20:00"); text order is time order for this format.
    """
    per: dict[str, dict] = {}
    if not csv.exists():
        return per
    for line in csv.read_text().splitlines()[1:]:
        f = [x.strip() for x in line.split(",")]
        if len(f) < 5 or not f[2].endswith("%"):
            continue
        if (since and f[0] < since) or (until and f[0] > until):
            continue
        i, util, used, total = f[1], int(f[2].rstrip(" %")), int(f[3].split()[0]), int(f[4].split()[0])
        r = per.setdefault(i, {"peak_mib": 0, "total_mib": total, "busy_rows": 0, "util_sum": 0})
        r["peak_mib"] = max(r["peak_mib"], used)
        if util > 0:
            r["busy_rows"] += 1
            r["util_sum"] += util
    return {i: {"peak_mib": r["peak_mib"], "total_mib": r["total_mib"], "peak_frac": round(r["peak_mib"] / r["total_mib"], 3),
                "mean_util_busy": round(r["util_sum"] / r["busy_rows"], 1) if r["busy_rows"] else None,
                "busy_samples": r["busy_rows"]} for i, r in sorted(per.items())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--since", default="", help="start of the training window, e.g. '2026/12/09 02:20:00'")
    ap.add_argument("--until", default="", help="end of the training window")
    a = ap.parse_args()
    run = a.run
    window = (run / "train_window.txt").read_text().split("\n") if (run / "train_window.txt").exists() else []
    since = a.since or (window[0].strip() if window else "")
    until = a.until or (window[1].strip() if len(window) > 1 else "")
    args = json.loads((run / "train_args.json").read_text()) if (run / "train_args.json").exists() else {}
    probe = json.loads((run / "probe.json").read_text()) if (run / "probe.json").exists() else None
    losses, final = trainer_lines(run / "train.log")
    cks = sorted((run / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    releases = {}
    for f in sorted(run.glob("release_check_checkpoint-*.json")):
        d = json.loads(f.read_text())
        releases[f.stem.removeprefix("release_check_")] = {k: d.get(k) for k in ("ok", "release_rate", "queries", "hits")}
    keep = losses[:: max(1, len(losses) // 25)] + losses[-1:] if losses else []
    out = {"kind": "urdf2vla_gr00t_train", "run": run.name, "train_args": args, "probe": probe,
           "trainer_final": final, "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
           "loss_trace": [{k: d.get(k) for k in ("epoch", "loss", "grad_norm", "learning_rate")} for d in keep],
           "checkpoints": [c.name for c in cks], "gpu_window": {"since": since, "until": until},
           "gpu": gpu_use(run / "nvidia_smi.csv", since, until), "release_check": releases}
    a.out.write_text(scrub(json.dumps(out, indent=1)) + "\n")
    print(f"[summarize_train] {run.name}: {len(losses)} loss lines, {len(releases)} release checks -> {a.out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
