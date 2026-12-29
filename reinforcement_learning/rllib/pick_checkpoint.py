"""Pick a kept checkpoint by a training metric (ours; README, section 10).

  python -m reinforcement_learning.rllib.pick_checkpoint RUN_DIR [--metric so101_success]
RUN_DIR is the output folder of one train.py run with --keep-checkpoints. Each folder RUN_DIR/checkpoints/iter_N is
the checkpoint after iteration N. The rule: the highest value of the metric in the metrics.jsonl row of iteration N;
on a tie, the later checkpoint. The rule reads training numbers only: the evaluation episodes stay unseen.
Prints a JSON line with the chosen folder and the metric of each candidate.
"""

from __future__ import annotations

import argparse
import json
import pathlib


def metric_by_iter(metrics: pathlib.Path, metric: str) -> dict[int, float]:
    """The last row of each iteration wins: a resumed run writes the iterations after its checkpoint again."""
    out = {}
    for line in metrics.read_text().splitlines():
        row = json.loads(line)
        if row.get(metric) is not None:
            out[int(row["iter"])] = float(row[metric])
    return out


def pick(run: pathlib.Path, metric: str = "so101_success") -> dict:
    values = metric_by_iter(run / "metrics.jsonl", metric)
    candidates = []
    for d in sorted((run / "checkpoints").glob("iter_*")):
        it = int(d.name.split("_")[1])
        if it in values:
            candidates.append({"iter": it, "path": str(d), metric: values[it]})
    if not candidates:
        raise FileNotFoundError(f"no kept checkpoint with a {metric} value in {run}")
    best = max(candidates, key=lambda c: (c[metric], c["iter"]))
    return {"run": run.name, "metric": metric, "chosen": best, "candidates": candidates}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run")
    p.add_argument("--metric", default="so101_success")
    args = p.parse_args(argv)
    print(json.dumps(pick(pathlib.Path(args.run), args.metric)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
