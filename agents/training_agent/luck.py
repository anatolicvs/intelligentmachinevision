# SPDX-License-Identifier: Apache-2.0
"""How much of a result is luck? One recipe, 16 trainings that differ only in the seed, 100 and 500 games each.

    python agents/training_agent/luck.py --gpus 4 --on-each 4 --out RUN
"""
import argparse
import json
import pathlib
import statistics
from concurrent.futures import ThreadPoolExecutor

from search import FINAL_FIRST, FINAL_GAMES, Trainings

RECIPE = {"lr": 0.001, "batch": 1024, "width": 1024, "depth": 4, "dropout": 0.1, "noise": 0.02, "weight_decay": 1e-6, "ema": 0.999,
          "frames": 2, "horizon": 16, "execute": 8, "denoise": 10}
SEEDS = range(16)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--on-each", type=int, default=2)
    a = p.parse_args()
    trainings, out = Trainings(a.out, a.gpus, a.on_each, 4), {"recipe": RECIPE}
    with ThreadPoolExecutor(len(SEEDS)) as pool:
        for games, first in ((100, 100000), (FINAL_GAMES, FINAL_FIRST)):
            rows = list(pool.map(lambda s: trainings.run(f"luck-{games}/{s:02d}", RECIPE, s, first, games), SEEDS))
            share = [100 * r["won"] / r["games"] for r in rows]
            out[f"games_{games}"] = {"won_percent": share, "mean": round(statistics.mean(share), 1), "spread": round(statistics.stdev(share), 1)}
            print(games, "games:", out[f"games_{games}"], flush=True)
    (a.out / "luck.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
