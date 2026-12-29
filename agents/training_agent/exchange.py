# SPDX-License-Identifier: Apache-2.0
"""Why does one recipe fail and another one win? Take the recipes of the worst and of the best search, and exchange their settings one by one.

    python agents/training_agent/exchange.py --gpus 4 --on-each 6 --out RUN

My guess, written before this run: no single setting of the good recipe lifts the failed one above half of the games.
The large network together with the lower learning rate does.
"""
import argparse
import json
import pathlib
from concurrent.futures import ThreadPoolExecutor

from report import load, score
from search import FINAL_FIRST, FINAL_GAMES, FINAL_SEEDS, Trainings

PARTS = {"learning rate": ["lr"], "batch": ["batch"], "network": ["width", "depth"], "dropout": ["dropout"], "noise": ["noise"], "horizon": ["horizon"],
         "execute": ["execute"], "network and learning rate": ["width", "depth", "lr"]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--on-each", type=int, default=2)
    a = p.parse_args()
    searches = sorted(load("repaired")["searches"], key=score)
    failed, good = (s["final"][0]["recipe"] for s in (searches[0], searches[-1]))
    recipes = {("failed", "nothing"): failed, ("good", "nothing"): good}
    for part, keys in PARTS.items():
        recipes["failed", part] = failed | {k: good[k] for k in keys}
        recipes["good", part] = good | {k: failed[k] for k in keys}
    trainings, rows = Trainings(a.out, a.gpus, a.on_each, 4), []
    with ThreadPoolExecutor(len(recipes) * len(FINAL_SEEDS)) as pool:
        runs = {k: [pool.submit(trainings.run, f"{k[0]}/{k[1].replace(' ', '_')}-{s}", r, s, FINAL_FIRST, FINAL_GAMES) for s in FINAL_SEEDS]
                for k, r in recipes.items()}
        for (start, part), futures in runs.items():
            results = [f.result() for f in futures]
            rows.append({"start": start, "exchanged": part, "recipe": recipes[start, part], "games": FINAL_GAMES,
                         "won": [r["won"] for r in results], "loss": [r["loss"] for r in results]})
            print(f"{start} recipe, exchanged: {part}: won {rows[-1]['won']} of {FINAL_GAMES}", flush=True)
    (a.out / "exchange.json").write_text(json.dumps({"rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
