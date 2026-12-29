# SPDX-License-Identifier: Apache-2.0
"""Search a training recipe, several times with each searcher. All trainings share the GPUs of this machine.

    python agents/training_agent/search.py random tpe agent --repeats 8

A search has 4 rounds with 6 trainings. Then the chosen recipe is trained with 3 new seeds, and each policy plays 500 new games.
A second call goes on where the first one stopped: a training that has a result does not run again.
"""
import argparse
import json
import os
import pathlib
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from searchers import SEARCHERS

HERE = pathlib.Path(__file__).resolve().parent
ROUNDS, AT_ONCE = 4, 6
FINAL_SEEDS, FINAL_GAMES, FINAL_FIRST = (1001, 1002, 1003), 500, 200000     # never used in a search


class Trainings:
    """Runs train.py on a free place of a GPU."""

    def __init__(self, out: pathlib.Path, gpus: int, on_each: int, processes: int):
        self.out, self.processes, self.places = out, processes, queue.Queue()
        for _ in range(on_each):
            for gpu in range(gpus):
                self.places.put(gpu)

    def run(self, name: str, recipe: dict, seed: int, first: int = 100000, games: int = 100) -> dict:
        folder = self.out / name
        done = json.loads((folder / "result.json").read_text()) if (folder / "result.json").exists() else {}
        if done.get("recipe") != recipe:            # after a restart, the language model may plan something else
            gpu = self.places.get()
            events = [f"--events={os.environ['TENSORBOARD_ROOT']}/training_agent/{self.out.name}/{name}"] if "TENSORBOARD_ROOT" in os.environ else []
            try:
                folder.mkdir(parents=True, exist_ok=True)
                with open(folder / "log.txt", "w") as log:
                    subprocess.run([sys.executable, HERE / "train.py", json.dumps(recipe), f"--out={folder}", f"--seed={seed}", f"--first={first}",
                                    f"--games={games}", f"--processes={self.processes}", *events], check=True, stdout=log, stderr=log,
                                   env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "1"})
            finally:
                self.places.put(gpu)
            done = json.loads((folder / "result.json").read_text())
        return done


def search(kind: str, repeat: int, trainings: Trainings) -> dict:
    """One whole search. Its file keeps every plan, every reason and every result."""
    name, searcher, history, rounds, start = f"{kind}-{repeat}", SEARCHERS[kind](repeat), [], [], time.time()
    file = trainings.out / f"{name}.json"
    if file.exists():
        return json.loads(file.read_text())
    with ThreadPoolExecutor(AT_ONCE) as pool:
        for r in range(ROUNDS):
            asked = time.time()
            plans = searcher.propose(history, AT_ONCE, ROUNDS - r - 1)
            rounds.append({"plan_s": round(time.time() - asked, 1), "notes": getattr(searcher, "notes", "")})
            first = len(history)
            results = pool.map(lambda p: trainings.run(f"{name}/{p[0]:02d}", p[1]["recipe"], seed=p[0]), enumerate(plans, first))
            history += [{**result, "why": plan["why"], "round": r} for plan, result in zip(plans, results)]
            print(f"{name} round {r}: won {[h['won'] for h in history[first:]]}", flush=True)
        chosen = searcher.choose(history)
        recipe = history[chosen["number"]]["recipe"]
        final = list(pool.map(lambda s: trainings.run(f"{name}/final-{s}", recipe, s, FINAL_FIRST, FINAL_GAMES), FINAL_SEEDS))
    result = {"searcher": kind, "repeat": repeat, "trials": history, "chosen": chosen, "final": final, "rounds": rounds,
              "refused": getattr(searcher, "refused", []), "tokens": getattr(searcher, "tokens", 0), "seconds": round(time.time() - start)}
    file.write_text(json.dumps(result, indent=1) + "\n")
    print(f"{name} final: {[f['won'] for f in final]} of {FINAL_GAMES}", flush=True)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("searchers", nargs="+", choices=SEARCHERS)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--out", type=pathlib.Path, default=pathlib.Path(os.environ["TRAINING_AGENT_HOME"]) / "runs" / time.strftime("%Y%m%d_%H%M%S"))
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--on-each", type=int, default=2, help="trainings at the same time on one GPU")
    p.add_argument("--processes", type=int, default=4, help="processes that play the games of one training")
    a = p.parse_args()
    trainings = Trainings(a.out, a.gpus, a.on_each, a.processes)
    jobs = [(kind, repeat) for repeat in range(a.repeats) for kind in a.searchers]
    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(lambda j: search(*j, trainings), jobs))


if __name__ == "__main__":
    main()
