# SPDX-License-Identifier: Apache-2.0
"""Simulated robots that play PushT and ask the policy server for each next move.

    python player.py --url http://policy --robots 16 --seconds 60 --out /results/robots.jsonl

A robot sends its last two camera frames, gets 8 target positions and moves at 10 steps per second. Then it asks again.
It stands still while it waits. The file gets one line for each request and one line for each game.
"""
import argparse
import json
import random
import threading
import time
import urllib.error
import urllib.request

import gymnasium
import gym_pusht  # noqa: F401  (registers the game)
import numpy as np

STEP_S = 0.1


def ask(url: str, frames: list, positions: list, log) -> list:
    """One answer. A failed request goes out again after 0.2 s; the log keeps the failure."""
    body = np.stack(frames).tobytes() + np.stack(positions).astype(np.float32).tobytes()
    while True:
        row, start = {"kind": "request", "t": time.time()}, time.perf_counter()
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{url}/act", body), timeout=10) as r:
                answer = json.load(r)
            log({**row, "ok": True, "s": time.perf_counter() - start, "version": answer["version"], "server": answer["server"]})
            return answer["targets"]
        except (OSError, urllib.error.URLError) as error:
            log({**row, "ok": False, "s": time.perf_counter() - start, "error": str(error)})
            time.sleep(0.2)


def play(url: str, seeds, end: float, log) -> None:
    env = gymnasium.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", max_episode_steps=300)
    time.sleep(random.Random(seeds[0]).uniform(0, 8 * STEP_S))      # robots of the real world do not start together
    for seed in seeds:
        view, _ = env.reset(seed=seed)
        last, done, best, versions, start = view, False, 0.0, set(), time.time()
        while not done:
            if time.time() > end:
                return
            targets = ask(url, [last["pixels"], view["pixels"]], [last["agent_pos"], view["agent_pos"]],
                          lambda row: (versions.add(row.get("version")), log(row)))
            for target in targets:
                tick = time.perf_counter()
                last = view
                view, reward, won, cut, _ = env.step(np.array(target))
                best, done = max(best, reward), won or cut
                if done:
                    break
                time.sleep(max(0, STEP_S - (time.perf_counter() - tick)))
        log({"kind": "game", "t": time.time(), "start": start, "seed": seed, "won": bool(won), "best_reward": float(best),
             "versions": sorted(v for v in versions if v)})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--url", required=True)
    p.add_argument("--robots", type=int, default=8)
    p.add_argument("--first", type=int, default=0, help="number of the first robot, so that two players use other games")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    lock, end = threading.Lock(), time.time() + a.seconds
    with open(a.out, "w", buffering=1) as f:
        def log(row: dict) -> None:
            with lock:
                f.write(json.dumps(row) + "\n")
        robots = [threading.Thread(target=play, args=(a.url, range(100000 + a.first + i, 10**9, 1000), end, log))
                  for i in range(a.robots)]
        for r in robots:
            r.start()
        for r in robots:
            r.join()


if __name__ == "__main__":
    main()
