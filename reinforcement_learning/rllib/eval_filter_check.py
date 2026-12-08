"""Why `Algorithm.evaluate()` under-reports the HalfCheetah returns (ours; README, section 13.2).

Restores a checkpoint on a running Ray cluster and reads the MeanStdFilter of the evaluation env runner:
its count of observations before and after `evaluate()`, and the returns of episodes that it samples directly.
Last, it sends the filter state of the local env runner with a blocking `set_state` call and samples again.
  python -m reinforcement_learning.rllib.eval_filter_check RUN_DIR [RUN_DIR ...] --out results/evaluate_filter_check.json
Needs `--ray-address`-style access: run it inside the Slurm job of the runs (RAY_ADDRESS set).
"""

from __future__ import annotations

import argparse
import json
import pathlib


def _count(state: dict) -> int:
    from ray.rllib.utils.filter import RunningStat
    s = state["env_to_module_connector"]
    agent = next(iter(s.get("MeanStdFilter", s).values()))
    return int(RunningStat.from_state(agent["running_stats"][0]).num_pushes)


def check(run: pathlib.Path) -> dict:
    from ray.rllib.algorithms.algorithm import Algorithm
    algo = Algorithm.from_checkpoint(str(run / "checkpoint"))
    group = algo.eval_env_runner_group

    def eval_counts():
        states = group.foreach_env_runner(lambda w: w.get_state(components=["env_to_module_connector"]),
                                          local_env_runner=False)
        return [_count(s) for s in states]

    def direct(n):
        eps = group.foreach_env_runner(lambda w: w.sample(num_episodes=n, explore=False), local_env_runner=False)[0]
        return [round(float(e.get_return()), 1) for e in eps]

    out = {"run": run.name,
           "filter_count_local_env_runner": _count(algo.env_runner.get_state(components=["env_to_module_connector"])),
           "filter_count_eval_before": eval_counts(), "direct_returns_before": direct(3)}
    for i in (1, 2):
        ev = algo.evaluate()
        out[f"evaluate_{i}_return_mean"] = ev.get("env_runners", ev).get("episode_return_mean")
        out[f"filter_count_eval_after_{i}"] = eval_counts()
        if i == 1:
            out["direct_returns_after_1"] = direct(3)
    # The test of the cause: send the filter state of the local env runner with a blocking call, then sample.
    state = algo.env_runner.get_state(components=["env_to_module_connector"])
    group.foreach_env_runner(lambda w: w.set_state(state), local_env_runner=False)
    out["filter_count_eval_after_blocking_set_state"] = eval_counts()
    out["direct_returns_after_blocking_set_state"] = direct(5)
    algo.stop()
    return out


def main(argv=None) -> int:
    import ray
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    ray.init(address="auto", logging_level="ERROR")
    res = [check(pathlib.Path(r)) for r in args.runs]
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    for r in res:
        print(json.dumps(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
