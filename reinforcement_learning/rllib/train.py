"""Train one RLlib algorithm on one task and log each iteration (ours).

Run from the repository root with the lesson environment (README, section 4):
  python -m reinforcement_learning.rllib.train --algo APPO --env HalfCheetah-v5 --seed 0 --max-env-steps 1000000 \
      --out RUN_DIR
Output in RUN_DIR: config.json, metrics.jsonl (one row for each training iteration), summary.json, checkpoint/.
`--ray-address auto` joins a running Ray cluster (Slurm scripts start one); without it, Ray starts a local one.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import socket
import time

from . import algos

SO101_ENV = "SO101WordGoal-v0"

# (row key, path in the result dict). "{m}" is the module id. Missing paths are left out of the row.
ROW_KEYS = {
    "env_steps_sampled": "env_runners/num_env_steps_sampled_lifetime",
    "env_steps_trained": "learners/__all_modules__/num_env_steps_trained_lifetime",
    "sampled_per_s": "env_runners/num_env_steps_sampled_lifetime_throughput/throughput_since_last_reduce",
    "trained_per_s": "learners/__all_modules__/num_env_steps_trained_lifetime_throughput/throughput_since_last_reduce",
    "return_mean": "env_runners/episode_return_mean",
    "return_max": "env_runners/episode_return_max",
    "episode_len_mean": "env_runners/episode_len_mean",
    "episodes": "env_runners/num_episodes_lifetime",
    "so101_success": "env_runners/so101_success",
    "env_step_timer_s": "env_runners/env_step_timer",
    "policy_lag_rllib": "learners/{m}/diff_num_grad_updates_vs_sampler_policy",
    "weights_seq_no": "learners/{m}/weights_seq_no",
    "mean_IS": "learners/{m}/mean_IS",
    "kl": "learners/{m}/mean_kl_loss",
    "kl_coeff": "learners/{m}/curr_kl_coeff",
    "entropy": "learners/{m}/entropy",
    "vf_loss": "learners/{m}/vf_loss",
    "policy_loss": "learners/{m}/policy_loss",
    "alpha": "learners/{m}/alpha_value",
    "num_target_updates": "learners/{m}/num_target_updates",
    "healthy_env_runners": "fault_tolerance/num_healthy_workers",
    "env_runner_restarts": "fault_tolerance/num_remote_worker_restarts",
    "learner_update_s": "learners/__all_modules__/learner_thread_update_timer",
    "time_this_iter_s": "time_this_iter_s",
}
ROW_KEYS.update({k: "learners/{m}/" + k for k in algos.PROBE_KEYS})


def get_path(d: dict, path: str):
    for part in path.split("/"):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def result_row(result: dict, module_id: str = "default_policy") -> dict:
    """The numbers of one training result that the lesson logs."""
    row = {}
    for key, path in ROW_KEYS.items():
        v = get_path(result, path.format(m=module_id))
        if isinstance(v, (int, float)):
            row[key] = float(v)
    return row


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--algo", required=True, choices=["PPO", "APPO", "SAC"])
    p.add_argument("--env", default="HalfCheetah-v5")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--max-env-steps", type=float, default=1e6)
    p.add_argument("--max-minutes", type=float, default=600.0)
    p.add_argument("--env-runners", type=int, default=8)
    p.add_argument("--envs-per-runner", type=int, default=1)
    p.add_argument("--learners", type=int, default=1)
    p.add_argument("--gpus-per-learner", type=float, default=0.0)
    p.add_argument("--cpus-per-learner", type=int, default=1)
    p.add_argument("--aggregators", type=int, default=0, help="num_aggregator_actors_per_learner (APPO, IMPALA)")
    p.add_argument("--checkpoint-every-min", type=float, default=10.0)
    p.add_argument("--keep-checkpoints", action="store_true",
                   help="also copy each checkpoint to OUT/checkpoints/iter_N (to pick one by a training metric later)")
    p.add_argument("--restore", default="", help="a checkpoint folder: continue from it")
    p.add_argument("--auto-resume", action="store_true",
                   help="continue from OUT/checkpoint if it exists (a requeued Slurm job starts again)")
    p.add_argument("--ray-address", default="", help='"auto" joins a running cluster')
    p.add_argument("--num-cpus", type=int, default=0, help="for a local cluster only")
    p.add_argument("--eval-episodes", type=int, default=10, help="final evaluation without exploration (gym tasks)")
    p.add_argument("--ray-metrics", action="store_true", help="also export RLlib numbers as Ray metrics (Prometheus)")
    p.add_argument("--overrides", default="{}", help="JSON dict for AlgorithmConfig.update_from_dict")
    return p.parse_args(argv)


class RayGauges:
    """RLlib numbers as Ray application metrics. Ray's metrics agent exports them in Prometheus format, next to the
    system metrics of Ray (https://docs.ray.io/en/releases-2.61.0/ray-observability/user-guides/add-app-metrics.html).
    """

    NAMES = {"sampled_per_s": "env steps sampled per second", "trained_per_s": "env steps trained per second",
             "return_mean": "mean episode return (last 20 episodes)", "healthy_env_runners": "healthy env runners",
             "env_runner_restarts": "env runner restarts (lifetime)", "policy_lag_rllib": "mean policy lag",
             "vtrace_rho_clip_frac": "fraction of V-trace rho above rho-bar", "env_steps_sampled": "env steps"}

    def __init__(self, run: str):
        from ray.util.metrics import Gauge
        self.tags = {"run": run}
        self.gauges = {k: Gauge(f"rllib_lesson_{k}", description=d, tag_keys=("run",)) for k, d in self.NAMES.items()}

    def update(self, row: dict):
        for k, g in self.gauges.items():
            if k in row:
                g.set(row[k], tags=self.tags)


def runners_per_node(algo) -> dict:
    """How many remote env runners each Ray node holds (node ids shortened to 8 characters)."""
    import collections
    import ray
    try:
        ids = algo.env_runner_group.foreach_env_runner(lambda er: ray.get_runtime_context().get_node_id(),
                                                       local_env_runner=False)
    except Exception as error:  # noqa: BLE001 - a diagnostic only
        return {"error": str(error)[:200]}
    return dict(collections.Counter(i[:8] for i in ids))


def make_config(args):
    scale = {"num_env_runners": args.env_runners, "num_envs_per_env_runner": args.envs_per_runner,
             "num_learners": args.learners, "num_gpus_per_learner": args.gpus_per_learner,
             "num_cpus_per_learner": args.cpus_per_learner}
    recipe, env_config = "mujoco", {}
    if args.env == SO101_ENV:
        from . import so101_env
        so101_env.register(SO101_ENV)
        recipe, env_config = "so101", {"seed": args.seed}
    cfg = algos.build_config(args.algo, args.env, seed=args.seed, env_config=env_config, scale=scale, recipe=recipe,
                             overrides=json.loads(args.overrides))
    if args.aggregators:
        cfg = cfg.learners(num_aggregator_actors_per_learner=args.aggregators)
    if recipe == "so101":
        from . import so101_env
        cfg = cfg.callbacks(so101_env.success_callback())
    if args.eval_episodes and recipe == "mujoco":
        cfg = cfg.evaluation(evaluation_interval=None, evaluation_num_env_runners=1, evaluation_duration_unit="episodes",
                             evaluation_duration=args.eval_episodes, evaluation_config={"explore": False})
    return cfg


def main(argv=None) -> int:
    args = parse_args(argv)
    import ray
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    repo = str(pathlib.Path(__file__).resolve().parents[2])
    env_vars = {"PYTHONPATH": repo, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if args.ray_address:
        ray.init(address=args.ray_address, runtime_env={"env_vars": env_vars})
    else:
        ray.init(num_cpus=args.num_cpus or None, runtime_env={"env_vars": env_vars}, include_dashboard=False)
    cfg = make_config(args)
    if args.auto_resume and not args.restore and (out / "checkpoint" / "rllib_checkpoint.json").is_file():
        args.restore = str(out / "checkpoint")
    if args.restore:
        from ray.rllib.algorithms.algorithm import Algorithm
        algo = Algorithm.from_checkpoint(args.restore)
    else:
        algo = cfg.build_algo()
    run_name = f"{args.algo}_{args.env}_s{args.seed}"
    gauges = RayGauges(run_name) if args.ray_metrics else None
    meta = {"args": vars(args), "run": run_name, "host_pid": os.getpid(), "ray": ray.__version__,
            "cluster_resources": ray.cluster_resources(), "restored_from": args.restore or None,
            "nodes": len([n for n in ray.nodes() if n.get("Alive")]), "env_runners_per_node": runners_per_node(algo)}
    (out / "config.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(f"[train] {run_name} on {socket.gethostname() if not args.ray_address else 'cluster'}: "
          f"{meta['cluster_resources']}", flush=True)

    ckpt_dir = out / "checkpoint"
    # After a resume the wall clock goes on from the checkpoint, so --max-minutes counts the whole run.
    state_file = ckpt_dir / "lesson_state.json"
    offset = json.loads(state_file.read_text())["wall_s"] if args.restore and state_file.is_file() else 0.0
    start, last_ckpt = time.time() - offset, time.time()
    row = {}
    with (out / "metrics.jsonl").open("a") as log:
        while True:
            result = algo.train()
            row = {"iter": int(result.get("training_iteration", 0)), "wall_s": round(time.time() - start, 2),
                   "time_total_s": float(result.get("time_total_s", 0.0)), **result_row(result)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if gauges:
                gauges.update(row)
            if row["iter"] % 10 == 1:
                print(f"[train] it {row['iter']} steps {row.get('env_steps_sampled', 0):.0f} return "
                      f"{row.get('return_mean', float('nan')):.1f} sampled/s {row.get('sampled_per_s', 0):.0f} "
                      f"wall {row['wall_s']:.0f}s", flush=True)
            done = (row.get("env_steps_sampled", 0) >= args.max_env_steps
                    or time.time() - start >= 60 * args.max_minutes)
            if done or time.time() - last_ckpt >= 60 * args.checkpoint_every_min:
                algo.save_to_path(str(ckpt_dir))
                state_file.write_text(json.dumps({"wall_s": round(time.time() - start, 2), "iter": row["iter"]}))
                if args.keep_checkpoints:
                    shutil.copytree(ckpt_dir, out / "checkpoints" / f"iter_{row['iter']:05d}", dirs_exist_ok=True)
                last_ckpt = time.time()
            if done:
                break
    summary = {"run": run_name, "wall_s": round(time.time() - start, 1), "last": row}
    if args.eval_episodes and args.env != SO101_ENV:
        ev = algo.evaluate()
        er = ev.get("env_runners", ev)
        summary["eval"] = {"episodes": args.eval_episodes, "explore": False,
                           "return_mean": er.get("episode_return_mean"), "return_min": er.get("episode_return_min"),
                           "return_max": er.get("episode_return_max")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[train] done {run_name}: {json.dumps(summary)}", flush=True)
    algo.stop()
    ray.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
