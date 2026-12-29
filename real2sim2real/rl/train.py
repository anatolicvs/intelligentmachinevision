"""Train the OpenArm lift with PPO of DexRL on one GPU. Isaac Sim is not needed.

    PY=$IMV_DATA/real2sim2real/envs/dexrl/bin/python
    $PY -m real2sim2real.rl.train --robot-dir SCENE/robot/robot.openarm --run-dir RUN --seed 0

DexRL gives the policy network, the buffer, PPO, the loop and the checkpoints. lift_env.py gives the worlds.
Extra words change the recipe, for example `algo_cfg.num_updates=300 algo_cfg.gamma=0.99`.
RUN holds the DexRL run folder (configs/dex_rl_exp.yaml, nn/*.pth, TensorBoard events), policy.json with the path of
the last checkpoint, and COMPLETE. The TensorBoard root gets a link: $TENSORBOARD_ROOT/real2sim2real_rl/<run name>.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

RECIPE = Path(__file__).with_name("openarm_lift_ppo.yaml")


def build(robot_dir: Path, num_envs: int, seed: int, overrides: list[str], recipe: Path = RECIPE, device: str = "cuda:0",
          name: str = "openarm_lift"):
    """Environment, configuration, algorithm and collector of one run."""
    import dex_rl.algos.ppo  # noqa: F401  registers PPO
    from dex_rl.algos.registry import assemble_algorithm, assemble_buffer
    from dex_rl.collectors import LocalCollector
    from dex_rl.config import TrainingRunConfig
    from dex_rl.utils.dex_rl_cfg import load_dex_rl_cfg
    from dex_rl.utils.distributed import DistributedContext
    from dex_rl.utils.env import EnvInfo, TrainingEnv, final_keys_from_declarations
    from dex_rl.utils.seed import set_seed

    from .lift_env import LiftEnv
    set_seed(seed)
    ctx = DistributedContext(device=device)
    exp = TrainingRunConfig.from_dex_rl_cfg(load_dex_rl_cfg(config_path=str(recipe), extra_args=overrides), task_id="OpenArm-Lift",
                                            algorithm="ppo", num_envs=num_envs, device=device, seed=seed, experiment_name=name)
    env = LiftEnv(robot_dir, num_envs, device, seed)
    info = EnvInfo.from_env(env)
    exp.set_env_info(info).resolve_env_info()
    algo = assemble_algorithm("ppo", exp=exp, dist_ctx=ctx, resume=False)
    algo.bind_buffer(assemble_buffer("ppo", exp=exp, device=device, decision_horizon=algo.decision_horizon))
    wrapped = TrainingEnv(env, obs_groups=info.obs_groups, clip_obs=exp.clip_observations, clip_actions=exp.clip_actions,
                          passthrough_keys=algo.collection_passthrough_keys,
                          final_keys=final_keys_from_declarations(algo.buffer.timestep_keys))
    collector = LocalCollector(wrapped, policy=algo.rollout_policy, buffer=algo.buffer, rollout_horizon=exp.rollout_horizon,
                               num_envs=num_envs, reward_normalizer=algo.reward_normalizer, seq_length=algo.decision_seq_length,
                               snapshot_stride=algo.rollout_policy.decision_snapshot_stride, discount=algo.gamma)
    return env, exp, algo, collector, ctx


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot-dir", type=Path, required=True, help="robot stage of a scene: scene_openarm.xml, task.json")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-envs", type=int, default=4096)
    a, overrides = ap.parse_known_args(argv)
    from dex_rl.utils.training import run_sync_training
    a.run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    env, exp, algo, collector, ctx = build(a.robot_dir, a.num_envs, a.seed, overrides)
    if root := os.environ.get("TENSORBOARD_ROOT"):
        link = Path(root) / "real2sim2real_rl" / f"{a.run_dir.parent.name}_{a.run_dir.name}"
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(a.run_dir.resolve())
    built = time.time()
    run_sync_training(env=env, algo=algo, collector=collector, exp=exp, dist_ctx=ctx, log_dir_root=str(a.run_dir),
                      args=argparse.Namespace(resume=None, wandb_enabled=False), print_arch=False)
    last = max(a.run_dir.glob("*/nn/*.pth"), key=lambda p: p.stat().st_mtime)
    steps = exp.num_updates * exp.rollout_horizon * a.num_envs
    c = env.curriculum
    (a.run_dir / "policy.json").write_text(json.dumps({
        "checkpoint": str(last.relative_to(a.run_dir)), "seed": a.seed, "num_envs": a.num_envs, "control_steps": steps,
        "updates": exp.num_updates, "build_s": round(built - t0, 1), "train_s": round(time.time() - built, 1),
        "curriculum": {"level": c.level, "levels": c.levels, "success_rate": c.success_rate, **c.ranges()},
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "overrides": overrides}, indent=1) + "\n")
    (a.run_dir / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    main()
