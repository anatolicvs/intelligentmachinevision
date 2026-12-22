"""Evaluate released policies in the Real2Sim-Eval simulator, one process for each GPU, and score them in memory.

The episode loop follows upstream experiments/eval_policy.py (real2sim-eval, MIT, commit 8bd7091):
the same reset (grid index = episode id), 30 settle steps, observation dictionary, gripper convention and
action layout, and the pusher branch that upstream eval_policy_parallel.py lacks. Two changes save time and disk:
success is scored while the episode runs, with the upstream criteria (calculate_success_rope.is_rope_success,
calculate_success_T.is_pusht_success, the same frame window and the same 30-frame count), and only the first and
last camera frames are written, not every frame and state.

Run from anywhere; the working copy of upstream lives in $R2SE/src (install_env.sh builds it):

    $R2SE/venv/bin/python -m real2sim2real.softbody_eval.run_eval --task rope --policy act-insert-rope \
        --steps 007000 --out $R2SE/runs/demo

Output: one JSON per episode and one summary.json per checkpoint under --out; TensorBoard events under
$TENSORBOARD_ROOT/real2sim2real/softbody_eval_<task>_<policy>_<tag> (fallback: <out>/tensorboard).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

TASKS = {
    # task: hydra overrides of upstream cfg/, inference config, policy kind
    "rope": {
        "overrides": ["gs=rope", "env=xarm_gripper", "physics.ckpt_path=log/phystwin/rope", "physics.case_name=rope_0001"],
        "inference_cfg": "policy/configs/inference/insert_rope.json",
    },
    "pusht": {
        "overrides": ["gs=T", "env=xarm_pusher", "physics.ckpt_path=log/phystwin/T", "physics.case_name=T_0001"],
        "inference_cfg": "policy/configs/inference/pusht.json",
    },
}


def r2se_root() -> pathlib.Path:
    base = os.environ.get("IMV_DATA", str(pathlib.Path.home() / "imv_data"))
    return pathlib.Path(os.environ.get("R2SE", os.path.join(base, "real2sim_eval")))


def episode_ids(n_total: int, rank: int, world: int) -> list[int]:
    """Round-robin split of the episode ids over the worker processes."""
    return list(range(rank, n_total, world))


def grid_size(cfg) -> int:
    """Number of grid start states: positions x angles (or positions only with one_to_one), as upstream counts them."""
    g = cfg.gs.object.grid_randomization
    n = len(g.xy) if g.one_to_one else len(g.xy) * len(g.theta)
    for mesh in cfg.gs.meshes:
        if "grid_randomization" in mesh and mesh.grid_randomization:
            m = mesh.grid_randomization
            n *= len(m.xy) if m.one_to_one else len(m.xy) * len(m.theta)
    return n


def window_success(flags: list[bool], need: int = 30) -> bool:
    """Upstream rule: success if at least `need` frames of the scoring window meet the criterion."""
    return sum(bool(f) for f in flags) >= need


def compose_cfg(src: pathlib.Path, task: str, checkpoint: str, extra: list[str]):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    overrides = TASKS[task]["overrides"] + [
        f"policy.inference_cfg_path={TASKS[task]['inference_cfg']}", f"policy.checkpoint_path={checkpoint}", *extra]
    with initialize_config_dir(config_dir=str(src / "cfg"), version_base="1.2"):
        cfg = compose(config_name="eval_policy", overrides=overrides)
    OmegaConf.resolve(cfg)
    return cfg


def worker(rank: int, gpu: str, args, ckpt: str, ids: list[int], out: pathlib.Path) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    src = r2se_root() / "src"
    os.chdir(src)
    sys.path.insert(0, str(src))
    import cv2
    import gymnasium as gym
    import kornia
    import numpy as np
    import pickle as pkl
    import torch

    import sim.envs  # noqa: F401  registers BaseEnv-v0
    from experiments.utils.calculate_success_T import is_pusht_success
    from experiments.utils.calculate_success_rope import is_rope_success
    from policy.inference.inference_wrapper import PolicyInferenceWrapper

    cfg = compose_cfg(src, args.task, ckpt, args.override)
    fps, duration = cfg.physics.fps, cfg.env.sim.duration
    total = int(fps * duration)
    window = total - 100  # upstream scores the last 100 frames
    x_target = None
    if args.task == "pusht":
        with open("experiments/utils/T_final_state.pkl", "rb") as f:
            x_target = pkl.load(f)["renderer"]["x"].cpu().numpy()

    for ep in ids:
        path = out / f"episode_{ep:04d}.json"
        if path.exists():
            continue
        t0 = time.perf_counter()
        policy = PolicyInferenceWrapper(inference_cfg_path=cfg.policy.inference_cfg_path,
                                        checkpoint_path=cfg.policy.checkpoint_path, local_rank=0)
        env = gym.make(cfg.env_name, max_episode_steps=total + 30, cfg=cfg, obs_mode=cfg.obs_mode,
                       exp_root=cfg.exp_root, randomize=True)
        obs, _ = env.reset(seed=ep)
        u = env.unwrapped
        eef_rot = kornia.geometry.conversions.quaternion_to_rotation_matrix(obs["robot"]["eef_quat"])
        action = torch.cat([obs["robot"]["eef_xyz"], eef_rot.reshape(eef_rot.shape[0], -1), obs["robot"]["eef_gripper"]], 1)
        if cfg.env.robot.use_pusher:
            action[:, 2] = 0.22
            level = torch.eye(3).to(action.device)
            level[:, 1] *= -1
            level[:, 2] *= -1
            action[:, 3:12] = level.reshape(-1)
        for _ in range(30):  # settle for 1 s, as upstream
            env.step({"action": action, "do_velocity_control": False})
        obs = u.get_obs()
        state_init = u.get_state()
        flags = []
        for cnt in range(total):
            if cnt == 0 or cnt == total - 1:
                for i, im in enumerate([obs["image_list"][0], obs["image_wrist_list"][0]]):
                    img = (im.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                    cv2.imwrite(str(out / f"episode_{ep:04d}_{'start' if cnt == 0 else 'end'}_cam{i}.jpg"),
                                cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            pos, quat = obs["robot"]["eef_xyz"], obs["robot"]["eef_quat"]
            grip = 1.0 - obs["robot"]["eef_gripper"]  # policy space: 1 closed, 0 open
            state = pos[:, :2] if cfg.env.robot.use_pusher else torch.cat([pos, quat, grip], 1)
            with torch.no_grad():
                a = policy.inference({"observation.state": state,
                                      "observation.images.front": obs["image_list"][0][None],
                                      "observation.images.wrist": obs["image_wrist_list"][0][None]})
            xyz = a[:, :3]
            if cfg.env.robot.use_pusher:
                rot = torch.eye(3).to(a.device)
                rot[:, 1] *= -1
                rot[:, 2] *= -1
                rot = rot.unsqueeze(0).repeat(xyz.shape[0], 1, 1)
                g = torch.zeros_like(a[:, :1])
            else:
                rot = kornia.geometry.conversions.quaternion_to_rotation_matrix(a[:, 3:7])
                g = a[:, 7:8]
            act = torch.cat([xyz, rot.reshape(rot.shape[0], -1), 1.0 - g], 1)  # sim space: 1 open
            if cnt >= window:
                s = u.get_state()
                flags.append(is_rope_success(s, state_init) if args.task == "rope"
                             else is_pusht_success(s, x_target, state_init))
            env.step({"action": act, "do_velocity_control": cfg.env.robot.do_velocity_control})
            obs = u.get_obs()
        rv = [list(map(float, v)) for v in u.renderer.random_variables] if u.renderer.random_variables else []
        rec = {"episode": ep, "success": window_success(flags), "window_hits": int(sum(map(bool, flags))),
               "window_frames": len(flags), "frames": total, "seconds": round(time.perf_counter() - t0, 1),
               "random_variables": rv, "gpu": gpu, "checkpoint": ckpt}
        path.write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec), flush=True)
        policy.reset()
        del env, policy
        torch.cuda.empty_cache()


def summarize(out: pathlib.Path, n_total: int) -> dict:
    recs = [json.loads(p.read_text()) for p in sorted(out.glob("episode_*.json"))]
    k = sum(r["success"] for r in recs)
    from real2sim2real.softbody_eval.metrics import clopper_pearson, wilson

    return {"episodes": len(recs), "expected": n_total, "successes": k, "rate": k / max(len(recs), 1),
            "wilson95": wilson(k, len(recs)), "clopper_pearson95": clopper_pearson(k, len(recs)),
            "mean_seconds": sum(r["seconds"] for r in recs) / max(len(recs), 1),
            "per_episode": [int(r["success"]) for r in recs]}


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate released policies in the soft-body simulator")
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--policy", required=True, help="checkpoint folder name under log/policy_checkpoints")
    ap.add_argument("--steps", nargs="+", required=True, help="training iterations, e.g. 000300 007000")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    ap.add_argument("--per-gpu", type=int, default=1, help="worker processes on each GPU")
    ap.add_argument("--episodes", type=int, default=0, help="0: the grid size of the task config")
    ap.add_argument("--override", nargs="*", default=[], help="extra hydra overrides")
    ap.add_argument("--tag", default="grid")
    args = ap.parse_args()
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    import multiprocessing as mp

    src = r2se_root() / "src"
    gpus = [g for g in args.gpus.split(",") if g != ""]
    slots = [g for g in gpus for _ in range(args.per_gpu)]
    tb_root = os.environ.get("TENSORBOARD_ROOT", str(args.out / "tensorboard"))
    results = {}
    for step in args.steps:
        ckpt = f"log/policy_checkpoints/{args.policy}/checkpoints/{step}"
        out = args.out / f"{args.policy}_{step}"
        out.mkdir(parents=True, exist_ok=True)
        if args.episodes:
            n_total = args.episodes
        else:
            os.chdir(src)
            n_total = grid_size(compose_cfg(src, args.task, ckpt, args.override))
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=worker, args=(r, g, args, ckpt, episode_ids(n_total, r, len(slots)), out))
                 for r, g in enumerate(slots)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        summary = summarize(out, n_total)
        summary.update({"task": args.task, "policy": args.policy, "iteration": int(step), "tag": args.tag})
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        results[step] = summary
        try:
            from torch.utils.tensorboard import SummaryWriter

            w = SummaryWriter(os.path.join(tb_root, "real2sim2real", f"softbody_eval_{args.task}_{args.policy}_{args.tag}"))
            w.add_scalar("sim/success_rate", summary["rate"], int(step))
            w.add_scalar("sim/seconds_per_episode", summary["mean_seconds"], int(step))
            w.close()
        except Exception as exc:  # TensorBoard is optional for the score
            print("tensorboard skipped:", exc)
        print(f"{args.policy} {step}: {summary['successes']} / {summary['episodes']} = {summary['rate']:.3f}", flush=True)
    (args.out / f"summary_{args.policy}_{args.tag}.json").write_text(json.dumps(results, indent=1))
    missing = {s: r["expected"] - r["episodes"] for s, r in results.items() if r["episodes"] < r["expected"]}
    if missing:
        print("missing episodes:", missing, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
