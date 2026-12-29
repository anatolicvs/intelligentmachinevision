"""Train one learner on the lift task of a scanned scene, for a fixed time on one GPU.

    $R2S_ROOT/envs/dexrl/bin/python -m real2sim2real.rl_bench.train --algo sac --seed 0 --robot-dir SCENE/robot --run-dir RUN --minutes 30

The time counts from the first step of the worlds. RUN gets policy.pt, curve.json, run.json and TensorBoard events.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from ..rl import task as K
from ..rl.lift_env import LiftEnv
from .learners import LEARNERS, MISSING, NUM_ENVS


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=sorted(LEARNERS), required=True)
    ap.add_argument("--robot-dir", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--log-every", type=float, default=20, help="seconds")
    a = ap.parse_args(argv)
    if MISSING:
        ap.error(f"the module {MISSING} of the agents is missing. The first lines of rl_bench/learners.py tell how to get it")
    from torch.utils.tensorboard import SummaryWriter
    torch.manual_seed(a.seed)
    a.run_dir.mkdir(parents=True, exist_ok=True)
    n, writer = NUM_ENVS[a.algo], SummaryWriter(str(a.run_dir))
    env = LiftEnv(a.robot_dir, n, "cuda:0", a.seed)
    learner = LEARNERS[a.algo](K.N_POLICY, K.N_ACT, "cuda:0")
    obs = env.reset()[0]["policy"].clone()
    t0, last, steps, curve, held = time.time(), time.time(), 0, [], torch.zeros((), device="cuda:0")
    since = 0
    while (now := time.time()) - t0 < 60 * a.minutes:
        action = learner.act(obs)
        out, reward, done, _, info = env.step(action)
        nxt = out["policy"].clone()
        reward = torch.nan_to_num(reward)
        nxt = torch.nan_to_num(nxt, posinf=0.0, neginf=0.0)
        learner.observe(obs, action, reward, nxt, done)
        obs, steps, since, held = nxt, steps + n, since + 1, held + info["success_now"].mean()
        if now - last > a.log_every:
            c = env.curriculum
            row = {"seconds": round(now - t0, 1), "steps": steps, "updates": learner.updates, "held_share": float(held) / since,
                   "episode_success": c.success_rate, "level": c.level}
            curve.append(row)
            for k in ("held_share", "episode_success", "level", "updates"):
                writer.add_scalar(k, row[k], steps)
            print(json.dumps(row), flush=True)
            last, since, held = now, 0, torch.zeros_like(held)
    torch.save({"policy": learner.policy().cpu(), "algo": a.algo}, a.run_dir / "policy.pt")
    (a.run_dir / "curve.json").write_text(json.dumps(curve) + "\n")
    (a.run_dir / "run.json").write_text(json.dumps({"algo": a.algo, "seed": a.seed, "minutes": a.minutes, "num_envs": n, "steps": steps,
                                                    "updates": learner.updates, "gpu": torch.cuda.get_device_name(0), "level": env.curriculum.level}, indent=1) + "\n")
    writer.close()


if __name__ == "__main__":
    main()
