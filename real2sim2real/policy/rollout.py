"""Roll out an openpi policy server on a TidyBot or G1 task (pick and place, or remove and hold) and count successes.

Runs in the core environment (MuJoCo, openpi-client). Every action goes through TidyBotEnv.step or
G1Env.step, so the same servo ramp and the same GuardedSim as in the demonstrations apply: no shortcut.

Two observation formats:
  r2s    our LoRA configs (policy/openpi_r2s.py): exterior + wrist image, robot state, prompt. TidyBot: 11-D state,
         absolute targets of 11 actuators. G1: 31-D state, 31 actions (walking command, arms, fingers).
  droid  the published pi05_droid checkpoint, zero-shot: exterior + wrist image, 7 arm joints and the
         gripper position. It returns 7 joint velocities and a gripper position for a Franka arm at
         15 Hz (openpi DROID example). We integrate the velocities onto the Kinova joints for one
         0.1 s control tick and map the gripper 0..1 to 0..255. The base stays where it is.
         On the G1 the 7 velocities drive the right arm, the gripper value moves the right hand along
         the grasp synergy of robots/g1.py, the walking command is zero and the left side holds still.
The robot comes from the folder name: robot.g1 is the G1, anything else the TidyBot.

    python -m real2sim2real.policy.rollout --robot-dir DIR --port 8000 --mode r2s --seeds 1000 1100 --out FILE
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..robots import tidybot as T

DROID_HZ = 15.0


def is_g1(robot_dir: Path) -> bool:
    return Path(robot_dir).name.endswith("g1")


def make_env(robot_dir: Path):
    if is_g1(robot_dir):
        from ..robots import g1 as G
        task = G.Task.from_json(json.loads((Path(robot_dir) / "task.json").read_text()))
        return G.G1Env(Path(robot_dir) / task.raw["scene_xml"], task)
    task = T.Task.from_json(json.loads((Path(robot_dir) / "task.json").read_text()))
    from ..foveate import attach
    return attach(T.TidyBotEnv(Path(robot_dir) / task.raw["scene_xml"], task))


def droid_actions(env, st: dict, out_actions, replan: int) -> list[np.ndarray]:
    """Map DROID joint velocities and gripper (Franka, 15 Hz) onto the robot, one 0.1 s tick each."""
    acts = np.asarray(out_actions)[:replan]
    queue = []
    if isinstance(env, T.TidyBotEnv):
        q = st["arm_qpos"].copy()
        for a in acts:
            q = q + a[:7] / T.CONTROL_HZ  # rad/s for one control tick
            queue.append(np.r_[st["base_pose"], q, 255.0 * float(np.clip(a[7], 0, 1))])
        return queue
    from ..robots import g1 as G
    joints = st["joints"].copy()  # right arm 7, left arm 7, right hand 7, left hand 7
    for a in acts:
        joints[:7] = joints[:7] + a[:7] / G.CONTROL_HZ
        g = float(np.clip(a[7], 0, 1))
        joints[14:21] = G.HAND_OPEN + g * (G.HAND_CLOSED - G.HAND_OPEN)
        queue.append(np.r_[np.zeros(3), joints])
    return queue


def droid_obs(env, st: dict, ext, wrist) -> dict:
    if isinstance(env, T.TidyBotEnv):
        arm, grip = st["arm_qpos"], st["gripper_closure"] / 255.0
    else:
        from ..robots import g1 as G
        arm = st["joints"][:7]
        span = G.HAND_CLOSED - G.HAND_OPEN
        grip = float(np.clip(np.dot(st["joints"][14:21] - G.HAND_OPEN, span) / np.dot(span, span), 0, 1))
    return {"observation/exterior_image_1_left": ext, "observation/wrist_image_left": wrist,
            "observation/joint_position": np.asarray(arm), "observation/gripper_position": np.array([grip]),
            "prompt": env.task.instruction}


def episode(env, client, seed: int, mode: str, replan: int, max_ticks: int, hold_ticks: int = 10) -> dict:
    env.reset(seed)
    queue: list[np.ndarray] = []
    ok_run, infer_s, ticks = 0, 0.0, 0
    for ticks in range(1, max_ticks + 1):
        if not queue:
            ext, wrist = env.render()
            st = env.state()
            t0 = time.perf_counter()
            if mode == "r2s":
                out = client.infer({"observation/image": ext, "observation/wrist_image": wrist,
                                    "observation/state": st["state"], "prompt": env.task.instruction})
                queue = [np.asarray(a, float) for a in out["actions"][:replan]]
            else:
                out = client.infer(droid_obs(env, st, ext, wrist))
                queue = droid_actions(env, st, out["actions"], replan)
            infer_s += time.perf_counter() - t0
        env.step(queue.pop(0))
        if ticks % 5 == 0:
            ok_run = ok_run + 5 if env.evaluate()["success"] else 0
            if ok_run >= hold_ticks:
                break
    r = env.evaluate()
    r.update({"seed": seed, "ticks": ticks, "infer_seconds": infer_s})
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}


def _worker(job):
    robot_dir, host, port, mode, seeds, replan, max_ticks = job
    from openpi_client import websocket_client_policy
    client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
    env = make_env(robot_dir)
    try:
        return [episode(env, client, s, mode, replan, max_ticks) for s in seeds]
    finally:
        env.close()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(c - h), float(c + h))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-dir", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--mode", choices=["r2s", "droid"], default="r2s")
    ap.add_argument("--seeds", type=int, nargs=2, default=[1000, 1100], help="first and last + 1")
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--max-ticks", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    seeds = list(range(*a.seeds))
    parts = [seeds[i::a.workers] for i in range(a.workers)]
    jobs = [(a.robot_dir, a.host, a.port, a.mode, p, a.replan, a.max_ticks) for p in parts if p]
    t0 = time.time()
    with Pool(len(jobs)) as pool:
        rows = sorted((r for part in pool.map(_worker, jobs) for r in part), key=lambda r: r["seed"])
    k = sum(r["success"] for r in rows)
    summary = {"label": a.label, "mode": a.mode, "robot_dir": a.robot_dir.name, "episodes": len(rows), "successes": k,
               "success_rate": k / len(rows), "wilson95": wilson(k, len(rows)), "replan": a.replan,
               "max_ticks": a.max_ticks, "seconds": time.time() - t0, "episodes_detail": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k2: v for k2, v in summary.items() if k2 != "episodes_detail"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
