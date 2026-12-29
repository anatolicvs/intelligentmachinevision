"""SO-101 pick-cube in CPU MuJoCo (MuJoCo Playground): expert demonstrations and closed-loop deployment (ours).

Runs in the Playground environment ($NVLA/playground_src/.venv), from the repository root, with MUJOCO_GL=egl:

  python -m vla.nemotron_vla.so101_sim expert  --expert MODEL.pt --out DIR   # the PPO expert, evaluation episodes
  python -m vla.nemotron_vla.so101_sim collect --expert MODEL.pt --out DIR   # demonstrations with camera images
  python -m vla.nemotron_vla.so101_sim deploy  --port-file FILE  --out DIR   # the VLA server drives the arm

The task is SO101PickCube of MuJoCo Playground, built with the C MuJoCo backend (impl="cpp") on the CPU, as
shared/sim2sim_eval.py builds it. Two changes for this lesson:
- The goal of each episode is one of the named goals in pins.SO101_GOALS, and it stays fixed (no resampling).
- The cameras do not show the goal marker (alpha 0). Only the instruction tells the VLA where the goal is.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys
import time

# Same CPU code path on every CPU type: MKL in its compatible mode, ATen without SIMD dispatch. Without them the
# expert's matrix products and the Playground's torch step round differently on AVX2 and AVX-512 machines, and
# the trajectory diverges after a few steps. Both must be set before torch loads.
os.environ.setdefault("MKL_CBWR", "COMPATIBLE")
os.environ.setdefault("ATEN_CPU_CAPABILITY", "default")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import data, pins, wire

sys.path.insert(0, str(pins.REPO / "shared"))
import sim2sim_eval  # noqa: E402  (applies shared/playground_compat.py)


def cam_key(camera: str) -> str:
    """Array key of a camera: "robot/wrist_cam" -> "wrist_cam"."""
    return camera.split("/")[-1]


class Scene:
    """One SO101PickCube world in CPU MuJoCo with fixed named goals and offscreen cameras."""

    def __init__(self, build_seed: int = pins.SO101_BUILD_SEED):
        # Domain randomization with trigger "startup" (link masses, gains, damping, geom sizes) draws from the
        # global torch generator while the task is built (reaf_sim common/resetter.py, on_startup). Seed it first,
        # else each process simulates a different robot.
        random.seed(build_seed)
        np.random.seed(build_seed)
        torch.manual_seed(build_seed)
        self.wrapped, self.runner_cfg = sim2sim_eval.build(pins.SO101_ENV, "cpp", "cpu")
        env = self.wrapped.env
        self.resetter = next(r for r in env._environment_reset._resetters if type(r).__name__ == "PickCubeResetter")
        self.resetter._resampling_time_range = (1e9, 1e9)          # the goal stays where the instruction puts it
        sim = env._device_layer._simulator
        self.m, self.d = sim._model, sim._data
        self.dt = float(env.device_layer.control_timestep)
        self.cube = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "cube/cube")
        target = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "target/target")
        self.m.geom_rgba[target, 3] = 0.0                            # hide the goal marker from the cameras
        self.renderer = mujoco.Renderer(self.m, pins.SO101_IMAGE, pins.SO101_IMAGE)
        self.goal = ""

    def steps(self, seconds: float) -> int:
        return int(round(seconds / self.dt))

    def reset(self, goal: str, seed: int):
        self.resetter._target_pos_range = tuple((v, v) for v in pins.SO101_GOALS[goal])
        torch.manual_seed(seed)
        obs, _ = self.wrapped.reset()
        self.goal = goal
        return obs

    def images(self) -> dict[str, np.ndarray]:
        out = {}
        for cam in pins.SO101_CAMERAS:
            self.renderer.update_scene(self.d, camera=cam)
            out[cam_key(cam)] = self.renderer.render().copy()
        return out

    def step(self, action: torch.Tensor):
        obs, _, dones, _ = self.wrapped.step(action)
        return obs, bool(dones.any())

    def outcome(self) -> dict:
        cube = self.d.xpos[self.cube].copy()
        dist = {g: float(np.linalg.norm(cube - np.asarray(p))) for g, p in pins.SO101_GOALS.items()}
        return {"goal": self.goal, "cube": [round(float(v), 4) for v in cube],
                "dist": {g: round(v, 4) for g, v in dist.items()},
                "nearest": min(dist, key=dist.get),
                "success": bool(dist[self.goal] < pins.SO101_SUCCESS_RADIUS)}


def load_expert(scene: Scene, path: pathlib.Path):
    actor, ckpt = sim2sim_eval.load_actor(scene.wrapped, scene.runner_cfg, path, "cpu")
    return actor, ckpt


def run_episode(scene: Scene, act, goal: str, seed: int, steps: int, record: bool, cams: bool) -> dict:
    """Run one episode. act(obs, images) -> action (6,): obs is the observation TensorDict of the task.

    Returns {"outcome": ..., "arrays": ...}; the arrays (obs, actions, images_<camera>) only if `record`.
    """
    obs = scene.reset(goal, seed)
    frames = {cam_key(c): [] for c in pins.SO101_CAMERAS}
    obs_log, act_log = [], []
    start, n = time.time(), 0
    for _ in range(steps):
        imgs = scene.images() if cams else {}
        a = np.asarray(act(obs, imgs), dtype=np.float32).reshape(-1)
        if record:
            obs_log.append(obs["policy"][0].numpy().astype(np.float32))
            act_log.append(a)
            for k, v in imgs.items():
                frames[k].append(v)
        obs, done = scene.step(torch.from_numpy(a).unsqueeze(0))
        n += 1
        if done:
            break
    out = scene.outcome()
    out.update(seed=seed, steps=n, seconds=round(time.time() - start, 2))
    arrays = {}
    if record:
        arrays = {"obs": np.stack(obs_log), "actions": np.stack(act_log)}
        arrays.update({f"images_{k}": np.stack(v) for k, v in frames.items() if v})
    return {"outcome": out, "arrays": arrays}


def expert_act(actor):
    def act(obs, _imgs):
        with torch.inference_mode():
            return actor(obs)[0].numpy()
    return act


def summarize(records: list[dict]) -> dict:
    out = {}
    for g in pins.SO101_GOALS:
        rs = [r for r in records if r["goal"] == g]
        k = sum(r["success"] for r in rs)
        out[g] = {"episodes": len(rs), "success": k, "rate": k / max(1, len(rs)), "wilson95": data.wilson(k, len(rs)),
                  "nearest_is_goal": sum(r["nearest"] == g for r in rs)}
    k = sum(r["success"] for r in records)
    out["all"] = {"episodes": len(records), "success": k, "rate": k / max(1, len(records)),
                  "wilson95": data.wilson(k, len(records)),
                  "nearest_is_goal": sum(r["nearest"] == r["goal"] for r in records)}
    return out


def cmd_expert(args) -> int:
    scene = Scene()
    actor, ckpt = load_expert(scene, args.expert)
    act = expert_act(actor)
    records = []
    for i, goal, seed in data.episode_plan(pins.SO101_EVAL_SEED, args.episodes, list(pins.SO101_GOALS)):
        r = run_episode(scene, act, goal, seed, scene.steps(pins.SO101_EVAL_SECONDS), record=False, cams=False)["outcome"]
        records.append(r)
        print(f"[expert] {i:3d} {goal:5s} seed {seed} success {r['success']} dist {r['dist'][goal]:.3f}", flush=True)
    result = {"policy": "expert", "checkpoint": str(ckpt), "summary": summarize(records), "episodes": records}
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "expert_eval.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"[expert] success {result['summary']['all']['success']}/{len(records)} -> {out / 'expert_eval.json'}")
    return 0


def cmd_collect(args) -> int:
    scene = Scene()
    actor, ckpt = load_expert(scene, args.expert)
    act = expert_act(actor)
    out = pathlib.Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    steps = scene.steps(pins.SO101_COLLECT_SECONDS)
    goals = list(pins.SO101_GOALS)
    records = []
    for i, goal, seed in data.episode_plan(pins.SO101_COLLECT_SEED, args.episodes, list(pins.SO101_GOALS)):
        ep = run_episode(scene, act, goal, seed, steps, record=True, cams=True)
        r, arrays = ep["outcome"], ep["arrays"]
        n = len(arrays["obs"])
        arrays["instruction_id"] = np.full(n, goals.index(goal), np.int32)
        arrays["step"] = np.arange(n, dtype=np.int32)
        r.update(episode=i,
                 digest=data.save(out / "episodes" / f"ep_{i:04d}.npz", arrays,
                                  {"episode": i, "goal": goal, "seed": seed, "outcome": dict(r)}),
                 physics_digest=data.digest({"obs": arrays["obs"], "actions": arrays["actions"]}))
        records.append(r)
        print(f"[collect] {i:3d} {goal:5s} seed {seed} steps {r['steps']} success {r['success']} "
              f"dist {r['dist'][goal]:.3f} {r['seconds']:.1f}s", flush=True)
    meta = {
        "env": pins.SO101_ENV, "playground_commit": pins.PLAYGROUND_COMMIT, "expert": str(ckpt),
        "cameras": [cam_key(c) for c in pins.SO101_CAMERAS], "image": pins.SO101_IMAGE,
        "goals": pins.SO101_GOALS, "instructions": [pins.SO101_INSTRUCTIONS[g] for g in goals],
        "obs_layout": {"joint_pos": [0, 6], "joint_vel": [6, 12], "gripper_to_cube": [12, 15],
                       "cube_to_goal": [15, 18], "last_action": [18, 24]},
        "control_dt": scene.dt, "steps_per_episode": steps, "seed": pins.SO101_COLLECT_SEED,
        "summary": summarize(records), "episodes": records,
        # Digests over all episodes. Images come from the GPU renderer; physics (obs, actions) only from CPU MuJoCo.
        "digest": chain([r["digest"] for r in records]),
        "physics_digest": chain([r["physics_digest"] for r in records]),
    }
    (out / "demos.json").write_text(json.dumps(meta, indent=1) + "\n")
    s = meta["summary"]["all"]
    print(f"[collect] {len(records)} episodes, {sum(r['steps'] for r in records)} steps, expert success "
          f"{s['success']}/{s['episodes']}, physics digest {meta['physics_digest'][:16]} -> {out}")
    return 0


def chain(digests: list[str]) -> str:
    import hashlib
    return hashlib.sha256("\n".join(digests).encode()).hexdigest()


def cmd_deploy(args) -> int:
    port_file = pathlib.Path(args.port_file)
    deadline = time.time() + args.wait
    while not port_file.is_file():
        if time.time() > deadline:
            raise SystemExit(f"[deploy] no server: {port_file} did not appear in {args.wait} s")
        time.sleep(1.0)
    client = wire.Client(int(port_file.read_text().strip()))
    hello, _ = client.call({"op": "hello"})
    print(f"[deploy] server: {hello}", flush=True)
    scene = Scene()
    steps = scene.steps(pins.SO101_EVAL_SECONDS)
    sets = {"train": pins.SO101_INSTRUCTIONS, "paraphrase": pins.SO101_PARAPHRASES}
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def act(obs, imgs):
        o = obs["policy"][0].numpy().astype(np.float32)
        _, arrays = client.call({"op": "act"}, {"obs": o, **{f"images_{k}": v for k, v in imgs.items()}})
        return arrays["action"]

    result = {"policy": hello, "instruction_sets": {}}
    videos = {}
    for set_name, texts in sets.items():
        records = []
        for i, goal, seed in data.episode_plan(pins.SO101_EVAL_SEED, args.episodes, list(pins.SO101_GOALS)):
            client.call({"op": "reset", "instruction": texts[goal], "seed": seed})
            ep = run_episode(scene, act, goal, seed, steps, record=(i < len(pins.SO101_GOALS)), cams=True)
            r = ep["outcome"]
            r["instruction"] = texts[goal]
            records.append(r)
            if ep["arrays"]:
                videos[f"{set_name}_{goal}"] = ep["arrays"][f"images_{cam_key(pins.SO101_CAMERAS[0])}"]
            print(f"[deploy] {set_name:10s} {i:3d} {goal:5s} seed {seed} success {r['success']} "
                  f"dist {r['dist'][goal]:.3f} nearest {r['nearest']} {r['seconds']:.1f}s", flush=True)
        result["instruction_sets"][set_name] = {"summary": summarize(records), "episodes": records}
    client.close()
    (out / "deploy.json").write_text(json.dumps(result, indent=1) + "\n")
    np.savez_compressed(out / "deploy_frames.npz", **videos)
    for set_name, block in result["instruction_sets"].items():
        s = block["summary"]["all"]
        print(f"[deploy] {set_name}: success {s['success']}/{s['episodes']} wilson95 "
              f"[{s['wilson95'][0]:.2f}, {s['wilson95'][1]:.2f}]")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("expert")
    p.add_argument("--expert", type=pathlib.Path, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=pins.SO101_EVAL_EPISODES, help="for each goal")
    p = sub.add_parser("collect")
    p.add_argument("--expert", type=pathlib.Path, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=pins.SO101_COLLECT_EPISODES, help="for each goal")
    p = sub.add_parser("deploy")
    p.add_argument("--port-file", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=pins.SO101_EVAL_EPISODES, help="for each goal")
    p.add_argument("--wait", type=float, default=1800.0, help="seconds to wait for the server")
    args = parser.parse_args()
    return {"expert": cmd_expert, "collect": cmd_collect, "deploy": cmd_deploy}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
