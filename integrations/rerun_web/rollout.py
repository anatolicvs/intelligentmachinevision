"""Record SO-101 pick-cube episodes for the Rerun web viewer (ours): stage 1 of 2.

This stage runs in the Playground environment of the Nemotron-VLA lesson, because the scene comes from
vla/nemotron_vla/so101_sim.py (MuJoCo Playground task SO101PickCube in CPU MuJoCo). It writes one .npz file for
each episode: the visual geometry of the compiled model, the exact body and camera poses of each state, the camera
images, joint positions, actions and the outcome. Stage 2 (write_rrd.py) turns that file into a .rrd recording.

From the repository root, with MUJOCO_GL=egl:

  PGPY=$IMV_DATA/nemotron_vla/playground_src/.venv/bin/python
  $PGPY -m integrations.rerun_web.rollout expert --expert MODEL.pt --episodes left:10000 right:10001 --out DIR
  $PGPY -m integrations.rerun_web.rollout vla --port-file FILE --set train --episodes left:10000 --out DIR

The control loop is the loop of so101_sim.run_episode: render, act, step. The recorder only reads MjData.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

# The same CPU code path on every CPU type, as in so101_sim.py: set before torch loads.
os.environ.setdefault("MKL_CBWR", "COMPATIBLE")
os.environ.setdefault("ATEN_CPU_CAPABILITY", "default")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from vla.nemotron_vla import pins, so101_sim, wire  # noqa: E402

# Geom groups that MuJoCo draws by default (0, 1, 2). Groups 3 and 4 hold the collision geoms of the SO-101 model.
VISUAL_GROUPS = (0, 1, 2)
GEOM_KIND = {int(mujoco.mjtGeom.mjGEOM_MESH): "mesh", int(mujoco.mjtGeom.mjGEOM_BOX): "box",
             int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder", int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere"}
INSTRUCTION_SETS = {"train": pins.SO101_INSTRUCTIONS, "paraphrase": pins.SO101_PARAPHRASES}


def name(m: mujoco.MjModel, kind: mujoco.mjtObj, i: int) -> str:
    return mujoco.mj_id2name(m, kind, i) or f"{kind.name.lower()}_{i}"


def visual_geoms(m: mujoco.MjModel) -> list[int]:
    """Geoms that the default MuJoCo view draws: groups 0 to 2, not transparent, no plane."""
    out = []
    for g in range(m.ngeom):
        rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
        if m.geom_group[g] in VISUAL_GROUPS and rgba[3] > 0 and int(m.geom_type[g]) in GEOM_KIND:
            out.append(g)
    return out


def geometry(m: mujoco.MjModel) -> tuple[dict, dict[str, np.ndarray]]:
    """The visual geometry of the compiled model: one record for each geom, mesh arrays by geom index.

    Pose of a geom in its body frame: geom_pos, geom_quat (w, x, y, z). Mesh vertices are in the geom frame:
    the compiler moves each mesh into its own frame and puts that offset into geom_pos and geom_quat.
    """
    geoms, arrays = [], {}
    bodies = sorted({int(m.geom_bodyid[g]) for g in visual_geoms(m)})
    for g in visual_geoms(m):
        rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
        rec = {"index": g, "name": name(m, mujoco.mjtObj.mjOBJ_GEOM, g), "kind": GEOM_KIND[int(m.geom_type[g])],
               "body": name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])),
               "pos": m.geom_pos[g].round(7).tolist(), "quat_wxyz": m.geom_quat[g].round(7).tolist(),
               "size": m.geom_size[g].round(7).tolist(), "rgba": rgba.round(4).tolist()}
        if rec["kind"] == "mesh":
            k = int(m.geom_dataid[g])
            v0, nv = m.mesh_vertadr[k], m.mesh_vertnum[k]
            f0, nf = m.mesh_faceadr[k], m.mesh_facenum[k]
            arrays[f"mesh_vert_{g}"] = m.mesh_vert[v0:v0 + nv].astype(np.float32)
            arrays[f"mesh_face_{g}"] = m.mesh_face[f0:f0 + nf].astype(np.int32)
            rec["mesh"] = name(m, mujoco.mjtObj.mjOBJ_MESH, k)
        geoms.append(rec)
    cams = [{"name": so101_sim.cam_key(name(m, mujoco.mjtObj.mjOBJ_CAMERA, c)), "fovy_deg": float(m.cam_fovy[c])}
            for c in range(m.ncam)]
    return {"geoms": geoms, "bodies": [name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies],
            "body_ids": bodies, "cameras": cams}, arrays


def robot_joints(m: mujoco.MjModel) -> list[int]:
    """The six hinge joints of the arm, in actuator order."""
    return [int(m.actuator_trnid[u, 0]) for u in range(m.nu)]


class Recorder:
    """Reads one state of MjData: body poses, camera poses, joint positions, cube position."""

    def __init__(self, scene: so101_sim.Scene, body_ids: list[int]):
        self.scene, self.body_ids = scene, body_ids
        m = scene.m
        self.qadr = [int(m.jnt_qposadr[j]) for j in robot_joints(m)]
        self.joint_names = [name(m, mujoco.mjtObj.mjOBJ_JOINT, j).split("/")[-1] for j in robot_joints(m)]
        self.rows = {k: [] for k in ("body_pos", "body_quat_wxyz", "cam_pos", "cam_mat", "qpos", "cube")}
        self.images = {so101_sim.cam_key(c): [] for c in pins.SO101_CAMERAS}

    def snap(self, images: dict[str, np.ndarray]) -> None:
        d = self.scene.d
        self.rows["body_pos"].append(d.xpos[self.body_ids].astype(np.float32))
        self.rows["body_quat_wxyz"].append(d.xquat[self.body_ids].astype(np.float32))
        self.rows["cam_pos"].append(d.cam_xpos.astype(np.float32))
        self.rows["cam_mat"].append(d.cam_xmat.reshape(-1, 3, 3).astype(np.float32))
        self.rows["qpos"].append(d.qpos[self.qadr].astype(np.float32))
        self.rows["cube"].append(d.xpos[self.scene.cube].astype(np.float32))
        for k, v in images.items():
            self.images[k].append(v)

    def arrays(self) -> dict[str, np.ndarray]:
        out = {k: np.stack(v) for k, v in self.rows.items()}
        out.update({f"image_{k}": np.stack(v) for k, v in self.images.items()})
        return out


def run(scene: so101_sim.Scene, act, goal: str, seed: int, steps: int, body_ids: list[int]) -> dict:
    """One episode with the loop of so101_sim.run_episode. State k is the state before action k.

    The arrays hold n + 1 states (the last one is the state that the outcome measures) and n actions.
    """
    obs = scene.reset(goal, seed)
    rec = Recorder(scene, body_ids)
    actions, observations = [], []
    start, n = time.time(), 0
    for _ in range(steps):
        imgs = scene.images()
        a = np.asarray(act(obs, imgs), dtype=np.float32).reshape(-1)
        rec.snap(imgs)
        observations.append(obs["policy"][0].numpy().astype(np.float32))
        actions.append(a)
        obs, done = scene.step(torch.from_numpy(a).unsqueeze(0))
        n += 1
        if done:
            break
    rec.snap(scene.images())
    out = scene.outcome()
    out.update(seed=seed, steps=n, seconds=round(time.time() - start, 2))
    arrays = rec.arrays()
    arrays["actions"] = np.stack(actions)
    arrays["obs"] = np.stack(observations)
    return {"outcome": out, "arrays": arrays, "joint_names": rec.joint_names}


def parse_episodes(items: list[str]) -> list[tuple[str, int]]:
    """["left:10000", "right:10001"] -> [("left", 10000), ("right", 10001)]."""
    out = []
    for item in items:
        goal, _, seed = item.partition(":")
        if goal not in pins.SO101_GOALS or not seed.isdigit():
            raise SystemExit(f"bad episode {item!r}: use GOAL:SEED with GOAL in {list(pins.SO101_GOALS)}")
        out.append((goal, int(seed)))
    return out


def save(out_dir: pathlib.Path, stem: str, episode: dict, static: tuple[dict, dict], meta: dict,
         dt: float) -> pathlib.Path:
    geo, mesh_arrays = static
    meta = dict(meta, geometry=geo, joint_names=episode["joint_names"], outcome=episode["outcome"],
                control_dt=dt, goals=pins.SO101_GOALS, success_radius=pins.SO101_SUCCESS_RADIUS,
                image_size=pins.SO101_IMAGE, mujoco=mujoco.__version__, playground_commit=pins.PLAYGROUND_COMMIT)
    path = out_dir / f"{stem}.npz"
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **episode["arrays"], **mesh_arrays)
    return path


def cmd_expert(args) -> int:
    scene = so101_sim.Scene()
    static = geometry(scene.m)
    actor, ckpt = so101_sim.load_expert(scene, args.expert)
    act = so101_sim.expert_act(actor)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for goal, seed in parse_episodes(args.episodes):
        ep = run(scene, act, goal, seed, scene.steps(pins.SO101_EVAL_SECONDS), static[0]["body_ids"])
        meta = {"policy": "expert", "policy_label": "PPO expert (state, sees the goal)",
                "checkpoint": pathlib.Path(str(ckpt)).name, "instruction": None, "instruction_set": None}
        path = save(out_dir, f"expert_{goal}_{seed}", ep, static, meta, scene.dt)
        o = ep["outcome"]
        print(f"[rollout] expert {goal} seed {seed} success {o['success']} dist {o['dist'][goal]:.3f} "
              f"nearest {o['nearest']} steps {o['steps']} {o['seconds']:.1f}s -> {path}", flush=True)
    return 0


def cmd_vla(args) -> int:
    port_file = pathlib.Path(args.port_file)
    deadline = time.time() + args.wait
    while not port_file.is_file():
        if time.time() > deadline:
            raise SystemExit(f"[rollout] no server: {port_file} did not appear in {args.wait} s")
        time.sleep(1.0)
    client = wire.Client(int(port_file.read_text().strip()))
    hello, _ = client.call({"op": "hello"})
    print(f"[rollout] server: {hello}", flush=True)
    scene = so101_sim.Scene()
    static = geometry(scene.m)
    texts = INSTRUCTION_SETS[args.set]
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def act(obs, imgs):
        o = obs["policy"][0].numpy().astype(np.float32)
        _, arrays = client.call({"op": "act"}, {"obs": o, **{f"images_{k}": v for k, v in imgs.items()}})
        return arrays["action"]

    try:
        for goal, seed in parse_episodes(args.episodes):
            client.call({"op": "reset", "instruction": texts[goal], "seed": seed})
            ep = run(scene, act, goal, seed, scene.steps(pins.SO101_EVAL_SECONDS), static[0]["body_ids"])
            meta = {"policy": hello["name"], "policy_label": args.label or hello["name"],
                    "checkpoint": f"{hello['name']}.pt", "instruction": texts[goal], "instruction_set": args.set,
                    "server": hello, "gpu": args.gpu_name}
            path = save(out_dir, f"{hello['name']}_{args.set}_{goal}_{seed}", ep, static, meta, scene.dt)
            o = ep["outcome"]
            print(f"[rollout] {hello['name']} {args.set} {goal} seed {seed} success {o['success']} "
                  f"dist {o['dist'][goal]:.3f} nearest {o['nearest']} {o['seconds']:.1f}s -> {path}", flush=True)
    finally:
        client.close()  # sends "bye": the server exits
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("expert", help="the PPO expert (CPU)")
    p.add_argument("--expert", type=pathlib.Path, required=True)
    p.add_argument("--episodes", nargs="+", default=["left:10000", "right:10001"])
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    p = sub.add_parser("vla", help="a VLA checkpoint behind vla/nemotron_vla/serve.py")
    p.add_argument("--port-file", required=True)
    p.add_argument("--set", choices=sorted(INSTRUCTION_SETS), default="train")
    p.add_argument("--episodes", nargs="+", default=["left:10000", "right:10001"])
    p.add_argument("--label", default="")
    p.add_argument("--gpu-name", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--wait", type=float, default=1800.0)
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    return {"expert": cmd_expert, "vla": cmd_vla}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
