"""Physics once, looks many times: record a demonstration without a camera, then draw it under any number of looks.

    demos/demos.tidybot_relook/episodes/episode_NNNNNN_lKK.npz    same fields as demos.tidybot_expert, plus look and qpos

InSpatio-R2S2R splits collection the same way (src/r2s2r/collect/pipeline/render.py): failed attempts cost no rendering, and
states, actions and the success label exist before the first image. Its randomization needs Isaac Sim and scanned
materials. Here a look is a change of colors, lights and camera signal on a MuJoCo model: weaker, but it runs on any
machine. sample_look() never touches a geom of an object that the instruction can name, and never a camera pose.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from ..core.bundle import SceneBundle
from ..robots import tidybot as T

CLEAN_SHARE = 0.3  # report, table 8: 30 % of the training episodes keep the calibrated look
TRAIN_HUES, HELD_OUT_HUES = ((0.0, 0.55),), ((0.62, 0.95),)  # furniture colors: training never shows blue to pink


def _hsv(h, s, v) -> np.ndarray:
    import colorsys
    return np.array(colorsys.hsv_to_rgb(h % 1.0, s, v))


def sample_look(rng: np.random.Generator, split: str = "train") -> dict:
    """split "clean": the scene as built. "train": random. "ood": held-out furniture hues and one colored light."""
    if split == "clean" or (split == "train" and rng.random() < CLEAN_SHARE):
        return {"split": "clean"}
    lo, hi = (HELD_OUT_HUES if split == "ood" else TRAIN_HUES)[0]
    look = {"split": split, "ev": rng.uniform(-0.3, 0.3), "gain": (1 + rng.uniform(-0.035, 0.035, 3)).tolist(),
            "noise": 1.25, "noise_seed": int(rng.integers(2**31)),
            "support": _hsv(rng.uniform(lo, hi), rng.uniform(0.1, 0.8), rng.uniform(0.25, 0.95)).tolist(),
            "room": _hsv(rng.uniform(lo, hi), rng.uniform(0.0, 0.5), rng.uniform(0.4, 0.95)).tolist(),
            "light_pos": [*rng.uniform(-1.5, 1.5, 2).tolist(), rng.uniform(1.8, 3.2)],
            "light": (rng.uniform(0.3, 1.0) * np.ones(3)).tolist(), "ambient": rng.uniform(0.15, 0.5)}
    if split == "ood":
        look["light"] = _hsv(rng.uniform(0, 1), 0.8, 1.0).tolist()
    return look


class Looks:
    """Draws one model under looks. Restores the original appearance before each new look."""

    FIELDS = ("geom_rgba", "light_pos", "light_dir", "light_diffuse")

    def __init__(self, m, supports: list[str], cameras: tuple[str, ...], size: int = T.IMAGE_SIZE):
        import mujoco
        self.mj, self.m, self.d, self.cameras = mujoco, m, mujoco.MjData(m), cameras
        self.keep = {f: getattr(m, f).copy() for f in self.FIELDS}
        self.head = (m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy())
        ids = {m.body(s).id for s in supports}
        self.support = [g for g in range(m.ngeom) if m.geom_bodyid[g] in ids and m.geom_rgba[g, 3] > 0 and m.geom_group[g] == 2]
        self.room = [g for g in range(m.ngeom) if m.geom(g).name.startswith("background_visual")]
        self.r = mujoco.Renderer(m, size, size)
        self.look: dict = {}

    def set(self, look: dict) -> None:
        m, self.look = self.m, look
        for f, v in self.keep.items():
            getattr(m, f)[:] = v
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = self.head
        if look["split"] == "clean":
            return
        m.geom_rgba[self.support, :3], m.geom_rgba[self.room, :3] = look["support"], look["room"]
        m.vis.headlight.ambient[:] = look["ambient"]
        m.vis.headlight.diffuse[:] = 0.3
        if m.nlight:
            p = np.array(look["light_pos"])
            m.light_pos[0], m.light_dir[0], m.light_diffuse[0] = p, -p / np.linalg.norm(p), look["light"]

    def draw(self, qpos: np.ndarray, frame: int = 0) -> list[np.ndarray]:
        """No physics: write the joint positions, place the bodies, render. Then the signal of the camera."""
        # mj_step leaves the body poses one step behind qpos, so the pictures of demos.tidybot_expert are 2 ms older than
        # their state. Here both show the same instant. With updated body poses the two agree to one gray level.
        self.d.qpos[:] = qpos
        self.mj.mj_forward(self.m, self.d)
        out = []
        for k, cam in enumerate(self.cameras):
            self.r.update_scene(self.d, camera=cam)
            img = self.r.render().copy()
            if self.look.get("split", "clean") != "clean":
                rng = np.random.default_rng([self.look["noise_seed"], k, frame])
                x = img.astype(np.float32) * 2 ** self.look["ev"] * np.array(self.look["gain"], np.float32)
                img = np.clip(x + rng.normal(0, self.look["noise"], img.shape), 0, 255).astype(np.uint8)
            out.append(img)
        return out

    def close(self) -> None:
        self.r.close()


class PhysicsOnly(T.TidyBotEnv):
    """The environment of the expert without a renderer: where it would take a picture, it notes qpos."""

    def reset(self, seed, randomize=True) -> None:
        self.track = []
        super().reset(seed, randomize)

    def render(self):
        self.track.append(self.d.qpos.copy())
        return np.zeros((1, 1, 3), np.uint8), np.zeros((1, 1, 3), np.uint8)


_W: dict = {}


def _init(robot_dir: str) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    task = T.Task.from_json(json.loads((Path(robot_dir) / "task.json").read_text()))
    env = PhysicsOnly(Path(robot_dir) / task.raw["scene_xml"], task)
    _W.update(env=env, looks=Looks(env.m, [task.support], ("exterior", T.PREFIX + "wrist")))


def _episode(args) -> dict:
    index, seed, n_looks, look_seed, split, out = args
    env, looks = _W["env"], _W["looks"]
    t0 = time.time()
    r = T.run_episode(env, seed, record=True)
    t1 = time.time()
    row = {"index": index, "seed": seed, "success": bool(r["success"]), "failure_mode": r["failure_mode"],
           "steps": len(env.track), "physics_s": t1 - t0, "files": [], "looks": []}
    if not r["success"]:
        return {**row, "render_s": 0.0}
    track = np.array(env.track)
    for k in range(n_looks):
        look = sample_look(np.random.default_rng([look_seed, seed, k]), split)
        looks.set(look)
        views = [looks.draw(q, i) for i, q in enumerate(track)]
        arrays = {**r["arrays"], "exterior_rgb": np.array([v[0] for v in views]), "wrist_rgb": np.array([v[1] for v in views])}
        path = Path(out) / "episodes" / f"episode_{index:06d}_l{k:02d}.npz"
        T.save_episode(path, {**r, "arrays": arrays}, env.task, float(env.m.opt.timestep), qpos=track,
                       look=np.array(json.dumps(look)))
        row["files"].append(f"episodes/{path.name}")
        row["looks"].append(look["split"])
    return {**row, "render_s": time.time() - t1}


def demos(scene: Path, out: Path, params: dict) -> dict:
    """The expert episodes of a qualified scene, each successful one under n_looks looks."""
    from ..plugins.qualify import require_pass
    if params.get("require_qualified", True):
        require_pass(scene)
    rdir = SceneBundle(scene).stage_dir("robot", params.get("robot", "robot.tidybot"))
    n, seed = int(params.get("n_episodes", 50)), int(params.get("seed", 0))
    workers = min(n, int(params.get("workers") or min(32, os.cpu_count() or 1)))
    (Path(out) / "episodes").mkdir(parents=True, exist_ok=True)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    jobs = [(i, seed + i, int(params.get("n_looks", 4)), int(params.get("look_seed", 0)), params.get("split", "train"), str(out))
            for i in range(n)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(str(rdir),)) as pool:
        rows = pool.map(_episode, jobs, chunksize=1)
    stats = {"episodes": n, "successes": sum(r["success"] for r in rows), "datasets_episodes": sum(len(r["files"]) for r in rows),
             "clean_looks": sum(x == "clean" for r in rows for x in r["looks"]), "seconds": round(time.time() - t0, 1),
             "physics_s_mean": float(np.mean([r["physics_s"] for r in rows])),
             "render_s_per_look_mean": float(np.mean([r["render_s"] / max(1, len(r["files"])) for r in rows if r["files"]] or [0]))}
    (Path(out) / "demo_stats.json").write_text(json.dumps({**stats, "rows": rows}, indent=1) + "\n")
    return stats


def replay_check(robot_dir: Path, seed: int = 3) -> dict:
    """Is a clean relook the same data as the normal recording? Compares states, actions and pixels of one episode."""
    import mujoco

    class PosesFirst(T.TidyBotEnv):
        def render(self):
            for step in (mujoco.mj_kinematics, mujoco.mj_comPos, mujoco.mj_camlight):
                step(self.m, self.d)
            return super().render()

    task = T.Task.from_json(json.loads((Path(robot_dir) / "task.json").read_text()))
    xml = Path(robot_dir) / task.raw["scene_xml"]
    env = PhysicsOnly(xml, task)
    r = T.run_episode(env, seed, record=True)
    looks = Looks(env.m, [task.support], ("exterior", T.PREFIX + "wrist"))
    looks.set({"split": "clean"})
    views = [looks.draw(q) for q in env.track]
    out = {"seed": seed, "frames": len(views)}
    for name, cls in (("recorded as usual", T.TidyBotEnv), ("body poses updated before the picture", PosesFirst)):
        a = T.run_episode(cls(xml, task), seed, record=True)["arrays"]
        d = [np.abs(a[k].astype(int) - np.array([v[j] for v in views])) for j, k in enumerate(("exterior_rgb", "wrist_rgb"))]
        out[name] = {"same_state_and_actions": all(np.array_equal(a[k], r["arrays"][k]) for k in ("state", "actions")),
                     "target_pose_difference": float(np.abs(a["target_pose"] - r["arrays"]["target_pose"]).max()),
                     "largest_pixel_difference": int(max(x.max() for x in d)),
                     "share_of_changed_values": [float((x > 0).mean()) for x in d]}
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Compare a clean relook with the normal recording of one episode.")
    ap.add_argument("--scene", type=Path, required=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    res = replay_check(SceneBundle(ap.parse_args().scene).stage_dir("robot", "robot.tidybot"))
    (Path(__file__).resolve().parents[1] / "results" / "r2s2r_replay_check.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
