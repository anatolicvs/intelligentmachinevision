"""The SO-101 simulator as a small server for the live test (ours): reset, step, outcome over wire.py.

Runs in the Playground environment of vla/nemotron_vla ($NVLA/playground_src/.venv), from the repository root,
with MUJOCO_GL=egl:

  python -m integrations.rerun_web.live.sim_worker --port-file FILE

The scene is so101_sim.Scene of the Nemotron-VLA lesson (SO101PickCube in CPU MuJoCo, fixed named goals, the
goal marker hidden from the cameras). The loop order is that of so101_sim.run_episode and rollout.run:
state k (observation, both camera images, body poses) comes before action k. The backend owns the loop:

  {"op": "hello"}                    -> geometry of the visual geoms, joint names, control_dt, goals; mesh arrays
  {"op": "reset", "goal", "seed"}    -> state 0
  {"op": "step"} + action            -> state k + 1 and `done`
  {"op": "outcome"}                  -> scene.outcome() plus seed, steps, success_radius

A state carries the raw images (for the policy) and their JPEG bytes (quality 80, as write_rrd.py), so the
backend spends no time on image encoding. The goal of reset only scores the episode: the VLA state columns
never contain it (vla/nemotron_vla/tests/test_nemotron_vla.py), and the cube start depends only on the seed.
"""

from __future__ import annotations

import argparse
import io
import os
import pathlib
import signal
import socket
import sys
import time

# The same CPU code path on every CPU type, as so101_sim.py: set before torch loads.
os.environ.setdefault("MKL_CBWR", "COMPATIBLE")
os.environ.setdefault("ATEN_CPU_CAPABILITY", "default")

import mujoco
import numpy as np
import torch

from integrations.rerun_web import rollout
from vla.nemotron_vla import pins, so101_sim, wire

JPEG_QUALITY = 80


def jpeg(image: np.ndarray, quality: int = JPEG_QUALITY) -> np.ndarray:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=quality)
    return np.frombuffer(buf.getvalue(), np.uint8)


class Worker:
    def __init__(self):
        self.scene = so101_sim.Scene()
        self.static, self.mesh_arrays = rollout.geometry(self.scene.m)
        self.body_ids = self.static["body_ids"]
        m = self.scene.m
        joints = rollout.robot_joints(m)
        self.qadr = [int(m.jnt_qposadr[j]) for j in joints]
        self.joint_names = [rollout.name(m, mujoco.mjtObj.mjOBJ_JOINT, j).split("/")[-1] for j in joints]
        self.steps = self.scene.steps(pins.SO101_EVAL_SECONDS)
        self.obs, self.k, self.seed = None, 0, None

    def hello(self) -> tuple[dict, dict[str, np.ndarray]]:
        meta = {"geometry": self.static, "joint_names": self.joint_names, "control_dt": self.scene.dt,
                "goals": pins.SO101_GOALS, "success_radius": pins.SO101_SUCCESS_RADIUS,
                "image_size": pins.SO101_IMAGE, "steps": self.steps, "mujoco": mujoco.__version__,
                "playground_commit": pins.PLAYGROUND_COMMIT}
        return meta, self.mesh_arrays

    def state(self, done: bool, sim_s: float) -> tuple[dict, dict[str, np.ndarray]]:
        d = self.scene.d
        images = self.scene.images()
        arrays = {"obs": self.obs["policy"][0].numpy().astype(np.float32),
                  "body_pos": d.xpos[self.body_ids].astype(np.float32),
                  "body_quat_wxyz": d.xquat[self.body_ids].astype(np.float32),
                  "cam_pos": d.cam_xpos.astype(np.float32),
                  "cam_mat": d.cam_xmat.reshape(-1, 3, 3).astype(np.float32),
                  "qpos": d.qpos[self.qadr].astype(np.float32),
                  "cube": d.xpos[self.scene.cube].astype(np.float32)}
        for cam, img in images.items():
            arrays[f"images_{cam}"] = img
            arrays[f"jpeg_{cam}"] = jpeg(img)
        return {"step": self.k, "done": done, "sim_s": sim_s}, arrays

    def reset(self, goal: str, seed: int):
        t = time.perf_counter()
        self.obs = self.scene.reset(goal, seed)
        self.k, self.seed = 0, seed
        return self.state(False, time.perf_counter() - t)

    def step(self, action: np.ndarray):
        t = time.perf_counter()
        self.obs, done = self.scene.step(torch.from_numpy(np.asarray(action, np.float32).reshape(1, -1)))
        self.k += 1
        return self.state(done or self.k >= self.steps, time.perf_counter() - t)

    def outcome(self) -> dict:
        out = self.scene.outcome()
        out.update(seed=self.seed, steps=self.k, success_radius=pins.SO101_SUCCESS_RADIUS)
        return out


def serve_client(conn: socket.socket, w: Worker) -> None:
    while True:
        try:
            meta, arrays = wire.recv(conn)
        except (ConnectionError, OSError):
            return
        op = meta.get("op")
        try:
            if op == "hello":
                wire.send(conn, *w.hello())
            elif op == "reset":
                goal = meta["goal"]
                if goal not in pins.SO101_GOALS:
                    raise ValueError(f"goal {goal!r} is not one of {list(pins.SO101_GOALS)}")
                wire.send(conn, *w.reset(goal, int(meta["seed"])))
            elif op == "step":
                if w.obs is None:
                    raise ValueError("step before reset")
                wire.send(conn, *w.step(arrays["action"]))
            elif op == "outcome":
                wire.send(conn, w.outcome())
            elif op == "bye":
                return
            else:
                wire.send(conn, {"error": f"unknown op {op!r}"})
        except (KeyError, ValueError) as error:
            wire.send(conn, {"error": str(error)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port-file", type=pathlib.Path, required=True)
    parser.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    w = Worker()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    tmp = args.port_file.with_suffix(".tmp")
    tmp.write_text(str(port))
    tmp.replace(args.port_file)
    print(f"[sim_worker] SO101PickCube on 127.0.0.1:{port}, {w.steps} steps at {w.scene.dt} s", flush=True)

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        while True:
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                serve_client(conn, w)
            finally:
                conn.close()
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
        args.port_file.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
