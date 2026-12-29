"""Expert demonstrations and reconstruction captures in the MuJoCo world (ours). Playground environment.

  python -m imitation_learning.robosplat.collect meta                # facts of the world: action map, bodies
  python -m imitation_learning.robosplat.collect source              # the ONE source demonstration
  python -m imitation_learning.robosplat.collect real --n 440        # expert demonstrations at random cube poses
  python -m imitation_learning.robosplat.collect capture             # multi-view RGB, depth, segmentation

Each demonstration file holds, for every control step t (before the action of step t): the six joint positions
q, the action, the cube pose, the gripper site pose, the poses of the robot bodies, and the images of the two
policy cameras. The images come from the MuJoCo renderer: in this lesson they play the real camera.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import parallel, pins


def setup_world(expert: bool = True) -> dict:
    from . import world as W
    w = W.World()
    return {"world": w, "act": W.load_expert(w) if expert else None}


def cube_sample(seed: int, index: int) -> tuple[float, float, float]:
    """Cube start pose number `index` of a seeded stream: uniform over the Playground range."""
    rng = np.random.default_rng([seed, index])
    return (float(rng.uniform(*pins.CUBE_X)), float(rng.uniform(*pins.CUBE_Y)), float(rng.uniform(*pins.CUBE_YAW)))


def record_episode(w, act, seed: int, cube, steps: int = pins.DEMO_STEPS, images: bool = True) -> dict:
    """Run the expert for `steps` control steps and record every step."""
    obs = w.reset(seed, cube)
    rec = {k: [] for k in ("q", "action", "ctrl", "cube", "site", "bodies")}
    imgs = {c: [] for c in pins.CAMERAS}
    for _ in range(steps):
        if images:
            for c, im in w.render().items():
                imgs[c].append(im)
        a = act(obs)
        rec["q"].append(w.q())
        rec["cube"].append(w.cube_pose())
        rec["site"].append(w.site_pose())
        rec["bodies"].append(w.body_poses())
        rec["action"].append(a)
        obs, _ = w.step(a)
        rec["ctrl"].append(w.d.ctrl[:6].copy())
    ok, dist = w.success()
    out = {k: np.asarray(v, np.float32) for k, v in rec.items()}
    out.update({f"img_{c}": np.asarray(v, np.uint8) for c, v in imgs.items() if v})
    out["meta"] = {"seed": seed, "cube": list(cube), "success": ok, "dist": dist}
    return out


def save_episode(path, ep: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in ep.items() if k != "meta"}
    np.savez_compressed(path, **arrays, meta=json.dumps(ep["meta"]))


def task_real(index: int) -> dict:
    st = parallel.state()
    cube = cube_sample(pins.REAL_SEED, index)
    ep = record_episode(st["world"], st["act"], pins.REAL_SEED * 1000 + index, cube)
    ep["meta"]["index"] = index
    if ep["meta"]["success"]:
        save_episode(pins.path("data", "real", f"ep_{index:04d}.npz"), ep)
    return ep["meta"]


def cmd_meta(_args) -> int:
    import mujoco
    st = setup_world(expert=False)
    w = st["world"]
    w.reset(0)
    scale = []
    for i in range(6):
        a = np.zeros(6, np.float32)
        a[i] = 1.0
        w.step(np.zeros(6, np.float32))
        base = w.d.ctrl[:6].copy()
        w.step(a)
        scale.append(float(w.d.ctrl[i] - base[i]))
    w.step(np.zeros(6, np.float32))
    hover = [float(v) for v in w.d.ctrl[:6]]
    assert np.allclose(hover, pins.HOVER, atol=1e-4), hover
    from . import world as W
    meta = {"action_scale": scale, "hover": hover, "cube_half": w.cube_half, "control_dt": w.dt,
            "robot_bodies": list(W.ROBOT_BODIES), "body_ids": [int(b) for b in w.bodies],
            "joint_range": w.m.jnt_range[[mujoco.mj_name2id(w.m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{j}")
                                          for j in pins.JOINTS]].tolist(),
            "ctrl_range": w.m.actuator_ctrlrange[:6].tolist(), "mujoco": mujoco.__version__}
    out = pins.path("data", "world.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[collect] meta -> {out}: action scale {np.round(scale, 4).tolist()}")
    return 0


def cmd_source(_args) -> int:
    st = setup_world()
    ep = record_episode(st["world"], st["act"], pins.SOURCE_SEED, pins.SOURCE_CUBE)
    save_episode(pins.path("data", "source", "ep_0000.npz"), ep)
    print(f"[collect] source demonstration: success {ep['meta']['success']} dist {ep['meta']['dist']:.4f}")
    return 0 if ep["meta"]["success"] else 1


def cmd_real(args) -> int:
    t0 = time.time()
    metas = parallel.run("imitation_learning.robosplat.collect.task_real", list(range(args.n)), args.workers,
                         "imitation_learning.robosplat.collect.setup_world")
    ok = [m for m in metas if m["success"]]
    summary = {"attempts": len(metas), "success": len(ok), "rate": len(ok) / len(metas),
               "kept": [m["index"] for m in ok], "seconds": round(time.time() - t0, 1), "workers": args.workers,
               "episodes": metas}
    pins.path("data", "real").mkdir(parents=True, exist_ok=True)
    pins.path("data", "real", "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[collect] real: expert success {len(ok)}/{len(metas)} in {summary['seconds']} s")
    return 0


# ---- reconstruction captures -----------------------------------------------------------------------------------
def capture_views(n: int, rng: np.random.Generator, center, spread, dist, elev) -> list[dict]:
    views = []
    for _ in range(n):
        views.append({"lookat": tuple(float(v) for v in np.asarray(center) + rng.uniform(-1, 1, 3) * spread),
                      "distance": float(rng.uniform(*dist)), "azimuth": float(rng.uniform(0, 360)),
                      "elevation": float(rng.uniform(*elev))})
    return views


def render_capture(w, views: list[dict], size: int) -> dict:
    import mujoco

    from . import world as W
    rgb_r = mujoco.Renderer(w.m, size, size)
    dep_r = mujoco.Renderer(w.m, size, size)
    dep_r.enable_depth_rendering()
    seg_r = mujoco.Renderer(w.m, size, size)
    seg_r.enable_segmentation_rendering()
    w.m.vis.global_.fovy = pins.FOVY
    out = {"rgb": [], "depth": [], "seg": [], "c2w": []}
    for v in views:
        cam = w.camera(v)
        for r in (rgb_r, dep_r, seg_r):
            r.update_scene(w.d, camera=cam)
        out["rgb"].append(rgb_r.render().copy())
        out["depth"].append(dep_r.render().astype(np.float32))
        seg = seg_r.render()
        geom = seg[..., 0]
        body = np.where((geom >= 0) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)),
                        w.m.geom_bodyid[np.clip(geom, 0, None)], -1)
        out["seg"].append(body.astype(np.int16))
        out["c2w"].append(W.lookat_frame(**v))
    for r in (rgb_r, dep_r, seg_r):
        r.close()
    res = {k: np.asarray(v) for k, v in out.items()}
    res["K"] = W.intrinsics(pins.FOVY, size)
    return res


def cmd_capture(_args) -> int:
    import mujoco
    st = setup_world(expert=False)
    w = st["world"]
    w.reset(0)
    m, d = w.m, w.d
    rng = np.random.default_rng(pins.CAPTURE_SEED)
    rgba0 = m.geom_rgba.copy()
    # Scene: the robot at HOVER (gripper open), floor, no cube. RoboSplat holds the robot at q_default (Sec. IV-A).
    d.qpos[w.joint_qadr] = pins.HOVER
    d.qpos[w.cube_qadr:w.cube_qadr + 3] = (0.0, 0.0, -5.0)
    m.geom_rgba[w.cube_geom, 3] = 0.0
    mujoco.mj_forward(m, d)
    views = capture_views(pins.CAPTURE_SCENE_VIEWS, rng, (0.15, 0.0, 0.10), (0.10, 0.10, 0.08), (0.35, 1.1),
                          (-80.0, -30.0))
    scene = render_capture(w, views, pins.CAPTURE_SIZE)
    scene["bodies_rest"] = w.body_poses()
    scene["body_ids"] = w.bodies
    scene["views"] = json.dumps(views)
    out = pins.path("capture", "scene.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **scene)
    # Cube: alone (all other geoms hidden), at the source pose; views on the upper half sphere around it.
    m.geom_rgba[:] = rgba0
    m.geom_rgba[:, 3] = 0.0
    m.geom_rgba[w.cube_geom] = rgba0[w.cube_geom]
    x, y, yaw = pins.SOURCE_CUBE
    d.qpos[w.cube_qadr:w.cube_qadr + 3] = (x, y, w.cube_half)
    from . import world as W
    d.qpos[w.cube_qadr + 3:w.cube_qadr + 7] = W.yaw_quat(yaw)
    mujoco.mj_forward(m, d)
    views = capture_views(pins.CAPTURE_CUBE_VIEWS, rng, (x, y, w.cube_half), (0.004, 0.004, 0.004), (0.10, 0.30),
                          (-85.0, -10.0))
    cube = render_capture(w, views, pins.CAPTURE_SIZE)
    cube["mask"] = (cube.pop("seg") == w.cube_body)
    cube["cube_pose"] = w.cube_pose()
    cube["cube_half"] = np.float32(w.cube_half)
    cube["views"] = json.dumps(views)
    np.savez_compressed(pins.path("capture", "cube.npz"), **cube)
    m.geom_rgba[:] = rgba0
    print(f"[collect] capture: {len(scene['rgb'])} scene views, {len(cube['rgb'])} cube views -> {out.parent}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("meta")
    sub.add_parser("source")
    p = sub.add_parser("real")
    p.add_argument("--n", type=int, default=440, help="attempts; the failed ones are not kept")
    p.add_argument("--workers", type=int, default=8)
    sub.add_parser("capture")
    a = ap.parse_args()
    return {"meta": cmd_meta, "source": cmd_source, "real": cmd_real, "capture": cmd_capture}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
