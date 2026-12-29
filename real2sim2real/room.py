"""3D Gaussians from one camera, and a new place for the target of a TidyBot task.

`draw` renders a splat with gsplat: colour and depth. scan_assets.py and tidy_up.py call it.
`shuffle` slides the target of a task to a free place on the table.
"""
from __future__ import annotations

import numpy as np


def shuffle(env, seed: int | None) -> None:
    """Everything as in the film. With a seed, the target slides to a new free place and keeps its rotation."""
    if seed is None:
        env.reset(None, randomize=False)
        return
    from .core.audit import GuardedSim
    target, goal = env.task.target, np.array(env.task.raw["goal_region"]["center"])[:2]
    joint = {n: env.m.jnt_qposadr[np.flatnonzero(env.m.jnt_bodyid == env.body[n])[0]] for n in env.movable}
    for k in range(200):
        env.reset(seed * 1000 + k)
        place = env.object_center(target)[:2].copy()                       # drawn by the task, on the table and in reach
        for a in joint.values():
            env.d.qpos[a:a + 7] = env._q0[a:a + 7]
        env.mj.mj_forward(env.m, env.d)
        env.d.qpos[joint[target]:joint[target] + 2] += place - env.object_center(target)[:2]
        env.mj.mj_forward(env.m, env.d)
        if all(np.linalg.norm(place - p) > 0.12 for p in [goal, *(env.object_center(n)[:2] for n in env.task.others)]):
            break
    else:
        raise RuntimeError(f"no free place for the {target}")
    env.start = {n: env.object_center(n) for n in env.movable}
    env.sim = GuardedSim(env.m, env.d, env.movable, n_substeps=1)          # from here on only the robot may move things


def draw(gaussians: dict, K: np.ndarray, T_cw: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """The Gaussians from one camera: colour, and metres to the surface (infinite where the picture is empty).

    gaussians: tensors place, turn (w, x, y, z), size, solid (0 to 1), colour (spherical harmonics). T_cw: camera from world.
    """
    import gsplat
    import torch
    gpu = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device="cuda")
    K = gpu(K)
    K[:2, 2] += 0.5                                                        # gsplat counts pixel corners, this K counts pixel centres
    with torch.no_grad():
        out, cover, _ = gsplat.rasterization(gaussians["place"], gaussians["turn"], gaussians["size"], gaussians["solid"], gaussians["colour"], gpu(T_cw)[None], K[None],
                                             w, h, sh_degree=round(gaussians["colour"].shape[1] ** 0.5) - 1, render_mode="RGB+ED")
    out, cover = out[0].cpu().numpy(), cover[0, ..., 0].cpu().numpy()
    return (255 * out[..., :3].clip(0, 1)).astype(np.uint8), np.where(cover > 0.5, out[..., 3], np.inf)
