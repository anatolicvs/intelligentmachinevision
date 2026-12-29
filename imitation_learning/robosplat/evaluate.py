"""Closed-loop evaluation in the MuJoCo world (ours). Playground environment, CPU workers with EGL.

  python -m imitation_learning.robosplat.evaluate run --runs RUN_DIR [RUN_DIR ...] --axes pose camera --workers 90
  python -m imitation_learning.robosplat.evaluate figure            # first frame of each evaluation axis

Protocol (pins, fixed before any result): for each policy and axis, pins.EVAL_EPISODES episodes of
pins.EVAL_STEPS control steps. Episode i of an axis has the same cube pose, reset seed and change for every policy,
so the comparison is paired. Success: the cube centre is within pins.SUCCESS_RADIUS of pins.GOAL at the last step.
Axes:
  pose      new cube poses (the full Playground range), default look
  camera    both cameras moved within pins.EVAL_CAM_JITTER
  lighting  pins.LIGHTING in turn: dark, bright, green, yellow, flashing red/blue
  table     pins.TABLE_TEXTURES floor textures from the evaluation seed (never in training)
  shape     a cylinder in place of the cube (same colour and size scale)
The expert (state input) runs on the pose and shape axes as a reference: it shows how hard the task itself is.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np

from . import parallel, pins, textures
from .cameras import jitter_camera
from .collect import cube_sample

AXIS_ID = {a: i for i, a in enumerate(pins.AXES)}


def episode_spec(axis: str, i: int) -> dict:
    """Everything that defines episode i of an axis, the same for every policy."""
    k = AXIS_ID[axis]
    spec = {"axis": axis, "i": i, "seed": pins.EVAL_SEED + 1000 * k + i,
            "cube": cube_sample(pins.EVAL_SEED + k, i)}
    if axis == "camera":
        rng = np.random.default_rng([pins.EVAL_SEED, 2, i])
        spec["cams"] = {c: jitter_camera(s, pins.EVAL_CAM_JITTER, rng) for c, s in pins.CAMERAS.items()}
    elif axis == "lighting":
        spec["lighting"] = pins.LIGHTING[i % len(pins.LIGHTING)]
    elif axis == "table":
        spec["texture"] = i % pins.TABLE_TEXTURES
    elif axis == "shape":
        spec["shape"] = pins.NEW_SHAPE
    return spec


def apply_spec(w, spec: dict) -> None:
    import mujoco
    w.restore()
    if "cams" in spec:
        w.cams = spec["cams"]
    if "lighting" in spec:
        w.set_lighting(spec["lighting"])
    if "texture" in spec:
        w.set_floor_texture(textures.make(np.random.default_rng([pins.EVAL_SEED, 3, spec["texture"]])))
    if "shape" in spec:
        w.set_shape(spec["shape"])
    mujoco.mj_forward(w.m, w.d)


def setup_eval() -> dict:
    import torch

    from . import world as W
    torch.set_num_threads(1)
    w = W.World()
    return {"world": w, "expert": W.load_expert(w), "policies": {}}


def run_episode(item: tuple) -> dict:
    """item = (policy path or 'expert', axis, i)."""
    import torch

    from .policy import TemporalEnsemble, load
    st = parallel.state()
    w = st["world"]
    path, axis, i = item
    spec = episode_spec(axis, i)
    w.restore()
    obs = w.reset(spec["seed"], spec["cube"])
    apply_spec(w, spec)
    if path != "expert":
        if path not in st["policies"]:
            st["policies"][path] = load(os.path.join(path, "policy.pt"))[0]
        pol = st["policies"][path]
        ens = TemporalEnsemble(pins.EVAL_STEPS)
    z0 = float(w.cube_pose()[2, 3])
    max_z, min_dist = z0, 1e9
    t0 = time.time()
    for t in range(pins.EVAL_STEPS):
        if path == "expert":
            a = st["expert"](obs)
        else:
            imgs = w.render()
            with torch.inference_mode():
                chunk = pol.act_chunk([torch.as_tensor(imgs[c])[None] for c in pins.CAMERAS],
                                      torch.as_tensor(w.q(), dtype=torch.float32)[None])[0]
            a = ens(t, chunk).numpy()
        obs, _ = w.step(a)
        cz = float(w.cube_pose()[2, 3])
        max_z = max(max_z, cz)
        min_dist = min(min_dist, w.success()[1])
    ok, dist = w.success()
    w.restore()
    return {"policy": path, "axis": axis, "i": i, "success": bool(ok), "final_dist": float(dist),
            "min_dist": float(min_dist), "lifted": bool(max_z > z0 + 0.03), "seconds": round(time.time() - t0, 2)}


def cmd_run(args) -> int:
    items = []
    for r in args.runs:
        for ax in args.axes:
            if os.path.exists(os.path.join(r, f"eval_{ax}.json")) and not args.force:
                continue
            items += [(r, ax, i) for i in range(args.episodes)]
    if args.expert:
        items += [("expert", ax, i) for ax in ("pose", "shape") for i in range(args.episodes)]
    if not items:
        print("[evaluate] nothing to do")
        return 0
    t0 = time.time()
    res = parallel.run("imitation_learning.robosplat.evaluate.run_episode", items, args.workers,
                       "imitation_learning.robosplat.evaluate.setup_eval", chunksize=args.chunksize)
    by = {}
    for r in res:
        by.setdefault((r["policy"], r["axis"]), []).append(r)
    for (pol, ax), rows in by.items():
        rows.sort(key=lambda r: r["i"])
        out = {"policy": pol, "axis": ax, "episodes": len(rows), "success": sum(r["success"] for r in rows),
               "lifted": sum(r["lifted"] for r in rows), "rows": rows, "protocol": {
                   "eval_seed": pins.EVAL_SEED, "steps": pins.EVAL_STEPS, "radius": pins.SUCCESS_RADIUS}}
        dst = pins.path("results_expert") if pol == "expert" else pathlib.Path(pol)
        dst.mkdir(parents=True, exist_ok=True)
        (dst / f"eval_{ax}.json").write_text(json.dumps(out, indent=1) + "\n")
    secs = time.time() - t0
    print(f"[evaluate] {len(items)} episodes in {secs:.0f} s with {args.workers} workers "
          f"({sum(r['seconds'] for r in res) / len(res):.1f} s per episode in a worker)")
    return 0


def cmd_figure(_args) -> int:
    from PIL import Image

    from . import world as W
    w = W.World()
    rows = []
    for ax in pins.AXES:
        spec = episode_spec(ax, 4)  # episode 4: the lighting axis shows the flashing light
        w.restore()
        w.reset(spec["seed"], spec["cube"])
        apply_spec(w, spec)
        imgs = w.render()
        rows.append(np.concatenate([imgs[c] for c in pins.CAMERAS], 1))
    w.restore()
    out = pins.HERE / "figures" / "eval_axes.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, 0)).save(out, optimize=True)
    print(f"[evaluate] figure -> {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--axes", nargs="+", default=list(pins.AXES), choices=pins.AXES)
    p.add_argument("--episodes", type=int, default=pins.EVAL_EPISODES)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--chunksize", type=int, default=5)
    p.add_argument("--expert", action="store_true", help="also run the expert on the pose and shape axes")
    p.add_argument("--force", action="store_true")
    sub.add_parser("figure")
    a = ap.parse_args()
    return {"run": cmd_run, "figure": cmd_figure}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
