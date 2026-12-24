"""From a few photos to a robot pick: poses.colmap against poses.vggt through every stage of the chain.

    python -m real2sim2real.experiments.photos_to_pick run --root DIR --shard 0/6      # one process, needs a GPU
    python -m real2sim2real.experiments.photos_to_pick report --root DIR               # results/photos_to_pick.json

The scenes of the rendered table and all case files: https://huggingface.co/datasets/anatolicvs/r2s-photos-to-pick-scenes

The stages and their parameters are the ones of openarm/run.py. Three kinds of photo sets:

  side     the rendered table (fixtures/tabletop.py), photos from one third of the walk
  walk     the same table, photos spread over the whole walk of 220 degrees
  counter  real photos: the kitchen counter of Mip-NeRF 360 (no license stated, so the file holds numbers only)

A pick can succeed in a wrong scene, because the robot only knows the scene. So the rendered table also gets a check
against the truth. A scene is right when all three limits hold (fixed before the first run):
the table height is within 3 cm, the size of the tin within 2 cm, and the distances between the objects within 2 cm on average.

The rendered table also gets what a user can give: one length, measured on the table with a ruler (0.3 m, params["ruler"] of
metric.mono_depth). Its correction factor is the error of the size that the depth network guessed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core import dispatch
from ..core import frames as F
from ..core import geometry as G
from ..core.bundle import SceneBundle
from ..fixtures import tabletop as T
from ..openarm.run import NOT_SELECTED, chain
from ..plugins.poses import read_cameras

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("IMV_DATA", Path.home() / "imv_data"))
COUNTER = DATA / "real2sim2real/mipnerf360/360_v2/counter/images_4"
KINDS, PHOTOS, DRAWS, POSES = ("side", "walk", "counter"), (5, 9, 17), 3, ("poses.colmap", "poses.vggt")
LABELS = {"room": ["wooden table", "red tin", "blue mug", "green box", "yellow block"],
          "counter": ["kitchen counter", "white candle", "tin can"]}
TRUE_NAME = {"red_tin": "tea_tin", "blue_mug": "mug", "green_box": "box", "yellow_block": "block"}
PATH_LIMIT_M = 0.05  # all photos placed, and the camera centres this close to the true ones (RMS)
LIMITS_M = {"table_height": 0.03, "tin_size": 0.02, "object_distances": 0.02}


def photo_set(kind: str, n: int, draw: int, folder: Path) -> list[int]:
    """The photos of one case as links 0000.jpg, 0001.jpg ... in `folder`. Returns the frame number of each photo."""
    folder.mkdir(parents=True)
    if kind == "counter":
        files = sorted(COUNTER.iterdir())
        step = len(files) / n
        frames = [int((i + draw / DRAWS) * step) for i in range(n)]
    else:
        src = SceneBundle(folder.parent / "source").create()
        dispatch.run(src, "capture.synthetic", {"seed": draw, "yaw_deg": 37.0 + 60 * draw, "n_frames": 60})
        files = C.read(src.capture_dir).image_paths
        first, last = (20 * draw, 20 * draw + 19) if kind == "side" else (0, 59)
        frames = np.linspace(first, last, n).round().astype(int).tolist()
    for i, f in enumerate(frames):
        (folder / f"{i:04d}{files[f].suffix.lower()}").symlink_to(files[f])
    return frames


def table_ruler(truth: Path, frames: list[int], placed=None, length: float = 0.3) -> dict | None:
    """Two marks on the table top, `length` apart, in the first placed photo that shows both, or None.

    frames: rendered frame of each photo. placed: indices of the photos that have a camera (default: all)."""
    t = np.load(truth / "truth_frames.npz")
    grid = [(x, y) for y in np.arange(-0.3, 0.31, 0.05) for x in np.arange(-0.4, 0.41 - length, 0.05)]
    for i in range(len(frames)) if placed is None else placed:
        f = frames[i]
        for x, y in grid:
            ends = np.array([[x, y, T.TABLE["height"]], [x + length, y, T.TABLE["height"]]])
            uv, z = F.project(t["K"], np.linalg.inv(t["T_world_from_cam_zup"][f]), ends)
            px = np.round(uv).astype(int)
            h, w = t["depth"].shape[1:]
            if (z > 0).all() and (px > 5).all() and (px < [w - 5, h - 5]).all() and np.allclose(t["depth"][f][px[:, 1], px[:, 0]], z, atol=0.01):
                return {"frame": int(i) + 1, "a": uv[0].tolist(), "b": uv[1].tolist(), "length_m": length}
    return None


def scene_errors(objects: list[dict], table_height: float) -> dict:
    """The built table scene against the truth of fixtures/tabletop.py. objects: rows of instances.json with `size_m`."""
    true_xy = {o[0]: np.array(o[3]) for o in T.OBJECTS}
    radius, half = next(o[2] for o in T.OBJECTS if o[0] == "tea_tin")
    got = {TRUE_NAME[o["id"]]: o for o in objects if o["id"] in TRUE_NAME}
    out = {"objects_found": len(got), "table_height": abs(table_height - T.TABLE["height"])}
    if "tea_tin" in got:
        x, y, z = got["tea_tin"]["size_m"]
        out["tin_size"] = float(max(abs(x - 2 * radius), abs(y - 2 * radius), abs(z - 2 * half)))
    pairs = [abs(np.linalg.norm(np.subtract(got[a]["position"][:2], got[b]["position"][:2])) - np.linalg.norm(true_xy[a] - true_xy[b]))
             for a, b in combinations(sorted(got), 2)]
    if pairs:
        out["object_distances"] = float(np.mean(pairs))
    out["right"] = len(got) == len(T.OBJECTS) and all(out.get(k, np.inf) <= v for k, v in LIMITS_M.items())
    return out


def camera_check(b: SceneBundle, source: Path, frames: list[int]) -> dict:
    """The cameras after the metric stage against the true ones: shape of the path, tilt of the world, size of the world."""
    cams = read_cameras(b.stage_dir("metric") / "cameras.json")
    if len(cams["index"]) < 3:
        return {"placed": int(len(cams["index"]))}
    T_true = np.load(source / "truth" / "truth_frames.npz")["T_world_from_cam_zup"][np.array(frames)[cams["index"]]]
    a = G.align_trajectories(F.invert_rigid(cams["T_cw"]), T_true)
    up = a.sim3.R.T @ np.array([0.0, 0.0, 1.0])
    return {"placed": int(len(cams["index"])), "camera_rmse_mm": 1000 * a.rmse_m, "size_error": 1.0 / a.sim3.s - 1.0,
            "tilt_deg": float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))}


def one(root: Path, kind: str, n: int, draw: int, poses: str, keep: bool = False) -> dict:
    import trimesh
    room = kind != "counter"
    work = root / "work" / f"{kind}_{n}_{draw}_{poses}"
    shutil.rmtree(work, ignore_errors=True)
    frames = photo_set(kind, n, draw, work / "photos")
    b = SceneBundle(work / "scene").create()
    steps = chain(work / "photos", LABELS["room" if room else "counter"], "tin" if room else "candle", 300, 7000, 10,
                  0.75 if room else 0.90, room, poses)
    res = {"kind": kind, "photos": n, "draw": draw, "poses": poses, "reached": None, "seconds": {}, "stages": {}}
    for plugin, params in steps:
        if plugin == "poses.colmap":
            params = {**params, "num_threads": 8}
        if plugin == "robot.openarm":
            params = {**params, "reach_step_m": 0.15}  # a coarse reach map: it takes minutes and the pick does not use it
        if plugin == "metric.mono_depth" and room:
            params = {**params, "ruler": table_ruler(work / "source" / "truth", frames, read_cameras(b.stage_dir("poses") / "cameras.json")["index"])}
        if plugin == "recon.gsplat" and os.environ.get("TENSORBOARD_ROOT"):
            params = {**params, "tensorboard_dir": str(Path(os.environ["TENSORBOARD_ROOT"]) / "real2sim2real" / f"photos_to_pick_{work.name}")}
        t0 = time.time()
        try:
            r = dispatch.run(b, plugin, params, select=plugin not in NOT_SELECTED)
        except RuntimeError as e:  # a stage that stops is a result
            log = b.run_dir(plugin.split(".")[0], plugin) / "log.txt"
            lines = log.read_text().strip().splitlines() if log.exists() else [str(e)]
            why = next((x for x in reversed(lines) if "Error" in x), lines[-1])  # the exception, not the last progress line
            res |= {"stopped_at": plugin, "why": why.replace(str(root), "")[-300:]}
            break
        res["seconds"][plugin] = round(time.time() - t0, 1)
        res["stages"][plugin], res["reached"] = r, plugin
        if room and plugin == "metric.mono_depth":
            res["camera_check"] = camera_check(b, work / "source", frames)
    if b.done("assets"):
        objs = json.loads((b.stage_dir("assets") / "instances.json").read_text())["objects"]
        for o in objs:
            o["size_m"] = trimesh.load(b.stage_dir("assets") / o["mesh"], force="mesh").extents.tolist()
        res["objects"] = {o["id"]: {k: o[k] for k in ("size_m", "position", "kind")} for o in objs}
        support = [o["size_m"][2] for o in objs if o["kind"] == "support"]
        if room and support:
            res["errors_m"] = scene_errors(objs, support[0])
    if not keep:
        shutil.rmtree(work)
    return res


def run(root: Path, shard: str, keep: bool = False, kinds=KINDS) -> None:
    i, n = map(int, shard.split("/"))
    cases = [(k, p, d, m) for p in PHOTOS for k in kinds for d in range(DRAWS) for m in POSES]
    for c, (kind, photos, draw, poses) in enumerate(cases):
        f = root / "cases" / f"{kind}_{photos}_{draw}_{poses}.json"
        if c % n != i or f.exists():
            continue
        res = one(root, kind, photos, draw, poses, keep)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(res, indent=1, default=float) + "\n")
        print(f.stem, res["reached"], res.get("why"), res.get("errors_m"), res["stages"].get("demos.openarm_pick", {}).get("successes"), flush=True)


def report(root: Path, out: Path) -> dict:
    rows = [json.loads(p.read_text()) for p in sorted((root / "cases").glob("*.json"))]
    table = []
    for kind in KINDS:
        for n in PHOTOS:
            for poses in POSES:
                R = [r for r in rows if (r["kind"], r["photos"], r["poses"]) == (kind, n, poses)]
                if not R:
                    continue
                picks = [r["stages"].get("demos.openarm_pick", {}).get("successes", 0) for r in R]
                row = {"kind": kind, "photos": n, "poses": poses, "sets": len(R),
                       "all_cameras": sum(r["stages"].get(poses, {}).get("registered") == n for r in R),
                       "scene_settles": sum(r["stages"].get("export.mujoco_urdf", {}).get("all_stable", False) for r in R),
                       "picks_of_10": picks, "stopped_at": [r.get("stopped_at") for r in R]}
                if kind != "counter":
                    row["path_right"] = sum(r.get("camera_check", {}).get("placed") == n and r["camera_check"]["camera_rmse_mm"] < 1000 * PATH_LIMIT_M for r in R)
                    row["right_scene"] = sum(r.get("errors_m", {}).get("right", False) for r in R)
                table.append(row)
    summary = {"limits_m": LIMITS_M, "sets_per_row": DRAWS, "table": table, "cases": rows}
    out.write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["run", "report"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th case, starting at i")
    ap.add_argument("--out", type=Path, default=REPO / "real2sim2real/results/photos_to_pick.json")
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    ap.add_argument("--keep", action="store_true", help="keep the scene folders (about 0.3 GB for each case)")
    a = ap.parse_args()
    if a.step == "run":
        run(a.root.resolve(), a.shard, a.keep, a.kinds)
    else:
        for row in report(a.root, a.out)["table"]:
            print(json.dumps(row))


if __name__ == "__main__":
    main()
