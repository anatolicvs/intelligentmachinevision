"""RoboSplat as released (commit 372c9c7), with gsplat in place of the Inria rasterizer: image difference and speed.

RoboSplat renders every frame with one call, data_aug/util/gaussian_util.py:409-436 render_rgb(camera, gaussian,
bg_color), on the Inria diff-gaussian-rasterization (non-commercial license). gsplat_render_rgb below is a drop-in
for it on gsplat 1.5.3 (Apache-2.0). The steps:

  render    the RoboSplat scene (Franka Gaussians at INIT_QPOS, carrot, table) from its two cameras with both
            rasterizers: PSNR, mean and max difference in 8-bit levels, time per frame
  batch     many jittered cameras in one gsplat call: frames per second
  generate  data_aug/generate_demo.py once, with --rasterizer inria or gsplat and one augmentation setting
  compare   the saved demonstrations of the two rasterizers, frame by frame, for each augmentation setting
  collect   all parts into one JSON

generate_demo.py keeps module state (Gaussians, cameras, the SAPIEN planner), so each generate run is its own
process. The RoboSplat data states no license: images stay in the work folder; only numbers leave it.

Usage (the upstream venv, from the RoboSplat source copy, where its relative data/ paths resolve):
  cd $ROBOSPLAT_ROOT/src && python REPO/imitation_learning/robosplat/upstream/check.py render --work WORK
  ... check.py generate --rasterizer gsplat --aug all --grid "[2, 2]" --work WORK
  ... check.py compare --work WORK ; ... check.py collect --work WORK --out results/upstream_check.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

AUGS = {  # name -> (lighting, appearance, camera): the three switches of generate_demo.py (lines 24-26)
    "none": (False, False, False),
    "lighting": (True, False, False),
    "appearance": (False, True, False),
    "camera": (False, False, True),
    "all": (True, True, True),
}


def gsplat_render_rgb(camera, gaussian, bg_color):
    """Drop-in for gaussian_util.render_rgb: same camera object and GaussianModel, gsplat 1.5.3 (Apache-2.0).

    The Inria call uses antialiasing=True (gaussian_util.py:423): a 0.3 pixel low-pass on the 2D covariance and an
    opacity compensation (cuda_rasterizer/forward.cu:215-223). gsplat's rasterize_mode="antialiased" is the same
    filter (eps2d = 0.3).
    """
    from gsplat import rasterization

    W, H = int(camera.image_width), int(camera.image_height)
    fx = W / (2.0 * math.tan(camera.FoVx * 0.5))
    fy = H / (2.0 * math.tan(camera.FoVy * 0.5))
    K = torch.tensor([[fx, 0.0, W / 2.0], [0.0, fy, H / 2.0], [0.0, 0.0, 1.0]], device="cuda")
    viewmat = camera.world_view_transform.T  # the Inria code stores the world-to-camera matrix transposed
    out, alpha, _ = rasterization(
        means=gaussian.get_xyz.float(), quats=gaussian.get_rotation.float(), scales=gaussian.get_scaling.float(),
        opacities=gaussian.get_opacity.float().squeeze(-1), colors=gaussian.get_features.float(),
        viewmats=viewmat[None].float(), Ks=K[None], width=W, height=H, sh_degree=gaussian.active_sh_degree,
        near_plane=camera.znear, far_plane=camera.zfar, rasterize_mode="antialiased")
    bg = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    return (out[0] + (1.0 - alpha[0]) * bg).clamp(0, 1)


def diff_stats(a: np.ndarray, b: np.ndarray) -> dict:
    """PSNR (peak 255) and absolute differences of two uint8 images or image stacks."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    mse = float(((a - b) ** 2).mean())
    d = np.abs(a - b)
    return {"psnr_db": float(10 * np.log10(255.0**2 / mse)) if mse > 0 else float("inf"),
            "mean_abs_8bit": float(d.mean()), "max_abs_8bit": float(d.max()),
            "frac_px_over_8_levels": float((d.max(-1) > 8).mean())}


def timed(fn, reps: int) -> float:
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def scene():
    from data_aug.util import gaussian_util as gu
    from data_aug.util.robot_util import INIT_QPOS

    robot = gu.get_robot_gaussian_at_qpos(np.array(INIT_QPOS))
    obj = gu.GaussianModel(sh_degree=3)
    obj.load_ply("data/gaussian/object/carrot.ply")
    table = gu.GaussianModel(sh_degree=3)
    table.load_ply("data/gaussian/table.ply")
    g = gu.GaussianModel(sh_degree=3)
    g.compose([robot, obj, table])
    g._xyz = g._xyz.to(torch.float32)
    return g


def step_render(work: Path, reps: int) -> dict:
    from data_aug.util import augment_util as au
    from data_aug.util import gaussian_util as gu
    from PIL import Image

    g = scene()
    cams = au.get_camera_and_renderer()
    res = {"n_gaussians": int(g.get_xyz.shape[0]), "cameras": []}
    for name, cam in (("front", cams[0]), ("side", cams[2])):
        with torch.no_grad():
            a = (gu.render_rgb(cam, g, [0.0, 0.0, 0.0]).cpu().numpy() * 255).round().astype(np.uint8)
            b = (gsplat_render_rgb(cam, g, [0.0, 0.0, 0.0]).cpu().numpy() * 255).round().astype(np.uint8)
            t_inria = timed(lambda cam=cam: gu.render_rgb(cam, g, [0.0, 0.0, 0.0]), reps)
            t_gs = timed(lambda cam=cam: gsplat_render_rgb(cam, g, [0.0, 0.0, 0.0]), reps)
        Image.fromarray(np.concatenate([a, b, np.clip(8 * np.abs(a.astype(int) - b), 0, 255).astype(np.uint8)], 1)
                        ).save(work / f"inria_gsplat_diff_{name}.png")
        res["cameras"].append({"camera": name, "size": list(a.shape[:2]), **diff_stats(a, b),
                               "ms_inria": 1e3 * t_inria, "ms_gsplat": 1e3 * t_gs})
    return res


def step_batch(reps: int) -> dict:
    """Jittered copies of the front camera in one gsplat call. RoboSplat's own camera augmentation builds two
    SAPIEN scenes for each frame (augment_util.py:128-129 -> camera_util.py:22-33); a jitter keeps this
    measurement free of SAPIEN."""
    from data_aug.util import augment_util as au
    from gsplat import rasterization
    from scipy.spatial.transform import Rotation

    g = scene()
    c0 = au.get_camera_and_renderer()[0]
    W, H = int(c0.image_width), int(c0.image_height)
    fx, fy = W / (2 * math.tan(c0.FoVx / 2)), H / (2 * math.tan(c0.FoVy / 2))
    K0 = torch.tensor([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1.0]], device="cuda")
    V0 = c0.world_view_transform.T.float()
    rng = np.random.default_rng(0)
    rows = []
    for n in (1, 16, 64, 256):
        J = np.tile(np.eye(4), (n, 1, 1))
        J[:, :3, :3] = Rotation.from_euler("xyz", rng.uniform(-0.25, 0.25, (n, 3))).as_matrix()
        J[:, :3, 3] = rng.uniform(-0.1, 0.1, (n, 3))
        V = torch.tensor(J, dtype=torch.float32, device="cuda") @ V0
        K = K0.expand(n, 3, 3)

        def batch(V=V, K=K):
            return rasterization(means=g.get_xyz, quats=g.get_rotation, scales=g.get_scaling,
                                 opacities=g.get_opacity.squeeze(-1), colors=g.get_features, viewmats=V, Ks=K,
                                 width=W, height=H, sh_degree=3, near_plane=0.1, rasterize_mode="antialiased",
                                 packed=True)

        with torch.no_grad():
            t = timed(batch, max(3, reps // 10))
        rows.append({"cameras": n, "size": [H, W], "frames_per_s": n / t})
    return {"gsplat_batch": rows}


def step_generate(work: Path, rasterizer: str, aug: str, grid: str, tag: str) -> dict:
    from PIL import Image

    if not hasattr(Image, "ANTIALIAS"):  # removed in Pillow 10; it was an alias of LANCZOS (generate_demo.py:168)
        Image.ANTIALIAS = Image.LANCZOS
    import data_aug.util.gaussian_util as gu
    from data_aug import generate_demo

    if rasterizer == "gsplat":
        gu.render_rgb = gsplat_render_rgb  # GaussianRenderer.render looks the name up at call time
    light, appear, camera = AUGS[aug]
    out = work / f"gen_{tag}"
    torch.manual_seed(0)
    t0 = time.perf_counter()
    generate_demo.main(["--ref_demo_path", "data/source_demo/real_000000.h5", "--xy_step_str", grid,
                        "--augment_lighting", str(light), "--augment_appearance", str(appear),
                        "--augment_camera_pose", str(camera), "--output_path", str(out), "--image_size", "256",
                        "--save", "True", "--save_video", "False"], standalone_mode=False)
    wall = time.perf_counter() - t0
    n = len(list(out.glob("*.h5")))
    return {"rasterizer": rasterizer, "aug": aug, "grid": grid, "demos": n, "wall_s": wall,
            "s_per_demo": wall / max(1, n), "gpu": torch.cuda.get_device_name()}


def step_compare(work: Path) -> dict:
    import h5py

    out = {}
    for aug in AUGS:
        a, b = work / f"gen_inria_{aug}", work / f"gen_gsplat_{aug}"
        if not (a.is_dir() and b.is_dir()):
            continue
        rows = []
        for fa in sorted(a.glob("*.h5")):
            fb = b / fa.name
            if not fb.is_file():
                continue
            with h5py.File(fa) as ha, h5py.File(fb) as hb:
                for key in ("image_0", "image_1"):
                    ia, ib = ha["obs"][key][()], hb["obs"][key][()]
                    rows.append({"episode": fa.stem, "camera": key, "steps": int(ia.shape[0]), **diff_stats(ia, ib),
                                 "same_actions": bool(np.array_equal(ha["action"][()], hb["action"][()]))})
        if rows:
            out[aug] = {"rows": rows, "psnr_db_min": min(r["psnr_db"] for r in rows),
                        "psnr_db_mean": float(np.mean([r["psnr_db"] for r in rows])),
                        "all_actions_equal": all(r["same_actions"] for r in rows)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["render", "batch", "generate", "compare", "collect"])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--rasterizer", choices=["inria", "gsplat"], default="gsplat")
    ap.add_argument("--aug", choices=list(AUGS), default="none")
    ap.add_argument("--grid", default="[2, 2]")
    ap.add_argument("--tag", default=None, help="name of the output folder gen_TAG; default RASTERIZER_AUG")
    ap.add_argument("--out", type=Path, default=None, help="collect: the result JSON")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    parts = a.work / "parts"
    parts.mkdir(exist_ok=True)
    if a.step == "render":
        res = step_render(a.work, a.reps)
        (parts / "render.json").write_text(json.dumps(res, indent=1))
    elif a.step == "batch":
        (parts / "batch.json").write_text(json.dumps(step_batch(a.reps), indent=1))
    elif a.step == "generate":
        tag = a.tag or f"{a.rasterizer}_{a.aug}"
        res = step_generate(a.work, a.rasterizer, a.aug, a.grid, tag)
        (parts / f"generate_{tag}.json").write_text(json.dumps(res, indent=1))
    elif a.step == "compare":
        (parts / "compare.json").write_text(json.dumps(step_compare(a.work), indent=1))
    else:
        res = {p.stem: json.loads(p.read_text()) for p in sorted(parts.glob("*.json"))}
        res["torch"] = torch.__version__
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({k: v for k, v in res.items() if k != "compare"}, indent=1)[:4000])
    print(f"[upstream_check] {a.step} done", flush=True)


if __name__ == "__main__":
    main()
