"""Frames per second of the hybrid renderer against plain MuJoCo rendering, at N worlds, on one GPU.

One step = one MuJoCo Warp physics step of N worlds (CUDA graph) + one front-camera frame per world,
as a torch.cuda tensor. The camera poses go from the physics state to gsplat on the GPU (no host copy).

Modes:
  plain        MuJoCo Warp raycaster, floor and sky of the course (the plain MuJoCo look)
  splat        gsplat background only (scene A), at the camera poses of the physics state
  hybrid       raycaster foreground (gates, RGB + depth) + gsplat background + depth composite
  hybrid_pbr   mujofil PBR foreground + raycaster depth as the mask + gsplat background + composite

Usage (repository root):
  python -m integrations.drone_mujoco.splat.bench_composite --run RUN/garden_30k --scene DATA/m360/garden \
      --out integrations/drone_mujoco/splat/results/composite_fps_TAG.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MODES = ("plain", "splat", "hybrid", "hybrid_pbr")


def setup(mode, n, res, run, scene, seed=0):
    import numpy as np

    from integrations.drone_mujoco.splat import cameras as camlib
    from integrations.drone_mujoco.splat.background import SplatScene
    from integrations.drone_mujoco.splat.foreground import Foreground, sample_gate

    rng = np.random.default_rng(seed)
    sp = SplatScene(run, scene)
    K = camlib.K_gsplat(90.0, res, res)
    # The views of the perception data (perception_data.views): pitch of a capture camera +-10 deg, roll +-25 deg.
    pos, mats, _ = sp.sample_views(n, rng, roll_deg=25.0, pitch_deg=(-10.0, 10.0), follow_capture_pitch=True)
    gp = np.zeros((n, 3, 3))
    gy = np.zeros((n, 3))
    for i in range(n):
        r = sample_gate(rng, pos[i], mats[i], K, res, res, tries=20)
        gp[i, 0], gy[i, 0] = r if r is not None else (np.array([0.0, 0.0, -50.0]), 0.0)
        gp[i, 1] = [0.0, 0.0, -60.0]
        gp[i, 2] = [0.0, 0.0, -70.0]
    fg = Foreground(n, res, res, pbr=(mode == "hybrid_pbr"), hide_floor=(mode != "plain"))
    fg.set_poses(pos, mats, gp, gy)
    fg.hover()
    fg.capture()
    return sp, fg, K


def worker(mode, n, res, steps, warmup, run, scene, chunk) -> dict:
    import torch

    from integrations.drone_mujoco.splat import cameras as camlib
    from integrations.drone_mujoco.splat.foreground import composite

    sp, fg, K = setup(mode, n, res, run, scene)
    al = sp.al

    def one():
        fg.step()
        if mode == "plain":
            rgb, _ = fg.render(graph=True)
            out = rgb
        else:
            if mode in ("hybrid", "hybrid_pbr"):
                frgb, fdep = fg.render(graph=(mode == "hybrid"))
            p, R = fg.cam_pose_torch()
            V = camlib.viewmats_torch(p, R, al["s"], al["R_a"], al["t_a"])
            brgb, bdep, balp = sp.render_splat_frame(V, K, res, res, chunk=chunk)
            out = brgb if mode == "splat" else composite(frgb, fdep, brgb, bdep, balp)[0]
        obs = (out * 255).to(torch.uint8)
        torch.cuda.synchronize()
        return obs

    for _ in range(warmup):
        one()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(steps):
        obs = one()
    wall = time.perf_counter() - t0
    return {"fps": n * steps / wall, "wall_s": wall, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
            "n_gaussians": int(len(sp.means)), "obs_shape": list(obs.shape),
            "chunk_used": int(min(chunk, sp.max_chunk, sp.pair_cap())) if sp is not None else None,
            "frame_spread": float(obs.float().std(0).mean()) if n > 1 else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", choices=MODES)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--res", nargs="+", type=int, default=[128, 256])
    ap.add_argument("--n", nargs="+", type=int, default=[1, 16, 64, 256, 1024])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.worker:
        r = worker(a.worker, a.n[0], a.res[0], a.steps, a.warmup, a.run, a.scene, a.chunk)
        print("RESULT " + json.dumps(r), flush=True)
        return
    import torch

    from integrations.mujofil.scrub import short_paths

    rows = []
    payload = {"gpu": torch.cuda.get_device_name(), "run": a.run.name, "scene": a.scene.name, "steps": a.steps,
               "rows": rows}
    for mode in a.modes:
        for res in a.res:
            for n in a.n:
                cmd = [sys.executable, "-m", "integrations.drone_mujoco.splat.bench_composite", "--worker", mode,
                       "--res", str(res), "--n", str(n), "--steps", str(a.steps), "--warmup", str(a.warmup),
                       "--run", str(a.run), "--scene", str(a.scene), "--chunk", str(a.chunk)]
                env = dict(os.environ, MUJOFIL_QUIET="1", MUJOCO_GL="egl")
                try:
                    p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=a.timeout)
                    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
                    r = json.loads(line[0][7:]) if line else {"error": f"exit {p.returncode}",
                                                              "tail": short_paths((p.stderr or p.stdout).splitlines()[-6:])}
                except subprocess.TimeoutExpired:
                    r = {"error": "timeout"}
                r.update(mode=mode, res=res, n=n)
                rows.append(r)
                print(f"{mode:11s} {res:4d}px N={n:5d} " +
                      (f"{r['fps']:10.1f} frames/s" if "fps" in r else f"FAILED {r}"), flush=True)
                if a.out:
                    a.out.parent.mkdir(parents=True, exist_ok=True)
                    a.out.write_text(json.dumps(payload, indent=1))


if __name__ == "__main__":
    main()
