"""Camera frames per second on the X2 gate course: mujofil against mujoco.Renderer and the MuJoCo Warp raycaster.

One step = one MuJoCo Warp physics step of N worlds (hover thrust) + one front-camera image of each world,
delivered as a torch.cuda tensor of shape (N, H, W, C). Frames per second = N * steps / wall time.
Each cell (renderer, resolution, N) runs in its own process, as in the upstream benchmarks of mujofil.

Renderers:
  mujofil_train  mujofil 0.2.6, preset "train" (SSAO, SSR and MSAA off), GL backend, zero-copy
  mujofil_eval   mujofil 0.2.6, preset "eval" (all effects on)
  mujofil_vulkan mujofil 0.2.6, preset "train", Vulkan backend (MUJOFIL_BACKEND=vulkan)
  mujoco         mujoco.Renderer (EGL) for each world in turn, image copied to the CPU, then to the GPU
  mujoco_pool    the same renderer in P worker processes (CPU physics in each), images in shared memory
  mjwarp         MuJoCo Warp raycaster, RGB only
  mjwarp_rgbd    MuJoCo Warp raycaster, RGB and depth (the foreground of the splat compositor)

Run from the repository root:
  python -m integrations.mujofil.bench_course --out integrations/mujofil/results/course_fps_TAG.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from integrations.mujofil.scrub import short_paths

REPO = Path(__file__).resolve().parents[2]
RENDERERS = ("mujofil_train", "mujofil_eval", "mujofil_vulkan", "mujoco", "mujoco_pool", "mjwarp", "mjwarp_rgbd")


def _course():
    from integrations.mujofil.course_scene import build_course

    return build_course(track="fixed", rotated=True)


def _mjw_setup(mjm, n, seed=0):
    import mujoco_warp as mjw
    import numpy as np
    import warp as wp

    from integrations.mujofil.course_scene import HOVER_THRUST_N, drone_poses

    M = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=n)
    q = d.qpos.numpy()
    q[:, :7] = drone_poses(n, seed)
    wp.copy(d.qpos, wp.array(q, dtype=float))
    wp.copy(d.ctrl, wp.array(np.full((n, mjm.nu), HOVER_THRUST_N), dtype=float))
    mjw.forward(M, d)
    return M, d


def graph(fn):
    """Capture fn (Warp kernel launches only) in a CUDA graph; return a launcher. MuJoCo Warp is meant to run so."""
    import warp as wp

    fn()  # first call compiles the kernels outside the capture
    if os.environ.get("BENCH_NO_GRAPH") == "1":
        return fn, False
    with wp.ScopedCapture() as cap:
        fn()
    g = cap.graph
    return (lambda: wp.capture_launch(g)), True


def worker(renderer: str, res: int, n: int, steps: int, warmup: int) -> dict:
    import numpy as np
    import torch

    mjm = _course()
    cam = mjm.camera("front").id
    t_sim = t_ren = 0.0
    out = {}

    if renderer.startswith("mujofil"):
        import mujoco_warp as mjw
        import warp as wp

        from integrations.mujofil.course_scene import drone_poses, hover, make_scene, set_drone_poses

        sc = make_scene(n, res, res, preset="eval" if renderer == "mujofil_eval" else "train")
        set_drone_poses(sc, drone_poses(n, 0))
        hover(sc)
        step, out["cuda_graph"] = graph(lambda: mjw.step(sc.warp_model, sc.data))

        def one():
            t0 = time.perf_counter()
            step()
            sc._dirty = True  # the host copy of the transforms is stale now
            wp.synchronize()
            t1 = time.perf_counter()
            obs = sc.render("front")
            x = obs[..., :3].float()
            torch.cuda.synchronize()
            return t1 - t0, time.perf_counter() - t1, x

    elif renderer == "mujoco":
        import mujoco
        import mujoco_warp as mjw
        import warp as wp

        M, d = _mjw_setup(mjm, n)
        step, out["cuda_graph"] = graph(lambda: mjw.step(M, d))
        host = [mujoco.MjData(mjm) for _ in range(n)]
        r = mujoco.Renderer(mjm, res, res)
        buf = np.zeros((n, res, res, 3), np.uint8)

        def one():
            t0 = time.perf_counter()
            step()
            wp.synchronize()
            q = d.qpos.numpy()
            t1 = time.perf_counter()
            for i, h in enumerate(host):
                h.qpos[:] = q[i]
                mujoco.mj_kinematics(mjm, h)
                mujoco.mj_camlight(mjm, h)
                r.update_scene(h, camera=cam)
                buf[i] = r.render()
            x = torch.from_numpy(buf).cuda().float()
            torch.cuda.synchronize()
            return t1 - t0, time.perf_counter() - t1, x

    elif renderer == "mujoco_pool":
        from integrations.mujofil.render_pool import RenderPool

        procs = min(n, int(os.environ.get("BENCH_POOL", "32")))
        pool = RenderPool(procs, n, res, seed=0)
        out["pool_processes"] = procs

        def one():
            t0 = time.perf_counter()
            imgs = pool.step()  # CPU physics + render in the workers
            t1 = time.perf_counter()
            x = torch.from_numpy(imgs).cuda().float()
            torch.cuda.synchronize()
            return t1 - t0, time.perf_counter() - t1, x

    else:  # mjwarp, mjwarp_rgbd
        import mujoco_warp as mjw
        import warp as wp

        M, d = _mjw_setup(mjm, n)
        depth = renderer == "mjwarp_rgbd"
        active = [i == cam for i in range(mjm.ncam)]
        rc = mjw.create_render_context(
            mjm, nworld=n, cam_res=(res, res), render_rgb=True, render_depth=depth, cam_active=active
        )
        rgb = wp.zeros((n, res, res), dtype=wp.vec3)
        dep = wp.zeros((n, res, res), dtype=float)
        idx = sum(active[:cam])  # index among the active cameras
        step, out["cuda_graph"] = graph(lambda: mjw.step(M, d))

        def _render():
            mjw.refit_bvh(M, d, rc)
            mjw.render(M, d, rc)
            mjw.get_rgb(rc, idx, rgb)
            if depth:
                mjw.get_depth(rc, idx, 100.0, dep)

        render, _ = graph(_render)

        def one():
            t0 = time.perf_counter()
            step()
            wp.synchronize()
            t1 = time.perf_counter()
            render()
            x = wp.to_torch(rgb)
            if depth:
                x = torch.cat([x, wp.to_torch(dep)[..., None]], -1)
            torch.cuda.synchronize()
            return t1 - t0, time.perf_counter() - t1, x

    for _ in range(warmup):
        one()
    t_start = time.perf_counter()
    for _ in range(steps):
        s, r_, x = one()
        t_sim += s
        t_ren += r_
    wall = time.perf_counter() - t_start
    # Distinct worlds give distinct images: the spread across worlds must not be zero.
    spread = float(x[..., :3].std(dim=0).mean()) if n > 1 else None
    if renderer == "mujoco_pool":  # physics and render both run inside the workers
        t_ren, t_sim = t_sim + t_ren, 0.0
    out.update(
        fps=n * steps / wall,
        render_fps=n * steps / t_ren,
        wall_s=wall,
        sim_s=t_sim,
        render_s=t_ren,
        frame_spread=spread,
        peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
    )
    if renderer == "mujoco_pool":
        pool.close()
    return out


def run_cell(renderer, res, n, steps, warmup, timeout):
    cmd = [sys.executable, "-m", "integrations.mujofil.bench_course", "--worker", renderer,
           "--res", str(res), "--n", str(n), "--steps", str(steps), "--warmup", str(warmup)]
    env = dict(os.environ, MUJOFIL_QUIET="1", MUJOCO_GL="egl",
               MUJOFIL_BACKEND="vulkan" if renderer == "mujofil_vulkan" else "gl")
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"timeout after {timeout} s"}
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            res_ = json.loads(line[7:])
            res_["cell_wall_s"] = time.perf_counter() - t0
            return res_
    tail = short_paths((p.stderr or p.stdout).strip().splitlines()[-6:])
    return {"error": f"exit {p.returncode}", "tail": tail}


def system_info() -> dict:
    import torch

    info = {"python": platform.python_version(), "cpu": platform.processor() or platform.machine(),
            "cores": os.cpu_count(), "torch": torch.__version__}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True).stdout.strip().splitlines()
        info["gpu"], info["driver"] = [s.strip() for s in q[0].split(",")]
    except Exception as exc:  # noqa: BLE001
        info["gpu_error"] = str(exc)
    try:
        info["cpu_model"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if "model name" in l)
    except Exception:  # noqa: BLE001
        pass
    import mujoco
    import mujofil
    import mujoco_warp
    import warp

    info.update(mujoco=mujoco.__version__, mujofil=mujofil.__version__, warp=warp.__version__,
                mujoco_warp=getattr(mujoco_warp, "__version__", "3.9.0.1"))
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", choices=RENDERERS)
    ap.add_argument("--renderers", nargs="+", default=list(RENDERERS), choices=RENDERERS)
    ap.add_argument("--res", nargs="+", type=int, default=[128, 256])
    ap.add_argument("--n", nargs="+", type=int, default=[1, 4, 16, 64, 256, 1024, 2048])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.worker:
        r = worker(a.worker, a.res[0], a.n[0], a.steps, a.warmup)
        print("RESULT " + json.dumps(r), flush=True)
        return
    rows = []
    payload = {"system": system_info(), "steps": a.steps, "warmup": a.warmup, "rows": rows}
    for renderer in a.renderers:
        for res in a.res:
            for n in a.n:
                r = run_cell(renderer, res, n, a.steps, a.warmup, a.timeout)
                r.update(renderer=renderer, res=res, n=n)
                rows.append(r)
                msg = f"{renderer:14s} {res:4d}px N={n:5d} " + (
                    f"{r['fps']:10.1f} frames/s" if "fps" in r else f"FAILED {r.get('error')} {r.get('tail', '')}")
                print(msg, flush=True)
                if a.out:
                    a.out.parent.mkdir(parents=True, exist_ok=True)
                    a.out.write_text(json.dumps(payload, indent=1))


if __name__ == "__main__":
    main()
