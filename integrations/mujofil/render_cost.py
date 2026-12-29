"""What one mujoco.Renderer frame of the X2 course costs: shadows, shadow-map size, multisampling, resolution.

The course benchmark (bench_course.py) gives about 190 frames/s for mujoco.Renderer on an H200 NVL at 128 and at
256 px. A cost that does not change with the image size points to a fixed pass per frame. The course model has two
lights that cast shadows (shadow map 4096 x 4096) and 4x multisampling. This script switches them off one by one
and times one world, render only (no physics), on the EGL device of MUJOCO_EGL_DEVICE_ID.

Run from the repository root (mujofil venv):
  MUJOCO_GL=egl python -m integrations.mujofil.render_cost --out integrations/mujofil/results/render_cost_TAG.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from integrations.mujofil.scrub import short_paths

VARIANTS = {
    "course": {},
    "shadowsize_1024": {"shadowsize": 1024},
    "no_shadows": {"castshadow": 0},
    "no_msaa": {"offsamples": 0},
    "no_shadows_no_msaa": {"castshadow": 0, "offsamples": 0},
}


def worker(variant: str, res: int, frames: int) -> dict:
    import mujoco

    from integrations.mujofil.course_scene import build_course, drone_poses

    m = build_course(track="fixed", rotated=True)
    v = VARIANTS[variant]
    if "shadowsize" in v:
        m.vis.quality.shadowsize = v["shadowsize"]
    if "offsamples" in v:
        m.vis.quality.offsamples = v["offsamples"]
    if "castshadow" in v:
        m.light_castshadow[:] = v["castshadow"]
    d = mujoco.MjData(m)
    d.qpos[:7] = drone_poses(1, seed=0)[0]
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, res, res)
    cam = m.camera("front").id
    for _ in range(5):
        r.update_scene(d, camera=cam)
        r.render()
    t0 = time.perf_counter()
    for _ in range(frames):
        r.update_scene(d, camera=cam)
        r.render()
    wall = time.perf_counter() - t0
    r.close()
    return {"variant": variant, "res": res, "fps": frames / wall, "ms_per_frame": 1e3 * wall / frames,
            "shadowsize": int(m.vis.quality.shadowsize), "offsamples": int(m.vis.quality.offsamples),
            "castshadow": [int(x) for x in m.light_castshadow]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worker", choices=list(VARIANTS))
    ap.add_argument("--res", nargs="+", type=int, default=[128, 256])
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.worker:
        print("RESULT " + json.dumps(worker(a.worker, a.res[0], a.frames)), flush=True)
        return
    import mujoco

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.splitlines()
    dev = int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0"))
    rows = []
    for variant in VARIANTS:
        for res in a.res:
            p = subprocess.run([sys.executable, "-m", "integrations.mujofil.render_cost", "--worker", variant,
                                "--res", str(res), "--frames", str(a.frames)], capture_output=True, text=True)
            line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
            row = json.loads(line[0][7:]) if line else {"variant": variant, "res": res, "error": short_paths(p.stderr[-400:])}
            print(row, flush=True)
            rows.append(row)
    out = {"what": "mujoco.Renderer, X2 course, front camera, one world, render only", "mujoco": mujoco.__version__,
           "egl_device": dev, "gpu": gpu[dev] if dev < len(gpu) else gpu, "job": os.environ.get("SLURM_JOB_ID", "none"),
           "rows": rows}
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
