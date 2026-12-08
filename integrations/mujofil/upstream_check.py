"""Run the self-contained checks and benchmarks of mujofil on this GPU and write one JSON.

mujofil 0.2.6 (commit 339a0fa) names six regression gates in HANDOFF.md:137-147 (smoke_test.py, tile_check.py,
adversarial_layered.py, ego_geomvary.py, test_batch.py, reload_stress.py). They read scenes from a private
asset folder of the authors (for example benchmarks/smoke_test.py:7, benchmarks/tile_check.py:21), and
test_batch.py is not in the repository. So this runner takes the scripts that need only the repository:

  doctor          mujofil-doctor: GPU, driver, torch, EGL and Vulkan loaders, one render on each backend
  minimal_<p>     examples/minimal_render.py with preset p, 128 px, N = 32 (GL), and train on Vulkan
  layered         test_layered.py: N worlds in one instanced draw, worlds distinct and not black
  vs_mjwarp       benchmarks/bench_vs_mjwarp.py: MuJoCo Warp raycaster against mujofil, N = 1 to 256
  bench_rl        benchmarks/bench_rl.py: physics + render + CNN step, three renderers, N = 8 to 64

Usage (repository root; SRC is a copy of the upstream tree without the mujofil/ package folder, so that
"import mujofil" finds the installed wheel):
  python -m integrations.mujofil.upstream_check --src SRC --out integrations/mujofil/results/upstream_TAG.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from integrations.mujofil.scrub import short_paths


def checks(src: Path) -> list[tuple[str, list[str], dict]]:
    py = sys.executable
    doctor = shutil.which("mujofil-doctor") or str(Path(py).parent / "mujofil-doctor")
    gl, vk = {"MUJOFIL_BACKEND": "gl"}, {"MUJOFIL_BACKEND": "vulkan"}
    out = [("doctor", [doctor], {})]
    for preset in ("train", "eval", "raw"):
        out.append((f"minimal_{preset}_gl", [py, "examples/minimal_render.py", "--preset", preset, "--res", "128",
                                              "--n", "32", "--steps", "30"], gl))
    out.append(("minimal_train_vulkan", [py, "examples/minimal_render.py", "--preset", "train", "--res", "128",
                                         "--n", "32", "--steps", "30"], vk))
    # test_layered.py ends with os._exit(0) (test_layered.py:82); quiet mode would drop its last line.
    out.append(("layered", [py, "test_layered.py"], dict(gl, MUJOFIL_QUIET="0")))
    out.append(("vs_mjwarp", [py, "benchmarks/bench_vs_mjwarp.py"], gl))
    out.append(("bench_rl", [py, "benchmarks/bench_rl.py"], gl))
    return out


def run(src: Path, name: str, cmd: list[str], extra: dict, timeout: int) -> dict:
    env = dict(os.environ, MUJOCO_GL="egl")
    env.update({"MUJOFIL_QUIET": "1", **extra})
    (src / "out").mkdir(exist_ok=True)
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, cwd=src, env=env, capture_output=True, text=True, timeout=timeout)
        code, text = p.returncode, p.stdout + "\n" + p.stderr
    except subprocess.TimeoutExpired as e:
        code, text = "timeout", (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else str(e.stdout or "")
    wall = time.perf_counter() - t0
    # Drop the Warp start-up block (module loads, device list, kernel cache); keep indented table rows.
    noise = ("Warp ", "Module ", '"', "Devices:", "Kernel cache:", "/")
    keep = [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith(noise)]
    row = {"name": name, "cmd": " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)),
           "env": extra, "exit": code, "wall_s": round(wall, 1), "tail": short_paths(keep[-80:])}
    m = re.search(r"(\d+) cam/s", text)
    if m:
        row["cam_per_s"] = int(m.group(1))
    if name == "layered":
        row["passed"] = "LAYERED E2E OK" in text
    if name == "doctor":
        row["passed"] = "can render on this machine" in text
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--timeout", type=int, default=2400)
    a = ap.parse_args()
    rows = []
    for name, cmd, extra in checks(a.src):
        if a.only and name not in a.only:
            continue
        r = run(a.src, name, cmd, extra, a.timeout)
        rows.append(r)
        print(f"{name:22s} exit={r['exit']} wall={r['wall_s']} s {r.get('cam_per_s', '')}", flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"rows": rows}, indent=1))


if __name__ == "__main__":
    main()
