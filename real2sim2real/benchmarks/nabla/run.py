"""MuJoCo C, MuJoCo Warp and NablaEngine on the scenes of the testbed (ours, Apache-2.0).

    python -m real2sim2real.benchmarks.nabla.run --out DIR [--gpus N] [--scenes kitchen ...] [--worlds 1 64 ...]

1. Convert each scene. A scene that NablaEngine refuses stays in the table with the reason.
2. Build NablaEngine for each scene (nvcc, minutes, cached).
3. Measure the GPU engines, one process on each GPU. Then MuJoCo C alone, so that it has all cores.
4. Fit the friction of a scanned object (calibrate.py).
5. Write results/nabla_benchmark.json.
A finished part is skipped, so a stopped run continues in the same --out folder.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import scenes as S

REPO = Path(__file__).resolve().parents[3]
DEST = REPO / "real2sim2real/results/nabla_benchmark.json"
WORLDS = [1, 64, 1024, 4096, 16384]
CALIBRATE = {"kitchen": "lego_bulldozer"}


def summarize(records: list[dict]) -> list[dict]:
    """One row for each scene and number of worlds: control steps per second of each engine, and the ratios.

    mujoco_gradients_per_s: central differences over the nv start velocities cost 2 nv steps of MuJoCo C."""
    by = {(r["scene"], r["engine"]): r for r in records}
    rows = []
    for scene in dict.fromkeys(r["scene"] for r in records):
        get = lambda e, key="forward_s": {int(n): s for n, s in by.get((scene, e), {}).get(key, {}).items()}
        cpu, warp, nab, grad = get("mujoco"), get("mujoco_warp"), get("nabla"), get("nabla", "forward_backward_s")
        for n in sorted(set(cpu) | set(warp) | set(nab)):
            row = {"scene": scene, "worlds": n}
            for name, d in (("mujoco", cpu), ("mujoco_warp", warp), ("nabla", nab), ("nabla_with_gradient", grad)):
                row[name + "_steps_per_s"] = n / d[n] if n in d else None
            row["mujoco_gradients_per_s"] = n / cpu[n] / (2 * by[(scene, "mujoco")]["nv"]) if n in cpu else None
            row["nabla_over_mujoco"] = cpu[n] / nab[n] if n in cpu and n in nab else None
            row["nabla_over_mujoco_warp"] = warp[n] / nab[n] if n in warp and n in nab else None
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("IMV_DATA", "")) / "real2sim2real/scenes")
    ap.add_argument("--scenes", nargs="+", default=list(S.SCENES), choices=list(S.SCENES))
    ap.add_argument("--worlds", type=int, nargs="+", default=WORLDS)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--dest", type=Path, default=DEST)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    refused, ready = {}, []
    for name in a.scenes:
        c = S.convert(a.root / S.SCENES[name])
        if c["ok"]:
            ready.append(name)
        else:
            refused[name] = c["reason"]
            print("[nabla] not supported:", name, c["reason"], flush=True)
    free: queue.Queue = queue.Queue()
    for g in range(a.gpus):
        free.put(g)

    def call(tag: str, module: str, args: list[str]) -> bool:
        if (a.out / f"{tag}.json").exists():
            return True  # finished in an earlier run into the same folder
        gpu = free.get()
        try:
            with open(a.out / f"{tag}.log", "w") as log:
                rc = subprocess.run([sys.executable, "-m", f"real2sim2real.benchmarks.nabla.{module}", *args, "--out", str(a.out / f"{tag}.json")],
                                    cwd=REPO, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}, stdout=log, stderr=subprocess.STDOUT).returncode
        finally:
            free.put(gpu)
        print(f"[nabla] {tag}: {'ok' if rc == 0 else f'FAILED ({rc})'}", flush=True)
        return rc == 0

    xml = lambda name: ["--xml", str(a.root / S.SCENES[name])]
    engine = lambda e, name, worlds: [e, "--scene", name, *xml(name), "--worlds", *map(str, worlds)]
    with ThreadPoolExecutor(a.gpus) as pool:
        ok = list(pool.map(lambda n: call(f"build_{n}", "engines", engine("nabla", n, [])), ready))
        jobs = [(f"{e}_{n}", "engines", engine(e, n, a.worlds)) for n in ready for e in ("nabla", "mujoco_warp")]
        ok += list(pool.map(lambda j: call(*j), jobs))
        fits = [n for n in ready if n in CALIBRATE]
        ok += list(pool.map(lambda n: call(f"calibrate_{n}", "calibrate", [*xml(n), "--body", CALIBRATE[n]]), fits))
    ok += [call(f"mujoco_{n}", "engines", engine("mujoco", n, a.worlds)) for n in ready]
    if not all(ok):
        raise SystemExit("a run failed: read the logs in the output folder")
    records = [json.loads((a.out / f"{e}_{n}.json").read_text()) for n in ready for e in ("mujoco", "mujoco_warp", "nabla")]
    builds = {n: json.loads((a.out / f"build_{n}.json").read_text())["build_s"] for n in ready}
    res = {"control_step_s": S.CONTROL_DT, "not_supported": refused, "build_s": builds, "table": summarize(records), "records": records,
           "calibration": {n: json.loads((a.out / f"calibrate_{n}.json").read_text()) for n in fits}}
    a.dest.write_text(json.dumps(res, indent=1) + "\n")
    print("[nabla] wrote", a.dest.name)


if __name__ == "__main__":
    main()
