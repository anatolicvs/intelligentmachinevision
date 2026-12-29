"""Run the recovery suites of NVlabs/Recova from the submodule and count what reproduces.

    $IMV_DATA/real2sim2real/envs/recova/bin/python -m real2sim2real.recovery.upstream

Two runs of each of the seven suites:

frozen  the seeds of the release. The script compares each episode with the SHA-256 checksum of the release.
fresh   seeds shifted by --seed-offset, --fresh for each mode. The release publishes no result for them.

--avx512 off (the default) keeps OpenBLAS and NumPy from using AVX-512. With AVX-512 the matrix results differ in the
last bits, and the checksums of the release do not match. --avx512 auto leaves the choice to the two libraries.

Output: real2sim2real/results/recova_upstream.json. The episodes stay in $IMV_DATA/real2sim2real/recova/.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TWIN = REPO / "third_party" / "Recova" / "digital-twin"
OUT = REPO / "real2sim2real" / "results" / "recova_upstream.json"
SUITES = ("pencil_box_task", "pencil_box_recoveries", "pencil_box_more_recoveries", "rings_task", "rings_recoveries",
          "mahjong_draw", "mahjong_discard")

NO_AVX512 = {"OPENBLAS_CORETYPE": "Haswell", "NPY_DISABLE_CPU_FEATURES": "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL"}


def run(suite: str, kind: str, root: Path, workers: int, fresh: int, offset: int, avx512: str) -> dict:
    """One suite in a new folder. Returns the counts of its summary.json and, for frozen seeds, the checksum matches."""
    out = root / f"{suite}_{kind}"
    cmd = [sys.executable, "-m", "digital_twin.skills.evaluate", suite, "--output", str(out), "--workers", str(workers)]
    cmd += ["--check"] if kind == "frozen" else ["--count", str(fresh), "--seed-offset", str(offset)]
    env = {**os.environ, "PYTHONPATH": str(TWIN), "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
    for k in NO_AVX512:
        env.pop(k, None)
    if avx512 == "off":
        env.update(NO_AVX512)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    (root / f"{suite}_{kind}.log").write_text(p.stdout + p.stderr)
    if p.returncode:
        raise RuntimeError(f"{suite} {kind}: exit {p.returncode}, see {root / f'{suite}_{kind}.log'}")
    s = json.loads((out / "summary.json").read_text())
    row = {"suite": suite, "seeds": kind, "episodes": len(s["episodes"]), "seconds": round(time.time() - t0, 1),
           "successes": sum(e["success"] for e in s["episodes"]), "groups": s["groups"],
           "recovery_skills": s["recovery_skills"],
           "failed": [{k: e.get(k) for k in ("case_id", "failures", "error")} for e in s["episodes"] if not e["success"]]}
    if kind == "frozen":
        identical, compared = p.stdout.strip().splitlines()[-1].split()[0].split("/")
        row.update(identical=int(identical), compared=int(compared))
    print(f"{suite} {kind}: {row['successes']} of {row['episodes']}" +
          (f", {row['identical']} of {row['compared']} bit for bit" if kind == "frozen" else "") +
          f", {row['seconds']} s", flush=True)
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=3, help="processes for each suite run")
    ap.add_argument("--parallel", type=int, default=7, help="suite runs at the same time")
    ap.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    ap.add_argument("--fresh", type=int, default=10, help="fresh seeds for each mode; 0 runs the frozen seeds only")
    ap.add_argument("--seed-offset", type=int, default=5000)
    ap.add_argument("--avx512", choices=("off", "auto"), default="off")
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    data = Path(os.environ.get("IMV_DATA", Path.home() / "imv_data"))
    root = (a.root or data / "real2sim2real" / "recova" / time.strftime("%Y%m%d_%H%M%S")).resolve()
    root.mkdir(parents=True)
    commit = subprocess.run(["git", "-C", str(TWIN), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    jobs = [(s, k) for k in (("frozen", "fresh") if a.fresh else ("frozen",)) for s in a.suites]
    t0 = time.time()
    with ThreadPoolExecutor(a.parallel) as pool:
        rows = list(pool.map(lambda j: run(*j, root, a.workers, a.fresh, a.seed_offset, a.avx512), jobs))
    total = {k: {"episodes": sum(r["episodes"] for r in rows if r["seeds"] == k),
                 "successes": sum(r["successes"] for r in rows if r["seeds"] == k)} for k in ("frozen", "fresh")}
    total["frozen"]["identical"] = sum(r["identical"] for r in rows if r["seeds"] == "frozen")
    cpu = next((x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")), "unknown")
    has = "avx512f" in open("/proc/cpuinfo").read()
    a.out.write_text(json.dumps({"cpu": cpu, "cpu_has_avx512": has, "avx512": a.avx512, "recova_commit": commit, "fresh_seeds_per_mode": a.fresh, "seed_offset": a.seed_offset,
                                 "seconds": round(time.time() - t0, 1), "total": total, "rows": rows}, indent=1) + "\n")
    print(json.dumps(total), a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
