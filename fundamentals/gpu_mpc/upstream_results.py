"""Collects the numbers that third_party/MPCGPU printed in one run of slurms/mpcgpu_demo.sh.

    python -m fundamentals.gpu_mpc.upstream_results RUN_DIR --host LABEL

RUN_DIR is the output directory of the Slurm script. LABEL is a name for the machine that you
want in the file, for example a pseudonym. The name of the machine itself is not copied.
The result is figures/mpcgpu_upstream_results.json. Each number in it comes from the upstream
programs. None comes from the NumPy code of this lesson.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "figures" / "mpcgpu_upstream_results.json"
# Average speedup of the linear solve, GPU PCG against CPU QDLDL: paper, figure 4.
# The five values are the ones that upstream lists in tools/icra_tables.py (PUBLISHED_SPEEDUP).
PAPER_SPEEDUP = {32: 1.0, 64: 1.5, 128: 1.9, 256: 3.6, 512: 3.3}
META_KEYS = ("job", "gpu", "compute_capability", "gpu_memory", "driver", "arch", "nvcc", "cpu", "commits")


def parse_result_line(text):
    """The last `RESULT offsets=... mean=... max=... final=...` line of a program output, as a dict."""
    found = re.findall(r"RESULT offsets=(\d+) mean=([0-9.eE+-]+) max=([0-9.eE+-]+) final=([0-9.eE+-]+)", text)
    if not found:
        return None
    offsets, mean, largest, final = found[-1]
    return {"offsets": int(offsets), "mean_m": float(mean), "max_m": float(largest), "final_m": float(final)}


def _summary(folder):
    path = folder / "summary.json"
    if not path.exists():
        return None
    s = json.loads(path.read_text())
    out = {
        "trials": s.get("trials"), "deterministic": s.get("deterministic"),
        "l2_mean_m": s["l2_error_m"]["mean"], "l2_max_m": s["l2_error_m"]["max"], "l2_final_m": s["l2_error_m"]["final"],
        "sqp_mean_iters": s["sqp"].get("mean_iters"), "rho_exits": s["sqp"].get("rho_exits", s["sqp"].get("rho_max_exits")),
        "linear_solves": s["linsys"]["solves"], "mean_pcg_iters": s["linsys"]["mean_pcg_iters"],
        "max_pcg_iters": s["linsys"]["max_pcg_iters"], "pcg_max_iter_exits": s["linsys"]["pcg_max_iter_exits"],
        "control_updates": s.get("control_updates"),
    }
    config = s.get("config", {})
    for key in ("pcg_exit_tol", "pcg_max_iter", "timestep_s", "sqp_max_time_us"):
        if key in config:
            out[key] = config[key]
    if "timing_us" in s:
        out["linsys_us"] = s["timing_us"]["linsys"]
        out["sqp_us"] = s["timing_us"]["sqp"]
    report = folder / "report.json"
    if report.exists():
        r = json.loads(report.read_text())
        out["report_passed"] = r.get("passed")
        out["failed_checks"] = sorted(name for name, ok in r.get("checks", {}).items() if not ok)
    return out


def _raw(folder, name):
    """All trials of one raw result file as one array, or None."""
    parts = [np.loadtxt(path, ndmin=1) for path in sorted(folder.glob(f"trial_*_{name}.result"))]
    return np.concatenate(parts) if parts else None


def _raw_statistics(pcg_folder, qdldl_folder):
    """Numbers that need each single solve: the share of fast solves and the cost of one CG iteration."""
    out = {}
    times, iters = _raw(pcg_folder, "linsys_times"), _raw(pcg_folder, "pcg_iters")
    direct = _raw(qdldl_folder, "linsys_times")
    if times is None or direct is None:
        return out
    out["share_pcg_solves_10x_faster_than_fastest_qdldl"] = float(np.mean(times * 10.0 <= direct.min()))
    out["share_pcg_solves_faster_than_fastest_qdldl"] = float(np.mean(times <= direct.min()))
    out["share_pcg_solves_slower_than_slowest_qdldl"] = float(np.mean(times > direct.max()))
    out["share_pcg_solves_2x_slower_than_qdldl_median"] = float(np.mean(times >= 2.0 * np.median(direct)))
    out["pcg_slowest_over_qdldl_slowest"] = float(times.max() / direct.max())
    out["qdldl_fastest_us"], out["qdldl_slowest_us"] = float(direct.min()), float(direct.max())
    out["qdldl_p01_us"], out["qdldl_p99_us"] = (float(v) for v in np.percentile(direct, (1, 99)))
    if iters is not None and iters.size == times.size and np.ptp(iters) > 0:
        slope, offset = np.polyfit(iters, times, 1)
        out["pcg_us_per_iteration"], out["pcg_fixed_us"] = float(slope), float(offset)
        out["share_pcg_solves_with_zero_iterations"] = float(np.mean(iters == 0))
    return out


def collect(run_dir, host):
    """Reads one run directory. Returns the dict that goes into the JSON file."""
    run = Path(run_dir)
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    out = {
        "source": "programs of third_party/MPCGPU (commit 3a55f78), run by slurms/mpcgpu_demo.sh",
        "meta": {"host": host, **{key: meta[key] for key in META_KEYS if key in meta}},
        "figure_eight": {}, "horizons": {},
    }
    for backend in ("pcg", "qdldl"):
        log = run / "fig8" / f"{backend}.log"
        if log.exists():
            text = log.read_text(errors="replace")
            result = parse_result_line(text)
            if result:
                hashes = re.findall(r"STATE_HASH (\w+)", text)
                out["figure_eight"][backend] = {**result, **({"state_hash": hashes[-1]} if hashes else {})}
    knots = sorted({int(p.name.split("-N")[1]) for profile in ("correctness", "timing")
                    for p in (run / "icra" / profile).glob("*-N*") if p.is_dir()})
    for n in knots:
        row = {"paper_speedup": PAPER_SPEEDUP.get(n)}
        for profile in ("correctness", "timing"):
            entries = {backend: _summary(run / "icra" / profile / f"{backend}-N{n}") for backend in ("pcg", "qdldl")}
            entries = {backend: entry for backend, entry in entries.items() if entry}
            if entries:
                row[profile] = entries
        timing = row.get("timing", {})
        if "linsys_us" in timing.get("pcg", {}) and "linsys_us" in timing.get("qdldl", {}):
            fast, slow = timing["pcg"]["linsys_us"], timing["qdldl"]["linsys_us"]
            row["speedup_mean"] = slow["mean"] / fast["mean"]
            row["speedup_median"] = slow["median"] / fast["median"]
            row.update(_raw_statistics(run / "icra" / "timing" / f"pcg-N{n}", run / "icra" / "timing" / f"qdldl-N{n}"))
        out["horizons"][str(n)] = row
    for name, key in (("host_tests.log", "host_tests"), ("gates.log", "gpu_gates")):
        log = run / name
        if log.exists():
            lines = [line.strip("= \n") for line in log.read_text(errors="replace").splitlines()
                     if re.search(r"\d+ (passed|failed|error)", line)]
            if lines:
                out[key] = lines[-1]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--host", required=True, help="label for the machine, for example a pseudonym")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    result = collect(args.run_dir, args.host)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.out}: horizons {', '.join(result['horizons'])}")
    for n, row in result["horizons"].items():
        if "speedup_mean" in row:
            fast, slow = row["timing"]["pcg"]["linsys_us"], row["timing"]["qdldl"]["linsys_us"]
            print(f"  N={n:>3}: PCG {fast['mean']:7.1f} us mean, {fast['median']:6.1f} us median | QDLDL {slow['mean']:7.1f} us mean"
                  f" | speedup {row['speedup_mean']:.1f}x mean, {row['speedup_median']:.1f}x median (paper {row['paper_speedup']}x)")


if __name__ == "__main__":
    main()
