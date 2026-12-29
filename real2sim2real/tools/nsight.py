"""What did the GPU do? Reads the SQLite export of NVIDIA Nsight Systems and prints a few plain numbers.

    nsys profile --trace=cuda,nvtx --export=sqlite -o run PROGRAM ...
    python -m real2sim2real.tools.nsight run.sqlite

busy       share of the time in which at least one kernel ran on the GPU
waiting    the rest: the GPU waits for the CPU, for data or for the next command
copies     time and size of the copies between CPU and GPU
kernels    the kernels with the most time

The window goes from the first to the last kernel. With --range NAME only the NVTX ranges of that name count.

    ncu --import run.ncu-rep --csv --page raw | python -m real2sim2real.tools.nsight --kernels

The second form reads the table of NVIDIA Nsight Compute and keeps, for each kernel call, the name and two rates in percent
of the peak rate of the GPU: its compute units (sm__throughput) and its memory (gpu__dram_throughput).
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path


def covered(spans: list[tuple[int, int]]) -> int:
    """Length of the union of time spans, so that two kernels at the same time count once."""
    total, end = 0, None
    for a, b in sorted(spans):
        if end is None or a > end:
            total, end = total + b - a, b
        elif b > end:
            total, end = total + b - end, b
    return total


def clip(spans, windows):
    return [(max(a, x), min(b, y)) for a, b in spans for x, y in windows if min(b, y) > max(a, x)]


def summary(file: Path, name: str | None = None, top: int = 5) -> dict:
    db = sqlite3.connect(f"file:{Path(file).resolve()}?mode=ro", uri=True)
    tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        raise SystemExit("the file holds no GPU kernels; profile with --trace=cuda")
    kernels = db.execute("select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName").fetchall()
    if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tables:           # many kernels that start as one block
        kernels += [(a, b, "CUDA graph") for a, b in db.execute("select start, end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE")]
    copies = db.execute("select start, end, bytes from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind in (1, 2)").fetchall() if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables else []
    if name:
        windows = db.execute("select e.start, e.end from NVTX_EVENTS e left join StringIds s on s.id = e.textId "
                             "where coalesce(e.text, s.value) = ? and e.end is not null", (name,)).fetchall()
        if not windows:
            raise SystemExit(f"no NVTX range {name}")
    else:
        windows = [(min(k[0] for k in kernels), max(k[1] for k in kernels))]
    wall = covered(windows)
    busy = covered(clip([k[:2] for k in kernels], windows))
    by_name: dict[str, int] = {}
    for a, b, kernel in kernels:
        for x, y in clip([(a, b)], windows):
            by_name[kernel] = by_name.get(kernel, 0) + y - x
    inside = [c for c in copies if clip([c[:2]], windows)]
    return {"seconds": round(wall / 1e9, 4), "ranges": len(windows) if name else None, "busy": round(busy / wall, 3), "waiting": round(1 - busy / wall, 3),
            "copies": {"seconds": round(covered(clip([c[:2] for c in copies], windows)) / 1e9, 4), "megabytes": round(sum(c[2] for c in inside) / 1e6, 1)},
            "kernels": [{"name": k, "seconds": round(v / 1e9, 4), "share_of_busy": round(v / busy, 3)}
                        for k, v in sorted(by_name.items(), key=lambda kv: -kv[1])[:top]]}


def kernels(table) -> list[dict]:
    rate = lambda row, unit: float(row[f"{unit}.avg.pct_of_peak_sustained_elapsed"])
    return [{"kernel": row["Kernel Name"].split("<")[0].split()[-1], "compute_percent_of_peak": rate(row, "sm__throughput"),
             "memory_percent_of_peak": rate(row, "gpu__dram_throughput")} for row in csv.DictReader(table) if row["Kernel Name"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path, nargs="?")
    ap.add_argument("--range", help="count only the NVTX ranges of this name")
    ap.add_argument("--kernels", action="store_true", help="read the table of Nsight Compute from the standard input")
    a = ap.parse_args()
    print(json.dumps(kernels(sys.stdin) if a.kernels else summary(a.file, a.range), indent=1))
