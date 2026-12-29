"""CPU use of the node every N seconds, from /proc/stat (ours). Linux only.

  python -m reinforcement_learning.rllib.sysmon --out cpu_use.csv --every 30
Columns: unix time, busy cores (sum over all cores, 0 to the number of cores), busy percent, load average (1 min).
"""

from __future__ import annotations

import argparse
import os
import time


def read_cpu() -> tuple[float, float]:
    """(busy jiffies, total jiffies) summed over all cores."""
    with open("/proc/stat") as f:
        fields = [float(x) for x in f.readline().split()[1:]]
    idle = fields[3] + fields[4]                 # idle + iowait
    return sum(fields) - idle, sum(fields)


def busy_fraction(before: tuple[float, float], after: tuple[float, float]) -> float:
    busy, total = after[0] - before[0], after[1] - before[1]
    return busy / total if total > 0 else 0.0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=float, default=30.0)
    args = p.parse_args()
    cores = os.cpu_count() or 1
    new = not os.path.exists(args.out)
    with open(args.out, "a") as f:
        if new:
            f.write("time,busy_cores,busy_percent,load1\n")
        last = read_cpu()
        while True:
            time.sleep(args.every)
            now = read_cpu()
            frac = busy_fraction(last, now)
            last = now
            f.write(f"{time.time():.0f},{frac * cores:.2f},{100 * frac:.1f},{os.getloadavg()[0]:.2f}\n")
            f.flush()


if __name__ == "__main__":
    raise SystemExit(main())
