"""Run the upstream urdf2vla test suite and keep the counts in results/upstream_tests.json.

    export IMV_DATA=${IMV_DATA:-$HOME/imv_data}&& $IMV_DATA/urdf2vla/venv/bin/python -m vla.urdf2vla.upstream_tests

Three runs: the pinned commit, the same commit with the proposed finger rule (pytest plugin vla.urdf2vla.finger_rule),
and the submodule commit when its worktree exists (upstream_5aff381, made with `git worktree add`).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time

from vla.urdf2vla.cpu_lab import data_dir
from vla.urdf2vla.pins import HERE, REPO, SUBMODULE_COMMIT, UPSTREAM_COMMIT, scrub


def run(worktree, extra: list[str], label: str) -> dict:
    env = {**os.environ, "PYTHONPATH": f"{worktree / 'src'}{os.pathsep}{REPO}"}
    t0 = time.time()
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs", *extra],
                       cwd=worktree, env=env, capture_output=True, text=True)
    tail = p.stdout.strip().splitlines()[-1]
    counts = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|skipped|errors?)", tail)}
    skips = sorted({m.strip() for m in re.findall(r"SKIPPED \[\d+\] [^:]+:\d+: (.*)", p.stdout)})
    print(f"[upstream_tests] {label}: {tail}")
    return {"label": label, "commit": worktree.name.removeprefix("upstream_"), "exit": p.returncode, "counts": counts,
            "summary": tail, "skip_reasons": skips, "seconds": round(time.time() - t0, 1)}


def main() -> int:
    d = data_dir()
    rows = [run(d / f"upstream_{UPSTREAM_COMMIT[:7]}", [], "pinned commit"),
            run(d / f"upstream_{UPSTREAM_COMMIT[:7]}", ["-p", "vla.urdf2vla.finger_rule"], "pinned commit + finger rule v2")]
    sub = d / f"upstream_{SUBMODULE_COMMIT[:7]}"
    if sub.exists():
        rows.append(run(sub, [], "submodule commit"))
    (HERE / "results" / "upstream_tests.json").write_text(scrub(json.dumps({"kind": "urdf2vla_upstream_tests", "runs": rows}, indent=1)) + "\n")
    return 0 if all(r["exit"] == 0 for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
