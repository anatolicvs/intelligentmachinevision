# SPDX-License-Identifier: Apache-2.0
"""Flow chart of the soft-body evaluation README.

Regenerate: python3 -m tools.readme_figures all --slug softbody-eval
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, S, grid

D = "real2sim2real/softbody_eval/"

ENTRIES = [
    Entry(
        D + "README.md",
        grid(
            "softbody-eval", "Soft-body policy evaluation",
            "fetch.py downloads pinned policies, spring-mass twins and splat scans from the Hub. The policies and the "
            "twin with its splats enter the simulator. run_eval.py plays each start state of the grid, and the "
            "success rule of the paper scores the last 100 frames. report.py compares our counts with the simulated "
            "and real counts of the paper, and writes one results file.",
            (
                S("hub", "Released files", "input", "cloud", "Hub, pinned revision", col=0, row=1),
                S("fetch", "Fetch", "step", "funnel", "5.3 GB, SHA-256", col=1, row=1, sub2="fetch.py"),
                S("policy", "Policies", "data", "network", "ACT and DP", col=2, row=0, sub2="10 checkpoints"),
                S("twin", "Soft twin", "data", "splat", "springs and splats", col=2, row=2, sub2="rope, T-block"),
                S("episodes", "Episodes", "step", "arm", "27 or 16 start states", gpu=True, col=3, row=1,
                  sub2="run_eval.py"),
                S("rule", "Success rule", "guard", "shield", "30 of the last 100 frames", col=4, row=1),
                S("report", "Compare", "step", "ruler", "with the paper", col=5, row=1, sub2="report.py"),
                S("results", "Results", "data", "chart", "counts, intervals, r", col=6, row=1,
                  sub2="softbody_eval.json"),
            ),
            (E("hub", "fetch"), E("fetch", "policy"), E("fetch", "twin"), E("policy", "episodes"),
             E("twin", "episodes"), E("episodes", "rule"), E("rule", "report"), E("report", "results")),
            pitch=230,
        ),
        caption="Read from left to right: a policy meets the soft twin, and each episode gets a pass or a fail.",
    ),
]
