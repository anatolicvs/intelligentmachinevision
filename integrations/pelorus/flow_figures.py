# SPDX-License-Identifier: Apache-2.0
"""Flow chart of the Pelorus README.

Regenerate: python3 -m tools.readme_figures all --slug int-pelorus-paths
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, S, grid

ENTRIES = [
    Entry(
        "integrations/pelorus/README.md",
        grid(
            "int-pelorus-paths", "One bag, two ways to run Pelorus",
            "The simulated rig of the plain_slam lesson writes one ROS 2 bag with laser scans, IMU data and the true "
            "pose. The upper branch compiles Pelorus to WebAssembly and runs it in a browser tab. The lower branch "
            "runs the Pelorus wheel and our own filter on the CPU, each on its own. Both branches end in the same metrics, "
            "which compare each path with the true path and write results.json.",
            (
                S("bag", "Bag", "input", "lidar", "scans, IMU, truth", col=0, row=1, sub2="make_bag.py"),
                S("build", "Build", "step", "gear", "Rust to WebAssembly", col=1, row=0, sub2="build_web.sh"),
                S("page", "Browser tab", "step", "browser", "odometry in the page", col=2, row=0, sub2="serve_web.sh"),
                S("wheel", "Native runs", "step", "terminal", "Pelorus and our filter", col=1.5, row=2,
                  sub2="benchmark.py"),
                S("score", "Score", "guard", "ruler", "ATE and RPE", col=3, row=1, sub2="plain_slam/metrics.py"),
                S("res", "Results", "data", "chart", "5 seeds, 95 % intervals", col=4, row=1, sub2="results.json"),
            ),
            (E("bag", "build"), E("build", "page"), E("bag", "wheel"), E("page", "score"),
             E("wheel", "score"), E("score", "res")),
            pitch=250,
        ),
        caption="Read from left to right: one bag feeds the browser branch and the native branch.",
    ),
]
