# SPDX-License-Identifier: Apache-2.0
"""Flow chart of the OmniWorld geometry benchmark README.

Regenerate: python3 -m tools.readme_figures all --slug omniworld-geometry-bench
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, S, grid

D = "real2sim2real/benchmarks/omniworld/"

ENTRIES = [
    Entry(
        D + "README.md",
        grid(
            "omniworld-geometry-bench", "OmniWorld geometry benchmark of the video path",
            "fetch.py downloads only the metadata and the geometric-prediction benchmark of OmniWorld from the Hub, "
            "51 GB at a pinned revision, and unpacks the first 200 frames of 49 game sequences with their depth, "
            "camera poses and video. Two branches use these frames. The models step runs VGGT-1B and Depth Anything 3 "
            "metric under the protocol of the paper. The pipeline step runs the plugins of the testbed: "
            "capture.images, poses.colmap and metric.mono_depth. Both feed the metrics step, which compares depth, "
            "camera paths and metric scale with the ground truth and writes one results file.",
            (
                S("hub", "OmniWorld", "input", "cloud", "Hub, pinned revision", col=0, row=1),
                S("fetch", "Fetch", "step", "funnel", "51 GB of 30.75 TB", col=1, row=1, sub2="fetch.py"),
                S("frames", "Frames", "data", "database", "49 sequences, 200 frames", col=2, row=1,
                  sub2="depth, poses, MP4"),
                S("models", "Models", "step", "network", "paper protocol", gpu=True, col=3, row=0,
                  sub2="VGGT-1B, DA3 metric"),
                S("pipe", "Pipeline", "step", "film", "plugins of the testbed", gpu=True, col=3, row=2,
                  sub2="COLMAP, DA3 scale"),
                S("metrics", "Metrics", "step", "ruler", "against the truth", col=4, row=1,
                  sub2="Abs Rel, ATE, scale"),
                S("results", "Results", "data", "chart", "means, 95 % intervals", col=5, row=1,
                  sub2="omniworld_geometry.json"),
            ),
            (E("hub", "fetch"), E("fetch", "frames"), E("frames", "models"), E("frames", "pipe"),
             E("models", "metrics"), E("pipe", "metrics"), E("metrics", "results")),
            pitch=250,
        ),
        caption="Read from left to right: the frames feed two branches, and both branches meet in the metrics.",
    ),
]
