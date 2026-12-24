# SPDX-License-Identifier: Apache-2.0
"""Which poses plugin fits which capture: figure of real2sim2real/README.md, section 2.3.

Regenerate: python3 -m tools.readme_figures all --slug r2s-poses-choice
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, S, grid

ENTRIES = [
    Entry(
        "real2sim2real/README.md",
        grid(
            "r2s-poses-choice", "Which poses plugin fits the capture",
            "Four kinds of input and the poses plugin for each. A phone scan with sensors goes to poses.arkit. Many "
            "photos or a video with much overlap go to poses.colmap. A video that COLMAP cannot solve goes to "
            "poses.lingbot. A few photos from different sides go to poses.vggt, which checks itself with a second look. "
            "All four write the same cameras.json.",
            (
                S("scan", "Phone scan", "input", "lidar", "path and depth", col=0, row=0, sub2="from ARKit"),
                S("many", "Many photos", "input", "camera", "or a video", col=2, row=0, sub2="much overlap"),
                S("video", "Hard video", "input", "film", "COLMAP fails", col=0, row=1, sub2="photos in time order"),
                S("few", "Few photos", "input", "camera", "3 to 20", col=2, row=1, sub2="from different sides"),
                S("arkit", "poses.arkit", "step", "track", "copies the path", col=1, row=0, sub2="in metres"),
                S("colmap", "poses.colmap", "step", "points", "matched corners", col=3, row=0, sub2="CPU is enough"),
                S("lingbot", "poses.lingbot", "step", "network", "network, then matches", gpu=True, col=1, row=1),
                S("vggt", "poses.vggt", "step", "network", "network, second look", gpu=True, col=3, row=1, sub2="research only"),
            ),
            (E("scan", "arkit"), E("many", "colmap"), E("video", "lingbot"), E("few", "vggt")),
            pitch=250,
        ),
        caption="Find your capture on an orange tile and follow its arrow. All four plugins write the same `cameras.json`.",
    ),
]
