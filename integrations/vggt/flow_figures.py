# SPDX-License-Identifier: Apache-2.0
"""Flow chart of the VGGT lesson README.

Regenerate: python3 -m tools.readme_figures all --slug vggt-pipeline
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, S, grid

ENTRIES = [
    Entry(
        "integrations/vggt/README.md",
        grid(
            "vggt-pipeline", "VGGT in the poses stage",
            "Photos in any order go through VGGT, which gives a camera and a depth map for each photo in one pass. The "
            "second look runs VGGT again with another reference photo. If the two camera paths contradict each other, "
            "the stage stops. Otherwise the refinement matches SIFT features of photos that see the same surface and "
            "moves the cameras by bundle adjustment; a check keeps the better result. The metric stage then adds the "
            "scale in metres, and the splat stage builds the scene.",
            (
                S("photos", "Photos", "input", "camera", "any order, 2 to 300", col=0),
                S("vggt", "VGGT", "step", "network", "cameras and depth", gpu=True, col=1, sub2="one pass"),
                S("look", "Second look", "guard", "shield", "another reference", gpu=True, col=2, sub2="stops a guess"),
                S("refine", "Refinement", "step", "gear", "SIFT, bundle adjustment", col=3, sub2="kept if it fits"),
                S("metric", "Metric scale", "step", "ruler", "units to metres", gpu=True, col=4, sub2="metric.mono_depth"),
                S("splat", "Splat", "target", "splat", "scene to look at", gpu=True, col=5, sub2="recon.gsplat"),
            ),
            (E("photos", "vggt"), E("vggt", "look"), E("look", "refine"), E("refine", "metric"), E("metric", "splat")),
            pitch=250,
        ),
        caption="Read from left to right. The dark tile is a check: every photo set must pass it before the later stages see it.",
    ),
]
