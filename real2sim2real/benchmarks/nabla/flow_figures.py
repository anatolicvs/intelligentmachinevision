# SPDX-License-Identifier: Apache-2.0
"""Flow chart of the engine benchmark README.

Regenerate: python3 -m tools.readme_figures all --slug nabla-engine-bench
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, S, grid

D = "real2sim2real/benchmarks/nabla/"

ENTRIES = [
    Entry(
        D + "README.md",
        grid(
            "nabla-engine-bench", "MuJoCo and NablaEngine on scanned scenes",
            "An exported scene of the testbed goes through the converter, which names each contact pair and checks "
            "that NablaEngine covers the model. MuJoCo makes 1024 start states. Three engines take the same model and "
            "the same states: MuJoCo C on the CPU, MuJoCo Warp and NablaEngine on the GPU. The comparison measures "
            "speed, the error of the step and the error of the gradient against a converged MuJoCo C solution, and "
            "writes one results file.",
            (
                S("scene", "Scene", "input", "cube_check", "export of the testbed", col=0, row=1, sub2="scene.xml"),
                S("convert", "Convert", "guard", "shield", "same physics, checked", col=1, row=1, sub2="named contact pairs"),
                S("states", "States", "data", "dice", "pushed objects", col=2, row=1, sub2="1024 start states"),
                S("cpu", "MuJoCo C", "step", "cpu", "all CPU cores", col=3, row=0, sub2="float64"),
                S("warp", "MuJoCo Warp", "step", "bolt", "one GPU", gpu=True, col=3, row=1, sub2="float32"),
                S("nabla", "NablaEngine", "step", "sigma", "one GPU, with gradient", gpu=True, col=3, row=2, sub2="float32"),
                S("compare", "Compare", "step", "ruler", "speed and errors", col=4, row=1, sub2="converged reference"),
                S("results", "Results", "data", "chart", "all numbers", col=5, row=1, sub2="nabla_benchmark.json"),
            ),
            (E("scene", "convert"), E("convert", "states"), E("states", "cpu"), E("states", "warp"), E("states", "nabla"),
             E("cpu", "compare"), E("warp", "compare"), E("nabla", "compare"), E("compare", "results")),
            pitch=250,
        ),
        caption="Read from left to right: three engines get the same model and start states, then one step compares them.",
    ),
]
