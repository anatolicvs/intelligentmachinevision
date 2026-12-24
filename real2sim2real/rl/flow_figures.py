# SPDX-License-Identifier: Apache-2.0
"""Flow chart of the README of the lift policy.

Regenerate: python3 -m tools.readme_figures all --slug openarm-rl-lift
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, G, S, grid

ENTRIES = [
    Entry(
        "real2sim2real/rl/README.md",
        grid(
            "openarm-rl-lift", "From a scanned scene to a tested lift policy",
            "The exported OpenArm scene goes into MuJoCo Warp, which runs thousands of copies on one GPU. Each copy gets its "
            "own hand friction, object place and mass. PPO of DexRL collects 24 steps from every copy and improves the "
            "policy, and the new policy acts in the copies again. After enough success the curriculum makes the ranges "
            "harder. The finished policy goes to the test in MuJoCo C, next to the scripted pick, with the same places and "
            "the same success rule. The counts go to a results file.",
            (
                S("scene", "Scene", "input", "cube_check", "scan with OpenArm", col=0, row=0, sub2="scene_openarm.xml"),
                S("worlds", "Many worlds", "step", "dice", "8192 copies", gpu=True, col=1, row=0, sub2="MuJoCo Warp"),
                S("ppo", "PPO", "step", "sigma", "DexRL, one seed per GPU", gpu=True, col=2, row=0, sub2="openarm_lift_ppo.yaml"),
                S("test", "Test", "guard", "shield", "same places, same rule", col=3, row=0, sub2="MuJoCo C, GuardedSim"),
                S("results", "Results", "data", "chart", "policy and script", col=4, row=0, sub2="openarm_rl_lift.json"),
                S("curr", "Curriculum", "step", "gear", "harder after success", col=0, row=1, sub2="friction, place, mass"),
                S("script", "Scripted pick", "step", "arm", "the baseline", col=3, row=1, sub2="demos.openarm_pick"),
            ),
            (E("scene", "worlds"), E("worlds", "ppo"), E("ppo", "test"), E("test", "results"),
             E("curr", "worlds"), E("script", "results")),
            groups=(G("worlds ppo", "Training"),),
            pitch=250,
        ),
        caption="Read from left to right: many copies of the scan teach one policy. Then a second engine tests it next to the script.",
    ),
]
