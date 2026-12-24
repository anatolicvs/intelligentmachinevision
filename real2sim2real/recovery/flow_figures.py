# SPDX-License-Identifier: Apache-2.0
"""Flow chart of the recovery README.

Regenerate: python3 -m tools.readme_figures all --slug r2s-recovery
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, S, grid

D = "real2sim2real/recovery/"

ENTRIES = [
    Entry(
        D + "README.md",
        grid(
            "r2s-recovery", "One pick with recovery",
            "The arm tries a pick. The check names the result. A success becomes task data. After a failure the arm "
            "goes back, looks again and searches a new grasp, and the check runs again. A verified recovery becomes "
            "recovery data. If no grasp is in reach, the case goes to a person.",
            (
                S("try", "Try", "step", "gripper", "plan from the scan", col=0, row=1),
                S("check", "Check", "guard", "shield", "names the failure", col=1, row=1, sub2="held by the fingers only?"),
                S("task", "Task data", "data", "file_out", "the try worked", col=2, row=0),
                S("look", "Look", "step", "camera", "where is it now?", col=2, row=1),
                S("skill", "New grasp", "step", "arm", "direction, tilt, arm", col=3, row=1),
                S("verify", "Check again", "guard", "shield", "same rule", col=4, row=1),
                S("rec", "Recovery data", "data", "file_out", "with its instruction", col=5, row=1),
                S("person", "Ask a person", "target", "person", "nothing in reach", col=3, row=2),
            ),
            (E("try", "check"), E("check", "task"), E("check", "look"), E("look", "skill"), E("skill", "verify"),
             E("verify", "rec"), E("skill", "person")),
            pitch=230,
        ),
        caption="Read from left to right. The two shields apply the same rule, before and after the recovery.",
    ),
]
