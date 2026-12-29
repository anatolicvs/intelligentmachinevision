"""Functions that this lesson takes from other parts of the repository (import, no copy).

| Name | Source |
|---|---|
| `wrap_angle` | third_party/pora-exercises/ch14/slam_utils.py:9 |
| `absolute_trajectory_rmse` | third_party/pora-exercises/ch14/slam_utils.py:134 |
| `compute_nees` | isaac-sim/lime_lab/sensor_fusion.py (pose NEES, 3 DoF) |

The submodule third_party/pora-exercises has the same slam_utils.py in ch14/. The public copy of this repository has
only the submodule. When pora_solutions/ is missing, this module uses the submodule file.
Neither folder is a Python package on the default path, so this module adds the two folders to sys.path.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # slam_utils imports pyplot; the lesson runs headless

REPO_ROOT = Path(__file__).resolve().parents[2]
_PORA_CH14_DIRS = (REPO_ROOT / "pora_solutions" / "ch14", REPO_ROOT / "third_party" / "pora-exercises" / "ch14")
_PORA_CH14 = next((p for p in _PORA_CH14_DIRS if (p / "slam_utils.py").is_file()), None)
if _PORA_CH14 is None:
    raise ImportError("PoRA ch14/slam_utils.py is missing. Get it with: "
                      "git submodule update --init --depth 1 third_party/pora-exercises")
_ISAAC_SIM = REPO_ROOT / "isaac-sim"

for _p in (_PORA_CH14, _ISAAC_SIM):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from slam_utils import absolute_trajectory_rmse, wrap_angle  # noqa: E402
from lime_lab.sensor_fusion import compute_nees  # noqa: E402

__all__ = ["REPO_ROOT", "wrap_angle", "absolute_trajectory_rmse", "compute_nees"]
