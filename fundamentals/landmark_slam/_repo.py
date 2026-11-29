"""Functions that this lesson takes from other parts of the repository (import, no copy).

| Name | Source |
|---|---|
| `wrap_angle` | pora_solutions/ch14/slam_utils.py:9 |
| `absolute_trajectory_rmse` | pora_solutions/ch14/slam_utils.py:134 |
| `compute_nees` | isaac-sim/lime_lab/sensor_fusion.py:328 (pose NEES, 3 DoF) |

Neither folder is a Python package on the default path, so this module adds the two folders to sys.path.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # slam_utils imports pyplot; the lesson runs headless

REPO_ROOT = Path(__file__).resolve().parents[2]
_PORA_CH14 = REPO_ROOT / "pora_solutions" / "ch14"
_ISAAC_SIM = REPO_ROOT / "isaac-sim"

for _p in (_PORA_CH14, _ISAAC_SIM):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from slam_utils import absolute_trajectory_rmse, wrap_angle  # noqa: E402
from lime_lab.sensor_fusion import compute_nees  # noqa: E402

__all__ = ["REPO_ROOT", "wrap_angle", "absolute_trajectory_rmse", "compute_nees"]
