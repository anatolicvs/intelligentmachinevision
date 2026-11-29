"""vla_lab — Integrated URDF-to-VLA laboratory for ``intelligentmachinevision``.

Bridges:
  - ``third_party/urdf2vla`` (URDF analysis, host DLS reachability, DROID camera
    placement, HDF5 v2 -> LeRobot v2.1 + GR00T N1.7 modality & ``hold_tail``
    padding, ``gripper_timing``, ``release_check``, failure taxonomy, ZMQ protocol)
  - ``robot_control_mdps/`` (SO-100/SO-101 arm model, Damped Least Squares IK,
    quintic minimum-jerk splines, PID control)
  - ``isaac-sim/`` (TurtleBot3 Lime URDF/SARA kinematics, Singularity + Slurm
    cluster discipline, macOS Rerun / WebRTC / Viser remote viewing)
  - ``imitation_learning/`` & ``reinforcement_learning/`` (``BasePolicy`` action
    chunking, ACT vs Flow-Matching VLA action experts).
"""

from __future__ import annotations

from pathlib import Path

VLA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = VLA_DIR.parent
UPSTREAM_URDF2VLA = REPO_ROOT / "third_party" / "urdf2vla"
UPSTREAM_SRC = UPSTREAM_URDF2VLA / "src"

__all__ = ["VLA_DIR", "REPO_ROOT", "UPSTREAM_URDF2VLA", "UPSTREAM_SRC"]
