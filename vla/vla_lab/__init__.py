"""Modules of the VLA lessons.

The scripts in ``vla/tutorials`` use ``urdf_bridge``, ``control_expert``, ``sim_env``, ``dataset_pipeline``, ``models``,
``eval_diagnostics`` and ``rerun_logger``. The URDF parser, the GR00T data rules and the failure names come from the
submodule ``third_party/urdf2vla``. The other modules belong to single lessons, see ``vla/README.md``.
"""

from __future__ import annotations

from pathlib import Path

VLA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = VLA_DIR.parent
UPSTREAM_URDF2VLA = REPO_ROOT / "third_party" / "urdf2vla"
UPSTREAM_SRC = UPSTREAM_URDF2VLA / "src"

__all__ = ["VLA_DIR", "REPO_ROOT", "UPSTREAM_URDF2VLA", "UPSTREAM_SRC"]
