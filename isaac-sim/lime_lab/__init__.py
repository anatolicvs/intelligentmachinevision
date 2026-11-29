"""TurtleBot3 Lime x Isaac Sim 6.2 integrated lab for intelligentmachinevision.

Transfers the repository's learned control, sensor fusion, mapping/SLAM, and
reinforcement learning algorithms onto the TurtleBot3 Lime mobile manipulator
with dual backends:
  - ``twin``: fast NumPy/SciPy physics + sensor digital twin (runs on CPU/pixi)
  - ``isaac``: NVIDIA Isaac Sim 6.2 (runs in Singularity on RTX cluster GPUs)
"""

from . import constants, kinematics

__all__ = ["constants", "kinematics"]
