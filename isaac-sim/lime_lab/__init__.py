"""TurtleBot3 Lime lab: control, sensor fusion, mapping and reinforcement learning on one robot model.

Two backends (``sim_backend.py``):
  - ``twin``: a simplified NumPy model of the robot, the room and the sensors, on the CPU
  - ``isaac``: Isaac Sim 6.2 in a Singularity container, on a GPU with RT cores
"""

from . import constants, kinematics

__all__ = ["constants", "kinematics"]
