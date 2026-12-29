"""AI4Animation lesson: three ideas of character animation, carried to a walking robot.

The ideas: the phase of a periodic motion (DeepPhase, SIGGRAPH 2022), a motion model that keeps two valid futures apart
(codebook matching, SIGGRAPH 2024), and the run-time loop of a kinematic controller. The lesson then gives the generated
motion to a simulated robot and measures what a kinematic model cannot see.

Upstream: third_party/ai4animationpy (CC BY-NC 4.0). This package holds no upstream file and no adapted upstream function.
The code follows the equations of the papers. upstream_check.py imports the upstream package at run time and copies nothing.
The robot model is the Unitree Go1 of third_party/mujoco_menagerie (BSD-3-Clause). It is loaded from the submodule.
"""
