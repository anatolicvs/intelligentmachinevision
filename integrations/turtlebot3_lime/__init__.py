"""TurtleBot3 Lime in MuJoCo: the ideas of the turtlebot3-lime-isaac-sim tutorials, rebuilt to run here."""

import os
import sys

# A computer without a screen draws the camera images with EGL. The variable must be set before MuJoCo loads.
if sys.platform == "linux" and "DISPLAY" not in os.environ:
    os.environ.setdefault("MUJOCO_GL", "egl")
