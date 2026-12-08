"""User defaults for the experiment launcher.

These four names copy `spinup/user_config.py` of Spinning Up. Edit them here.
DEFAULT_BACKEND copies the backend table of Spinning Up. This repository has
PyTorch only, thus each algorithm maps to "pytorch".
"""

from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]

# Parent folder of all results when you give no --data_dir.
# `logs/` is in .gitignore, thus results stay out of git.
DEFAULT_DATA_DIR = str(RL_DIR / "logs" / "experiments")

# True: always add date and time to the directory names, as with --datestamp.
FORCE_DATESTAMP = False

# True: a parameter without a user shorthand gets one automatically
# (the first three letters of each colon-separated part).
DEFAULT_SHORTHAND = True

# Seconds between the grid printout and the first launch. 0 disables the wait.
WAIT_BEFORE_LAUNCH = 5

# Algorithm name -> implementation. `ppo` means `ppo_pytorch`.
DEFAULT_BACKEND = {"dqn": "pytorch", "ppo": "pytorch"}
