"""Puts the lesson folder on sys.path: the lesson scripts import each other by file name (chat, stats, ...)."""

import os
import sys
from pathlib import Path

LESSON = Path(__file__).resolve().parents[1]
REPO = LESSON.parents[1]
sys.path.insert(0, str(LESSON))


def upstream_source() -> str | None:
    """A local copy of OpenRLHF at the pinned commit: the clone in third_party/ or $OPENRLHF_ROOT/src."""
    for p in (REPO / "third_party" / "OpenRLHF",
              Path(os.environ.get("OPENRLHF_ROOT", Path(os.environ.get("IMV_DATA", Path.home() / "imv_data")) / "openrlhf")) / "src"):
        if (p / "openrlhf" / "models" / "loss.py").exists():
            return str(p)
    return None
