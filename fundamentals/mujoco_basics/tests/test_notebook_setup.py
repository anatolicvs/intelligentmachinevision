"""Checks of the notebook copy itself (ours): it runs in the pixi environment and installs nothing."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
NOTEBOOK = HERE / "tutorial.ipynb"
NB = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
CELLS = ["".join(cell["source"]) for cell in NB["cells"]]
sys.path.insert(0, str(HERE))
import run_tutorial  # noqa: E402

FORBIDDEN = ("pip install", "apt install", "apt-get", "google.colab", "distutils", "egl_vendor.d", "git clone")


def test_no_code_cell_installs_packages_or_needs_colab():
    """The pixi environment gives every package, so no code cell installs, clones or uses Colab."""
    bad = []
    for index, cell in enumerate(NB["cells"]):
        if cell["cell_type"] != "code":
            continue
        for line in CELLS[index].splitlines():
            stripped = line.strip()
            if stripped.startswith(("!", "%")) or any(word in stripped for word in FORBIDDEN):
                bad.append((index, stripped))
    assert bad == []


def test_cell_order_is_the_upstream_order():
    """Only cells 0, 2 and 92 changed. The tests that read cells by index rely on 97 cells, 49 of them code."""
    assert len(NB["cells"]) == 97
    assert sum(cell["cell_type"] == "code" for cell in NB["cells"]) == 49
    assert CELLS[2].startswith("# Setup of this repository.")
    assert CELLS[92].startswith("# Get MuJoCo's standard humanoid model.")


def test_the_runner_pins_this_copy():
    assert hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest() == run_tutorial.NOTEBOOK_SHA256


def test_cell_92_downloads_the_file_that_the_runner_pins():
    assert run_tutorial.HUMANOID_URL in CELLS[92].replace("'\n                '", "")
    assert run_tutorial.HUMANOID_SHA256 in CELLS[92]


def test_the_setup_cell_runs_in_this_environment(tmp_path):
    """Cell 2 runs in a fresh interpreter of the same environment: every import works, nothing installs."""
    env = {k: v for k, v in os.environ.items() if k not in ("MUJOCO_GL", "PYOPENGL_PLATFORM")}
    env["MPLBACKEND"] = "Agg"
    run = subprocess.run([sys.executable, "-c", CELLS[2]], cwd=tmp_path, env=env, capture_output=True, text=True,
                         timeout=300)
    assert run.returncode == 0, run.stderr[-2000:]
    assert "MuJoCo " in run.stdout and "Rendering backend:" in run.stdout
