"""Tests of colab/from_urdf_to_gr00t.ipynb. NumPy only: they need neither urdf2vla nor the network.

    pixi run --frozen -e pora python -m pytest -q vla/urdf2vla/tests/test_colab_notebook.py

The notebook states numbers in its text. The tests compare them with the results files and with a second calculation.
"""

from __future__ import annotations

import ast
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from vla.urdf2vla import pins

HERE = Path(__file__).resolve().parents[1]
NOTEBOOK = HERE / "colab" / "from_urdf_to_gr00t.ipynb"
CELLS = json.loads(NOTEBOOK.read_text())["cells"]
CODE = ["".join(c["source"]) for c in CELLS if c["cell_type"] == "code"]
TEXT = "\n".join("".join(c["source"]) for c in CELLS if c["cell_type"] == "markdown")


def cell(marker: str) -> str:
    return next(source for source in CODE if marker in source)


def printed() -> str:
    return "\n".join("".join(o["text"]) for c in CELLS for o in c.get("outputs", []) if o["output_type"] == "stream")


def test_opens_in_colab_and_uses_the_pinned_upstream():
    path = NOTEBOOK.relative_to(pins.REPO).as_posix()
    assert f"https://colab.research.google.com/github/anatolicvs/intelligentmachinevision/blob/main/{path}" in TEXT
    assert pins.UPSTREAM_COMMIT in CODE[0]
    assert pins.DATASETS["umegan/urdf2vla-franka-pickplace"] in cell("snapshot_download")


def test_each_cell_is_python_and_ran_without_an_error():
    for source in CODE:
        ast.parse(source)
    outputs = [o for c in CELLS for o in c.get("outputs", [])]
    assert outputs and not any(o["output_type"] == "error" for o in outputs)
    assert sum("image/png" in o.get("data", {}) for o in outputs) == 4


def test_no_path_or_token_of_a_machine():
    assert not re.search(r"/data/|/home/|/gpfs/|/dev/shm|hf_[A-Za-z0-9]{20,}|\u2014", NOTEBOOK.read_text())


def test_training_table_is_the_results_files():
    for name in ("franka_b256", "franka_probe2", "franka_fit"):
        run = json.loads((HERE / "results" / f"train_{name}.json").read_text())
        plan = run["train_args"]
        row = next(line for line in printed().splitlines() if line.split()[:1] == [f"{plan['global_batch']:,}"])
        assert row.split()[1:5] == [f"{plan['steps']:,}", f"{run['trainer_final']['train_runtime'] / 60:.0f}",
                                    f"{run['loss_first']['loss']:.2f}", f"{run['loss_last']['loss']:.3f}"]
        assert "40 of 40 answers" in row
        assert plan["samples"] == 1_280_000


def test_reach_map_agrees_with_a_brute_force_search():
    """Pan and wrist roll stay at 0, so the arm moves in a plane and the pitch of the hand is a sum of three angles.

    For 160 x 160 shoulder and elbow angles, the wrist turns the hand down as far as its limits allow.
    """
    urdf = pins.SO101_URDF
    if not urdf.exists():
        pytest.skip("no SO-101 URDF: see section 4 of the README")
    space = {"np": np, "math": math, "ET": ET, "ROBOT": urdf,
             "arm": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]}
    for marker in ("def read_joints", "def pose(", "def reach("):
        exec(cell(marker), space)
    hand, down, low, high = space["hand_and_jacobian"], space["DOWN"], space["low"], space["high"]

    def pitch(*angles):
        d = hand(np.array([0.0, *angles, 0.0]))[1]
        return math.atan2(d[2], d[0])

    zero = pitch(0, 0, 0)
    sign = [round((pitch(*step) - zero) / 0.1) for step in 0.1 * np.eye(3)]
    assert set(map(abs, sign)) == {1}
    poses = []
    for shoulder in np.linspace(low[1], high[1], 160):
        for elbow in np.linspace(low[2], high[2], 160):
            turn = math.remainder(-math.pi / 2 - zero - sign[0] * shoulder - sign[1] * elbow, 2 * math.pi)
            wrist = min(max(sign[2] * turn, low[3]), high[3])
            if abs(sign[2] * turn - wrist) < math.radians(3):
                p, d, _ = hand(np.array([0.0, shoulder, elbow, wrist, 0.0]))
                assert d @ down > math.cos(math.radians(3.01))
                poses.append((p[0], p[2]))
    poses = np.array(poses)
    near = {k for k in space["found"] if np.hypot(*(poses - k).T).min() < 0.003}
    blue = {k for k, q in space["found"].items() if q is not None}
    assert near < blue and (len(near), len(blue)) == (50, 51)
    assert "within 3 mm of 50 of the 51 blue dots, and of no gray dot" in TEXT
    assert f"{len(blue)} of {len(space['found'])} points" in printed()


def test_a_chunk_of_40_steps_needs_the_repeated_frames():
    space = {"np": np, "raw": [], "HORIZON": {}}
    source = "import numpy as np\n" + cell("def release_step").split("after = [")[0].split("raw = [")[0]
    source += "\ndef release_step" + cell("def release_step").split("def release_step", 1)[1].split("after = [")[0]
    exec(source, space)
    exec(cell("def can_learn_release").split("print(")[0], space)
    gripper = np.r_[np.ones(79), np.zeros(105), np.ones(12)]  # the shape of the first demonstration
    actions = np.c_[np.zeros((len(gripper), 7)), gripper]
    learn = space["can_learn_release"]
    assert (len(actions) - 1 - space["release_step"](actions)) == 11
    assert [learn(actions, h, r) for h in (16, 40) for r in (False, True)] == [True, True, False, True]
