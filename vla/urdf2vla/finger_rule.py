"""Run upstream urdf2vla with the proposed finger rule (urdf_lab.is_wrist_not_finger), without changing upstream.

As a CLI (same arguments as `urdf2vla`):
    $PY -m vla.urdf2vla.finger_rule inspect_robot --project DIR
As a pytest plugin, to run the upstream test suite with the rule:
    cd $IMV_DATA/urdf2vla/upstream_78a6c1e && PYTHONPATH=$REPO $PY -m pytest -p vla.urdf2vla.finger_rule
"""

from __future__ import annotations

import sys

from urdf2vla.urdf import analysis as A

from vla.urdf2vla.urdf_lab import is_wrist_not_finger

_UPSTREAM = A._is_gripper_joint


def is_gripper_joint_v2(model, j, art_root, mimic_related) -> bool:
    return _UPSTREAM(model, j, art_root, mimic_related) and not is_wrist_not_finger(model, j, mimic_related)


def apply() -> None:
    A._is_gripper_joint = is_gripper_joint_v2


def pytest_configure(config) -> None:  # pytest plugin hook
    apply()


if __name__ == "__main__":
    apply()
    from urdf2vla.cli import main

    sys.exit(main(sys.argv[1:]))
