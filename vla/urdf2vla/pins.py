"""Every version that the urdf2vla lesson pins, in one place. Scripts and tests read these values."""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# momoiorg-repository/urdf2vla. The submodule third_party/urdf2vla stays at SUBMODULE_COMMIT; the lesson runs a
# worktree at UPSTREAM_COMMIT (origin/main on 2026-12-09, 13 commits after the submodule).
UPSTREAM_URL = "https://github.com/momoiorg-repository/urdf2vla"
UPSTREAM_COMMIT = "78a6c1ee459399cab054748b01d70c039dd3b366"
SUBMODULE_COMMIT = "5aff381214fb6ba0682a0ea535d503f8cabf0883"

# The simulation stack that upstream docker/build.sh fixes
ISAAC_SIM_VERSION = "6.2.0"
ARENA_COMMIT = "b9e37c549df8985701c49b24ea454d403496bc9f"  # isaac-sim/IsaacLab-Arena main, 2026-11-04
ISAAC_LAB_COMMIT = "e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4"  # submodule of Arena (Isaac Lab 3.0.0)
GR00T_COMMIT = "23ace64f17aa5015259b8609d371eb61a357c776"  # NVIDIA/Isaac-GR00T "GR00T N1.7 Release"

# Robot descriptions of the examples
FANUC_COMMIT = "fb40c9803a826ba68c7c8e28ba904a25efa7fcd2"  # examples/crx3ia/fetch_urdf.sh
OPENARM_COMMIT = "8cc96e5f103463cb0142ff593e6d9cf08bafced8"  # enactic/openarm_description on 2026-11-12, the day upstream checked OpenArm (HEAD 1717c4f fails test_openarm_urdf_cameras)
SO101_URDF = REPO / "third_party/rua/robots/so101/robot.urdf"  # TheRobotStudio SO-ARM100 a758567, decimated meshes

# Models of the GR00T track (Hugging Face revisions on 2026-12-09)
MODELS = {
    "nvidia/GR00T-N1.7-3B": "373d34e2723d928870157d07dc216a19a624b5bb",
    "nvidia/GR00T-N1.7-DROID": "113eb584e6b4a0c3214483c53bce132cd0ddf5e7",
    "nvidia/Cosmos-Reason2-2B": "9ce19a195e423419c349abfc86fd07178b230561",
    "umegan/urdf2vla-franka-gr00t-n1.7": "86cae367f909ec83bbb14befb61a095e72c124bb",
}

# Dataset of the GR00T track: upstream's 50 scripted Franka demonstrations (LeRobot v2.1 + raw HDF5), the data of the
# upstream checkpoint above. It goes to $URDF2VLA_DATA/datasets/franka_pickplace_<sha[:7]>.
DATASETS = {
    "umegan/urdf2vla-franka-pickplace": "08294abb881907aad49a89507edfbe4b76b3c22d",
}


def upstream_paths(data: Path) -> dict[str, Path]:
    """Paths of the upstream worktree and of the example robots under the data folder."""
    wt = data / f"upstream_{UPSTREAM_COMMIT[:7]}"
    ex = wt / "examples"
    return {
        "worktree": wt,
        "venv_python": data / "venv/bin/python",
        "franka": ex / "franka/franka_description/robots/panda_arm_hand.urdf",
        "dual_franka": ex / "franka/franka_description/robots/dual_panda.urdf",
        "crx3ia": ex / "crx3ia/fanuc_description/crx3ia.urdf",
        "openarm": wt / "external/openarm_description/assets/robot/openarm_v2.0/urdf/example/v2.urdf",
        "so101": SO101_URDF,
    }


def scrub(text: str) -> str:
    """Replace the local folders in a results text by variable names: results files in git carry no site paths."""
    import os

    pairs = [(os.environ.get("URDF2VLA_DATA"), "$URDF2VLA_DATA"), (os.environ.get("IMV_DATA"), "$IMV_DATA"),
             (str(REPO), "$REPO"), (str(Path.home()), "~")]
    for path, name in sorted(((p, n) for p, n in pairs if p), key=lambda x: -len(x[0])):
        text = text.replace(path.rstrip("/"), name)
    return text
