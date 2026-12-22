"""The rollout client with stub policies: the observation format, the DROID adapter and the guard."""
import os

import numpy as np
import pytest

from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle
from real2sim2real.policy import rollout as R

os.environ.setdefault("MUJOCO_GL", "egl")


class HoldStill:
    """r2s format: return the current state as the target, ten times."""

    def __init__(self):
        self.calls = []

    def infer(self, obs):
        self.calls.append(obs)
        return {"actions": np.repeat(np.asarray(obs["observation/state"], float)[None], 10, axis=0)}


class DroidZero:
    """droid format: zero joint velocity, open gripper."""

    def __init__(self):
        self.calls = []

    def infer(self, obs):
        self.calls.append(obs)
        return {"actions": np.zeros((15, 8))}


@pytest.fixture(scope="module")
def robot_dir(tmp_path_factory):
    b = SceneBundle(tmp_path_factory.mktemp("r2s") / "tabletop").create()
    for p, kw in (("capture.synthetic", {"n_frames": 4, "width": 160, "height": 120}), ("poses.arkit", {}),
                  ("metric.gravity_floor", {}), ("assets.truth", {}), ("physics.truth", {}), ("curate.truth", {}),
                  ("export.mujoco_urdf", {}), ("robot.tidybot", {})):
        dispatch.run(b, p, kw)
    return b.stage_dir("robot")


@pytest.mark.parametrize("mode,client", [("r2s", HoldStill), ("droid", DroidZero)])
def test_still_policy_moves_nothing_and_fails(robot_dir, mode, client):
    env = R.make_env(robot_dir)
    c = client()
    try:
        r = R.episode(env, c, seed=1000, mode=mode, replan=5, max_ticks=20)
    finally:
        env.close()
    assert r["success"] is False and r["ticks"] == 20
    assert r["others_moved_max_m"] < 1e-3
    assert len(c.calls) == 4  # one query every 5 ticks
    obs = c.calls[0]
    if mode == "r2s":
        assert obs["observation/image"].shape == (224, 224, 3) and obs["observation/state"].shape == (11,)
        assert obs["prompt"] == "put the tea tin in the goal area"
    else:
        assert obs["observation/joint_position"].shape == (7,) and obs["observation/gripper_position"].shape == (1,)


def test_wilson_interval():
    lo, hi = R.wilson(0, 8)
    assert lo == 0.0 and 0.32 < hi < 0.33
    lo, hi = R.wilson(50, 100)
    assert abs((lo + hi) / 2 - 0.5) < 1e-9 and 0.40 < lo < 0.41


@pytest.mark.parametrize("mode,client", [("r2s", HoldStill), ("droid", DroidZero)])
def test_g1_still_policy_stands_and_fails(tmp_path_factory, mode, client):
    import os
    from pathlib import Path
    onnx = Path(os.environ.get("IMV_DATA", str(Path.home() / "imv_data"))) / "real2sim2real" / "g1_loco" / "policy.onnx"
    if not onnx.exists():
        pytest.skip("no trained G1 walking policy")
    b = SceneBundle(tmp_path_factory.mktemp("r2s") / "tabletop_g1").create()
    for p, kw in (("capture.synthetic", {"n_frames": 4, "width": 160, "height": 120}), ("poses.arkit", {}),
                  ("metric.gravity_floor", {}), ("assets.truth", {}), ("physics.truth", {}), ("curate.truth", {}),
                  ("export.mujoco_urdf", {}), ("robot.g1", {})):
        dispatch.run(b, p, kw)
    env = R.make_env(b.stage_dir("robot", "robot.g1"))
    c = client()
    try:
        r = R.episode(env, c, seed=1000, mode=mode, replan=5, max_ticks=20)
    finally:
        env.close()
    assert r["success"] is False and r["others_moved_max_m"] < 1e-3
    obs = c.calls[0]
    if mode == "r2s":
        assert obs["observation/state"].shape == (31,)
    else:
        assert obs["observation/joint_position"].shape == (7,)
