"""Checks on the exported Digit V3 file (ours). They need numpy, onnx and onnxruntime only.

The tests read the files that ``export_trained_policy.py`` and ``verify_onnx.py`` wrote.
Set ``EXPLOY_EXPORT_DIR`` to select the directory. pytest skips the tests if the file is absent.
"""

from __future__ import annotations

import json
import os
import pathlib

import numpy as np
import pytest
from onnx_policy import ExployOnnxPolicy

EXPORT_DIR = pathlib.Path(
    os.environ.get(
        "EXPLOY_EXPORT_DIR",
        pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "exploy/exports/digit_v3_flat",
    )
)
ONNX_FILE = EXPORT_DIR / "digit_v3_flat_policy.onnx"

pytestmark = pytest.mark.skipif(not ONNX_FILE.is_file(), reason=f"no export at {ONNX_FILE}")

EXPECTED_INPUTS = {
    "ctx.step_count": (),
    "cmd.se2_velocity.twist": (1, 3),
    "obj.robot.torso.w_Q_b": (1, 4),
    "obj.robot.joints.pos": (1, 26),
    "obj.robot.joints.vel": (1, 26),
    "sensor.imu.robot_imu_lin_vel.lin_vel_b_rt_w_in_b": (1, 3),
    "sensor.imu.robot_imu_ang_vel.ang_vel_b_rt_w_in_b": (1, 3),
    "memory.actions.in": (1, 20),
    "memory.joint_pos.processed_actions.in": (1, 20),
}


@pytest.fixture(scope="module")
def policy() -> ExployOnnxPolicy:
    return ExployOnnxPolicy(ONNX_FILE)


def test_onnx_checker_accepts_the_file():
    import onnx

    model = onnx.load(str(ONNX_FILE))
    onnx.checker.check_model(model)
    assert [node.op_type for node in model.graph.node] == ["Mod", "Equal", "If"]


def test_inputs_are_robot_state_not_observations(policy):
    assert {name: policy.input_shape(name) for name in policy.input_names} == EXPECTED_INPUTS
    assert policy.output_names[:2] == ["actions", "obs"]
    assert policy.session.get_outputs()[1].shape == [1, 84]


def test_metadata_names_the_trained_checkpoint(policy):
    source = json.loads(policy.metadata["model_source"])
    assert source["iteration"] == 11999
    assert source["path"].endswith("model_11999.pt")
    assert len(source["sha256"]) == 64
    assert policy.decimation == 4
    assert float(policy.metadata["update_rate"]) == pytest.approx(200.0)
    joints = json.loads(policy.metadata["output.joint_targets.robot.joint_pos"])
    assert len(joints["names"]) == 26
    assert max(joints["stiffness"]) > 0.0


def test_export_report_proves_trained_weights():
    report = json.loads((EXPORT_DIR / "export_report.json").read_text())
    check = report["weight_check"]
    assert check["max_abs_diff_actor_vs_checkpoint"] == 0.0
    assert check["max_abs_diff_mlp_trained_vs_fresh_init"] > 0.0
    assert check["checkpoint_iteration"] == 11999
    assert report["exploy_evaluate"]["passed"] is True


def test_replay_of_parity_dataset_matches_pytorch(policy):
    dataset_file = EXPORT_DIR / "parity_dataset.npz"
    if not dataset_file.is_file():
        pytest.skip("no parity_dataset.npz; run verify_onnx.py")
    data = np.load(dataset_file)
    names = [key[3:] for key in data.files if key.startswith("in/")]
    samples = data["torch/obs"].shape[0]
    assert samples >= 100
    worst_obs, worst_action = 0.0, 0.0
    for k in range(samples):
        inputs = {name: data[f"in/{name}"][k : k + 1] for name in names}
        policy.reset_memory(inputs)
        out = policy.run(inputs, step_count=0)
        worst_obs = max(worst_obs, float(np.abs(out["obs"][0] - data["torch/obs"][k]).max()))
        worst_action = max(
            worst_action, float(np.abs(out["actions"][0] - data["torch/actions"][k]).max())
        )
    assert worst_obs <= 1.0e-4
    assert worst_action <= 1.0e-4
    assert np.abs(data["torch/actions"]).max() > 1.0


def test_verify_report_passed():
    report_file = EXPORT_DIR / "verify_report.json"
    if not report_file.is_file():
        pytest.skip("no verify_report.json; run verify_onnx.py")
    report = json.loads(report_file.read_text())
    assert report["passed"] is True
    assert report["parity"]["max_abs_diff"]["actions"] <= 1.0e-4
    assert report["rollout"]["max_rel_diff_return_per_seed"] <= 0.02
    assert report["rollout"]["torch_repeat_same_seed_abs_diff"] == 0.0
    assert report["latency"]["full_step"]["p99_ms"] < report["latency"]["control_period_ms"]
