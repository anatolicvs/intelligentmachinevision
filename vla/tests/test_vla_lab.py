"""Integration tests for ``vla/vla_lab`` (compatible with both ``mujoco_playground/.venv`` and default ``pixi``)."""

from __future__ import annotations

import importlib.util
import pickle
import socket
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

VLA_DIR = Path(__file__).resolve().parents[1]
if str(VLA_DIR) not in sys.path:
    sys.path.insert(0, str(VLA_DIR))

from vla_lab.control_expert import (
    JointPIDController,
    ScriptedPickPlaceExpert,
    TargetIntegrator,
    TeleopSpec,
    damped_least_squares_ik,
    generate_quintic_waypoints,
    quintic_time_scaling,
)
from vla_lab.dataset_pipeline import (
    DROID_ACTION_HORIZON,
    DemoEpisode,
    VLAChunkDataset,
    check_camera_frames_updated,
    check_first_frame_fresh,
    convert_to_lerobot_groot,
    load_demos,
    save_demos_hdf5,
)
from vla_lab.eval_diagnostics import (
    VLAPolicyAdapter,
    ZMQPolicyClient,
    ZMQPolicyServer,
    _pack,
    _unpack,
    check_absolute_sanity,
    failure_reason,
    run_offline_release_check,
)
from vla_lab.models import ActionChunkingVLA, ActionStats, FlowMatchingVLA, TemporalEnsembleBuffer, select_device
from vla_lab.sim_env import VLATabletopEnv, run_physics_gates
from vla_lab.urdf_bridge import (
    DUAL_FRANKA_URDF,
    FRANKA_READY_POSE,
    FRANKA_URDF,
    LIME_URDF,
    SO100_MJCF,
    URDFKinematicChain,
    inspect_so100_mjcf,
    inspect_urdf_robot,
    plan_workspace_and_cameras,
)


def test_urdf_anatomy_across_project_robots():
    franka = inspect_urdf_robot(FRANKA_URDF, "franka")
    assert len(franka.arm_joints) == 7
    assert len(franka.gripper_joints) == 2
    assert "panda_finger_joint2" in franka.mimic_joints

    dual = inspect_urdf_robot(DUAL_FRANKA_URDF, "dual_franka")
    assert len(dual.arm_joints) == 14
    assert len(dual.gripper_joints) == 4

    lime = inspect_urdf_robot(LIME_URDF, "turtlebot3_lime")
    assert len(lime.arm_joints) == 6
    assert len(lime.other_joints) >= 2  # wheel_left_joint, wheel_right_joint
    assert len(lime.urdf_cameras) >= 1  # RealSense D435 optical frame

    so100 = inspect_so100_mjcf(SO100_MJCF)
    assert len(so100.arm_joints) == 5
    assert len(so100.gripper_joints) == 1


def test_reach_checker_shifts_table_for_long_gripper():
    chain = URDFKinematicChain(FRANKA_URDF)
    q_ready = np.array([FRANKA_READY_POSE[j] for j in chain.arm_joints], dtype=np.float64)
    p_std = plan_workspace_and_cameras(chain, q_ready, extra_gripper_length_m=0.0)
    p_long = plan_workspace_and_cameras(chain, q_ready, extra_gripper_length_m=0.35)
    assert p_std.reachable_points == p_std.total_checked_points
    assert p_long.shifted_inward_m >= 0.04
    assert len(p_std.cameras) == 3


def test_quintic_spline_pid_and_dls_ik():
    s = np.array([0.0, 0.5, 1.0])
    np.testing.assert_allclose(quintic_time_scaling(s), [0.0, 0.5, 1.0], atol=1e-9)
    wp = generate_quintic_waypoints(np.zeros(3), np.ones(3), 11)
    assert wp.shape == (11, 3)
    np.testing.assert_allclose(wp[0], 0.0)
    np.testing.assert_allclose(wp[-1], 1.0)

    pid = JointPIDController(2, kp=100.0, ki=10.0, kd=5.0, effort_limits=np.array([50.0, 50.0]))
    tau = pid.compute(np.array([0.5, -0.2]), np.zeros(2), dt=0.01)
    assert tau[0] > 0.0 and tau[1] < 0.0 and np.all(np.abs(tau) <= 50.0)

    chain = URDFKinematicChain(FRANKA_URDF)
    q_ready = np.array([FRANKA_READY_POSE[j] for j in chain.arm_joints], dtype=np.float64)
    target = np.array([0.48, 0.10, 0.20])
    q_sol, pos_err, ang_err, ok = damped_least_squares_ik(
        chain.fk_pos_approach, q_ready, target, lower=chain.lower, upper=chain.upper
    )
    assert ok and pos_err < 0.003 and ang_err < np.deg2rad(3.0)
    assert np.all(q_sol >= chain.lower - 1e-6) and np.all(q_sol <= chain.upper + 1e-6)


def test_physics_gates_solver_iteration_sensitivity():
    bad = run_physics_gates(solver_iters=8)
    good = run_physics_gates(solver_iters=32)
    assert not bad["grasp_hold"]["ok"]
    assert not bad["grasp_opening"]["ok"]
    assert all(v["ok"] for v in good.values())


def test_scripted_demo_hdf5_lerobot_and_hold_tail(tmp_path: Path):
    env = VLATabletopEnv(image_size=32, solver_position_iterations=32, seed=0)
    expert = ScriptedPickPlaceExpert(TeleopSpec())
    obs = env.reset(object_key="apple", object_xy=(0.48, 0.12))
    init = env.get_initial_state()
    expert.reset(obs.tcp_pos, env.object_spec.size[2])
    bin_rim = env.table_top_z + float(env.bin_size[2])

    states, actions, tcps, quats, objs = [], [], [], [], []
    imgs = {c: [] for c in obs.images}
    held = 0
    succeeded = False
    for _ in range(180):
        states.append(obs.state.copy())
        tcps.append(obs.tcp_pos.copy())
        quats.append(obs.tcp_quat_xyzw.copy())
        objs.append(obs.object_pos.copy())
        for c, im in obs.images.items():
            imgs[c].append(im.copy())
        goal, g_cmd, done = expert.step(obs.tcp_pos, obs.object_pos, env.bin_pos, bin_rim)
        act = np.append(env.solve_ik_target(goal), g_cmd).astype(np.float32)
        actions.append(act)
        obs = env.step(act, render=True)
        held = held + 1 if env.task_success() else 0
        if held >= expert.spec.success_hold_steps:
            succeeded = True
            break
        if done:
            break

    assert succeeded, "ScriptedPickPlaceExpert should complete apple pick-and-place"
    ep = DemoEpisode(
        states=np.stack(states),
        actions=np.stack(actions),
        tcp_pos=np.stack(tcps),
        tcp_quat_xyzw=np.stack(quats),
        object_pos=np.stack(objs),
        images={c: np.stack(seq) for c, seq in imgs.items()},
        object_key="apple",
        instruction="put the apple in the bin",
        initial_state=init,
    )
    assert check_camera_frames_updated(ep.images, ep.states)["ok"]
    assert check_first_frame_fresh(ep.images)["ok"]

    saved = save_demos_hdf5([ep], tmp_path / "demos.hdf5")
    loaded, meta = load_demos(saved)
    assert len(loaded) == 1 and meta["urdf2vla_format"] == 2

    res_unpad = convert_to_lerobot_groot(
        loaded, meta, tmp_path / "droid_unpad", layout="droid", action_horizon=DROID_ACTION_HORIZON, pad_tail=False
    )
    res_pad = convert_to_lerobot_groot(
        loaded, meta, tmp_path / "droid_pad", layout="droid", action_horizon=DROID_ACTION_HORIZON, pad_tail=True
    )
    assert not res_unpad["gripper_timing"]["ok"]
    assert res_pad["gripper_timing"]["ok"]
    assert (tmp_path / "droid_pad" / "meta" / "modality.json").exists()


def test_models_relative_codec_and_temporal_ensemble():
    device, _ = select_device("auto")
    assert device.type in ("cuda", "cpu")

    stats = ActionStats(
        state_mean=np.zeros(8, dtype=np.float32),
        state_std=np.ones(8, dtype=np.float32),
        action_mean=np.zeros(8, dtype=np.float32),
        action_std=np.ones(8, dtype=np.float32),
        n_arm=7,
        relative_arm=True,
    )
    s = np.array([0.1, -0.5, 0.2, -1.8, 0.0, 1.2, 0.7, 1.0], dtype=np.float32)
    a = np.tile(s + np.array([0.02] * 7 + [-1.0], dtype=np.float32), (16, 1))
    enc = stats.encode_action_chunk(s, a)
    dec = stats.decode_action_chunk(s, enc)
    np.testing.assert_allclose(dec, a, atol=1e-5)

    imgs = torch.rand(2, 3, 3, 32, 32, device=device)
    st = torch.randn(2, 8, device=device)
    tid = torch.tensor([0, 1], device=device)
    ch = torch.randn(2, 16, 8, device=device)

    for model in (
        ActionChunkingVLA(state_dim=8, action_dim=8, chunk_size=16, vocab_size=4).to(device),
        FlowMatchingVLA(state_dim=8, action_dim=8, chunk_size=16, vocab_size=4, denoise_steps=4).to(device),
    ):
        loss = model.compute_loss(imgs, st, tid, ch)
        assert torch.isfinite(loss)
        out = model.sample_actions(imgs, st, tid)
        assert out.shape == (2, 16, 8)

    buf = TemporalEnsembleBuffer(chunk_size=4, action_dim=2, decay_m=0.1)
    buf.push_chunk(np.ones((4, 2)))
    a0 = buf.pop_action()
    np.testing.assert_allclose(a0, [1.0, 1.0])
    buf.push_chunk(np.full((4, 2), 3.0))
    a1 = buf.pop_action()
    assert 1.0 < a1[0] < 3.0


class _RunsCode:
    """An object whose pickle creates a file when it loads."""

    def __init__(self, path: Path):
        self.path = str(path)

    def __reduce__(self):
        return open, (self.path, "w")


def test_a_message_cannot_run_code(tmp_path):
    marker = tmp_path / "code_ran"
    payload = pickle.dumps(_RunsCode(marker))
    srv = ZMQPolicyServer(lambda obs: {}, host="127.0.0.1", port=0)
    srv.start()
    try:
        for first_byte in (b"P", b"M", b""):
            assert "error" in _unpack(srv._handle(first_byte + payload))  # the server
            with pytest.raises(ValueError):  # the client reads its reply with the same function
                _unpack(first_byte + payload)
    finally:
        srv.close()
    assert not marker.exists()


def test_a_message_keeps_the_type_shape_and_values_of_each_array():
    rng = np.random.default_rng(0)
    images = {"wrist_cam": rng.integers(0, 256, (64, 64, 3), dtype=np.uint8), "left_cam": np.zeros((2, 0, 3), np.uint8)}
    state = np.array([0.1, -np.inf, np.nan, 1e-45], dtype=np.float32)
    back = _unpack(_pack({"images": images, "state": state, "instruction": "pick up the Würfel"}))
    assert back["instruction"] == "pick up the Würfel"
    for sent, got in [(images["wrist_cam"], back["images"]["wrist_cam"]), (images["left_cam"], back["images"]["left_cam"]),
                      (state, back["state"])]:
        assert got.dtype == sent.dtype and got.shape == sent.shape and got.tobytes() == sent.tobytes()


@pytest.mark.skipif(importlib.util.find_spec("zmq") is not None, reason="ZeroMQ passes on whole messages only")
def test_a_client_that_disconnects_early_does_not_stop_the_server():
    srv = ZMQPolicyServer(lambda obs: {}, host="127.0.0.1", port=0)
    srv.start()
    try:
        with socket.create_connection(("127.0.0.1", srv.port)) as conn:
            conn.sendall(struct.pack("!I", 100) + b"only a part")
        cli = ZMQPolicyClient(host="127.0.0.1", port=srv.port, timeout_ms=3000)
        assert cli.ping()
        cli.close()
    finally:
        srv.close()


def test_zmq_server_absolute_guard_and_failure_taxonomy():
    def dummy_predict(obs: dict) -> dict:
        return {"action_chunk": np.ones((16, 8), dtype=np.float32)}

    srv = ZMQPolicyServer(dummy_predict, host="127.0.0.1", port=0)
    srv.start()
    cli = ZMQPolicyClient(host="127.0.0.1", port=srv.port)
    try:
        assert cli.ping()
        resp = cli.get_action({"state": np.zeros(8, dtype=np.float32)})
        assert resp["action_chunk"].shape == (16, 8)
    finally:
        cli.close()
        srv.close()

    with pytest.raises(RuntimeError):
        check_absolute_sanity(np.zeros(8, dtype=np.float32), np.array([0.0, -0.78, 0.0, -2.3, 0.0, 1.5, 0.7, 1.0]), n_arm=7)

    assert failure_reason("success", True, True, 0.1) is None
    assert failure_reason("timeout", False, True, 0.0) == "never_closed"
    assert failure_reason("timeout", True, True, 0.01) == "missed_grasp"
    assert failure_reason("timeout", True, False, 0.15) == "never_released"
    assert failure_reason("timeout", True, True, 0.15) == "released_off_target"
