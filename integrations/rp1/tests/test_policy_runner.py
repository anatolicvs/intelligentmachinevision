"""Tests on the sim-to-sim runner (ours). The ONNX tests need onnxruntime and the policy files."""

import numpy as np
import pytest

import eval_policy as ev
import rp1_common as rc
from policy_runner import ObservationStack, Rp1Simulation, Timing

LAYOUT = [("a", 2), ("b", 1)]


def frame(k: float) -> np.ndarray:
    return np.array([10 * k + 1, 10 * k + 2, 10 * k + 3], dtype=np.float32)


def test_stack_obs_major_order():
    stack = ObservationStack(LAYOUT, frames=3, order="obs_major")
    first = stack.push(frame(1))
    np.testing.assert_array_equal(first, [11, 12, 11, 12, 11, 12, 13, 13, 13])   # the first frame fills the history
    stack.push(frame(2))
    third = stack.push(frame(3))
    # field a of frames 1, 2, 3 (oldest first), then field b of frames 1, 2, 3
    np.testing.assert_array_equal(third, [11, 12, 21, 22, 31, 32, 13, 23, 33])
    fourth = stack.push(frame(4))
    np.testing.assert_array_equal(fourth, [21, 22, 31, 32, 41, 42, 23, 33, 43])


def test_stack_frame_major_order():
    stack = ObservationStack(LAYOUT, frames=2, order="frame_major")
    stack.push(frame(1))
    np.testing.assert_array_equal(stack.push(frame(2)), [11, 12, 13, 21, 22, 23])


def test_stack_reset_and_errors():
    stack = ObservationStack(LAYOUT, frames=2, order="obs_major")
    stack.push(frame(1))
    stack.reset()
    np.testing.assert_array_equal(stack.push(frame(5)), [51, 52, 51, 52, 53, 53])
    with pytest.raises(ValueError):
        stack.push(np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError):
        ObservationStack(LAYOUT, frames=2, order="newest_first")


@pytest.mark.parametrize("order", ["obs_major", "frame_major"])
def test_layout_table_covers_the_input_one_time(order):
    stack = ObservationStack(LAYOUT, frames=3, order=order)
    rows = stack.layout_table()
    assert rows[0]["start"] == 0 and rows[-1]["stop"] == 3 * 3 - 1
    assert all(rows[i + 1]["start"] == rows[i]["stop"] + 1 for i in range(len(rows) - 1))
    # the table and push() agree: put the block index into each element
    marked = stack.push(np.arange(3, dtype=np.float32))
    for row in rows:
        offset = {"a": 0, "b": 2}[row["field"]]
        np.testing.assert_array_equal(marked[row["start"]:row["stop"] + 1], np.arange(offset, offset + row["size"]))


@pytest.mark.needs_config
def test_deploy_config_sizes(cfg24, cfg28):
    assert (cfg24.joint_num, cfg24.frame_size, cfg24.frame_stack, cfg24.obs_size) == (24, 81, 3, 243)
    assert (cfg28.joint_num, cfg28.frame_size, cfg28.frame_stack, cfg28.obs_size) == (28, 93, 3, 279)
    assert cfg24.stack_order == cfg28.stack_order == "obs_major"
    assert [name for name, _ in cfg24.obs_layout] == ["ang_vel", "gravity_b", "cmd_vel", "dof_pos", "dof_vel", "last_action"]
    assert cfg24.policy_dt == pytest.approx(0.02) and cfg28.policy_dt == pytest.approx(0.02)   # both run at 50 Hz
    assert cfg24.kp.shape == cfg24.kd.shape == cfg24.default_angle.shape == (24,)
    assert cfg24.clip_cmd.shape == (3, 2) and np.all(cfg24.clip_cmd[:, 0] < cfg24.clip_cmd[:, 1])


@pytest.mark.needs_config
def test_episode_commands_are_seeded_and_inside_the_range(cfg24):
    first = ev.episode_commands(cfg24, 20, seed0=1000)
    again = ev.episode_commands(cfg24, 20, seed0=1000)
    other = ev.episode_commands(cfg24, 20, seed0=2000)
    assert len(first) == 20
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    assert not np.array_equal(first[10], other[10])
    np.testing.assert_array_equal(first[0], [0.0, 0.0, 0.0])
    for command in first:
        assert np.all(command >= cfg24.clip_cmd[:, 0]) and np.all(command <= cfg24.clip_cmd[:, 1])


class ConstantPolicy:
    def __init__(self, value: np.ndarray) -> None:
        self.value, self.calls, self.last_obs = value.astype(np.float32), 0, None

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        self.calls += 1
        self.last_obs = obs.copy()
        return self.value


@pytest.mark.needs_model
@pytest.mark.needs_config
def test_action_becomes_a_joint_target(cfg24):
    output = np.linspace(-1.0, 1.0, 24)
    policy = ConstantPolicy(output)
    sim = Rp1Simulation(rc.VARIANTS["24dof"], cfg24, policy)
    sim.reset()
    obs = sim.policy_step()
    np.testing.assert_allclose(sim.target, cfg24.default_angle + cfg24.action_scale * output, rtol=1e-6)
    assert obs.shape == (243,)
    np.testing.assert_allclose(obs[9:18].reshape(3, 3), np.tile([0.0, 0.0, -1.0], (3, 1)), atol=1e-6)   # gravity_b
    np.testing.assert_allclose(obs[27:99], 0.0, atol=1e-6)                                              # dof_pos - default
    sim.policy_step()
    np.testing.assert_allclose(policy.last_obs[-24:], output, rtol=1e-6)                                # newest last_action


@pytest.mark.needs_model
@pytest.mark.needs_config
def test_timing_and_low_pass(cfg24):
    policy = ConstantPolicy(np.ones(24))
    sim = Rp1Simulation(rc.VARIANTS["24dof"], cfg24, policy)
    assert sim.model.opt.timestep == pytest.approx(cfg24.dt)
    sim.reset()
    start = sim.data.time
    sim.step()
    assert sim.data.time - start == pytest.approx(cfg24.dt * cfg24.decimation)
    gap = np.abs(sim.target - sim.filtered_target).max()
    expected = cfg24.action_scale.max() * (1.0 - cfg24.act_alpha) ** cfg24.decimation
    assert gap == pytest.approx(expected, rel=1e-6)
    train = Rp1Simulation(rc.VARIANTS["24dof"], cfg24, policy, Timing.train())
    assert train.model.opt.timestep == pytest.approx(0.005) and train.timing.policy_dt == pytest.approx(0.02)


@pytest.mark.needs_model
@pytest.mark.needs_config
def test_command_is_clipped(cfg24):
    sim = Rp1Simulation(rc.VARIANTS["24dof"], cfg24, ConstantPolicy(np.zeros(24)))
    sim.set_command([5.0, -5.0, 0.1])
    np.testing.assert_allclose(sim.command, [cfg24.clip_cmd[0, 1], cfg24.clip_cmd[1, 0], 0.1])


@pytest.mark.needs_model
@pytest.mark.needs_config
def test_zero_policy_falls(cfg24):
    """A policy that always answers zero is the PD law of the stand test: the robot falls."""
    sim = Rp1Simulation(rc.VARIANTS["24dof"], cfg24, ConstantPolicy(np.zeros(24)))
    row = ev.run_episode(sim, np.zeros(3), seed=1, seconds=4.0)
    assert row["fell"] and row["fall_time_s"] < 4.0


def _shipped(robot: str, config: str):
    pytest.importorskip("onnxruntime")
    cfg = rc.load_deploy_config(robot, config)
    path = rc.policy_path(robot, cfg.model_names[0])
    if not path.is_file():
        pytest.skip(f"policy file missing: {path}")
    from policy_runner import OnnxPolicy
    return cfg, OnnxPolicy(path, cfg.obs_size, cfg.joint_num)


@pytest.mark.needs_model
@pytest.mark.needs_config
@pytest.mark.parametrize("robot,variant", [("rp1_24dof", "24dof"), ("rp1", "28dof")])
def test_shipped_policy_stands_and_walks(robot, variant):
    cfg, policy = _shipped(robot, "default")
    sim = Rp1Simulation(rc.VARIANTS[variant], cfg, policy)
    stand = ev.run_episode(sim, np.zeros(3), seed=7, seconds=5.0)
    assert not stand["fell"]
    assert stand["distance_m"] < 0.10
    walk = ev.run_episode(sim, np.array([0.4, 0.0, 0.0]), seed=8, seconds=8.0)
    assert not walk["fell"]
    assert walk["mean_velocity_error"][0] < 0.10             # forward speed within 0.1 m/s of the command
    assert walk["torque_ratio_max"] < 1.0 and walk["velocity_ratio_max"] < 1.0


@pytest.mark.needs_config
def test_wrong_policy_size_is_rejected():
    cfg, _ = _shipped("rp1_24dof", "default")
    from policy_runner import OnnxPolicy
    with pytest.raises(ValueError):
        OnnxPolicy(rc.policy_path("rp1", "policy.onnx"), cfg.obs_size, cfg.joint_num)
