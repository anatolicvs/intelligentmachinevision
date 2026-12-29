"""Tests of the AI4Animation lesson. Each test compares our code with a computation that does not use it.

    pixi run --frozen -e pora python -m pytest integrations/ai4animation/tests -q

Kinds of reference:
  - the robot model of MuJoCo Menagerie (constants, forward kinematics, contact),
  - a second derivation (a plain loop for the Fourier sums, a closed form for a sinusoid, a count of samples),
  - the committed results files (each table of the README must be the output of report.py).
The tests that need a submodule or PyTorch skip when it is missing. No test imports the upstream framework.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from integrations.ai4animation import experiments, gaits, generator, phase, report, robot, track

HERE = Path(__file__).resolve().parents[1]
needs_robot = pytest.mark.skipif(not robot.available(), reason="submodule third_party/mujoco_menagerie is not checked out")


@pytest.fixture(scope="module")
def model():
    return robot.load_model()


# ------------------------------------------------------------------------------------------- robot


@needs_robot
def test_constants_are_the_values_of_the_model(model):
    for i, name in enumerate(robot.JOINTS):
        joint = model.joint(name)
        assert joint.range[0] == pytest.approx(robot.JOINT_MIN[i], abs=1e-3)
        assert joint.range[1] == pytest.approx(robot.JOINT_MAX[i], abs=1e-3)
    for i, name in enumerate(robot.ACTUATORS):
        actuator = model.actuator(name)
        assert actuator.gainprm[0] == pytest.approx(robot.KP)
        assert actuator.forcerange[1] == pytest.approx(robot.TORQUE_LIMIT[i], abs=1e-3)
    home = model.key("home")
    adr = [model.joint(n).qposadr[0] for n in robot.JOINTS]
    assert np.allclose(home.qpos[adr], robot.HOME)
    assert home.qpos[2] == pytest.approx(robot.HOME_HEIGHT)
    for leg, offset in zip(robot.LEGS, robot.HIP_OFFSETS):
        assert np.allclose(model.body(f"{leg}_hip").pos, offset, atol=1e-6)
        assert abs(model.body(f"{leg}_thigh").pos[1]) == pytest.approx(robot.ABDUCTION_OFFSET)
        assert -model.body(f"{leg}_calf").pos[2] == pytest.approx(robot.THIGH_LENGTH)
        assert -model.site(leg).pos[2] == pytest.approx(robot.CALF_LENGTH)


@needs_robot
def test_forward_kinematics_equals_mujoco(model):
    import mujoco

    data = mujoco.MjData(model)
    adr = [model.joint(n).qposadr[0] for n in robot.JOINTS]
    sites = [model.site(leg).id for leg in robot.LEGS]
    rng = np.random.default_rng(1)
    for q in rng.uniform(robot.JOINT_MIN, robot.JOINT_MAX, size=(50, 12)):
        data.qpos[:] = 0.0
        data.qpos[3] = 1.0
        data.qpos[adr] = q
        mujoco.mj_kinematics(model, data)
        assert np.abs(data.site_xpos[sites] - robot.feet_in_trunk(q)).max() < 1e-9


def test_inverse_kinematics_returns_the_foot():
    rng = np.random.default_rng(2)
    q = rng.uniform(robot.JOINT_MIN, robot.JOINT_MAX, size=(100, 12)).reshape(100, 4, 3)
    feet = robot.leg_fk(q)
    assert np.abs(robot.leg_fk(robot.leg_ik(feet)) - feet).max() < 1e-9


# ------------------------------------------------------------------------------------------- phase


def test_fourier_parameters_of_a_sinusoid_are_exact():
    n, dt = 60, 1.0 / 60.0  # 1 s, so 3 Hz is a whole number of cycles
    t = phase.window_times(n, dt)
    amplitude, frequency, offset, shift = 0.7, 3.0, 0.25, 0.3
    curve = phase.sinusoid(t, amplitude, frequency, offset, shift)
    a, f, b = phase.fft_parameters(curve, dt)
    assert a == pytest.approx(amplitude, abs=1e-9)
    assert f == pytest.approx(frequency, abs=1e-9)
    assert b == pytest.approx(offset, abs=1e-9)
    assert phase.circular_error(phase.peak_phase(curve, dt), shift) < 1e-9
    assert np.allclose(phase.sinusoid(t, a, f, b, phase.peak_phase(curve, dt)), curve, atol=1e-9)


def test_fourier_parameters_equal_a_plain_loop():
    rng = np.random.default_rng(3)
    n, dt = 41, 0.02
    curve = rng.normal(size=n)
    k = n // 2
    c = [sum(curve[i] * np.exp(-2j * np.pi * j * i / n) for i in range(n)) for j in range(k + 1)]
    power = [2.0 / n * abs(c[j]) ** 2 for j in range(1, k + 1)]  # equation 2
    freqs = [j / (n * dt) for j in range(1, k + 1)]
    amplitude = np.sqrt(2.0 / n * sum(power))  # equation 3
    frequency = sum(f * p for f, p in zip(freqs, power)) / sum(power)
    a, f, b = phase.fft_parameters(curve, dt)
    assert a == pytest.approx(amplitude)
    assert f == pytest.approx(frequency)
    assert b == pytest.approx(curve.mean())


def test_phase_advance_is_a_rotation_of_the_manifold_point():
    amplitude, shift, frequency, dt = 0.8, 0.15, 2.5, 0.1
    moved = phase.advance(phase.manifold(amplitude, shift), frequency, dt)
    assert np.allclose(moved, phase.manifold(amplitude, shift - frequency * dt))
    assert np.linalg.norm(moved) == pytest.approx(amplitude)


# ------------------------------------------------------------------------------------------- gait data


def test_trot_lifts_diagonal_pairs_and_keeps_the_duty_factor():
    c = gaits.clip("trot", (0.5, 0.0, 0.0), 4.0)
    contact = c["contact"]
    assert np.array_equal(contact[:, 0], contact[:, 3]) and np.array_equal(contact[:, 1], contact[:, 2])
    assert contact.mean() == pytest.approx(gaits.GAITS["trot"].duty, abs=0.02)
    assert np.all(np.diff(c["psi"]) * c["fps"] == pytest.approx(c["freq"][0]))
    assert c["q"].shape == (240, 12)
    assert np.all(c["q"] >= robot.JOINT_MIN - 1e-9) and np.all(c["q"] <= robot.JOINT_MAX + 1e-9)


def test_stance_feet_of_the_script_do_not_slide_in_playback():
    c = gaits.clip("trot", (0.5, 0.0, 0.0), 4.0)
    _, feet = track.playback(c["q"], c["root_velocity"], c["fps"])
    assert track.foot_skate(feet, c["contact"], c["fps"]) < 0.02
    lift = robot.feet_in_trunk(c["q"])[..., 2]
    assert lift.max() - lift.min() == pytest.approx(gaits.SWING_HEIGHT, abs=2e-3)


def test_the_two_starts_from_standing_lift_different_pairs():
    first = {}
    for start in (0.0, 0.5):
        c = gaits.clip("trot", (0.5, 0.0, 0.0), 1.0, start_phase=start, from_stand=0.2)
        a, b = experiments.pair_lift(c["q"][12:12 + 16 * 2:2].reshape(1, 16, 12))
        first[start] = "a" if a[0] > b[0] else "b"
        assert np.allclose(c["q"][0], c["q"][11], atol=1e-9)  # the robot stands before the command
    assert first[0.0] != first[0.5]


def test_training_pairs_start_with_the_current_pose():
    clips = gaits.dataset(seed=0, clips_per_gait=2, starts=2, duration=2.0)
    x, y, info = generator.samples(clips)
    assert x.shape[1] == generator.X_DIM == 27 and y.shape[1] == generator.Y_DIM == 192
    assert np.allclose(x[:, :12], y[:, :12])
    ci, fi = info[5]
    assert np.allclose(y[5].reshape(16, 12)[-1], clips[ci]["q"][fi + 15 * generator.STRIDE], atol=1e-6)
    assert 15 * generator.STRIDE / gaits.FPS == pytest.approx(gaits.SEQUENCE_WINDOW)


# ------------------------------------------------------------------------------------------- run-time loop


class TwoAnswers:
    """A stand-in model: candidate i holds the constant pose base + i * 0.1."""

    def __init__(self, base):
        self.base = np.asarray(base, dtype=np.float32)
        self.seen = []

    def sample(self, x, k=1, generator=None):
        import torch

        self.seen.append(x.numpy().copy())
        poses = np.stack([np.tile(self.base + 0.1 * i, (16, 1)).ravel() for i in range(k)])
        return torch.tensor(poses[None])


def test_rollout_keeps_the_candidate_nearest_to_the_current_pose():
    pytest.importorskip("torch")
    start = robot.leg_ik(gaits.rest_feet()).reshape(12)
    stub = TwoAnswers(start - 0.2)  # candidate 2 equals the current pose
    out = generator.rollout(stub, np.zeros((30, 3)), q0=start, k=5)
    assert out.q.shape == (30, 12)
    assert np.allclose(out.q, start, atol=1e-6)
    assert len(stub.seen) == 30 // generator.PREDICT_EVERY and len(out.spread) == len(stub.seen)
    assert stub.seen[1].shape == (1, 27) and np.allclose(stub.seen[1][0, :12], start, atol=1e-6)


class Switch(TwoAnswers):
    """A stand-in model: the first prediction holds the pose `base`, each later prediction holds base + 0.3."""

    def sample(self, x, k=1, generator=None):
        out = super().sample(x, 1, generator)
        return out if len(self.seen) == 1 else out + 0.3


def test_rollout_blends_from_the_old_sequence_into_the_new_one():
    pytest.importorskip("torch")
    start = robot.leg_ik(gaits.rest_feet()).reshape(12)
    out = generator.rollout(Switch(start), np.zeros((30, 3)), q0=start, k=1)
    step = np.abs(np.diff(out.q[:, 0]))
    assert np.allclose(out.q[: generator.PREDICT_EVERY + 1], start, atol=1e-6)  # the first sequence holds the start pose
    assert step.max() == pytest.approx(0.3 / generator.PREDICT_EVERY, abs=1e-6)  # the change takes one prediction interval
    assert np.allclose(out.q[-1], start + 0.3, atol=1e-5)


def test_implied_speed_of_the_script_is_the_command():
    c = gaits.clip("trot", (0.5, 0.0, 0.0), 6.0)
    assert experiments.describe(c["q"])["implied_speed_mps"] == pytest.approx(0.5, abs=0.06)
    assert experiments.describe(c["q"])["step_frequency_hz"] == pytest.approx(c["freq"][0], abs=0.2)


# ------------------------------------------------------------------------------------------- networks


def test_gumbel_codes_are_one_hot_and_follow_the_probabilities():
    torch = pytest.importorskip("torch")
    from integrations.ai4animation import models

    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]]).expand(20000, 4).reshape(20000, 1, 4).clone().requires_grad_(True)
    codes = models.gumbel_codes(logits, torch.Generator().manual_seed(0))
    assert torch.all(codes.sum(-1).detach().round() == 1.0) and set(codes.detach().unique().round().tolist()) == {0.0, 1.0}
    share = codes.detach().mean(0)[0].numpy()
    assert np.abs(share - torch.softmax(torch.tensor([2.0, 1.0, 0.0, -1.0]), 0).numpy()).max() < 0.015
    (codes * torch.arange(4.0)).sum().backward()  # straight-through: the gradient reaches the logits
    assert float(logits.grad.abs().sum()) > 0.0


def test_codebook_loss_is_equations_2_and_3():
    torch = pytest.importorskip("torch")
    from integrations.ai4animation import models

    torch.manual_seed(0)
    net = models.CodebookMatching(3, 5, channels=4, classes=6, hidden=16)
    x, y = torch.randn(7, 3), torch.randn(7, 5)
    terms = net.loss(x, y, torch.Generator().manual_seed(1))
    zx = torch.softmax(net.estimator(x).reshape(7, 4, 6), -1)
    zy = torch.softmax(net.encoder(y).reshape(7, 4, 6), -1)
    assert float(terms["matching"]) == pytest.approx(float(((zx - zy) ** 2).mean()), rel=1e-6)
    code = models.gumbel_codes(net.encoder(y).reshape(7, 4, 6), torch.Generator().manual_seed(1))
    assert float(terms["reconstruction"]) == pytest.approx(float(((net.decoder(code.flatten(-2)) - y) ** 2).mean()), rel=1e-6)
    assert net.sample(x, k=9).shape == (7, 9, 5)
    assert torch.allclose(net.probabilities(x).sum(-1), torch.ones(7, 4))


def test_a_plain_network_averages_two_answers_and_codebook_matching_does_not():
    torch = pytest.importorskip("torch")
    from integrations.ai4animation import models

    x, y = experiments.two_branch_data(2048, seed=0)
    xv, _ = experiments.two_branch_data(256, seed=1)
    xt, yt, xvt = torch.tensor(x), torch.tensor(y), torch.tensor(xv)
    scores = {}
    torch.manual_seed(0)
    for name, net in (("plain", models.Regressor(1, 16, 128)), ("codebook", models.CodebookMatching(1, 16, 32, 2, 128))):
        net.fit_scalers(xt, yt)
        models.fit(net, (xt, yt), 2000, seed=0)
        scores[name] = experiments.branch_error(xv, net.sample(xvt, 1, torch.Generator().manual_seed(1))[:, 0].numpy())
    assert scores["plain"]["size_ratio"] < 0.25  # the mean of +y and -y is near zero
    assert scores["codebook"]["size_ratio"] > 0.75
    assert scores["codebook"]["error_to_nearest_answer"] < 0.5 * scores["plain"]["error_to_nearest_answer"]
    assert 0.2 < scores["codebook"]["share_plus"] < 0.8  # both answers appear


def test_periodic_autoencoder_takes_its_parameters_from_the_fourier_transform():
    torch = pytest.importorskip("torch")
    from integrations.ai4animation import models

    torch.manual_seed(0)
    pae = models.PeriodicAutoencoder(curves=5, channels=3, samples=31, window=1.0).eval()
    x = torch.randn(4, 5, 31)
    with torch.no_grad():
        a, f, b, s = pae.parameters_of(x)
        latent = pae.encode(x).numpy()
        rebuilt, _ = pae(x)
    a2, f2, b2 = phase.fft_parameters(latent, 1.0 / 30.0)
    assert np.allclose(a.numpy(), a2, atol=1e-5) and np.allclose(f.numpy(), f2, atol=1e-4) and np.allclose(b.numpy(), b2, atol=1e-5)
    assert rebuilt.shape == x.shape and float(s.abs().max()) <= 0.5
    assert float(pae.times[0]) == pytest.approx(-0.5) and float(pae.times[-1]) == pytest.approx(0.5)


# ------------------------------------------------------------------------------------------- tracking


@needs_robot
def test_robot_stands_and_follows_a_trot_and_the_model_is_restored(model):
    stand = np.tile(robot.leg_ik(gaits.rest_feet()).reshape(12), (120, 1))
    log = track.track(stand, gaits.FPS, model=model)
    assert log.fell_at is None and log.contact.all()
    assert np.abs(log.trunk[-1, :2]).max() < 0.01 and log.tilt.max() < 0.05
    mass, friction, force = model.body_mass.copy(), model.geom_friction.copy(), model.actuator_forcerange.copy()
    c = gaits.clip("trot", (0.5, 0.0, 0.0), 6.0)
    m = track.metrics(track.track(c["q"], c["fps"], model=model, payload=2.0, friction=0.6, torque_scale=0.8), (0.5, 0.0, 0.0))
    assert not m["fell"] and 0.3 < m["speed_ratio"] < 1.1
    assert np.array_equal(mass, model.body_mass) and np.array_equal(friction, model.geom_friction)
    assert np.array_equal(force, model.actuator_forcerange)


@needs_robot
def test_a_floor_without_friction_stops_the_robot_and_not_the_animation(model):
    c = gaits.clip("trot", (0.5, 0.0, 0.0), 4.0)
    m = track.metrics(track.track(c["q"], c["fps"], model=model, friction=0.01), (0.5, 0.0, 0.0))
    root, _ = track.playback(c["q"], c["root_velocity"], c["fps"])
    assert root[-1, 0] == pytest.approx(0.5 * 4.0, abs=0.02)  # the animation goes the planned distance
    assert m["fell"] or m["speed_ratio"] < 0.3


# ------------------------------------------------------------------------------------------- results and README


def test_results_files_hold_each_experiment():
    results = json.loads((HERE / "results" / "results.json").read_text())
    assert {"e1", "e2", "e3", "e4", "e5", "versions"} <= set(results)
    assert results["e1"]["fk_against_mujoco_m"] < 1e-9 and results["e1"]["ik_round_trip_m"] < 1e-9
    upstream = json.loads((HERE / "results" / "upstream_check.json").read_text())
    assert len(upstream["upstream_commit"]) == 40


def test_readme_tables_are_the_output_of_the_report_script():
    printed = report.render()
    in_readme = report.in_readme((HERE / "README.md").read_text())
    assert set(printed) == set(in_readme)
    for name, table in printed.items():
        assert in_readme[name] == table, f"README table {name} is stale: run python -m integrations.ai4animation.report --write"


def test_package_holds_no_upstream_file():
    upstream = robot.REPO / "third_party" / "ai4animationpy"
    if not (upstream / "ai4animation").is_dir():
        pytest.skip("submodule third_party/ai4animationpy is not checked out")
    ours = {p.name: p.read_text() for p in HERE.glob("*.py")}
    for path in (upstream / "ai4animation").rglob("*.py"):
        lines = [line.strip() for line in path.read_text().splitlines() if len(line.strip()) > 40 and not line.strip().startswith("#")]
        for name, text in ours.items():
            shared = [line for line in lines if line in text]
            assert len(shared) < 3, f"{name} shares {len(shared)} long lines with upstream {path.name}: {shared[:3]}"
