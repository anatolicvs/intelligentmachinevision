# SPDX-License-Identifier: Apache-2.0
"""Tests of the Project AirSim lesson.

    pytest integrations/project_airsim/tests

The first group needs NumPy only. The second group checks the stored results against the claims of the
README. The last test starts the real runtime and is skipped when build_upstream.sh has not run.
"""
import json
import pathlib

import numpy as np
import pytest

from integrations.project_airsim import experiments as X
from integrations.project_airsim.physics import GRAVITY, Drone, air_density, quat_to_matrix
from integrations.project_airsim.session import EXAMPLES, RUNTIME

RESULTS = pathlib.Path(X.__file__).parent / "results"
upstream = pytest.mark.skipif(not EXAMPLES.is_dir(), reason="submodule third_party/ProjectAirSim is not checked out")


def tiny_config(lag=0.005):
    """A 1 kg box with four rotors on the x-y diagonals, enough for every formula of the step."""
    box = {"geometry": {"box": {"size": "0.2 0.2 0.1"}}}
    frame = {"inertial": {"mass": 1.0, "inertia": box, "aerodynamics": {"drag-coefficient": 0.4, **box}}}
    rotors = [{"type": "rotor", "name": n, "origin": {"xyz": f"{x} {y} 0"},
               "rotor-settings": {"normal-vector": "0 0 -1", "coeff-of-thrust": 0.11, "coeff-of-torque": 0.04, "max-rpm": 6000,
                                  "propeller-diameter": 0.25, "smoothing-tc": lag, "turning-direction": turn}}
              for n, x, y, turn in (("fl", .2, -.2, "clock-wise"), ("fr", .2, .2, "counter-clock-wise"),
                                    ("rl", -.2, -.2, "counter-clock-wise"), ("rr", -.2, .2, "clock-wise"))]
    return {"links": [frame], "actuators": rotors}


def test_free_fall_matches_the_formula():
    drone = Drone(tiny_config(), (0, 0, -100), drag=False, dtype=np.float64)
    for _ in range(1000):
        drone.step([0, 0, 0, 0])
    t = 3.0
    assert drone.velocity[2] == pytest.approx(GRAVITY * t, rel=1e-3)        # half a step late: Verlet starts at a = 0
    assert drone.position[2] + 100 == pytest.approx(0.5 * GRAVITY * t ** 2, rel=2e-3)


def test_hover_signal_keeps_the_height():
    drone = Drone(tiny_config(lag=0.0), (0, 0, 0), drag=False, dtype=np.float64)
    signal = [drone.hover_signal()] * 4
    drone.step(signal)
    drone.velocity[:] = drone.accel[:] = 0                                   # skip the first step without thrust
    for _ in range(1000):
        drone.step(signal)
    assert abs(drone.position[2]) < 0.01


def test_drag_sets_the_terminal_speed():
    drone = Drone(tiny_config(), (0, 0, 0), dtype=np.float64)
    speed = np.sqrt(drone.mass * GRAVITY / (drone.drag_factor * air_density(0) * drone.areas[2]))
    force = drone.drag_force(np.array([0, 0, speed]), np.eye(3), air_density(0))
    assert force == pytest.approx([0, 0, -drone.mass * GRAVITY], abs=1e-9)


def test_rotor_layout_turns_the_right_way():
    for signals, axis, sign in (((1, 0, 1, 0), 0, 1), ((1, 1, 0, 0), 1, 1), ((1, 0, 0, 1), 2, -1)):
        drone = Drone(tiny_config(lag=0.0), dtype=np.float64)                # left up: roll right; front up: pitch up
        drone.step(signals)
        others = [i for i in range(3) if i != axis]
        assert np.sign(drone.torque[axis]) == sign
        assert drone.torque[others] == pytest.approx([0, 0], abs=1e-9)


def test_attitude_stays_a_rotation():
    drone = Drone(tiny_config(), dtype=np.float32)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        drone.step(rng.uniform(0, 1, 4))
    r = quat_to_matrix(drone.quat)
    assert r @ r.T == pytest.approx(np.eye(3), abs=1e-5)


def test_allan_deviation_of_white_noise():
    x = np.random.default_rng(0).normal(0, 2.0, 200_000)
    assert X.allan_deviation(x, [1, 100]) == pytest.approx([2.0, 0.2], rel=0.05)


def test_lost_samples_repeat_the_row_before():
    step = X.STEP_NS
    rows, lost = X.on_grid(np.array([[0, 1.0], [step, 2.0], [4 * step, 5.0]]))
    assert lost == 2 and rows[:, 0].tolist() == [1, 2, 2, 2, 5]


@pytest.mark.parametrize("factor", ["textbook", "simulator"])
def test_drift_formula_against_a_simulated_drift(factor):
    sigma, tau, steps, runs = 1.0, 0.3, 400, 4000
    a = np.exp(-X.DT / tau)
    gain = np.sqrt(1 - a * a) if factor == "textbook" else 1 - a
    x, rng = np.zeros(runs), np.random.default_rng(1)
    for _ in range(steps):
        x = a * x + gain * sigma * rng.normal(size=runs)
    assert x.std() == pytest.approx(X.drift_spread(sigma, tau, steps * X.DT, factor), rel=0.05)


def load(name):
    path = RESULTS / f"{name}.json"
    if not path.is_file():
        pytest.skip(f"{path.name} is missing")
    return json.loads(path.read_text())


def test_stored_physics():
    d = load("physics")["variants"]
    full = d["full model"]["position_error_max_m"]
    assert full < 0.05
    assert d["attitude not one step old"]["position_error_max_m"] > 2 * full
    assert d["no drag"]["position_error_max_m"] > 1 and d["mass of the frame only (release 1.1.0)"]["position_error_max_m"] > 10


def test_stored_noise():
    d = load("noise")
    for sensor in ("accelerometer", "gyroscope"):
        assert d[sensor]["measured_random_walk"] == pytest.approx(d[sensor]["configured_random_walk"], rel=0.05)
    b = d["barometer"]
    assert b["measured_noise_pa"] == pytest.approx(b["configured_noise_pa"], rel=0.02)
    assert b["drift_measured_m"] < 0.1 < b["drift_expected_textbook_m"]
    assert d["repeat_identical_samples"] == d["repeat_shared_samples"] > 1000


def test_stored_camera():
    d = load("camera")
    assert d["static_largest_error_percent"] < 0.2
    for row in [r for run in d["climb"].values() for r in run]:
        assert row["lag_ms"] == pytest.approx(row["frame_interval_ms"], rel=0.15)
        assert row["error_label_before_m"] < 0.3 * row["error_own_label_m"]


@upstream
@pytest.mark.skipif(not RUNTIME.is_file(), reason="projectairsim-runtime is not built")
def test_one_second_against_the_real_runtime():
    pytest.importorskip("projectairsim")
    start = (0.0, 0.0, -120.0)
    signals = X.flight_plan(Drone(X.drone_config("manual"), start, X.HOME_ALTITUDE).hover_signal(), 1.5)
    real, ours = X.fly_simulator(signals, start), X.fly_twin(signals, start)
    assert np.linalg.norm(real["position"] - ours["position"], axis=1).max() < 1e-3
