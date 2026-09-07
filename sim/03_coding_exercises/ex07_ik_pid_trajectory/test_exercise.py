"""
Tests for ex07_ik_pid_trajectory.

Runnable both as:
    python test_exercise.py
    pytest test_exercise.py

By default imports the implementation from `solution`. Set
SIM_IMPL=exercise to instead test your own attempt in `exercise.py`:
    SIM_IMPL=exercise python test_exercise.py
"""

import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_IMPL_NAME = "exercise" if os.environ.get("SIM_IMPL") == "exercise" else "solution"
impl = importlib.import_module(_IMPL_NAME)

forward_kinematics = impl.forward_kinematics
jacobian = impl.jacobian
ik_dls = impl.ik_dls
get_lemniscate_keypoint = impl.get_lemniscate_keypoint
build_keypoints = impl.build_keypoints
quintic_time_scaling = impl.quintic_time_scaling
generate_quintic_spline_waypoints = impl.generate_quintic_spline_waypoints
pid_control = impl.pid_control
simulate_second_order_pid = impl.simulate_second_order_pid

LINKS = impl.DEFAULT_LINK_LENGTHS  # (0.12, 0.10, 0.08)


# ---------------------------------------------------------------------------
# Forward kinematics
# ---------------------------------------------------------------------------


def test_forward_kinematics_hand_values():
    l1, l2, l3 = LINKS
    # Fully extended along +y.
    pos = forward_kinematics(np.array([0.0, 0.0, 0.0]))
    assert np.allclose(pos, [l1 + l2 + l3, 0.0], atol=1e-8)

    # Rotate the whole arm 90 deg (q1 = pi/2, others 0): fully extended +z.
    pos = forward_kinematics(np.array([np.pi / 2, 0.0, 0.0]))
    assert np.allclose(pos, [0.0, l1 + l2 + l3], atol=1e-8)

    # Only first link rotated 90 deg, others fold back -90 deg each so the
    # cumulative angle of link 2 and 3 return to 0 (pointing along +y again)
    # except link 1 which points along +z.
    q = np.array([np.pi / 2, -np.pi / 2, 0.0])
    pos = forward_kinematics(q)
    expected_y = l1 * np.cos(np.pi / 2) + l2 * np.cos(0.0) + l3 * np.cos(0.0)
    expected_z = l1 * np.sin(np.pi / 2) + l2 * np.sin(0.0) + l3 * np.sin(0.0)
    assert np.allclose(pos, [expected_y, expected_z], atol=1e-8)


def test_jacobian_matches_finite_differences():
    rng = np.random.default_rng(0)
    eps = 1e-6
    for _ in range(20):
        q = rng.uniform(-np.pi, np.pi, size=3)
        J = jacobian(q)
        assert J.shape == (2, 3)
        J_fd = np.zeros((2, 3))
        for i in range(3):
            dq = np.zeros(3)
            dq[i] = eps
            J_fd[:, i] = (forward_kinematics(q + dq) - forward_kinematics(q - dq)) / (2 * eps)
        assert np.allclose(J, J_fd, atol=1e-5), f"jacobian mismatch at q={q}\n{J}\nvs fd\n{J_fd}"


# ---------------------------------------------------------------------------
# IK (damped least squares)
# ---------------------------------------------------------------------------


def test_ik_reaches_reachable_target():
    q0 = np.array([0.2, 0.3, -0.1])
    target = forward_kinematics(np.array([0.6, -0.4, 0.5]))
    q_sol = ik_dls(forward_kinematics, jacobian, q0, target, damping=1e-3, gain=2.0, dt=0.1, max_iters=2000)
    reached = forward_kinematics(q_sol)
    assert np.linalg.norm(reached - target) < 1e-3


def test_ik_multiple_reachable_targets():
    rng = np.random.default_rng(1)
    q0 = np.array([0.1, 0.1, 0.1])
    n_ok = 0
    for _ in range(6):
        q_target = rng.uniform(-1.0, 1.0, size=3)
        target = forward_kinematics(q_target)
        q_sol = ik_dls(forward_kinematics, jacobian, q0, target, max_iters=3000)
        if np.linalg.norm(forward_kinematics(q_sol) - target) < 1e-3:
            n_ok += 1
    assert n_ok >= 5, f"only {n_ok}/6 reachable targets converged"


def test_ik_near_singularity_does_not_blow_up():
    # Fully outstretched arm (q = [0, 0, 0]) is a classic singular
    # configuration for a serial chain: the Jacobian loses rank in the
    # radial direction. Damping should keep the update bounded and finite.
    q0 = np.array([0.0, 0.0, 0.0])
    target = np.array([0.29, 0.01])  # just inside the reachable disk
    q_sol = ik_dls(forward_kinematics, jacobian, q0, target, damping=1e-2, dt=0.05, max_iters=500)
    assert np.all(np.isfinite(q_sol))
    assert np.all(np.abs(q_sol) < 1e4)


def test_ik_unreachable_target_bounded_step():
    # Target far outside max reach (0.30 m). The solver must not diverge --
    # clipped qdot bounds the per-step motion even though it never converges.
    q0 = np.array([0.0, 0.0, 0.0])
    target = np.array([5.0, 5.0])
    q_sol = ik_dls(forward_kinematics, jacobian, q0, target, damping=1e-3, gain=2.0, dt=0.1, max_iters=200)
    assert np.all(np.isfinite(q_sol))
    # Max possible motion per iter is ||qdot||_inf * dt <= 2.0 * 0.1 = 0.2 per
    # component, so after 200 iters each component can move at most 40 rad.
    assert np.all(np.abs(q_sol - q0) <= 2.0 * 0.1 * 200 + 1e-6)


# ---------------------------------------------------------------------------
# Lemniscate keypoints
# ---------------------------------------------------------------------------


def test_lemniscate_keypoint_t0():
    y, z = get_lemniscate_keypoint(0.0, a=0.2)
    assert np.isclose(y, 0.2, atol=1e-8)
    assert np.isclose(z, 0.0, atol=1e-8)


def test_lemniscate_keypoint_t_pi_over_2():
    y, z = get_lemniscate_keypoint(np.pi / 2, a=0.2)
    assert np.isclose(y, 0.0, atol=1e-8)
    assert np.isclose(z, 0.0, atol=1e-8)


def test_lemniscate_keypoint_vectorized():
    t = np.array([0.0, np.pi / 2])
    y, z = get_lemniscate_keypoint(t, a=0.3)
    assert np.allclose(y, [0.3, 0.0], atol=1e-8)
    assert np.allclose(z, [0.0, 0.0], atol=1e-8)


def test_build_keypoints_shape_and_values():
    count, width, x_off, z_off = 8, 0.25, 0.3, 0.25
    kp = build_keypoints(count=count, width=width, x_offset=x_off, z_offset=z_off)
    assert kp.shape == (count, 3)
    assert np.allclose(kp[:, 0], x_off)
    # First keypoint corresponds to t=0.
    assert np.isclose(kp[0, 1], width, atol=1e-8)
    assert np.isclose(kp[0, 2], z_off, atol=1e-8)
    # endpoint=False: the last keypoint must NOT duplicate the first (t=0)
    # keypoint, and must instead correspond to t = 2*pi*(count-1)/count.
    assert not np.allclose(kp[0], kp[-1], atol=1e-6)
    t_last = 2.0 * np.pi * (count - 1) / count
    y_last, z_last = get_lemniscate_keypoint(t_last, a=width)
    assert np.isclose(kp[-1, 1], y_last, atol=1e-8)
    assert np.isclose(kp[-1, 2], z_last + z_off, atol=1e-8)


# ---------------------------------------------------------------------------
# Quintic time scaling
# ---------------------------------------------------------------------------


def test_quintic_time_scaling_endpoints():
    assert np.isclose(quintic_time_scaling(0.0), 0.0, atol=1e-10)
    assert np.isclose(quintic_time_scaling(1.0), 1.0, atol=1e-10)


def test_quintic_time_scaling_zero_velocity_and_accel_at_ends():
    eps = 1e-4
    # Central-difference velocity near each boundary should be ~0.
    v0 = (quintic_time_scaling(eps) - quintic_time_scaling(-eps + eps)) / eps  # forward diff at 0
    v0 = (quintic_time_scaling(0.0 + eps) - quintic_time_scaling(0.0)) / eps
    v1 = (quintic_time_scaling(1.0) - quintic_time_scaling(1.0 - eps)) / eps
    assert abs(v0) < 1e-2
    assert abs(v1) < 1e-2

    # Second derivative near each boundary should also be ~0.
    a0 = (
        quintic_time_scaling(2 * eps) - 2 * quintic_time_scaling(eps) + quintic_time_scaling(0.0)
    ) / (eps**2)
    a1 = (
        quintic_time_scaling(1.0)
        - 2 * quintic_time_scaling(1.0 - eps)
        + quintic_time_scaling(1.0 - 2 * eps)
    ) / (eps**2)
    assert abs(a0) < 1.0
    assert abs(a1) < 1.0


def test_quintic_spline_waypoints_boundary_conditions():
    start = np.array([0.0, 1.0])
    end = np.array([2.0, -1.0])
    wp = generate_quintic_spline_waypoints(start, end, 50)
    assert wp.shape == (50, 2)
    assert np.allclose(wp[0], start, atol=1e-8)
    assert np.allclose(wp[-1], end, atol=1e-8)
    # Interpolation is monotone in each coordinate for quintic time scaling
    # since s(t) is monotone on [0, 1].
    diffs0 = np.diff(wp[:, 0])
    assert np.all(diffs0 >= -1e-9)


def test_quintic_spline_waypoints_scalar_inputs():
    wp = generate_quintic_spline_waypoints(0.0, 1.0, 10)
    assert wp.shape == (10,)
    assert np.isclose(wp[0], 0.0, atol=1e-8)
    assert np.isclose(wp[-1], 1.0, atol=1e-8)


# ---------------------------------------------------------------------------
# PID control
# ---------------------------------------------------------------------------


def test_pid_control_hand_values():
    dt = 0.1
    errors = np.array([1.0, 2.0, 3.0])
    out = pid_control(errors, dt, Kp=2.0, Ki=0.5, Kd=1.0)
    # P = 3.0, I = dt * sum = 0.1 * 6.0 = 0.6, D = (3-2)/0.1 = 10.0
    expected = 2.0 * 3.0 + 0.5 * 0.6 + 1.0 * 10.0
    assert np.isclose(out, expected, atol=1e-8)


def test_pid_control_single_error_zero_derivative():
    dt = 0.1
    errors = np.array([5.0])
    out = pid_control(errors, dt, Kp=1.0, Ki=0.0, Kd=100.0)
    # D-term must be exactly zero with only one sample in history, so Kd
    # (even a very large one) contributes nothing.
    assert np.isclose(out, 5.0, atol=1e-8)


def test_pid_control_vector_errors():
    # Vector-shaped error history, shape (T, d): each dimension's I-term
    # must be summed independently (axis=0), not flattened across
    # dimensions -- catches an errors.sum() instead of errors.sum(axis=0)
    # bug that scalar-only tests cannot detect.
    dt = 0.1
    errors = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    out = pid_control(errors, dt, Kp=2.0, Ki=0.5, Kd=1.0)
    # Per-dimension: P = last row, I = dt * column sum, D = (last - prev)/dt.
    expected = np.array(
        [
            2.0 * 3.0 + 0.5 * (0.1 * 6.0) + 1.0 * 10.0,
            2.0 * 30.0 + 0.5 * (0.1 * 60.0) + 1.0 * 100.0,
        ]
    )
    assert out.shape == (2,)
    assert np.allclose(out, expected, atol=1e-8)


# ---------------------------------------------------------------------------
# Closed-loop simulation
# ---------------------------------------------------------------------------


def test_overshoot_decreases_with_kd():
    target = 1.0
    sim_lo = simulate_second_order_pid(target=target, steps=400, dt=0.02, Kp=150.0, Ki=0.0, Kd=0.0)
    sim_hi = simulate_second_order_pid(target=target, steps=400, dt=0.02, Kp=150.0, Ki=0.0, Kd=5.0)
    overshoot_lo = sim_lo["q"].max() - target
    overshoot_hi = sim_hi["q"].max() - target
    assert overshoot_lo > 0.1, "expected visible overshoot with Kd=0"
    assert overshoot_hi < overshoot_lo, "higher Kd should reduce overshoot"


def test_steady_state_error_removed_by_ki_under_disturbance():
    target = 1.0
    disturbance = 20.0
    sim_no_i = simulate_second_order_pid(
        target=target, steps=800, dt=0.02, Kp=150.0, Ki=0.0, Kd=5.0, disturbance=disturbance
    )
    sim_with_i = simulate_second_order_pid(
        target=target, steps=800, dt=0.02, Kp=150.0, Ki=50.0, Kd=5.0, disturbance=disturbance
    )
    steady_err_no_i = abs(sim_no_i["error"][-1])
    steady_err_with_i = abs(sim_with_i["error"][-1])
    assert steady_err_no_i > 0.05, "Ki=0 under constant disturbance should leave steady-state error"
    assert steady_err_with_i < 0.01, "Ki>0 should drive steady-state error toward zero"
    assert steady_err_with_i < steady_err_no_i


# ---------------------------------------------------------------------------
# Test runner (pytest auto-discovers test_* functions; this block lets the
# file also run standalone with `python test_exercise.py`).
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_fns = [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]

    n_pass = 0
    n_fail = 0
    for name, fn in test_fns:
        try:
            fn()
            print(f"PASS {name}")
            n_pass += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {name}: {type(e).__name__}: {e}")
            n_fail += 1

    print(f"\n{n_pass} passed, {n_fail} failed (impl={_IMPL_NAME})")
    sys.exit(1 if n_fail else 0)
