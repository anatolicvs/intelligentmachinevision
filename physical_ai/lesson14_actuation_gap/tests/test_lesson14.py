"""Tests of lesson 14 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: SciPy solve_ivp (the exact step response of a servo), synthetic signals with a known lag, gain and
offset, the closed-form step response of a first-order model, numpy.linalg.lstsq (a second solver), the closed-form
loop of the play operator, the facts of S2R 07 and S2R 15, and the downloaded logs and calibration files.
Data: `check.py fetch --lesson 14`.
"""

import math

import numpy as np
import pytest

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
GAINS = [(100.0, 2.0, 0.05), (998.22, 2.731, 0.028), (20.0, 0.5, 0.03), (250.0, 25.0, 0.11), (5.0, 0.3, 0.04)]


def prbs(rng, n, hold=25, amplitude=0.3):
    """A pseudo-random binary sequence: a new level every `hold` samples."""
    levels = rng.choice([-amplitude, amplitude], size=n // hold + 1)
    return np.repeat(levels, hold)[:n]


def first_order(u, q0, alpha, offset, delay):
    """The model of Ex 2, written out once more for the tests."""
    q = [q0]
    for k in range(len(u) - 1):
        target = u[max(k - delay, 0)] if k >= delay else u[0]
        q.append(q[-1] + alpha * (target + offset - q[-1]))
    return np.array(q)


# ---------------------------------------------------------------- Ex 1: replay and measure
@pytest.mark.parametrize("kp,kv,inertia", GAINS)
def test_ex1_replay_matches_the_exact_servo_step(mod, kp, kv, inertia):
    """A MuJoCo position servo on a pure inertia equals the ODE J q'' = kp (u - q) - kv q' (RK4, 0.5 ms)."""
    model = helpers.one_joint_model(kp, kv, inertia)
    q = mod.replay(model, np.full((50, 1), 0.5), np.zeros(1), substeps=40)[:, 0]
    exact = helpers.step_ode(kp, kv, inertia, 0.5, np.arange(50) * helpers.DT)
    assert q[0] == 0.0 and np.abs(q - exact).max() < 1e-4


def test_ex1_gap_metrics_recover_a_known_lag_and_offset(mod, rng):
    t = np.arange(3000) * helpers.DT
    sim = 0.4 * np.sin(0.7 * t) + 0.2 * np.sin(2.3 * t + 0.5) + 0.1 * np.sin(5.1 * t)
    for lag, offset in [(0, 0.0), (3, 0.035), (7, -0.02)]:
        real = np.concatenate([np.full(lag, sim[0]), sim[:len(sim) - lag]]) + offset
        noise = rng.normal(0, 0.002, len(real))
        m = mod.gap_metrics(np.c_[real, real + noise], np.c_[sim, sim], max_lag=15)
        assert m[0]["lag"] == lag and m[0]["offset"] == pytest.approx(offset, abs=1e-12)
        assert m[0]["rmse_aligned"] < 1e-12                     # nothing left after the shift and the offset
        assert abs(m[1]["lag"] - lag) <= 1                      # with noise: within one sample
        assert m[1]["rmse_aligned"] == pytest.approx(0.002, rel=0.1)
        assert m[0]["rmse"] == pytest.approx(float(np.sqrt(np.mean((real - sim) ** 2))), rel=1e-12)


@pytest.mark.data("lesson14/sage")
def test_ex1_the_real_arm_lags_and_sags_against_the_menagerie_servo(mod):
    motion = helpers.load_sage("step_response")
    sim = mod.replay(helpers.so101_model(), motion["q_cmd"][:, :5], motion["q"][0, :5])
    to_cmd = mod.gap_metrics(sim, motion["q_cmd"][:, :5])
    to_real = mod.gap_metrics(motion["q"][:, :5], sim)
    for j in range(5):
        assert to_cmd[j]["rmse"] < 0.2 * to_real[j]["rmse"]     # the simulated servo follows its command
        assert to_real[j]["lag"] >= 3                           # the real arm comes 60 ms or more later
    assert min(to_real[j]["offset"] for j in (1, 2)) > math.radians(1.0)   # shoulder_lift, elbow_flex sag


@pytest.mark.data("lesson14/sage")
def test_ex1_the_logs_hold_fifty_motions_at_fifty_hertz():
    """The facts test: S2R 15 names 50 Hz control and the joints Rotation ... Jaw."""
    names = helpers.motions()
    assert len(names) == 50
    spacing = np.concatenate([np.diff(helpers.load_sage(m)["t_us"]) for m in names[::5]])
    assert abs(np.median(spacing) - 20_000) < 200
    assert helpers.load_sage(names[0])["sage_names"] == ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll",
                                                         "Jaw"]


# ---------------------------------------------------------------- Ex 2: fit the smooth part
def test_ex2_simulate_and_fit_a_noise_free_step(mod):
    u = np.full(200, 0.3)
    alpha, offset = 0.17, -0.02
    closed = 0.3 + offset - (0.3 + offset) * (1 - alpha) ** np.arange(200)   # from q0 = 0, no delay
    assert np.allclose(mod.simulate_fopdt(u, 0.0, alpha, offset, 0), closed, atol=1e-12, rtol=0)
    assert np.allclose(mod.simulate_fopdt(u, 0.0, alpha, offset, 4), first_order(u, 0.0, alpha, offset, 4),
                       atol=1e-12, rtol=0)
    x = prbs(np.random.default_rng(1), 1500)
    fit = mod.fit_fopdt([(x, first_order(x, 0.1, alpha, offset, 2))], delay=2)
    assert fit["alpha"] == pytest.approx(alpha, abs=1e-9) and fit["offset"] == pytest.approx(offset, abs=1e-9)
    assert fit["delay"] == 2 and fit["residual_rms"] < 1e-12


def test_ex2_fit_equals_lstsq_and_stays_within_5_percent_with_noise(mod, rng):
    segments = []
    for _ in range(3):
        x = prbs(rng, 2000)
        segments.append((x, first_order(x, 0.0, 0.12, 0.03, 3) + rng.normal(0, 0.003, len(x))))
    fit = mod.fit_fopdt(segments, delay=3)
    assert fit["alpha"] == pytest.approx(0.12, rel=0.05) and fit["offset"] == pytest.approx(0.03, rel=0.05)
    a = np.vstack([np.c_[np.r_[np.full(3, x[0]), x[:-3]][:-1] - q[:-1], np.ones(len(q) - 1)] for x, q in segments])
    b = np.concatenate([q[1:] - q[:-1] for _, q in segments])
    ref, *_ = np.linalg.lstsq(a, b, rcond=None)
    assert fit["alpha"] == pytest.approx(ref[0], rel=1e-9) and fit["offset"] == pytest.approx(ref[1] / ref[0],
                                                                                              rel=1e-9)
    assert fit["cond"] == pytest.approx(np.linalg.cond(a), rel=1e-9)


def test_ex2_a_hold_does_not_excite_the_model(mod, rng):
    """A settled hold leaves (u - q) almost constant: the two columns become parallel."""
    hold = np.full(2000, 0.2)
    q_hold = first_order(hold, 0.2, 0.12, 0.03, 0) + rng.normal(0, 1e-4, 2000)
    x = prbs(rng, 2000)
    weak = mod.fit_fopdt([(hold, q_hold)], 0)["cond"]
    strong = mod.fit_fopdt([(x, first_order(x, 0.0, 0.12, 0.03, 0))], 0)["cond"]
    assert weak > 100 * strong


# ---------------------------------------------------------------- Ex 3: model the structure
def test_ex3_backlash_draws_the_closed_form_loop(mod):
    """A triangle of amplitude 1 through a play of width 0.2: the output turns at 0.9 and -0.9, and the two branches
    lie 0.2 apart."""
    x = np.concatenate([np.linspace(0, 1, 101), np.linspace(1, -1, 201)[1:], np.linspace(-1, 1, 201)[1:]])
    y = mod.backlash(x, 0.2, 0.0)
    assert y.max() == pytest.approx(0.9, abs=1e-12) and y.min() == pytest.approx(-0.9, abs=1e-12)
    down = np.interp(0.0, y[100:300][::-1], x[100:300][::-1])  # input where the falling branch passes y = 0
    up = np.interp(0.0, y[300:], x[300:])                       # input where the rising branch passes y = 0
    assert up - down == pytest.approx(0.2, abs=1e-9)
    assert np.array_equal(mod.backlash(x, 0.0, 0.0), x)


def test_ex3_fit_backlash_recovers_a_width_within_5_percent(mod, rng):
    pairs = []
    for _ in range(2):
        x = np.cumsum(rng.normal(0, 0.01, 3000))
        pairs.append((x, mod.backlash(x, 0.04, x[0]) + rng.normal(0, 0.001, 3000)))
    width, rmse = mod.fit_backlash(pairs, np.linspace(0.0, 0.08, 161))
    assert width == pytest.approx(0.04, rel=0.05) and rmse < 0.002


def test_ex3_best_delay_finds_the_dead_time(mod, rng):
    segments = [(x, first_order(x, 0.0, 0.15, 0.0, 3) + rng.normal(0, 0.002, len(x)))
                for x in (prbs(rng, 2000), prbs(rng, 2000))]
    delay, rmse, fit = mod.best_delay(segments, range(0, 9))
    assert delay == 3 and fit["alpha"] == pytest.approx(0.15, rel=0.05) and rmse < 0.01


@pytest.mark.data("lesson14/sage")
def test_ex3_each_stage_closes_part_of_the_gap_on_held_out_motions(mod):
    """Fit on the four excitation motions, check on the 46 other motions. On average the fitted actuator model beats
    the ideal servo on every arm joint; the play operator helps where gravity loads the joint (shoulder_lift,
    elbow_flex). A single motion can still go the other way: the test compares means.
    The dead time follows the rule of Ex 3, recomputed here with first_order: the smallest simulated position error.
    On these motions the one-step residual of the fit picks another dead time for shoulder_lift.
    """
    train = [helpers.load_sage(m) for m in helpers.TRAIN]
    held = [helpers.load_sage(m) for m in helpers.held_out()]
    assert len(held) == 46
    model = helpers.so101_model()
    menagerie = {j: [] for j in range(5)}
    fitted = {j: [] for j in range(5)}
    played = {j: [] for j in range(5)}
    for j in range(5):
        segments = [(m["q_cmd"][:, j], m["q"][:, j]) for m in train]
        delay, rmse, fit = mod.best_delay(segments, range(0, 9))
        output_error = {}
        for d in range(0, 9):
            f = mod.fit_fopdt(segments, d)
            if 0.0 < f["alpha"] < 2.0:
                e = np.concatenate([first_order(u, q[0], f["alpha"], f["offset"], d) - q for u, q in segments])
                output_error[d] = float(np.sqrt(np.mean(e ** 2)))
        assert delay == min(output_error, key=output_error.get), (j, delay, output_error)
        assert rmse == pytest.approx(output_error[delay], rel=1e-9)
        pairs =[(mod.simulate_fopdt(m["q_cmd"][:, j], m["q"][0, j], fit["alpha"], fit["offset"], delay),
                  m["q"][:, j]) for m in train]
        width, _ = mod.fit_backlash(pairs, np.radians(np.arange(0.0, 3.01, 0.05)))
        for m in held:
            q = mod.simulate_fopdt(m["q_cmd"][:, j], m["q"][0, j], fit["alpha"], fit["offset"], delay)
            fitted[j].append(np.sqrt(np.mean((q - m["q"][:, j]) ** 2)))
            played[j].append(np.sqrt(np.mean((mod.backlash(q, width, m["q"][0, j]) - m["q"][:, j]) ** 2)))
    for m in held:
        sim = mod.replay(model, m["q_cmd"][:, :5], m["q"][0, :5])
        for j in range(5):
            menagerie[j].append(np.sqrt(np.mean((sim[:, j] - m["q"][:, j]) ** 2)))
    for j in range(5):
        assert np.mean(fitted[j]) < np.mean(menagerie[j]), j
    for j in (1, 2):
        assert np.mean(played[j]) < np.mean(fitted[j]), j


# ---------------------------------------------------------------- source pitfall: the torque of the logs
@pytest.mark.data("lesson14/sage")
def test_pitfall_the_logged_torque_has_no_sign():
    """S2R 15: SAGE compares position, velocity and torque. In all 50 SO-101 logs no torque value is negative,
    while the velocity takes both signs: the log holds the size of the motor current, not its direction."""
    negative_tau = negative_qd = positive_qd = 0
    for m in helpers.motions():
        log = helpers.load_sage(m)
        negative_tau += int((log["tau"] < 0).sum())
        negative_qd += int((log["qd"] < 0).sum())
        positive_qd += int((log["qd"] > 0).sum())
    assert negative_tau == 0 and negative_qd > 1000 and positive_qd > 1000


# ---------------------------------------------------------------- Extension: calibration
def test_ext_ticks_to_rad_and_the_wrap_margin(mod):
    assert mod.ticks_to_rad(2048, 1000, 3096) == pytest.approx(0.0, abs=1e-15)
    assert mod.ticks_to_rad(3072, 1000, 3096) - mod.ticks_to_rad(2048, 1000, 3096) == pytest.approx(math.pi / 2)
    assert np.allclose(mod.ticks_to_rad([1000, 3096], 1000, 3096), [-1048 * 2 * math.pi / 4096,
                                                                    1048 * 2 * math.pi / 4096])
    assert mod.wrap_margin(4026.2) == pytest.approx(34.9, abs=1e-9)
    assert mod.wrap_margin(4096) == 0.0


@pytest.mark.data("lesson14/workshop")
def test_ext_z_scores_reproduce_the_check_of_s2r_07(mod):
    """S2R 07 prints ranges 2718 ... 1483 and deviations -0.23 ... +0.23 sigma. The rounded table gives other ones."""
    ranges = {"shoulder_pan": 2718, "shoulder_lift": 2353, "elbow_flex": 2230, "wrist_flex": 2331,
              "wrist_roll": 3857, "gripper": 1483}
    z = mod.z_scores(ranges, helpers.calibration_stats())
    assert [round(z[j], 2) for j in ranges] == [-0.23, 0.04, 0.90, 0.11, -1.48, 0.23]
    table = {j: {"mean": m, "std": s} for j, m, s in zip(ranges, [2725, 2350, 2222, 2329, 4026, 1475],
                                                          [32, 77, 9, 17, 114, 33])}
    assert [round(v, 2) for v in mod.z_scores(ranges, table).values()] == [-0.22, 0.04, 0.89, 0.12, -1.48, 0.24]


@pytest.mark.data("lesson14/workshop")
def test_ext_the_statistics_leave_out_one_sample_file():
    """calibration_stats.json holds 15 calibrations; the folder holds 16. Without follower_arm_1 the population
    statistics agree to the printed digits."""
    stats = helpers.calibration_stats()
    cal = helpers.calibrations()
    joints = list(stats)
    ranges = {f: [c[j]["range_max"] - c[j]["range_min"] for j in joints] for f, c in cal.items()}
    assert len(ranges) == 16 and {stats[j]["n"] for j in joints} == {15}
    kept = np.array([r for f, r in ranges.items() if f != "follower_arm_1"])
    assert np.allclose(np.round(kept.mean(0), 2), [stats[j]["mean"] for j in joints], atol=0.006)
    assert np.allclose(np.round(kept.std(0), 2), [stats[j]["std"] for j in joints], atol=0.006)
    assert np.array(list(ranges.values())).std(0)[joints.index("shoulder_lift")] > 5 * stats["shoulder_lift"]["std"]
    wrist = joints.index("wrist_roll")                          # S2R 07: the wrist roll uses almost the whole turn
    assert sum(r[wrist] >= 4095 for r in ranges.values()) == 11
