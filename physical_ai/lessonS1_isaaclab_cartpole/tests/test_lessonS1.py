"""Tests of stretch lesson S1 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles
  closed forms   the upright equilibrium, the small-angle limit, the force response, the energy of the free cart-pole
  MuJoCo 4.0.1   mj_forward and mj_step (implicitfast) on helpers.cartpole_mjcf, in the pixi environment pora
  Isaac Lab venv Newton 1.6.1 on the asset itself, and CPU MuJoCo 3.12.0 of the training stack (marker oracle)
  GPU records    the transitions, step rewards and episode logs of Isaac Lab 3.0 on Newton MuJoCo-Warp, written by
                 slurms/physical_ai_cartpole.sh to $IMV_DATA/physical_ai/lessonS1 (marker data)
  results file   figures/results_gpu.json: the parsed training records of the same job
The frame fixtures `mod` and `lesson` need a folder lessonNN_*; this file defines its own.
"""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import sys
import tomllib

import numpy as np
import pytest

from physical_ai import course

LESSON = pathlib.Path(__file__).resolve().parents[1]


def _helpers():
    full = f"physical_ai.{LESSON.name}.helpers"
    if full not in sys.modules:
        spec = importlib.util.spec_from_file_location(full, LESSON / "helpers.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)
    return sys.modules[full]


h = _helpers()
RUN = "lessonS1/eval/full_s42"           # below $IMV_DATA/physical_ai
SATURATED = "lessonS1/eval/short_s2"     # the run whose failed episodes push the drive past its limit
F32 = 2.0 ** -24                         # unit roundoff of float32
# Isaac Lab computes in float32. A control step is two physics steps of about 50 operations each; each one rounds
# by up to F32 relative to the size of the state or of its change in the step. Bounds in roundoff units, with the
# largest value measured over 3,225,600 recorded transitions (run.py, figures/results.json):
STEP_UNITS = 256                          # transitions: measured at most 66 units
TERM_UNITS = 64                           # step rewards, relative to 1 + |reward|: measured at most 27 units


def transition_bound(pre, post):
    return STEP_UNITS * F32 * (1.0 + np.abs(pre) + np.abs(post) + np.abs(post - pre))


@pytest.fixture
def mod():
    return h.load()


@pytest.fixture
def p():
    return h.params()


def npz(name: str):
    return np.load(course.data_root() / f"{name}.npz")


def results_gpu() -> dict:
    return json.loads((LESSON / "figures" / "results_gpu.json").read_text(encoding="utf-8"))


def det0(p) -> float:
    big_m, m, l, inertia = p["cart_mass"], p["pole_mass"], p["com"], p["pole_inertia"]
    return (big_m + m) * (inertia + m * l * l) - (m * l) ** 2


# ---------------------------------------------------------------- Ex 1: closed form


def test_ex1_upright_rest_is_an_equilibrium(mod, p):
    assert np.array_equal(mod.accelerations([0.0, 0.0, 0.0, 0.0], 0.0, p), [0.0, 0.0])


def test_ex1_small_angle_limit(mod, p):
    """theta_dd / theta -> (M + m) m g l / det and x_dd / theta -> (m l)(m g l) / det for small angles."""
    th = 1e-6
    acc = mod.accelerations([0.0, th, 0.0, 0.0], 0.0, p)
    m, l, g = p["pole_mass"], p["com"], p["g"]
    assert acc[1] / th == pytest.approx((p["cart_mass"] + m) * m * g * l / det0(p), rel=1e-9)
    assert acc[0] / th == pytest.approx((m * l) * (m * g * l) / det0(p), rel=1e-9)


def test_ex1_force_response(mod, p):
    """Upright and at rest, a cart force F gives x_dd = F (I + m l^2) / det and theta_dd = F m l / det."""
    f = 37.5
    acc = mod.accelerations([0.4, 0.0, 0.0, 0.0], f, p)
    m, l = p["pole_mass"], p["com"]
    assert acc[0] == pytest.approx(f * (p["pole_inertia"] + m * l * l) / det0(p), rel=1e-12)
    assert acc[1] == pytest.approx(f * m * l / det0(p), rel=1e-12)


def test_ex1_matches_mujoco(mod, p, rng):
    """MuJoCo 4.0.1 mj_forward on the same masses, centre of mass and inertia. Both sides use float64: the measured
    gap is 3e-13; 1e-9 is far above round-off and far below any modelling error (those are of order 1)."""
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(h.cartpole_mjcf(p))
    data = mujoco.MjData(model)
    states = np.stack([rng.uniform(-3, 3, 300), rng.uniform(-np.pi, np.pi, 300), rng.uniform(-5, 5, 300),
                       rng.uniform(-10, 10, 300)], axis=1)
    forces = rng.uniform(-400, 400, 300)
    ours = mod.accelerations(states, forces, p)
    for s, f, a in zip(states, forces, ours):
        data.qpos[:], data.qvel[:], data.qfrc_applied[:] = s[:2], s[2:], (f, 0.0)
        mujoco.mj_forward(model, data)
        assert np.allclose(a, data.qacc, rtol=0, atol=1e-9)


def _energy(s, p):
    big_m, m, l, inertia, g = p["cart_mass"], p["pole_mass"], p["com"], p["pole_inertia"], p["g"]
    kinetic = (0.5 * (big_m + m) * s[2] ** 2 - m * l * math.cos(s[1]) * s[2] * s[3]
               + 0.5 * (inertia + m * l * l) * s[3] ** 2)
    return kinetic + m * g * l * math.cos(s[1])


def _rk4_drift(mod, p, step: float, seconds: float = 2.0) -> float:
    s = np.array([0.3, 2.5, -1.0, 3.0])

    def f(x):
        return np.concatenate([x[2:], mod.accelerations(x, 0.0, p)])

    e0 = _energy(s, p)
    for _ in range(int(round(seconds / step))):
        k1 = f(s)
        k2 = f(s + 0.5 * step * k1)
        k3 = f(s + 0.5 * step * k2)
        k4 = f(s + step * k3)
        s = s + step / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return abs(_energy(s, p) - e0) / abs(e0)


def test_ex1_free_motion_keeps_its_energy(mod, p):
    """Without force and damping the energy is constant. RK4 errs by O(h^4): halving the step must cut the drift
    by about 16. Wrong equations of motion leave a drift that does not shrink with the step."""
    coarse, fine = _rk4_drift(mod, p, 2e-3), _rk4_drift(mod, p, 1e-3)
    assert fine < 1e-8
    assert 8.0 < coarse / fine < 32.0


@pytest.mark.oracle("isaaclab")
@pytest.mark.slow
def test_ex1_matches_newton_on_the_asset(mod, p, tmp_path):
    """Newton 1.6.1 reads the Isaac Lab asset (CPU, float32) and takes one Featherstone step of h = 0.01 s.
    (qd1 - qd0) / h carries a float32 round-off of about 1.2e-7 / 0.01 = 1.2e-5: allow 1e-4 relative."""
    states = [[[0.0, 0.3], [0.0, 0.0], 0.0], [[0.5, -0.4], [0.3, 1.2], 20.0], [[-1.0, 1.2], [-0.8, -2.0], -150.0]]
    side = str(LESSON / "isaaclab_side.py")
    usd = tmp_path / "cartpole.usda"
    proc = course.run_python("isaaclab", [side, "asset", "--usd-out", str(usd), "--out", str(tmp_path / "a.json")],
                             timeout=900)
    assert proc.returncode == 0, course.tail(proc.stderr)
    proc = course.run_python("isaaclab", [side, "probe", "--usd", str(usd), "--states", json.dumps(states)], timeout=900)
    assert proc.returncode == 0, course.tail(proc.stderr)
    probe = json.loads([line for line in proc.stdout.splitlines() if line.startswith("{")][-1])
    assert probe["body_mass"][1:] == pytest.approx([p["cart_mass"], p["pole_mass"]], rel=1e-6)
    assert probe["body_com"][2][2] == pytest.approx(p["com"], rel=1e-6)
    assert probe["body_inertia"][2][0][0] == pytest.approx(p["pole_inertia"], rel=1e-6)
    for (q, qd, f), theirs in zip(states, probe["accel"]):
        ours = mod.accelerations([q[0], q[1], qd[0], qd[1]], f, p)
        assert np.allclose(ours, theirs, rtol=1e-4, atol=1e-4)


@pytest.mark.oracle("isaaclab")
def test_asset_reference_needs_the_prim_path():
    """The pitfall behind our wrapper layer: Newton's cartpole_single_pendulum.usda names the default prim
    "cartPole", but its root prim is "cartpole". A reference by default prim composes nothing; a reference to
    </cartpole> composes the articulation (9 prims below the referencing prim)."""
    code = ("import json; from pxr import Usd; import newton.examples as ex; "
            "src = ex.get_asset('cartpole_single_pendulum.usda'); stage = Usd.Stage.CreateInMemory(); "
            "a = stage.DefinePrim('/A'); a.GetReferences().AddReference(src); "
            "b = stage.DefinePrim('/B'); b.GetReferences().AddReference(src, '/cartpole'); "
            "count = lambda prim: len(list(Usd.PrimRange(prim))) - 1; "
            "print(json.dumps({'default': Usd.Stage.Open(src).GetRootLayer().defaultPrim, "
            "'by_default_prim': count(a), 'by_path': count(b)}))")
    out = course.run_json("isaaclab", code, timeout=600)
    assert out == {"default": "cartPole", "by_default_prim": 0, "by_path": 9}


# ---------------------------------------------------------------- Ex 2: the control step


def test_ex2_without_damping_both_variants_agree(mod, p, rng):
    q = h.params(cart_damping=0.0)
    states = np.stack([rng.uniform(-3, 3, 50), rng.uniform(-np.pi, np.pi, 50), rng.uniform(-5, 5, 50),
                       rng.uniform(-10, 10, 50)], axis=1)
    actions = rng.uniform(-3, 3, 50)
    assert np.allclose(mod.control_step(states, actions, q, True), mod.control_step(states, actions, q, False),
                       rtol=0, atol=1e-12)


def test_ex2_matches_mujoco_implicitfast(mod, p, rng):
    """MuJoCo 4.0.1, implicitfast, the drive below its limit (|10 x_dot| < 400 N in both physics steps).
    Actions up to 10 give 1000 N: the action force has no limit. Float64 on both sides: measured 8e-15."""
    pytest.importorskip("mujoco")
    states = np.stack([rng.uniform(-3, 3, 300), rng.uniform(-np.pi, np.pi, 300), rng.uniform(-20, 20, 300),
                       rng.uniform(-20, 20, 300)], axis=1)
    actions = rng.uniform(-10, 10, 300)
    ref = h.mujoco_control_steps(p, states, actions)
    assert np.abs(mod.control_step(states, actions, p) - ref).max() < 1e-9
    # negative control: explicit damping misses MuJoCo by far more than round-off
    assert np.abs(mod.control_step(states, actions, p, implicit_damping=False) - ref).max() > 1e-3


@pytest.mark.oracle("isaaclab")
def test_ex2_saturated_drive_matches_mujoco_3_12(mod, p, rng):
    """At cart speeds above 40 m/s the drive force reaches its limit of 400 N. The training stack (MuJoCo 3.12.0)
    keeps the implicit damping term then; MuJoCo 4.0.1 drops it. Our step follows the training stack."""
    states = np.stack([rng.uniform(-3, 3, 64), rng.uniform(-np.pi, np.pi, 64), rng.uniform(-80, 80, 64),
                       rng.uniform(-20, 20, 64)], axis=1)
    actions = rng.uniform(-25, 25, 64)
    assert h.drive_saturates(p, states).sum() > 10
    code = (f"import json, sys, numpy as np; sys.path[:0] = [{str(LESSON)!r}, {str(course.REPO)!r}]; "
            f"import helpers as h, mujoco; "
            f"out = h.mujoco_control_steps(h.params(), np.array({states.tolist()!r}), np.array({actions.tolist()!r})); "
            f"print(json.dumps({{'mujoco': mujoco.__version__, 'next': out.tolist()}}))")
    old = course.run_json("isaaclab", code, timeout=900)
    assert old["mujoco"] == "3.12.0"
    assert np.abs(mod.control_step(states, actions, p) - np.array(old["next"])).max() < 1e-9


def test_ex2_mujoco_4_drops_the_implicit_term_at_the_drive_limit(p, rng):
    """The version fact behind the test above, reproduced in pora: MuJoCo 4.0.1 matches the step that drops the
    implicit term while the drive saturates. (Our reference for it is written here, not in the lesson.)"""
    mujoco = pytest.importorskip("mujoco")
    assert mujoco.__version__.startswith("4.")
    states = np.stack([rng.uniform(-3, 3, 64), rng.uniform(-np.pi, np.pi, 64), rng.uniform(-80, 80, 64),
                       rng.uniform(-20, 20, 64)], axis=1)
    actions = rng.uniform(-25, 25, 64)
    s = states.copy()
    hh, c, lim = p["dt"], p["cart_damping"], p["effort_limit"]
    big_m, m, l, inertia, g = p["cart_mass"], p["pole_mass"], p["com"], p["pole_inertia"], p["g"]
    for _ in range(2):
        drive = -c * s[:, 2]
        sat = np.abs(drive) > lim
        a11 = big_m + m + np.where(sat, 0.0, hh * c)
        a12 = -m * l * np.cos(s[:, 1])
        a22 = inertia + m * l * l
        b1 = p["action_scale"] * actions + np.clip(drive, -lim, lim) - m * l * np.sin(s[:, 1]) * s[:, 3] ** 2
        b2 = m * g * l * np.sin(s[:, 1])
        det = a11 * a22 - a12 * a12
        s[:, 2:] += hh * np.stack([(a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det], axis=1)
        s[:, :2] += hh * s[:, 2:]
    assert np.abs(s - h.mujoco_control_steps(p, states, actions)).max() < 1e-9


def _transition_check(mod, p, name: str, agents=("policy",)):
    z = npz(name)
    for agent in agents:
        pre, post = z[f"{agent}_pre"].astype(np.float64), z[f"{agent}_post"].astype(np.float64)
        act = z[f"{agent}_action"].astype(np.float64)
        bound = transition_bound(pre, post)
        implicit = np.abs(mod.control_step(pre, act, p) - post)
        assert (implicit <= bound).all(), f"{name} {agent}: largest gap {implicit.max():.3g}"
        explicit = np.abs(mod.control_step(pre, act, p, implicit_damping=False) - post)
        assert (explicit > bound).any(), f"{name} {agent}: explicit damping should miss the records"
    return z


@pytest.mark.data(f"{RUN}.npz")
def test_ex2_matches_the_isaaclab_transitions(mod, p):
    """307,200 transitions of the trained policy and 2 x 76,800 of the zero and random actions, recorded in
    Isaac Lab on the GPU (float32). Bound: STEP_UNITS roundoff units of the state and its change."""
    _transition_check(mod, p, RUN, ("policy", "zero", "random"))


@pytest.mark.data(f"{SATURATED}.npz")
def test_ex2_matches_the_isaaclab_transitions_at_the_drive_limit(mod, p):
    """A short-run policy that fails: it asks for up to 2133 N and drives the cart past 40 m/s. Isaac Lab applies
    the action force without a limit and clamps only the drive."""
    z = _transition_check(mod, p, SATURATED)
    assert np.abs(z["policy_action"]).max() * p["action_scale"] > 4 * p["effort_limit"]
    assert h.drive_saturates(p, z["policy_pre"]).sum() > 0


# ---------------------------------------------------------------- Ex 3: the ledger


def test_ex3_perfect_episode_returns_five(mod, p):
    book = mod.ledger(np.zeros((300, 4)), np.zeros(300, dtype=bool), p)
    assert book["return"] == pytest.approx(5.0, abs=1e-12)
    assert book["terms"] == pytest.approx({"alive": 1.0, "terminating": 0.0, "pole_pos": 0.0, "cart_vel": 0.0,
                                           "pole_vel": 0.0}, abs=1e-12)


def test_ex3_failure_ends_early_and_costs_two(mod, p):
    """60 steps, a failure in the last one: alive pays 59 steps, terminating costs 2 once, both scaled by 1/60 s.
    Isaac Lab divides each episode sum by the full episode length of 5 s."""
    post = np.zeros((60, 4))
    term = np.zeros(60, dtype=bool)
    term[-1] = True
    book = mod.ledger(post, term, p)
    dt = p["dt"] * p["decimation"]
    assert book["terms"]["alive"] == pytest.approx(59 * dt / 5.0, rel=1e-12)
    assert book["terms"]["terminating"] == pytest.approx(-2 * dt / 5.0, rel=1e-12)
    assert book["return"] == pytest.approx((59 - 2) * dt, rel=1e-12)


def test_ex3_wraps_the_pole_angle(mod, p):
    terms = mod.step_terms(np.array([[0.0, 2 * np.pi + 0.1, 0.0, 0.0]]), np.array([False]), p)
    assert terms[0, 2] == pytest.approx(-0.01, rel=1e-9)


def test_ex3_return_is_five_seconds_times_the_logged_terms(mod, p, rng):
    """For any episode: the return equals the episode length in s times the sum of the logged terms."""
    post = rng.normal(size=(300, 4))
    term = np.zeros(300, dtype=bool)
    book = mod.ledger(post, term, p)
    assert book["return"] == pytest.approx(5.0 * sum(book["terms"].values()), rel=1e-12)


def test_ex3_reference_log_is_consistent():
    """LAB basics/07, the last iteration of the reference run: 5 x (1 - 0.0074 - 0.0032 - 0.0014) = 4.94."""
    assert round(5.0 * (1.0 - 0.0074 - 0.0032 - 0.0014), 2) == 4.94


@pytest.mark.data(f"{RUN}.npz")
def test_ex3_matches_the_isaaclab_step_rewards(mod, p):
    """Isaac Lab's reward manager, per step and term (weights applied), float32: TERM_UNITS roundoff units."""
    z = npz(RUN)
    for agent in ("policy", "zero", "random"):
        ours = mod.step_terms(z[f"{agent}_post"].astype(np.float64), z[f"{agent}_terminated"], p)
        theirs = z[f"{agent}_step_reward"].astype(np.float64)[..., :5]
        assert (np.abs(ours - theirs) <= TERM_UNITS * F32 * (1.0 + np.abs(theirs))).all(), agent


@pytest.mark.data(f"{RUN}.npz", f"{RUN}.json")
def test_ex3_matches_the_isaaclab_episode_logs(mod, p):
    """Each Episode_Reward value that Isaac Lab logged during the 1024-world rollout. A logged value sums up to
    300 float32 terms: allow 300 x 2^-24 x 1.2 = 2.1e-5."""
    z = npz(RUN)
    logs = json.loads((course.data_root() / f"{RUN}.json").read_text(encoding="utf-8"))["policy"]["reset_logs"]
    post = z["policy_post"].astype(np.float64)
    term, tout = z["policy_terminated"], z["policy_time_out"]
    start = np.zeros(term.shape[1], dtype=int)
    compared = 0
    by_step = {entry["step"]: entry for entry in logs}
    for k in range(term.shape[0]):
        ended = np.flatnonzero(term[k] | tout[k])
        if not len(ended):
            continue
        books = [mod.ledger(post[start[e]:k + 1, e], term[start[e]:k + 1, e], p)["terms"] for e in ended]
        logged = by_step[k]
        for t in h.TERMS:
            assert np.mean([b[t] for b in books]) == pytest.approx(logged[f"Episode_Reward/{t}"], abs=2.1e-5)
        start[ended] = k + 1
        compared += len(ended)
    assert compared >= term.shape[1]


# ---------------------------------------------------------------- the second check of the trained policy


@pytest.mark.data(f"{RUN}.npz")
def test_numpy_actor_matches_torch():
    """The exported actor in NumPy against torch on 256 inputs: float32 matrix products of width 32."""
    w = h.actor_weights(npz(RUN))
    assert np.abs(h.mlp_forward(w, w["probe_obs"]) - w["probe_action"]).max() < 1e-5


def _replay_outcomes(mod, p, name):
    z = npz(name)
    pre = z["policy_pre"].astype(np.float64)
    r = h.replay(mod, h.actor_weights(z), pre[0], p)
    step_dt = p["dt"] * p["decimation"]
    isaac = h.first_episode(pre, z["policy_terminated"], z["policy_time_out"], step_dt)
    mine = h.first_episode(r["pre"], r["terminated"], r["time_out"], step_dt)
    return pre, r, isaac, mine


@pytest.mark.data(f"{RUN}.npz", f"{SATURATED}.npz", "lessonS1/eval/short_s42.npz")
def test_replay_gives_the_same_outcome_in_every_episode(mod, p):
    """The trained actor runs in your closed-form model from the 1024 start states of the Isaac Lab rollout.
    Each episode must end the same way in both: completed, or failed at the same step."""
    for name in (RUN, SATURATED, "lessonS1/eval/short_s42"):
        _, _, isaac, mine = _replay_outcomes(mod, p, name)
        _, done_i, first_i = isaac
        _, done_r, first_r = mine
        assert (done_i == done_r).all(), name
        assert (first_i[~done_i] == first_r[~done_r]).all(), name


@pytest.mark.data(f"{RUN}.npz", "lessonS1/eval/short_s42.npz")
def test_full_run_keeps_the_pole_upright_and_the_short_run_does_not(mod, p):
    """The claim: in the last second of every episode the pole stays within 0.05 rad (2.9 degrees) of upright.
    The full run (4096 worlds, 150 iterations) meets it in Isaac Lab and in the replay; the short run (64 worlds,
    50 iterations) does not, so the check can tell the two policies apart."""
    claim = 0.05
    for name, holds in ((RUN, True), ("lessonS1/eval/short_s42", False)):
        _, _, (si, done_i, _), (sr, done_r, _) = _replay_outcomes(mod, p, name)
        worst_i = si["max_abs_theta_last_1s_completed_rad"]
        worst_r = sr["max_abs_theta_last_1s_completed_rad"]
        assert bool(worst_i < claim) == holds and bool(worst_r < claim) == holds, (name, worst_i, worst_r)
        if holds:
            assert done_i.all() and done_r.all()


# ---------------------------------------------------------------- the parsed training records


def test_results_gpu_transitions_match_the_reference_runs():
    """LAB basics/07: 64 x 16 x 50 = 51,200 and 4,096 x 16 x 150 = 9,830,400 environment transitions."""
    runs = results_gpu()["runs"]
    assert runs["short_s42"]["transitions"] == 51_200
    assert runs["full_s42"]["transitions"] == 9_830_400
    for name, r in runs.items():
        if name != "full_seeds":
            assert r["transitions"] == r["num_envs"] * r["steps_per_env"] * r["iterations"]


def test_results_gpu_seed_42_reproduces_the_reference_log():
    """The target of stretch S1: the last iteration of the reference run reports 4.94 and 300.00."""
    final = results_gpu()["runs"]["full_s42"]["final"]
    assert round(final["mean_reward"], 2) == 4.94
    assert round(final["mean_episode_length"], 2) == 300.00


def test_results_gpu_returns_respect_the_ledger_ceiling():
    """No episode can earn more than the alive term over 5 s: a return of 5.0. Every run learned: its last tenth
    beats its first tenth."""
    for name, r in results_gpu()["runs"].items():
        if name == "full_seeds":
            continue
        assert r["final"]["mean_reward"] <= 5.0 + 1e-6
        assert r["last_tenth_mean_reward"] > r["first_tenth_mean_reward"]


def test_results_gpu_time_limit_is_not_balance():
    """LAB basics/06: a fallen pole does not end the episode. The zero action reaches the time limit in every
    episode, while its pole swings past the horizontal; its return is far below the trained policy's."""
    roll = results_gpu()["runs"]["full_s42"]["isaaclab_rollout"]
    zero, policy = roll["zero"], roll["policy"]
    assert zero["completed"] == zero["episodes"]
    assert zero["max_abs_theta_after_1s_rad"] > math.pi / 2
    assert zero["episode_return_last_step"] < 0 < policy["episode_return_last_step"]


def test_results_gpu_records_the_stack():
    meta = results_gpu()["meta"]
    assert meta["versions"]["isaaclab"] == "28.0.0" and meta["versions"]["newton"] == "1.6.1"
    assert meta["versions"]["mujoco-warp"] == "3.12.0"
    assert meta["gpu"] and meta["jobs"]


# ---------------------------------------------------------------- frame rules


@pytest.mark.parametrize("function, names", [
    ("accelerations", ["mujoco", "mujoco_warp", "newton", "warp", "torch", "isaaclab"]),
    ("control_step", ["mujoco", "mujoco_warp", "newton", "warp", "torch", "isaaclab"]),
    ("step_terms", ["torch", "isaaclab"]),
    ("ledger", ["torch", "isaaclab"]),
])
def test_tasks_do_not_call_their_oracles(function, names):
    target = course.target_name()
    assert course.forbidden_uses(LESSON / f"{target}.py", function, names) == []


def test_exercise_and_solution_have_the_same_functions():
    import ast

    def names(path):
        return sorted(n.name for n in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef))

    assert names(LESSON / "exercise.py") == names(LESSON / "solution.py")


def test_lesson_toml_and_refs_toml_have_the_frame_keys():
    meta = tomllib.loads((LESSON / "lesson.toml").read_text(encoding="utf-8"))
    assert meta["id"] == LESSON.name and meta["env"] == "pora"
    assert set(meta["forbid"]) == {"accelerations", "control_step", "step_terms", "ledger"}
    for ref in tomllib.loads((LESSON / "refs.toml").read_text(encoding="utf-8"))["ref"]:
        assert {"path", "page", "section", "facts", "used_in", "url"} <= set(ref)
        assert all(len(fact.split()) <= 8 for fact in ref["facts"])
