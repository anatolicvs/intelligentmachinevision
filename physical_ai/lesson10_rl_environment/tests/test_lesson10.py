"""Tests of lesson 10 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: MuJoCo (the cart-pole physics), the source of Isaac Lab 3.0.0 (the step order, read with ast), an
independent step-by-step sum (the ledger), closed forms (discounted returns, the 4.94 of the reference log, the
break-even weight), reinforcement_learning/rl/ppo_reference.py (GAE of one segment) and rsl_rl 5.5.1 itself
(returns with time-outs, checkpoint files), run in the Isaac Lab interpreter.
"""

import math
import sys

import numpy as np
import pytest

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
GAMMA, LAM = 0.99, 0.95


def fresh_env(n=6, seed=3, **kw):
    env = helpers.ToyEnv(num_envs=n, seed=seed, **kw)
    env.calls.clear()
    return env


# ---------------------------------------------------------------- the physics helper
def test_helper_cartpole_equals_mujoco():
    """Our semi-implicit Euler step equals MuJoCo's Euler integrator on the same cart-pole (damper applied as a
    force before each step, the same in both)."""
    import mujoco
    p = helpers.CARTPOLE
    model = mujoco.MjModel.from_xml_string(helpers.cartpole_mjcf(p))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(10):
        s = rng.uniform([-1, -0.8, -0.5, -0.8], [1, 0.8, 0.5, 0.8])
        data.qpos[:], data.qvel[:] = s[:2], s[2:]
        ours = s.copy()
        for _ in range(120):                      # 1 s at 1/120 s
            effort = float(rng.uniform(-450, 450))
            data.ctrl[0] = np.clip(effort, -p.effort_limit, p.effort_limit) - p.damping * data.qvel[0]
            mujoco.mj_step(model, data)
            ours = helpers.physics_step(ours, effort, 1.0 / 120.0, p)
        worst = max(worst, float(np.max(np.abs(np.concatenate([data.qpos, data.qvel]) - ours))))
    assert worst < 1e-9


# ---------------------------------------------------------------- Ex 1: one control step in a fixed order
def test_ex1_one_step_calls_the_managers_in_order(mod):
    env = fresh_env()
    env.state[2, 0] = 3.5                         # env 2 is outside the track: it ends in this step
    mod.env_step(env, np.zeros((6, 1)))
    assert env.calls == helpers.isaac_lab_order(decimation=2)


def test_ex1_decimation_applies_the_action_before_each_physics_step(mod):
    env = fresh_env(decimation=4)
    mod.env_step(env, np.full((6, 1), 0.3))
    assert env.counts == {"process_action": 1, "apply_action": 4, "physics_step": 4}
    body = [c for c in env.calls if c in ("apply_action", "physics_step")]
    assert body == ["apply_action", "physics_step"] * 4


def test_ex1_reward_scores_the_last_state_of_the_episode(mod):
    """The reward of an environment that ends is computed from its state after the physics, before the reset."""
    env = fresh_env()
    env.state[1] = [3.2, 0.1, 2.0, -0.3]           # leaves the track in this step
    expected_state = env.state.copy()
    for _ in range(env.decimation):
        expected_state = helpers.physics_step(expected_state, np.full(6, 50.0), env.physics_dt)
    _, reward, terminated, truncated, _ = mod.env_step(env, np.full((6, 1), 0.5))
    assert terminated[1] and not truncated[1]
    x, th, xd, thd = expected_state[1]
    w = {k: wt for k, (_, wt) in helpers.REWARDS.items()}
    raw = {"alive": 0.0, "terminating": 1.0, "pole_pos": helpers.wrap_to_pi(th) ** 2, "cart_vel": abs(xd),
           "pole_vel": abs(thd)}
    assert reward[1] == pytest.approx(sum(w[k] * raw[k] for k in raw) / 60.0, rel=1e-12, abs=1e-15)


def test_ex1_observation_after_a_reset_is_the_new_start(mod):
    env = fresh_env()
    env.state[4, 0] = -3.5
    obs, *_ = mod.env_step(env, np.zeros((6, 1)))
    assert env.episode_length[4] == 0
    assert np.array_equal(obs[4], env.state[4])
    assert abs(obs[4, 0]) <= helpers.RESET_RANGE[0]            # a fresh start, not the state outside the track


def test_ex1_a_reset_leaves_every_other_environment_bitwise_unchanged(mod):
    a, b = fresh_env(seed=11), fresh_env(seed=11)
    b.state[3, 0] = 3.5                                       # only env 3 of copy b ends
    a.state[3, 0] = 0.0
    act = np.random.default_rng(1).uniform(-1, 1, size=(6, 1))
    oa, ra, *_ = mod.env_step(a, act)
    ob, rb, *_ = mod.env_step(b, act)
    keep = np.arange(6) != 3
    assert np.array_equal(oa[keep], ob[keep]) and np.array_equal(ra[keep], rb[keep])
    assert np.array_equal(a.episode_length[keep], b.episode_length[keep])


def test_ex1_time_out_truncates_after_exactly_300_steps(mod):
    """5 s at a control interval of 2 x 1/120 s: the 300th step is truncated, and no step before it."""
    env = fresh_env(n=4)
    env.state[:] = 0.01 * np.random.default_rng(2).standard_normal((4, 4))
    for step in range(1, 301):
        _, _, terminated, truncated, _ = mod.env_step(env, helpers.scripted_balancer(env))
        assert not terminated.any()
        assert truncated.all() == (step == 300), step
    assert (env.episode_length == 0).all()


@pytest.mark.oracle("isaaclab")
def test_ex1_order_equals_the_isaac_lab_source(mod):
    """The oracle: the call order of ManagerBasedRLEnv.step in the Isaac Lab 3.0.0 source, read with ast."""
    env = fresh_env()
    env.state[0, 0] = 3.5
    mod.env_step(env, np.zeros((6, 1)))
    assert env.calls == helpers.isaac_lab_step_order(decimation=2)


# ---------------------------------------------------------------- Ex 2: the reward ledger
def independent_sum(raw, weights, dt):
    total = 0.0
    n = max(len(v) for v in raw.values())
    for t in range(n):
        step = 0.0
        for k, v in raw.items():
            step += weights.get(k, 0.0) * (v[t] if t < len(v) else 0.0)
        total += step * dt
    return total


def test_ex2_ledger_equals_a_step_by_step_sum(mod):
    for name, raw in helpers.so101_behaviors().items():
        out = mod.ledger(raw, helpers.SO101_WEIGHTS, helpers.SO101_STEP_DT)
        assert out["total"] == pytest.approx(independent_sum(raw, helpers.SO101_WEIGHTS, helpers.SO101_STEP_DT),
                                             rel=1e-12, abs=1e-12), name
        assert out["total"] == pytest.approx(sum(v for k, v in out.items() if k != "total"), rel=1e-12, abs=1e-12)


def test_ex2_ledger_of_a_balanced_episode_equals_the_reward_manager(mod):
    """One cart-pole episode under the scripted balancer: the ledger of the raw terms equals the summed rewards,
    and the logged rates equal the log of the reward manager (episodic sum / 5 s)."""
    env = fresh_env(n=1)
    env.state[:] = [[0.2, 0.05, 0.0, 0.0]]
    weights = {k: w for k, (_, w) in env.rewards.items()}
    raw = {k: [] for k in weights}
    total = 0.0
    for _ in range(env.max_episode_length):
        _, r, _, _, extras = mod.env_step(env, helpers.scripted_balancer(env))
        for i, k in enumerate(env.term_names):
            raw[k].append(env.step_reward[0, i] / weights[k])
        total += r[0]
    out = mod.ledger({k: np.array(v) for k, v in raw.items()}, weights, env.step_dt)
    assert out["total"] == pytest.approx(total, rel=1e-12)
    rates = mod.logged_rates(out, env.episode_length_s)
    for k, v in rates.items():
        assert v == pytest.approx(extras["log"][f"Episode_Reward/{k}"], rel=1e-9, abs=1e-12)
    assert mod.return_from_rates(rates, env.episode_length_s) == pytest.approx(total, rel=1e-12)


def test_ex2_the_reference_log_implies_its_mean_reward(mod):
    """LAB isaac-lab-basics/07: logged alive 1.0, pole_pos -0.0074, cart_vel -0.0032, pole_vel -0.0014 for 5 s
    episodes. The implied return is 5 x 0.988 = 4.94. The best case (alive only) is 5.0."""
    rates = {"alive": 1.0, "terminating": 0.0, "pole_pos": -0.0074, "cart_vel": -0.0032, "pole_vel": -0.0014}
    assert mod.return_from_rates(rates, 5.0) == pytest.approx(4.94, abs=1e-12)
    assert mod.return_from_rates({"alive": 1.0}, 5.0) == pytest.approx(5.0, abs=1e-12)


def test_ex2_an_early_ending_lowers_the_logged_alive_rate(mod):
    """The log divides by the maximum episode length: 29 alive steps of 1/60 s give 29 / 60 / 5 = 0.0967."""
    raw = {"alive": np.r_[np.ones(29), 0.0], "terminating": np.r_[np.zeros(29), 1.0]}
    rates = mod.logged_rates(mod.ledger(raw, {"alive": 1.0, "terminating": -2.0}, 1 / 60), 5.0)
    assert rates["alive"] == pytest.approx(29 / 60 / 5, rel=1e-12)
    assert rates["terminating"] == pytest.approx(-2 / 60 / 5, rel=1e-12)


def test_ex2_one_weight_decides_between_placing_and_hovering(mod):
    b = helpers.so101_behaviors()
    w = dict(helpers.SO101_WEIGHTS)
    dt = helpers.SO101_STEP_DT

    def total(beh, weights):
        return mod.ledger(b[beh], weights, dt)["total"]

    assert total("place", w) > total("hover", w) > total("idle", w) > total("drop", w)
    w_star = mod.break_even_weight(b["place"], b["hover"], w, "held_goal", dt)
    assert w_star > w["held_goal"]
    at = dict(w, held_goal=w_star)
    assert total("hover", at) == pytest.approx(total("place", at), rel=1e-12)
    assert total("hover", dict(w, held_goal=1.1 * w_star)) > total("place", dict(w, held_goal=1.1 * w_star))
    assert total("hover", dict(w, held_goal=0.9 * w_star)) < total("place", dict(w, held_goal=0.9 * w_star))
    assert mod.break_even_weight(b["idle"], b["idle"], w, "held_goal", dt) == math.inf


# ---------------------------------------------------------------- Ex 3: time-outs and the advantage
def test_ex3_lambda_one_gives_the_discounted_return(mod, rng):
    r = rng.normal(size=12)
    v = rng.normal(size=12)
    term = np.zeros(12, dtype=bool)
    term[-1] = True
    _, ret = mod.advantages(r, v, term, np.zeros(12, dtype=bool), 0.0, GAMMA, 1.0, "terminal")
    expected = [sum(GAMMA ** (j - t) * r[j] for j in range(t, 12)) for t in range(12)]
    assert np.allclose(ret, expected, rtol=0, atol=1e-12)


def test_ex3_one_segment_equals_ppo_reference(mod, rng):
    """Without an episode end all three rules agree with the GAE of reinforcement_learning/rl/ppo_reference.py."""
    import torch
    sys.path.insert(0, str(course.REPO / "reinforcement_learning"))
    from rl import ppo_reference
    r, v, last = rng.normal(size=20), rng.normal(size=20), float(rng.normal())
    ref = ppo_reference.gae(torch.tensor(r, dtype=torch.float32), torch.tensor(v, dtype=torch.float32), last,
                            GAMMA, LAM).numpy()
    no = np.zeros(20, dtype=bool)
    for mode in ("terminal", "final", "pre_step"):
        adv, _ = mod.advantages(r, v, no, no, last, GAMMA, LAM, mode, final_values=np.zeros(20))
        assert np.allclose(adv, ref, rtol=0, atol=2e-5), mode


def test_ex3_the_rules_differ_by_a_closed_form_at_the_time_out(mod, rng):
    """rsl_rl bootstraps with V(s_t) instead of V(final). The difference at the time-out step t0 is
    gamma (V(s_t0) - V_final), and lambda carries it back by (gamma lambda)^(t0 - t).
    If the task also ends at t0, "final" adds nothing there (as "terminal"), and rsl_rl still adds gamma V(s_t0)."""
    T, t0 = 15, 9
    r, v = rng.normal(size=T), rng.normal(size=T)
    term = np.zeros(T, dtype=bool)
    trunc = np.zeros(T, dtype=bool)
    trunc[t0] = True
    final = rng.normal(size=T)
    a_final, _ = mod.advantages(r, v, term, trunc, 0.3, GAMMA, LAM, "final", final_values=final)
    a_rsl, _ = mod.advantages(r, v, term, trunc, 0.3, GAMMA, LAM, "pre_step")
    a_term, _ = mod.advantages(r, v, term, trunc, 0.3, GAMMA, LAM, "terminal")
    for t in range(T):
        k = (GAMMA * LAM) ** (t0 - t) if t <= t0 else 0.0
        assert a_rsl[t] - a_final[t] == pytest.approx(k * GAMMA * (v[t0] - final[t0]), abs=1e-12)
        assert a_final[t] - a_term[t] == pytest.approx(k * GAMMA * final[t0], abs=1e-12)
    term[t0] = True                                           # the same step also ends by the task
    a_final, _ = mod.advantages(r, v, term, trunc, 0.3, GAMMA, LAM, "final", final_values=final)
    a_rsl, _ = mod.advantages(r, v, term, trunc, 0.3, GAMMA, LAM, "pre_step")
    a_term, _ = mod.advantages(r, v, term, trunc, 0.3, GAMMA, LAM, "terminal")
    assert np.allclose(a_final, a_term, rtol=0, atol=1e-12)
    for t in range(T):
        k = (GAMMA * LAM) ** (t0 - t) if t <= t0 else 0.0
        assert a_rsl[t] - a_term[t] == pytest.approx(k * GAMMA * v[t0], abs=1e-12)


def test_ex3_a_constant_chain_without_the_bootstrap_has_a_clock(mod):
    """Reward 1 every step, episodes end only by a time-out after L = 100 steps, gamma = 0.99, lambda = 1.
    With the bootstrap (V = 100 = r / (1 - gamma)) every return target is 100. Without it the target at step k is
    (1 - gamma^(L - k)) / (1 - gamma): it depends on a clock that the observation does not hold."""
    L = 100
    c = helpers.chain_rollout(3 * L, L)
    v = np.full(3 * L, 100.0)
    for mode in ("final", "pre_step"):
        _, ret = mod.advantages(c["rewards"], v, c["terminated"], c["truncated"], 100.0, GAMMA, 1.0, mode,
                                final_values=v)
        assert np.allclose(ret, 100.0, rtol=0, atol=1e-9), mode
    _, ret = mod.advantages(c["rewards"], v, c["terminated"], c["truncated"], 100.0, GAMMA, 1.0, "terminal")
    assert np.allclose(ret, (1 - GAMMA ** (L - c["k"])) / (1 - GAMMA), rtol=0, atol=1e-9)


@pytest.mark.oracle("isaaclab")
def test_ex3_rsl_rl_rule_equals_rsl_rl(mod, rng):
    """The oracle: PPO.process_env_step and PPO.compute_returns of rsl_rl 5.5.1 on the same rollout (float32)."""
    T, N = 9, 6
    r, v, last = rng.normal(size=(T, N)), rng.normal(size=(T, N)), rng.normal(size=N)
    term, trunc = rng.random((T, N)) < 0.15, rng.random((T, N)) < 0.15
    term[4, 2] = trunc[4, 2] = True                           # both at once: rsl_rl still bootstraps
    ref = helpers.rsl_rl_returns(r, v, term | trunc, trunc, last, GAMMA, LAM)
    adv, ret = mod.advantages(r, v, term, trunc, last, GAMMA, LAM, "pre_step")
    assert np.allclose(ret, ref["returns"], rtol=0, atol=1e-5)
    assert np.allclose(adv, ref["advantages"], rtol=0, atol=1e-5)


# ---------------------------------------------------------------- Extension: two facts of a training run
def test_ext_episode_steps_of_the_course_tasks(mod):
    """The facts test of this lesson: cart-pole 5 s (LAB basics/07: 300 steps), the SO-101 task 20 s at
    decimation 4 (LAB train-a-robot-arm/04: 600 steps), the Franka cube 3.0 s (NEW isaac-lab-newton: 180 steps)."""
    assert mod.episode_steps(5.0, 1 / 120, 2) == 300
    assert mod.episode_steps(20.0, 1 / 120, 4) == 600
    assert mod.episode_steps(3.0, 1 / 120, 2) == 180


def test_ext_checkpoint_names_and_the_399_pitfall(mod):
    """A run of 400 iterations ends with model_399.pt. The configuration of NEW training-and-playback (3000
    iterations, a checkpoint every 50) never writes model_399.pt."""
    assert mod.checkpoint_names(150, 50) == ["model_0.pt", "model_50.pt", "model_100.pt", "model_149.pt"]
    assert mod.checkpoint_names(400, 50)[-2:] == ["model_350.pt", "model_399.pt"]
    names = mod.checkpoint_names(3000, 50)
    assert "model_399.pt" not in names and names[-1] == "model_2999.pt" and len(names) == 61
    assert mod.checkpoint_names(50, 50) == ["model_0.pt", "model_49.pt"]


@pytest.mark.oracle("isaaclab")
def test_ext_checkpoint_names_equal_the_files_rsl_rl_writes(mod):
    assert mod.checkpoint_names(7, 3) == helpers.rsl_rl_checkpoint_files(7, 3)


@pytest.mark.slow
def test_ext_ppo_learns_what_the_ledger_pays(mod):
    """A short PPO run (our helper, the Isaac Lab cart-pole agent settings, CPU, 200 iterations). With the reference
    weights it beats random actions by more than 15 in return. With alive = -1 the ledger pays for an early ending:
    the episodes of that policy end more than 100 steps earlier. PPO results differ between CPU models, so the test
    compares the two runs and the baseline, not exact numbers (README: the values of the Slurm run)."""
    import torch
    torch.set_num_threads(1)
    ref = helpers.train_ppo(iterations=200, m=mod)
    random_ref = helpers.random_policy_return(m=mod)
    leave = helpers.train_ppo(weights={"alive": -1.0}, iterations=200, m=mod)
    assert ref["eval"]["mean_return"] > random_ref["mean_return"] + 15.0
    assert ref["eval"]["mean_length"] > leave["eval"]["mean_length"] + 100
