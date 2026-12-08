"""Tests of the XSoma lesson. Each test compares our code with a computation that does not use it.

    pixi run --frozen -e pora python -m pytest integrations/xsoma/tests -q

Three kinds of reference:
  - a second derivation (Lagrange equations by automatic differentiation, plain loops, finite differences, NumPy, optax),
  - the upstream repository third_party/xsoma as oracle (its constants, its functions, its figure script),
  - the committed results files (a table in the README must be the output of the code).
The tests that need the submodule skip when it is not checked out.
"""

import ast
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from integrations.xsoma import audit, experiments, repro  # noqa: E402
from integrations.xsoma import imagination as im  # noqa: E402
from integrations.xsoma import toy_task as task  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
UPSTREAM = audit.UPSTREAM
needs_upstream = pytest.mark.skipif(audit.results_root() is None, reason="third_party/xsoma is not checked out")


def upstream_module(name):
    """Loads xsoma.<name> of the submodule.

    pytest imports this test package under the name `xsoma` too. So the function hides our package for the time
    of the import, and puts it back after that.
    """
    def take():
        return {k: sys.modules.pop(k) for k in list(sys.modules) if k == "xsoma" or k.startswith("xsoma.")}

    ours = take()
    sys.path.insert(0, str(UPSTREAM))
    try:
        return importlib.import_module(f"xsoma.{name}")
    except ImportError as error:
        pytest.skip(f"upstream xsoma.{name} does not import here: {error}")
    finally:
        sys.path.remove(str(UPSTREAM))
        take()
        sys.modules.update(ours)


def upstream_figures():
    spec = importlib.util.spec_from_file_location("xsoma_make_figures", UPSTREAM / "tools" / "make_figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ the small task
def test_accelerations_match_lagrange_equations():
    """The closed formulas equal the Euler-Lagrange equations that automatic differentiation derives from the energy."""
    with jax.enable_x64(True):
        def lagrangian(q, qd, length, m_pole):
            x_dot, theta_dot = qd
            vx = x_dot + length * theta_dot * jnp.cos(q[1])
            vy = -length * theta_dot * jnp.sin(q[1])
            kinetic = task.M_CART * x_dot**2 / 2 + m_pole * (vx**2 + vy**2) / 2 + m_pole * length**2 / 3 * theta_dot**2 / 2
            return kinetic - m_pole * task.GRAVITY * length * jnp.cos(q[1])

        def second_derivatives(q, qd, force, length, m_pole):
            mass = jax.hessian(lagrangian, 1)(q, qd, length, m_pole)
            mixed = jax.jacobian(jax.grad(lagrangian, 1), 0)(q, qd, length, m_pole)
            rhs = jnp.array([force, 0.0]) + jax.grad(lagrangian, 0)(q, qd, length, m_pole) - mixed @ qd
            return jnp.linalg.solve(mass, rhs)

        rng = np.random.default_rng(0)
        for _ in range(20):
            v, theta, omega, force = rng.uniform(-2, 2), rng.uniform(-0.6, 0.6), rng.uniform(-3, 3), rng.uniform(-15, 15)
            length, m_pole = rng.uniform(*task.LENGTH), rng.uniform(*task.M_POLE)
            ours = task.accelerations(v, theta, omega, force, length, m_pole)
            ref = second_derivatives(jnp.array([0.0, theta]), jnp.array([v, omega]), force, length, m_pole)
            np.testing.assert_allclose(ours, np.asarray(ref), rtol=1e-10, atol=1e-10)


def test_physics_keeps_the_energy_without_force():
    state = (np.array(0.3), np.array(0.2), np.array(-0.5))
    start = task.energy(state, 0.5, 0.1)
    for _ in range(20000):  # 2 s with a step of 0.1 ms
        state = task.physics(state, 0.0, 0.5, 0.1, substeps=1, h=1e-4)
    assert abs(task.energy(state, 0.5, 0.1) - start) < 2e-4 * abs(start)


def test_context_scaling_has_an_inverse():
    rng = np.random.default_rng(1)
    values = rng.uniform(*task.LENGTH, 9), rng.uniform(*task.M_POLE, 9), rng.uniform(*task.GAIN, 9)
    xi = task.scale_context(*values)
    assert np.all(np.abs(xi) <= 1.0)
    np.testing.assert_allclose(task.unscale_context(xi), values, rtol=1e-12)


def test_hand_controller_passes_the_target_and_no_action_falls():
    hand = task.evaluate(task.hand_controller, n=256, seed=1)
    zero = task.evaluate(lambda obs: np.zeros(obs.shape[0]), n=256, seed=1)
    assert hand["tracking"] >= experiments.TARGET["tracking"] and hand["success"] >= experiments.TARGET["success"]
    assert zero["success"] == 0.0 and zero["tracking"] < 0.2


def test_simulator_and_imagination_use_one_reward():
    """The record of a simulator step holds the reward that the JAX path computes for the same step."""
    sim = task.ToySim(64, 3, pushes=False)
    rng = np.random.default_rng(3)
    for _ in range(5):
        rec = sim.step(rng.normal(size=64))
    terms = task.reward_terms(tuple(jnp.asarray(rec["s1"])), jnp.asarray(rec["a"]), jnp.asarray(rec["a_last"]), jnp.asarray(rec["cmd"]), xp=jnp)
    np.testing.assert_allclose(np.asarray(task.reward(terms)), rec["reward"], rtol=2e-5, atol=1e-6)
    new = im.physics_dynamics(tuple(jnp.asarray(rec["s"], jnp.float32)), jnp.asarray(rec["a"], jnp.float32), jnp.asarray(rec["xi"], jnp.float32))
    np.testing.assert_allclose(np.stack([np.asarray(x) for x in new]), rec["s1"], rtol=1e-4, atol=1e-5)


# ------------------------------------------------------------------ the world model
def test_drift_weight_is_exact_for_a_constant_acceleration():
    for n in (1, 2, 4, 8):
        h, v0, acc = 0.005, 0.7, -3.0
        v, x = v0, 0.0
        for _ in range(n):  # n semi-implicit steps
            v = v + h * acc
            x = x + h * v
        w = im.drift_weight(n)
        assert x == pytest.approx(n * h * ((1 - w) * v0 + w * v), rel=1e-12)
    assert im.DRIFT_W == im.drift_weight(task.DECIMATION)


@needs_upstream
def test_drift_weight_equals_the_upstream_constant():
    assert im.DRIFT_W == upstream_module("nets").DRIFT_W


def test_targets_and_integration_are_inverse():
    rng = np.random.default_rng(2)
    state = tuple(jnp.asarray(rng.normal(size=(3, 50)), jnp.float32))
    new = tuple(jnp.asarray(rng.normal(size=(3, 50)), jnp.float32))
    back = im.wm_integrate(state, im.wm_targets(state, new))
    np.testing.assert_allclose(np.stack(back), np.stack(new), atol=2e-6)


def test_running_statistics_match_numpy():
    rng = np.random.default_rng(4)
    parts = [rng.normal(2.0, 3.0, (n, 5)).astype(np.float32) for n in (7, 40, 1)]
    st = im.norm_init(5)
    st = {"mean": st["mean"], "var": st["var"], "count": st["count"]}
    for part in parts:
        st = im.norm_update(st, jnp.asarray(part))
    data = np.concatenate(parts)
    np.testing.assert_allclose(st["mean"], data.mean(0), rtol=1e-5)
    np.testing.assert_allclose(st["var"], data.var(0), rtol=1e-4)


@needs_upstream
def test_running_statistics_and_clip_match_upstream():
    nets, optim = upstream_module("nets"), upstream_module("optim")
    rng = np.random.default_rng(5)
    ours, theirs = im.norm_init(4), nets.rn_init(4)
    for n in (16, 3):
        x = jnp.asarray(rng.normal(size=(n, 4)), jnp.float32)
        ours, theirs = im.norm_update(ours, x), nets.rn_update(theirs, x)
    for key in ("mean", "var", "count"):
        np.testing.assert_allclose(ours[key], theirs[key], rtol=1e-6)
    grads = {"a": jnp.asarray(rng.normal(size=(3, 4)), jnp.float32), "b": jnp.asarray(rng.normal(size=5), jnp.float32)}
    for limit in (0.1, 100.0):
        (g1, n1), (g2, n2) = im.clip_by_global_norm(grads, limit), optim.clip_by_global_norm(grads, limit)
        np.testing.assert_allclose(n1, n2, rtol=1e-6)
        np.testing.assert_allclose(g1["a"], g2["a"], rtol=1e-6)


def test_adam_matches_optax():
    optax = pytest.importorskip("optax")
    rng = np.random.default_rng(6)
    params = {"w": jnp.asarray(rng.normal(size=(3, 2)), jnp.float32)}
    opt = optax.adam(1e-2, b1=0.9, b2=0.95)
    ours, state, ref, ref_state = params, im.adam_init(params), params, opt.init(params)
    for _ in range(6):
        grads = {"w": jnp.asarray(rng.normal(size=(3, 2)), jnp.float32)}
        ours, state = im.adam_step(ours, grads, state, 1e-2, b2=0.95)
        updates, ref_state = opt.update(grads, ref_state)
        ref = optax.apply_updates(ref, updates)
    np.testing.assert_allclose(ours["w"], ref["w"], rtol=1e-5, atol=1e-7)


def test_buffer_window_mask_stops_at_a_cut():
    buf = im.Buffer(6, 1)
    for t in range(6):
        buf.add({"s": np.full((3, 1), t), "s1": np.full((3, 1), t + 1), "a": [0.0], "a_last": [0.0], "cmd": [0.0], "t": [t],
                 "xi": np.zeros((1, 3)), "cut": [t == 2]})
    win = buf.sample_windows(np.random.default_rng(0), 64, 4)
    first = win["s"][0].astype(int)  # the time of the first step of each window
    for start, mask in zip(first, win["mask"]):
        want = [1.0 if start + k <= 2 or start > 2 else 0.0 for k in range(4)]  # steps after the cut at t = 2 do not count
        assert list(mask) == want
    assert set(first) == {0, 1, 2}


# ------------------------------------------------------------------ imagination: equation 1
def test_return_matches_a_plain_loop():
    rng = np.random.default_rng(7)
    rewards = rng.normal(size=(12, 5)).astype(np.float32)
    falls = (rng.uniform(size=(12, 5)) < 0.15).astype(np.float32)
    want = np.zeros(5)
    for b in range(5):
        alive = 1.0  # c_0 = 1
        for t in range(12):
            want[b] += 0.9**t * alive * rewards[t, b]
            alive *= 1.0 - falls[t, b]  # c_{t+1} = c_t (1 - d_{t+1})
    np.testing.assert_allclose(im.discounted_return(jnp.asarray(rewards), jnp.asarray(falls), 0.9), want, rtol=1e-5, atol=1e-6)


def test_fall_flag_value_is_exact_and_its_gradient_is_the_sigmoid():
    clearance = jnp.asarray([-0.2, -0.01, 0.01, 0.3])
    tau = 0.05
    for mode in ("straight_through", "none"):
        np.testing.assert_array_equal(im.fall_flag(clearance, tau, mode), [1.0, 1.0, 0.0, 0.0])
    slope = jax.vmap(jax.grad(lambda c: im.fall_flag(c, tau, "straight_through")))(clearance)
    sig = 1.0 / (1.0 + np.exp(np.asarray(clearance) / tau))
    np.testing.assert_allclose(slope, -sig * (1 - sig) / tau, rtol=1e-4)
    assert np.all(np.asarray(jax.vmap(jax.grad(lambda c: im.fall_flag(c, tau, "none")))(clearance)) == 0.0)
    np.testing.assert_allclose(im.fall_flag(clearance, tau, "soft"), sig, rtol=1e-5)


def _setup(batch, horizon, seed=0, fall="soft"):
    cfg = im.Config(horizon=horizon, fall_gradient=fall)
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    pi = im.mlp_init(key, [task.OBS_DIM, 16, 16, 1], last_scale=1.0)
    start = {"s": jnp.asarray(rng.uniform(-0.2, 0.2, (3, batch))), "a_last": jnp.zeros(batch), "cmd": jnp.asarray(rng.uniform(-1, 1, batch)),
             "xi": jnp.asarray(rng.uniform(-1, 1, (batch, 3)))}
    noise = jnp.asarray(rng.uniform(-1, 1, (horizon, 2, batch)))
    eps = jnp.asarray(rng.standard_normal((horizon, batch)))
    return cfg, pi, start, noise, eps


def test_pathwise_gradient_matches_finite_differences():
    """With the smooth fall flag the return is a smooth function: its gradient must equal a difference quotient."""
    from jax.flatten_util import ravel_pytree

    with jax.enable_x64(True):
        cfg, pi, start, noise, eps = _setup(8, 12)
        flat, unravel = ravel_pytree(pi)

        def value(x):
            return im.imagine(unravel(x), im.physics_dynamics, start, noise, cfg, eps, 0.3)[0].mean()

        grad = ravel_pytree(im.pathwise_gradient(pi, im.physics_dynamics, start, noise, eps, cfg, 0.3))[0]
        rng = np.random.default_rng(0)
        for _ in range(4):
            direction = jnp.asarray(rng.standard_normal(flat.shape))
            quotient = (value(flat + 1e-6 * direction) - value(flat - 1e-6 * direction)) / 2e-6
            assert float(grad @ direction) == pytest.approx(float(quotient), rel=1e-5, abs=1e-8)


def test_score_function_estimate_agrees_with_the_pathwise_gradient():
    """Two estimates of one gradient: with many rollouts of a smooth problem they point the same way."""
    from jax.flatten_util import ravel_pytree

    cfg, pi, start, noise, eps = _setup(60000, 3, seed=1)
    path = ravel_pytree(im.pathwise_gradient(pi, im.physics_dynamics, start, noise, eps, cfg, 0.3))[0]
    score = ravel_pytree(im.score_function_gradient(pi, im.physics_dynamics, start, noise, eps, cfg, 0.3))[0]
    assert experiments.cosine(np.asarray(path, np.float64), np.asarray(score, np.float64)) > 0.9


def test_score_function_gives_no_gradient_through_the_states():
    """pathwise=False must cut each path through the dynamics: the return itself then has a zero gradient."""
    cfg, pi, start, noise, eps = _setup(16, 6)
    grads = jax.grad(lambda p: im.imagine(p, im.physics_dynamics, start, noise, cfg, eps, 0.3, pathwise=False)[0].mean())(pi)
    assert all(float(jnp.abs(g).max()) == 0.0 for g in jax.tree.leaves(grads))


def test_training_fits_the_world_model_and_updates_the_policy():
    cfg = im.Config(num_envs=64, iterations=130, wm_only_iters=100, ckpt_iters=10, wm_batch=64, pi_batch=64, horizon=16,
                    stale_learners=3, pi_updates=3)
    checkpoints, learner, buffer = im.train(cfg, seed=0)
    losses = [c["wm_loss"] for c in checkpoints]
    assert np.all(np.isfinite(losses)) and losses[9] < 0.5 * losses[0]
    assert buffer.size == cfg.warmup_steps + cfg.iterations  # 162 of the 200 steps that the buffer can hold
    assert int(learner.opt_pi["t"]) == 30 * cfg.pi_updates  # 30 policy iterations, 3 gradients each
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree.leaves(learner.avg))
    rows = im.evaluate_checkpoints(checkpoints[-1:], learner, n=32)
    assert set(experiments.TARGET) <= set(rows[0])


@needs_upstream
def test_defaults_that_follow_upstream_are_the_upstream_defaults():
    """The fields of our Config that the README lists as "same as upstream" equal the defaults in xsoma/train.py."""
    tree = ast.parse((UPSTREAM / "xsoma" / "train.py").read_text())
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "Config")
    theirs = {n.target.id: ast.literal_eval(n.value) for n in cls.body if isinstance(n, ast.AnnAssign) and n.value is not None}
    ours = im.Config()
    same = ("buffer_steps", "warmup_steps", "wm_window", "wm_batches", "horizon", "pi_updates", "pi_clip", "pi_ema", "gamma",
            "action_noise", "det_share", "cmd_fresh")
    for name in same:
        assert getattr(ours, name) == theirs[name], name
    reward = upstream_module("task").RewardCfg()
    assert (task.WEIGHTS["tracking"], task.WEIGHTS["upright"], task.WEIGHTS["alive"]) == (reward.tracking_lin_vel, reward.orientation, reward.alive)
    assert task.DT == pytest.approx(upstream_module("task").DT)


# ------------------------------------------------------------------ the audit of the upstream numbers
def test_first_held_rule():
    assert audit.first_held([0, 1, 1, 0, 1, 1, 1, 1], 3) == 4
    assert audit.first_held([1, 1, 1], 3) == 0
    assert audit.first_held([1, 1, 0, 1, 1], 3) is None
    assert audit.first_held([0, 1], 1) == 1
    assert experiments.first_held([0, 1, 1, 1], 3) == 1


def test_time_to_target_keeps_the_checkpoint_before():
    rows = [{"min": 0.25 * (i + 1), "steps": 100 * (i + 1), "rew_tracking_lin_vel": lin, "rew_tracking_ang_vel": 0.9}
            for i, lin in enumerate([0.2, 0.96, 0.5, 0.97, 0.99, 1.2, 1.3])]
    hit = audit.time_to_target(rows)
    assert hit == {"index": 3, "min": 1.0, "prev_min": 0.75, "steps": 400}
    assert audit.time_to_target(rows, held=1)["min"] == 0.5
    assert audit.time_to_target(rows, held=6) is None


def test_clock_rules(tmp_path):
    xs, hs = tmp_path / "xs", tmp_path / "hs"
    xs.mkdir()
    hs.mkdir()
    (xs / "log.jsonl").write_text("\n".join(json.dumps({"wall_s": 30.0 + t, "train_s": float(t)}) for t in (1, 5, 9)))
    assert audit.checkpoint_seconds(xs, [{"wall_s": 45.0}, {"wall_s": 90.0}]) == [15.0, 60.0]
    assert audit.checkpoint_seconds(xs, [{"wall_s": 45.0, "train_s": 14.5}]) == [14.5]  # a recorded time wins
    # Holosoma: 0.05 s for each iteration, and 20 s of compilation in the first logged interval (iterations 0..99)
    its = np.arange(100, 2600, 100)
    (hs / "train_log.csv").write_text("iteration,total_s\n" + "\n".join(f"{i},{20.0 + 0.05 * (i + 1):.4f}" for i in its))
    seconds = audit.checkpoint_seconds(hs, [{"steps": 1000}, {"steps": 2000}])
    np.testing.assert_allclose(seconds, [0.05 * 1001, 0.05 * 2001], rtol=1e-9)


def test_bootstrap_and_interval_bounds():
    same = audit.bootstrap_speedup([2.0, 2.0, 2.0], [8.0, 8.0], draws=500)
    assert same["low"] == same["high"] == 4.0
    spread = audit.bootstrap_speedup([1.0, 1.2, 0.9, 1.1], [9.0, 10.0, 11.0, 9.5], draws=4000)
    assert spread["low"] < np.mean([9.0, 10.0, 11.0, 9.5]) / np.mean([1.0, 1.2, 0.9, 1.1]) < spread["high"]
    tab = {"a": {"times_min": [1.0, 1.0], "prev_min": [0.75, 0.75]}, "fast_sac": {"times_min": [10.0], "prev_min": [9.75]}}
    bounds = audit.interval_bounds(tab, "a")
    assert bounds == {"low": 9.75, "high": pytest.approx(10.0 / 0.75)}


@needs_upstream
def test_audit_matches_the_upstream_figure_script():
    """Our recomputation and upstream tools/make_figures.py give the same numbers from the same files."""
    theirs = upstream_figures()
    summary = theirs.summarize(theirs.load_results(str(audit.results_root())))
    ours = audit.table(audit.results_root())
    for method in audit.METHODS:
        np.testing.assert_allclose(ours[method]["times_min"], summary[method]["held"], rtol=1e-12)
        np.testing.assert_allclose(ours[method]["steps_to_target"], summary[method]["steps"], rtol=1e-12)
        assert ours[method]["err_v_at_15min"] == pytest.approx(summary[method]["err_v@15.0"], rel=1e-12)
        assert ours[method]["success_at_15min"] == pytest.approx(summary[method]["success@15.0"], rel=1e-12)


@needs_upstream
def test_upstream_readme_table_is_the_output_of_its_script():
    """Each row of the results table in the upstream README is a line that its script prints from the committed files."""
    theirs = upstream_figures()
    printed = theirs.table(theirs.summarize(theirs.load_results(str(audit.results_root())))).splitlines()[2:]
    readme = (UPSTREAM / "README.md").read_text().replace("**", "")
    assert len(printed) == 6
    for line in printed:
        assert line in readme, line


@needs_upstream
def test_each_stated_number_agrees_with_the_files():
    rows = audit.claims(audit.results_root())
    differ = [r["source"] for r in rows if not r["agrees"]]
    # 17 of 18 numbers follow from the files. The one that differs is a sentence, not a row that the script prints.
    assert len(rows) == 18 and differ == ["README line 253"], differ


@needs_upstream
def test_committed_audit_file_is_current():
    path = HERE / "results" / "upstream_audit.json"
    if not path.exists():
        pytest.skip("run: python -m integrations.xsoma.audit")
    saved, fresh = json.loads(path.read_text()), audit.audit(audit.results_root())
    assert saved["table"] == json.loads(json.dumps(fresh["table"]))
    assert saved["firmness"] == json.loads(json.dumps(fresh["firmness"]))
    # README line 89 names 0.25 for each XSoma run. The option files of the 1-GPU runs hold another value.
    assert saved["checkpoint_options"] == fresh["checkpoint_options"]
    assert fresh["checkpoint_options"] == {"xsoma": [0.217], "xsoma_2gpu": [0.25], "xsoma_3gpu": [0.25], "xsoma_4gpu": [0.25]}


# ------------------------------------------------------------------ the results files of our own runs
def test_scrub_removes_absolute_paths():
    line = "[eval] /some/place/runs/1/xsoma/seed0/ckpt/0003.npz 1.0 min: value 3.5 m/s, 2/3 done"
    assert repro.scrub(line) == "[eval] 0003.npz 1.0 min: value 3.5 m/s, 2/3 done"


def test_results_files_hold_no_machine_paths():
    for path in (HERE / "results").glob("*.json"):
        text = path.read_text()
        for word in ("/home/", "/data/", "/scratch/", "/tmp/"):
            assert word not in text, f"{path.name} holds {word}"


def test_learning_results_follow_the_pass_rule():
    """The summary in the results file is what the pass rule gives on the rows of the same file."""
    path = HERE / "results" / "toy_learning.json"
    if not path.exists():
        pytest.skip("run: python -m integrations.xsoma.experiments learning")
    res = json.loads(path.read_text())
    assert res["target"] == experiments.TARGET and res["held"] == experiments.HELD
    for name, variant in res["variants"].items():
        assert variant["changes"] == experiments.VARIANTS[name]
        assert len(variant["runs"]) == len(res["seeds"]) >= 5
        assert variant["summary"] == json.loads(json.dumps(experiments.summarize_variant(variant["runs"])))


def test_readme_tables_are_the_output_of_the_report_script():
    """Each measured table of README.md is the text that report.py makes from the results files."""
    from integrations.xsoma import report

    in_file = report.in_readme((HERE / "README.md").read_text())
    fresh = {name: table for name, table in report.render().items() if table is not None}
    assert set(fresh) <= set(in_file), set(fresh) - set(in_file)
    for name, table in fresh.items():
        assert in_file[name] == table, name
