"""Lesson 10: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python physical_ai/lesson10_rl_environment/run.py                     # our solution
  pixi run --frozen -e pora python physical_ai/lesson10_rl_environment/run.py --target exercise   # your exercise.py
  pixi run --frozen -e pora python physical_ai/lesson10_rl_environment/run.py --quick             # short PPO runs

Parts:
  1. Ex 1: one control step of the toy cart-pole environment with a reset: the call order, the counts, the
     time-out step; the physics against MuJoCo; the order against the Isaac Lab source (if its interpreter exists).
  2. Ex 2: the reward ledger of four scripted SO-101 behaviors, the break-even weight of held_goal, the log of the
     cart-pole reference run and of our balanced episode.
  3. Ex 3: return targets of a constant chain with a time-out, for three rules; the time-unaware fixed point.
  4. Extension: episode steps, checkpoint names (and the files of rsl_rl), two short PPO runs (CPU).
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402

GAMMA, LAM = 0.99, 0.95


def step_part(m, h) -> dict:
    env = h.ToyEnv(num_envs=6, seed=3)
    env.calls.clear()
    env.state[2, 0] = 3.5
    m.env_step(env, np.zeros((6, 1)))
    calls = list(env.calls)
    counts = dict(env.counts)
    env = h.ToyEnv(num_envs=4, seed=3)
    env.state[:] = 0.01 * np.random.default_rng(2).standard_normal((4, 4))
    time_out = None
    for step in range(1, 400):
        _, _, term, trunc, _ = m.env_step(env, h.scripted_balancer(env))
        if trunc.any():
            time_out = step
            break
    import mujoco
    p = h.CARTPOLE
    model = mujoco.MjModel.from_xml_string(h.cartpole_mjcf(p))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(10):
        s = rng.uniform([-1, -0.8, -0.5, -0.8], [1, 0.8, 0.5, 0.8])
        data.qpos[:], data.qvel[:] = s[:2], s[2:]
        ours = s.copy()
        for _ in range(120):
            effort = float(rng.uniform(-450, 450))
            data.ctrl[0] = np.clip(effort, -p.effort_limit, p.effort_limit) - p.damping * data.qvel[0]
            mujoco.mj_step(model, data)
            ours = h.physics_step(ours, effort, 1.0 / 120.0, p)
        worst = max(worst, float(np.max(np.abs(np.concatenate([data.qpos, data.qvel]) - ours))))
    isaac = None
    if course.interpreter("isaaclab") is not None:
        isaac = h.isaac_lab_step_order(decimation=2)
    return {"calls": calls, "counts": counts, "time_out_step": time_out, "max_episode_length": env.max_episode_length,
            "step_dt_s": env.step_dt, "mujoco_max_abs_diff": worst,
            "isaac_lab_order": isaac, "isaac_lab_order_equal": None if isaac is None else isaac == calls}


def ledger_part(m, h) -> dict:
    b = h.so101_behaviors()
    w = dict(h.SO101_WEIGHTS)
    dt = h.SO101_STEP_DT
    default = {k: m.ledger(v, w, dt) for k, v in b.items()}
    w_star = m.break_even_weight(b["place"], b["hover"], w, "held_goal", dt)
    raised_w = dict(w, held_goal=round(1.2 * w_star, 3))
    raised = {k: m.ledger(v, raised_w, dt) for k, v in b.items()}
    steps = {k: int(max(len(x) for x in v.values())) for k, v in b.items()}
    reference = {"alive": 1.0, "terminating": 0.0, "pole_pos": -0.0074, "cart_vel": -0.0032, "pole_vel": -0.0014}
    env = h.ToyEnv(num_envs=1, seed=3)
    env.state[:] = [[0.2, 0.05, 0.0, 0.0]]
    weights = {k: wt for k, (_, wt) in env.rewards.items()}
    raw = {k: [] for k in weights}
    total = 0.0
    log = {}
    for _ in range(env.max_episode_length):
        _, r, _, _, extras = m.env_step(env, h.scripted_balancer(env))
        for i, k in enumerate(env.term_names):
            raw[k].append(env.step_reward[0, i] / weights[k])
        total += float(r[0])
        log = extras.get("log", log)
    balanced = m.ledger({k: np.array(v) for k, v in raw.items()}, weights, env.step_dt)
    early = m.ledger({"alive": np.r_[np.ones(29), 0.0], "terminating": np.r_[np.zeros(29), 1.0]},
                     {"alive": 1.0, "terminating": -2.0}, 1 / 60)
    leave = m.ledger({"alive": np.r_[np.ones(29), 0.0], "terminating": np.r_[np.zeros(29), 1.0]},
                     {"alive": -1.0, "terminating": -2.0}, 1 / 60)
    stay = m.ledger({"alive": np.ones(300)}, {"alive": -1.0}, 1 / 60)
    return {"steps": steps, "default": default, "break_even_held_goal": w_star, "raised_weights": raised_w,
            "raised": raised,
            "reference_log": {"rates": reference, "implied_return": m.return_from_rates(reference, 5.0),
                              "best_case": m.return_from_rates({"alive": 1.0}, 5.0)},
            "balanced_episode": {"return": total, "ledger_total": balanced["total"],
                                 "rates": m.logged_rates(balanced, env.episode_length_s), "env_log": log},
            "early_end_30_steps": {"rates": m.logged_rates(early, 5.0)},
            "alive_minus_one": {"leave_after_30_steps": leave["total"], "balance_300_steps": stay["total"]}}


def timeout_part(m, h) -> dict:
    L = 100
    c = h.chain_rollout(3 * L, L)
    v = np.full(3 * L, 100.0)
    targets = {}
    for mode in ("terminal", "final", "pre_step"):
        _, ret = m.advantages(c["rewards"], v, c["terminated"], c["truncated"], 100.0, GAMMA, 1.0, mode,
                              final_values=v)
        targets[mode] = ret[:L].tolist()
    fixed = {}
    long = h.chain_rollout(20 * L, L)
    for mode in ("terminal", "final", "pre_step"):
        value = 0.0
        for _ in range(3000):
            vv = np.full(20 * L, value)
            _, ret = m.advantages(long["rewards"], vv, long["terminated"], long["truncated"], value, GAMMA, LAM, mode,
                                  final_values=vv)
            new = float(ret.mean())
            if abs(new - value) < 1e-10:
                value = new
                break
            value = new
        fixed[mode] = value
    return {"L": L, "gamma": GAMMA, "lam_targets": 1.0, "targets_first_episode": targets,
            "target_at_k0": {k: t[0] for k, t in targets.items()},
            "target_at_last_step": {k: t[-1] for k, t in targets.items()},
            "fixed_point_time_unaware": fixed, "lam_fixed_point": LAM, "true_value": 1.0 / (1.0 - GAMMA)}


def extension_part(m, h, quick: bool) -> tuple[dict, dict]:
    out = {"episode_steps": {"cartpole_5s": m.episode_steps(5.0, 1 / 120, 2),
                             "so101_20s": m.episode_steps(20.0, 1 / 120, 4),
                             "franka_cube_3s": m.episode_steps(3.0, 1 / 120, 2)},
           "checkpoints": {"400_50_last": m.checkpoint_names(400, 50)[-1],
                           "3000_50_count": len(m.checkpoint_names(3000, 50)),
                           "3000_50_has_399": "model_399.pt" in m.checkpoint_names(3000, 50),
                           "3000_50_last": m.checkpoint_names(3000, 50)[-1],
                           "150_50": m.checkpoint_names(150, 50)}}
    if course.interpreter("isaaclab") is not None:
        files = h.rsl_rl_checkpoint_files(7, 3)
        out["checkpoints"]["rsl_rl_7_3"] = files
        out["checkpoints"]["rsl_rl_7_3_equal"] = files == m.checkpoint_names(7, 3)
    import torch
    torch.set_num_threads(1)
    iterations = 30 if quick else 200
    runs = {"reference weights": h.train_ppo(iterations=iterations, m=m),
            "alive = -1": h.train_ppo(weights={"alive": -1.0}, iterations=iterations, m=m)}
    out["ppo"] = {"iterations": iterations, "num_envs": 64, "steps_per_env": 16,
                  "reference": runs["reference weights"]["eval"], "alive_minus_one": runs["alive = -1"]["eval"],
                  "random_reference": h.random_policy_return(m=m),
                  "random_alive_minus_one": h.random_policy_return(m=m, weights={"alive": -1.0}),
                  "torch": torch.__version__}
    return out, runs


def main() -> None:
    args = course.run_parser(__doc__).parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE, quick=args.quick, target=target)

    step = step_part(m, h)
    ledger = ledger_part(m, h)
    timeouts = timeout_part(m, h)
    extension, runs = extension_part(m, h, args.quick)
    results = {"step": step, "ledger": ledger, "timeouts": timeouts, "extension": extension}
    sources = {
        "step": "env_step() on helpers.ToyEnv with env 2 outside the track; tests test_ex1_*; the Isaac Lab order "
                "read with ast from isaaclab/envs/manager_based_rl_env.py (test_ex1_order_equals_the_isaac_lab_source)",
        "step.mujoco_max_abs_diff": "helpers.physics_step against MuJoCo's Euler integrator, 10 x 1 s; "
                                    "test test_helper_cartpole_equals_mujoco",
        "ledger.default": "ledger() of helpers.so101_behaviors() with the weights of LAB train-a-robot-arm/05, "
                          "dt 1/30 s; test test_ex2_ledger_equals_a_step_by_step_sum",
        "ledger.break_even_held_goal": "break_even_weight(); test test_ex2_one_weight_decides_between_placing_and_"
                                       "hovering",
        "ledger.reference_log": "the logged terms of LAB isaac-lab-basics/07; test "
                                "test_ex2_the_reference_log_implies_its_mean_reward",
        "ledger.balanced_episode": "one cart-pole episode under the LQR balancer; test "
                                   "test_ex2_ledger_of_a_balanced_episode_equals_the_reward_manager",
        "timeouts": "advantages() on helpers.chain_rollout (reward 1, time-out after 100 steps, gamma 0.99); test "
                    "test_ex3_a_constant_chain_without_the_bootstrap_has_a_clock",
        "timeouts.fixed_point_time_unaware": "iteration v <- mean(return targets) with lambda 0.95 over 20 episodes",
        "extension.episode_steps": "episode_steps(); test test_ext_episode_steps_of_the_course_tasks",
        "extension.checkpoints": "checkpoint_names() and rsl_rl 5.5.1 OnPolicyRunner on a dummy environment; tests "
                                 "test_ext_checkpoint_names_*",
        "extension.ppo": "helpers.train_ppo (ours, the Isaac Lab cart-pole agent settings, CPU, seed 42), evaluated "
                         "on 64 episodes with seed 7; test test_ext_ppo_learns_what_the_ledger_pays",
    }
    import mujoco
    import torch
    versions = {"numpy": np.__version__, "mujoco": mujoco.__version__, "torch": torch.__version__}
    path = course.write_results(HERE, results, sources, target=target, quick=args.quick, device="cpu",
                                versions=versions)

    h.plot_step_order(step["calls"], out / "lesson10_step_order.png",
                      "one control step (decimation 2, one environment ends): the order of the calls")
    h.plot_ledger(ledger["default"], out / "lesson10_ledger.png",
                  "SO-101 teacher weights: the return of four scripted episodes")
    h.plot_ledger(ledger["raised"], out / "lesson10_ledger_raised.png",
                  f"held_goal weight {ledger['raised_weights']['held_goal']}: hovering pays more than placing")
    k = np.arange(timeouts["L"])
    h.plot_timeouts({mode: np.array(t) for mode, t in timeouts["targets_first_episode"].items()}, k,
                    timeouts["true_value"], out / "lesson10_timeouts.png",
                    "return targets inside one episode (reward 1, time-out after 100 steps, lambda 1)")
    h.plot_ppo(runs, out / "lesson10_ppo.png")

    print(f"wrote {path.relative_to(course.REPO)} and 5 figures in {out.relative_to(course.REPO)}/")
    print(f"  step calls: {step['calls']}")
    print(f"  time-out at step {step['time_out_step']}, MuJoCo max diff {step['mujoco_max_abs_diff']:.2e}, "
          f"Isaac Lab order equal: {step['isaac_lab_order_equal']}")
    for name, row in ledger["default"].items():
        print(f"  {name:6} total {row['total']:8.3f}   raised {ledger['raised'][name]['total']:8.3f}")
    print(f"  break-even held_goal weight {ledger['break_even_held_goal']:.4f}")
    print(f"  reference log implies {ledger['reference_log']['implied_return']:.4f}; balanced episode return "
          f"{ledger['balanced_episode']['return']:.4f}")
    print(f"  time-unaware fixed points {timeouts['fixed_point_time_unaware']}")
    print(f"  PPO: {extension['ppo']['reference']} / {extension['ppo']['alive_minus_one']}")


if __name__ == "__main__":
    main()
