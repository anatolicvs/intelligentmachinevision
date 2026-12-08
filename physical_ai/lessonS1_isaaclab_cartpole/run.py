"""Stretch lesson S1: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python physical_ai/lessonS1_isaaclab_cartpole/run.py                    # our solution
  pixi run --frozen -e pora python physical_ai/lessonS1_isaaclab_cartpole/run.py --target exercise  # your exercise.py
  pixi run --frozen -e pora python physical_ai/lessonS1_isaaclab_cartpole/run.py --quick            # fewer states
  pixi run --frozen -e pora python physical_ai/lessonS1_isaaclab_cartpole/run.py --gpu              # the GPU records
  pixi run --frozen -e pora python physical_ai/lessonS1_isaaclab_cartpole/run.py --cite             # refs.toml check

Parts (CPU, results.json):
  1. Ex 1: the closed-form accelerations against MuJoCo 4.0.1 and against Newton on the Isaac Lab asset; the
     energy of the free cart-pole over 2 s.
  2. Ex 2: the control step against MuJoCo's implicitfast integrator, and against every transition that the GPU
     job recorded in Isaac Lab (implicit and explicit damping).
  3. Ex 3: the ledger of a perfect episode, the reference log of the NVIDIA page, and Isaac Lab's own step rewards
     and episode logs.
  4. The second check of the trained policy: its actor runs in the closed-form model (Ex 2) from the start states
     of the Isaac Lab rollout; both sides judge the same 1024 episodes.
--gpu (results_gpu.json): the training runs of slurms/physical_ai_cartpole.sh (curves, times, seeds) and the
     Isaac Lab rollouts of each trained policy, a zero action and a random action.
The GPU job writes its records to $IMV_DATA/physical_ai/lessonS1/. Parts that need them are left out without them.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(next(d for d in HERE.parents if (d / "physical_ai" / "course.py").is_file())))
sys.path.insert(0, str(HERE))
from physical_ai import course  # noqa: E402

import helpers as h  # noqa: E402

REFERENCE = {   # LAB basics/07, the terminal output of the reference run after 150 iterations
    "mean_reward": 4.94, "mean_episode_length": 300.0, "training_time_s": 12.67, "pole_pos": -0.0074,
    "cart_vel": -0.0032, "pole_vel": -0.0014, "action_std": 0.08, "short": {"num_envs": 64, "iterations": 50},
    "full": {"num_envs": 4096, "iterations": 150}, "steps_per_rollout": 16,
}


# ----------------------------------------------------------------------------------------------- Ex 1


def mujoco_accelerations(p, states, forces):
    import mujoco
    model = mujoco.MjModel.from_xml_string(h.cartpole_mjcf(p))
    data = mujoco.MjData(model)
    out = np.zeros((len(states), 2))
    for i, (s, f) in enumerate(zip(states, forces)):
        data.qpos[:] = s[:2]
        data.qvel[:] = s[2:]
        data.qfrc_applied[:] = (f, 0.0)
        mujoco.mj_forward(model, data)
        out[i] = data.qacc
    return out


def newton_probe(states: list) -> dict | None:
    """Accelerations of the Isaac Lab asset in Newton 1.6.1 (Featherstone, CPU), through the Isaac Lab venv."""
    py = course.interpreter("isaaclab")
    if py is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        usd = pathlib.Path(tmp) / "cartpole.usda"
        side = str(HERE / "isaaclab_side.py")
        env = course.child_env(gpu=False)
        subprocess.run(py + [side, "asset", "--usd-out", str(usd), "--out", str(pathlib.Path(tmp) / "a.json")],
                       check=True, capture_output=True, text=True, env=env, timeout=600)
        proc = subprocess.run(py + [side, "probe", "--usd", str(usd), "--states", json.dumps(states)],
                              check=True, capture_output=True, text=True, env=env, timeout=600)
    return json.loads([line for line in proc.stdout.splitlines() if line.startswith("{")][-1])


def energy(s, p):
    """Kinetic plus potential energy of the free cart-pole (no damping, no force)."""
    big_m, m, l, inertia, g = p["cart_mass"], p["pole_mass"], p["com"], p["pole_inertia"], p["g"]
    x_d, th, th_d = s[..., 2], s[..., 1], s[..., 3]
    kinetic = 0.5 * (big_m + m) * x_d ** 2 - m * l * np.cos(th) * x_d * th_d + 0.5 * (inertia + m * l * l) * th_d ** 2
    return kinetic + m * g * l * np.cos(th)


def rk4_free(m, s0, p, h_step: float, steps: int):
    def f(s):
        acc = m.accelerations(s, np.zeros(s.shape[:-1]), p)
        return np.concatenate([s[..., 2:], acc], axis=-1)
    s = np.array(s0, dtype=np.float64)
    for _ in range(steps):
        k1 = f(s)
        k2 = f(s + 0.5 * h_step * k1)
        k3 = f(s + 0.5 * h_step * k2)
        k4 = f(s + h_step * k3)
        s = s + h_step / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s


def part_ex1(m, p, rng, quick: bool, figdir: pathlib.Path) -> dict:
    theta = np.linspace(-np.pi, np.pi, 121)
    rest = np.stack([np.zeros_like(theta), theta, np.zeros_like(theta), np.zeros_like(theta)], axis=1)
    closed = m.accelerations(rest, np.zeros_like(theta), p)
    muj = mujoco_accelerations(p, rest, np.zeros_like(theta))
    n = 200 if quick else 2000
    states = np.stack([rng.uniform(-3, 3, n), rng.uniform(-np.pi, np.pi, n), rng.uniform(-5, 5, n),
                       rng.uniform(-10, 10, n)], axis=1)
    forces = rng.uniform(-400, 400, n)
    err = np.abs(m.accelerations(states, forces, p) - mujoco_accelerations(p, states, forces))
    probe = ((0.1, 0.3, 0, 0, 0), (0.5, -0.4, 0.3, 1.2, 20), (-1, 1.2, -0.8, -2, -150), (0.2, 3, 0, 0.5, 0),
             (-0.3, -2, 0, 0, 0))                 # x, theta, x_dot, theta_dot, cart force
    probe_states = [[[float(x), float(th)], [float(xd), float(thd)], float(f)] for x, th, xd, thd, f in probe]
    newton = None if quick else newton_probe(probe_states)
    curve = {"theta": theta, "closed_form": closed[:, 1], "mujoco": muj[:, 1]}
    out = {"mujoco_rest_curve_max_abs_error": float(np.abs(closed - muj).max()),
           "mujoco_random": {"states": n, "max_abs_error_x_ddot": float(err[:, 0].max()),
                             "max_abs_error_theta_ddot": float(err[:, 1].max())},
           "upright_rest": [float(v) for v in m.accelerations([0.0, 0.0, 0.0, 0.0], 0.0, p)],
           "theta_0_3_rest": [round(float(v), 6) for v in m.accelerations([0.0, 0.3, 0.0, 0.0], 0.0, p)]}
    if newton is not None:
        ours = np.array([m.accelerations([q[0], q[1], qd[0], qd[1]], f, p) for q, qd, f in newton["states"]])
        theirs = np.array(newton["accel"])
        out["newton"] = {"version": newton["newton"], "states": len(theirs), "h": newton["h"],
                         "masses": newton["body_mass"], "pole_com": newton["body_com"][2],
                         "pole_inertia_diag": [newton["body_inertia"][2][i][i] for i in range(3)],
                         "max_rel_error": float(np.max(np.abs(ours - theirs) / (1.0 + np.abs(ours)))),
                         "accel": theirs.tolist()}
        curve["newton_theta"] = [s[0][1] for s in newton["states"] if s[1] == [0.0, 0.0] and s[2] == 0.0]
        curve["newton"] = [a[1] for s, a in zip(newton["states"], newton["accel"]) if s[1] == [0.0, 0.0] and s[2] == 0.0]
    s0 = np.array([[0.0, 0.5, 0.0, 0.0], [0.3, 2.5, -1.0, 3.0]])
    s1 = rk4_free(m, s0, p, 1e-3, 2000)
    e0, e1 = energy(s0, p), energy(s1, p)
    out["energy_rk4"] = {"seconds": 2.0, "h": 1e-3, "rel_drift": float(np.max(np.abs(e1 - e0) / np.abs(e0)))}
    h.plot_accelerations(curve, figdir / "lessonS1_accelerations.png")
    return out


# ----------------------------------------------------------------------------------------------- Ex 2


def mujoco_312_steps(states: np.ndarray, actions: np.ndarray) -> dict | None:
    """The same control steps in CPU MuJoCo 3.12.0, the version of the training stack (the Isaac Lab venv)."""
    if course.interpreter("isaaclab") is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        src = pathlib.Path(tmp) / "states.json"
        src.write_text(json.dumps({"states": states.tolist(), "actions": actions.tolist()}))
        code = (f"import json, sys, numpy as np; sys.path[:0] = [{str(HERE)!r}, {str(course.REPO)!r}]; "
                f"import helpers as h, mujoco; d = json.load(open({str(src)!r})); "
                f"out = h.mujoco_control_steps(h.params(), np.array(d['states']), np.array(d['actions'])); "
                f"print(json.dumps({{'mujoco': mujoco.__version__, 'next': out.tolist()}}))")
        return course.run_json("isaaclab", code, timeout=900)


def transition_errors(m, p, z, agent: str, implicit: bool) -> np.ndarray:
    pre = z[f"{agent}_pre"].astype(np.float64)
    post = z[f"{agent}_post"].astype(np.float64)
    act = z[f"{agent}_action"].astype(np.float64)
    return np.abs(m.control_step(pre, act, p, implicit_damping=implicit) - post).reshape(-1, 4)


def random_states(rng, n: int, speed: float, spin: float) -> np.ndarray:
    return np.stack([rng.uniform(-3, 3, n), rng.uniform(-np.pi, np.pi, n), rng.uniform(-speed, speed, n),
                     rng.uniform(-spin, spin, n)], axis=1)


def part_ex2(m, p, rng, quick: bool, figdir: pathlib.Path, runs: list[str]) -> dict:
    # 1. The drive below its limit: |cart_damping * x_dot| stays under 400 N in both physics steps.
    n = 200 if quick else 2000
    states = random_states(rng, n, 20.0, 20.0)
    actions = rng.uniform(-10, 10, n)        # up to 1000 N: Isaac Lab applies the action force without a limit
    ref = h.mujoco_control_steps(p, states, actions)
    out = {"mujoco_unsaturated": {
        "states": n, "mujoco": course.versions("mujoco")["mujoco"],
        "max_abs_error_implicit": float(np.abs(m.control_step(states, actions, p) - ref).max()),
        "max_abs_error_explicit": float(np.abs(m.control_step(states, actions, p, implicit_damping=False) - ref).max())}}
    # 2. The drive at its limit: cart speeds up to 80 m/s. MuJoCo 3.12.0 (training stack) against 4.0.1 (pora).
    if not quick:
        n2 = 512
        fast = random_states(rng, n2, 80.0, 20.0)
        acts = rng.uniform(-25, 25, n2)
        ours = m.control_step(fast, acts, p)
        sat = h.drive_saturates(p, fast)
        row = {"states": n2, "saturated_at_start": int(sat.sum()),
               "mujoco_4_max_abs_error": float(np.abs(ours - h.mujoco_control_steps(p, fast, acts)).max())}
        old = mujoco_312_steps(fast, acts)
        if old is not None:
            row["mujoco_3_version"] = old["mujoco"]
            row["mujoco_3_max_abs_error"] = float(np.abs(ours - np.array(old["next"])).max())
        out["mujoco_saturated"] = row
    # 3. Every transition that the GPU job recorded in Isaac Lab.
    rows, hist = {}, {}
    for name in runs:
        npz = h.run_files(name)["npz"]
        if not npz.is_file():
            continue
        z = np.load(npz)
        agents = ("policy", "zero", "random") if name == "full_s42" else ("policy",)
        for agent in agents:
            e_imp = transition_errors(m, p, z, agent, True)
            e_exp = transition_errors(m, p, z, agent, False)
            rows[f"{name}.{agent}"] = {
                "transitions": int(e_imp.shape[0]),
                "drive_saturated": int(h.drive_saturates(p, z[f"{agent}_pre"]).sum()),
                "max_abs_action_force_n": float(np.abs(z[f"{agent}_action"]).max() * p["action_scale"]),
                "max_abs_error_implicit": dict(zip(h.STATE, map(float, e_imp.max(0)))),
                "max_abs_error_explicit": dict(zip(h.STATE, map(float, e_exp.max(0))))}
            if name == "full_s42" and agent == "policy":
                hist = {"implicit": {"x_dot": e_imp[:, 2], "theta_dot": e_imp[:, 3]},
                        "explicit": {"x_dot": e_exp[:, 2], "theta_dot": e_exp[:, 3]}}
    if rows:
        out["isaaclab"] = rows
        out["isaaclab_total"] = {
            "transitions": sum(r["transitions"] for r in rows.values()),
            "drive_saturated": sum(r["drive_saturated"] for r in rows.values()),
            "max_abs_error_implicit": {k: max(r["max_abs_error_implicit"][k] for r in rows.values()) for k in h.STATE},
            "min_of_max_abs_error_explicit_theta_dot": min(r["max_abs_error_explicit"]["theta_dot"]
                                                           for r in rows.values())}
    if hist:
        h.plot_step_error(hist, figdir / "lessonS1_step_error.png")
    return out


# ----------------------------------------------------------------------------------------------- Ex 3


def episodes_by_reset(term, tout):
    """For each step k with resets: the (env, start, end) of every episode that ends at k."""
    steps, n = term.shape
    done = term | tout
    start = np.zeros(n, dtype=int)
    out: dict[int, list[tuple[int, int, int]]] = {}
    for k in range(steps):
        for env in np.flatnonzero(done[k]):
            out.setdefault(k, []).append((int(env), int(start[env]), k))
            start[env] = k + 1
    return out


def ledger_against_logs(m, p, z, logs: dict, agent: str) -> tuple[float, int]:
    """Largest gap between our ledger and Isaac Lab's Episode_Reward logs, and the number of episodes compared.

    At each step with resets, Isaac Lab logs the mean of (episode sum / episode length in s) over the worlds that
    reset at that step. The comparison needs every world of the rollout.
    """
    post = z[f"{agent}_post"].astype(np.float64)
    term, tout = z[f"{agent}_terminated"], z[f"{agent}_time_out"]
    by_reset = episodes_by_reset(term, tout)
    worst, compared = 0.0, 0
    for entry in logs[agent]["reset_logs"]:
        eps = by_reset.get(entry["step"], [])
        books = [m.ledger(post[s:e + 1, env], term[s:e + 1, env], p)["terms"] for env, s, e in eps]
        mine = np.mean([[b[t] for t in h.TERMS] for b in books], axis=0)
        logged = np.array([entry[f"Episode_Reward/{t}"] for t in h.TERMS])
        worst = max(worst, float(np.abs(mine - logged).max()))
        compared += len(eps)
    return worst, compared


def part_ex3(m, p, runs: list[str]) -> dict:
    steps = int(round(p["episode_length_s"] / (p["dt"] * p["decimation"])))
    perfect = m.ledger(np.zeros((steps, 4)), np.zeros(steps, dtype=bool), p)
    terms = {k: REFERENCE[k] for k in ("pole_pos", "cart_vel", "pole_vel")}
    reference_return = p["episode_length_s"] * (1.0 + sum(terms.values()))
    out = {"perfect_episode": perfect,
           "reference_log": {"terms": {"alive": 1.0, **terms}, "return_from_terms": round(reference_return, 4),
                             "logged_mean_reward": REFERENCE["mean_reward"]}}
    rows = {}
    for name in runs:
        files = h.run_files(name)
        if not (files["npz"].is_file() and files["eval"].is_file()):
            continue
        z = np.load(files["npz"])
        logs = h.read_json(files["eval"])
        agents = ("policy", "zero", "random") if name == "full_s42" else ("policy",)
        for agent in agents:
            post = z[f"{agent}_post"].astype(np.float64)
            ours = m.step_terms(post, z[f"{agent}_terminated"], p)
            theirs = z[f"{agent}_step_reward"].astype(np.float64)[..., :5]
            row = {"step_terms_max_abs_error": float(np.abs(ours - theirs).max()), "steps": int(post.shape[0] * post.shape[1])}
            if post.shape[1] == logs["num_envs"]:            # all worlds kept: the episode logs can be compared
                row["logged_terms_max_abs_error"], row["logged_episodes_compared"] = ledger_against_logs(
                    m, p, z, logs, agent)
            rows[f"{name}.{agent}"] = row
    if rows:
        out["isaaclab"] = rows
        out["isaaclab_total"] = {
            "steps": sum(r["steps"] for r in rows.values()),
            "step_terms_max_abs_error": max(r["step_terms_max_abs_error"] for r in rows.values()),
            "logged_episodes_compared": sum(r.get("logged_episodes_compared", 0) for r in rows.values()),
            "logged_terms_max_abs_error": max(r.get("logged_terms_max_abs_error", 0.0) for r in rows.values())}
    return out


# ----------------------------------------------------------------------------------------------- the second check


def part_verdict(m, p, runs: list[str], figdir: pathlib.Path) -> dict:
    step_dt = p["dt"] * p["decimation"]
    out = {}
    panels = []
    styles = {"full": (h.COLORS_RUN["full"], "-"), "short": (h.COLORS_RUN["short"], "-")}
    for name in runs:
        files = h.run_files(name)
        if not files["npz"].is_file():
            continue
        z = np.load(files["npz"])
        w = h.actor_weights(z)
        pre = z["policy_pre"].astype(np.float64)
        term, tout = z["policy_terminated"], z["policy_time_out"]
        t0 = time.time()
        r = h.replay(m, w, pre[0], p)
        seconds = time.time() - t0
        isaac, done_i, first_i = h.first_episode(pre, term, tout, step_dt)
        mine, done_r, first_r = h.first_episode(r["pre"], r["terminated"], r["time_out"], step_dt)
        k = np.arange(pre.shape[0])[:, None]
        both = (k <= first_i[None, :]) & (k <= first_r[None, :])
        gap = np.abs(r["pre"][:, :, 1] - pre[:, :, 1])
        divergence = {f"{t:g}s": float(np.max(np.where(both[int(round(t / step_dt))], gap[int(round(t / step_dt))], 0.0)))
                      for t in (1.0, 2.0, 4.0)}
        out[name] = {"isaaclab": isaac, "replay": mine, "replay_s": round(seconds, 2),
                     "paired": {"both_completed": int((done_i & done_r).sum()),
                                "only_isaaclab": int((done_i & ~done_r).sum()),
                                "only_replay": int((~done_i & done_r).sum()),
                                "both_failed": int((~done_i & ~done_r).sum())},
                     "max_theta_gap_rad": divergence,
                     "numpy_actor_max_abs_error": float(np.abs(h.mlp_forward(w, w["probe_obs"]) - w["probe_action"]).max())}
        run = name.split("_")[0]
        if name.endswith("_s42"):
            color, ls = styles[run]
            alive_i = k <= first_i[None, :]
            alive_r = k <= first_r[None, :]
            panels.append({"theta": pre[:, :, 1], "alive": alive_i, "color": color, "ls": "-",
                           "label": f"{name}: Isaac Lab (GPU)"})
            panels.append({"theta": r["pre"][:, :, 1], "alive": alive_r, "color": color, "ls": "--",
                           "label": f"{name}: closed-form replay (CPU)"})
            if run == "full":
                for agent, color2 in (("zero", h.COLORS_RUN["zero"]), ("random", h.COLORS_RUN["random"])):
                    zpre = z[f"{agent}_pre"].astype(np.float64)
                    _, _, zfirst = h.first_episode(zpre, z[f"{agent}_terminated"], z[f"{agent}_time_out"], step_dt)
                    panels.append({"theta": zpre[:, :, 1], "alive": k[:, :1] <= zfirst[None, :], "color": color2,
                                   "ls": ":", "label": f"{agent} action: Isaac Lab (GPU)"})
    if panels:
        h.plot_verdict(panels, step_dt, figdir / "lessonS1_verdict.png")
    return out


# ----------------------------------------------------------------------------------------------- GPU records


def scalar(report: dict, tag: str):
    s = report["scalars"].get(tag)
    return (np.asarray(s["step"]), np.asarray(s["value"])) if s else (np.zeros(0), np.zeros(0))


def slurm_versions(job: str) -> dict:
    for folder in (pathlib.Path(os.environ.get("IMV_LOGS", "")), course.REPO / "logs"):
        log = folder / f"physical_ai_cartpole_{job}.out"
        if folder.name and log.is_file():
            for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
                if "] versions " in line:
                    pairs = line.split("] versions ", 1)[1].split(", ")
                    return dict(pair.split(" ", 1) for pair in pairs)
    return {}


def part_gpu(p, runs: list[str], figdir: pathlib.Path) -> tuple[dict, dict]:
    step_dt = p["dt"] * p["decimation"]
    out, curves, jobs, gpus = {}, [], set(), set()
    for name in runs:
        files = h.run_files(name)
        if not (files["meta"].is_file() and files["report"].is_file()):
            continue
        meta, report = h.read_json(files["meta"]), h.read_json(files["report"])
        jobs.add(meta["job"])
        gpus.add(meta.get("gpu"))
        steps_per_env = int(report["agent"]["num_steps_per_env"])
        it, reward = scalar(report, "Train/mean_reward")
        _, length = scalar(report, "Train/mean_episode_length")
        n_tenth = max(1, len(reward) // 10)
        full_len = np.flatnonzero(length >= 299.5)
        row = {"seed": meta["seed"], "num_envs": meta["num_envs"], "iterations": meta["iterations"],
               "steps_per_env": steps_per_env,
               "transitions": int(meta["num_envs"] * steps_per_env * meta["iterations"]),
               "job": meta["job"], "wall_s": meta["wall_s"], "training_time_s": h.training_time_s(files["log"]),
               "final": {"mean_reward": float(reward[-1]), "mean_episode_length": float(length[-1]),
                         **{t: float(scalar(report, f"Episode_Reward/{t}")[1][-1]) for t in h.TERMS},
                         "time_out": float(scalar(report, "Episode_Termination/time_out")[1][-1]),
                         "cart_out_of_bounds": float(scalar(report, "Episode_Termination/cart_out_of_bounds")[1][-1]),
                         "action_std": float(scalar(report, "Policy/mean_std")[1][-1])},
               "first_tenth_mean_reward": float(reward[:n_tenth].mean()),
               "last_tenth_mean_reward": float(reward[-n_tenth:].mean()),
               "first_iteration_at_time_limit": int(it[full_len[0]]) if len(full_len) else None}
        low = int(np.argmin(reward))
        row["lowest_return"] = {
            "iteration": int(it[low]), "mean_reward": float(reward[low]), "mean_episode_length": float(length[low]),
            **{f"{t}_per_episode": float(p["episode_length_s"] * scalar(report, f"Episode_Reward/{t}")[1][low])
               for t in ("alive", "pole_pos")}}
        if row["first_iteration_at_time_limit"] is not None:
            row["transitions_at_time_limit"] = int((row["first_iteration_at_time_limit"] + 1) * meta["num_envs"]
                                                   * steps_per_env)
        if files["eval"].is_file() and files["npz"].is_file():
            ev = h.read_json(files["eval"])
            z = np.load(files["npz"])
            row["isaaclab_rollout"] = {"episodes": ev["num_envs"], "seed": ev["seed"], "setup_s": ev["setup_s"]}
            for agent in ("policy", "zero", "random"):
                summary, _, _ = h.first_episode(z[f"{agent}_pre"].astype(np.float64), z[f"{agent}_terminated"],
                                                z[f"{agent}_time_out"], step_dt)
                last = ev[agent]["reset_logs"][-1]
                summary["episode_return_last_step"] = float(
                    p["episode_length_s"] * sum(last[f"Episode_Reward/{t}"] for t in h.TERMS))
                summary["rollout_s"] = ev[agent]["rollout_s"]
                summary["max_abs_force_n"] = ev[agent]["max_abs_force_n"]
                row["isaaclab_rollout"][agent] = summary
        out[name] = row
        curves.append({"name": name, "transitions": (it + 1) * meta["num_envs"] * steps_per_env,
                       "mean_reward": reward, "mean_episode_length": length})
    if curves:
        h.plot_training(curves, {"mean_reward": REFERENCE["mean_reward"], "max_episode_steps": 300},
                        figdir / "lessonS1_training.png")
    full = [r for n, r in out.items() if n.startswith("full")]
    if full:
        out["full_seeds"] = {
            "seeds": [r["seed"] for r in full],
            "final_mean_reward_min": min(r["final"]["mean_reward"] for r in full),
            "final_mean_reward_max": max(r["final"]["mean_reward"] for r in full),
            "final_mean_episode_length_min": min(r["final"]["mean_episode_length"] for r in full),
            "training_time_s_max": max(r["training_time_s"] for r in full),
            "policy_completed_min": min(r["isaaclab_rollout"]["policy"]["completed"] for r in full
                                        if "isaaclab_rollout" in r)}
    extra = {"jobs": sorted(jobs), "gpu": sorted(g for g in gpus if g)}
    return out, extra


def cite() -> int:
    """The rule of `check.py cite` for this lesson (check.py lists only lessonNN folders). Needs the private copy."""
    import tomllib
    from physical_ai import check
    if not course.have_private():
        print("[lessonS1] SKIP: no private copy of the NVIDIA pages")
        return 1
    readme = (HERE / "README.md").read_text(encoding="utf-8")
    bad = 0
    for ref in tomllib.loads((HERE / "refs.toml").read_text(encoding="utf-8"))["ref"]:
        folder = course.path_folder(ref["path"])
        entry = course.page_entry(folder, ref["page"])
        text = course.page_path(folder, ref["page"]).read_text(encoding="utf-8")
        heads = [check.normalized(line.lstrip("#").strip().rstrip("#¶").strip())
                 for line in text.splitlines() if line.startswith("#")]
        problems = [] if check.normalized(ref["section"]) in heads else [f"no heading {ref['section']!r}"]
        for fact in ref["facts"]:
            if check.normalized(fact) not in check.normalized(text):
                problems.append(f"fact {fact!r} not on the page")
            if len(fact.split()) > check.MAX_FACT_WORDS:
                problems.append(f"fact {fact!r} has more than {check.MAX_FACT_WORDS} words")
        if ref["url"] != entry["url"]:
            problems.append(f"url differs from the manifest {entry['url']}")
        if entry["url"] not in readme:
            problems.append("README.md does not give the public URL")
        print(f"[lessonS1] {'OK' if not problems else 'FAIL'} {folder}/{ref['page']} ({ref['used_in']}; "
              f"section {ref['section']!r}; {len(ref['facts'])} facts)")
        for line in problems:
            print("    " + line)
        bad += bool(problems)
    return 1 if bad else 0


def main() -> int:
    parser = course.run_parser(__doc__, gpu=True)
    parser.add_argument("--cite", action="store_true", help="check refs.toml against the private copy and exit")
    args = parser.parse_args()
    if args.cite:
        return cite()
    m = h.load(args.target)
    p = h.params()
    figdir = h.figures_dir(args.quick, args.target)
    runs = h.runs_present()
    if args.gpu:
        rows, extra = part_gpu(p, runs, figdir)
        if not rows:
            print("[lessonS1] no training records below", h.DATA, "- run slurms/physical_ai_cartpole.sh first")
            return 1
        job = extra["jobs"][-1] if extra["jobs"] else ""
        sources = {"runs": "slurms/physical_ai_cartpole.sh: upstream train.py, TensorBoard scalars, "
                           "isaaclab_side.py evaluate"}
        path = h.write_results({"runs": rows}, sources, quick=args.quick, target=args.target, gpu=True,
                               device="cuda:0", versions=slurm_versions(job), extra_meta=extra)
        print(f"[lessonS1] wrote {path.relative_to(course.REPO)}")
        return 0
    rng = np.random.default_rng(course.seed("lessonS1 run"))
    chosen = runs if not args.quick else [n for n in runs if n in ("full_s42", "short_s2")]

    def guarded(name: str, fn, *fn_args) -> dict:
        """A part that reaches an unfinished task of exercise.py is OPEN: the other parts still run."""
        try:
            return fn(*fn_args)
        except NotImplementedError as exc:
            print(f"[lessonS1] {name}: OPEN ({exc})")
            return {"open": str(exc)}

    results = {
        "ex1": guarded("ex1", part_ex1, m, p, rng, args.quick, figdir),
        "ex2": guarded("ex2", part_ex2, m, p, rng, args.quick, figdir, chosen),
        "ex3": guarded("ex3", part_ex3, m, p, chosen),
        "replay": guarded("replay", part_verdict, m, p, chosen, figdir),
        "params": {k: v for k, v in p.items()},
    }
    sources = {
        "ex1.mujoco_random": "MuJoCo 4.0.1 mj_forward on helpers.cartpole_mjcf (pora)",
        "ex1.energy_rk4": "closed form: kinetic + potential energy; RK4 on accelerations()",
        "ex2.mujoco_unsaturated": "MuJoCo 4.0.1 mj_step, implicitfast, helpers.cartpole_mjcf(drive=True) (pora)",
        "ex3.reference_log": "LAB basics/07, section Inspect the Terminal Metrics",
        "params": "helpers.PARAMS (asset and Isaac Lab 3.0.0 task config)",
    }
    if "newton" in results["ex1"]:
        sources["ex1.newton"] = "Newton 1.6.1 SolverFeatherstone on the Isaac Lab asset (isaaclab_side.py probe)"
    if "mujoco_saturated" in results["ex2"]:
        sources["ex2.mujoco_saturated"] = ("MuJoCo 4.0.1 (pora) and MuJoCo 3.12.0 (Isaac Lab venv), same model, "
                                           "cart speeds up to 80 m/s")
    if "isaaclab" in results["ex2"]:
        sources["ex2.isaaclab"] = "transitions recorded by isaaclab_side.py evaluate (GPU job)"
    if "isaaclab" in results["ex3"]:
        sources["ex3.isaaclab"] = "Isaac Lab reward manager: step rewards and Episode_Reward logs (GPU job)"

    def present(key: str) -> bool:
        try:
            course.lookup(results, key)
            return True
        except KeyError:
            return False

    sources = {k: v for k, v in sources.items() if present(k)}
    path = h.write_results(results, sources, quick=args.quick, target=args.target,
                           versions=course.versions("numpy", "mujoco", "matplotlib"))
    print(f"[lessonS1] wrote {path.relative_to(course.REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
