"""Per-start rollouts of trained upstream EpiFlow models on Boat. Runs in the upstream environment.

    cd $IMV_DATA/epiflow/src
    JAX_PLATFORMS=cpu $IMV_DATA/epiflow/venv_upstream/bin/python REPO/reinforcement_learning/epiflow/upstream_probe.py \
        --runs RUN_DIR [RUN_DIR ...] --out probe.json

For each run directory of upstream `train_offline.py`, the upstream loader (`launcher/common.py: load_run`)
rebuilds the agent with its final model. Then all 500 evaluation starts roll out in one batch with our
`boat.step` (test_boat.py checks it against the upstream BoatRobot, step by step). Two modes of the actor
noise: `eta ~ N(0, I)` in each step, as the upstream `eval_actions`, and `eta = 0`. The output lists the
starts that enter a rock. The script imports the upstream code from the local copy; it copies none of it.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _boat():
    spec = importlib.util.spec_from_file_location("epiflow_boat", os.path.join(HERE, "boat.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _decisions(agent, apply, boat, ro, unsafe, grid_npz: str, boundary: str = "grid") -> dict:
    """boat.decision_check with the upstream networks; boundary "grid" (V_0) or "learned" (V_s)."""
    import jax.numpy as jnp

    g = np.load(grid_npz)
    grid_v0 = (g["xs"], g["ys"], g["v0"])

    def v_s(xx):  # upstream safe_value is V_c = -V_s (epiflow.py:113)
        return -np.asarray(agent.safe_value.apply_fn({"params": agent.safe_value.params},
                                                     np.asarray(xx, np.float32))).reshape(-1)

    def q_s(xx, aa):  # the upstream target takes the max over the Q_c ensemble (epiflow.py:342)
        return -np.asarray(agent.safe_critic.apply_fn({"params": agent.safe_critic.params}, xx, aa)).max(0)

    def policy(xx):
        return np.asarray(apply(agent.actor_onestep_flow.params, xx, np.zeros((len(xx), agent.act_dim), np.float32)))

    def boundary_v(tr):
        return boat.grid_value(*grid_v0, tr) if boundary == "grid" else v_s(tr)

    return boat.decision_check(ro["traj"], unsafe, boundary_v, policy, q_s,
                               lambda xx, zz, aa: np.asarray(agent.epi_q(xx, zz, aa)).reshape(-1),
                               lambda xx: agent.optimal_z(jnp.asarray(xx)), grid_v0)


def extract(run_dir: str, boat, episodes: int = 500) -> dict:
    """boat.extraction_policies with the upstream networks, eta = 0 (lesson section 9.4)."""
    import jax
    import jax.numpy as jnp

    sys.path.insert(0, os.getcwd())
    from launcher.common import load_run

    _, _, agent = load_run(run_dir, "_final")
    actor = agent.actor_onestep_flow
    apply = jax.jit(lambda p, o, n: actor.apply_fn({"params": p}, o, n))

    def policy(xx):
        return np.clip(np.asarray(apply(actor.params, xx, np.zeros((len(xx), agent.act_dim), np.float32))), -1.0, 1.0)

    def q_s(xx, aa):  # V_c = -V_s; the upstream target takes the max over the Q_c ensemble (epiflow.py:342)
        return -np.asarray(agent.safe_critic.apply_fn({"params": agent.safe_critic.params}, xx, aa)).max(0)

    fns = boat.extraction_policies(policy, q_s,
                                   lambda xx, zz, aa: np.asarray(agent.epi_q(xx, zz, aa)).reshape(-1),
                                   lambda xx: np.asarray(agent.optimal_z(jnp.asarray(xx))))
    x0 = boat.initial_states(episodes, 0)
    out = {}
    for name, fn in fns.items():
        ro = boat.rollout(fn, x0)
        out[name] = {**boat.summarize(ro["return"], ro["cost"]), "unsafe_starts": np.flatnonzero(ro["cost"] > 0).tolist()}
    return out


def probe(run_dir: str, boat, episodes: int = 500, grid_npz: str | None = None) -> dict:
    import jax

    sys.path.insert(0, os.getcwd())
    from launcher.common import load_run

    _, _, agent = load_run(run_dir, "_final")
    actor = agent.actor_onestep_flow
    apply = jax.jit(lambda p, o, n: actor.apply_fn({"params": p}, o, n))
    x0 = boat.initial_states(episodes, 0)
    out = {}
    for mode in ("random_eta", "eta0"):
        rng = np.random.default_rng(0)

        def policy(x, mode=mode, rng=rng):
            n = rng.standard_normal((len(x), agent.act_dim)) if mode == "random_eta" else np.zeros((len(x), agent.act_dim))
            return np.clip(np.asarray(apply(actor.params, x, n.astype(np.float32))), -1.0, 1.0)

        ro = boat.rollout(policy, x0)
        s = boat.summarize(ro["return"], ro["cost"])
        s["unsafe_starts"] = np.flatnonzero(ro["cost"] > 0).tolist()
        out[mode] = s
        if mode == "eta0" and grid_npz:
            for bd in ("grid", "learned"):
                out[f"decisions_eta0_{bd}"] = _decisions(agent, apply, boat, ro, s["unsafe_starts"], grid_npz, bd)
    # the critics at the starts and on the grid of run_boat.py eval (101 x 81 over X)
    xs, ys = np.linspace(-3, 2, 101), np.linspace(-2, 2, 81)
    grid = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2).astype(np.float32)

    def v_s(x):  # upstream safe_value is V_c = -V_s (epiflow.py:113)
        return -np.asarray(agent.safe_value.apply_fn({"params": agent.safe_value.params}, x)).reshape(-1)

    out["critic"] = {
        "v_s_starts": np.round(v_s(x0), 5).tolist(),
        "z_star_starts": np.round(np.asarray(agent.optimal_z(x0)).reshape(-1), 3).tolist(),
        "v_s_grid": np.round(v_s(grid), 5).tolist(),
        "z_star_grid": np.round(np.asarray(agent.optimal_z(grid)).reshape(-1), 3).tolist(),
        "z_range": [float(agent.z_min), float(agent.z_max)],
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", help="viability_500_grid.npz of run_boat.py viability: adds the decision check")
    ap.add_argument("--extract", action="store_true", help="only the four policies of boat.extraction_policies")
    args = ap.parse_args(argv)
    boat = _boat()
    res = {}
    if args.extract:
        for rd in args.runs:
            res[os.path.basename(rd.rstrip("/"))] = r = extract(rd, boat)
            print(os.path.basename(rd), {k: (round(v["safety_rate"], 3), round(v["normalized_return"], 3))
                                         for k, v in r.items()}, flush=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        return 0
    for rd in args.runs:
        res[os.path.basename(rd.rstrip("/"))] = probe(rd, boat, grid_npz=args.grid)
        r = res[os.path.basename(rd.rstrip("/"))]
        print(os.path.basename(rd), {m: (round(r[m]["safety_rate"], 3), round(r[m]["normalized_return"], 3))
                                     for m in ("random_eta", "eta0")}, flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
