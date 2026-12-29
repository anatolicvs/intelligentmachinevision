"""Our PyTorch EpiFlow on Safe Boat Navigation: train seeds on all GPUs, evaluate, summarize.

    python -m reinforcement_learning.epiflow.run_boat run --work DIR --data boat-1M_mix.hdf5 --gpus 4
    python -m reinforcement_learning.epiflow.run_boat train --work DIR --data FILE --variant main --seed 0
    python -m reinforcement_learning.epiflow.run_boat summary --work DIR --out FILE.json

Variants (all 5 seeds, 100k steps, hyperparameters of EpiFlowConfig):
    main      paper targets min{l, gamma V'} (Eq. 8, 32), lambda = 0.25, time limits bootstrap
    dhj       discounted HJ targets (1-gamma) l + gamma min{l, V'} (the form of the upstream code)
    lam0      paper targets, lambda = 0 (no decomposition regularizer; paper appendix, source lines 766-775)
    term      paper targets, the last step of each episode terminal (the upstream data loader)
    dhj_term  discounted HJ targets and terminal episode ends: the upstream combination
    dhj_mean  dhj with the distillation loss as upstream: mean over action dims, not the sum of Eq. 16
    upstream_like  dhj_term, l(x') of the file as the safety label (upstream loader), distillation as dhj_mean
The data file has no license: it stays local and no weight trained on it leaves the machine.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

SEEDS = (0, 1, 2, 3, 4)
VARIANTS = {
    "main": {},
    "dhj": {"safety_target": "discounted_hj"},
    "lam0": {"lam": 0.0},
    "term": {},  # paper targets, the last step of each episode terminal (upstream data handling)
    "dhj_term": {"safety_target": "discounted_hj"},  # the upstream combination
    "dhj_mean": {"safety_target": "discounted_hj", "distill_mean": True},  # distillation as upstream
    # dhj_term, l(x') in place of l(x) and the upstream distillation: all data and loss differences we know
    "upstream_like": {"safety_target": "discounted_hj", "distill_mean": True},
}
TERMINAL_AT_EPISODE_END = {"term", "dhj_term", "upstream_like"}
ELL_OF_NEXT_STATE = {"upstream_like"}  # upstream: costs = -h, h = l(x') (dsrl_datasets.py:50)
NOISES = (0.0, 0.05, 0.1, 0.2)


def cmd_train(args) -> int:
    import torch

    from reinforcement_learning.epiflow import boat
    from reinforcement_learning.epiflow import epiflow as ef

    out = os.path.join(args.work, f"{args.variant}_s{args.seed}")
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "agent.pt")):
        return 0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = boat.load_dataset(args.data, terminal_at_episode_end=args.variant in TERMINAL_AT_EPISODE_END)
    if args.variant in ELL_OF_NEXT_STATE:
        d["ell"] = d["h_next"].astype(np.float32)
    data = ef.OfflineData.from_numpy(dev, **{k: d[k] for k in ("obs", "act", "rew", "ell", "next_obs", "terminal")})
    cfg = ef.EpiFlowConfig(**VARIANTS[args.variant])
    logf = open(os.path.join(out, "train_log.jsonl"), "a")  # noqa: SIM115 -- append: a requeued job resumes

    def log(row):
        logf.write(json.dumps(row) + "\n")
        logf.flush()

    t0 = time.time()
    agent = ef.train(data, cfg, args.steps, args.seed, log_every=5000, log=log,
                     resume_path=os.path.join(out, "resume.pt"), save_every=2500)
    train_s = time.time() - t0
    torch.save(ef.checkpoint(agent), os.path.join(out, "agent.pt"))
    if os.path.exists(os.path.join(out, "resume.pt")):
        os.remove(os.path.join(out, "resume.pt"))
    with open(os.path.join(out, "train_meta.json"), "w") as f:
        json.dump({"variant": args.variant, "seed": args.seed, "steps": args.steps, "train_s": train_s,
                   "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
                   "config": cfg.to_dict(), "z_range": [agent.z_min, agent.z_max]}, f, indent=1)
    return 0


def cmd_eval(args) -> int:
    import torch

    from reinforcement_learning.epiflow import boat
    from reinforcement_learning.epiflow import epiflow as ef

    torch.set_num_threads(1)
    out = os.path.join(args.work, f"{args.variant}_s{args.seed}")
    agent = ef.load_checkpoint(torch.load(os.path.join(out, "agent.pt"), map_location="cpu", weights_only=False), "cpu")
    gen = torch.Generator().manual_seed(1000 + args.seed)

    def policy(x):
        xt = torch.as_tensor(x)
        eta = torch.randn(xt.shape[0], agent.act_dim, generator=gen)
        return agent.act(xt, eta).numpy()

    res = {}
    for noise in NOISES:
        n_ep = 500 if noise == 0.0 else 100  # upstream protocol: 500 fixed states; 100 rollouts with noise
        x0 = boat.initial_states(n_ep, 0)
        ro = boat.rollout(policy, x0, noise_std=noise, seed=0)
        res[str(noise)] = boat.summarize(ro["return"], ro["cost"])
        if noise == 0.0:
            np.savez_compressed(os.path.join(out, "rollouts.npz"), traj=ro["traj"][:20].astype(np.float32),
                                ret=ro["return"], cost=ro["cost"])
            res[str(noise)]["unsafe_starts"] = np.flatnonzero(ro["cost"] > 0).tolist()
    # extra diagnostic, not part of the upstream protocol: the same 500 starts with eta = 0 (no actor noise)
    x0 = boat.initial_states(500, 0)
    ro = boat.rollout(lambda x: agent.act(torch.as_tensor(x), torch.zeros(len(x), agent.act_dim)).numpy(), x0)
    res["eta0"] = boat.summarize(ro["return"], ro["cost"])
    res["eta0"]["unsafe_starts"] = np.flatnonzero(ro["cost"] > 0).tolist()
    # value maps: V_hat(x, z) for 4 values of z and z*(x) on a grid (the regularizer appendix of the paper, source lines 766-775)
    xs, ys = np.linspace(-3, 2, 101), np.linspace(-2, 2, 81)
    grid = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2).astype(np.float32)
    g = torch.as_tensor(grid)
    with torch.no_grad():
        zs = agent.z_star(g).numpy().reshape(len(ys), len(xs))
        zq = np.linspace(agent.z_min, agent.z_max, 6)[1:5]
        vmaps = np.stack([agent.V_hat(g, torch.full((len(g),), float(z))).numpy().reshape(len(ys), len(xs))
                          for z in zq])
        vs = agent.v_s(g).numpy().reshape(len(ys), len(xs))
        vr = agent.v_r(g).numpy().reshape(len(ys), len(xs))
    true_ell = boat.ell(grid).reshape(len(ys), len(xs))
    res["value_maps"] = {
        "z_star_mean": float(zs.mean()),
        "z_star_at_bounds": float(np.mean((zs <= agent.z_min + 1e-3) | (zs >= agent.z_max - 1e-3))),
        "v_hat_spread_over_z": float(np.mean(vmaps.max(0) - vmaps.min(0))),  # 0 means collapse to V_s
        "v_s_sign_agrees_with_l": float(np.mean((vs >= 0) == (true_ell >= 0))),
    }
    np.savez_compressed(os.path.join(out, "maps.npz"), xs=xs, ys=ys, z_star=zs, z_values=zq, v_hat=vmaps,
                        v_s=vs, v_r=vr, ell=true_ell)
    with open(os.path.join(out, "eval.json"), "w") as f:
        json.dump(res, f, indent=1)
    return 0


def _sub(py, sub, work, data, variant, seed, env_extra, log, steps=None):
    cmd = [py, "-m", "reinforcement_learning.epiflow.run_boat", sub, "--work", work, "--data", data,
           "--variant", variant, "--seed", str(seed)]
    if steps:
        cmd += ["--steps", str(steps)]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update({k: str(v) for k, v in env_extra.items()})
    with open(log, "w") as f:
        return subprocess.call(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)


def cmd_run(args) -> int:
    work = os.path.abspath(args.work)
    os.makedirs(os.path.join(work, "logs"), exist_ok=True)
    names = args.variants.split(",") if args.variants else list(VARIANTS)
    runs = [(v, s) for v in names for s in SEEDS]
    slots = [threading.Semaphore(args.per_gpu) for _ in range(max(args.gpus, 1))]
    epool = cf.ThreadPoolExecutor(max_workers=args.cpu)
    futs, status, lock = [], {}, threading.Lock()
    py = sys.executable

    def job(i, vs):
        v, s = vs
        gpu = i % max(args.gpus, 1)
        t0 = time.time()
        with slots[gpu]:
            rc = _sub(py, "train", work, args.data, v, s, {"CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": 2},
                      os.path.join(work, "logs", f"train_{v}_s{s}.log"), args.steps)
        with lock:
            status[f"{v}_s{s}"] = {"train_rc": rc, "gpu": gpu, "wall_s": round(time.time() - t0, 1)}
            print(f"[ours] train {v} s{s} gpu{gpu} rc={rc} {time.time() - t0:.0f}s", flush=True)
        if rc == 0:
            futs.append(epool.submit(_sub, py, "eval", work, args.data, v, s,
                                     {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": 1},
                                     os.path.join(work, "logs", f"eval_{v}_s{s}.log")))

    with cf.ThreadPoolExecutor(max_workers=len(runs)) as pool:
        list(pool.map(lambda p: job(*p), enumerate(runs)))
    rcs = [f.result() for f in futs]
    epool.shutdown()
    print(f"[ours] {len(rcs)} evaluations, {sum(r != 0 for r in rcs)} failed", flush=True)
    with open(os.path.join(work, "status.json"), "w") as f:
        json.dump(status, f, indent=1)
    return 0


def cmd_summary(args) -> int:
    from reinforcement_learning.epiflow import boat

    out = {"source": "reinforcement_learning/epiflow (ours), evaluated with boat.rollout", "variants": {}}
    for v in VARIANTS:
        rows, metas = [], []
        for s in SEEDS:
            fn = os.path.join(args.work, f"{v}_s{s}", "eval.json")
            if os.path.exists(fn):
                with open(fn) as f:
                    rows.append(json.load(f))
                with open(os.path.join(args.work, f"{v}_s{s}", "train_meta.json")) as f:
                    metas.append(json.load(f))
        if not rows:
            continue
        agg = {"seeds": len(rows), "train_s": [m["train_s"] for m in metas], "device": metas[0]["device"]}
        keys = list(map(str, NOISES)) + (["eta0"] if all("eta0" in r for r in rows) else [])
        for noise in keys:
            a = {}
            for key in ("normalized_return", "normalized_cost", "return", "cost", "safety_rate"):
                vals = [r[noise][key] for r in rows]
                m, lo, hi = boat.t_interval(vals)
                a[key] = {"mean": m, "std": float(np.std(vals)), "t95": [lo, hi], "per_seed": vals}
            n_ep = sum(r[noise]["num_episodes"] for r in rows)
            k = sum(round(r[noise]["safety_rate"] * r[noise]["num_episodes"]) for r in rows)
            p, lo, hi = boat.wilson(k, n_ep)
            a["safety_rate_pooled"] = {"k": k, "n": n_ep, "p": p, "wilson95": [lo, hi]}
            agg[noise] = a
        agg["value_maps"] = {key: [r["value_maps"][key] for r in rows] for key in rows[0]["value_maps"]}
        out["variants"][v] = agg
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({v: a["0.0"]["normalized_return"]["mean"] for v, a in out["variants"].items()}))
    return 0


def cmd_probe(args) -> int:
    """Section 8.5 checks for our runs: eta = 0 rollouts and boat.decision_check at the safe-set exit."""
    import glob

    import torch

    from reinforcement_learning.epiflow import boat
    from reinforcement_learning.epiflow import epiflow as ef

    torch.set_num_threads(args.threads)
    g = np.load(args.grid)
    grid_v0 = (g["xs"], g["ys"], g["v0"])
    x0 = boat.initial_states(500, 0)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
    res = {}
    for d in sorted(glob.glob(os.path.join(args.work, "*_s*"))):
        if not os.path.exists(os.path.join(d, "agent.pt")):
            continue
        ag = ef.load_checkpoint(torch.load(os.path.join(d, "agent.pt"), map_location="cpu", weights_only=False), "cpu")

        @torch.no_grad()
        def policy(x, ag=ag):
            return ag.act(t(x), torch.zeros(len(x), ag.act_dim)).numpy()

        @torch.no_grad()
        def v_s(x, ag=ag):
            return ag.v_s(ag.norm(t(x))).reshape(-1).numpy()

        @torch.no_grad()
        def q_s(x, a, ag=ag):
            return ag.q_s(ag.norm(t(x)), t(a)).min(0).values.reshape(-1).numpy()

        @torch.no_grad()
        def q_hat(x, z, a, ag=ag):
            return ag.Q_hat(ag.norm(t(x)), z, t(a)).reshape(-1).numpy()

        @torch.no_grad()
        def z_star(x, ag=ag):
            return ag.z_star(t(x))

        ro = boat.rollout(policy, x0)
        unsafe = np.flatnonzero(ro["cost"] > 0).tolist()
        r = {"eta0": {**boat.summarize(ro["return"], ro["cost"]), "unsafe_starts": unsafe},
             "critic": {"v_s_starts": np.round(v_s(x0), 5).tolist()}}
        for bd, fn in (("grid", lambda tr: boat.grid_value(*grid_v0, tr)), ("learned", v_s)):
            r[f"decisions_eta0_{bd}"] = boat.decision_check(ro["traj"], unsafe, fn, policy, q_s, q_hat, z_star, grid_v0)
        res[os.path.basename(d)] = r
        print(os.path.basename(d), r["eta0"]["safety_rate"], r["decisions_eta0_learned"], flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


def cmd_extract(args) -> int:
    """Section 9.4: the four policies of boat.extraction_policies for each model, eta = 0, 500 starts."""
    import glob

    import torch

    from reinforcement_learning.epiflow import boat
    from reinforcement_learning.epiflow import epiflow as ef

    torch.set_num_threads(args.threads)
    x0 = boat.initial_states(500, 0)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
    res = {}
    for d in sorted(glob.glob(os.path.join(args.work, "*_s*"))):
        if not os.path.exists(os.path.join(d, "agent.pt")):
            continue
        ag = ef.load_checkpoint(torch.load(os.path.join(d, "agent.pt"), map_location="cpu", weights_only=False), "cpu")
        with torch.no_grad():
            fns = boat.extraction_policies(
                lambda x, ag=ag: ag.act(t(x), torch.zeros(len(x), ag.act_dim)).numpy(),
                lambda x, a, ag=ag: ag.q_s(ag.norm(t(x)), t(a)).min(0).values.reshape(-1).numpy(),
                lambda x, z, a, ag=ag: ag.Q_hat(ag.norm(t(x)), t(z).reshape(-1, 1), t(a)).reshape(-1).numpy(),
                lambda x, ag=ag: ag.z_star(t(x)).numpy())
            r = {}
            for name, fn in fns.items():
                ro = boat.rollout(fn, x0)
                r[name] = {**boat.summarize(ro["return"], ro["cost"]),
                           "unsafe_starts": np.flatnonzero(ro["cost"] > 0).tolist()}
        res[os.path.basename(d)] = r
        print(os.path.basename(d), {k: (round(v["safety_rate"], 3), round(v["normalized_return"], 3))
                                    for k, v in r.items()}, flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


def cmd_viability(args) -> int:
    """How many of the 500 evaluation starts can stay safe at all (boat.viability_of_starts)?"""
    import torch

    from reinforcement_learning.epiflow import boat

    t0 = time.time()
    x0 = boat.initial_states(args.episodes, 0)
    v = boat.viability_of_starts(x0)
    np.savez_compressed(os.path.splitext(args.out)[0] + "_grid.npz", xs=v["xs"], ys=v["ys"], v0=v["v0_grid"])
    k = int(v["proven_viable"].sum())
    out = {"starts": len(x0), "proven_viable": k, "share": k / len(x0), "grid": v["grid"], "horizon": v["horizon"],
           "dp_v0_negative": int((v["v0"] < 0).sum()),
           "dp_negative_but_proven": int(((v["v0"] < 0) & v["proven_viable"]).sum()),
           "no_safe_plan_found_idx": np.flatnonzero(~v["proven_viable"]).tolist(),
           "v0": [round(float(a), 5) for a in v["v0"]], "seconds": time.time() - t0,
           "threads": torch.get_num_threads()}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k_: out[k_] for k_ in ("starts", "proven_viable", "share", "dp_v0_negative",
                                              "dp_negative_but_proven", "seconds")}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--work", required=True)
        p.add_argument("--data", required=True)
        p.add_argument("--variant", choices=list(VARIANTS), default="main")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--steps", type=int, default=100_000)
    r = sub.add_parser("run")
    r.add_argument("--work", required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--gpus", type=int, default=1)
    r.add_argument("--per-gpu", type=int, default=4)
    r.add_argument("--cpu", type=int, default=8)
    r.add_argument("--steps", type=int, default=100_000)
    r.add_argument("--variants", default="", help="comma list; default: all")
    s = sub.add_parser("summary")
    s.add_argument("--work", required=True)
    s.add_argument("--out", required=True)
    q = sub.add_parser("probe")
    q.add_argument("--work", required=True)
    q.add_argument("--grid", required=True, help="viability_500_grid.npz of the viability command")
    q.add_argument("--out", required=True)
    q.add_argument("--threads", type=int, default=8)
    e = sub.add_parser("extract")
    e.add_argument("--work", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--threads", type=int, default=8)
    v = sub.add_parser("viability")
    v.add_argument("--out", required=True)
    v.add_argument("--episodes", type=int, default=500)
    args = ap.parse_args(argv)
    return {"train": cmd_train, "eval": cmd_eval, "run": cmd_run, "summary": cmd_summary,
            "viability": cmd_viability, "probe": cmd_probe, "extract": cmd_extract}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
