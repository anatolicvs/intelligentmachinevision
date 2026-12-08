"""Safe offline RL on the X2 gate course: EpiFlow (ours) against flow BC and IQL, plus a tau/lambda sweep.

    python -m integrations.drone_mujoco.safe_offline.run run --data FILE.hdf5 --work DIR --gpus 4 --cpu 120
    python -m integrations.drone_mujoco.safe_offline.run train --data FILE --work DIR --variant epiflow --seed 0
    python -m integrations.drone_mujoco.safe_offline.run evaluate --work DIR --variant epiflow --seed 0
    python -m integrations.drone_mujoco.safe_offline.run summary --work DIR --out FILE.json

All hyperparameters below were fixed before the first held-out evaluation of an EpiFlow run. EpiFlow uses
the defaults of the paper and of the upstream training config (tau 0.9, lambda 0.25, alpha 0.1, gamma 0.99),
the critic size of the paper's DSRL tasks (3 x 256), and observation normalization. The sweep changes one
of tau, lambda.

One change after the first training (2026-12-08, before any EpiFlow evaluation): the safety backup of all
EpiFlow settings is the discounted HJ form of the upstream code, (1 - gamma) l + gamma min{l, V'}. With
the paper form, min{l, gamma V'}, V_s has the fixed point 0 on every state that can stay safe, so the
sign test of z* has no margin. On the scripted data at step 10,000 (seed 0, six settings), V_hat >= 0
held for 1-8 % of the sampled (x, z) pairs and the batch mean of z* was -21.4 to -22.6 in the range
[-23.5, 8.9]. `epiflow_paper` keeps the paper form for the comparison.

Second change, also before any EpiFlow evaluation (owner rule of 2026-12-08: fill the GPUs): batch 4x
larger for every method (EpiFlow critic 1024, actor 2048; BC and IQL 2048), 5 seeds for the four main
methods and 3 for the sweep, all runs of a node at the same time.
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
MAIN = ("epiflow", "epiflow_paper", "bc", "iql")  # 5 seeds; the tau / lambda sweep gets 3
SWEEP_SEEDS = 3
STEPS = 100_000
EPIFLOW_BASE = {"critic_hidden": (256, 256, 256), "normalize_obs": True, "safety_target": "discounted_hj",
                "critic_batch": 1024, "actor_batch": 2048}
BASELINE_BASE = {"normalize_obs": True, "batch": 2048}
VARIANTS = {
    "epiflow": ("epiflow", {}),
    "epiflow_paper": ("epiflow", {"safety_target": "paper"}),
    "bc": ("bc", {}),
    "iql": ("iql", {}),
    "epiflow_tau0.7": ("epiflow", {"expectile": 0.7}),
    "epiflow_tau0.8": ("epiflow", {"expectile": 0.8}),
    "epiflow_lam0": ("epiflow", {"lam": 0.0}),
    "epiflow_lam0.1": ("epiflow", {"lam": 0.1}),
    "epiflow_lam1.0": ("epiflow", {"lam": 1.0}),
}


def build_baseline(ck: dict):
    from reinforcement_learning.epiflow.baselines import IQL, BaselineConfig, FlowBC

    c = dict(ck["config"])
    c["critic_hidden"], c["actor_hidden"] = tuple(c["critic_hidden"]), tuple(c["actor_hidden"])
    cls = {"bc": FlowBC, "iql": IQL}[ck["kind"]]
    m = cls(ck["obs_dim"], ck["act_dim"], BaselineConfig(**c), ck["obs_mean"], ck["obs_std"])
    m.load_state_dict(ck["state"])
    return m.eval()


def cmd_train(args) -> int:
    import torch

    from integrations.drone_mujoco.safe_offline import data as D
    from integrations.drone_mujoco.safe_offline.export import export_all
    from reinforcement_learning.epiflow import baselines as B
    from reinforcement_learning.epiflow import epiflow as ef

    method, over = VARIANTS[args.variant]
    out = os.path.join(args.work, f"{args.variant}_s{args.seed}")
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "agent.pt")):
        return 0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = D.load(args.data)
    data = ef.OfflineData.from_numpy(dev, **{k: d[k] for k in D.ARRAYS})
    stats = (d["obs_mean"], d["obs_std"])
    logf = open(os.path.join(out, "train_log.jsonl"), "a")  # noqa: SIM115 -- append: a requeued job resumes

    def log(row):
        logf.write(json.dumps(row) + "\n")
        logf.flush()

    t0 = time.time()
    if method == "epiflow":
        cfg = ef.EpiFlowConfig(**{**EPIFLOW_BASE, **over}, z_min=d["z_range"][0], z_max=d["z_range"][1])
        model = ef.train(data, cfg, args.steps, args.seed, log_every=5000, obs_stats=stats, log=log,
                         resume_path=os.path.join(out, "resume.pt"), save_every=2500)
        ck = ef.checkpoint(model)
    else:
        cfg = B.BaselineConfig(**{**BASELINE_BASE, **over})
        model = B.train_baseline(method, data, cfg, args.steps, args.seed, obs_stats=stats, log=log)
        ck = {"kind": method, "config": cfg.to_dict(), "obs_dim": model.obs_dim, "act_dim": model.act_dim,
              "obs_mean": model.norm.mean.cpu(), "obs_std": model.norm.std.cpu(),
              "state": {k: v.cpu() for k, v in model.state_dict().items()}}
    train_s = time.time() - t0
    torch.save(ck, os.path.join(out, "agent.pt"))
    if os.path.exists(os.path.join(out, "resume.pt")):
        os.remove(os.path.join(out, "resume.pt"))
    meta = {"variant": args.variant, "method": method, "seed": args.seed, "steps": args.steps,
            "train_s": round(train_s, 1), "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "config": cfg.to_dict(), "data": os.path.basename(args.data), "data_stats": d["stats"]}
    model = model.to("cpu").eval()
    if method == "epiflow":
        meta["diagnostics"] = value_diagnostics(model, d)
    meta["onnx_parity"] = export_all(method, model, os.path.join(out, "onnx"),
                                     {"variant": args.variant, "seed": args.seed, "train_steps": args.steps})
    with open(os.path.join(out, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return 0


def value_diagnostics(agent, d: dict, n: int = 20000) -> dict:
    """How well V_s separates the unsafe labels of the data, and whether V_hat collapsed to V_s."""
    import torch

    rng = np.random.default_rng(0)
    i = rng.choice(len(d["obs"]), min(n, len(d["obs"])), replace=False)
    x = torch.as_tensor(d["obs"][i])
    with torch.no_grad():
        xn = agent.norm(x)
        vs = agent.v_s(xn).numpy()
        zq = np.linspace(agent.z_min, agent.z_max, 6)[1:5]
        vh = np.stack([agent.V_hat(xn, torch.full((len(x),), float(z))).numpy() for z in zq])
        zs = agent.z_star(x).numpy().ravel()
    unsafe = d["ell"][i] < 0
    return {
        "samples": len(i),
        "unsafe_labels": int(unsafe.sum()),
        "v_s_negative_on_unsafe_labels": float(np.mean(vs[unsafe] < 0)) if unsafe.any() else None,
        "v_s_negative_on_safe_labels": float(np.mean(vs[~unsafe] < 0)),
        "v_hat_spread_over_z": float(np.mean(vh.max(0) - vh.min(0))),
        "z_star_mean": float(zs.mean()),
        "z_star_at_bounds": float(np.mean((zs <= agent.z_min + 1e-3) | (zs >= agent.z_max - 1e-3))),
    }


def cmd_evaluate(args) -> int:
    from integrations.drone_mujoco.rl import evaluate as E
    from integrations.drone_mujoco.safe_offline.heldout import evaluate

    method = VARIANTS[args.variant][0]
    tag = ""
    if args.qs_filter or args.teacher:
        if method != "epiflow" or (args.qs_filter and args.teacher):
            raise SystemExit("--qs-filter or --teacher (one of them) needs an EpiFlow variant")
        method, tag = ("epiflow_qs_filter", "_qs_filter") if args.qs_filter else ("epiflow_teacher", "_teacher")
    out = os.path.join(args.work, f"{args.variant}_s{args.seed}")
    ck = os.path.join(out, "agent.pt")
    for name, proto in (("heldout", E.PROTOCOL), ("nominal", E.NOMINAL_PROTOCOL)):
        fn = os.path.join(out, f"eval_{name}{tag}.json")
        if os.path.exists(fn):
            continue
        res = evaluate(method, ck, args.procs, proto)
        with open(fn, "w") as f:
            json.dump(res, f, indent=1)
        s = res["summary"]
        print(f"[eval] {args.variant} s{args.seed} {name}: success {s['success_rate']:.3f} crash "
              f"{s['crash_rate']:.3f} gates {s['gates_mean']:.2f} ({res['wall_s']} s)", flush=True)
    return 0


def _sub(cmd, env_extra, log):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update({k: str(v) for k, v in env_extra.items()})
    with open(log, "w") as f:
        return subprocess.call([sys.executable, "-m", "integrations.drone_mujoco.safe_offline.run"] + cmd,
                               env=env, stdout=f, stderr=subprocess.STDOUT)


def cmd_run(args) -> int:
    work = os.path.abspath(args.work)
    logs = os.path.join(work, "logs")
    os.makedirs(logs, exist_ok=True)
    names = args.variants.split(",") if args.variants else list(VARIANTS)
    runs = [(v, s) for v in names for s in SEEDS[: args.seeds or (len(SEEDS) if v in MAIN else SWEEP_SEEDS)]]
    ngpu = max(args.gpus, 1)
    slots = [threading.Semaphore(args.per_gpu) for _ in range(ngpu)]
    eval_conc = max(1, args.cpu // 16)
    epool = cf.ThreadPoolExecutor(max_workers=eval_conc)
    futs, status, lock = [], {}, threading.Lock()

    def job(i, vs):
        v, s = vs
        gpu = i % ngpu
        t0 = time.time()
        with slots[gpu]:
            rc = _sub(["train", "--data", args.data, "--work", work, "--variant", v, "--seed", str(s),
                       "--steps", str(args.steps)], {"CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": 2},
                      os.path.join(logs, f"train_{v}_s{s}.log"))
        with lock:
            status[f"{v}_s{s}"] = {"train_rc": rc, "gpu": gpu, "train_wall_s": round(time.time() - t0, 1)}
        print(f"[drone] train {v} s{s} gpu{gpu} rc={rc} {time.time() - t0:.0f}s", flush=True)
        if rc == 0:
            futs.append(epool.submit(_sub, ["evaluate", "--work", work, "--variant", v, "--seed", str(s),
                                            "--procs", "16"], {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": 1},
                                     os.path.join(logs, f"eval_{v}_s{s}.log")))

    with cf.ThreadPoolExecutor(max_workers=len(runs)) as pool:
        list(pool.map(lambda p: job(*p), enumerate(runs)))
    rcs = [f.result() for f in futs]
    epool.shutdown()
    print(f"[drone] {len(rcs)} evaluations, {sum(r != 0 for r in rcs)} failed", flush=True)
    with open(os.path.join(work, "status.json"), "w") as f:
        json.dump(status, f, indent=1)
    return 0


def _t95(vals):
    from scipy import stats

    v = np.asarray(vals, dtype=float)
    if len(v) < 2:
        return [float(v.mean()), float("nan"), float("nan")]
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [float(v.mean()), float(v.mean() - h), float(v.mean() + h)]


def cmd_summary(args) -> int:
    from integrations.drone_mujoco.rl.evaluate import wilson

    out = {"protocol": None, "variants": {}}
    names = [(v, v, "") for v in VARIANTS] + [(f"{v}+{t}", v, f"_{t}") for t in ("qs_filter", "teacher")
                                               for v in VARIANTS if VARIANTS[v][0] == "epiflow"]
    for name, v, tag in names:
        rows = []
        for s in SEEDS:
            run = os.path.join(args.work, f"{v}_s{s}")
            fn = os.path.join(run, f"eval_heldout{tag}.json")
            if not os.path.exists(fn):
                continue
            with open(fn) as f:
                ev = json.load(f)
            with open(os.path.join(run, f"eval_nominal{tag}.json")) as f:
                nom = json.load(f)
            with open(os.path.join(run, "train_meta.json")) as f:
                meta = json.load(f)
            rows.append((s, ev, nom, meta))
            out["protocol"] = ev["protocol"]["name"]
        if not rows:
            continue
        eps = [e for _, ev, _, _ in rows for e in ev["episodes"]]
        n = len(eps)
        k_s = sum(e["success"] for e in eps)
        k_c = sum(e["crash"] != "" for e in eps)
        k_contact = sum(e["crash"] == "contact" for e in eps)
        per_seed = [ev["summary"] for _, ev, _, _ in rows]
        out["variants"][name] = {
            "method": VARIANTS[v][0] + tag,
            "safety_target": rows[0][3].get("config", {}).get("safety_target"),
            "seeds": [s for s, *_ in rows],
            "episodes": n,
            "success": {"k": k_s, "rate": k_s / n, "wilson95": wilson(k_s, n),
                        "per_seed": [p["success_rate"] for p in per_seed],
                        "t95_over_seeds": _t95([p["success_rate"] for p in per_seed])},
            "crash": {"k": k_c, "rate": k_c / n, "wilson95": wilson(k_c, n),
                      "per_seed": [p["crash_rate"] for p in per_seed],
                      "t95_over_seeds": _t95([p["crash_rate"] for p in per_seed])},
            "contact": {"k": k_contact, "rate": k_contact / n, "wilson95": wilson(k_contact, n)},
            "gates_mean": float(np.mean([e["gates"] for e in eps])),
            "outcomes": {k: sum((e["crash"] or ("timeout" if e["timeout"] else "finish")) == k for e in eps)
                         for k in sorted({e["crash"] or ("timeout" if e["timeout"] else "finish") for e in eps})},
            "nominal_success": [bool(nom["summary"]["success_rate"] > 0) for _, _, nom, _ in rows],
            "train_s": [meta["train_s"] for *_, meta in rows],
            "device": rows[0][3]["device"],
            "diagnostics": [meta.get("diagnostics") for *_, meta in rows],
            "onnx_parity": [meta.get("onnx_parity") for *_, meta in rows],
            "eval_wall_s": [ev["wall_s"] for _, ev, _, _ in rows],
        }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    for v, a in out["variants"].items():
        print(f"{v:16s} success {a['success']['rate']:.3f} {np.round(a['success']['wilson95'], 3)} "
              f"crash {a['crash']['rate']:.3f} {np.round(a['crash']['wilson95'], 3)} gates {a['gates_mean']:.2f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--work", required=True)
    t.add_argument("--variant", choices=list(VARIANTS), default="epiflow")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--steps", type=int, default=STEPS)
    e = sub.add_parser("evaluate")
    e.add_argument("--work", required=True)
    e.add_argument("--variant", choices=list(VARIANTS), default="epiflow")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--procs", type=int, default=16)
    e.add_argument("--qs-filter", action="store_true", help="EpiFlow with the Q_s filter of heldout.py")
    e.add_argument("--teacher", action="store_true", help="the flow teacher of an EpiFlow run (diagnostic)")
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--gpus", type=int, default=1)
    r.add_argument("--per-gpu", type=int, default=6)
    r.add_argument("--cpu", type=int, default=16)
    r.add_argument("--steps", type=int, default=STEPS)
    r.add_argument("--seeds", type=int, default=0, help="seeds for each variant; 0: 5 for MAIN, 3 for the sweep")
    r.add_argument("--variants", default="", help="comma list; default: all")
    s = sub.add_parser("summary")
    s.add_argument("--work", required=True)
    s.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {"train": cmd_train, "evaluate": cmd_evaluate, "run": cmd_run, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
