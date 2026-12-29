"""Experiments of the lesson. Writes figures/reward_kl_results.json and the figures.

    python -m reinforcement_learning.reward_kl.experiments            all runs, one process for each core
    python -m reinforcement_learning.reward_kl.experiments --plots    only the figures, from the result file

E1  reward only, KL only, and both, with three seeds
E2  the weight of the KL term from 0.1 to 10 against the exact best answers
E3  one or five updates of the helper network for each update of the generator
E4  the same objective for eight discrete answers, with the policy gradient
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE / "figures" / "reward_kl_results.json"
SAMPLES = HERE / "figures" / "samples.npz"
BETAS = (0.1, 0.3, 1.0, 3.0, 10.0)
SEEDS = (0, 1, 2)
N = 20000


def jobs():
    out = [("reward only", 1.0, 0.0, 5, s) for s in SEEDS] + [("KL only", 0.0, 1.0, 5, s) for s in SEEDS]
    out += [(f"beta {b:g}", 1.0, b, 5, s) for b in BETAS for s in SEEDS]
    return out + [("beta 1, one helper update", 1.0, 1.0, 1, s) for s in SEEDS]


def run(job):
    from . import generator as G
    from . import toy
    name, r, b, helper, seed = job
    t0 = time.time()
    g = G.start(seed=seed)
    z = np.random.default_rng(100 + seed).standard_normal((N, 2))
    before = G.generate(g, z)
    x = G.generate(G.tune(g, r, b, helper_steps=helper, seed=10 + seed), z)
    return {"name": name, "beta": b, "helper_steps": helper, "seed": seed, "seconds": time.time() - t0, **toy.measure(x),
            "shares": toy.shares(x).tolist(), "start": toy.measure(before)}, before[:3000], x[:3000]


def mean_and_range(rows, key):
    v = [r[key] for r in rows]
    return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}


def experiments(workers):
    from . import discrete as D
    from . import toy
    todo = jobs()
    with mp.get_context("spawn").Pool(min(workers, len(todo))) as pool:
        done = pool.map(run, todo, chunksize=1)
    rows = [d[0] for d in done]
    keys = ("reward", "picture_error", "broken_shapes", "log_p")
    table = {n: {k: mean_and_range([r for r in rows if r["name"] == n], k) for k in keys} for n in dict.fromkeys(r["name"] for r in rows)}
    table["start"] = {k: mean_and_range([r["start"] for r in rows if r["name"] == "KL only"], k) for k in keys}
    rng = np.random.default_rng(5)
    exact = {f"{b:g}": {**toy.measure(toy.best_samples(b, 200000, rng)), "shares": np.bincount(
        np.arange(8), weights=toy.best(b)[0]).tolist()} for b in sorted({*BETAS, *np.geomspace(0.01, 30, 25).round(4)})}
    table["teacher"] = {k: {"mean": v} for k, v in toy.measure(toy.teacher_samples(200000, rng)).items()}
    log_p, r = np.log(np.full(8, 1 / 8)), toy.reward(toy.CENTERS)
    words = {"reward": r.tolist(), "reward only": D.policy_gradient(log_p, r, 0.0).tolist()}
    for b in (1.0, 10.0):
        q, e = D.policy_gradient(log_p, r, b), D.best(log_p, r, b)
        words[f"beta {b:g}"] = {"learned": q.tolist(), "exact": e.tolist(), "largest_difference": float(np.abs(q - e).max())}
    RESULTS.write_text(json.dumps({"samples": N, "seeds": list(SEEDS), "photo": toy.PHOTO, "table": table, "exact": exact,
                                   "discrete": words, "runs": rows}, indent=1) + "\n")
    pick = {f"{d[0]['name']}": d[2] for d in done if d[0]["seed"] == 0}
    np.savez_compressed(SAMPLES, start=done[0][1], **{k.replace(" ", "_").replace(",", ""): v for k, v in pick.items()})
    for n, c in table.items():
        print(f"{n:28s}", *[f"{k} {c[k]['mean']:8.3f}" for k in keys])


def plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import toy
    res, s = json.loads(RESULTS.read_text()), np.load(SAMPLES)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), sharex=True, sharey=True)
    for ax, (key, name, title) in zip(axes, (("start", "start", "Start: rough copy of the teacher"), ("reward_only", "reward only", "Reward only"),
                                             ("beta_1", "beta 1", "Reward and KL, beta = 1"), ("KL_only", "KL only", "KL only"))):
        x = s[key]
        good = np.sqrt(((x[:, None] - toy.CENTERS[None]) ** 2).sum(-1).min(1)) <= 3 * toy.SD
        ax.axvline(toy.PHOTO, color="#c9a227", lw=2, zorder=0)
        for c in toy.CENTERS:
            ax.add_patch(plt.Circle(c, 3 * toy.SD, color="#d8dee6", zorder=1))
        ax.scatter(*x[good].T, s=3, color="#2166ac", zorder=2)
        ax.scatter(*x[~good].T, s=3, color="#c0392b", zorder=2)
        t = res["table"][name]
        ax.set_title(f"{title}\npicture error {t['picture_error']['mean']:.2f}, broken {100 * t['broken_shapes']['mean']:.0f} %", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlabel("a: what the camera sees")
    axes[0].set_ylabel("b: behind the object")
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "01_reward_and_kl.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    e = list(res["exact"].values())
    ax.plot([q["picture_error"] for q in e], [q["log_p"] for q in e], color="#555", label="exact best answers")
    for n, c in res["table"].items():
        if n.startswith("beta") and "helper" not in n:
            ax.scatter(c["picture_error"]["mean"], c["log_p"]["mean"], color="#2166ac", zorder=3)
            ax.annotate(n, (c["picture_error"]["mean"], c["log_p"]["mean"]), xytext=(6, -10), textcoords="offset points", fontsize=8)
    c = res["table"]["reward only"]
    ax.scatter(c["picture_error"]["mean"], c["log_p"]["mean"], color="#c0392b", zorder=3)
    ax.annotate("reward only", (c["picture_error"]["mean"], c["log_p"]["mean"]), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("picture error (smaller is better)")
    ax.set_ylabel("mean log p of the teacher (larger is better)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "02_weight_of_kl.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    if not a.plots:
        experiments(a.workers)
    plots()
