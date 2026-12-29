"""CPU experiment of the GDPO lesson: GRPO, GRPO w/o std, GDPO and GDPO w/o BN on the arm reach task (ours).

One run = one method, one setting, one seed: 300 policy-gradient updates of the 10 gains of reach_task.py, then a
test on 256 fixed new starts x 4 rollouts (the same starts and noise for every run). Each update: B = 16 starts
x G = 8 rollouts = 128 rollouts, one Adam step on the group advantages. With one update for each batch, the
clipped GRPO objective (Eq. 3) has the ratio 1, so its gradient is this policy gradient.

Settings (rewards: success, limit, effort; see reach_task.py):
  scale_0.1, scale_1, scale_10   effort = -lambda * joint-speed effort, lambda = 0.1, 1, 10; equal weights
  weights                        lambda = 1, weights (1, 0.25, 0.25) on (success, limit, effort): Eq. 7
  conditioned                    Eq. 8: limit and an efficiency bonus exp(-effort / 10) count only on success
  binary                         three binary rewards: success, limit, effort <= 8: the collapse case of Section 2

Writes results/reach_experiment.json, figures/reach_experiment.png, figures/reach_curves.png.

  cd reinforcement_learning && python -m gdpo.experiment --workers 8
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one BLAS thread for each worker process

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import advantages as A
from . import reach_task as R

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = ("grpo", "grpo_no_std", "gdpo", "gdpo_no_bn")
NAMES = {"grpo": "GRPO", "grpo_no_std": "GRPO w/o std", "gdpo": "GDPO", "gdpo_no_bn": "GDPO w/o BN"}
SETTINGS = {
    "scale_0.1": {"effort_scale": 0.1},
    "scale_1": {"effort_scale": 1.0},
    "scale_10": {"effort_scale": 10.0},
    "weights": {"effort_scale": 1.0, "weights": [1.0, 0.25, 0.25]},
    "conditioned": {"effort_scale": 1.0, "conditioned": True},
    "binary": {"effort_scale": 1.0, "binary_effort": 8.0},
}
UPDATES, B, G, LR, INIT_GAIN = 300, 16, 8, 0.05, 0.3
EFFICIENCY_SCALE = 10.0  # exp(-effort / 10) in the conditioned setting
TEST_SEED, TEST_STARTS, TEST_ROLLOUTS = 10_000, 256, 4


def shaped_rewards(ro: R.Rollouts, setting: dict) -> np.ndarray:
    r = ro.rewards.copy()
    if setting.get("conditioned"):
        success = r[..., 0]
        r[..., 1] = A.conditioned_reward(r[..., 1], success, 1.0)
        r[..., 2] = A.conditioned_reward(np.exp(-ro.effort_raw / EFFICIENCY_SCALE), success, 1.0)
    if "binary_effort" in setting:
        r[..., 2] = (ro.effort_raw <= setting["binary_effort"]).astype(float)
    return r


def diagnostics(rewards: np.ndarray, adv: np.ndarray) -> dict:
    """Group statistics of one batch: zero-advantage groups, distinct values, advantage-reward correlation."""
    zero = float((np.abs(adv).max(-1) < 1e-9).mean())
    distinct = float(np.mean([len(np.unique(np.round(a, 6))) for a in adv]))
    corr = []
    for k in range(rewards.shape[-1]):
        rk = rewards[..., k]
        ok = (rk.std(-1) > 1e-12) & (adv.std(-1) > 1e-12)
        if not ok.any():
            corr.append(float("nan"))
            continue
        a = adv[ok] - adv[ok].mean(-1, keepdims=True)
        x = rk[ok] - rk[ok].mean(-1, keepdims=True)
        c = (a * x).sum(-1) / np.sqrt((a * a).sum(-1) * (x * x).sum(-1))
        corr.append(float(c.mean()))
    return {"zero_adv_groups": zero, "distinct_per_group": distinct, "corr": corr}


def run(job: tuple[str, str, int]) -> dict:
    method, name, seed = job
    setting = SETTINGS[name]
    rng = np.random.default_rng(seed)
    theta = np.full(R.T, np.log(INIT_GAIN / (1 - INIT_GAIN)))
    m1, m2 = np.zeros_like(theta), np.zeros_like(theta)
    curve, diag = [], []
    for it in range(UPDATES):
        q0, target = R.sample_starts(rng, B)
        ro = R.rollout(theta, q0, target, G, rng, setting["effort_scale"])
        rewards = shaped_rewards(ro, setting)
        adv = A.advantages(method, rewards, setting.get("weights"))
        grad = (adv[..., None] * ro.score).mean((0, 1)) / R.T  # token-mean form: 1/T for each rollout
        m1 = 0.9 * m1 + 0.1 * grad
        m2 = 0.999 * m2 + 0.001 * grad**2
        theta = theta + LR * (m1 / (1 - 0.9 ** (it + 1))) / (np.sqrt(m2 / (1 - 0.999 ** (it + 1))) + 1e-8)
        if it % 10 == 0 or it == UPDATES - 1:
            curve.append([it, float(ro.rewards[..., 0].mean()), float(ro.rewards[..., 1].mean()),
                          float(ro.effort_raw.mean())])
        diag.append(diagnostics(rewards, adv))
    test_rng = np.random.default_rng(TEST_SEED)
    q0, target = R.sample_starts(test_rng, TEST_STARTS)
    ro = R.rollout(theta, q0, target, TEST_ROLLOUTS, test_rng, 1.0)
    return {
        "method": method, "setting": name, "seed": seed,
        "test": {"success": float(ro.rewards[..., 0].mean()), "limit": float(ro.rewards[..., 1].mean()),
                 "effort": float(ro.effort_raw.mean()), "final_error_m": float(ro.final_error.mean()),
                 "success_and_limit": float((ro.rewards[..., 0] * ro.rewards[..., 1]).mean())},
        "gains": (1 / (1 + np.exp(-theta))).round(4).tolist(),
        "curve": curve,
        "diagnostics": {
            "zero_adv_groups": float(np.mean([d["zero_adv_groups"] for d in diag])),
            "distinct_per_group": float(np.mean([d["distinct_per_group"] for d in diag])),
            "corr_success_limit_effort": np.nanmean([d["corr"] for d in diag], 0).round(4).tolist(),
        },
    }


def interval(x: list[float]) -> dict:
    from scipy import stats

    x = np.asarray(x, float)
    n = len(x)
    half = float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"mean": float(x.mean()), "ci95": [float(x.mean() - half), float(x.mean() + half)], "n": n}


def summarize(runs: list[dict]) -> dict:
    out = {}
    for name in SETTINGS:
        out[name] = {}
        base = {r["seed"]: r for r in runs if r["setting"] == name and r["method"] == "grpo"}
        for method in METHODS:
            rs = sorted([r for r in runs if r["setting"] == name and r["method"] == method], key=lambda r: r["seed"])
            if not rs:
                continue
            entry = {k: interval([r["test"][k] for r in rs]) for k in rs[0]["test"]}
            entry["diagnostics"] = {
                "zero_adv_groups": interval([r["diagnostics"]["zero_adv_groups"] for r in rs]),
                "distinct_per_group": interval([r["diagnostics"]["distinct_per_group"] for r in rs]),
                "corr_success_limit_effort": np.nanmean([r["diagnostics"]["corr_success_limit_effort"] for r in rs],
                                                        0).round(3).tolist(),
            }
            if method != "grpo" and base:
                entry["minus_grpo_paired"] = {k: interval([r["test"][k] - base[r["seed"]]["test"][k] for r in rs])
                                              for k in ("success", "limit", "effort")}
            no_bn = {r["seed"]: r for r in runs if r["setting"] == name and r["method"] == "gdpo_no_bn"}
            if method == "gdpo" and no_bn:  # the effect of Eq. 6 alone
                entry["minus_gdpo_no_bn_paired"] = {k: interval([r["test"][k] - no_bn[r["seed"]]["test"][k] for r in rs])
                                                    for k in ("success", "limit", "effort")}
            out[name][method] = entry
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "reach_experiment.json"))
    ap.add_argument("--figdir", default=os.path.join(HERE, "figures"))
    args = ap.parse_args()
    jobs = [(m, s, seed) for s in SETTINGS for m in METHODS for seed in range(args.seeds)]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        runs = list(ex.map(run, jobs, chunksize=4))
    seconds = time.time() - t0
    init = run_init()
    result = {
        "config": {"updates": UPDATES, "starts_per_update": B, "rollouts_per_start": G, "lr": LR,
                   "init_gain": INIT_GAIN, "T": R.T, "dt": R.DT, "sigma": R.SIGMA,
                   "success_radius_m": R.SUCCESS_RADIUS, "speed_limit_rad_s": R.SPEED_LIMIT,
                   "test": {"seed": TEST_SEED, "starts": TEST_STARTS, "rollouts": TEST_ROLLOUTS},
                   "settings": SETTINGS, "seeds": list(range(args.seeds)), "interval": "95 % t-interval over seeds",
                   "efficiency_scale": EFFICIENCY_SCALE},
        "init_policy_test": init,
        "seconds": round(seconds, 1), "workers": args.workers,
        "summary": summarize(runs),
        "runs": runs,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=0)
    print(f"{len(runs)} runs in {seconds:.0f} s")
    for name, block in result["summary"].items():
        for m, e in block.items():
            print(f"{name:12s} {m:12s} success {e['success']['mean']:.3f} limit {e['limit']['mean']:.3f} "
                  f"effort {e['effort']['mean']:6.2f}")
    draw(result, args.figdir)


def run_init() -> dict:
    """The start policy (all gains 0.3) on the test starts."""
    test_rng = np.random.default_rng(TEST_SEED)
    q0, target = R.sample_starts(test_rng, TEST_STARTS)
    theta = np.full(R.T, np.log(INIT_GAIN / (1 - INIT_GAIN)))
    ro = R.rollout(theta, q0, target, TEST_ROLLOUTS, test_rng, 1.0)
    return {"success": float(ro.rewards[..., 0].mean()), "limit": float(ro.rewards[..., 1].mean()),
            "effort": float(ro.effort_raw.mean())}


COLORS = {"grpo": "#257de0", "gdpo": "#f47230", "grpo_no_std": "#00b894", "gdpo_no_bn": "#f2a600"}


def draw(result: dict, figdir: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(figdir, exist_ok=True)
    summ = result["summary"]
    names = list(SETTINGS)
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.0), layout="constrained", sharey=True)
    for ax, (metric, label) in zip(axes, [("success", "success rate"), ("limit", "speed limit kept"),
                                          ("effort", "joint-speed effort (rad^2/s)")]):
        for j, m in enumerate(METHODS):
            ys = np.arange(len(names)) + (j - 1.5) * 0.18
            for y, name in zip(ys, names):
                e = summ[name][m][metric]
                ax.plot(e["ci95"], [y, y], color=COLORS[m], lw=2)
                ax.plot(e["mean"], y, "o", color=COLORS[m], ms=8, mec="white", mew=1.5,
                        label=NAMES[m] if name == names[0] else None)
        ax.axvline(result["init_policy_test"][metric], color="#9c9c9c", lw=1, ls="-")
        ax.set_title(label, fontsize=10, color="#191919")
        ax.grid(True, axis="x", color="#e5e5e5", lw=1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(names)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Arm reach, test on 256 new starts x 4 rollouts: mean and 95 % interval over 20 seeds "
                 "(grey line: start policy)", fontsize=10)
    fig.savefig(os.path.join(figdir, "reach_experiment.png"), dpi=130)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    name = "scale_1"
    for ax, (k, label) in zip(axes, [(1, "success rate"), (2, "speed limit kept"), (3, "joint-speed effort")]):
        for m in ("grpo", "gdpo"):
            for nm, ls in ((name, "-"), ("weights", "--")):
                rs = [r for r in result["runs"] if r["setting"] == nm and r["method"] == m]
                x = [c[0] for c in rs[0]["curve"]]
                y = np.mean([[c[k] for c in r["curve"]] for r in rs], 0)
                ax.plot(x, y, color=COLORS[m], lw=2, ls=ls, label=f"{NAMES[m]}, {nm}")
        ax.set_title(label, fontsize=10, color="#191919")
        ax.set_xlabel("update", color="#666666")
        ax.grid(True, color="#e5e5e5", lw=1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Training batches, mean of 20 seeds: equal weights (scale_1, solid) and weights 1, 0.25, 0.25 "
                 "(dashed)", fontsize=10)
    fig.savefig(os.path.join(figdir, "reach_curves.png"), dpi=130)


if __name__ == "__main__":
    main()
