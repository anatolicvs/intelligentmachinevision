"""Behavioral cloning vs DAgger on a toy lane: measure how the error grows with the horizon T.

Plain words. A car must stay in the middle lane. The expert always steers back to the middle. The learner copies
the expert, but it makes a mistake with probability eps in every state it has trained on. Behavioral cloning (BC) trains only on the expert's states, so after one mistake the car is lost.
In a state it never saw, it repeats its most common training label ("keep straight"), so it stays off the middle.
DAgger also trains on the states the learner itself reaches, labeled by the expert, so it learns to recover.

Slides (ICML 2018 Imitation Learning tutorial, Yue and Le; this folder):
  S28: BC with training error eps has a T-step trajectory error O(T^2 eps) (paraphrasing Ross and Bagnell 2010).
  S32: the sequential learning reduction: roll out pi_{m-1}, ask the expert on the visited states, train pi_m on the
       union P_1 ... P_m (data aggregation, DAgger).
The slides give no O(eps T) bound for DAgger (S33 shows only the no-regret rate). The linear growth that this lab
measures for DAgger is our experiment, and Ross, Gordon, Bagnell (AISTATS 2011) state it as a theorem.

Run from imitation_learning/:  pixi run --frozen python tutorials/icml2018_il/compounding_error_lab.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LANE_HALF_WIDTH = 50  # states -50 ... 50; 0 is the middle of the lane
ACTIONS = (-1, 0, +1)  # steer left, keep, steer right


def expert(x: int) -> int:
    """Steer back to the middle: the action index of -sign(x)."""
    return ACTIONS.index(int(-np.sign(x)))


class TabularLearner:
    """A lookup table: the majority expert label per state. With probability eps it picks a wrong action
    (eps = its training error, S28). In a state without data it falls back to the most common training label,
    as a classifier extrapolates. For BC that label is "keep": the car stays off the middle (worst case of S28)."""

    def __init__(self, eps: float):
        self.eps = eps
        self.table: dict[int, int] = {}
        self.default = ACTIONS.index(0)

    def fit(self, states, labels):
        votes: dict[int, list] = {}
        for s, a in zip(states, labels):
            votes.setdefault(int(s), []).append(int(a))
        self.table = {s: int(np.bincount(v, minlength=3).argmax()) for s, v in votes.items()}
        self.default = int(np.bincount([int(a) for a in labels], minlength=3).argmax())

    def act(self, x: int, rng: np.random.Generator) -> int:
        if x not in self.table:
            return self.default
        if rng.random() < self.eps:
            return int(rng.choice([a for a in range(3) if a != self.table[x]]))
        return self.table[x]


def rollout(policy, T: int, rng: np.random.Generator):
    """Start in the middle. Cost 1 for each step outside the middle (the 0-1 loss against the expert path)."""
    x, states, cost = 0, [], 0
    for _ in range(T):
        states.append(x)
        x = int(np.clip(x + ACTIONS[policy(x)], -LANE_HALF_WIDTH, LANE_HALF_WIDTH))
        cost += int(x != 0)
    return states, cost


def train_bc(eps: float, T: int, n_demos: int, rng) -> TabularLearner:
    """BC: expert demonstrations only. The expert never leaves the middle, so the data holds only x = 0."""
    states = [s for _ in range(n_demos) for s in rollout(expert, T, rng)[0]]
    learner = TabularLearner(eps)
    learner.fit(states, [expert(s) for s in states])
    return learner


def train_dagger(eps: float, T: int, iterations: int, rollouts_per_iter: int, rng) -> TabularLearner:
    """DAgger (S32, data aggregation): roll out the current learner, label its states by the expert, refit on all."""
    states = [s for _ in range(rollouts_per_iter) for s in rollout(expert, T, rng)[0]]  # pi_0 = expert demos
    learner = TabularLearner(eps)
    learner.fit(states, [expert(s) for s in states])
    for _ in range(iterations):
        for _ in range(rollouts_per_iter):
            states += rollout(lambda x: learner.act(x, rng), T, rng)[0]
        learner.fit(states, [expert(s) for s in states])
    return learner


def expected_cost(learner, T: int, episodes: int, rng) -> float:
    return float(np.mean([rollout(lambda x: learner.act(x, rng), T, rng)[1] for _ in range(episodes)]))


def run(eps=0.01, horizons=(10, 20, 40, 80, 160), seeds=(0, 1, 2, 3, 4), episodes=2000):
    rows = []
    for T in horizons:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            bc = train_bc(eps, T, n_demos=20, rng=rng)
            dg = train_dagger(eps, T, iterations=10, rollouts_per_iter=20, rng=rng)
            rows.append({"T": T, "seed": seed, "bc_cost": expected_cost(bc, T, episodes, rng),
                         "dagger_cost": expected_cost(dg, T, episodes, rng)})
    summary = {}
    for name in ("bc_cost", "dagger_cost"):
        means = [np.mean([r[name] for r in rows if r["T"] == T]) for T in horizons]
        slope = float(np.polyfit(np.log(horizons), np.log(means), 1)[0])
        summary[name] = {"mean_by_T": dict(zip(map(str, horizons), [round(m, 3) for m in means])),
                         "loglog_slope": round(slope, 3)}
    return {"eps": eps, "horizons": list(horizons), "summary": summary, "rows": rows}


def main():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_imv")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = run()
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    (out / "compounding_error.json").write_text(json.dumps(res, indent=1))
    Ts = np.array(res["horizons"])
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=140)
    for name, col, lab in (("bc_cost", "#dc2626", "Behavioral cloning"), ("dagger_cost", "#2563eb", "DAgger")):
        m = [res["summary"][name]["mean_by_T"][str(T)] for T in Ts]
        ax.loglog(Ts, m, "-o", color=col, label=f"{lab} (slope {res['summary'][name]['loglog_slope']:.2f})")
    ax.loglog(Ts, res["eps"] * Ts**2 / 2, ":", color="#dc2626", alpha=0.6, label="eps T^2 / 2")
    ax.loglog(Ts, res["eps"] * Ts, ":", color="#2563eb", alpha=0.6, label="eps T")
    ax.set_xlabel("horizon T (steps)")
    ax.set_ylabel("expected cost per episode")
    ax.set_title(f"Compounding error, eps = {res['eps']} (5 seeds x 2000 episodes)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "compounding_error.png")
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
