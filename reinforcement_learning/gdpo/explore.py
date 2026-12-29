# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
#     "wigglystuff==0.6.2",
#     "numpy",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import math

    import numpy as np


@app.function
def group_norm(x, eps=0.0):
    """Eq. 2 and Eq. 4 of the GDPO paper: (x - group mean) / group sample std along the last axis.

    A group with std 0 gets the advantage 0. eps > 0 divides by std + eps, as the upstream TRL code does.
    """
    x = np.asarray(x, dtype=float)
    c = x - x.mean(axis=-1, keepdims=True)
    s = x.std(axis=-1, ddof=1, keepdims=True)
    if eps > 0:
        return c / (s + eps)
    return np.where(s > 0, c / np.where(s > 0, s, 1.0), 0.0)


@app.function
def grpo(rewards, weights):
    """GRPO with several rewards: Eq. 1 (weighted sum) and Eq. 2. rewards has the shape (..., G, n)."""
    r = np.asarray(rewards, dtype=float)
    return group_norm((r * np.asarray(weights, dtype=float)).sum(axis=-1))


@app.function
def grpo_no_std(rewards, weights):
    """GRPO without the std division (Dr. GRPO): only the group mean is removed."""
    r_sum = (np.asarray(rewards, dtype=float) * np.asarray(weights, dtype=float)).sum(axis=-1)
    return r_sum - r_sum.mean(axis=-1, keepdims=True)


@app.function
def gdpo_sum(rewards, weights):
    """GDPO before the batch normalization: Eq. 4 for each reward, then the weighted sum of Eq. 7."""
    r = np.asarray(rewards, dtype=float)
    per_reward = np.swapaxes(group_norm(np.swapaxes(r, -1, -2)), -1, -2)
    return (per_reward * np.asarray(weights, dtype=float)).sum(axis=-1)


@app.function
def batch_norm(a):
    """Eq. 6: (A - batch mean) / batch sample std over all rollouts of all groups."""
    a = np.asarray(a, dtype=float)
    s = a.std(ddof=1)
    return (a - a.mean()) / s if s > 0 else np.zeros_like(a)


@app.function
def multisets(k, g, start=0):
    """All nondecreasing index tuples of length g from range(start, k): the groups when the rollout order does not count."""
    if g == 0:
        return [()]
    return [(i,) + rest for i in range(start, k) for rest in multisets(k, g - 1, i)]


@app.function
def reward_groups(g, n):
    """Every group of g rollouts with n binary rewards, rollout order ignored: shape (M, g, n)."""
    tuples = np.array([[(t >> (n - 1 - j)) & 1 for j in range(n)] for t in range(2**n)], dtype=float)
    idx = np.array(multisets(2**n, g), dtype=int)
    return tuples[idx]


@app.function
def distinct_groups(adv, decimals=6):
    """Number of distinct advantage groups: sorted advantage vectors that differ at 6 decimals."""
    s = np.sort(np.round(np.asarray(adv, dtype=float), decimals) + 0.0, axis=-1)
    return int(len(np.unique(s, axis=0)))


@app.function
def collapse_counts(g, n):
    """Distinct advantage groups of GRPO, GRPO w/o std and GDPO for all binary reward groups (Figure 3 rule)."""
    groups = reward_groups(g, n)
    w = np.ones(n)
    return {
        "groups": int(len(groups)),
        "grpo": distinct_groups(grpo(groups, w)),
        "grpo_no_std": distinct_groups(grpo_no_std(groups, w)),
        "gdpo": distinct_groups(gdpo_sum(groups, w)),
    }


@app.function
def scale_batch(seed=0, groups=64, rollouts=8):
    """A fixed batch for section 3: success ~ Bernoulli(0.5), effort = -(lognormal), as in the arm reach task."""
    rng = np.random.default_rng(seed)
    success = (rng.random((groups, rollouts)) < 0.5).astype(float)
    effort = -np.exp(rng.normal(1.0, 0.5, (groups, rollouts)))
    return success, effort


@app.function
def mean_group_corr(adv, reward):
    """Mean over groups of the correlation between the advantage and one reward (groups with std 0 skipped)."""
    a = adv - adv.mean(-1, keepdims=True)
    x = reward - reward.mean(-1, keepdims=True)
    den = np.sqrt((a * a).sum(-1) * (x * x).sum(-1))
    ok = den > 1e-12
    return float(((a * x).sum(-1)[ok] / den[ok]).mean())


@app.function
def scale_curves(w_effort, ks):
    """For each effort scale 10^k: how strongly the GRPO and the GDPO advantages follow success and effort."""
    success, effort = scale_batch()
    rows = []
    for k in ks:
        r = np.stack([success, 10.0**k * effort], -1)
        a_grpo = grpo(r, [1.0, 1.0])
        a_gdpo = batch_norm(gdpo_sum(r, [1.0, w_effort]))
        rows.append({
            "k": float(k),
            "grpo_success": mean_group_corr(a_grpo, success), "grpo_effort": mean_group_corr(a_grpo, effort),
            "gdpo_success": mean_group_corr(a_gdpo, success), "gdpo_effort": mean_group_corr(a_gdpo, effort),
        })
    return rows


@app.function
def recall_cards():
    """Questions and answers to repeat on a later day."""
    return [
        ("What does GRPO normalize when there are several rewards?",
         "The sum of the rewards, once per group: (sum - group mean) / group std (Eq. 1 and Eq. 2)."),
        ("What does GDPO normalize?",
         "Each reward separately inside its group (Eq. 4). Then it adds the results (Eq. 5 or Eq. 7) and "
         "normalizes the sum once over the whole batch (Eq. 6)."),
        ("Why can GRPO not tell (0, 1) from (0, 2) in a group of 2 rollouts?",
         "Both give the advantages (-0.7071, 0.7071): the std division removes the size of the gap."),
        ("What does GDPO give for r1 = (1, 1, 0), r2 = (0, 0, 1)?",
         "Zero for every rollout: with two binary rewards and a constant total, A2 = -A1, so the sum is 0."),
        ("What does the reward scale do in GDPO?",
         "Nothing: GDPO is invariant to a positive scale and a shift of each reward. Only the weights of Eq. 7 set the "
         "priority."),
    ]


@app.function
def test_toy_values():
    """GRPO for the totals (0, 1) gives -+1/sqrt(2); GDPO for (0, 2) gives -+sqrt(2) (Section 2 and 3.1)."""
    a = grpo([[[0, 0], [1, 0]]], [1, 1])[0]
    m, s = 0.5, math.sqrt(((0 - 0.5) ** 2 + (1 - 0.5) ** 2) / (2 - 1))
    assert np.allclose(a, [(0 - m) / s, (1 - m) / s])
    assert np.allclose(gdpo_sum([[[0, 0], [1, 1]]], [1, 1])[0], [-math.sqrt(2), math.sqrt(2)])


@app.function
def test_counts_equal_figure3():
    """Figure 3 of the paper, 2 binary rewards, G = 2..6 (values read from the vector figure of the arXiv source)."""
    paper = {"grpo": [2, 4, 7, 11, 16], "grpo_no_std": [3, 6, 10, 15, 21], "gdpo": [3, 6, 14, 26, 38]}
    for i, g in enumerate(range(2, 7)):
        c = collapse_counts(g, 2)
        assert all(c[m] == paper[m][i] for m in paper), (g, c)


@app.function
def test_group_count_is_a_binomial():
    """The number of groups is the number of multisets: C(2^n + G - 1, G)."""
    for g, n in [(2, 1), (3, 2), (5, 2), (4, 3)]:
        assert len(reward_groups(g, n)) == math.comb(2**n + g - 1, g)


@app.function
def test_two_binary_rewards_constant_total_give_zero():
    """Section 3.1 example: r1 = (1, 1, 0), r2 = (0, 0, 1). The paper says non-zero; the value is exactly 0."""
    assert np.allclose(gdpo_sum([[[1, 0], [1, 0], [0, 1]]], [1, 1]), 0.0)


@app.function
def test_gdpo_ignores_the_reward_scale():
    """A positive scale and a shift of one reward do not change the GDPO advantages."""
    rng = np.random.default_rng(1)
    r = rng.normal(size=(5, 6, 2))
    r2 = r * np.array([1.0, 50.0]) + np.array([0.0, -3.0])
    assert np.allclose(gdpo_sum(r, [1, 1]), gdpo_sum(r2, [1, 1]))
    assert not np.allclose(grpo(r, [1, 1]), grpo(r2, [1, 1]))


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # GDPO: one normalization for each reward

    A robot policy gets several rewards for one try: success, a speed limit, an effort cost.
    GRPO adds them and normalizes the sum inside a group of tries from the same start.
    GDPO (Liu et al., arXiv 2601.05242) normalizes each reward first, then adds the results.
    This notebook lets you move the rewards and watch both advantages.

    | Where this idea lives in the repository | File |
    |---|---|
    | The lesson | [`README.md`](README.md) |
    | The advantages, NumPy and PyTorch | [`advantages.py`](advantages.py), [`advantages_torch.py`](advantages_torch.py) |
    | The collapse count of Figure 3 | [`collapse.py`](collapse.py) |
    | The arm reach experiment | [`experiment.py`](experiment.py), [`reach_task.py`](reach_task.py) |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Four tries, two rewards

    One group has $G = 4$ rollouts. Reward 1 is success, 0 or 1. Reward 2 is a second score, here with a scale $s$.
    GRPO computes $A_i = (r_i - \bar r)/\sigma_r$ for the sum $r_i = r_{1,i} + r_{2,i}$ (Eq. 1 and 2).
    GDPO computes $A_{k,i} = (r_{k,i} - \bar r_k)/\sigma_k$ for each reward $k$ and adds them (Eq. 4 and 5).

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    group = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"r_1 &= (\note{a}{\tangle{a1}}, \tangle{a2}, \tangle{a3}, \tangle{a4}) \\"
                r"r_2 &= \note{s}{\tangle{s}} \cdot (\note{b}{\tangle{b1}}, \tangle{b2}, \tangle{b3}, \tangle{b4})"
                r"\end{aligned}"
            ),
            parameters={
                "a1": {"value": 0, "min_value": 0, "max_value": 1, "step": 1, "digits": 0, "color": DATA},
                "a2": {"value": 1, "min_value": 0, "max_value": 1, "step": 1, "digits": 0, "color": DATA},
                "a3": {"value": 1, "min_value": 0, "max_value": 1, "step": 1, "digits": 0, "color": DATA},
                "a4": {"value": 0, "min_value": 0, "max_value": 1, "step": 1, "digits": 0, "color": DATA},
                "s": {"value": 1.0, "min_value": 0.1, "max_value": 20, "step": 0.1, "digits": 1, "color": MODEL},
                "b1": {"value": 1.0, "min_value": 0, "max_value": 1, "step": 0.1, "digits": 1, "color": DATA},
                "b2": {"value": 0.0, "min_value": 0, "max_value": 1, "step": 0.1, "digits": 1, "color": DATA},
                "b3": {"value": 0.5, "min_value": 0, "max_value": 1, "step": 0.1, "digits": 1, "color": DATA},
                "b4": {"value": 0.0, "min_value": 0, "max_value": 1, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={"a": "success of each try", "s": "scale of reward 2", "b": "second reward"},
            theme="light",
        )
    )
    return (group,)


@app.cell(hide_code=True)
def _(ObservablePlot, group, mo):
    _v = group.values
    _r = np.array([[[_v[f"a{i}"], _v["s"] * _v[f"b{i}"]] for i in range(1, 5)]], dtype=float)
    adv_grpo = grpo(_r, [1.0, 1.0])[0]
    adv_gdpo = gdpo_sum(_r, [1.0, 1.0])[0]
    _rows = []
    for _i in range(4):
        _rows.append({"rollout": f"try {_i + 1}", "method": "GRPO", "a": float(adv_grpo[_i])})
        _rows.append({"rollout": f"try {_i + 1}", "method": "GDPO", "a": float(adv_gdpo[_i])})
    group_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            fx: { label: null },
            x: { axis: null },
            y: { grid: true, label: "advantage" },
            color: { legend: true, domain: ["GRPO", "GDPO"], range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.ruleY([0]),
                Plot.barY(rows, { fx: "rollout", x: "method", y: "a", fill: "method" }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=620,
        height=280,
    )
    _fmt = lambda a: ", ".join(f"{x:+.3f}" for x in a)
    mo.vstack(
        [
            group,
            group_plot,
            mo.md(
                rf"""
                GRPO: $({_fmt(adv_grpo)})$. GDPO before Eq. 6: $({_fmt(adv_gdpo)})$.
                Blue: GRPO. Brown: GDPO. Both sum to 0 in the group.
                """
            ),
        ],
        gap=0.6,
    )
    return adv_gdpo, adv_grpo


@app.cell(hide_code=True)
def _(adv_gdpo, adv_grpo, group, mo):
    _v = group.values
    _corr = float(np.corrcoef(adv_grpo, adv_gdpo)[0, 1]) if np.std(adv_grpo) > 0 and np.std(adv_gdpo) > 0 else 0.0
    mo.md(rf"""
    **Analogy.** GRPO grades the total of two exams. GDPO grades each exam on its own curve, then adds the grades.
    A big exam with large marks then cannot drown a small exam.

    **Do.** Predict first, then drag to check:

    1. Drag $s$ from 1 to 20. Which bars change, and which stay?
    2. Set $r_1 = (1, 1, 0, 0)$ and $r_2 = (0, 0, 1, 1)$ with $s = 1$. What do both methods give?
    3. Set all four successes to 1. What part of GDPO is left?

    **Observe.** The scale is now $s = {_v["s"]:.1f}$. The correlation of the two advantage vectors is ${_corr:.3f}$.
    GDPO does not change with $s$: each reward has its own std. GRPO follows the reward with the larger spread.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The collapse: how many different advantage groups?

    Take every group of $G$ rollouts with $n$ binary rewards. Two groups are the same when their sorted advantages agree.
    GRPO sees only the totals, and the std division removes their size. GDPO sees each reward.
    Figure 3 of the paper counts the distinct groups. The helper `collapse_counts` counts them again here.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    sizes = mo.ui.anywidget(
        TangleLatex(
            latex=r"G = \note{g}{\tangle{g}}, \quad n = \note{n}{\tangle{n}}",
            parameters={
                "g": {"value": 4, "min_value": 2, "max_value": 8, "step": 1, "digits": 0, "color": MODEL},
                "n": {"value": 2, "min_value": 1, "max_value": 3, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"g": "rollouts in a group", "n": "binary rewards"},
            theme="light",
        )
    )
    return (sizes,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, sizes):
    _g, _n = int(sizes.values["g"]), int(sizes.values["n"])
    counts = collapse_counts(_g, _n)
    _rows = []
    for _gg in range(2, 9):
        _c = collapse_counts(_gg, _n)
        for _m, _name in [("grpo", "GRPO"), ("grpo_no_std", "GRPO w/o std"), ("gdpo", "GDPO")]:
            _rows.append({"G": _gg, "count": _c[_m], "method": _name})
    _now = [r for r in _rows if r["G"] == _g]
    count_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            y: { type: "log", grid: true, label: "distinct advantage groups" },
            x: { label: "rollouts G" },
            color: { legend: true, domain: ["GRPO", "GRPO w/o std", "GDPO"], range: ["#246bce", "#147a68", "#b45b1b"] },
            marks: [
                Plot.line(rows, { x: "G", y: "count", stroke: "method", strokeWidth: 2 }),
                Plot.dot(now, { x: "G", y: "count", fill: "method", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "now": _now},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            sizes,
            count_plot,
            mo.md(
                rf"""
                $G = {_g}$, $n = {_n}$: {counts["groups"]} reward groups. Distinct advantage groups:
                GRPO {counts["grpo"]}, GRPO w/o std {counts["grpo_no_std"]}, GDPO {counts["gdpo"]}.
                """
            ),
        ],
        gap=0.6,
    )
    return (counts,)


@app.cell(hide_code=True)
def _(counts, mo, sizes):
    _n = int(sizes.values["n"])
    mo.md(rf"""
    **Analogy.** GRPO reads only the total score of a team. GDPO reads the score of each player.

    **Do.** Predict first, then drag to check:

    1. Set $n = 1$. Is there a difference between GRPO and GDPO?
    2. Move $G$ from 2 to 8 with $n = 2$. Which line grows fastest?

    **Observe.** With $n = {_n}$, GDPO keeps {counts["gdpo"]} of the {counts["groups"]} groups apart.
    GRPO keeps {counts["grpo"]} of them apart. With one reward the two methods give the same groups.
    More distinct groups is not the same as better learning: section 3 shows a case where it hurts.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The scale trap

    The arm reach experiment of this lesson has a success reward and an effort cost. In GRPO the effort cost has a
    scale $\lambda = 10^k$, and that scale acts as a hidden weight. GDPO removes the scale, so only the weight $w$ of
    Eq. 7 decides. The plot shows how strongly each advantage follows success (correlation in the group).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    trap = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"r &= r_{\text{succ}} + 10^{\note{k}{\tangle{k}}} \cdot r_{\text{eff}} \\"
                r"A_{\text{GDPO}} &= A_{\text{succ}} + \note{w}{\tangle{w}} \cdot A_{\text{eff}}"
                r"\end{aligned}"
            ),
            parameters={
                "k": {"value": 0.0, "min_value": -2, "max_value": 2, "step": 0.1, "digits": 1, "color": MODEL},
                "w": {"value": 1.0, "min_value": 0, "max_value": 2, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={"k": "log10 of the effort scale", "w": "GDPO weight of effort"},
            theme="light",
        )
    )
    return (trap,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, trap):
    _k, _w = trap.values["k"], trap.values["w"]
    _ks = np.round(np.arange(-2.0, 2.01, 0.1), 2)
    _curve = scale_curves(_w, _ks)
    now_trap = scale_curves(_w, [_k])[0]
    _rows = []
    for _r in _curve:
        _rows.append({"k": _r["k"], "c": _r["grpo_success"], "method": "GRPO"})
        _rows.append({"k": _r["k"], "c": _r["gdpo_success"], "method": "GDPO"})
    _now = [{"k": _k, "c": now_trap["grpo_success"], "method": "GRPO"},
            {"k": _k, "c": now_trap["gdpo_success"], "method": "GDPO"}]
    trap_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            y: { domain: [0, 1], grid: true, label: "corr(advantage, success)" },
            x: { label: "k: effort scale 10^k" },
            color: { legend: true, domain: ["GRPO", "GDPO"], range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.line(rows, { x: "k", y: "c", stroke: "method", strokeWidth: 2 }),
                Plot.dot(now, { x: "k", y: "c", fill: "method", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "now": _now},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            trap,
            trap_plot,
            mo.md(
                rf"""
                At $k = {_k:.1f}$: GRPO follows success with correlation {now_trap["grpo_success"]:.3f} and effort with
                {now_trap["grpo_effort"]:.3f}. GDPO with $w = {_w:.2f}$: success {now_trap["gdpo_success"]:.3f},
                effort {now_trap["gdpo_effort"]:.3f}. A fixed batch: 64 groups of 8 tries, seed 0.
                """
            ),
        ],
        gap=0.6,
    )
    return (now_trap,)


@app.cell(hide_code=True)
def _(mo, now_trap, trap):
    mo.md(rf"""
    **Analogy.** In GRPO, a cost in millijoules shouts louder than the same cost in joules. GDPO hears every reward at
    the same volume, and the weight $w$ is the volume knob.

    **Do.** Predict first, then drag to check:

    1. Drag $k$ from $-2$ to $2$. Which line moves?
    2. Find the $w$ where GDPO follows success as GRPO does at $k = -1$.

    **Observe.** Now $w = {trap.values["w"]:.2f}$ and GDPO follows success with {now_trap["gdpo_success"]:.3f} for every $k$.
    In the arm experiment, equal weights let effort win: the arm stopped moving. Smaller effort weights fixed it (README).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: why GRPO maps (0, 1) and (0, 2) to the same advantages": mo.md(r"""
            For two rollouts with totals $(0, c)$ the mean is $c/2$ and the sample std is $c/\sqrt{2}$.
            So $A = \big((0 - c/2), (c - c/2)\big)/(c/\sqrt 2) = (-1/\sqrt 2, 1/\sqrt 2)$ for every $c > 0$.
            The test `test_toy_values` checks this.
            """),
            "Derivation: two binary rewards with a constant total give zero": mo.md(r"""
            If $r_{1,i} + r_{2,i} = c$ for every rollout, then $r_2 = c - r_1$. So $r_2 - \bar r_2 = -(r_1 - \bar r_1)$
            and $\sigma_2 = \sigma_1$. Then $A_2 = -A_1$ and $A_1 + A_2 = 0$.
            The paper's example $r_1 = (1, 1, 0)$, $r_2 = (0, 0, 1)$ has this form. The test
            `test_two_binary_rewards_constant_total_give_zero` checks it.
            """),
            "Derivation: GDPO ignores the scale of a reward": mo.md(r"""
            Replace $r_k$ by $a\,r_k + b$ with $a > 0$. The mean becomes $a\,\bar r_k + b$, the std $a\,\sigma_k$.
            The ratio $(r_k - \bar r_k)/\sigma_k$ does not change. The test `test_gdpo_ignores_the_reward_scale` checks it.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A team adds a new reward "answer in under 200 tokens", worth 0 or 1. With GRPO they
            give it the weight 0.1. What does the weight 0.1 mean in GDPO, and why is it not the same?
            """),
            mo.accordion({"Answer": mo.md(r"""
            In GDPO the new reward gets its own group normalization first. Its advantage then has a std near 1, as the
            others have. The weight 0.1 scales this unit-size signal. In GRPO the weight scales the raw 0 or 1.
            Its share of the sum also depends on the spread of the other rewards.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and section 3, then Section 3.2 of the paper.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 5. Recall\n\nAnswer each question from memory, then open it."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
