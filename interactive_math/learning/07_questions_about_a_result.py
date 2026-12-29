# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import math

    import numpy as np


@app.function
def score_chances(n, p):
    """Chance of 0, 1, ..., n successes in n episodes, for a policy with the true success rate p."""
    return np.array([math.comb(n, k) * p**k * (1.0 - p) ** (n - k) for k in range(n + 1)])


@app.function
def best_score_chances(policies, n, p):
    """The same for the best score among equally good policies: P(best <= k) = P(one score <= k)^policies."""
    below = np.cumsum(score_chances(n, p)) ** policies
    return np.diff(below, prepend=0.0)


@app.function
def luck_of_the_best(policies, n, p):
    """How far the best score lies above the true rate p, on average."""
    return float(best_score_chances(policies, n, p) @ np.arange(n + 1)) / n - p


@app.function
def cases():
    """Questions with an answer from our own result files. Each bar is (label, percent, color role)."""
    return {
        "Is this the typical run, or only the best one?": {
            "bars": [("seed 0", 20, "gray"), ("seed 1", 53, "main"), ("seed 2", 35, "gray"), ("seed 3", 34, "gray"),
                     ("all four", 35.5, "other")],
            "about": "pi0.5 drives a simulated G1 humanoid: pick a tea tin and place it. 100 new episodes for each training seed.",
            "answer": "The best seed reaches 53 %. The four seeds together reach 142 of 400, which is 35.5 %. "
                      "Quote 53 % only for the file of seed 1. A new training run can end like any of the four.",
            "check": "Show every seed. Say which number describes the file and which one describes the method.",
            "source": "[`results/r2s_summary.json`](../../real2sim2real/results/r2s_summary.json)",
        },
        "Is this the end of the training, or its best moment?": {
            "bars": [("FQL, best", 53.67, "main"), ("FQL, end", 41.0, "other"), ("IQL, best", 29.67, "main"),
                     ("IQL, end", 20.33, "other"), ("SAC+BC, best", 30.0, "main"), ("SAC+BC, end", 14.67, "other")],
            "about": "Three methods learn soccer with a simulated ant from recorded data. Six seeds each, 50 test episodes for each seed.",
            "answer": "The best moment looks 9 to 15 points better than the end. A part of this gap is luck: the best of many noisy tests. "
                      "Another part can be real, because a policy can get worse again. We report the end.",
            "check": "Fix the moment before the training starts. Or pick the best moment and test it again on new episodes.",
            "source": "[`results/summary.json`](../../reinforcement_learning/offline_actor_critic/results/summary.json)",
        },
        "Good compared to what?": {
            "bars": [("G1, teacher", 43.5, "main"), ("G1, policy", 36.0, "other"),
                     ("TidyBot, teacher", 93.0, "main"), ("TidyBot, policy", 3.5, "other")],
            "about": "Two simulated robots learn to lift an object from a kitchen counter. The teacher is a program that made the examples. "
                     "Each bar is a test on layouts that the training did not use.",
            "answer": "36 % sounds weak, but the teacher itself succeeds in only 43.5 %. So this policy stays 7.5 points behind its teacher. "
                      "The other policy reaches 3.5 %, and its teacher 93 %. There the learning failed.",
            "check": "Put a simple alternative beside each score: the teacher, a classic controller, or the model without training.",
            "source": "[`results/r2s_summary.json`](../../real2sim2real/results/r2s_summary.json) and "
                      "[the page about the policies](../../real2sim2real/docs/robots.md)",
        },
        "Did your new idea help, or only the longer training?": {
            "bars": [("classic controller", 40.2, "gray"), ("two stages, 100M", 78.0, "main"), ("one stage, 100M", 85.9, "other"),
                     ("one stage, 50M", 81.4, "other")],
            "about": "A simulated drone flies through gates. The idea: train on an easy course first. 256 new flights for each of three seeds.",
            "answer": "Two stages reach 78 %, far above the classic controller with 40 %. It is tempting to praise the easy first stage. "
                      "But training on the hard course from the start gives 86 % with the same number of steps, and 81 % with half of them. So the easy stage did not help.",
            "check": "Remove the new part, keep the same training time, and test again. This is called an ablation.",
            "source": "[`results/summary.json`](../../integrations/drone_mujoco/rl/results/summary.json)",
        },
        "What happens when the test gets harder?": {
            "bars": [("exact, own grip", 92, "main"), ("exact, less grip", 92, "main"), ("exact, slippery", 92, "main"),
                     ("video, own grip", 92, "other"), ("video, less grip", 48, "other"), ("video, slippery", 0, "other")],
            "about": "A simulated arm lifts a tea tin in two copies of one room: exact shapes, and shapes measured from a video. "
                     "50 layouts for each bar. The friction of the fingers is 1.0, 0.2 and 0.05.",
            "answer": "With the normal grip both copies give 46 of 50, so they look equally good. "
                      "With slippery fingers the copy from the video falls to 24 and then to 0. The easy test could not see this difference.",
            "check": "Make the test harder step by step until something fails. Then you know where the limit is.",
            "source": "[the OpenArm README](../../real2sim2real/openarm/README.md)",
        },
    }


@app.function
def test_best_of_one_has_no_luck():
    assert abs(luck_of_the_best(1, 50, 0.3)) < 1e-12
    assert np.isclose(best_score_chances(6, 40, 0.5).sum(), 1.0)


@app.function
def test_luck_against_a_simulation():
    scores = np.random.default_rng(0).binomial(20, 0.5, (200_000, 4)).max(axis=1) / 20
    assert abs(scores.mean() - 0.5 - luck_of_the_best(4, 20, 0.5)) < 0.002   # about 10 standard errors


@app.function
def test_pooled_rate_of_the_seeds():
    bars = [value for _, value, _ in cases()["Is this the typical run, or only the best one?"]["bars"]]
    assert np.isclose(np.mean(bars[:4]), bars[4])


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    return ObservablePlot, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # How do you know? Questions that readers ask about a result

    You publish a robot policy and write "it succeeds in 53 % of the episodes". Soon somebody asks: how do you know?
    That is not an attack.

    Think of a friend who says "I am great at darts, I hit the center". You would ask: how often did you throw?
    Was that your best evening? From which distance? The questions about a robot are the same ones.

    This chapter answers them with our own results, also where the answer is not flattering.
    [The chapter before](06_choosing_a_policy.py) follows one such question from start to end.

    ## 1. The best of several is partly lucky

    Take some policies that are all **equally good**. Test each one, and keep the best score.
    That score is too high on average, although no policy is better than the others. The winner had luck.

    Predict first: four equal policies succeed in half of their episodes. You test each one 20 times.
    What does the best one score on average? Then drag the numbers.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, mo):
    formula = mo.ui.anywidget(TangleLatex(
        latex=(r"P(\text{best} \le k) = P(\text{one score} \le k)^{\note{N}{\tangle{N}}}"
               r"\qquad n = \note{n}{\tangle{n}} \qquad p = \note{p}{\tangle{p}}"),
        parameters={
            "N": {"value": 4, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": "#6f5cbd"},
            "n": {"value": 20, "min_value": 10, "max_value": 400, "step": 10, "digits": 0, "color": "#147a68"},
            "p": {"value": 0.5, "min_value": 0.05, "max_value": 0.95, "step": 0.05, "digits": 2, "color": "#a23b78"},
        },
        notes={"N": "policies that you compare", "n": "episodes for each", "p": "true success rate of all"},
        theme="light",
    ))
    formula
    return (formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, formula, mo):
    _N, _n, _p = int(round(formula.values["N"])), int(round(formula.values["n"])), float(formula.values["p"])
    _one, _best = score_chances(_n, _p), best_score_chances(_N, _n, _p)
    _rows = [{"x": 100 * k / _n, "one": float(a), "best": float(b)} for k, (a, b) in enumerate(zip(_one, _best))]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 42, marginLeft: 50,
            x: { domain: [0, 100], label: "score in percent", labelAnchor: "center" },
            y: { grid: true, label: "how often" },
            marks: [
                Plot.areaY(rows, { x: "x", y: "one", fill: "#888888", fillOpacity: 0.35, curve: "step" }),
                Plot.line(rows, { x: "x", y: "best", stroke: "#147a68", strokeWidth: 2.5, curve: "step" }),
                Plot.ruleX([p], { stroke: "#a23b78", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows, "p": 100 * _p},
        width=780,
        height=260,
    )
    _luck = 100 * luck_of_the_best(_N, _n, _p)
    mo.vstack([_plot, mo.md(rf"""
    Gray: the score of one policy. Green line: the best score of {_N}. Pink: the true rate, {100 * _p:.0f} %.
    On average the best score is **{100 * _p + _luck:.1f} %**, so luck adds **{_luck:.1f} points**.
    Test the winner again on {_n} new episodes, and it scores {100 * _p:.0f} % on average. More episodes make the luck smaller.
    """)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    Real policies are not all equal, so a winner can also be truly better.
    In section 2 one seed scores 53 % and the others 20 %, 35 % and 34 %, with 100 episodes each.
    Four equal policies with the rate 35.5 % would give a best score of about {35.5 + 100 * luck_of_the_best(4, 100, 0.355):.0f} %.
    So luck alone is a poor explanation for 53 %. Only a new test tells how much of the lead stays.

    ## 2. Five questions, answered with our results

    Pick a question. Before you read the answer, look at the bars and answer it yourself.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    question = mo.ui.radio(list(cases()), value=next(iter(cases())), label="A reader asks:")
    question
    return (question,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, question):
    _case = cases()[question.value]
    _color = {"main": "#246bce", "other": "#b45b1b", "gray": "#888888"}
    _rows = [{"label": label, "value": value, "color": _color[role]} for label, value, role in _case["bars"]]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 140, marginRight: 50, marginBottom: 40,
            x: { domain: [0, 100], grid: true, label: "success in percent", labelAnchor: "center" },
            y: { label: null, domain: rows.map(d => d.label) },
            marks: [
                Plot.barX(rows, { x: "value", y: "label", fill: "color", insetTop: 3, insetBottom: 3 }),
                Plot.text(rows, { x: "value", y: "label", text: d => `${+d.value.toFixed(1)} %`, dx: 6, textAnchor: "start" }),
                Plot.ruleX([0]),
            ],
        })
        """,
        variables={"rows": _rows},
        width=780,
        height=60 + 34 * len(_rows),
    )
    mo.vstack([mo.md(_case["about"]), _plot, mo.accordion({
        "The answer": mo.md(_case["answer"]),
        "How to check your own result": mo.md(_case["check"] + "\n\nData: " + _case["source"] + "."),
    })])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. More questions, and where the book answers them

    | A reader asks | Short answer | Chapter |
    |---|---|---|
    | How many episodes did you run? | Few episodes give a wide range of possible rates. Write the count and the range beside each rate. | [Error bars](04_success_rate_intervals.py) |
    | Did it see these layouts in the training? | Test on layouts that the training never used. | [Measuring a policy](../real2sim2real/13_evaluation.py) |
    | Does the robot cheat in the simulation? | Look for impossible forces and hidden helpers. | [No-shortcut audit](../real2sim2real/10_no_shortcut_audit.py) |
    | Does it work in another simulator? | A policy can learn the mistakes of one simulator. Try a second one. | [Sim2sim](../real2sim2real/59_sim2sim.py) |
    | Does it work on a real robot? | A simulation cannot prove that. It can show which of two policies is likely better. | [Simulation and reality](../real2sim2real/72_sim_real_rank_agreement.py) |
    | Why this seed and not another one? | Name the job of the robot first. The job gives the rule. | [Choosing a policy](06_choosing_a_policy.py) |

    ## 4. How to answer

    1. Repeat the question in your own words. Often it is about one missing test.
    2. Say what you measured, with the number of episodes and a link to the file.
    3. Say what you did not measure. "We never pushed the robot" is a strong answer, because the reader can trust the rest.
    4. Run the missing test if it is cheap. Then say if it changes your choice.

    Two or three sentences are enough. An example for the first question of section 2:

    > The 53 % belong to the file of seed 1. All four seeds together reach 142 of 400.
    > We tested in simulation only, on layouts that the training did not use.

    ## Further reading

    - Henderson and others (2018), [Deep Reinforcement Learning that Matters](https://arxiv.org/abs/1709.06560): the seed alone can change a result.
    - Agarwal and others (2021), [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264): how to report a few runs with honest ranges.
    - Kress-Gazit and others (2024), [Robot Learning as an Empirical Science](https://arxiv.org/abs/2409.09491): what to write down besides the success rate.
    """)
    return


if __name__ == "__main__":
    app.run()
