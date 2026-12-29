# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import numpy as np


@app.function
def measured():
    """Four walking policies of a simulated Unitree G1. Same code, seeds 0 to 3 (seeds 2 and 3 with more parallel worlds).

    error: walking error in m/s, segment_err_xy_l2_mean of real2sim2real/results/g1_loco.json,
        mean of the two conditions (no payload, 0.3 kg in one hand). falls: of episodes, the same file.
    walking, standing: pushes survived for each direction, survived_count_by_direction of
        real2sim2real/results/g1_loco_push.json. pushes: for each direction and seed.
    """
    return {
        "error": [0.07035, 0.0674, 0.06865, 0.05585],
        "falls": [0, 0, 0, 0], "episodes": 200,
        "directions": ["forward", "", "", "left", "", "", "backward", "", "", "right", "", ""],
        "pushes": 240,
        "walking": [
            [148, 163, 167, 196, 178, 173, 183, 160, 204, 208, 183, 167],
            [146, 158, 164, 189, 196, 181, 185, 175, 178, 148, 145, 155],
            [175, 170, 185, 217, 202, 178, 203, 180, 175, 176, 189, 174],
            [146, 158, 146, 191, 181, 179, 177, 175, 203, 177, 150, 165],
        ],
        "standing": [
            [111, 142, 196, 179, 155, 140, 136, 82, 184, 195, 193, 151],
            [134, 168, 205, 189, 148, 137, 139, 129, 146, 196, 129, 162],
            [121, 158, 218, 230, 192, 168, 130, 97, 150, 209, 197, 156],
            [119, 130, 146, 210, 149, 145, 129, 144, 180, 211, 189, 142],
        ],
    }


@app.function
def fall_rates(motion):
    """Share of the pushes that end in a fall, for each seed. The mean over the 12 directions."""
    m = measured()
    return 1.0 - np.array(m[motion]).mean(axis=1) / m["pushes"]


@app.function
def total_cost(weight, motion):
    """Cost of each seed. The best seed of a column gets 1, a seed that is 20 % worse gets 1.2."""
    error, falls = np.array(measured()["error"]), fall_rates(motion)
    return (1.0 - weight) * error / error.min() + weight * falls / falls.min()


@app.function
def turning_point(motion):
    """The smallest weight at which the most accurate seed loses the first place."""
    accurate = int(np.argmin(measured()["error"]))
    c0, c1 = total_cost(0.0, motion), total_cost(1.0, motion)
    lead, slope = c0 - c0[accurate], (c1 - c1[accurate]) - (c0 - c0[accurate])
    return min(float(-a / b) for i, (a, b) in enumerate(zip(lead, slope)) if i != accurate and a + b < 0)


@app.function
def winners(motion):
    """The seed that each rule picks."""
    survived = np.array(measured()[motion])
    return {"accuracy": int(np.argmin(measured()["error"])), "average": int(survived.sum(axis=1).argmax()),
            "worst side": int(survived.min(axis=1).argmax())}


@app.function
def largest_hidden_rate(n, z=1.96):
    """Upper end of the 95 % Wilson interval after 0 falls in n episodes: z^2 / (n + z^2)."""
    return z**2 / (n + z**2)


@app.function
def test_cost_ends_are_the_two_single_rules():
    for motion in ("walking", "standing"):
        assert total_cost(0.0, motion).argmin() == winners(motion)["accuracy"]
        assert total_cost(1.0, motion).argmin() == winners(motion)["average"]
        assert np.isclose(total_cost(0.0, motion).min(), 1.0) and np.isclose(total_cost(1.0, motion).min(), 1.0)


@app.function
def test_turning_point_by_a_scan():
    for motion in ("walking", "standing"):
        scan = np.linspace(0.0, 1.0, 10001)
        first = next(w for w in scan if total_cost(w, motion).argmin() != winners(motion)["accuracy"])
        assert abs(first - turning_point(motion)) < 2e-4


@app.function
def test_hidden_rate_solves_the_score_test():
    n = 200
    p = largest_hidden_rate(n)
    assert np.isclose(p, 1.96 * np.sqrt(p * (1 - p) / n))   # 0 falls lie exactly z standard errors below p


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    SEEDS = ["#888888", "#147a68", "#246bce", "#b45b1b"]
    return ObservablePlot, SEEDS, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    mo.md(rf"""
    # Which policy to keep: choosing between training seeds

    You train the same walking robot four times. Each run gets another seed: the start value of the random numbers.
    You get four robots that all walk. You can publish one. Which one, and how do you defend the choice?

    Think of four students with the same teacher and the same book. All pass, but each has another weak spot.

    ## 1. A test that everybody passes cannot choose

    We tested four seeds of a simulated Unitree G1 humanoid in {_m["episodes"]} new episodes each.

    | Seed | Falls | Walking error |
    |---|---|---|
    """ + "\n    ".join(f"| {i} | {f} of {_m['episodes']} | {e:.3f} m/s |" for i, (f, e) in enumerate(zip(_m["falls"], _m["error"]))) + rf"""

    The walking error is the gap between the speed that you ask for and the average speed that you get.
    The falls say nothing here: all seeds have zero. They do not even prove that a seed never falls.
    The {_m["episodes"]} episodes are {_m["episodes"] // 2} command series, each with and without a load in one hand.
    With 0 falls in {_m["episodes"] // 2} series, the true rate can still be up to {100 * largest_hidden_rate(_m["episodes"] // 2):.1f} %
    ([why](04_success_rate_intervals.py)).

    So the walking error decided, and we kept seed {int(np.argmin(_m["error"]))}. That is a fair choice for one question: who walks most accurately?
    But nobody pushed the robot in this test. A reader asked what happens if you do.

    ## 2. The choice depends on what you care about

    So we pushed all four seeds from 12 sides and counted the falls.
    Now each seed has two numbers: its walking error $e$ and its share of falls $f$.
    Divide each one by the best value among the seeds. Then 1.0 means "the best", and 1.2 means "20 % worse".
    The weight $w$ says how much a push matters to you.

    Predict first: at which weight does another seed take the first place? Then drag the pink number.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, mo):
    formula = mo.ui.anywidget(TangleLatex(
        latex=(r"\text{cost} = (1 - \tangle{w}) \cdot \frac{e}{e_{\text{best}}}"
               r" + \note{w}{\tangle{w}} \cdot \frac{f}{f_{\text{best}}}"),
        parameters={"w": {"value": 0.0, "min_value": 0.0, "max_value": 1.0, "step": 0.02, "digits": 2, "color": "#a23b78"}},
        notes={"w": "how much pushes matter"},
        theme="light",
    ))
    motion = mo.ui.radio(["walking", "standing"], value="walking", label="The robot is pushed while it is", inline=True)
    mo.vstack([motion, formula])
    return formula, motion


@app.cell(hide_code=True)
def _(ObservablePlot, SEEDS, formula, mo, motion):
    _w = float(formula.values["w"])
    _cost = total_cost(_w, motion.value)
    _best = int(_cost.argmin())
    _rows = [{"w": float(w), "cost": float(c), "seed": f"seed {i}"}
             for w in (0.0, 1.0) for i, c in enumerate(total_cost(w, motion.value))]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, grid: true, marginRight: 70, marginBottom: 42,
            x: { domain: [0, 1], label: "weight of the pushes", labelAnchor: "center" }, y: { label: "cost, lower is better" },
            color: { domain: ["seed 0", "seed 1", "seed 2", "seed 3"], range: colors },
            marks: [
                Plot.line(rows, { x: "w", y: "cost", stroke: "seed", strokeWidth: d => d.seed === best ? 4 : 1.5 }),
                Plot.text(rows.filter(d => d.w === 1), { x: "w", y: "cost", text: "seed", dx: 8, textAnchor: "start" }),
                Plot.ruleX([w], { stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot([{ w, y }], { x: "w", y: "y", r: 6, fill: "#a23b78" }),
            ],
        })
        """,
        variables={"rows": _rows, "colors": SEEDS, "w": _w, "y": float(_cost[_best]), "best": f"seed {_best}"},
        width=780,
        height=300,
    )
    _names = " ".join(f'<span style="color:{c}">&#9632;</span> seed {i} &nbsp;' for i, c in enumerate(SEEDS))
    mo.vstack([mo.md(_names), _plot, mo.md(rf"""
    Each line is one seed. The lowest line at the pink mark wins. Now it is **seed {_best}** with the cost {_cost[_best]:.2f}.
    While the robot is {motion.value}, seed {winners(motion.value)["accuracy"]} keeps the first place up to the weight {turning_point(motion.value):.2f}.
    """)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    No seed is the best for every weight. The numbers do not choose for you. They tell you what each choice costs.

    ## 3. A good average can hide a weak side

    A policy can win on average and still fall easily from one side. Compare two seeds side by side.
    A bar above zero means: the first seed survives more pushes when it is thrown in this direction.

    Predict first: does the seed with the better average win on every side?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    first = mo.ui.radio(["0", "1", "2", "3"], value="2", label="First seed", inline=True)
    second = mo.ui.radio(["0", "1", "2", "3"], value="3", label="Second seed", inline=True)
    mo.vstack([first, second])
    return first, second


@app.cell(hide_code=True)
def _(ObservablePlot, first, mo, motion, second):
    _m = measured()
    _a, _b = (np.array(_m[motion.value][int(s.value)]) / _m["pushes"] for s in (first, second))
    _gap = 100 * (_a - _b)
    _rows = [{"angle": 30 * k, "name": _m["directions"][k], "gap": float(g)} for k, g in enumerate(_gap)]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 46,
            x: { type: "band", label: "thrown towards (degrees, counted to the left)", labelAnchor: "center", labelOffset: 42,
                 tickFormat: d => names[d / 30] ? `${d}\\n${names[d / 30]}` : `${d}` },
            y: { grid: true, domain: [-40, 40], label: "more pushes survived, in points" },
            marks: [
                Plot.barY(rows, { x: "angle", y: "gap", fill: d => d.gap >= 0 ? "#246bce" : "#b45b1b" }),
                Plot.text(rows, { x: "angle", y: "gap", text: d => Math.round(d.gap) || 0, lineAnchor: "bottom", filter: d => d.gap >= 0, dy: -4 }),
                Plot.text(rows, { x: "angle", y: "gap", text: d => Math.round(d.gap) || 0, lineAnchor: "top", filter: d => d.gap < 0, dy: 4 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"rows": _rows, "names": _m["directions"]},
        width=780,
        height=300,
    )
    _noise = 100 * 1.96 * np.sqrt(2 * 0.25 / _m["pushes"])   # 95 % range of a difference of two rates near 1/2
    _worse = [f"{30 * k}°" for k, g in enumerate(_gap) if g < -_noise]
    mo.vstack([_plot, mo.md(rf"""
    While {motion.value}, seed {first.value} survives {100 * _a.mean():.0f} % of all pushes and seed {second.value} survives {100 * _b.mean():.0f} %.
    A gap under about {_noise:.0f} points on one side can be chance, with {_m["pushes"]} pushes for each seed.
    Seed {first.value} is behind by more than that {"at " + ", ".join(_worse) if _worse else "on no side"}.
    """)])
    return


@app.cell(hide_code=True)
def _(mo):
    _w, _s, _m = winners("walking"), winners("standing"), measured()
    _low = {k: 100 * np.array(_m[k]).min(axis=1) / _m["pushes"] for k in ("walking", "standing")}
    mo.md(rf"""
    ## 4. How to justify a choice

    First say what the robot must do. That gives the rule, and the rule gives the seed:

    | The robot must | Rule | Pushed while walking | Pushed while standing |
    |---|---|---|---|
    | follow the commanded speed on a calm floor | smallest walking error | seed {_w["accuracy"]} | seed {_s["accuracy"]} |
    | work among people who bump into it | most pushes survived, on average | seed {_w["average"]} | seed {_s["average"]} |
    | never have a bad side | best result on its worst side | seed {_w["worst side"]} ({_low["walking"][_w["worst side"]]:.0f} %) | seed {_s["worst side"]} ({_low["standing"][_s["worst side"]]:.0f} %) |

    The last rule needs care: the worst of 12 sides is one noisy number. Repeat it before you rely on it.

    Four habits make the choice easy to defend:

    1. Write the rule down before you see the results. Otherwise you can always find a rule for your favourite.
    2. Make the test hard enough that some seeds fail. A test with no failures cannot rank anything.
    3. Test the winner again on new episodes. The best of several scores is partly luck, so it looks too good.
    4. Publish the weak side together with the average.

    Then three sentences are enough: "The robot must ... . So we chose by ... . It is weaker when ... ."
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _f = {k: 100 * (1 - fall_rates(k)) for k in ("walking", "standing")}
    _a, _b = winners("walking")["average"], winners("walking")["accuracy"]
    mo.vstack([mo.md("## Questions that readers ask"), mo.accordion({
        "Why not simply take the seed with the highest training reward?": mo.md(
            "The reward adds many goals into one number. A higher value does not say which goal got better. "
            "It also comes from the training world, and you want to know how the policy does in the test."),
        "Did the four seeds fail in different ways?": mo.md(
            f"Yes. Seed {_a} survives more pushes than seed {_b} on average ({_f['walking'][_a]:.0f} % against {_f['walking'][_b]:.0f} % "
            "while walking), but not on every side. Section 3 shows the sides."),
        "Was the published seed a wrong choice?": mo.md(
            f"No. Seed {_b} walks most accurately, and that was the rule. The rule did not ask about pushes. "
            f"If pushes matter more than the weight in section 2, seed {_a} is the better choice."),
        "Does another push test give the same answer?": mo.md(
            "Partly. A reader pushes with a short force on the torso while the arms hold still. We repeated that. "
            "While walking, seed 2 again takes the strongest pushes: 628 N on average, and the others 568 to 581 N. "
            "While standing, all four are close, from 633 to 652 N. So write down how you push, not only how often "
            "([data](../../real2sim2real/results/g1_loco_push_force.json))."),
        "Are four seeds enough?": mo.md(
            "They are enough to pick one policy. They are too few to say how good the training method is in general. "
            "For that, report all seeds and not only the best one."),
        "What are the limits of this test?": mo.md(
            "It is a simulation, not a real robot. Another range of push speeds (here 1.0 to 3.5 m/s) gives other percentages. "
            "Seeds 2 and 3 also trained with 16,384 parallel worlds and seeds 0 and 1 with 8,192. "
            "So the seed is not the only difference between these two pairs."),
    }), mo.md(r"""
    Sources: [`results/g1_loco.json`](../../real2sim2real/results/g1_loco.json) for the walking test,
    [`results/g1_loco_push.json`](../../real2sim2real/results/g1_loco_push.json) for the pushes, and the program
    [`push_test.py`](../../real2sim2real/robots/g1_loco/push_test.py) that made them.
    The chapter [Walking with surprises](../real2sim2real/57_walking_with_surprises.py) explains how the robot learns to take a push.
    """)])
    return


if __name__ == "__main__":
    app.run()
