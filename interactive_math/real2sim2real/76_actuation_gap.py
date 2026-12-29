# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import numpy as np

    # Two scenes of physical_ai/lesson14_actuation_gap: logged motions of a real SO-101 arm, one sample each 20 ms.
    # The logs come from SAGE (github.com/isaac-sim2real/sage, Apache-2.0). Each angle here is a whole count of ticks plus 0.5.
    TICK = 360 / 4096  # degrees of one tick: helpers.py of the lesson, 4096 ticks for one turn
    # Scene 1: joint shoulder_pan, motion prbs_excitation, samples 688 to 757. The command jumps between -0.12 and 0.12 rad.
    PAN_U = np.degrees(0.12) * np.repeat([-1.0, 1.0, -1.0, 1.0], [4, 18, 15, 33])
    PAN_Q = TICK * (0.5 + np.array([
        -71, -70, -70, -71, -76, -76, -62, -37, -14, 8, 29, 47, 60, 65, 64, 62, 62, 62, 62, 63, 68, 72, 74, 73, 60, 33, 6, -21,
        -39, -54, -65, -69, -66, -64, -64, -64, -67, -73, -72, -60, -34, -10, 15, 35, 49, 59, 62, 61, 61, 62, 64, 68, 70, 71,
        71, 70, 69, 69, 69, 71, 72, 72, 72, 71, 69, 69, 69, 72, 74, 74]))
    # Scene 2: joint elbow_flex, motion backlash_detection, samples 0 to 498. The logged command is this triangle wave in rad.
    ELBOW_U = np.degrees(0.54 - np.abs((0.00672 * np.arange(499) + 0.04) % 0.16 - 0.08))
    ELBOW_Q0 = 372.5 * TICK  # the logged angle at sample 0
    ELBOW_Q = TICK * (0.5 + np.repeat(  # the logged angle from 5 s to 10 s: samples 250 to 498
        [347, 348, 349, 350, 349, 347, 345, 347, 348, 349, 348, 349, 348, 347, 346, 347, 348, 347, 348, 349, 350, 349, 348, 347],
        [18, 97, 5, 4, 2, 1, 11, 1, 1, 8, 19, 5, 2, 2, 10, 1, 41, 4, 1, 1, 10, 1, 1, 3]))


@app.function
def simulate_fopdt(u, q0, alpha, offset, delay):
    # from physical_ai/lesson14_actuation_gap/solution.py: q[k+1] = q[k] + alpha (u[k - delay] + offset - q[k])
    ud = np.concatenate([np.full(delay, u[0]), u[:len(u) - delay]])  # before the first command: the first command
    q = np.empty(len(u))
    q[0] = q0
    for k in range(len(u) - 1):
        q[k + 1] = q[k] + alpha * (ud[k] + offset - q[k])
    return q


@app.function
def fit_fopdt(u, q, delay):
    # same file, cut to one motion: least squares for alpha and c = alpha * offset, with the normal equations
    ud = np.concatenate([np.full(delay, u[0]), u[:len(u) - delay]])
    a, b = np.column_stack([ud[:-1] - q[:-1], np.ones(len(q) - 1)]), q[1:] - q[:-1]
    alpha, c = np.linalg.solve(a.T @ a, a.T @ b)
    return alpha, c / alpha


@app.function
def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


@app.function
def best_delay(u, q, delays):
    # same file: fit the model for each candidate dead time, run it, keep the smallest position error
    best = None
    for d in delays:
        alpha, offset = fit_fopdt(u, q, d)
        error = rmse(simulate_fopdt(u, q[0], alpha, offset, d), q)
        if best is None or error < best[1]:
            best = (d, error, alpha, offset)
    return best


@app.function
def backlash(x, width, y0):
    # same file: the play operator. The output y stays inside the play and follows when the input x pulls at one edge.
    y = np.empty(len(x))
    y[0] = y0
    for k in range(1, len(x)):
        y[k] = min(max(y[k - 1], x[k] - 0.5 * width), x[k] + 0.5 * width)
    return y


@app.function
def course_numbers():
    # Numbers that the lesson measured: name -> (results file, key, value as the text shows it)
    f = "physical_ai/lesson14_actuation_gap/figures/results.json"
    ledger = {"Menagerie servo": [0.897, 2.045, 3.358, 0.934, 0.98], "fitted actuator model": [0.511, 1.634, 2.1, 0.745, 0.622],
              "model + play": [0.511, 1.377, 1.752, 0.745, 0.622]}
    return {
        **{f"{stage} {j}": (f, f"ledger.{stage}.{j}", v) for stage, row in ledger.items() for j, v in enumerate(row)},
        **{f"play {j}": (f, f"fit.{j}.play_deg", v) for j, v in enumerate([0.0, 0.7, 1.0, 0.0, 0.0])},
        "motions": (f, "logs.motions", 50), "held_out": (f, "ledger.held_out_motions", 46),
        "sim_follows": (f, "gap_step_response.sim_to_command_rmse_deg.2", 0.114),
        "real_misses": (f, "gap_step_response.rmse_deg.2", 3.19),
        "pan_delay": (f, "fit.0.delay_ms", 40), "pan_alpha": (f, "fit.0.alpha", 0.1914), "pan_tau": (f, "fit.0.time_constant_ms", 94.1),
        "elbow_delay": (f, "fit.2.delay_ms", 20), "elbow_alpha": (f, "fit.2.alpha", 0.1163), "elbow_offset": (f, "fit.2.offset_deg", 1.897),
        "swing_command": (f, "backlash_window.command_range_deg", 4.55), "swing_real": (f, "backlash_window.real_range_deg", 0.44),
        "swing_model": (f, "backlash_window.model_range_deg", 1.56), "swing_play": (f, "backlash_window.model_play_range_deg", 0.56),
        "helps_lift": (f, "ledger.motions_where_play_helps.1", 45), "helps_elbow": (f, "ledger.motions_where_play_helps.2", 43),
    }


@app.function
def elbow(width):
    # the lines of run.py for "backlash_window": the fitted elbow model on scene 2, without and with play, from 5 s to 10 s
    cn = {k: v[2] for k, v in course_numbers().items()}
    x = simulate_fopdt(ELBOW_U, ELBOW_Q0, cn["elbow_alpha"], cn["elbow_offset"], cn["elbow_delay"] // 20)
    return x[250:], backlash(x, width, ELBOW_Q0)[250:]


@app.function
def test_the_model_steps_as_its_closed_form_and_the_fit_finds_its_numbers():
    # the checks of tests/test_lesson14.py of the lesson: a step from rest, then a fit of the model's own output
    assert np.allclose(simulate_fopdt(np.full(200, 0.3), 0.0, 0.17, -0.02, 0), 0.28 * (1 - 0.83 ** np.arange(200)), atol=1e-12)
    q = simulate_fopdt(PAN_U, 0.1, 0.17, -0.02, 2)
    assert np.allclose(fit_fopdt(PAN_U, q, 2), [0.17, -0.02], atol=1e-9) and best_delay(PAN_U, q, range(5))[0] == 2
    step = simulate_fopdt(np.ones(9), 0.0, 1 - np.exp(-1 / 5), 0.0, 0)  # a time constant of 5 samples
    assert abs(step[5] - (1 - np.exp(-1))) < 1e-12 and abs(-20 / np.log(np.exp(-1 / 5)) - 100) < 1e-9  # 63 % after 100 ms


@app.function
def test_the_search_on_the_real_joint_finds_the_dead_time_of_the_lesson():
    cn = {k: v[2] for k, v in course_numbers().items()}
    d, _, alpha, offset = best_delay(PAN_U, PAN_Q, range(5))
    assert 20 * d == cn["pan_delay"]  # this window gives the dead time that the lesson finds on four motions
    a = np.column_stack([np.r_[PAN_U[0], PAN_U[0], PAN_U[:-2]][:-1] - PAN_Q[:-1], np.ones(69)])
    assert np.allclose([alpha, alpha * offset], np.linalg.lstsq(a, np.diff(PAN_Q), rcond=None)[0], rtol=1e-9)  # a second solver
    assert fit_fopdt(PAN_U, PAN_Q, 0)[0] < 0.7 * alpha  # without a dead time the fit makes the joint slower


@app.function
def test_the_elbow_scene_gives_the_swings_of_the_lesson():
    cn = {k: v[2] for k, v in course_numbers().items()}
    x, y = elbow(cn["play 2"])
    swings = [np.ptp(ELBOW_U[250:]), np.ptp(ELBOW_Q), np.ptp(x), np.ptp(y)]
    assert np.allclose(swings, [cn[f"swing_{name}"] for name in ("command", "real", "model", "play")], atol=0.005)
    for width in (0.0, 0.5, 1.0, 1.5):  # the play takes its width off the swing
        assert abs(np.ptp(elbow(width)[1]) - (np.ptp(x) - width)) < 1e-9
    assert np.ptp(elbow(2.0)[1]) < 0.01  # a play wider than the swing holds the output
    out = backlash(np.r_[np.linspace(0, 1, 101), np.linspace(1, -1, 201)[1:], np.linspace(-1, 1, 201)[1:]], 0.2, 0.0)
    assert abs(out.max() - 0.9) < 1e-12 and abs(out.min() + 0.9) < 1e-12  # the closed-form loop of tests/test_lesson14.py


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    cn = {k: v[2] for k, v in course_numbers().items()}
    dead_time = mo.ui.anywidget(TangleLatex(
        latex=r"q_{k+1} = q_k + \alpha\,\big(u_{k-d} + s - q_k\big), \qquad d = \note{d}{\tangle{d}}",
        parameters={"d": {"value": 0, "min_value": 0, "max_value": 4, "step": 1, "digits": 0, "color": "#6f5cbd"}},
        notes={"d": "dead time in samples"}, theme="light"))
    play = mo.ui.anywidget(TangleLatex(
        latex=r"y_k = \min\!\Big(\max\big(y_{k-1},\; x_k - \tfrac{b}{2}\big),\; x_k + \tfrac{b}{2}\Big), \qquad b = \note{b}{\tangle{b}}",
        parameters={"b": {"value": 0.0, "min_value": 0.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": "#6f5cbd"}},
        notes={"b": "width in degrees"}, theme="light"))
    stage = mo.ui.slider(0, 2, value=0, label="stage", show_value=True)
    widest = min(np.arange(0.0, 3.01, 0.05), key=lambda w: rmse(elbow(w)[1], ELBOW_Q))  # the search of section 2 on scene 2 alone
    mo.md(rf"""
    # The actuation gap: lag, sag and play of a real joint

    Send the same commands to a real robot arm and to its simulation. Then compare the joint angles.
    The difference is the actuation gap. A policy from the simulation meets this gap on the real arm.
    The lesson [`physical_ai/lesson14_actuation_gap/`](../../physical_ai/lesson14_actuation_gap/README.md)
    replays {cn["motions"]} logged motions of a real SO-101 arm in MuJoCo. The logs are from [SAGE](https://github.com/isaac-sim2real/sage).
    On the motion `step_response` the simulated elbow follows its command within {cn["sim_follows"]}°.
    The real elbow misses the simulated elbow by {cn["real_misses"]}°. This number is a root mean square error (RMSE).
    The lesson closes the gap part by part. This chapter does the same on two of the logged motions.
    """)
    return ObservablePlot, cn, dead_time, mo, play, stage, widest


@app.cell(hide_code=True)
def _(ObservablePlot, cn, dead_time, mo):
    _d = int(round(dead_time.values["d"]))
    _alpha, _s = fit_fopdt(PAN_U, PAN_Q, _d)
    _model, _k = simulate_fopdt(PAN_U, PAN_Q[0], _alpha, _s, _d), np.arange(len(PAN_U))
    _best, _a0 = best_delay(PAN_U, PAN_Q, range(5)), fit_fopdt(PAN_U, PAN_Q, 0)[0]
    _plot = ObservablePlot("""
        Plot.plot({
            width, height, marginLeft: 55, marginTop: 34, marginBottom: 48, style: { fontSize: "15px" },
            x: { label: "sample k", grid: true }, y: { domain: [-8, 8], grid: true, label: "shoulder_pan [deg]" },
            marks: [
                Plot.line(command, { stroke: "#666666", strokeWidth: 2.5, strokeDasharray: "6,5", curve: "step-after" }),
                Plot.line(real, { stroke: "#147a68", strokeWidth: 4 }),
                Plot.line(model, { stroke: "#246bce", strokeWidth: 3 }),
            ] })
        """, variables={"command": np.c_[_k, PAN_U].tolist(), "real": np.c_[_k, PAN_Q].tolist(),
                        "model": np.c_[_k, _model].tolist()}, width=640, height=340)
    mo.vstack([mo.md(rf"""
    ## 1. Lag and dead time: how late is the joint?

    The joint `shoulder_pan` gets a command $u$ that jumps between two angles. One sample $k$ takes 20 ms.
    The lesson models the angle $q$ of a joint with three numbers (README of the lesson, Ex 2):
    """), dead_time, mo.md(rf"""
    In each sample the angle moves the fraction $\alpha$ of the way to its target.
    The target is the command of $d$ samples ago plus an offset $s$. The count $d$ is the dead time.
    The time constant $\tau = -20\,\mathrm{{ms}} / \ln(1 - \alpha)$ states $\alpha$ as a time.
    After the time $\tau$ the angle has done {100 * (1 - np.exp(-1)):.0f} % of the way.

    For a fixed $d$ the model is linear in $\alpha$ and $\alpha s$. So least squares finds both numbers: `fit_fopdt`.
    The dead time is a count of whole samples. A fit cannot slide over it, so you search it.

    Predict: which dead time gives the larger $\alpha$, $d = 0$ or $d = 2$? Then drag $d$.
    """), _plot, mo.md(rf"""
    Dashed: the command. Green: the real joint. Blue: the model with the fitted numbers.
    At $d = {_d}$ the fit gives $\alpha$ = {_alpha:.2f} and $\tau$ = {-20 / np.log(1 - _alpha):.0f} ms.
    The model misses the real joint by **{rmse(_model, PAN_Q):.2f}°** RMSE.
    """), mo.accordion({"The answer": mo.md(rf"""
    $d = 2$: there $\alpha$ = {_best[2]:.2f}, against {_a0:.2f} at $d = 0$.
    Without a dead time the model must start too early. Then the fit lets it move less in each sample.
    The error is smallest at $d = {_best[0]}$: {_best[1]:.2f}°. So the dead time in this window is {20 * _best[0]} ms.
    The lesson runs this search on four motions: `best_delay`. This motion is one of them.
    It finds {cn["pan_delay"]} ms too, with $\alpha$ = {cn["pan_alpha"]} and $\tau$ = {cn["pan_tau"]} ms.
    """)})])
    return


@app.cell(hide_code=True)
def _(ObservablePlot, cn, mo, play, widest):
    _b = play.values["b"]
    (_x, _y), _t = elbow(_b), 0.02 * np.arange(250, 499)
    _plot = ObservablePlot("""
        Plot.plot({
            width, height, marginLeft: 55, marginTop: 34, marginBottom: 48, style: { fontSize: "15px" },
            x: { label: "time [s]" }, y: { domain: [26, 32], grid: true, label: "elbow_flex [deg]" },
            marks: [
                Plot.line(command, { stroke: "#666666", strokeWidth: 2.5, strokeDasharray: "6,5" }),
                Plot.line(input, { stroke: "#9dbdea", strokeWidth: 3 }),
                Plot.line(real, { stroke: "#147a68", strokeWidth: 4 }),
                Plot.line(output, { stroke: "#246bce", strokeWidth: 3 }),
            ] })
        """, variables={"command": np.c_[_t, ELBOW_U[250:]].tolist(), "input": np.c_[_t, _x].tolist(),
                        "real": np.c_[_t, ELBOW_Q].tolist(), "output": np.c_[_t, _y].tolist()}, width=640, height=420)
    mo.vstack([mo.md(rf"""
    ## 2. Play: what does a small reversal do?

    The joint `elbow_flex` carries the arm against gravity.
    Its fit gives $\alpha$ = {cn["elbow_alpha"]}, $d$ = {cn["elbow_delay"] // 20} and $s$ = {cn["elbow_offset"]}°.
    The offset $s$ is the sag of the joint.
    On the motion `backlash_detection` the command swings over {cn["swing_command"]}°, {0.00672 / 0.16 / 0.02:.1f} times in a second.
    The lag cuts such a fast command: the fitted model swings over {cn["swing_model"]}°. The real elbow swings over {cn["swing_real"]}°.

    The gears of a joint drive have backlash, also named play. The input can move by a width $b$ before the output moves.
    The lesson models the play as an operator with memory (README of the lesson, Ex 3):
    """), play, mo.md(rf"""
    The input $x$ is the angle of the fitted model. The output $y$ stays while $x$ moves inside the play.
    It follows only when $x$ pulls at one edge.

    Predict: the input swings over {cn["swing_model"]}°. How far does the output swing with $b$ = {cn["play 2"]:.2f}°? Then drag $b$.
    """), _plot, mo.md(rf"""
    Dashed: the command. Green: the real elbow. Light blue: the input $x$. Blue: the output $y$.
    With $b$ = {_b:.2f}° the output swings over **{np.ptp(_y):.2f}°**. It misses the real elbow by {rmse(_y, ELBOW_Q):.2f}° RMSE.
    """), mo.accordion({"The answer": mo.md(rf"""
    Over {cn["swing_play"]}°: the swing of the input minus the width. After each reversal the input must cross the play first.
    A play wider than the swing of the input holds the output in place.
    The lesson searches the width on four motions, from 0° to 3° in steps of 0.05°.
    It finds {cn["play 2"]:.2f}° for `elbow_flex` and {cn["play 1"]:.2f}° for `shoulder_lift`.
    The other {sum(cn[f"play {j}"] == 0 for j in range(5))} joints get no play.
    The motion of this plot is held out: the search did not see it. This window alone would choose {widest:.2f}°.
    """)})])
    return


@app.cell(hide_code=True)
def _(ObservablePlot, cn, mo, stage):
    _joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    _stages = ["Menagerie servo", "fitted actuator model", "model + play"]  # the names in the results file
    _rows = [[{"joint": j, "rmse": cn[f"{s} {i}"]} for i, j in enumerate(_joints)] for s in _stages]
    _servo, _fit, _play = (cn[f"{s} 2"] for s in _stages)  # the elbow
    _plot = ObservablePlot("""
        Plot.plot({
            width, height, marginLeft: 55, marginTop: 30, marginBottom: 40, style: { fontSize: "15px" },
            x: { domain: joints, label: null, padding: 0.25 }, y: { domain: [0, 3.7], grid: true, label: "RMSE [deg]" },
            marks: [
                Plot.barY(servo, { x: "joint", y: "rmse", fill: "#d9d9d9" }),
                Plot.barY(now, { x: "joint", y: "rmse", fill: "#b45b1b", insetLeft: 14, insetRight: 14 }),
                Plot.text(now, { x: "joint", y: "rmse", text: (d) => `${d.rmse}`, dy: -12, fontSize: 15 }),
            ] })
        """, variables={"joints": _joints, "servo": _rows[0], "now": _rows[stage.value]}, width=700, height=340)
    mo.vstack([mo.md(rf"""
    ## 3. The ledger: which part closes how much?

    Sections 1 and 2 looked at one window each. The lesson checks {cn["held_out"]} motions that the fit did not see.
    It keeps a ledger: it adds one part at a time and writes down the error that remains.
    The error is the RMSE to the real arm, as a mean over these motions.
    Stage 0 is the simulated servo of MuJoCo. Stage 1 is the fitted model of section 1. Stage 2 adds the play.

    Predict: which part closes more of the gap of the elbow, the fit or the play? Then move the slider.
    """), stage, _plot, mo.md(rf"""
    Gray: the simulated servo. Orange: the error that remains at stage {stage.value}, with the name `{_stages[stage.value]}` in the lesson.
    """), mo.accordion({"The answer": mo.md(rf"""
    The fit. It takes the elbow from {_servo}° to {_fit}° and closes {_servo - _fit:.2f}°. The play closes {_fit - _play:.2f}° more.
    The play helps `shoulder_lift` on {cn["helps_lift"]} and `elbow_flex` on {cn["helps_elbow"]} of the {cn["held_out"]} motions.
    The elbow still misses by {_play}°. That is more than the play closed.
    The lesson names one cause that the model leaves out. The sag depends on the pose, but the offset $s$ is one number.
    The fit closed the smooth parts as numbers: the slow response and the mean sag.
    The dead time needed a search over whole samples. The play needed an operator with memory.
    """)})])
    return


if __name__ == "__main__":
    app.run()
