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
def kitchen_export():
    """Measured on the kitchen splat by export.isaac_usd: real2sim2real/results/isaac_usd_export_kitchen.json."""
    return {"gaussians": 481308, "max_abs_coordinate_m": 5.526071071624756, "position_error_max_m": 0.001953125,
            "scale_relative_error_max": 0.003913889338347747, "share_linear_scales_below_normal": 0.015034032262085816,
            "share_opacities_round_to_one": 0.008742842421069253, "nurec_mb": 56.803913, "particle_field_mb": 113.590151}


@app.function
def f16_spacing(x):
    """Distance between neighbouring float16 values at x: 2^(e - 10) for 2^e <= |x| < 2^(e + 1), 2^-24 below 2^-14."""
    a = abs(float(x))
    if a < 2.0 ** -14:
        return 2.0 ** -24
    return 2.0 ** (math.floor(math.log2(a)) - 10)


@app.function
def f16(x):
    """Round to float16 and back, as the NuRec writer does (nurec_templates.py line 51: dtype=np.float16)."""
    return np.asarray(x, dtype=np.float64).astype(np.float16).astype(np.float64)


@app.function
def sigmoid(o):
    return 1.0 / (1.0 + np.exp(-np.asarray(o, dtype=float)))


@app.function
def scale_errors(log_s):
    """Relative error of the standard deviation e^l when float16 stores the log (NuRec) or the value (half ParticleField)."""
    log_s = np.asarray(log_s, dtype=float)
    s = np.exp(log_s)
    raw = np.abs(np.exp(f16(log_s)) - s) / s
    act = np.abs(f16(s) - s) / s
    return raw, act


@app.function
def scale_error_bounds(log_s):
    """Largest relative error of e^l for the two routes (T1, T2): log route e^(half step of l) - 1, value route half step / s."""
    log_s = np.asarray(log_s, dtype=float)
    s = np.exp(log_s)
    raw = np.array([math.expm1(f16_spacing(v) / 2) for v in log_s.ravel()]).reshape(log_s.shape)
    act = np.array([f16_spacing(v) / 2 / v for v in s.ravel()]).reshape(s.shape)
    return raw, act


@app.function
def tex_sci(x):
    """A number as LaTeX: 1.67e-05 becomes 1.67 \\times 10^{-5}."""
    mant, exp = f"{x:.2e}".split("e")
    return rf"{mant} \times 10^{{{int(exp)}}}"


@app.function
def opacity_gap_errors(logit):
    """Error of the gap 1 - alpha (light that passes) when float16 stores the logit or the opacity itself."""
    a = sigmoid(logit)
    raw = np.abs((1.0 - sigmoid(f16(logit))) - (1.0 - a)) / (1.0 - a)
    act = np.abs((1.0 - f16(a)) - (1.0 - a)) / (1.0 - a)
    return raw, act


@app.function
def kernel_response(d, n):
    """Generalized Gaussian of degree n at Mahalanobis distance d: exp(-(4.5 / 3^n) d^n).

    3DGUT kernel (threedgut_tracer/include/3dgut/kernels/cuda/models/gaussianParticles.cuh, lines 264 to 281):
    n = 2 is the Gaussian exp(-d^2 / 2); 3DGRT trains n = 4 (configs/render/3dgrt.yaml, line 5).
    """
    d = np.abs(np.asarray(d, dtype=float))
    return np.exp(-(4.5 / 3.0 ** n) * d ** n)


@app.function
def best_gaussian_width(n, grid=None):
    """Width factor c of the Gaussian exp(-d^2 / (2 c^2)) closest (least squares on 0 <= d <= 4) to degree n."""
    d = np.linspace(0.0, 4.0, 801) if grid is None else grid
    target = kernel_response(d, n)
    cs = np.linspace(0.5, 2.0, 1501)
    errs = [float(np.mean((np.exp(-0.5 * (d / c) ** 2) - target) ** 2)) for c in cs]
    k = int(np.argmin(errs))
    return float(cs[k]), math.sqrt(errs[k])


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How far apart are float16 values between 4 and 8?", "$2^{2 - 10}$ = $2^{-8}$, about 3.9 mm when the unit is metres."),
        ("Why does the float16 position error of a splat grow with the distance from the origin?",
         "The spacing doubles at every power of two; rounding moves a value by half the spacing."),
        ("Which values does the NuRec file store, and which the ParticleField file?",
         "NuRec: raw log scale, logit and quaternion in float16, plus the activation names. ParticleField: activated values, float32."),
        ("Why does a log scale survive float16 better for very small Gaussians?",
         "Below $2^{-14}$ float16 has only subnormal numbers with a fixed step of $2^{-24}$; a log of the scale stays a normal number."),
        ("Why can a ParticleField not hold a 3DGRT model exactly?",
         "Its kernel is the Gaussian (degree 2); 3DGRT trains a degree-4 kernel. The NuRec template keeps the degree."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Float16 spacing doubles per octave",
         r"Between $2^e$ and $2^{e+1}$, for $e \ge -14$, neighbouring float16 numbers lie $2^{e-10}$ apart; "
         r"below $2^{-14}$ they lie $2^{-24}$ apart."),
        ("T2", "Rounding moves half a step",
         r"Rounding to the nearest float16 number moves a value by at most half the spacing at that value."),
        ("T3", "NuRec raw, ParticleField activated",
         r"The 3DGRUT NuRec export writes raw values in float16 with the activation names; "
         r"`ParticleField3DGaussianSplat` holds activated scales, opacities and unit quaternions."),
        ("T4", "Kernel of degree n",
         r"The particle kernel of degree $n$ in 3DGRUT is $\exp\!\big(-\tfrac{4.5}{3^n}\, d^n\big)$ at the distance $d$ "
         r"in units of the standard deviation."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("P", "Position error grows with distance", ["T1", "T2"]),
        ("R", "Raw values keep small scales", ["T1", "T2", "T3"]),
        ("K", "Kernel degree decides the format", ["T3", "T4"]),
        ("G", "Choose the format per splat", ["P", "R", "K"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "A splat file stores the log scale -3. What standard deviation does the renderer use?",
         "0.0498 m", ["-3 m", "0.001 m", "0.95 m"],
         "The scale activation is exp: $e^{-3}$ = 0.0498 m. 0.95 is the sigmoid of 3, the opacity rule. "
         "If this was new, read [Splat to USD](14_splat_to_usd.py), section 1."),
        ("footing", "Where does the export put a frame change of a splat?",
         "On the USD prim, the arrays stay", ["Into the positions only", "Into positions and scales", "Into the SH only"],
         "A prim transform moves the whole Gaussian, its view-dependent colour included. "
         "If this was new, read [Splat to USD](14_splat_to_usd.py), section 3."),
        (1, "A Gaussian sits 5.5 m from the origin. What is the largest float16 error of one coordinate?",
         "1.95 mm", ["0.98 mm", "3.9 mm", "0.0 mm"],
         "5.5 lies between 4 and 8, so the spacing is $2^{-8}$ = 3.9 mm (T1) and rounding moves at most half: 1.95 mm (T2). "
         "3.9 mm forgets the half step; 0.98 mm uses the octave below."),
        (1, "You move the whole scene 100 m away from the origin before the export. What happens to the position error?",
         "It grows about 16-fold", ["It stays the same", "It shrinks", "It grows about 100-fold"],
         "Near 5.5 m the spacing is $2^{-8}$; near 100 m it is $2^{-4}$ (T1), a factor 16. The error follows the octave, "
         "not the distance itself."),
        (2, "An opacity is 0.9999. Float16 stores the opacity itself. What reaches the renderer?",
         "Exactly 1.0", ["0.9999 exactly", "0.9995", "0.5"],
         "Just below 1 the float16 spacing is $2^{-11}$ = 0.00049 (T1); 0.9999 is closer to 1.0 than to 0.99951 (T2). "
         "The logit 9.21 stays apart from infinity, so raw storage keeps the opacity below 1."),
        (3, "A 3DGRT checkpoint (kernel degree 4) goes into a ParticleField with its scales unchanged. What do the Gaussians do?",
         "They look softer, with wider tails",
         ["They look exactly as in 3DGRT", "They vanish from the render", "They look sharper at the edges"],
         "The ParticleField kernel is the Gaussian, degree 2 (T3). At equal d the degree-2 kernel is higher beyond d = 3 "
         "and lower inside it, so the edges spread out (T4)."),
    ]


@app.function
def quiz_options(card):
    """The options of a quiz card in a fixed mixed order: the right answer is not always first."""
    _, question, right, wrongs, _ = card
    options = [right, *wrongs]
    order = np.random.default_rng(sum(map(ord, question))).permutation(len(options))
    return [options[i] for i in order]


@app.function
def quiz_group(where):
    """(numbered question, options) for the quiz cards of `where`, in order."""
    cards = [c for c in quiz_cards() if c[0] == where]
    return [(f"{k}. {c[1]}", quiz_options(c)) for k, c in enumerate(cards, start=1)]


@app.function
def quiz_feedback(where, values):
    """(title, text) for each quiz question of `where`, given the chosen options (None: no answer yet)."""
    cards = [c for c in quiz_cards() if c[0] == where]
    out = []
    for k, (card, value) in enumerate(zip(cards, values), start=1):
        right, why = card[2], card[4]
        if value is None:
            out.append((f"Question {k}: answer first, then open", f"The answer: {right}. {why}"))
        elif value == right:
            out.append((f"Question {k}: right", why))
        else:
            out.append((f"Question {k}: not this one", f"The answer: {right}. {why}"))
    return out


@app.function
def map_mermaid():
    """The dependency map as Mermaid code: the given truths on top, the goal at the bottom."""
    lines = ["graph TD"]
    lines += [f'    {tid}(["{tid}: {label}"])' for tid, label, _ in given_truths()]
    for nid, label, parents in idea_map():
        lines.append(f'    {nid}["{label}"]')
        lines += [f"    {p} --> {nid}" for p in parents]
    return "\n".join(lines)


@app.function
def test_spacing_rule_matches_numpy():
    # Independent route: numpy's own float16 spacing.
    for x in (2.0 ** -20, 1e-5, 6.2e-5, 0.003, 0.7, 1.0, 5.526, 100.0, 3000.0):
        assert f16_spacing(x) == float(np.spacing(np.float16(x)))


@app.function
def test_rounding_stays_within_half_a_step():
    rng = np.random.default_rng(0)
    x = rng.uniform(-60.0, 60.0, 200_000)
    err = np.abs(f16(x) - x)
    assert np.all(err <= np.array([f16_spacing(v) for v in x]) / 2 + 1e-15)


@app.function
def test_kitchen_numbers_follow_the_rule():
    k = kitchen_export()
    # Largest coordinate 5.53 m lies in [4, 8): half a step is 2^-9 m, the measured maximum.
    assert f16_spacing(k["max_abs_coordinate_m"]) / 2 == k["position_error_max_m"]
    # Log scales of the splat reach below -8: half a step there is 2^-8, e^(2^-8) - 1 = 0.39 %, the measured maximum.
    assert abs(math.expm1(2.0 ** -8) - k["scale_relative_error_max"]) < 2e-5
    assert k["nurec_mb"] < 0.51 * k["particle_field_mb"]


@app.function
def test_log_storage_keeps_tiny_scales():
    # 1e-7 and 2e-7 m lie far below 2^-14: float16 keeps only multiples of 2^-24 = 6e-8 there.
    raw, act = scale_errors(np.log([1e-7, 2e-7]))
    assert np.all(raw < 0.01) and np.all(act > 0.05)


@app.function
def test_bounds_cover_the_measured_errors():
    ls = np.linspace(-17.0, -1.0, 2001)
    raw, act = scale_errors(ls)
    braw, bact = scale_error_bounds(ls)
    assert np.all(raw <= braw * (1 + 1e-9) + 1e-15) and np.all(act <= bact * (1 + 1e-9) + 1e-15)


@app.function
def test_logit_storage_keeps_the_gap_below_one():
    raw, act = opacity_gap_errors([9.21])
    assert act[0] == 1.0 and raw[0] < 0.01


@app.function
def test_degree_two_is_the_gaussian():
    d = np.linspace(0.0, 4.0, 41)
    assert np.allclose(kernel_response(d, 2), np.exp(-0.5 * d ** 2))
    for n in (1, 2, 3, 4, 8):          # every degree reaches e^-4.5 at d = 3
        assert np.isclose(kernel_response(3.0, n), math.exp(-4.5))


@app.function
def test_quiz_answers():
    assert abs(math.exp(-3.0) - 0.0498) < 5e-5 and abs(float(sigmoid(3.0)) - 0.95) < 5e-3
    assert abs(f16_spacing(5.5) / 2 - 0.00195) < 5e-6 and f16_spacing(100.0) / f16_spacing(5.5) == 16
    assert f16(0.9999)[()] == 1.0 and abs(f16(0.9999 - 0.0005)[()] - 0.99951) < 1e-5
    d = np.linspace(0.0, 2.9, 30)
    assert np.all(kernel_response(d[1:], 2) < kernel_response(d[1:], 4)) and kernel_response(3.5, 2) > kernel_response(3.5, 4)


@app.function
def test_learning_design():
    seen = {t[0] for t in given_truths()}
    for nid, _, parents in idea_map():
        assert parents and all(p in seen for p in parents)
        seen.add(nid)
    for card in quiz_cards():
        options = quiz_options(card)
        assert card[2] in options and len(options) == 1 + len(card[3])
    assert sum(len(quiz_group(w)) for w in {c[0] for c in quiz_cards()}) == len(quiz_cards())


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # One color for each role, the same in every chapter (AUTHORING.md).
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _k = kitchen_export()
    mo.md(rf"""
    # Two Gaussian formats for Isaac Sim: NuRec volume and ParticleField

    Isaac Sim 6.2 renders a splat from two kinds of USD files. 3DGRUT writes a NuRec volume: raw values in float16.
    Isaac Sim's own converter writes `ParticleField3DGaussianSplat`: activated values in float32.
    On the kitchen splat ({_k["gaussians"]:,} Gaussians) the files take {_k["nurec_mb"]:.1f} MB and {_k["particle_field_mb"]:.1f} MB.
    This notebook asks what each format keeps, and when the choice matters.

    | Where this idea lives in the repository | File |
    |---|---|
    | Both writers and the float16 report | [`real2sim2real/plugins/export_isaac.py`](../../real2sim2real/plugins/export_isaac.py) |
    | Measured kitchen export | [`real2sim2real/results/isaac_usd_export_kitchen.json`](../../real2sim2real/results/isaac_usd_export_kitchen.json) |
    | Tests of both formats | [`real2sim2real/tests/test_export_isaac_usd.py`](../../real2sim2real/tests/test_export_isaac_usd.py) |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    footing_quiz = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group("footing")])
    mo.vstack(
        [
            mo.md(r"""
            ## Before you start

            These questions check what this notebook builds on. Pick an answer, then open its line below.
            A wrong answer names the notebook to read first.
            """),
            *footing_quiz,
        ]
    )
    return (footing_quiz,)


@app.cell(hide_code=True)
def _(footing_quiz, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback("footing", footing_quiz.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## What this notebook takes as given

            These facts hold without exceptions. Every idea below rests on them.
            """),
            mo.md("| Id | Fact |\n|---|:---|\n" + "\n".join(f"| {t} | {s} |" for t, _, s in given_truths())),
            mo.mermaid(map_mermaid()),
            mo.md(r"""
            Read the map from the top. An arrow means: the upper box is needed for the lower box.
            The bottom box is the goal of this notebook.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Positions in float16: the error grows with the distance

    The NuRec file halves its size by storing every number in float16 (T3). Is that safe for a position in metres?
    Float16 keeps 10 fraction bits, so its spacing grows with the size of the number (T1).
    Rounding moves a coordinate by at most half that spacing (T2):
    $\lvert \hat x - x\rvert \le 2^{\lfloor \log_2 \lvert x\rvert \rfloor - 11}$.
    Drag the coordinate and watch the bound climb one stair per doubling.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, mo):
    pos = mo.ui.anywidget(
        TangleLatex(
            latex=r"\lvert \hat x - x\rvert \le 2^{\lfloor \log_2 \note{xx}{\tangle{x}} \rfloor - 11}\ \text{m}",
            parameters={"x": {"value": 5.53, "min_value": 0.05, "max_value": 120.0, "step": 0.01, "digits": 2, "color": STATE}},
            notes={"xx": "coordinate in metres"},
            theme="light",
        )
    )
    return (pos,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pos):
    _x = pos.values["x"]
    half_step = f16_spacing(_x) / 2
    stored = float(f16(_x))
    _xs = np.geomspace(0.05, 120.0, 400)
    _rows = [{"x": float(v), "e": 1000 * f16_spacing(v) / 2} for v in _xs]
    _k = kitchen_export()
    pos_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", label: "coordinate (m)", grid: true },
            y: { type: "log", label: "largest rounding error (mm)", grid: true },
            marks: [
                Plot.line(rows, { x: "x", y: "e", stroke: "#b45b1b", strokeWidth: 2, curve: "step-after" }),
                Plot.ruleX([kx], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.dot([{x: x, e: e}], { x: "x", y: "e", r: 6, fill: "#246bce" }),
            ],
        })
        """,
        variables={"rows": _rows, "x": float(_x), "e": 1000 * half_step, "kx": _k["max_abs_coordinate_m"]},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            pos,
            pos_plot,
            mo.md(
                rf"""
                Float16 stores ${_x:.2f}$ m as ${stored:.5f}$ m: off by ${1000 * abs(stored - _x):.3f}$ mm,
                bound ${1000 * half_step:.3f}$ mm. The dashed line marks the largest kitchen coordinate, {_k["max_abs_coordinate_m"]:.2f} m.
                """
            ),
        ],
        gap=0.6,
    )
    return half_step, stored


@app.cell(hide_code=True)
def _(half_step, mo, pos):
    _k = kitchen_export()
    mo.md(rf"""
    **Analogy.** A ruler whose marks spread out the further you read: fine near zero, coarse at the far end.

    **Do.** Predict first, then drag to check:

    1. Drag $x$ from 3.9 to 4.1. What happens to the bound?
    2. Find the coordinate where the bound passes 1 cm.
    3. Halve $x$. Does the bound halve too?

    **Observe.** At ${pos.values["x"]:.2f}$ m the bound is ${1000 * half_step:.3f}$ mm.
    The kitchen export met it exactly: largest error {1000 * _k["position_error_max_m"]:.3f} mm.
    Centring a scene near the origin keeps the stairs low.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_pos = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_pos])
    return (check_pos,)


@app.cell(hide_code=True)
def _(check_pos, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_pos.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Raw or activated: which numbers survive float16?

    Section 1 showed one stair rule. Now the same rule meets the two formats of T3.
    NuRec rounds the log scale $\ell$ and the logit $o$; the renderer then takes $e^{\hat\ell}$ and $\sigma(\hat o)$.
    A half-precision ParticleField would round $s = e^\ell$ and $\alpha = \sigma(o)$ themselves.
    Two places differ. Tiny scales fall below $2^{-14}$, where float16 has only the coarse step $2^{-24}$ (T1).
    Opacities near 1 round to exactly 1, and then no light passes the Gaussian.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, WEIGHT, mo):
    rawact = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"s &= e^{\note{ll}{\tangle{l}}}\ \text{m} \\"
                r"\alpha &= \sigma(\note{oo}{\tangle{o}})"
                r"\end{aligned}"
            ),
            parameters={
                "l": {"value": -11.0, "min_value": -17.0, "max_value": -1.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
                "o": {"value": 9.2, "min_value": -4.0, "max_value": 12.0, "step": 0.1, "digits": 1, "color": WEIGHT},
            },
            notes={"ll": "log of the spread", "oo": "opacity logit"},
            theme="light",
        )
    )
    return (rawact,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, rawact):
    _l, _o = rawact.values["l"], rawact.values["o"]
    _ls = np.linspace(-17.0, -1.0, 641)
    _raw, _act = scale_error_bounds(_ls)
    _rows = ([{"l": float(a), "e": float(b) * 100, "route": "float16 log (NuRec)"} for a, b in zip(_ls, _raw)]
             + [{"l": float(a), "e": float(b) * 100, "route": "float16 value"} for a, b in zip(_ls, _act)])
    s_raw, s_act = (float(v[0]) for v in scale_error_bounds([_l]))
    g_raw, g_act = (float(v[0]) for v in opacity_gap_errors([_o]))
    scale_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["float16 log (NuRec)", "float16 value"], range: ["#246bce", "#b45b1b"] },
            x: { label: "log scale l", grid: true },
            y: { type: "log", label: "largest relative error of s (%)", grid: true },
            marks: [
                Plot.line(rows, { x: "l", y: "e", stroke: "route", strokeWidth: 2, curve: "step-after" }),
                Plot.ruleX([lx], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleX([cut], { stroke: "#222222" }),
            ],
        })
        """,
        variables={"rows": _rows, "lx": float(_l), "cut": -14 * math.log(2.0)},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            rawact,
            scale_plot,
            mo.md(
                rf"""
                At $\ell = {_l:.1f}$ ($s = {tex_sci(math.exp(_l))}$ m) the scale error is at most ${100 * s_raw:.3f}$ % from the log
                and ${100 * s_act:.3f}$ % from the value. The black line is $\ell = \ln 2^{{-14}}$, the float16 normal limit.
                At $o = {_o:.1f}$ the light that passes, $1 - \alpha = {tex_sci(1 - float(sigmoid(_o)))}$, is off by
                ${100 * g_raw:.2f}$ % from the logit and ${100 * g_act:.2f}$ % from the value.
                """
            ),
        ],
        gap=0.6,
    )
    return g_act, s_act, s_raw


@app.cell(hide_code=True)
def _(g_act, mo, s_act, s_raw):
    _k = kitchen_export()
    mo.md(rf"""
    **Analogy.** Write a tiny price in cents, and it fits the label. In millions, the digits run out.

    **Do.** Predict first, then drag to check:

    1. Drag $\ell$ from $-9$ to $-12$. Which curve jumps?
    2. Drag $o$ above 8.5. When does the value route lose all light?
    3. Drag $\ell$ to $-2$. Do the routes differ?

    **Observe.** Now the log route errs by at most ${100 * s_raw:.3f}$ %, the value route by ${100 * s_act:.3f}$ %.
    The value route misses the light gap by ${100 * g_act:.1f}$ %.
    In the kitchen splat {100 * _k["share_linear_scales_below_normal"]:.1f} % of the scales lie below $2^{{-14}}$ m.
    {100 * _k["share_opacities_round_to_one"]:.2f} % of the opacities would round to 1.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_raw = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_raw])
    return (check_raw,)


@app.cell(hide_code=True)
def _(check_raw, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_raw.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The kernel decides which format can hold a model

    Precision is one question; the shape of each particle is another. 3DGRT trains a sharper kernel of degree 4 (T4).
    The ParticleField schema has only the Gaussian ellipsoid kernel, degree 2 (T3).
    The NuRec template keeps the degree as a number, so a 3DGRT model fits it unchanged.
    Can a wider or narrower Gaussian imitate degree 4? Drag the width factor $c$ and compare the curves.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    kern = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"k_n(d) &= \exp\!\big(-\tfrac{4.5}{3^{n}}\,d^{\,n}\big),\ n = \note{nn}{\tangle{n}} \\"
                r"g(d) &= \exp\!\big(-\tfrac{d^2}{2 \cdot \note{cc}{\tangle{c}}^2}\big)"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": 4, "min_value": 1, "max_value": 8, "step": 1, "digits": 0, "color": MODEL},
                "c": {"value": 1.0, "min_value": 0.5, "max_value": 2.0, "step": 0.01, "digits": 2, "color": MODEL},
            },
            notes={"nn": "kernel degree", "cc": "width of the Gaussian"},
            theme="light",
        )
    )
    return (kern,)


@app.cell(hide_code=True)
def _(ObservablePlot, kern, mo):
    _n, _c = int(kern.values["n"]), kern.values["c"]
    _d = np.linspace(0.0, 4.0, 161)
    _kn = kernel_response(_d, _n)
    _g = np.exp(-0.5 * (_d / _c) ** 2)
    fit_rms = float(np.sqrt(np.mean((_g - _kn) ** 2)))
    best_c, best_rms = best_gaussian_width(_n)
    _rows = ([{"d": float(a), "k": float(b), "curve": f"degree {_n}"} for a, b in zip(_d, _kn)]
             + [{"d": float(a), "k": float(b), "curve": "Gaussian, width c"} for a, b in zip(_d, _g)])
    kern_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: [kn, "Gaussian, width c"], range: ["#6f5cbd", "#246bce"] },
            x: { label: "distance d (standard deviations)", grid: true },
            y: { domain: [0, 1.02], label: "response", grid: true },
            marks: [
                Plot.line(rows, { x: "d", y: "k", stroke: "curve", strokeWidth: 2 }),
                Plot.ruleX([3], { stroke: "#888888", strokeDasharray: "4,4" }),
            ],
        })
        """,
        variables={"rows": _rows, "kn": f"degree {_n}"},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            kern,
            kern_plot,
            mo.md(
                rf"""
                Root mean square gap on $0 \le d \le 4$: ${fit_rms:.4f}$. The best width for degree {_n} is $c = {best_c:.2f}$,
                still ${best_rms:.4f}$ apart. All degrees meet at $d = 3$ (dashed), where the response is $e^{{-4.5}}$.
                """
            ),
        ],
        gap=0.6,
    )
    return best_c, best_rms, fit_rms


@app.cell(hide_code=True)
def _(best_rms, fit_rms, kern, mo):
    mo.md(rf"""
    **Analogy.** A felt-tip pen and a brush can draw lines of equal width, yet their edges never look the same.

    **Do.** Predict first, then drag to check:

    1. Set $n = 2$ and $c = 1$. How large is the gap?
    2. Set $n = 4$ and search the best $c$. Does the gap reach zero?
    3. Set $n = 8$. Where does the kernel drop?

    **Observe.** Degree {int(kern.values["n"])} against your Gaussian: gap ${fit_rms:.4f}$, best possible ${best_rms:.4f}$.
    Only degree 2 matches; a 3DGRT model needs the NuRec format, or a new fit as Gaussians.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_kern = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_kern])
    return (check_kern,)


@app.cell(hide_code=True)
def _(check_kern, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_kern.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the stair rule of float16": mo.md(r"""
            Why powers of two? A float16 number is $(1 + f/1024)\cdot 2^e$ with $f$ from 0 to 1023 and $e \ge -14$.
            Inside one octave $[2^e, 2^{e+1})$ only $f$ changes, by 1 per step: the spacing is $2^e/1024 = 2^{e-10}$ (T1).
            Why half? The nearest neighbour is never more than half a step away (T2).
            The test `test_spacing_rule_matches_numpy` compares the rule with numpy's own spacing.
            """),
            "Derivation: why a log keeps relative precision": mo.md(r"""
            Why look at the log? An error $\delta$ in $\ell$ becomes the factor $e^{\delta}$ in $s = e^{\ell}$.
            So the relative error of $s$ is $e^{\delta} - 1 \approx \delta$, whatever the size of $s$.
            The kitchen log scales reach below $-8$; there $\delta \le 2^{-8}$ (T1, T2), so the error is at most $e^{2^{-8}} - 1 = 0.39$ %.
            The test `test_kitchen_numbers_follow_the_rule` checks this against the measured maximum.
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

            **Teach back.** A colleague exports a 3DGRT city block, 3 km wide, as a half-precision ParticleField.
            Name the three problems this notebook predicts, and one fix for each.
            """),
            mo.accordion({"Answer": mo.md(r"""
            Positions 1.5 km from the origin round by up to $2^{10-11} = 0.5$ m: centre the scene or keep float32 (section 1).
            Small scales and opacities near 1 lose their values: store the raw numbers, as NuRec does (section 2).
            The degree-4 kernel has no ParticleField kernel: keep NuRec, or refit the model as Gaussians (section 3).
            """)}),
            mo.md(r"""
            **Gap check.** If the positions did not come, reread section 1 and the first derivation.
            If the formats did not come, reread section 2. If the kernel did not come, reread section 3.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 5. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
