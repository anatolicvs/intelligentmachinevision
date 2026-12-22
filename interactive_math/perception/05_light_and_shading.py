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
def irradiance(intensity, d, theta_deg):
    """Light power per area on a patch: E = I cos(theta) / d^2, and 0 when the patch faces away."""
    return intensity * np.maximum(0.0, np.cos(np.radians(theta_deg))) / np.asarray(d, dtype=float) ** 2


@app.function
def radiance(albedo, e):
    """What the camera receives from a matte patch: L = albedo * E / pi, the same in every viewing direction."""
    return albedo * np.asarray(e, dtype=float) / math.pi


@app.function
def ring_lights(zenith_deg):
    """Unit vectors to three far lights, 120 degrees apart, each `zenith_deg` away from the camera axis z."""
    a = math.radians(zenith_deg)
    phi = np.radians([90.0, 210.0, 330.0])
    return np.stack([math.sin(a) * np.cos(phi), math.sin(a) * np.sin(phi), np.full(3, math.cos(a))], axis=1)


@app.function
def normal_from_slant(slant_deg, azimuth_deg):
    """Unit normal tilted by `slant_deg` away from the camera axis, towards the azimuth."""
    s, p = math.radians(slant_deg), math.radians(azimuth_deg)
    return np.array([math.sin(s) * math.cos(p), math.sin(s) * math.sin(p), math.cos(s)])


@app.function
def shade(albedo, normals, lights):
    """Pixel value under each light of strength 1: albedo * max(0, s . n). Shape (..., number of lights)."""
    return np.asarray(albedo, dtype=float)[..., None] * np.maximum(0.0, np.asarray(normals) @ np.asarray(lights).T)


@app.function
def photometric_stereo(values, lights):
    """Solve S b = values for b = albedo * n. Returns (albedo, unit normals)."""
    b = np.asarray(values, dtype=float) @ np.linalg.inv(lights).T
    albedo = np.linalg.norm(b, axis=-1)
    return albedo, b / np.maximum(albedo, 1e-12)[..., None]


@app.function
def noise_gain(zenith_deg):
    """Sum of the three error variances of b, divided by the pixel noise variance: trace((S^T S)^-1)."""
    a = math.radians(zenith_deg)
    return 4.0 / (3.0 * math.sin(a) ** 2) + 1.0 / (3.0 * math.cos(a) ** 2)


@app.function
def best_zenith():
    """The light angle with the smallest noise gain: tan^2(a) = 2, in degrees. The three lights are then orthogonal."""
    return math.degrees(math.atan(math.sqrt(2.0)))


@app.function
def plate(depth_mm, width_mm, stain, noise=0.01, n=48, zenith_deg=40.0, seed=5):
    """A matte plate of 40 mm x 40 mm (ours): a Gaussian dent on the left, a dark flat stain on the right.

    Three photos with pixel noise, then photometric stereo for each pixel.
    """
    xs = (np.arange(n) + 0.5) / n * 40.0 - 20.0
    x, y = np.meshgrid(xs, xs)
    bump = depth_mm * np.exp(-0.5 * ((x + 9.0) ** 2 + y**2) / width_mm**2)
    # Height z = -bump. The normal of a height field is (-dz/dx, -dz/dy, 1), scaled to length 1.
    normals = np.stack([-bump * (x + 9.0) / width_mm**2, -bump * y / width_mm**2, np.ones_like(x)], axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    in_stain = (x - 9.0) ** 2 + y**2 < 36.0
    albedo = np.where(in_stain, stain, 0.8)
    lights = ring_lights(zenith_deg)
    photos = shade(albedo, normals, lights) + np.random.default_rng(seed).normal(0.0, noise, (n, n, 3))
    got_albedo, got_normals = photometric_stereo(photos, lights)
    tilt = np.degrees(np.arccos(np.clip(got_normals[..., 2], -1.0, 1.0)))
    in_dent = (x + 9.0) ** 2 + y**2 < 81.0
    return {"photo": photos[..., 0], "tilt": tilt, "albedo": got_albedo, "in_stain": in_stain, "in_dent": in_dent,
            "true_tilt": np.degrees(np.arccos(normals[..., 2]))}


@app.function
def steepest_tilt(depth_mm, width_mm):
    """Largest wall angle of a Gaussian dent: atan(h / (w sqrt(e))), at the distance w from its middle."""
    return math.degrees(math.atan(depth_mm / (width_mm * math.sqrt(math.e))))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("A small lamp moves from 1 m to 2 m. How much light per area remains, and why?",
         "One quarter. The same power crosses a sphere with four times the area."),
        ("Where does the cosine in Lambert's law come from?",
         "From area. A tilted patch catches a narrower beam: its width shrinks by cos(theta)."),
        ("Why does a matte patch look equally bright from every side?",
         "Its radiance is albedo * E / pi in each viewing direction. Only the light direction matters."),
        ("Photometric stereo: what goes in, what comes out?",
         "Three photos from one fixed camera, one light on at a time. Out come the normal and the albedo of each pixel."),
        ("Why does one photo not separate a dent from a stain?",
         "It gives one number, the product of albedo and s . n. A dark stain and a tilted wall give the same product."),
        ("What breaks the linear solve of photometric stereo?",
         "A light that does not reach the patch. Its value is 0, which is not s . n any more."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Point source: equal in all directions",
         "A point source with intensity $I$ sends the power $I$ into each unit of solid angle."),
        ("T2", "Area of a sphere",
         "A sphere with radius $d$ has the area $4 \\pi d^2$, and a full turn holds the solid angle $4 \\pi$."),
        ("T3", "Matte surface: one radiance",
         "A Lambertian surface sends the radiance $\\rho E / \\pi$ into every viewing direction. This is its definition."),
        ("T4", "Three independent equations, one solution",
         "A 3 x 3 linear system with a nonzero determinant has exactly one solution."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("E", "Light falls with distance and tilt", ["T1", "T2"]),
        ("S", "Pixel value = albedo times s.n", ["E", "T3"]),
        ("P", "Three lights give the normal", ["S", "T4"]),
        ("D", "Tell a dent from a stain", ["P"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Two unit vectors enclose an angle of 60 degrees. What is their dot product?",
         "0.5", ["0.87", "1", "60"],
         "The dot product of unit vectors is the cosine of the angle: cos 60 degrees = 0.5. The value 0.87 is the sine. "
         "If this was new, read [Rotations and homogeneous transforms](../foundations/02_rotations_transforms.py)."),
        ("footing", "Three equations have three unknowns, and the determinant is 0. What follows?",
         "No solution, or infinitely many", ["Exactly one solution", "The solution is the zero vector"],
         "With determinant 0 one equation repeats the others, or it contradicts them. "
         "If this was new, read [Linear systems](../linear_algebra/01_linear_systems.py)."),
        (1, "A lamp moves from 1 m to 3 m above a table. What part of the light per area remains?",
         "1/9", ["1/3", "1/6", "1/27"],
         "The same power spreads over 3 x 3 = 9 times the area. The answer 1/3 forgets that area grows in two directions."),
        (1, "A camera walks around a matte patch. Lamp and patch stay fixed. What happens to the pixel value?",
         "It stays the same", ["It falls with the cosine of the camera angle", "It falls with the camera distance squared"],
         "A Lambertian patch has one radiance for all directions (T3). The cosine belongs to the angle of the light. "
         "The inverse square belongs to the distance of the light."),
        (2, "All three lights sit almost straight above the patch. What happens to the recovered normal?",
         "Its tilt becomes very noisy", ["Its tilt becomes very exact", "Its tilt is not affected"],
         "The three equations are then almost equal, so small pixel noise gives a large tilt error. "
         "Bright pixels alone do not help: the lights must differ."),
        (2, "One of the three lights does not reach the patch. What does the linear solve return?",
         "A wrong normal, without a warning", ["The right normal with more noise", "No answer at all"],
         "The pixel shows 0, but s . n is negative. The solver takes the 0 as a measurement and answers anyway. "
         "A fourth light helps to notice this."),
        (3, "A flat spot of dark paint lies on the plate. Which map shows it?",
         "Only the albedo map", ["Only the tilt map", "Both maps", "None of the two maps"],
         "All three values fall by the same factor. So b = albedo * n gets shorter and keeps its direction."),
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
def test_sphere_collects_all_power():
    # Integrate I / d^2 over the sphere with a grid in the polar angle: the total is 4 pi I for each radius.
    for d in (0.5, 2.0, 7.0):
        th = np.linspace(0.0, math.pi, 20_001)
        total = np.trapezoid(irradiance(3.0, d, 0.0) * 2.0 * math.pi * d**2 * np.sin(th), th)
        assert abs(total - 4.0 * math.pi * 3.0) < 1e-6


@app.function
def test_tilted_patch_catches_the_cosine():
    # 400,000 seeded parallel rays fall on a square of side 2. A tilted plate of side 1 stops the rays with
    # |x| < cos(theta) / 2 and |y| < 1/2. The scaled share has a standard error
    # of 4 sqrt(p (1 - p) / 400,000) < 0.0028 for p < 0.25. A tolerance of 0.02 is 7 of them (false failure below 1e-11).
    rays = np.random.default_rng(2).uniform(-1.0, 1.0, (400_000, 2))
    for theta in (0.0, 35.0, 60.0):
        half = 0.5 * math.cos(math.radians(theta))
        share = np.mean((np.abs(rays[:, 0]) < half) & (np.abs(rays[:, 1]) < 0.5)) * 4.0
        assert abs(share - irradiance(1.0, 1.0, theta)) < 0.02


@app.function
def test_matte_patch_sends_out_albedo_times_e():
    # The radiance L into all directions, weighted with cos, sums to the outgoing power albedo * E.
    th = np.linspace(0.0, math.pi / 2, 20_001)
    out = np.trapezoid(radiance(0.6, 5.0) * np.cos(th) * 2.0 * math.pi * np.sin(th), th)
    assert abs(out - 0.6 * 5.0) < 1e-6


@app.function
def test_photometric_stereo_returns_normal_and_albedo():
    lights = ring_lights(40.0)
    for slant, azimuth, rho in [(0.0, 0.0, 0.9), (25.0, 70.0, 0.4), (45.0, 200.0, 0.7)]:
        n = normal_from_slant(slant, azimuth)
        got_rho, got_n = photometric_stereo(shade(rho, n, lights), lights)
        assert abs(got_rho - rho) < 1e-12 and np.allclose(got_n, n, atol=1e-12)


@app.function
def test_a_shadow_breaks_the_solve():
    lights, n = ring_lights(60.0), normal_from_slant(50.0, 270.0)
    assert float(lights[0] @ n) < 0.0
    _, got = photometric_stereo(shade(0.8, n, lights), lights)
    assert math.degrees(math.acos(float(got @ n))) > 5.0


@app.function
def test_noise_gain_and_best_angle():
    for a in (15.0, 40.0, 70.0):
        s = ring_lights(a)
        assert abs(np.trace(np.linalg.inv(s.T @ s)) - noise_gain(a)) < 1e-9
    grid = np.linspace(5.0, 85.0, 80_001)
    best = grid[np.argmin([noise_gain(g) for g in grid])]
    assert abs(best - best_zenith()) < 0.002 and abs(noise_gain(best_zenith()) - 3.0) < 1e-12
    s = ring_lights(best_zenith())
    assert np.allclose(s @ s.T, np.eye(3), atol=1e-12)


@app.function
def test_steepest_wall_of_the_dent():
    r = np.linspace(0.0, 30.0, 300_001)
    slope = np.max(np.abs(np.gradient(1.2 * np.exp(-0.5 * (r / 4.0) ** 2), r)))
    assert abs(math.degrees(math.atan(slope)) - steepest_tilt(1.2, 4.0)) < 1e-4


@app.function
def test_plate_separates_dent_and_stain():
    p = plate(1.0, 3.0, 0.4, noise=0.0)
    assert np.allclose(p["tilt"], p["true_tilt"], atol=1e-5)
    assert p["tilt"][p["in_stain"]].max() < 0.5 and p["tilt"][p["in_dent"]].max() > 10.0
    assert np.allclose(p["albedo"][p["in_dent"]], 0.8) and np.allclose(p["albedo"][p["in_stain"]], 0.4)


@app.function
def test_quiz_answers():
    assert abs(float(normal_from_slant(60.0, 0.0) @ np.array([0.0, 0.0, 1.0])) - 0.5) < 1e-12
    assert abs(irradiance(1.0, 3.0, 0.0) / irradiance(1.0, 1.0, 0.0) - 1.0 / 9.0) < 1e-12
    assert abs(irradiance(1.0, 2.0, 0.0) - 0.25) < 1e-12
    assert noise_gain(5.0) > 50.0 * noise_gain(best_zenith())
    lights, n = ring_lights(40.0), normal_from_slant(20.0, 10.0)
    dark = photometric_stereo(shade(0.2, n, lights), lights)
    assert np.allclose(dark[1], n) and abs(dark[0] - 0.2) < 1e-12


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


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Light and shading: what a pixel value says about a surface

    A camera above a conveyor belt must find dents in metal lids. A dent changes no color, only the direction of the surface.
    So the camera has to read shape from brightness. This notebook builds the rule that links the two.
    It then turns the rule around: three photos with three lights give the surface direction at every pixel.

    | Where this idea lives in the repository | File |
    |---|---|
    | Random light strength, tint and direction for training images | [`keypoint_data.py`](../../integrations/drone_mujoco/perception/keypoint_data.py), function `_lights` |
    | Measured effect of dark light on a keypoint network | [`integrations/drone_mujoco/perception/`](../../integrations/drone_mujoco/perception/README.md) |
    | A light that follows the camera of the drone | [`foreground.py`](../../integrations/drone_mujoco/splat/foreground.py) |

    Notation: $\rho$ is the albedo, the share of light that a surface sends back. $n$ is the unit normal of the surface.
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
    ## 1. How much light lands on a patch

    A lamp hangs above the belt. How bright is one patch of the lid?
    The lamp sends the same power into every direction (T1). At the distance $d$ this power covers a sphere of area $4\pi d^2$ (T2).
    Twice the distance means four times the area, so each patch gets a quarter of the light.
    A tilted patch catches less: its shadow is narrower than the patch itself, by the factor $\cos\theta$.
    Together this gives the irradiance $E$. The matte patch then sends the radiance $L$ to the camera (T3).
    The cosine law comes from J. H. Lambert, *Photometria* (1760).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    lamp = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"E &= \frac{I\,\cos\theta}{d^2} = \frac{\note{ii}{\tangle{i}}\,\cos \note{tt}{\tangle{th}}^\circ}{\note{dd}{\tangle{d}}^2} \\[8pt]"
                r"L &= \frac{\rho}{\pi}\,E,\qquad \rho = \note{rr}{\tangle{rho}}"
                r"\end{aligned}"
            ),
            parameters={
                "i": {"value": 100, "min_value": 10, "max_value": 400, "step": 5, "digits": 0, "color": DATA},
                "th": {"value": 30, "min_value": 0, "max_value": 90, "step": 1, "digits": 0, "color": STATE},
                "d": {"value": 1.0, "min_value": 0.4, "max_value": 3.0, "step": 0.05, "digits": 2, "color": STATE},
                "rho": {"value": 0.8, "min_value": 0.05, "max_value": 1.0, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={
                "ii": "lamp intensity, candela",
                "tt": "tilt away from the lamp",
                "dd": "distance to the lamp, m",
                "rr": "albedo of the patch",
            },
            theme="light",
        )
    )
    return (lamp,)


@app.cell(hide_code=True)
def _(ObservablePlot, lamp, mo):
    _v, _v0 = lamp.values, lamp.committed_values
    e_now = float(irradiance(_v["i"], _v["d"], _v["th"]))
    l_now = float(radiance(_v["rho"], e_now))
    _l0 = float(radiance(_v0["rho"], irradiance(_v0["i"], _v0["d"], _v0["th"])))
    _ds = np.linspace(0.4, 3.0, 131)
    _ts = np.linspace(0.0, 90.0, 91)
    _dist = [{"x": float(x), "y": float(y)} for x, y in zip(_ds, radiance(_v["rho"], irradiance(_v["i"], _ds, _v["th"])))]
    _ang = [{"x": float(x), "y": float(y)} for x, y in zip(_ts, radiance(_v["rho"], irradiance(_v["i"], _v["d"], _ts)))]

    def _curve(rows, x, x0, label):
        return ObservablePlot(
            """
            Plot.plot({
                width, height, marginLeft: 50,
                x: { label: label }, y: { grid: true, label: "radiance L, cd/m²", zero: true },
                marks: [
                    Plot.ruleY([0]),
                    Plot.line(rows, { x: "x", y: "y", stroke: "#444444", strokeWidth: 2 }),
                    Plot.dot(old, { x: "x", y: "y", stroke: "#888888", r: 6 }),
                    Plot.dot(now, { x: "x", y: "y", fill: "#246bce", r: 6 }),
                ],
            })
            """,
            variables={"rows": rows, "label": label, "now": [{"x": x, "y": l_now}], "old": [{"x": x0, "y": _l0}]},
            width=350, height=260,
        )

    mo.vstack(
        [
            lamp,
            mo.hstack([_curve(_dist, _v["d"], _v0["d"], "distance d, m"), _curve(_ang, _v["th"], _v0["th"], "tilt θ, degrees")],
                      justify="start", gap=1),
            mo.md(rf"""
            The patch gets $E = {e_now:.1f}$ lux and shows $L = {l_now:.1f}\ \text{{cd/m}}^2$ to the camera.
            Blue: the patch now. Gray ring: the patch before your last drag.
            """),
        ],
        gap=0.6,
    )
    return e_now, l_now


@app.cell(hide_code=True)
def _(e_now, l_now, lamp, mo):
    _v = lamp.values
    _far = float(irradiance(_v["i"], 2 * _v["d"], _v["th"]))
    mo.md(rf"""
    **Analogy.** Butter from one spoon spreads over a slice of bread. A slice twice as long and twice as wide gets a layer one quarter as thick.

    **Do.** Predict first, then drag to check:

    1. Double the distance $d$. What happens to $L$?
    2. Drag $\theta$ from 0 to 60 degrees. How much light is left?
    3. Halve $\rho$ and double $I$. Does the camera see a change?

    **Observe.** At twice the distance the patch gets {_far:.1f} lux in place of {e_now:.1f} lux.
    The first ten degrees of tilt cost only {(1 - math.cos(math.radians(10))) * 100:.1f} % of the light. From 70 to 80 degrees half of the rest is lost.
    Many triples of $\rho$, $\theta$ and $I$ give the same $L = {l_now:.1f}$. One pixel value does not name its cause.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_lamp = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_lamp])
    return (check_lamp,)


@app.cell(hide_code=True)
def _(check_lamp, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_lamp.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Three lights, one normal

    One pixel gives one number, but a surface direction and an albedo hide in it. Where do more equations come from?
    Move the light, not the camera. Then the same pixel still looks at the same patch.
    For a far light with unit direction $s_k$ and strength 1, section 1 gives the pixel value $\rho\,(s_k \cdot n)$.
    Put both unknowns into one vector $b = \rho\,n$. Three lights give three linear equations, $S\,b = p$.
    One solution exists if the three lights do not lie in one plane (T4).
    The length of $b$ is the albedo, and its direction is the normal.
    R. J. Woodham named this photometric stereo (*Optical Engineering* 19(1), 1980).

    Three lights stand in a ring, 120 degrees apart, at the angle $a$ from the camera axis.
    Each pixel value carries noise with the standard deviation $\sigma$.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    ring = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"p_k &= \rho\,(s_k \cdot n) + \text{noise},\qquad \sigma = \note{ss}{\tangle{sig}} \\[4pt]"
                r"n &:\ \text{slant } \note{sl}{\tangle{slant}}^\circ,\ \text{azimuth } \note{az}{\tangle{azim}}^\circ \\[4pt]"
                r"\rho &= \note{rr}{\tangle{rho}},\qquad a = \note{aa}{\tangle{a}}^\circ"
                r"\end{aligned}"
            ),
            parameters={
                "sig": {"value": 0.02, "min_value": 0.0, "max_value": 0.08, "step": 0.005, "digits": 3, "color": UNCERTAINTY},
                "slant": {"value": 25, "min_value": 0, "max_value": 70, "step": 1, "digits": 0, "color": STATE},
                "azim": {"value": 40, "min_value": 0, "max_value": 360, "step": 5, "digits": 0, "color": STATE},
                "rho": {"value": 0.8, "min_value": 0.1, "max_value": 1.0, "step": 0.05, "digits": 2, "color": STATE},
                "a": {"value": 40, "min_value": 5, "max_value": 80, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "ss": "pixel noise",
                "sl": "tilt of the patch",
                "az": "where it tilts to",
                "rr": "albedo of the patch",
                "aa": "angle of the lights",
            },
            theme="light",
        )
    )
    return (ring,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, ring):
    _v = ring.values
    _lights = ring_lights(_v["a"])
    _n = normal_from_slant(_v["slant"], _v["azim"])
    _clean = shade(_v["rho"], _n, _lights)
    _noisy = _clean + np.random.default_rng(4).normal(0.0, 1.0, (250, 3)) * _v["sig"]
    _albedos, _normals = photometric_stereo(_noisy, _lights)
    _err = np.degrees(np.arccos(np.clip(_normals @ _n, -1.0, 1.0)))
    ring_result = {"err": float(np.median(_err)), "rho": float(np.median(_albedos)), "dark": [k + 1 for k in range(3) if _lights[k] @ _n <= 0.0]}
    _bars = [{"light": f"light {k + 1}", "p": float(_clean[k])} for k in range(3)]
    bars_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, x: { label: null }, y: { domain: [0, 1], grid: true, label: "pixel value p" },
            marks: [ Plot.barY(bars, { x: "light", y: "p", fill: "#147a68", insetLeft: 8, insetRight: 8 }), Plot.ruleY([0]) ],
        })
        """,
        variables={"bars": _bars}, width=250, height=300,
    )
    _pts = [{"x": float(a), "y": float(b)} for a, b in _normals[:, :2]]
    _ls = [{"x": float(s[0]), "y": float(s[1]), "t": str(k + 1)} for k, s in enumerate(_lights)]
    _ring = [{"x": math.cos(t), "y": math.sin(t)} for t in np.linspace(0, 2 * math.pi, 91)]
    normal_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, x: { domain: [-1.05, 1.05], label: "x part of the unit vector" },
            y: { domain: [-1.05, 1.05], label: "y part" },
            marks: [
                Plot.line(ring, { x: "x", y: "y", stroke: "#bbbbbb" }),
                Plot.dot(pts, { x: "x", y: "y", fill: "#246bce", fillOpacity: 0.3, r: 2.5 }),
                Plot.dot(truth, { x: "x", y: "y", stroke: "#222222", symbol: "times", r: 7, strokeWidth: 2.5 }),
                Plot.dot(ls, { x: "x", y: "y", fill: "#ffffff", stroke: "#6f5cbd", strokeWidth: 2, r: 9 }),
                Plot.text(ls, { x: "x", y: "y", text: "t", fill: "#222222" }),
            ],
        })
        """,
        variables={"ring": _ring, "pts": _pts, "ls": _ls, "truth": [{"x": float(_n[0]), "y": float(_n[1])}]},
        width=340, height=340,
    )
    _warn = (f"Light {ring_result['dark'][0]} does not reach the patch, so the solve is wrong." if ring_result["dark"]
             else "All three lights reach the patch.")
    mo.vstack(
        [
            ring,
            mo.hstack([bars_plot, normal_plot], justify="start", gap=1),
            mo.md(rf"""
            Left: the three pixel values without noise. Right: the unit sphere from above, with the lights as numbered circles.
            The cross is the true normal. Each blue dot is the normal from one noisy triple of pixel values.
            {_warn}
            The median error is {ring_result["err"]:.1f} degrees, and the median albedo is {ring_result["rho"]:.2f}.
            """),
        ],
        gap=0.6,
    )
    return (ring_result,)


@app.cell(hide_code=True)
def _(mo, ring, ring_result):
    _a = ring.values["a"]
    mo.md(rf"""
    **Analogy.** You feel for a bump on a wall with a torch. You hold the torch to the left, to the right and below.
    The side that lights up tells where the bump faces.

    **Do.** Predict first, then drag to check:

    1. Drag $a$ down to 5 degrees. What happens to the cloud of blue dots?
    2. Set $\sigma$ to 0. Where do all dots go?
    3. Set $a$ to 70 and the slant to 60 degrees. Turn the azimuth until one bar is 0. Is the cross still in the cloud?

    **Observe.** The noise of $b$ grows with the factor $g(a) = {noise_gain(_a):.2f}$ at $a = {_a:.0f}$ degrees.
    Its lowest value is {noise_gain(best_zenith()):.0f}, at {best_zenith():.1f} degrees, where the lights stand at right angles to each other.
    Wide lights also cast more shadows. A real rig balances the two. The median error now is {ring_result["err"]:.1f} degrees.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ring = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_ring])
    return (check_ring,)


@app.cell(hide_code=True)
def _(check_ring, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_ring.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A dent or a stain?

    Back to the belt. A dark spot on a lid can be a dent, which is a defect, or a harmless stain. In one photo, both make dark pixels.
    The two causes differ in $b = \rho\,n$ from section 2. A stain changes the length of $b$, a dent changes its direction.
    So solve for $b$ at every pixel and draw two maps: the tilt of $n$ and the albedo $\rho$.
    The plate below measures 40 mm by 40 mm. A dent of the depth $h$ sits on the left, a round stain on the right.
    The lights stand at 40 degrees, and the pixel noise is 0.01.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    lid = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{dent}\quad & z = -\note{hh}{\tangle{h}}\ e^{-r^2 / (2 \cdot \note{ww}{\tangle{w}}^2)}\ \text{mm} \\[4pt]"
                r"\text{stain}\quad & \rho = \note{rr}{\tangle{rho}}\quad (\text{plate: } 0.8)"
                r"\end{aligned}"
            ),
            parameters={
                "h": {"value": 0.8, "min_value": 0.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": STATE},
                "w": {"value": 3.0, "min_value": 1.5, "max_value": 6.0, "step": 0.1, "digits": 1, "color": MODEL},
                "rho": {"value": 0.55, "min_value": 0.1, "max_value": 1.0, "step": 0.05, "digits": 2, "color": STATE},
            },
            notes={"hh": "depth of the dent, mm", "ww": "width of the dent, mm", "rr": "albedo of the stain"},
            theme="light",
        )
    )
    return (lid,)


@app.cell(hide_code=True)
def _(ObservablePlot, lid, mo):
    _v = lid.values
    _p = plate(_v["h"], _v["w"], _v["rho"])
    lid_result = {"dent": float(_p["tilt"][_p["in_dent"]].max()), "stain": float(_p["tilt"][_p["in_stain"]].max()),
                  "rho": float(np.median(_p["albedo"][_p["in_stain"]])), "wall": steepest_tilt(_v["h"], _v["w"])}

    def _map(values, title, domain, scheme, reverse):
        _n = values.shape[0]
        return ObservablePlot(
            """
            Plot.plot({
                title, width, height, marginLeft: 34, marginBottom: 44,
                x: { label: "mm", domain: [0, 40] }, y: { label: null, domain: [0, 40] },
                color: { type: "linear", scheme, reverse, domain, clamp: true },
                marks: [ Plot.raster(values, { width: n, height: n, x1: 0, x2: 40, y1: 0, y2: 40, imageRendering: "pixelated" }) ],
            })
            """,
            variables={"values": [round(float(q), 3) for q in values.ravel()], "n": _n, "title": title,
                       "domain": domain, "scheme": scheme, "reverse": reverse},
            width=235, height=250,
        )

    mo.vstack(
        [
            lid,
            mo.hstack(
                [
                    _map(_p["photo"], "Photo with light 1", [0.2, 1.0], "greys", True),
                    _map(_p["tilt"], "Tilt: white 0°, blue 30°", [0, 30], "blues", False),
                    _map(_p["albedo"], "Albedo: black 0.2, white 1", [0.2, 1.0], "greys", True),
                ],
                justify="start", gap=0.5,
            ),
            mo.md(rf"""
            Largest tilt inside the dent: {lid_result["dent"]:.1f} degrees. Largest tilt inside the stain: {lid_result["stain"]:.1f} degrees.
            The albedo of the stain comes back as {lid_result["rho"]:.2f}.
            """),
        ],
        gap=0.6,
    )
    return (lid_result,)


@app.cell(hide_code=True)
def _(lid, lid_result, mo):
    _v = lid.values
    mo.md(rf"""
    **Analogy.** A pressed coin and a printed coin look alike on a photo. Run a fingertip over them, and only one has an edge.

    **Do.** Predict first, then drag to check:

    1. Set the stain to 0.8. Which map changes?
    2. Drag $h$ down. At which depth does the dent drown in the noise of the tilt map?
    3. Keep $h$ and make the dent wider. Is it easier or harder to find?

    **Observe.** The steepest wall has the angle $\arctan(h / (w\sqrt{{e}})) = {lid_result["wall"]:.1f}$ degrees.
    The maps see slope, not depth. At the same depth, a wide dent hides better than a narrow one.
    Inside the flat stain the tilt still reaches {lid_result["stain"]:.1f} degrees. That is pixel noise, and dark pixels suffer more from it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_lid = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_lid])
    return (check_lid,)


@app.cell(hide_code=True)
def _(check_lid, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_lid.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the inverse square and the cosine": mo.md(r"""
            Why a sphere? All its points have the same distance to the lamp, so by T1 they get the same light.
            The lamp sends out the power $4\pi I$ (T1, T2). Divide by the area: $E = 4\pi I / (4\pi d^2) = I / d^2$.
            Why a cosine? Look at a patch of width $w$ from the lamp. Tilted by $\theta$, it covers only the width $w\cos\theta$ of the beam.
            The same power would need the full width, so $E = I\cos\theta / d^2$.
            `test_sphere_collects_all_power` integrates over the sphere. `test_tilted_patch_catches_the_cosine` counts random rays.
            """),
            "Derivation: why the radiance has a pi in it": mo.md(r"""
            Why not $L = \rho E$? The patch sends its light into a whole half space, and the camera sees one direction.
            A constant radiance $L$ sends the power $\int L \cos\vartheta\,d\Omega$ out of each unit of area. Over the half space:

            $$\int_0^{\pi/2} L\cos\vartheta\;2\pi\sin\vartheta\,d\vartheta = \pi L.$$

            By the meaning of albedo this must equal $\rho E$, so $L = \rho E / \pi$.
            `test_matte_patch_sends_out_albedo_times_e` checks the integral on a grid.
            """),
            "Derivation: the best angle of the lights": mo.md(r"""
            Why ask? Lights close together give almost equal equations, and lights at the horizon hardly reach a flat patch.
            So a best angle must lie between. The error of $b = S^{-1}p$ has the covariance $\sigma^2 (S^\top S)^{-1}$.
            For the ring, $S^\top S$ is diagonal with the entries $\tfrac{3}{2}\sin^2 a$, $\tfrac{3}{2}\sin^2 a$ and $3\cos^2 a$.
            Add the three inverse entries:

            $$g(a) = \frac{4}{3\sin^2 a} + \frac{1}{3\cos^2 a}.$$

            Set $u = \sin^2 a$ and the derivative to zero: $4 (1 - u)^2 = u^2$, so $u = 2/3$ and $\tan^2 a = 2$.
            There $g = 3$, and the three light directions are orthogonal.
            `test_noise_gain_and_best_angle` compares $g$ with the matrix inverse and searches the minimum on a grid.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. On a robot

    An inspection camera controls its lamps. A drone or a mobile robot does not: the light of the day decides.
    By section 1, a network then sees the same object with other pixel values. Training must cover that change.
    The drone lesson renders gates in MuJoCo and draws the light at random for each image:

    | Quantity | Training images | Test set `shift_light` |
    |:---|:---|:---|
    | Light strength | 0.45 to 1.0 | 0.12 to 0.3 |
    | Tint | within 10 % | strong orange or blue |
    | Direction of the second light | random | random |

    A keypoint network, started from ImageNet weights, then marks the four corners of the gate. Its mean corner error, from 5 training seeds:

    | Training images | Test images like training | Darker, tinted light |
    |---:|:---|:---|
    | 1,000 | 1.26 px | 2.52 px |
    | 4,000 | 0.78 px | 1.57 px |
    | 16,000 | 0.64 px | 1.17 px |
    | 64,000 | 0.61 px | 1.13 px |

    More images of the same light range help both columns, but dark light stays almost twice as hard.
    The numbers come from section "Data size and pretraining" of the
    [perception lesson](../../integrations/drone_mujoco/perception/README.md).
    The images are public:
    [drone-gate-keypoints-mujoco](https://huggingface.co/datasets/anatolicvs/drone-gate-keypoints-mujoco), including the test set `shift_light`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 5. Teach back

            **Teach back.** A patch shows the values 0.4, 0.4 and 0.4 under the three ring lights. What is its normal, and why?
            Then all three values fall to 0.2. What changed on the patch? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            The ring is symmetric about the camera axis. Equal values need equal $s_k \cdot n$, so $n$ points straight at the camera.
            Half of each value keeps the direction of $b$ and halves its length. The albedo is half as large: a stain, no dent.
            """)}),
            mo.md(r"""
            **Gap check.** If the first part did not come, reread section 2. For the second part, reread section 3.
            Color comes next: [Color and gamma](06_color_and_gamma.py) shows why file values are not light.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 6. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
