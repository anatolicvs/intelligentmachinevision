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
    # The scene of sheet 05, Ex 1: mobile_robotics/sheet05_sensor_models/solution.py
    TOWERS = np.array([[12.0, 4.0], [5.0, 7.0]])                    # x0, x1
    DISTANCES = np.array([3.9, 4.5])                                # the readings d0, d1 [m]
    VARIANCES = np.array([1.0, 1.5])                                # the variances of the two readings
    UNIVERSITY, HOME = np.array([10.0, 8.0]), np.array([6.0, 3.0])  # the places m0, m1
    PRIOR = np.array([0.7, 0.3])                                    # Ex 1c: home, university
    # The checks of Ex 2: mobile_robotics/sheet05_sensor_models/run.py
    POSE, LANDMARK = np.array([1.0, 2.0, 0.5]), np.array([4.0, 6.0])
    CASES = ((0.2, 0.1), (0.5, 1.0), (0.5, 2.0))                    # (sigma_r [m], sigma_b [rad])


@app.function
def normal_pdf(e, var):
    # from mobile_robotics/sheet05_sensor_models/helpers.py: the density of N(0, var) at e; var is a variance
    return np.exp(-0.5 * e * e / var) / np.sqrt(2.0 * np.pi * var)


@app.function
def likelihood(m, towers=TOWERS, d=DISTANCES, var=VARIANCES):
    # from mobile_robotics/sheet05_sensor_models/solution.py, Ex 1a: p(z | m) = prod_i N(d_i; |m - x_i|, var_i)
    expected = np.linalg.norm(m[..., None, :] - towers, axis=-1)  # the distance that each tower expects
    return np.prod(normal_pdf(d - expected, var), axis=-1)


@app.function
def posterior(likelihoods, prior):
    # from solution.py, Ex 1c: Bayes rule over a finite set of places
    joint = np.asarray(likelihoods) * prior
    return joint / joint.sum()


@app.function
def expected_measurement(x, landmark):
    # from solution.py, Ex 2: the reading (r_hat, b_hat) of a perfect sensor at the pose x = (x, y, theta)
    dx, dy = landmark[..., 0] - x[..., 0], landmark[..., 1] - x[..., 1]
    b = np.arctan2(dy, dx) - x[..., 2]
    return np.stack([np.hypot(dx, dy), (b + np.pi) % (2.0 * np.pi) - np.pi], axis=-1)


@app.function
def range_bearing_factors(z, x, landmark, var_r, var_b):
    # from solution.py, Ex 2 (range_bearing_likelihood): the two densities; p(z | x, l) is their product
    h = expected_measurement(x, landmark)
    e_b = (z[..., 1] - h[..., 1] + np.pi) % (2.0 * np.pi) - np.pi  # the shorter way around the circle
    return normal_pdf(z[..., 0] - h[..., 0], var_r), normal_pdf(e_b, var_b)


@app.function
def wrapped_normal_pdf(e, var, k=4):
    # from helpers.py: the exact density of the angle wrap(b + noise), sum_k N(e + 2 pi k; 0, var)
    return sum(normal_pdf(e + 2.0 * np.pi * j, var) for j in range(-k, k + 1))


@app.function
def sample_range_bearing(rng, x, landmark, var_r, var_b, n):
    # from helpers.py: the sensor of Ex 2 as a generator, z_r = r_hat + e_r and z_b = wrap(b_hat + e_b)
    r_hat, b_hat = expected_measurement(x, landmark)
    z_r = r_hat + np.sqrt(var_r) * rng.standard_normal(n)
    z_b = b_hat + np.sqrt(var_b) * rng.standard_normal(n)
    return np.stack([z_r, (z_b + np.pi) % (2.0 * np.pi) - np.pi], axis=-1)


@app.function
def model_area(r_hat, sigma_r, sigma_b):
    # README of the lesson, Ex 2: the integral of the model over z_r >= 0 and z_b in [-pi, pi)
    return 0.5 * (1.0 + math.erf(r_hat / (math.sqrt(2.0) * sigma_r))) * math.erf(math.pi / (math.sqrt(2.0) * sigma_b))


@app.function
def course_numbers():
    # Numbers that the lesson measured: name -> (results file, key, value as the text shows it)
    file = "mobile_robotics/sheet05_sensor_models/figures/results.json"
    return {
        "ratio": (file, "ex1.ratio_university_to_home", 8.55),
        "posterior": (file, "ex1.posterior_university", 0.786),
        "over_places": (file, "ex1.integral_over_places_m.box_half_width_25_m", 1.924),
        "over_readings": (file, "ex1.integral_over_readings_z.university", 1.0),
        "area_large": (file, "ex2.cases.2.integral_over_z", 0.884),
        "trap_wrap": (file, "ex2.wrap_trap.ours", 7.918),
        "trap_raw": (file, "ex2.wrap_trap.without_wrap", 0.0),
    }


@app.function
def test_the_two_towers_give_the_numbers_and_the_answers_of_section_1():
    lu, lh = likelihood(UNIVERSITY), likelihood(HOME)  # expected values: figures/results.json of the lesson, key ex1
    assert abs(lu - 0.09789228652717094) < 1e-12 and abs(lh - 0.011445192088352303) < 1e-12
    assert np.allclose(posterior([lh, lu], PRIOR), [0.2143333365033677, 0.7856666634966324])
    crossings = np.array([[8.108280817487998, 3.745988574138662], [9.499995044580967, 6.993321770688924]])
    m = np.stack(np.meshgrid(-1.9 + 0.2 * np.arange(100), -1.9 + 0.2 * np.arange(80)), axis=-1)  # the map of the plot
    peak = 1.0 / (2.0 * np.pi * np.sqrt(VARIANCES.prod()))
    assert np.allclose(likelihood(crossings), peak) and likelihood(m).max() <= peak  # largest where both circles meet
    assert abs(likelihood(m).sum() * 0.04 - 1.924238900587834) < 1e-6  # not 1: no density over the places
    v = np.round(np.arange(0.5, 4.05, 0.1), 1)  # each position of the number in section 1
    lh, lu = (np.array([likelihood(p, var=np.array([a, VARIANCES[1]])) for a in v]) for p in (HOME, UNIVERSITY))
    assert np.all(np.diff(lu / lh) < 0) and 1.6 < (lu / lh)[-1] < 1.7  # the lead shrinks, the university stays ahead
    home_wins = np.array([posterior([a, b], PRIOR)[0] > 0.5 for a, b in zip(lh, lu)])
    assert v[home_wins][0] == 2.5 and abs(np.linalg.norm(HOME - TOWERS[0]) - DISTANCES[0] - 2.18) < 0.005


@app.function
def test_range_and_bearing_are_the_model_and_the_sampler_of_the_lesson():
    assert np.allclose(expected_measurement(POSE, LANDMARK), [5.0, 0.4272952180016123])  # results.json, key ex2
    behind = (np.array([3.0, -np.pi + 0.01]), np.zeros(3), np.array([-3.0, 0.0]), 0.04, 0.01)  # the wrap trap of run.py
    assert abs(np.prod(range_bearing_factors(*behind)) - 7.918057725081855) < 1e-9
    z = sample_range_bearing(np.random.default_rng(102), POSE, LANDMARK, 0.25, 4.0, 200_000)  # case 3 of run.py
    log_p = np.log(np.prod(range_bearing_factors(z, POSE, LANDMARK, 0.25, 4.0), axis=0))
    assert abs(log_p.mean() + 2.6813752394726866) < 1e-9  # mean_log_p_samples of the lesson


@app.function
def test_the_model_loses_area_when_the_bearing_noise_is_large():
    e = -np.pi + 2.0 * np.pi * (np.arange(20000) + 0.5) / 20000  # midpoints of [-pi, pi)
    for (s_r, s_b), area in zip(CASES, (1.0, 0.9983196699165957, 0.8837699648537259)):  # integral_over_z of the lesson
        model, exact = (f(e, s_b**2).sum() * 2.0 * np.pi / 20000 for f in (normal_pdf, wrapped_normal_pdf))
        assert abs(model - area) < 1e-6 and abs(model_area(5.0, s_r, s_b) - area) < 1e-6 and abs(exact - 1.0) < 1e-9
    z = sample_range_bearing(np.random.default_rng(100), POSE, LANDMARK, 0.25, 4.0, 200_000)  # the bars of section 3 at 2 rad
    bars, edge = np.histogram((z[:, 1] - 0.4272952180016123 + np.pi) % (2.0 * np.pi) - np.pi, 90, (-np.pi, np.pi), density=True)
    assert np.abs(bars - wrapped_normal_pdf(edge[:-1] + np.pi / 90, 4.0)).max() < 0.01 and min(bars[0], bars[-1]) > 1.8 * normal_pdf(3.1, 4.0)


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex
    cn = {k: v[2] for k, v in course_numbers().items()}

    def number(latex, note, value, low, high):  # a formula with one number to drag; orange marks a noise value
        return mo.ui.anywidget(TangleLatex(latex=latex, notes={"s": note}, theme="light", parameters={
            "s": {"value": value, "min_value": low, "max_value": high, "step": 0.1, "digits": 1, "color": "#b45b1b"}}))

    def maps(names, fields, box, overlay, **variables):  # three maps side by side, each scaled to its own peak
        rasters = "".join(f'Plot.raster(v{k}, {{ width: nx, height: ny, x1, y1, x2, y2, fx: () => names[{k}], '
                          'imageRendering: "auto" }), ' for k in range(3))
        variables |= {f"v{k}": np.round(f[::-1] / f.max(), 3).ravel() for k, f in enumerate(fields)}
        variables |= dict(zip(("x1", "x2", "y2", "y1"), box), names=names, ny=fields[0].shape[0], nx=fields[0].shape[1])
        return ObservablePlot(f"""Plot.plot({{
            width, aspectRatio: 1, marginTop: 44, marginBottom: 48, style: {{ fontSize: "15px" }},
            x: {{ domain: [x1, x2], label: "x [m]" }}, y: {{ domain: [y2, y1], label: "y [m]" }},
            fx: {{ domain: names, label: null }}, color: {{ type: "linear", domain: [0, 1], range: ["#ffffff", "#a23b78"] }},
            marks: [{rasters}{overlay}] }})""", variables=variables, width=900)

    tower = number(r"p(z \mid m) = \mathcal N\big(d_0;\ \lVert m - x_0 \rVert,\ \note{s}{\tangle{s}}\big)"
                   r"\cdot\mathcal N\big(d_1;\ \lVert m - x_1 \rVert,\ 1.5\big)", "variance of tower 0", 1.0, 0.5, 4.0)
    bearing = number(r"p(z \mid x, l) = \mathcal N\big(z_r - \hat r;\ 0,\ 0.2^2\big)\cdot"
                     r"\mathcal N\big(\operatorname{wrap}(z_b - \hat b);\ 0,\ \note{s}{\tangle{s}}^2\big)", "bearing noise [rad]", 0.1, 0.1, 2.0)
    turns = number(r"\sum_k \mathcal N\big(e + 2\pi k;\ 0,\ \note{s}{\tangle{s}}^2\big)", "bearing noise [rad]", 0.1, 0.1, 2.0)
    mo.md(r"""
    # The measurement likelihood: a ring, a ray and their product
    A sensor gives a reading $z$. A sensor model answers one question: how likely is this reading if the robot stands here?
    For a fixed reading, this number is a score for each place $m$ on the map: the likelihood $p(z \mid m)$.
    A distance to a known tower gives a ring of likely places. A bearing to a known landmark gives a ray if the heading is known.
    The likelihoods of independent readings multiply, so two readings give the product of their shapes.
    The scenes, the functions and the numbers come from [`sheet05_sensor_models`](../../mobile_robotics/sheet05_sensor_models/README.md),
    a lesson on the Freiburg course "Introduction to Mobile Robotics".
    """)
    return ObservablePlot, bearing, cn, maps, mo, tower, turns


@app.cell(hide_code=True)
def _(cn, maps, mo, tower):
    _var = np.array([tower.values["s"], VARIANCES[1]])
    _m = np.stack(np.meshgrid(-1.9 + 0.2 * np.arange(100), -1.9 + 0.2 * np.arange(80)), axis=-1)  # the centers of the map cells
    _fields = [likelihood(_m, TOWERS[[i]], DISTANCES[[i]], _var[[i]]) for i in (0, 1)] + [likelihood(_m, var=_var)]
    _at = lambda v: [likelihood(m, var=np.array([v, VARIANCES[1]])) for m in (HOME, UNIVERSITY)]
    _lh, _lu = _at(_var[0])
    _flip = next(v for v in np.round(np.arange(0.5, 4.05, 0.1), 1) if posterior(_at(v), PRIOR)[0] > 0.5)
    _miss = np.linalg.norm(HOME - TOWERS[0])  # the distance that tower 0 expects at home
    _plot = maps(["tower 0", "tower 1", "both"], _fields, (-2.0, 18.0, -2.0, 14.0), """
        Plot.line(circles, { x: "0", y: "1", z: "2", fx: () => names[2], stroke: "#147a68", strokeWidth: 2.5, strokeDasharray: "7,6" }),
        Plot.dot(towers, { x: "0", y: "1", symbol: "triangle", fill: "#222222", r: 8 }),
        Plot.dot(places, { x: "0", y: "1", fill: "#246bce", stroke: "white", strokeWidth: 2, r: 7 }),
        Plot.text(places, { x: "0", y: "1", text: "2", dy: -18, fontSize: 16, fontWeight: 700, fill: "#246bce", stroke: "white", strokeWidth: 4 }),
        """, towers=TOWERS, places=[[*UNIVERSITY, "university"], [*HOME, "home"]],
        circles=[[x + d * np.cos(a), y + d * np.sin(a), i] for i, ((x, y), d) in enumerate(zip(TOWERS, DISTANCES))
                 for a in np.linspace(0.0, 2.0 * np.pi, 73)])
    mo.vstack([mo.md(rf"""
    ## 1. Two distances: does a noisy tower change the answer?
    Two cell towers stand at $x_0 = (12, 4)$ and $x_1 = (5, 7)$. Each one measures the distance to a phone.
    The readings are $d_0 = 3.9$ m and $d_1 = 4.5$ m (sheet 05, Ex 1). The noise is Gaussian, with the variances 1 and 1.5.
    A place $m$ expects the distance $\lVert m - x_i \rVert$ to tower $i$.
    The normal density of $d_i$ around that distance says how well the place fits.
    The towers measure independently, so the two densities multiply (lecture deck 07, pages 5 and 6).
    Is the phone at the university $(10, 8)$ or at home $(6, 3)$? In the lesson the university fits {cn["ratio"]} times better.

    Predict: the variance of tower 0 grows from 1 to 4. Does the university stay the more likely place? Then drag the number.
    """), tower, _plot, mo.md(rf"""
    Pink: the density, each map on its own scale. Triangles: the towers. Dashed: the circles of radius $d_i$.

    $p(z \mid \text{{university}})$ = **{_lu:.4f}** and $p(z \mid \text{{home}})$ = **{_lh:.4f}**: the university fits **{_lu / _lh:.2f}** times better.
    With the prior of the sheet, 0.7 for home, the university has the posterior **{posterior([_lh, _lu], PRIOR)[1]:.3f}**.
    """), mo.accordion({"The answer": mo.md(rf"""
    By the likelihood, yes. At the variance 4 the university still fits {np.divide(*_at(4.0)[::-1]):.2f} times better.
    Tower 0 expects {_miss:.2f} m at home and reads {DISTANCES[0]} m. At the variance 1 this error is {_miss - DISTANCES[0]:.2f} standard deviations.
    A wider ring forgives the error, so the lead shrinks. Bayes rule weighs each likelihood with its prior.
    In the lesson the university has the posterior {cn["posterior"]}. From the variance {_flip} on, home has the larger posterior.

    The product is largest where the two circles cross. It is a score for each place, not a density over the places.
    Its integral over this map is {_fields[2].sum() * 0.2**2:.2f} now. The lesson measured {cn["over_places"]} at the values of the sheet.
    For a fixed place, the integral over the readings $z$ is {cn["over_readings"]}: there it is a density.
    """)})])
    return


@app.cell(hide_code=True)
def _(bearing, cn, maps, mo):
    _var_r, _var_b = CASES[0][0] ** 2, bearing.values["s"] ** 2
    _z = expected_measurement(POSE, LANDMARK)  # the reading of a perfect sensor at the pose of the lesson
    _step = 0.125 * (np.arange(104) + 0.5)  # the maps: each position (x, y), with the heading of the lesson
    _x = np.stack(np.meshgrid(-2.5 + _step, -0.5 + _step, POSE[2:]), axis=-1)[:, :, 0]
    _ring, _ray = range_bearing_factors(_z, _x, LANDMARK, _var_r, _var_b)
    _far = np.append(2.0 * LANDMARK - POSE[:2], POSE[2])  # the opposite side of the ring
    _p = lambda x, var_b: np.prod(range_bearing_factors(_z, x, LANDMARK, _var_r, var_b))
    _plot = maps(["range", "bearing", "both"], [_ring, _ray, _ring * _ray], (-2.5, 10.5, -0.5, 12.5), """
        Plot.dot([landmark], { x: "0", y: "1", symbol: "plus", stroke: "#222222", strokeWidth: 3.5, r: 9 }),
        Plot.dot([robot], { x: "0", y: "1", stroke: "#246bce", strokeWidth: 2.5, r: 15 }),
        Plot.vector([robot], { x: "0", y: "1", rotate: "2", length: 52, anchor: "start", stroke: "#246bce", strokeWidth: 2.5 }),
        """, landmark=LANDMARK, robot=[POSE[0], POSE[1], 90.0 - np.degrees(POSE[2])])
    mo.vstack([mo.md(rf"""
    ## 2. Range and bearing to one landmark: which way does the spot grow?
    A robot sensor reads the range $z_r$ and the bearing $z_b$ to a landmark $l$ (sheet 05, Ex 2). The place of $l$ is known.
    The bearing is the angle from the heading of the robot to the direction of the landmark.
    A perfect sensor at the pose $(x, y, \theta)$ reads (lecture deck 07, page 34):

    $$\hat r = \sqrt{{(l_x - x)^2 + (l_y - y)^2}}, \qquad \hat b = \operatorname{{atan2}}(l_y - y,\ l_x - x) - \theta$$

    Both errors are Gaussian and independent, so the density is again a product of two normal densities.
    The landmark of the lesson stands at $(4, 6)$. The reading is {_z[0]:.0f} m and {_z[1]:.3f} rad.
    A perfect sensor reads this at the pose $(1, 2, 0.5)$. The maps keep the heading 0.5 rad and score each position.

    Predict: the bearing noise grows from 0.1 rad to 1 rad. Does the spot grow towards the landmark or along the ring?
    """), bearing, _plot, mo.md(rf"""
    Pink: the density, each map on its own scale. Cross: the landmark. Circle and arrow: the robot and its heading.

    At the robot the density is **{_p(POSE, _var_b):.2f}**. On the opposite side of the ring it is **{100 * _p(_far, _var_b) / _p(POSE, _var_b):.1f} %** of that.
    """), mo.accordion({"The answer": mo.md(rf"""
    Along the ring. The range gives a ring around the landmark. The range noise of {CASES[0][0]} m sets its width.
    The bearing gives a ray that starts at the landmark. A larger bearing noise opens the ray to a wedge.
    Along each ray from the landmark the bearing density stays the same. So it cannot widen the ring.
    At 2 rad the opposite side of the ring still has {100 * _p(_far, 4.0) / _p(POSE, 4.0):.0f} % of the peak: the bearing says little.

    `wrap` brings the bearing error into $[-\pi, \pi)$, the shorter way around the circle. The lesson tested a landmark
    behind the robot with the reading $-\pi + 0.01$ rad. The density is {cn["trap_wrap"]} with the wrap and {cn["trap_raw"]} without it.
    """)})])
    return


@app.cell(hide_code=True)
def _(ObservablePlot, cn, mo, turns):
    _s_r, _s_b, _n = CASES[2][0], turns.values["s"], 200_000
    _r_hat, _b_hat = expected_measurement(POSE, LANDMARK)
    _z = sample_range_bearing(np.random.default_rng(100), POSE, LANDMARK, _s_r**2, _s_b**2, _n)  # the first seed of run.py
    _count, _edge = np.histogram((_z[:, 1] - _b_hat + np.pi) % (2.0 * np.pi) - np.pi, bins=90, range=(-np.pi, np.pi), density=True)
    _e = np.linspace(-np.pi, np.pi, 181)
    _exact = wrapped_normal_pdf(_e, _s_b**2)
    _plot = ObservablePlot("""Plot.plot({
        width, height, marginLeft: 60, marginBottom: 48, marginTop: 24, style: { fontSize: "15px" },
        x: { label: "bearing error e [rad]" }, y: { label: "density", grid: true, ticks: 5 },
        marks: [
            Plot.rectY(bars, { x1: "0", x2: "1", y: "2", fill: "#147a68", fillOpacity: 0.45 }),
            Plot.line(model, { x: "0", y: "1", stroke: "#a23b78", strokeWidth: 5 }),
            Plot.line(exact, { x: "0", y: "1", stroke: "#333333", strokeWidth: 2.5, strokeDasharray: "8,7" }),
        ] })""", variables={"bars": np.column_stack([_edge[:-1], _edge[1:], _count]), "exact": np.column_stack([_e, _exact]),
                            "model": np.column_stack([_e, normal_pdf(_e, _s_b**2)])}, width=720, height=340)
    mo.vstack([mo.md(rf"""
    ## 3. Is the model still a density when the bearing noise is large?
    For a fixed pose, $p(z \mid x, l)$ must be a density over the readings: its integral over $z$ must be 1.
    A bearing lives on a circle. The sensor adds Gaussian noise and wraps the result into $[-\pi, \pi)$.
    So the exact density of the bearing error $e$ sums all turns $k$. It is the wrapped normal (README of the lesson, Ex 2).
    The formula below is this sum. The model of section 2 keeps the term $k = 0$ only.

    Predict: at 2 rad, is the area under the model still 1?
    """), turns, _plot, mo.md(rf"""
    Green: the bearing errors of {_n:,} readings that the lesson's generator draws. Pink: the model. Dashed: the wrapped normal.

    Area under the model: **{model_area(_r_hat, _s_r, _s_b):.3f}**. Area under the wrapped normal: **{_exact[:-1].sum() * np.pi / 90:.3f}**.
    """), mo.accordion({"The answer": mo.md(rf"""
    No. At 2 rad the area is {model_area(_r_hat, _s_r, 2.0):.3f}. The lesson measured {cn["area_large"]} with a numerical integral.
    The normal density puts mass beyond $\pm\pi$. The sensor folds this mass back into $[-\pi, \pi)$.
    So the bars lie above the pink line at both ends. They follow the wrapped normal.
    For a bearing noise far below $\pi$ only the nearest turn counts, and the model is right.
    """)})])
    return


if __name__ == "__main__":
    app.run()
