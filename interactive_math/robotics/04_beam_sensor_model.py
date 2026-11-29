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
def beam_defaults():
    """Start values of sections 1 and 2: the defaults of BeamModel in fundamentals/mcl/sensor_models.py.

    r_max: maximum range (m). z_exp: range to the mapped wall (m). sigma_hit: noise of a hit (m).
    lam: rate of the short part (1/m). z_short, z_max, z_rand: weights of three causes; z_hit takes the rest.
    """
    return {"r_max": 8.0, "z_exp": 5.0, "sigma_hit": 0.2, "lam": 0.5, "z_short": 0.10, "z_max": 0.05, "z_rand": 0.05}


@app.function
def mixture_weights(z_short, z_max, z_rand):
    """The four weights (z_hit, z_short, z_max, z_rand). z_hit takes the rest, so the four sum to 1."""
    return (1.0 - z_short - z_max - z_rand, z_short, z_max, z_rand)


@app.function
def normal_cdf(t):
    """Phi(t), the standard normal CDF, for one number."""
    return 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))


@app.function
def eta_hit(z_exp, sigma, r_max):
    """eta of p_hit: one over P(0 <= z <= r_max) for z ~ N(z_exp, sigma^2) (Thrun, Burgard, Fox 2005, sec. 6.3.1)."""
    return 1.0 / (normal_cdf((r_max - z_exp) / sigma) - normal_cdf(-z_exp / sigma))


@app.function
def eta_short(lam, z_exp):
    """eta of p_short: one over 1 - e^{-lam z_exp}, the area of lam e^{-lam z} on [0, z_exp)."""
    return -1.0 / math.expm1(-lam * z_exp)


@app.function
def beam_parts(z, z_exp, sigma, lam, r_max):
    """The densities p_hit, p_short, p_rand at the readings z, shape (3, n) (Thrun, Burgard, Fox 2005, sec. 6.3.1).

    All three are 0 outside [0, r_max). p_max is a point mass at z = r_max, so it has no density here.
    """
    z = np.atleast_1d(np.asarray(z, dtype=float))
    inside = (z >= 0.0) & (z < r_max)
    hit = eta_hit(z_exp, sigma, r_max) * np.exp(-0.5 * ((z - z_exp) / sigma) ** 2) / (math.sqrt(2.0 * math.pi) * sigma)
    short = eta_short(lam, z_exp) * lam * np.exp(-lam * z)
    return np.stack([np.where(inside, hit, 0.0), np.where(inside & (z < z_exp), short, 0.0),
                     np.where(inside, 1.0 / r_max, 0.0)])


@app.function
def log_beam_parts(z, w, z_exp, sigma, lam, r_max):
    """ln(z_i p_i(z)) of hit, short and rand for readings 0 <= z < r_max, shape (3, n). -inf where a part is 0.

    w = (z_hit, z_short, z_max, z_rand). The log form stays exact deep in the Gaussian tail, where p_hit underflows.
    """
    z = np.atleast_1d(np.asarray(z, dtype=float))
    with np.errstate(divide="ignore"):
        lw = np.log(np.asarray(w, dtype=float))
    hit = lw[0] + math.log(eta_hit(z_exp, sigma, r_max) / (math.sqrt(2.0 * math.pi) * sigma)) \
        - 0.5 * ((z - z_exp) / sigma) ** 2
    short = np.where(z < z_exp, lw[1] + math.log(eta_short(lam, z_exp) * lam) - lam * z, -np.inf)
    rand = np.full(z.shape, lw[3] - math.log(r_max))
    return np.stack([hit, short, rand])


@app.function
def log_beam_density(z, w, z_exp, sigma, lam, r_max):
    """ln p(z) of the beam mixture for readings 0 <= z < r_max: the log-sum-exp of the three weighted parts."""
    parts = log_beam_parts(z, w, z_exp, sigma, lam, r_max)
    top = parts.max(axis=0)
    top = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        return top + np.log(np.exp(parts - top).sum(axis=0))


@app.function
def causes(z, w, z_exp, sigma, lam, r_max):
    """Bayes rule over the causes: P(hit | z), P(short | z), P(rand | z) = z_i p_i(z) / p(z), shape (3, n).

    These shares are the E-step of the EM fit in Thrun, Burgard, Fox (2005), Table 6.2. Each column sums to 1.
    """
    return np.exp(log_beam_parts(z, w, z_exp, sigma, lam, r_max) - log_beam_density(z, w, z_exp, sigma, lam, r_max))


@app.function
def p_short(z, lam, z_exp):
    """p_short(z) = eta lam e^{-lam z} for 0 <= z < z_exp, else 0 (Thrun, Burgard, Fox 2005, sec. 6.3.1)."""
    z = np.asarray(z, dtype=float)
    return np.where((z >= 0.0) & (z < z_exp), eta_short(lam, z_exp) * lam * np.exp(-lam * z), 0.0)


@app.function
def short_mean(lam, z_exp):
    """Mean of p_short: 1/lam - z_exp e^{-lam z_exp} / (1 - e^{-lam z_exp}). Integrate z p_short(z) by parts."""
    return 1.0 / lam + z_exp * math.exp(-lam * z_exp) / math.expm1(-lam * z_exp)


@app.function
def people_in_the_way(lam, z_exp, n_beams, seed, cap=60):
    """Monte Carlo of the story behind p_short. Returns (readings of the beams that a person cut, share of cut beams).

    On each beam the number of people before the wall is Poisson(lam z_exp). Each person stands uniformly on
    [0, z_exp). The beam stops at the nearest person. The simulation never uses the formula of p_short.
    The random numbers do not depend on lam and z_exp, so a drag moves the histogram smoothly.
    """
    rng = np.random.default_rng(seed)
    u, spots = rng.random(n_beams), rng.random((n_beams, cap))
    mu = lam * z_exp
    log_pmf = np.array([-mu + k * math.log(mu) - math.lgamma(k + 1.0) for k in range(cap + 1)])
    count = np.minimum(np.searchsorted(np.cumsum(np.exp(log_pmf)), u, side="right"), cap)
    nearest = np.where(np.arange(cap) < count[:, None], z_exp * spots, np.inf).min(axis=1)
    cut = count > 0
    return nearest[cut], float(cut.mean())


@app.function
def room():
    """Map of section 3 (ours): the walls of a 6 m x 4 m room, a box and a wall stub. Rows (x1, y1, x2, y2) in m."""
    return np.array([
        [0.0, 0.0, 6.0, 0.0], [6.0, 0.0, 6.0, 4.0], [6.0, 4.0, 0.0, 4.0], [0.0, 4.0, 0.0, 0.0],
        [3.8, 1.4, 4.6, 1.4], [4.6, 1.4, 4.6, 2.2], [4.6, 2.2, 3.8, 2.2], [3.8, 2.2, 3.8, 1.4],
        [1.5, 4.0, 1.5, 3.0],
    ])


@app.function
def nearest_wall(px, py, walls):
    """Distance d from each point (px, py) to the nearest wall segment, and the nearest point itself. Exact geometry."""
    p = np.stack(np.broadcast_arrays(np.asarray(px, dtype=float), np.asarray(py, dtype=float)), axis=-1)[..., None, :]
    a, ab = walls[:, :2], walls[:, 2:] - walls[:, :2]
    t = np.clip(((p - a) * ab).sum(axis=-1) / (ab * ab).sum(axis=-1), 0.0, 1.0)
    q = a + t[..., None] * ab
    dist = np.hypot(p[..., 0] - q[..., 0], p[..., 1] - q[..., 1])
    i = dist.argmin(axis=-1)[..., None]
    return np.take_along_axis(dist, i, axis=-1)[..., 0], np.take_along_axis(q, i[..., None], axis=-2)[..., 0, :]


@app.function
def cast_rays(x, y, angles, walls, r_max):
    """Range from (x, y) along each angle to the first wall that the ray meets (ray casting), or r_max."""
    u = np.stack([np.cos(angles), np.sin(angles)], axis=-1)[:, None, :]  # (K, 1, 2)
    a, v = walls[:, :2], walls[:, 2:] - walls[:, :2]  # (S, 2)
    w = a - np.array([x, y], dtype=float)

    def cross(p, q):
        return p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]

    den = cross(u, v)  # (K, S)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(w, v) / den  # distance along the ray
        s = cross(w, u) / den  # place on the wall: 0 at its start, 1 at its end
    hit = (np.abs(den) > 1e-12) & (t > 1e-9) & (s >= 0.0) & (s <= 1.0)
    return np.minimum(np.where(hit, t, np.inf).min(axis=1), r_max)


@app.function
def scan_setup():
    """True pose (x, y, theta), beam angles and the noisy readings of section 3 (ours, seeded)."""
    truth = np.array([2.4, 1.6, 0.3])
    angles = np.linspace(-math.pi, math.pi, 36, endpoint=False)
    clean = cast_rays(truth[0], truth[1], truth[2] + angles, room(), 8.0)
    z = clean + np.random.default_rng(7).normal(0.0, 0.03, clean.size)
    return {"truth": truth, "angles": angles, "z": z, "noise": 0.03, "r_max": 8.0, "start": (2.6, 1.5, 0.36)}


@app.function
def end_points(pose, z, angles):
    """End points (x, y) of the beams with readings z if the robot stood at pose = (x, y, theta)."""
    x, y, th = pose
    return x + z * np.cos(th + angles), y + z * np.sin(th + angles)


@app.function
def lf_log_weight(poses, z, angles, walls, sigma, r_max=8.0):
    """ln w = -sum_k d_k^2 / (2 sigma^2) for each pose row (x, y, theta): the log of prod_k exp(-d_k^2 / 2 sigma^2).

    d_k is the distance from the end point of beam k to the nearest wall. A max-range reading has no end point,
    so it is skipped, as in Thrun, Burgard, Fox (2005), Table 6.3.
    """
    p = np.atleast_2d(np.asarray(poses, dtype=float))
    keep = z < r_max
    heading = p[:, 2:3] + angles[keep][None, :]
    d, _ = nearest_wall(p[:, :1] + z[keep] * np.cos(heading), p[:, 1:2] + z[keep] * np.sin(heading), walls)
    return -(d ** 2).sum(axis=1) / (2.0 * sigma ** 2)


@app.function
def half_width(xs, log_w):
    """Half width at half weight of the peak of w = exp(log_w - max) around its best x, by linear interpolation."""
    w = np.exp(log_w - log_w.max())
    best = int(w.argmax())

    def edge(step):
        j = best
        while 0 <= j + step < len(w) and w[j + step] >= 0.5:
            j += step
        if not 0 <= j + step < len(w):
            return float(xs[j])
        f = (w[j] - 0.5) / (w[j] - w[j + step])
        return float(xs[j] + f * (xs[j + step] - xs[j]))

    return 0.5 * (edge(1) - edge(-1))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Name the four causes of a range reading in the beam model, and the density of each.",
         "hit: Gaussian around z_exp. short: exponential before z_exp. max: point mass at r_max. "
         "rand: uniform on [0, r_max)."),
        ("Why is p_short exponential, and what does eta do?",
         "People stand at random along the beam, lambda per meter. Nobody in the first z meters has the chance "
         "e^(-lambda z). The factor eta = 1/(1 - e^(-lambda z_exp)) gives the part before the wall the area 1."),
        ("Why must z_rand stay above 0 in a particle filter?",
         "It puts the floor z_rand/r_max under p(z). Without it, one surprising reading can push the weight "
         "of the right particle to almost 0."),
        ("What does the likelihood field look at, and what does it ignore?",
         "Only the end point of each beam and its distance d to the nearest obstacle. "
         "It ignores the path of the beam, so it sees through walls."),
        ("You halve sigma in the likelihood field. What happens to ln w of a particle?",
         "ln w = -sum d_k^2 / (2 sigma^2) becomes 4 times as large in size. The weights get much sharper."),
        ("Thrun's book writes z_max twice. What are the two meanings?",
         "The weight of the max-range part, and the maximum range of the sensor."),
    ]


@app.function
def test_each_part_integrates_to_one():
    # Midpoint rule with 800,000 cells of 1e-5 m. The jump of p_short at z_exp falls on a cell border.
    r_max, h = 8.0, 1e-5
    z = (np.arange(800_000) + 0.5) * h
    for z_exp, sigma, lam in [(0.3, 0.2, 0.5), (5.0, 0.2, 0.5), (7.9, 0.5, 2.0)]:
        areas = beam_parts(z, z_exp, sigma, lam, r_max).sum(axis=1) * h
        assert np.allclose(areas, 1.0, atol=1e-6), areas


@app.function
def test_the_mixture_with_its_point_mass_sums_to_one():
    # The continuous part of p(z) has the area 1 - z_max; the point mass at r_max carries z_max.
    r_max, h = 8.0, 1e-5
    z = (np.arange(800_000) + 0.5) * h
    w = mixture_weights(0.12, 0.07, 0.04)
    density = np.exp(log_beam_density(z, w, 4.0, 0.3, 0.8, r_max))
    assert abs(density.sum() * h + w[2] - 1.0) < 1e-6
    # The log-sum-exp equals the direct weighted sum of the three densities.
    direct = np.asarray(w)[[0, 1, 3]] @ beam_parts(z, 4.0, 0.3, 0.8, r_max)
    assert np.allclose(density, direct, rtol=1e-12, atol=0.0)


@app.function
def test_eta_short_and_the_mean_match_grid_integrals():
    for lam, z_exp in [(0.05, 0.5), (0.5, 5.0), (2.0, 7.5)]:
        h = z_exp / 400_000
        z = (np.arange(400_000) + 0.5) * h
        assert abs(eta_short(lam, z_exp) * (lam * np.exp(-lam * z)).sum() * h - 1.0) < 1e-9
        assert abs((z * p_short(z, lam, z_exp)).sum() * h - short_mean(lam, z_exp)) < 1e-8


@app.function
def test_random_people_give_p_short():
    # People stand at random (Poisson count, uniform spots). The simulation never uses the formula of p_short.
    # Share of cut beams: standard error 0.0015, tolerance 0.01 (about 7 standard errors).
    # Stop points: by the DKW inequality, P(sup |F_n - F| > 0.015) <= 2 exp(-2 n 0.015^2) < 1e-6 for n > 33,000.
    lam, z_exp = 0.6, 4.0
    stops, share = people_in_the_way(lam, z_exp, 40_000, seed=11)
    assert abs(share - (1.0 - math.exp(-lam * z_exp))) < 0.01
    x = np.sort(stops)
    n = x.size
    assert n > 33_000
    cdf = eta_short(lam, z_exp) * -np.expm1(-lam * x)  # the closed-form CDF of p_short
    gap = max(np.max(np.arange(1, n + 1) / n - cdf), np.max(cdf - np.arange(n) / n))
    assert gap < 0.015


@app.function
def test_causes_match_counted_causes():
    # Draw 1,000,000 readings from the four causes. Count the causes in three windows around z0:
    # short and random at 2.0 m, all three at 4.5 m, random only at 6.5 m. Each window holds
    # more than 3,000 readings, so each share has a standard error below 0.0065. The tolerance 0.035
    # is more than 5 standard errors and fails a correct model with a probability below 1e-6.
    rng = np.random.default_rng(12)
    r_max, z_exp, sigma, lam = 8.0, 5.0, 0.2, 0.5
    w = mixture_weights(0.10, 0.05, 0.05)
    n = 1_000_000
    cause = rng.choice(4, size=n, p=np.asarray(w) / np.sum(w))
    z = np.full(n, r_max)  # cause 2: no echo, the scanner reports r_max
    hit = np.flatnonzero(cause == 0)
    draws = z_exp + sigma * rng.standard_normal(2 * hit.size)
    z[hit] = draws[(draws >= 0.0) & (draws < r_max)][: hit.size]  # the Gaussian cut to [0, r_max)
    short = np.flatnonzero(cause == 1)
    stops, _ = people_in_the_way(lam, z_exp, 2 * short.size, seed=13, cap=25)
    z[short] = stops[: short.size]
    rand = np.flatnonzero(cause == 3)
    z[rand] = rng.uniform(0.0, r_max, rand.size)
    # Narrow window where p_hit changes fast, wide windows where the parts are almost flat.
    for z0, half in [(2.0, 0.1), (4.5, 0.02), (6.5, 0.3)]:
        near = np.abs(z - z0) < half
        assert near.sum() > 3_000
        counted = np.array([np.mean(cause[near] == c) for c in (0, 1, 3)])
        assert np.allclose(counted, causes(z0, w, z_exp, sigma, lam, r_max)[:, 0], atol=0.035), (z0, counted)


@app.function
def test_nearest_wall_matches_dense_sampling():
    # 6,001 samples on each wall lie at most 1e-3 m apart, so the sampled distance is at most 5e-4 m too large.
    walls = room()
    t = np.linspace(0.0, 1.0, 6001)[:, None, None]
    samples = (walls[None, :, :2] + t * (walls[None, :, 2:] - walls[None, :, :2])).reshape(-1, 2)
    rng = np.random.default_rng(5)
    px, py = rng.uniform(-1.0, 7.0, 200), rng.uniform(-1.0, 5.0, 200)
    d, q = nearest_wall(px, py, walls)
    for i in range(200):
        brute = np.hypot(samples[:, 0] - px[i], samples[:, 1] - py[i]).min()
        assert d[i] - 1e-12 <= brute <= d[i] + 5e-4
    assert np.allclose(np.hypot(px - q[:, 0], py - q[:, 1]), d)


@app.function
def test_ray_casting_matches_sphere_tracing():
    # Sphere tracing steps forward by the distance to the nearest wall, so it can never jump over a wall.
    walls = room()
    rng = np.random.default_rng(6)
    checked = 0
    for _ in range(60):
        x, y, a = rng.uniform(0.1, 5.9), rng.uniform(0.1, 3.9), rng.uniform(-math.pi, math.pi)
        if nearest_wall(x, y, walls)[0] < 0.05:
            continue
        t = 0.0
        for _ in range(20_000):
            d = float(nearest_wall(x + t * math.cos(a), y + t * math.sin(a), walls)[0])
            if d < 1e-10:
                break
            t += d
        else:
            continue  # a grazing ray converges too slowly; skip it
        assert abs(cast_rays(x, y, np.array([a]), walls, 100.0)[0] - t) < 1e-6
        checked += 1
    assert checked >= 40


@app.function
def test_the_field_ranks_the_true_pose_first():
    s, walls = scan_setup(), room()
    # Without noise every end point of the true pose lies on a wall: ln w = 0, the largest value there is.
    clean = cast_rays(s["truth"][0], s["truth"][1], s["truth"][2] + s["angles"], walls, 8.0)
    assert lf_log_weight(s["truth"], clean, s["angles"], walls, 0.2)[0] > -1e-20
    # With the noisy scan, a brute-force search over 2,601 poses finds its best pose next to the truth.
    gx, gy, gt = np.meshgrid(np.linspace(2.0, 2.8, 17), np.linspace(1.2, 2.0, 17), np.linspace(0.1, 0.5, 9),
                             indexing="ij")
    poses = np.stack([gx.ravel(), gy.ravel(), gt.ravel()], axis=1)
    best = poses[lf_log_weight(poses, s["z"], s["angles"], walls, 0.2).argmax()]
    assert np.all(np.abs(best - s["truth"]) <= 0.05 + 1e-9)


@app.function
def test_half_width_of_a_gaussian():
    # exp(-(x - c)^2 / 2 s^2) falls to 1/2 at a distance s sqrt(2 ln 2) from c.
    xs = np.linspace(-3.0, 3.0, 6001)
    s = 0.37
    assert abs(half_width(xs, -0.5 * ((xs - 0.4) / s) ** 2) - s * math.sqrt(2.0 * math.log(2.0))) < 1e-4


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
    # The three continuous causes of a reading in the plots of section 1 (not roles, so not role colors).
    CAUSE_COLORS = {"hit": "#c98f00", "short": "#d1495b", "random": "#8a8a8a"}
    return CAUSE_COLORS, DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The beam sensor model and the likelihood field

    A robot with a laser scanner must find its pose in a known map.
    A particle filter keeps many guesses of the pose and scores each guess with a sensor model.
    The score answers one question: how likely is this scan from this pose?
    This notebook builds two sensor models and lets you move every number in them.

    | Where this idea lives in the repository | File |
    |---|---|
    | Sensor models lesson, Freiburg sheet 05 | [`mobile_robotics/sheet05_sensor_models/`](../../mobile_robotics/sheet05_sensor_models/README.md) |
    | Beam model, likelihood field and EM fit | [`fundamentals/mcl/sensor_models.py`](../../fundamentals/mcl/sensor_models.py) |
    | Both models inside MCL, stage 4 | [`fundamentals/mcl/README.md`](../../fundamentals/mcl/README.md) |

    Notation: $z$ is one range reading, $z_{exp}$ is the range that the map predicts, $r_{max}$ is the maximum range.
    Thrun's book writes $z_{max}$ for a weight and also for the maximum range. Here $z_{max}$ is only the weight.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _b = beam_defaults()
    mo.md(rf"""
    ## 1. The beam model: four causes of one reading

    A laser beam does not always return the range to the mapped wall. Four causes compete for each reading.
    The beam hits the wall at $z_{{exp}}$ with a small noise $\sigma_{{hit}}$. A person in the way cuts it short.
    A glass pane sends no echo back, so the scanner reports $r_{{max}}$. Crosstalk gives a random range.
    The beam model mixes one density per cause, with weights that sum to 1:
    $p(z) = z_{{hit}}\,p_{{hit}} + z_{{short}}\,p_{{short}} + z_{{max}}\,p_{{max}} + z_{{rand}}\,p_{{rand}}$.
    Thrun, Burgard and Fox (2005) derive it in section 6.3.1. The Freiburg deck `07-sensor-models` shows it on pages 9 to 11.

    Here $z_{{exp}} = {_b['z_exp']:.1f}$ m, $\sigma_{{hit}} = {_b['sigma_hit']:.2f}$ m, $\lambda = {_b['lam']:.2f}$ per m
    and $r_{{max}} = {_b['r_max']:.1f}$ m stay fixed.
    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, WEIGHT, mo):
    _b = beam_defaults()
    _share = {"min_value": 0.0, "max_value": 0.3, "step": 0.01, "digits": 2, "color": WEIGHT}
    mixture = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"p(\note{nz}{\tangle{z}}) &= z_{hit}\,p_{hit} + \note{ns}{\tangle{zs}}\,p_{short} \\"
                r"&\quad + \note{nm}{\tangle{zm}}\,p_{max} + \note{nr}{\tangle{zr}}\,p_{rand}"
                r"\end{aligned}"
            ),
            parameters={
                "z": {"value": 3.5, "min_value": 0.05, "max_value": 7.95, "step": 0.05, "digits": 2, "color": DATA},
                "zs": {"value": _b["z_short"], **_share},
                "zm": {"value": _b["z_max"], **_share},
                "zr": {"value": _b["z_rand"], **_share},
            },
            notes={
                "nz": "the range the laser read, in m",
                "ns": "share of beams cut short",
                "nm": "share of beams with no echo",
                "nr": "share of random readings",
            },
            theme="light",
        )
    )
    return (mixture,)


@app.cell(hide_code=True)
def _(CAUSE_COLORS, ObservablePlot, mixture, mo):
    _b = beam_defaults()
    _args = (_b["z_exp"], _b["sigma_hit"], _b["lam"], _b["r_max"])
    _v, _v0 = mixture.values, mixture.committed_values
    weights = mixture_weights(_v["zs"], _v["zm"], _v["zr"])
    _w0 = mixture_weights(_v0["zs"], _v0["zm"], _v0["zr"])
    _lo, _hi = -12.0, 1.5
    _zs = np.linspace(0.0, _b["r_max"], 641)[:-1]

    def _rows(ys, **extra):
        # Values below the bottom of the plot become gaps in the line.
        return [{"z": float(z), "y": float(y) if y >= _lo else None, **extra} for z, y in zip(_zs, ys)]

    _parts = []
    for _name, _ys in zip(CAUSE_COLORS, log_beam_parts(_zs, weights, *_args)):
        _parts += _rows(_ys, part=_name)
    log_p = float(log_beam_density(_v["z"], weights, *_args)[0])
    shares = causes(_v["z"], weights, *_args)[:, 0]
    _here = {"z": _v["z"], "y": max(log_p, _lo), "label": f"ln p = {log_p:.2f}"}
    density_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, rmax + 0.2], label: "reading z (m)" },
            y: { domain: [lo, hi], grid: true, label: "ln p(z)" },
            color: { legend: true, domain: Object.keys(colors), range: Object.values(colors) },
            marks: [
                Plot.ruleX([zexp], { stroke: "#246bce", strokeWidth: 1.5 }),
                Plot.ruleX([rmax], { stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.text([zexp], { x: d => d, y: hi, text: () => "z_exp", dy: 8, dx: 4, textAnchor: "start", fill: "#246bce" }),
                Plot.text([rmax], { x: d => d, y: hi, text: () => "r_max", dy: 8, dx: -4, textAnchor: "end", fill: "#6f5cbd" }),
                Plot.line(parts, { x: "z", y: "y", stroke: "part", strokeWidth: 1.5 }),
                Plot.line(before, { x: "z", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(total, { x: "z", y: "y", stroke: "#222222", strokeWidth: 2.5 }),
                Plot.ruleX([here], { x: "z", stroke: "#147a68", strokeWidth: 2 }),
                Plot.dot([here], { x: "z", y: "y", fill: "#147a68", r: 5 }),
                Plot.text([here], { x: "z", y: "y", text: "label", dx: -6, dy: -20, textAnchor: "end", fill: "#147a68",
                                    stroke: "white", strokeWidth: 4, fontSize: 12 }),
            ],
        })
        """,
        variables={
            "parts": _parts,
            "total": _rows(log_beam_density(_zs, weights, *_args)),
            "before": _rows(log_beam_density(_zs, _w0, *_args)),
            "here": _here,
            "colors": CAUSE_COLORS,
            "zexp": _b["z_exp"],
            "rmax": _b["r_max"],
            "lo": _lo,
            "hi": _hi,
        },
        width=540,
        height=300,
    )
    cause_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 60,
            marginRight: 56,
            x: { domain: [0, 100], grid: true, label: "share of this reading (%)" },
            y: { domain: Object.keys(colors), label: null },
            color: { domain: Object.keys(colors), range: Object.values(colors) },
            marks: [
                Plot.barX(rows, { y: "cause", x: "pct", fill: "cause" }),
                Plot.text(rows, { y: "cause", x: "pct", text: d => d.pct.toFixed(1) + " %", dx: 4, textAnchor: "start" }),
            ],
        })
        """,
        variables={"rows": [{"cause": c, "pct": float(100.0 * s)} for c, s in zip(CAUSE_COLORS, shares)],
                   "colors": CAUSE_COLORS},
        width=300,
        height=190,
    )
    mo.vstack(
        [
            mixture,
            mo.hstack([density_plot, cause_plot], justify="start", align="center", gap=1),
            mo.md(
                rf"""
                $z_{{hit}} = 1 - {_v['zs']:.2f} - {_v['zm']:.2f} - {_v['zr']:.2f} = {weights[0]:.2f}$.
                The reading $z = {_v['z']:.2f}$ m scores $\ln p(z) = {log_p:.2f}$.
                Black: $\ln p(z)$ of the mixture. Thin lines: $\ln(z_i\,p_i)$ of hit (gold), short (red) and random (gray).
                Blue line: $z_{{exp}}$. Purple line: $r_{{max}}$, where the point mass $z_{{max}}$ sits. Teal: your reading.
                The bars split your reading among the causes. The dashed gray line is $\ln p(z)$ before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return log_p, weights


@app.cell(hide_code=True)
def _(log_p, mixture, mo, weights):
    _b = beam_defaults()
    _z = mixture.values["z"]
    _pure = float(log_beam_density(_z, (1.0, 0.0, 0.0, 0.0), _b["z_exp"], _b["sigma_hit"], _b["lam"], _b["r_max"])[0])
    _floor = r"-\infty" if weights[3] == 0 else f"{math.log(weights[3] / _b['r_max']):.2f}"
    _gap = _z - _b["z_exp"]
    _where = "on the wall" if abs(_gap) < 1e-9 else f"{abs(_gap):.2f} m {'before' if _gap < 0 else 'behind'} the wall"
    mo.md(rf"""
    **Analogy.** A noise wakes you at night. The cat, the wind or a burglar could cause it.
    You weigh each story by how often it happens and by how well it fits the sound.

    **Do.** Predict first, then drag to check:

    1. Leave $z$ at 3.50, before the wall. Which cause explains it best? Check the bars.
    2. Drag $z$ to {_b['z_exp'] + 1.5:.2f}, behind the wall. Predict $\ln p(z)$. Then set $z_{{rand}}$ to 0.
    3. Drag $z$ onto the wall at {_b['z_exp']:.2f}. Which bar wins now, and why?

    **Observe.** Your reading lies {_where}. The mixture gives $\ln p(z) = {log_p:.2f}$.
    A pure Gaussian hit model gives $\ln p(z) = {_pure:.2f}$ for the same reading.
    The random part puts a floor under the mixture: $\ln p(z) \ge \ln(z_{{rand}} / r_{{max}}) = {_floor}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The short part: people in front of the wall

    People walk between the robot and the wall. Assume they stand at random, $\lambda$ people per meter on average.
    The beam stops at the first person. The chance that nobody stands in the first $z$ meters is $e^{-\lambda z}$.
    So the stop points follow the exponential density $\lambda e^{-\lambda z}$: near people block the beam more often.
    A person behind the wall cannot cut the beam. The factor $\eta$ gives the part before $z_{exp}$ the area 1:
    $p_{short}(z) = \eta\,\lambda e^{-\lambda z}$ for $0 \le z < z_{exp}$, with $\eta = 1 / (1 - e^{-\lambda z_{exp}})$.
    Thrun, Burgard and Fox (2005) give this part in section 6.3.1. The deck `07-sensor-models` calls it "unexp" on page 9.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    _b = beam_defaults()
    short_part = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"p_{short}(z) &= \eta\,\note{nl}{\tangle{lam}}\,e^{-\tangle{lam}\,z}"
                r"\quad\text{for } 0 \le z < \note{ne}{\tangle{zexp}} \\"
                r"\eta &= 1 \big/ \big(1 - e^{-\tangle{lam} \cdot \tangle{zexp}}\big)"
                r"\end{aligned}"
            ),
            parameters={
                "lam": {"value": _b["lam"], "min_value": 0.05, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "zexp": {"value": _b["z_exp"], "min_value": 0.5, "max_value": 7.5, "step": 0.1, "digits": 1, "color": STATE},
            },
            notes={"nl": "people per meter of beam", "ne": "range to the wall, in m"},
            theme="light",
        )
    )
    return (short_part,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, short_part):
    _v, _v0 = short_part.values, short_part.committed_values
    _lam, _ze = _v["lam"], _v["zexp"]
    _r_max = beam_defaults()["r_max"]
    # 10,000 beams: the share of cut beams has a standard error of about 0.3 %.
    # Seed 3 gave a draw 3 standard errors off at the start values; seed 1 gives a typical draw.
    n_beams = 10_000
    stops, cut_share = people_in_the_way(_lam, _ze, n_beams, seed=1)
    _edges = np.linspace(0.0, _ze, 26)
    _counts, _ = np.histogram(stops, bins=_edges)
    _width = _edges[1] - _edges[0]
    _bars = [{"x1": float(a), "x2": float(b), "y": float(c / (stops.size * _width))}
             for a, b, c in zip(_edges[:-1], _edges[1:], _counts)]
    _zs = np.linspace(0.0, _r_max, 801)
    short_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, rmax], label: "reading z (m)" },
            y: { grid: true, label: "density (1/m)" },
            marks: [
                Plot.rectY(bars, { x1: "x1", x2: "x2", y: "y", fill: "#147a68", fillOpacity: 0.35 }),
                Plot.ruleX([zexp], { stroke: "#246bce", strokeWidth: 2 }),
                Plot.line(before, { x: "z", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "z", y: "p", stroke: "#222222", strokeWidth: 2 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={
            "bars": _bars,
            "curve": [{"z": float(z), "p": float(p)} for z, p in zip(_zs, p_short(_zs, _lam, _ze))],
            "before": [{"z": float(z), "p": float(p)} for z, p in zip(_zs, p_short(_zs, _v0["lam"], _v0["zexp"]))],
            "zexp": _ze,
            "rmax": _r_max,
        },
        width=720,
        height=280,
    )
    mo.vstack(
        [
            short_part,
            short_plot,
            mo.md(
                rf"""
                Teal bars: where the nearest person stopped the beam, for the {stops.size:,} cut beams among {n_beams:,} simulated beams.
                Black: $\eta\,\lambda e^{{-\lambda z}}$ with $\eta = {eta_short(_lam, _ze):.3f}$.
                Blue line: the wall at $z_{{exp}} = {_ze:.1f}$ m. The dashed gray line is $p_{{short}}$ before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return cut_share, n_beams, stops


@app.cell(hide_code=True)
def _(cut_share, mo, short_part, stops):
    _lam, _ze = short_part.values["lam"], short_part.values["zexp"]
    _area = -math.expm1(-_lam * _ze)
    mo.md(rf"""
    **Analogy.** Roll a ball down a path through a forest. It stops at the first tree in its way.
    In a dense forest it seldom rolls far.

    **Do.** Predict first, then drag to check:

    1. Double $\lambda$. Do the short readings move closer to the robot or farther away?
    2. Drag $z_{{exp}}$ down to 1.0. Does $\eta$ grow or shrink?
    3. Make $\lambda$ tiny. What shape does $p_{{short}}$ take before the wall?

    **Observe.** People cut {100 * cut_share:.1f} % of the simulated beams.
    The formula $1 - e^{{-\lambda z_{{exp}}}}$ predicts {100 * _area:.1f} %.
    Without $\eta$ the part before the wall has the area {_area:.3f}. The factor $\eta = {1 / _area:.3f}$ lifts it to 1.
    The mean short reading is {short_mean(_lam, _ze):.2f} m by the formula and {stops.mean():.2f} m in the simulation.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The likelihood field: look only at the end point

    The beam model casts one ray per beam and per particle. That costs time, and the score jumps at edges.
    The likelihood field skips the ray. It places the end point of each beam in the map.
    Then it reads $d$, the distance from the end point to the nearest obstacle.
    A small $d$ means the beam ended near a wall, as the map predicts: $p(z \mid x, m) \propto \exp(-d^2 / 2\sigma^2)$.
    The model treats the beams as independent. So the weight $w$ of a particle multiplies over the beams:
    $\ln w = -\sum_k d_k^2 / 2\sigma^2$.
    Thrun, Burgard and Fox (2005) give the field in section 6.4 and Table 6.3. The deck `07-sensor-models` covers it on pages 24 to 30.

    The pose of the particle is $x = (x, y, \theta)$: position in m and heading in rad.
    """)
    return


@app.cell(hide_code=True)
def _():
    scan = scan_setup()
    walls = room()
    # Distance from the center of each 0.1 m cell to the nearest wall: the table that a real robot stores once.
    # Rows run from the top edge (y = 5 m) down, the order of the pixels of an image.
    _xc, _yc = np.meshgrid(np.arange(-0.95, 7.0, 0.1), np.arange(4.95, -1.0, -0.1))
    field = {"nx": _xc.shape[1], "ny": _xc.shape[0], "d": nearest_wall(_xc, _yc, walls)[0].ravel()}
    return field, scan, walls


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo, scan):
    _px, _py, _th = scan["start"]
    _pose = {"min_value": 0.2, "step": 0.02, "digits": 2, "color": STATE}
    particle = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x &= (\note{nx}{\tangle{px}},\ \note{ny}{\tangle{py}},\ \note{nt}{\tangle{th}}) \\"
                r"p(z_k \mid x, m) &\propto \exp\!\big(-d_k^2 \,/\, 2 \cdot \note{ns}{\tangle{sg}}^2\big)"
                r"\end{aligned}"
            ),
            parameters={
                "px": {"value": _px, "max_value": 5.8, **_pose},
                "py": {"value": _py, "max_value": 3.8, **_pose},
                "th": {"value": _th, "min_value": -3.14, "max_value": 3.14, "step": 0.02, "digits": 2, "color": STATE},
                "sg": {"value": 0.2, "min_value": 0.02, "max_value": 1.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "nx": "particle: guessed x, in m",
                "ny": "guessed y, in m",
                "nt": "guessed heading, in rad",
                "ns": "allowed miss, in m",
            },
            theme="light",
        )
    )
    return (particle,)


@app.cell(hide_code=True)
def _(ObservablePlot, field, mo, particle, scan, walls):
    _v, _v0 = particle.values, particle.committed_values
    _pose = np.array([_v["px"], _v["py"], _v["th"]])
    _sg = _v["sg"]
    _ex, _ey = end_points(_pose, scan["z"], scan["angles"])
    _d, _q = nearest_wall(_ex, _ey, walls)
    miss_sq = float((_d ** 2).sum())
    lw_particle = float(lf_log_weight(_pose, scan["z"], scan["angles"], walls, _sg)[0])
    lw_truth = float(lf_log_weight(scan["truth"], scan["z"], scan["angles"], walls, _sg)[0])
    _xs = np.round(np.arange(0.2, 5.8001, 0.02), 4)

    def _line(v):
        return np.stack([_xs, np.full_like(_xs, v["py"]), np.full_like(_xs, v["th"])], axis=1)

    _lw = lf_log_weight(_line(_v), scan["z"], scan["angles"], walls, _sg)
    _lw0 = lf_log_weight(_line(_v0), scan["z"], scan["angles"], walls, _v0["sg"])
    peak_half_width = half_width(_xs, _lw)
    _top = float(max(_lw.max(), lw_particle))

    def _arrow(p):
        return {"x": float(p[0]), "y": float(p[1]), "rot": 90.0 - math.degrees(float(p[2]))}

    map_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 40, marginRight: 20, marginTop: 20, marginBottom: 30,
            x: { domain: [-1, 7], label: "x (m)" },
            y: { domain: [-1, 5], label: "y (m)" },
            color: { type: "linear", domain: [0, 1], range: ["#ffffff", "#a23b78"] },
            marks: [
                Plot.raster(v, { width: nx, height: ny, x1: -1, y1: 5, x2: 7, y2: -1, imageRendering: "auto" }),
                Plot.link(walls, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#222222", strokeWidth: 3 }),
                Plot.link(misses, { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#b45b1b", strokeWidth: 2.2, clip: true }),
                Plot.dot(ends, { x: "x", y: "y", fill: "#147a68", r: 3, clip: true }),
                Plot.vector([truth], { x: "x", y: "y", rotate: "rot", length: 26, anchor: "start", stroke: "#444444", strokeWidth: 2.5 }),
                Plot.dot([truth], { x: "x", y: "y", fill: "#444444", r: 5 }),
                Plot.vector([guess], { x: "x", y: "y", rotate: "rot", length: 26, anchor: "start", stroke: "#246bce", strokeWidth: 2.5, clip: true }),
                Plot.dot([guess], { x: "x", y: "y", fill: "#246bce", r: 5, clip: true }),
            ],
        })
        """,
        variables={
            "nx": field["nx"],
            "ny": field["ny"],
            "v": [round(float(a), 3) for a in np.exp(-field["d"] ** 2 / (2.0 * _sg ** 2))],
            "walls": [{"x1": float(a), "y1": float(b), "x2": float(c), "y2": float(e)} for a, b, c, e in walls],
            "misses": [{"x1": float(a), "y1": float(b), "x2": float(c), "y2": float(e)}
                       for a, b, (c, e) in zip(_ex, _ey, _q)],
            "ends": [{"x": float(a), "y": float(b)} for a, b in zip(_ex, _ey)],
            "truth": _arrow(scan["truth"]),
            "guess": _arrow(_pose),
        },
        width=480,
        height=365,
    )
    slice_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            marginLeft: 50, marginTop: 20, marginBottom: 30,
            x: { domain: [0, 6], label: "particle x (m)" },
            y: { domain: [lo, hi], grid: true, label: "ln w of the particle" },
            marks: [
                Plot.ruleX([truthx], { stroke: "#444444", strokeWidth: 1.5 }),
                Plot.ruleX([here], { x: "x", stroke: "#246bce", strokeWidth: 2 }),
                Plot.line(before, { x: "x", y: "lw", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "x", y: "lw", stroke: "#a23b78", strokeWidth: 2, clip: true }),
                Plot.dot([here], { x: "x", y: "lw", fill: "#a23b78", r: 4.5, clip: true }),
            ],
        })
        """,
        variables={
            "rows": [{"x": float(a), "lw": float(b)} for a, b in zip(_xs, _lw)],
            "before": [{"x": float(a), "lw": float(b)} for a, b in zip(_xs, _lw0)],
            "here": {"x": float(_v["px"]), "lw": lw_particle},
            "truthx": float(scan["truth"][0]),
            "lo": _top - 60.0,
            "hi": _top + 3.0,
        },
        width=340,
        height=365,
    )
    mo.vstack(
        [
            particle,
            mo.hstack([map_plot, slice_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: walls (black), the field $e^{{-d^2/2\sigma^2}}$ (magenta), the true pose (gray) and your particle (blue).
                Teal dots: the {scan['z'].size} end points of the measured scan, placed at your particle. Orange lines: the misses $d_k$.
                Right: $\ln w$ (magenta) of particles along x, with your $y$ and heading.
                Gray line: the true x. Blue line: your particle. The dashed gray line is the curve before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return lw_particle, lw_truth, miss_sq, peak_half_width


@app.cell(hide_code=True)
def _(lw_particle, lw_truth, miss_sq, mo, particle, peak_half_width, scan):
    _k = scan["z"].size
    mo.md(rf"""
    **Analogy.** The scan is a stamp with {_k} ink dots. Press the stamp onto the map at the pose of the particle.
    The closer the dots land to the printed walls, the higher the score.

    **Do.** Predict first, then drag to check:

    1. Where is the true pose? Drag $x$, $y$ and the heading until the teal dots sit on the walls.
    2. Halve $\sigma$. Predict the new $\ln w$ of your particle.
    3. Shift $x$ by 0.5 m. Which dots miss: the dots on the side walls, or the dots on the top and bottom walls?

    **Observe.** Your particle: $\sum_k d_k^2 = {miss_sq:.3f}\ \text{{m}}^2$, so $\ln w = {lw_particle:.2f}$.
    The true pose gets $\ln w = {lw_truth:.2f}$. Its weight is $e^{{{lw_truth - lw_particle:.1f}}}$ times the weight of your particle.
    Along x the weight halves {peak_half_width:.3f} m from the best x, although $\sigma = {particle.values['sg']:.2f}$ m.
    The {_k} beams vote together, so the peak gets narrower than $\sigma$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: each part has the area 1, so p(z) is a distribution": mo.md(r"""
            Each density gets its own $\eta$, so that its area on its range is 1.

            1. $p_{hit}$ is the Gaussian $\mathcal{N}(z; z_{exp}, \sigma_{hit}^2)$, cut to $[0, r_{max}]$.
               Its area there is $\Phi\big(\tfrac{r_{max} - z_{exp}}{\sigma_{hit}}\big) - \Phi\big(\tfrac{-z_{exp}}{\sigma_{hit}}\big)$, and $\eta_{hit}$ is one over it.
               $\Phi$ is the standard normal CDF.
            2. $p_{short}$: the area of $\lambda e^{-\lambda z}$ on $[0, z_{exp})$ is $1 - e^{-\lambda z_{exp}}$, and $\eta_{short}$ is one over it.
            3. $p_{rand} = 1 / r_{max}$ on $[0, r_{max})$ has the area 1.
            4. $p_{max}$ puts the probability 1 on the single reading $z = r_{max}$.

            So the total probability is $z_{hit} + z_{short} + z_{max} + z_{rand} = 1$.
            The tests `test_each_part_integrates_to_one` and `test_the_mixture_with_its_point_mass_sums_to_one` check this on a fine grid.
            """),
            "Derivation: the exponential from people at random": mo.md(r"""
            1. Cut the first $z$ meters of the beam into $n$ short pieces. A person stands on each piece with the chance $\lambda z / n$.
            2. Nobody stands on any piece with the chance $(1 - \lambda z / n)^n$. For large $n$ this tends to $e^{-\lambda z}$.
            3. The beam stops in $[z, z + dz)$ if nobody stands before $z$ and somebody stands there: $\lambda e^{-\lambda z}\,dz$.
            4. The beam stops before the wall with the chance $\int_0^{z_{exp}} \lambda e^{-\lambda z}\,dz = 1 - e^{-\lambda z_{exp}}$.
            5. Condition on that event: divide by it. This gives $p_{short}(z) = \eta\,\lambda e^{-\lambda z}$ with $\eta = 1/(1 - e^{-\lambda z_{exp}})$.

            The test `test_random_people_give_p_short` places people at random and compares the stop points with this formula.
            The test `test_eta_short_and_the_mean_match_grid_integrals` checks $\eta$ and the mean on a fine grid.
            Thrun's book keeps $z_{short}$ fixed. In this story the share of cut beams, $1 - e^{-\lambda z_{exp}}$, grows with $z_{exp}$.
            """),
            "Derivation: which cause made the reading": mo.md(r"""
            1. Treat the cause $c$ of a reading as a hidden variable. Its prior is the weight: $P(c) = z_c$.
            2. Given the cause, the reading has the density $p_c(z)$.
            3. Bayes rule gives the share of each cause: $P(c \mid z) = z_c\,p_c(z) / p(z)$.

            These shares are the E-step of the EM fit of the weights, $\sigma_{hit}$ and $\lambda$.
            Thrun, Burgard and Fox (2005) give this fit in Table 6.2.
            The function `fit_beam_model` in `fundamentals/mcl/sensor_models.py` runs this fit.
            The test `test_causes_match_counted_causes` draws readings from the four causes and counts the causes near one $z$.
            """),
            "Derivation: the likelihood field": mo.md(r"""
            1. Beam $k$ has the reading $z_k$ and the angle $\alpha_k$ relative to the heading.
               At the pose $(x, y, \theta)$ its end point is $(x + z_k \cos(\theta + \alpha_k),\ y + z_k \sin(\theta + \alpha_k))$.
            2. Let $d_k$ be the distance from this end point to the nearest obstacle. The model treats $d_k$ as zero-mean Gaussian noise.
            3. Independent beams multiply: $\prod_k e^{-d_k^2/2\sigma^2} = e^{-\sum_k d_k^2 / 2\sigma^2}$.
            4. The factor $(2\pi\sigma^2)^{-K/2}$ is the same for every particle. Normalizing the weights removes it, hence $\propto$.

            A real robot stores $d$ for every map cell once, so each beam costs one table lookup.
            Thrun's Table 6.3 also adds the floor $z_{rand}/r_{max}$ to each beam and skips max-range readings.
            The tests `test_nearest_wall_matches_dense_sampling`, `test_ray_casting_matches_sphere_tracing` and
            `test_the_field_ranks_the_true_pose_first` check the geometry.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _b = beam_defaults()
    _w = mixture_weights(_b["z_short"], _b["z_max"], _b["z_rand"])
    _args = (_b["z_exp"], _b["sigma_hit"], _b["lam"], _b["r_max"])
    _zt = _b["z_exp"] - 1.0
    _lp = float(log_beam_density(_zt, _w, *_args)[0])
    _lg = float(log_beam_density(_zt, (1.0, 0.0, 0.0, 0.0), *_args)[0])
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** Your particle expects the wall at $z_{{exp}} = {_b['z_exp']:.1f}$ m.
            A person stands {_b['z_exp'] - _zt:.1f} m in front of the wall, and the laser reads $z = {_zt:.1f}$ m.
            Which parts of the beam model keep this particle alive? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The short part and the random floor. With the start weights of section 1, $\ln p({_zt:.1f}) = {_lp:.2f}$.
            A pure Gaussian hit model with $\sigma_{{hit}} = {_b['sigma_hit']:.2f}$ m gives $\ln p = {_lg:.2f}$.
            Without the two parts, this one person costs the particle {_lp - _lg:.1f} more nats: a factor of {math.exp(_lp - _lg):,.0f}.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the derivation of the causes.
            Then read Thrun, Burgard and Fox (2005), section 6.3, or deck `07-sensor-models`, pages 9 to 11 (private copy).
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
