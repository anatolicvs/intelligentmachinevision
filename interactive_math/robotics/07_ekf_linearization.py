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
def gaussian_pdf(x, mu, var):
    """Density of N(mu, var) at x (x can be an array)."""
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * (x - mu) ** 2 / var) / math.sqrt(2.0 * math.pi * var)


@app.function
def beacon_range(x, b):
    """Range z = f(x) = sqrt(x^2 + b^2) from position x on a corridor to a beacon b meters beside x = 0."""
    x = np.asarray(x, dtype=float)
    return np.sqrt(x * x + b * b)


@app.function
def beacon_slope(x, b):
    """f'(x) = x / sqrt(x^2 + b^2): the 1x1 Jacobian of the range. Sheet 07 calls it H_t."""
    return x / math.sqrt(x * x + b * b)


@app.function
def beacon_curvature(x, b):
    """f''(x) = b^2 / (x^2 + b^2)^(3/2). It is positive: the range bends up on both sides of each tangent."""
    return b * b / (x * x + b * b) ** 1.5


@app.function
def second_order_gap(mu, sigma, b):
    """The term that the tangent drops: f''(mu) sigma^2 / 2.

    Second-order Taylor: E[f(x)] ≈ f(mu) + f''(mu) sigma^2 / 2. This is the bias term of the second-order filter
    (Gelb, Applied Optimal Estimation, 1974, chapter 6). It holds only for sigma well below f(mu) = sqrt(mu^2 + b^2).
    """
    return 0.5 * beacon_curvature(mu, b) * sigma * sigma


@app.function
def ekf_range(mu, sigma, b):
    """EKF moments of the range z = f(x) for x ~ N(mu, sigma^2): mean f(mu) and standard deviation |f'(mu)| sigma."""
    return float(beacon_range(mu, b)), abs(beacon_slope(mu, b)) * sigma


@app.function
def ekf_mass_below(mu, sigma, b):
    """Probability that the EKF Gaussian of the range gives a value below b. No position gives such a range.

    Normal CDF: P = (1 + erf((b - f(mu)) / (sqrt(2) std))) / 2 with std = |f'(mu)| sigma.
    At mu = 0 the std is 0: the EKF puts all its mass at f(0) = b, so P = 0.
    """
    mean, std = ekf_range(mu, sigma, b)
    if std == 0.0:
        return 0.0
    return 0.5 * (1.0 + math.erf((b - mean) / (std * math.sqrt(2.0))))


@app.function
def range_moments(mu, sigma, b, n=4001):
    """Exact mean and standard deviation of z = f(x) for x ~ N(mu, sigma^2): trapezoid rule on mu +- 8 sigma."""
    t = np.linspace(-8.0, 8.0, n)
    w = gaussian_pdf(t, 0.0, 1.0)
    y = beacon_range(mu + sigma * t, b)
    mean = float(np.trapezoid(y * w, t))
    var = float(np.trapezoid((y - mean) ** 2 * w, t))
    return mean, math.sqrt(max(var, 0.0))


@app.function
def sample_ranges(mu, sigma, b, n, seed):
    """Monte Carlo: the ranges f(x) of n positions x ~ N(mu, sigma^2). Seeded."""
    rng = np.random.default_rng(seed)
    return beacon_range(rng.normal(mu, sigma, n), b)


@app.function
def drive(pose, d):
    """Odometry motion g of sheet 07 with no turns: drive d meters along the heading. pose: (..., 3) = (x, y, theta)."""
    pose = np.asarray(pose, dtype=float)
    x, y, th = pose[..., 0], pose[..., 1], pose[..., 2]
    return np.stack([x + d * np.cos(th), y + d * np.sin(th), th], axis=-1)


@app.function
def drive_jacobian(mu, d):
    """G = dg / d(x, y, theta) at the mean (sheet 07, Ex 2 (a), with rot1 = 0)."""
    th = float(mu[2])
    return np.array([[1.0, 0.0, -d * math.sin(th)], [0.0, 1.0, d * math.cos(th)], [0.0, 0.0, 1.0]])


@app.function
def ekf_drive(mu, cov, d):
    """EKF prediction without motion noise (Q_t = 0): mu' ≈ g(mu) and Sigma' ≈ G Sigma G^T."""
    G = drive_jacobian(mu, d)
    return drive(mu, d), G @ np.asarray(cov, dtype=float) @ G.T


@app.function
def drive_moments(mu, cov, d):
    """Exact mean and covariance of g(x) for x ~ N(mu, cov) when the heading is independent of the position.

    For theta ~ N(m, s^2): E[cos theta] = exp(-s^2/2) cos m and E[cos^2 theta] = (1 + exp(-2 s^2) cos 2m) / 2
    (characteristic function). Stein's lemma E[(theta - m) h(theta)] = s^2 E[h'(theta)] gives the heading column
    (Stein, Estimation of the mean of a multivariate normal distribution, Ann. Statist. 9(6), 1981, Lemma 1).
    """
    cov = np.asarray(cov, dtype=float)
    if np.any(np.abs(cov[:2, 2]) > 0.0):
        raise ValueError("drive_moments needs a heading that is independent of the position")
    m, s2 = float(mu[2]), float(cov[2, 2])
    c1, c2 = math.exp(-0.5 * s2), math.exp(-2.0 * s2)
    ec, es = c1 * math.cos(m), c1 * math.sin(m)
    ecc = 0.5 * (1.0 + c2 * math.cos(2.0 * m))
    ess = 0.5 * (1.0 - c2 * math.cos(2.0 * m))
    esc = 0.5 * c2 * math.sin(2.0 * m)
    mean = np.array([float(mu[0]) + d * ec, float(mu[1]) + d * es, m])
    out = np.zeros((3, 3))
    out[:2, :2] = cov[:2, :2] + d * d * np.array([[ecc - ec * ec, esc - es * ec], [esc - es * ec, ess - es * es]])
    out[0, 2] = out[2, 0] = -d * s2 * es
    out[1, 2] = out[2, 1] = d * s2 * ec
    out[2, 2] = s2
    return mean, out


@app.function
def sample_drive(mu, cov, d, n, seed):
    """Monte Carlo: n poses x = mu + L z with L L^T = cov, each moved by g. Seeded; a larger n extends the same stream."""
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(np.asarray(cov, dtype=float))
    return drive(np.asarray(mu, dtype=float) + rng.standard_normal((n, 3)) @ L.T, d)


@app.function
def sample_moments(points):
    """Sample mean and sample covariance (divisor n - 1) of the rows of points."""
    points = np.asarray(points, dtype=float)
    return points.mean(axis=0), np.cov(points.T)


@app.function
def mean_nees(m, P, mu, cov):
    """Mean NEES of an estimate N(m, P) when the truth p has mean mu and covariance cov.

    E[(p - m)^T P^-1 (p - m)] = tr(P^-1 cov) + (mu - m)^T P^-1 (mu - m): the mean of a quadratic form
    (Petersen and Pedersen, The Matrix Cookbook, 2012, eq. 380). It needs only the first two moments of p.
    It equals the dimension k for m = mu, P = cov. NEES: Bar-Shalom, Li and Kirubarajan, Estimation with
    Applications to Tracking and Navigation, 2001, section 5.4.
    """
    P = np.asarray(P, dtype=float)
    e = np.asarray(mu, dtype=float) - np.asarray(m, dtype=float)
    return float(np.trace(np.linalg.solve(P, np.asarray(cov, dtype=float))) + e @ np.linalg.solve(P, e))


@app.function
def ellipse_points(center, cov, p=0.95, k=73):
    """k points of the ellipse that holds probability p of N(center, cov) in 2D.

    On the ellipse (z - c)^T cov^-1 (z - c) = -2 ln(1 - p): the p-quantile of chi-square with 2 degrees of freedom,
    whose CDF is 1 - exp(-q/2) (NIST/SEMATECH e-Handbook of Statistical Methods, sections 1.3.6.6.6 and 1.3.6.7.4).
    """
    vals, vecs = np.linalg.eigh(np.asarray(cov, dtype=float))
    radius = np.sqrt(-2.0 * math.log(1.0 - p) * np.clip(vals, 0.0, None))
    t = np.linspace(0.0, 2.0 * math.pi, k)
    circle = np.stack([np.cos(t), np.sin(t)])
    return (np.asarray(center, dtype=float)[:, None] + vecs @ (radius[:, None] * circle)).T


@app.function
def sigma_points(mu, cov, lam):
    """The 2n + 1 sigma points mu, mu +- (sqrt((n + lam) Sigma))_i and their weights (Julier and Uhlmann 1997).

    Column i of the Cholesky factor L of (n + lam) Sigma is (sqrt((n + lam) Sigma))_i.
    Weights: w_0 = lam / (n + lam) and w_i = 1 / (2 (n + lam)). They sum to 1. Needs n + lam > 0.
    """
    mu = np.asarray(mu, dtype=float)
    n = mu.size
    L = np.linalg.cholesky((n + lam) * np.asarray(cov, dtype=float))
    points = np.vstack([mu, mu + L.T, mu - L.T])
    weights = np.full(2 * n + 1, 1.0 / (2.0 * (n + lam)))
    weights[0] = lam / (n + lam)
    return points, weights


@app.function
def unscented_transform(f, mu, cov, lam):
    """Push the sigma points through f. Returns (mean, covariance, sigma points, their images, weights)."""
    points, weights = sigma_points(mu, cov, lam)
    images = np.asarray(f(points), dtype=float)
    mean = weights @ images
    diff = images - mean
    return mean, (weights[:, None] * diff).T @ diff, points, images, weights


@app.function
def unscented_drive(mu, cov, d, lam):
    """The unscented transform of the drive g. Returns (mean, covariance, images of the sigma points, weights)."""
    mean, cov_y, _, images, weights = unscented_transform(lambda p: drive(p, d), mu, cov, lam)
    return mean, cov_y, images, weights


@app.function
def ut_gap_curve(mu, cov, d, lams):
    """For each lambda in lams: the distance between the UT mean and the exact mean of the drive (x and y)."""
    exact = drive_moments(mu, cov, d)[0][:2]
    return np.array([float(np.linalg.norm(unscented_drive(mu, cov, d, lam)[0][:2] - exact)) for lam in lams])


@app.function
def mc_mean_error(cov, n):
    """Root mean square distance between the mean of n independent samples and the true mean: sqrt(tr(cov) / n).

    The variance of a sample mean is the variance over n (Owen, Monte Carlo theory, methods and examples, 2013, chapter 2).
    """
    return math.sqrt(float(np.trace(np.asarray(cov, dtype=float))) / n)


@app.function
def samples_for_error(cov, error):
    """The smallest n with mc_mean_error(cov, n) <= error: n = ceil(tr(cov) / error^2)."""
    return math.ceil(float(np.trace(np.asarray(cov, dtype=float))) / max(error, 1e-150) ** 2)


@app.function
def pinhole_first_order(mu, cov, W, f):
    """Image column of a 2D Gaussian under the pinhole u = f x / z, to first order: the splat step of 3DGS.

    W turns world coordinates into camera coordinates (x to the right, z along the optical axis).
    J = (f / z, -f x / z^2) is the Jacobian of the projection at the centre W mu.
    Returns (f x / z, sqrt(J W Sigma W^T J^T)). Kerbl et al., 3D Gaussian Splatting, SIGGRAPH 2023, Eq. 5.
    """
    W = np.asarray(W, dtype=float)
    x, z = W @ np.asarray(mu, dtype=float)
    T = np.array([f / z, -f * x / (z * z)]) @ W
    return f * x / z, math.sqrt(float(T @ np.asarray(cov, dtype=float) @ T))


@app.function
def pinhole_moments(mu, cov, W, f, n=20):
    """Mean and standard deviation of u = f x / z for (x, z) = W p with p ~ N(mu, cov).

    Gauss-Hermite rule with n nodes per axis (numpy hermegauss, weight exp(-t^2 / 2)).
    For n = 20 the nodes reach 7.6 standard deviations. Every node must lie in front of the camera.
    """
    t, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    a, b = np.meshgrid(t, t, indexing="ij")
    L = np.linalg.cholesky(np.asarray(cov, dtype=float))
    cam = np.asarray(W, dtype=float) @ (np.asarray(mu, dtype=float)[:, None] + L @ np.stack([a.ravel(), b.ravel()]))
    if cam[1].min() <= 0.0:
        raise ValueError("a node lies behind the camera: use a smaller Gaussian")
    u = f * cam[0] / cam[1]
    weights = np.outer(w, w).ravel()
    mean = float(weights @ u)
    return mean, math.sqrt(float(weights @ (u - mean) ** 2))


@app.function
def splat_setup():
    """The camera derivation (ours): a Gaussian 0.1 m wide at 1 m depth, an image row of 640 pixels, two lenses."""
    return {"size": 0.1, "depth": 1.0, "width": 640.0, "lenses": (60.0, 120.0), "nodes": 20}


@app.function
def splat_case(fov_deg, u0, size, depth=1.0, width=640.0):
    """A round Gaussian (std `size` m, depth `depth` m) whose centre projects to column u0 of one image row.

    The row is `width` pixels wide, with u = 0 at the image centre: f = (width / 2) / tan(fov / 2).
    Returns f, t = u0 / f, the first-order (mean, std), the exact (mean, std) and the unscented transform
    (n = 2, lambda = 1, so n + lambda = 3) through the true projection.
    """
    f = 0.5 * width / math.tan(math.radians(0.5 * fov_deg))
    mu, cov, W = np.array([u0 * depth / f, depth]), size * size * np.eye(2), np.eye(2)
    ut_mean, ut_cov, *_ = unscented_transform(lambda p: (f * p[:, 0] / p[:, 1])[:, None], mu, cov, 1.0)
    exact = pinhole_moments(mu, cov, W, f, splat_setup()["nodes"])
    return {"f": f, "t": u0 / f, "first": pinhole_first_order(mu, cov, W, f), "exact": exact,
            "ut": (float(ut_mean[0]), math.sqrt(float(ut_cov[0, 0])))}


@app.function
def splat_series(u0, f, s):
    """Errors of the tangent for a round Gaussian with s = size / depth, to second order in s.

    E[u] = u0 (1 + s^2) and Var[u] = f^2 (s^2 (1 + t^2) + s^4 (3 + 8 t^2)) + O(s^6), with t = u0 / f.
    Returns (shift of the centre in pixels, relative error of the first-order std): (u0 s^2, s^2 (3 + 8 t^2) / (2 (1 + t^2))).
    """
    t = u0 / f
    return u0 * s * s, 0.5 * s * s * (3.0 + 8.0 * t * t) / (1.0 + t * t)


@app.function
def tex_number(x):
    """x with three significant digits, as LaTeX for the live text: 0.0862, 11.2 or 1.07 \\times 10^{-13}."""
    if x == 0.0:
        return "0"
    mantissa, exponent = f"{x:.2e}".split("e")
    exponent = int(exponent)
    if -3 <= exponent <= 3:
        return f"{x:.{max(0, 2 - exponent)}f}"
    return rf"{mantissa} \times 10^{{{exponent}}}"


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("How does the EKF push a Gaussian through a nonlinear function f?",
         "It replaces f by its tangent at the mean: f(x) ≈ f(mu) + G (x - mu). So E[f(x)] ≈ f(mu) and Cov[f(x)] ≈ G Sigma $G^{\\top}$."),
        ("Why does the EKF mean miss the true mean, and by about how much in 1D?",
         "It drops the curvature. E[f(x)] ≈ f(mu) + f''(mu) $\\sigma^{2}$ / 2 while sigma is small against the bend of f. "
         "Then the gap grows like $\\sigma^{2}$."),
        ("A robot with a large heading spread drives straight ahead. Where is the true mean of its position?",
         "Behind the EKF mean, inside the bend. The EKF mean g(mu) lies on the circle of radius d around the start."),
        ("Which points does the unscented transform use in n dimensions, with which weights?",
         "2n + 1 sigma points: mu and mu +- the columns of sqrt((n + lambda) Sigma). Weights lambda/(n + lambda) and 1/(2(n + lambda))."),
        ("Why is n + lambda = 3 a good choice for a Gaussian?",
         "Along each axis the sigma points then match the fourth moment 3 $\\sigma^{4}$ of a Gaussian. For the drive the error of the mean then starts at $\\sigma^{6}$. "
         "A large heading spread moves the best lambda a little below 0."),
        ("How fast does Monte Carlo converge, and why is it still the reference?",
         "Its error shrinks like 1/sqrt(N). It needs no Jacobian and no Gaussian shape, so many samples give the truth."),
        ("Gaussian splatting draws a 3D Gaussian with J W Sigma $W^{\\top}$ $J^{\\top}$. Which factor is approximate, and where is its error largest?",
         "Only J, the tangent of u = f x / z at the centre. The rotation W is exact. "
         "The error grows like (size / depth)${}^{2}$ and with the angle off the optical axis: the edge of a wide lens is worst."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A line keeps a Gaussian",
         r"Every linear map $x \mapsto Ax + c$ sends $\mathcal{N}(\mu, \Sigma)$ to the Gaussian $\mathcal{N}(A\mu + c, A\Sigma A^\top)$."),
        ("T2", "Tangent: first two Taylor terms",
         r"The tangent of $f$ at $\mu$ is $f(\mu) + f'(\mu)(x - \mu)$: the first two terms of the Taylor series."),
        ("T3", "Means are linear",
         r"The mean of a weighted sum is the weighted sum of the means: $\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$."),
        ("T4", "Gaussian moments: σ² and 3σ⁴",
         r"For $x \sim \mathcal{N}(\mu, \sigma^2)$: $\mathbb{E}[x - \mu] = 0$, $\mathbb{E}[(x - \mu)^2] = \sigma^2$ "
         r"and $\mathbb{E}[(x - \mu)^4] = 3\sigma^4$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("E", "EKF: push the tangent through", ["T1", "T2"]),
        ("B", "EKF mean misses the bend", ["E", "T3", "T4"]),
        ("S", "Sigma points keep mean and covariance", ["T3"]),
        ("R", "Rule: n + lambda = 3", ["S", "T4"]),
        ("G", "Sigma points beat the tangent", ["B", "R"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "x ~ N(0, 1) goes through the line y = 2x + 1. What is the variance of y?",
         "4", ["2", "5", "1"],
         r"$\operatorname{Var}[ax + c] = a^2 \operatorname{Var}[x] = 4$. The offset $c$ moves only the mean. "
         "The answer 2 scales the variance by a instead of by its square. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 3."),
        ("footing", "f(x) = x². What does the tangent at x = 1 predict for f(1.2)?",
         "1.4", ["1.44", "1.2", "2.4"],
         r"The tangent is $f(1) + f'(1)(x - 1) = 1 + 2 \cdot 0.2 = 1.4$. "
         "The true value 1.44 holds the curvature term that the tangent drops. "
         "If this was new, read [Derivatives and Jacobians](../foundations/03_derivatives_jacobians.py), section 1."),
        ("footing", "You average 100 times more random samples. What happens to the typical error of the mean?",
         "It falls to a tenth", ["It falls to a hundredth", "It stays the same"],
         r"The typical error shrinks like $1/\sqrt{N}$, and $\sqrt{100} = 10$. "
         "The answer 'a hundredth' takes the error to shrink like 1/N. "
         "If this was new, read [Sampling and Monte Carlo](../foundations/06_sampling_monte_carlo.py), section 1."),
        (1, "mu = 0.7 m and b = 1 m. You halve sigma from 0.2 to 0.1 m. What happens to the gap of the EKF mean?",
         "It falls to about a quarter", ["It falls to about half", "It stays the same"],
         r"The gap is about $\tfrac12 f''(\mu)\,\sigma^2$ (first derivation), so it scales with $\sigma^2$. "
         r"Half of $\sigma$ leaves a quarter. The answer 'half' takes the gap to grow like $\sigma$."),
        (1, "Compare the EKF range f(mu) with the true mean range. Which one is larger?",
         "The true mean, for every belief", ["The EKF range, for every belief", "It depends on the side of the beacon"],
         r"The range bends up on both sides of every tangent: $f'' > 0$. "
         r"Jensen's inequality then gives $\mathbb{E}[f(x)] > f(\mu)$. "
         "The answer 'it depends on the side' mixes up the slope, which changes sign, with the curvature, which never does."),
        (2, "The heading spread is large. Where is the true mean of the moved position?",
         "Inside the bend, behind the EKF mean", ["On the circle, at the EKF mean",
                                                  "Outside the circle, ahead of the EKF mean"],
         r"From a sure start, every end point lies on the circle of radius $d$. So their mean lies inside it: "
         r"$d\,e^{-\sigma_\theta^2/2} < d$. The EKF keeps its mean at $g(\mu)$ on the circle. "
         "The answer 'at the EKF mean' trusts the tangent."),
        (2, "The mean heading is 0. In which direction does the EKF move a heading error?",
         "Only sideways, along y'", ["Only along the drive, along x'", "Along both x' and y'"],
         r"At $\mu_\theta = 0$ the heading column of $G$ is $(0, d, 1)$. "
         r"So $G\Sigma G^\top$ adds $d^2\sigma_\theta^2$ to the variance of $y'$ only. "
         "The answer 'along both' describes the true banana, not the EKF."),
        (3, "n + lambda = 3. You halve a small heading spread. What happens to the gap of the UT mean?",
         "It falls to about 1/64", ["It falls to about 1/16", "It falls to about 1/4"],
         r"With $n + \lambda = 3$ the gap starts at $d\,\sigma_\theta^6/120$ (fourth derivation), and $2^6 = 64$. "
         r"The answer 1/16 holds for any other $\lambda$, where the gap starts at $\sigma_\theta^4$. "
         "The answer 1/4 is the EKF."),
        (3, "n = 3 and lambda = 0. What weight does the center sigma point get?",
         "0", ["1/7", "1/6", "1/3"],
         r"$w_0 = \lambda/(n + \lambda) = 0/3 = 0$. The six other points get $1/(2 \cdot 3) = 1/6$ each. "
         "The answer 1/7 gives all seven points the same weight."),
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
def test_range_slope_and_curvature_match_finite_differences():
    # Central differences: errors of about h^2 times a higher derivative plus round-off; the tolerances are wide.
    h = 1e-4
    for x, b in [(0.7, 1.0), (-2.0, 0.3), (0.0, 0.5), (3.0, 2.0)]:
        up, mid, down = float(beacon_range(x + h, b)), float(beacon_range(x, b)), float(beacon_range(x - h, b))
        assert abs(beacon_slope(x, b) - (up - down) / (2.0 * h)) < 1e-7
        assert abs(beacon_curvature(x, b) - (up - 2.0 * mid + down) / (h * h)) < 1e-4 * max(1.0, beacon_curvature(x, b))


@app.function
def test_range_moments_match_the_second_moment_and_monte_carlo():
    # E[f(x)^2] = E[x^2] + b^2 = mu^2 + sigma^2 + b^2 exactly: an independent check of the grid integral.
    for mu, sigma, b in [(0.6, 0.5, 0.5), (0.0, 1.2, 0.1), (-2.0, 0.3, 2.0)]:
        mean, std = range_moments(mu, sigma, b)
        assert abs(std ** 2 + mean ** 2 - (mu ** 2 + sigma ** 2 + b ** 2)) < 1e-9
    # Monte Carlo mean and std of 200,000 ranges against the grid. The mean has the standard error std / sqrt(n) = 7.3e-4.
    # The sample std has the standard error sqrt((m4 - std^4) / (4 std^2 n)) = 6.1e-4, with the fourth central moment m4.
    # The tolerances are 6 and 6.5 standard errors, so a correct grid fails with a probability of about 2e-9.
    mean, std = range_moments(0.6, 0.5, 0.5)
    ys = sample_ranges(0.6, 0.5, 0.5, 200_000, seed=5)
    assert abs(float(ys.mean()) - mean) < 6.0 * std / math.sqrt(ys.size)
    assert abs(float(ys.std(ddof=1)) - std) < 0.004


@app.function
def test_mean_gap_is_half_the_curvature_times_the_variance():
    # Taylor: E[f(x)] - f(mu) = f''(mu) sigma^2 / 2 + O(sigma^4). The ratio tends to 1 as sigma shrinks.
    mu, b = 0.7, 1.0
    for sigma, tol in [(0.1, 1e-2), (0.03, 1e-3), (0.01, 1e-4)]:
        gap = range_moments(mu, sigma, b)[0] - ekf_range(mu, sigma, b)[0]
        assert abs(gap / second_order_gap(mu, sigma, b) - 1.0) < tol


@app.function
def test_the_next_term_needs_a_spread_below_the_range():
    # Fourth order: E[f(x)] - f(mu) = f'' sigma^2 / 2 + f'''' sigma^4 / 8 + O(sigma^6), because E[(x - mu)^4] = 3 sigma^4.
    # For the range f''''(x) = -3 b^2 (b^2 - 4 x^2) / f(x)^7. So the next term is -3/4 (b^2 - 4 mu^2) sigma^2 / f(mu)^4
    # times the curvature term, and at most 3 sigma^2 / f(mu)^2 times it. The grid integral checks the factor to 1 %.
    sigma = 0.02
    for mu, b in [(0.7, 1.0), (0.0, 0.5), (2.0, 0.5), (-0.3, 0.2)]:
        gap = range_moments(mu, sigma, b)[0] - ekf_range(mu, sigma, b)[0]
        scale = float(beacon_range(mu, b))
        factor = -0.75 * (b * b - 4.0 * mu * mu) * sigma ** 2 / scale ** 4
        assert abs((gap / second_order_gap(mu, sigma, b) - 1.0) / factor - 1.0) < 0.01
        assert abs(factor) <= 3.0 * sigma ** 2 / scale ** 2


@app.function
def test_beside_the_beacon_the_gap_lies_within_b_below_sigma_sqrt_2_over_pi():
    # At mu = 0: |x| <= f(x) = sqrt(x^2 + b^2) <= |x| + b, and E|x| = sigma sqrt(2 / pi) (half-normal mean).
    # So the gap E[f(x)] - b lies between sigma sqrt(2 / pi) - b and sigma sqrt(2 / pi). For b << sigma it comes close
    # to the upper bound, so it cannot follow sigma^2 / (2 b) as b shrinks. The grid integral is the independent side.
    for sigma in (0.05, 0.5, 1.5):
        bound = sigma * math.sqrt(2.0 / math.pi)
        for b in (0.1 * sigma, 0.1, 0.3, 1.0, 3.0):
            assert max(0.0, bound - b) < range_moments(0.0, sigma, b)[0] - b < bound
        tiny = 0.002 * sigma
        assert 0.99 * bound < range_moments(0.0, sigma, tiny)[0] - tiny < bound


@app.function
def test_ekf_mass_below_b_matches_a_grid_integral():
    # The erf form against a trapezoid integral of the EKF density up to b. At mu = 0 the EKF std is 0: no mass below b.
    for mu, sigma, b in [(0.6, 0.5, 0.5), (3.0, 1.5, 0.1), (-1.2, 0.8, 1.0)]:
        mean, std = ekf_range(mu, sigma, b)
        x = np.linspace(mean - 12.0 * std, b, 200_001)
        assert abs(ekf_mass_below(mu, sigma, b) - float(np.trapezoid(gaussian_pdf(x, mean, std * std), x))) < 1e-8
    assert ekf_mass_below(0.0, 0.5, 0.5) == 0.0


@app.function
def test_the_ekf_range_is_always_too_short():
    # f is convex (f'' > 0), so Jensen's inequality gives E[f(x)] > f(mu) for every belief.
    for mu in (-2.0, -0.4, 0.0, 0.3, 1.5):
        for sigma in (0.05, 0.5, 1.5):
            for b in (0.1, 1.0, 3.0):
                assert range_moments(mu, sigma, b)[0] > ekf_range(mu, sigma, b)[0]


@app.function
def test_drive_jacobian_matches_finite_differences():
    # Central differences have an error of about h^2 = 1e-12 times the third derivative: 1e-7 is a wide margin.
    h = 1e-6
    for mu, d in [(np.array([0.0, 0.0, 0.0]), 1.0), (np.array([1.0, -2.0, 2.5]), 0.4), (np.array([0.3, 0.1, -1.2]), 2.0)]:
        numeric = np.column_stack([(drive(mu + h * e, d) - drive(mu - h * e, d)) / (2.0 * h) for e in np.eye(3)])
        assert np.allclose(drive_jacobian(mu, d), numeric, atol=1e-7)


@app.function
def test_drive_moments_match_a_grid_integral():
    # Independent of the closed form: integrate cos, sin and their products on a fine grid of the heading.
    mu, cov, d = np.array([0.3, -0.2, 0.7]), np.diag([0.01, 0.02, 0.64]), 1.3
    mean, out = drive_moments(mu, cov, d)
    th = np.linspace(0.7 - 8.0, 0.7 + 8.0, 40_001)
    w = gaussian_pdf(th, 0.7, 0.64)

    def expect(values):
        return float(np.trapezoid(values * w, th))

    ec, es = expect(np.cos(th)), expect(np.sin(th))
    grid_mean = np.array([0.3 + d * ec, -0.2 + d * es, 0.7])
    grid_cov = np.array([
        [0.01 + d * d * (expect(np.cos(th) ** 2) - ec * ec), d * d * (expect(np.sin(th) * np.cos(th)) - es * ec),
         d * expect((th - 0.7) * np.cos(th))],
        [0.0, 0.02 + d * d * (expect(np.sin(th) ** 2) - es * es), d * expect((th - 0.7) * np.sin(th))],
        [0.0, 0.0, expect((th - 0.7) ** 2)],
    ])
    grid_cov = np.triu(grid_cov) + np.triu(grid_cov, 1).T
    assert np.allclose(mean, grid_mean, atol=1e-10) and np.allclose(out, grid_cov, atol=1e-9)


@app.function
def test_drive_moments_match_monte_carlo():
    # 400,000 moved samples, x and y noise included. Each mean has a standard error below 1.3e-3 and each
    # covariance entry one below 2e-3 (sqrt((S_ii S_jj + S_ij^2) / n)). The tolerances 0.008 and 0.012 are
    # more than 6 of these, so a correct closed form fails with a probability below 1e-8.
    mu, cov, d = np.array([0.3, -0.2, 0.7]), np.diag([0.01, 0.01, 0.64]), 1.3
    mean, out = drive_moments(mu, cov, d)
    sample_mean, sample_cov = sample_moments(sample_drive(mu, cov, d, 400_000, seed=1))
    assert np.allclose(sample_mean, mean, atol=0.008) and np.allclose(sample_cov, out, atol=0.012)


@app.function
def test_ekf_drive_is_the_tangent_model_and_exact_for_small_noise():
    # G Sigma G^T with a finite-difference G: a second route to the same matrix.
    mu, cov, d, h = np.array([0.0, 0.0, 0.4]), np.diag([0.04, 0.09, 0.25]), 1.5, 1e-6
    numeric = np.column_stack([(drive(mu + h * e, d) - drive(mu - h * e, d)) / (2.0 * h) for e in np.eye(3)])
    mean, out = ekf_drive(mu, cov, d)
    assert np.allclose(mean, drive(mu, d)) and np.allclose(out, numeric @ cov @ numeric.T, atol=1e-8)
    # With a heading spread s = 0.01 rad the EKF moments agree with the exact ones: the means to 7e-5 (absolute) and
    # the covariance entries to 1.5 s^2 = 1.5e-4 (relative, the x'-y' entry). The tolerances are 1e-4 and 1e-3.
    small = np.diag([0.04, 0.09, 1e-4])
    exact_mean, exact_cov = drive_moments(mu, small, d)
    ekf_mean, ekf_cov = ekf_drive(mu, small, d)
    assert np.allclose(ekf_mean, exact_mean, atol=1e-4) and np.allclose(ekf_cov, exact_cov, rtol=1e-3, atol=1e-6)


@app.function
def test_mean_nees_formula_matches_monte_carlo():
    # Monte Carlo average of (p' - m)^T P^-1 (p' - m) over 400,000 moved positions p' against the formula with the
    # exact moments. Three estimates (m, P): the EKF, the exact moments (they score 2), and a biased estimate with twice
    # the exact covariance. The per-sample NEES has a standard deviation below 7, 3 and 2, so the standard errors are
    # below 0.011, 0.0048 and 0.0032. Each tolerance is more than 6 of them: a false failure has a probability below 1e-9.
    mu, cov, d = np.zeros(3), np.diag([0.01, 0.01, 0.16]), 1.0
    exact_mean, exact_cov = drive_moments(mu, cov, d)
    ekf_mean, ekf_cov = ekf_drive(mu, cov, d)
    points = sample_drive(mu, cov, d, 400_000, seed=4)[:, :2]
    estimates = [(ekf_mean[:2], ekf_cov[:2, :2], 0.15), (exact_mean[:2], exact_cov[:2, :2], 0.03),
                 (exact_mean[:2] + np.array([0.05, -0.1]), 2.0 * exact_cov[:2, :2], 0.02)]
    for m, P, tol in estimates:
        e = points - m
        nees = np.einsum("ij,ij->i", e @ np.linalg.inv(P), e)
        assert abs(float(nees.mean()) - mean_nees(m, P, exact_mean[:2], exact_cov[:2, :2])) < tol


@app.function
def test_ellipse_holds_the_stated_probability():
    # The points lie on the chi-square quantile. 200,000 Gaussian samples fall inside with frequency p:
    # binomial standard error 4.9e-4, tolerance 3e-3 (6 standard errors), false failure about 2e-9.
    center, cov = np.array([0.5, -1.0]), np.array([[0.3, 0.12], [0.12, 0.1]])
    edge = ellipse_points(center, cov, p=0.95) - center
    q = np.einsum("ij,ij->i", edge @ np.linalg.inv(cov), edge)
    assert np.allclose(q, -2.0 * math.log(0.05), atol=1e-9)
    z = np.random.default_rng(2).multivariate_normal(center, cov, size=200_000) - center
    inside = np.einsum("ij,ij->i", z @ np.linalg.inv(cov), z) <= -2.0 * math.log(0.05)
    assert abs(float(inside.mean()) - 0.95) < 3e-3


@app.function
def test_sigma_points_keep_the_mean_and_the_covariance():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 5):
        a = rng.normal(size=(n, n))
        cov, mu = a @ a.T + 0.1 * np.eye(n), rng.normal(size=n)
        for lam in (-0.5, 0.0, 2.0, 7.0):
            points, weights = sigma_points(mu, cov, lam)
            diff = points - mu
            assert len(weights) == 2 * n + 1 and abs(float(weights.sum()) - 1.0) < 1e-12
            assert np.allclose(weights @ points, mu, atol=1e-12)
            assert np.allclose((weights[:, None] * diff).T @ diff, cov, atol=1e-10)


@app.function
def test_unscented_transform_is_exact_for_a_linear_map():
    # A linear map sends N(mu, Sigma) to N(A mu + c, A Sigma A^T) exactly (textbook), for every lambda.
    rng = np.random.default_rng(1)
    a, c = rng.normal(size=(2, 3)), np.array([0.5, -1.0])
    cov, mu = np.diag([0.2, 0.5, 0.1]), np.array([1.0, 2.0, -0.3])
    for lam in (-1.0, 0.0, 3.0):
        mean, cov_y, *_ = unscented_transform(lambda p: p @ a.T + c, mu, cov, lam)
        assert np.allclose(mean, a @ mu + c, atol=1e-12) and np.allclose(cov_y, a @ cov @ a.T, atol=1e-12)


@app.function
def test_n_plus_lambda_3_matches_the_fourth_moment():
    # Along one axis the sigma points give E[(x - mu)^4] = (n + lambda) sigma^4. A grid integral gives 3 sigma^4.
    sigma = 0.7
    t = np.linspace(-12.0 * sigma, 12.0 * sigma, 20_001)
    fourth = float(np.trapezoid(t ** 4 * gaussian_pdf(t, 0.0, sigma ** 2), t))
    for lam, matches in [(2.0, True), (4.0, False), (0.5, False)]:
        points, weights = sigma_points(np.zeros(1), np.array([[sigma ** 2]]), lam)
        assert (abs(float(weights @ points[:, 0] ** 4) - fourth) < 1e-9) == matches


@app.function
def test_unscented_mean_error_is_sixth_order_and_the_ekf_error_second_order():
    # n + lambda = 3: the UT gap of the drive is d sigma^6 / 120 + O(sigma^8), the EKF gap d sigma^2 / 2 + O(sigma^4).
    # Halving sigma divides the UT gap by about 2^6 = 64 and the EKF gap by about 2^2 = 4.
    d, mu = 1.0, np.zeros(3)

    def gaps(s):
        cov = np.diag([0.01, 0.01, s * s])
        exact = drive_moments(mu, cov, d)[0][:2]
        ut = unscented_drive(mu, cov, d, 0.0)[0][:2]
        return float(np.linalg.norm(ut - exact)), float(np.linalg.norm(ekf_drive(mu, cov, d)[0][:2] - exact))

    (ut_1, ekf_1), (ut_2, ekf_2) = gaps(0.2), gaps(0.1)
    assert 55.0 < ut_1 / ut_2 < 70.0 and 3.8 < ekf_1 / ekf_2 < 4.2
    assert abs(ut_2 / (d * 0.1 ** 6 / 120.0) - 1.0) < 0.01


@app.function
def test_unscented_mean_error_is_fourth_order_unless_n_plus_lambda_is_3():
    # k = n + lambda != 3: the UT gap of the drive is d |k - 3| sigma^4 / 24 + O(sigma^6). At sigma = 0.1 the sigma^6 term
    # changes it by (15 - k^2) sigma^2 / (30 (k - 3)), at most 0.6 % for these lambdas; the tolerance is 1 %.
    # Halving sigma divides the gap by about 2^4 = 16, not by 64 as at k = 3.
    d, mu = 1.0, np.zeros(3)

    def gap(s, lam):
        return float(ut_gap_curve(mu, np.diag([0.0025, 0.0025, s * s]), d, [lam])[0])

    for lam in (-1.5, -0.5, 2.0, 7.0):
        assert abs(gap(0.1, lam) / (d * abs(lam) * 0.1 ** 4 / 24.0) - 1.0) < 0.01
        assert 15.5 < gap(0.2, lam) / gap(0.1, lam) < 16.5


@app.function
def test_ut_gap_curve_is_smallest_at_n_plus_lambda_3():
    # For a small heading spread the fourth-order term dominates. It vanishes at n + lambda = 3, so at lambda = 0.
    lams = np.linspace(-2.0, 10.0, 121)
    gaps = ut_gap_curve(np.zeros(3), np.diag([0.0025, 0.0025, 0.01]), 1.0, lams)
    assert abs(float(lams[int(np.argmin(gaps))])) < 0.05


@app.function
def test_best_lambda_moves_below_0_for_a_large_heading_spread():
    # UT mean error of the drive, k = n + lambda: d ((k - 3) s^4 / 24 + (15 - k^2) s^6 / 720 + ...). Its zero is
    # lambda* = -s^2 / 5 + 0.0064 s^4 + O(s^6). Bisection on the UT mean against the closed form finds the true zero.
    d, lams = 1.0, np.linspace(-2.0, 10.0, 121)
    for s in (0.3, 0.6, 1.2):
        cov = np.diag([0.0025, 0.0025, s * s])
        exact = float(drive_moments(np.zeros(3), cov, d)[0][0])

        def error(lam):
            return float(unscented_drive(np.zeros(3), cov, d, lam)[0][0]) - exact

        lo, hi = -1.0, 0.5
        assert error(lo) < 0.0 < error(hi)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if error(mid) < 0.0 else (lo, mid)
        zero = 0.5 * (lo + hi)
        assert abs(zero + s * s / 5.0) < 0.01 * s ** 4
        # The gap curve of the notebook is smallest at the grid point next to the zero.
        best = float(lams[int(np.argmin(ut_gap_curve(np.zeros(3), cov, d, lams)))])
        assert abs(best - zero) <= 0.05


@app.function
def test_splat_tangent_is_j_w_sigma_w_j_transpose():
    # Independent route: a finite-difference Jacobian G of the whole map p -> f (W p)_x / (W p)_z, then sqrt(G Sigma G^T).
    rng = np.random.default_rng(21)
    h = 1e-6
    for _ in range(20):
        a = rng.uniform(-0.6, 0.6)
        W = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        mu = W.T @ np.array([rng.uniform(-1.0, 1.0), rng.uniform(1.0, 4.0)])
        m = rng.normal(size=(2, 2))
        cov = 0.01 * (m @ m.T + 0.1 * np.eye(2))
        f = rng.uniform(150.0, 900.0)

        def g(p):
            c = W @ p
            return f * c[0] / c[1]

        G = np.array([(g(mu + h * e) - g(mu - h * e)) / (2.0 * h) for e in np.eye(2)])
        mean, std = pinhole_first_order(mu, cov, W, f)
        assert abs(mean - g(mu)) < 1e-9 and abs(std - math.sqrt(G @ cov @ G)) < 1e-6 * max(1.0, std)
    # A tiny Gaussian: the tangent is exact in the limit (the error falls like s^2).
    tiny = splat_case(120.0, 320.0, 1e-4)
    assert abs(tiny["first"][1] / tiny["exact"][1] - 1.0) < 1e-7


@app.function
def test_splat_moments_match_monte_carlo():
    # 400,000 seeded points of the 120-degree edge case. The mean has a standard error of std / sqrt(n) = 0.061 px,
    # the sample std one of about 0.05 px. Tolerances of 0.4 and 0.3 px are 6 standard errors (false failure below 1e-8).
    # The first-order values miss by 3.3 px and 1.3 px, so the test also sees that the tangent is wrong here.
    case = splat_case(120.0, 320.0, 0.1)
    rng = np.random.default_rng(22)
    p = rng.normal(size=(400_000, 2)) * 0.1 + np.array([320.0 / case["f"], 1.0])
    u = case["f"] * p[:, 0] / p[:, 1]
    assert abs(float(u.mean()) - case["exact"][0]) < 0.4 and abs(float(u.std(ddof=1)) - case["exact"][1]) < 0.3
    assert abs(float(u.mean()) - case["first"][0]) > 2.0 and abs(float(u.std(ddof=1)) - case["first"][1]) > 0.8


@app.function
def test_splat_series_matches_the_quadrature():
    # For a small s the quadrature errors approach the second-order series; the next terms are about s^2 smaller.
    for fov, u0 in [(60.0, 0.0), (60.0, 200.0), (120.0, 320.0), (90.0, -150.0)]:
        for s in (0.01, 0.02):
            case = splat_case(fov, u0, s)
            shift, rel = splat_series(u0, case["f"], s)
            assert abs((case["exact"][1] / case["first"][1] - 1.0) / rel - 1.0) < 20.0 * s * s
            if u0 != 0.0:
                assert abs((case["exact"][0] - case["first"][0]) / shift - 1.0) < 4.0 * s * s
            else:
                assert abs(case["exact"][0]) < 1e-9


@app.function
def test_splat_error_grows_off_axis_and_with_the_field_of_view():
    def error(fov, u0):
        c = splat_case(fov, u0, 0.1)
        return c["exact"][1] / c["first"][1] - 1.0, c["exact"][0] - c["first"][0]

    centre_60, centre_120 = error(60.0, 0.0), error(120.0, 0.0)
    edge_60, edge_120 = error(60.0, 320.0), error(120.0, 320.0)
    assert abs(centre_60[0] - centre_120[0]) < 1e-12 and abs(centre_60[1]) < 1e-9   # t = 0 for every lens
    assert centre_60[0] < edge_60[0] < edge_120[0]
    assert abs(edge_60[1] - edge_120[1]) < 0.05                                      # the shift depends on u0, not on f
    # Sigma points through the true projection: the centre lands within 0.01 px of the exact mean at the 120-degree edge.
    c = splat_case(120.0, 320.0, 0.1)
    assert abs(c["ut"][0] - c["exact"][0]) < 0.01 < abs(c["first"][0] - c["exact"][0])


@app.function
def test_monte_carlo_mean_error_is_the_standard_error():
    # 4,000 runs of N = 50 samples. The mean squared error has a relative standard error below
    # sqrt(2 / 4000) = 2.2 %; the tolerance 15 % is more than 6 of them (false failure below 1e-9).
    mu, cov, d, n, runs = np.zeros(3), np.diag([0.0025, 0.0025, 0.36]), 1.0, 50, 4000
    exact_mean, exact_cov = drive_moments(mu, cov, d)
    means = sample_drive(mu, cov, d, n * runs, seed=6)[:, :2].reshape(runs, n, 2).mean(axis=1)
    rms = math.sqrt(float(np.mean(np.sum((means - exact_mean[:2]) ** 2, axis=1))))
    assert abs(rms / mc_mean_error(exact_cov[:2, :2], n) - 1.0) < 0.15
    # The error that the runs show needs about n samples by samples_for_error (the measured rms is within 15 %).
    assert 0.7 * n < samples_for_error(exact_cov[:2, :2], rms) < 1.4 * n
    # samples_for_error rounds up: n samples reach the error, n - 1 samples do not.
    for error in (0.1, 0.0102, 3.6e-4):
        k = samples_for_error(exact_cov[:2, :2], error)
        assert mc_mean_error(exact_cov[:2, :2], k) <= error < mc_mean_error(exact_cov[:2, :2], k - 1)


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Grid integrals and closed forms only: no random numbers, no false failure.
    mean, cov, *_ = unscented_transform(lambda p: 2.0 * p + 1.0, np.zeros(1), np.eye(1), 2.0)
    assert abs(float(mean[0]) - 1.0) < 1e-12 and abs(float(cov[0, 0]) - 4.0) < 1e-12  # exact for a line (T1)
    assert abs((1.0 + 2.0 * 0.2) - 1.4) < 1e-12 and abs(1.2 ** 2 - 1.44) < 1e-12        # tangent of x^2 at 1
    assert abs(mc_mean_error(np.eye(2), 50) / mc_mean_error(np.eye(2), 5000) - 10.0) < 1e-12
    gaps = [range_moments(0.7, s, 1.0)[0] - ekf_range(0.7, s, 1.0)[0] for s in (0.2, 0.1)]
    assert 3.8 < gaps[0] / gaps[1] < 4.2
    for mu, sigma, b in [(-1.0, 0.5, 0.3), (0.0, 0.2, 1.0), (2.0, 1.0, 0.5)]:
        assert range_moments(mu, sigma, b)[0] > ekf_range(mu, sigma, b)[0]
    big = np.diag([0.05 ** 2, 0.05 ** 2, 1.0])
    assert drive_moments(np.zeros(3), big, 1.0)[0][0] < ekf_drive(np.zeros(3), big, 1.0)[0][0] < 1.0 + 1e-12
    _, ekf_cov = ekf_drive(np.zeros(3), big, 1.0)
    assert abs(ekf_cov[0, 0] - 0.05 ** 2) < 1e-15 and abs(ekf_cov[1, 1] - (0.05 ** 2 + 1.0)) < 1e-12
    small = [unscented_drive(np.zeros(3), np.diag([0.01, 0.01, s * s]), 1.0, 0.0)[0][:2]
             - drive_moments(np.zeros(3), np.diag([0.01, 0.01, s * s]), 1.0)[0][:2] for s in (0.2, 0.1)]
    assert 55.0 < np.linalg.norm(small[0]) / np.linalg.norm(small[1]) < 70.0
    _, weights = sigma_points(np.zeros(3), np.eye(3), 0.0)
    assert weights[0] == 0.0 and np.allclose(weights[1:], 1.0 / 6.0)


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

    # One color for each role, the same in every chapter (AUTHORING.md).
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    NEUTRAL = {"light": "#444444", "dark": "#cccccc"}
    return DATA, MODEL, NEUTRAL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # EKF linearization against Monte Carlo and the unscented transform

    A robot keeps its belief as one Gaussian, but its motion and its range sensor are nonlinear.
    The EKF pushes the belief through the tangent at the mean.
    Monte Carlo pushes random samples through the true function, and the unscented transform pushes a few chosen points.

    | Where this idea lives in the repository | File |
    |---|---|
    | EKF lesson, Freiburg sheet 07 | [`mobile_robotics/sheet07_ekf/`](../../mobile_robotics/sheet07_ekf/README.md) |
    | `prediction_step` with $G\Sigma G^\top$, `range_jacobian` with $H_t$ | [`mobile_robotics/sheet07_ekf/solution.py`](../../mobile_robotics/sheet07_ekf/solution.py) |
    | Monte Carlo check of the prediction | [`mobile_robotics/sheet07_ekf/tests/test_sheet07.py`](../../mobile_robotics/sheet07_ekf/tests/test_sheet07.py) |
    | EKF against UKF, `compute_sigma_points` | [`third_party/pora-exercises/ch12/ekf_ukf_range_bearing.ipynb`](https://github.com/StanfordASL/pora-exercises/blob/main/ch12/ekf_ukf_range_bearing.ipynb) |
    | Gaussian splatting draws each 3D Gaussian with $J W \Sigma W^\top J^\top$; Task 1 checks it against samples | [`integrations/vlsplat/README.md`](../../integrations/vlsplat/README.md), [`splat.py`](../../integrations/vlsplat/splat.py) |

    Notation: $f$ and $g$ are nonlinear functions. $G$ is their Jacobian at the mean, and $n$ is the size of the state.
    A prime on a pose value, such as $x'$ or $\mu'$, marks the value after the drive.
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
    ## 1. One reading: the tangent at the mean

    The filter keeps one Gaussian, but the range sensor is not linear. Which Gaussian should the reading get?
    A robot drives along a corridor. A beacon stands $b$ meters beside the corridor, at $x = 0$.
    The robot believes its position is $x \sim \mathcal{N}(\mu, \sigma^2)$. Its sensor reads the range $z = f(x) = \sqrt{x^2 + b^2}$.
    The EKF replaces $f$ by its tangent at $\mu$ (T2): $f(x) \approx f(\mu) + f'(\mu)\,(x - \mu)$.
    A line maps a Gaussian to a Gaussian (T1).
    So the mean of $z$ is $\mu_z \approx f(\mu)$, and its variance is $\sigma_z^2 \approx f'(\mu)^2\,\sigma^2$.
    Sheet 07 writes these as $\hat z = h(\bar\mu)$ and $H\bar\Sigma H^\top$ (deck `11-ekf` p9 and p18).

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    reading = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x &\sim \mathcal{N}\big(\note{m}{\tangle{mu}},\ \note{s}{\tangle{sig}}^2\big),"
                r"\quad f(x) = \sqrt{x^2 + \note{bb}{\tangle{b}}^2} \\"
                r"\mu_z &\approx f(\mu), \quad \sigma_z^2 \approx f'(\mu)^2\,\sigma^2"
                r"\end{aligned}"
            ),
            parameters={
                "mu": {"value": 0.6, "min_value": -3.0, "max_value": 3.0, "step": 0.05, "digits": 2, "color": STATE},
                "sig": {"value": 0.5, "min_value": 0.05, "max_value": 1.5, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "b": {"value": 0.5, "min_value": 0.1, "max_value": 3.0, "step": 0.05, "digits": 2, "color": MODEL},
            },
            notes={
                "m": "where the robot thinks it is",
                "s": "how unsure it is",
                "bb": "beacon distance from the corridor",
            },
            theme="light",
        )
    )
    return (reading,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, reading):
    _v, _v0 = reading.values, reading.committed_values
    _mu, _sig, _b = _v["mu"], _v["sig"], _v["b"]
    ekf_mean_1, ekf_std_1 = ekf_range(_mu, _sig, _b)
    true_mean_1, true_std_1 = range_moments(_mu, _sig, _b)
    curvature_term_1 = second_order_gap(_mu, _sig, _b)
    # sigma / f(mu): the curvature term is reliable only when this ratio is well below 1 (first derivation).
    spread_to_range_1 = _sig / ekf_mean_1
    _mass_below = ekf_mass_below(_mu, _sig, _b)
    n_samples_1 = 20_000
    _ys = sample_ranges(_mu, _sig, _b, n_samples_1, seed=1)

    # Left: the range curve, its tangent at mu, and the belief mu +- 2 sigma. The view always holds the beacon at x = 0.
    _xlo, _xhi = min(-0.5, _mu - 3.0 * _sig), max(0.5, _mu + 3.0 * _sig)
    _xs = np.linspace(_xlo, _xhi, 281)
    _ytop = 1.06 * max(float(beacon_range(_xlo, _b)), float(beacon_range(_xhi, _b)))
    _curve = [{"x": float(a), "y": float(c)} for a, c in zip(_xs, beacon_range(_xs, _b))]

    def _tangent(mu, b):
        return [{"x": a, "y": float(beacon_range(mu, b)) + beacon_slope(mu, b) * (a - mu)} for a in (_xlo, _xhi)]

    curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginRight: 12,
            x: { domain: [xlo, xhi], label: "robot position x [m]" },
            y: { domain: [0, ytop], label: "range f(x) [m]", grid: true },
            marks: [
                Plot.rect(band, { x1: "lo", x2: "hi", y1: "y1", y2: "y2", fill: "#b45b1b", fillOpacity: 0.25, clip: true }),
                Plot.ruleY([b], { stroke: "#6f5cbd", strokeDasharray: "2,3" }),
                Plot.line(curve, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(tangent, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.dot(means, { x: "x", y: "y", fill: "c", stroke: "white", r: 4 }),
            ],
            color: { type: "identity" },
        })
        """,
        variables={
            "curve": _curve,
            "tangent": _tangent(_mu, _b),
            "before": _tangent(_v0["mu"], _v0["b"]),
            "band": [{"lo": _mu - 2 * _sig, "hi": _mu + 2 * _sig, "y1": 0.0, "y2": _ytop}],
            "b": _b,
            "xlo": _xlo,
            "xhi": _xhi,
            "ytop": _ytop,
            "means": [{"x": _mu, "y": ekf_mean_1, "c": "#246bce"}, {"x": _mu, "y": true_mean_1, "c": "#222222"}],
        },
        width=450,
        height=300,
    )

    # Right: the histogram of the Monte Carlo ranges, the exact mean +- 2 std and the EKF mean +- 2 std.
    # When the samples reach the shortest range b, the view starts below b: a gray band holds the impossible ranges.
    # The band shows the EKF tail down to 2.5 std, with a width of 6 % to 20 % of the samples' span.
    # Far from the beacon the view starts at the lowest samples, and b is out of view.
    _hi = max(float(np.quantile(_ys, 0.995)), ekf_mean_1 + 3.0 * ekf_std_1, true_mean_1 + 3.0 * true_std_1)
    _qlo = float(np.quantile(_ys, 0.005))
    _near = _qlo - _b < 0.25 * (_hi - _qlo)
    if _near:
        _tail = _b - (ekf_mean_1 - 2.5 * ekf_std_1)
        _lo = _b - max(0.06 * (_hi - _b), min(0.2 * (_hi - _b), _tail))
    else:
        _lo = min(_qlo, ekf_mean_1 - 2.5 * ekf_std_1) - 0.05 * (_hi - _qlo)
    _counts, _edges = np.histogram(_ys, bins=48, range=(_b if _near else _lo, _hi))
    _dens = _counts / (n_samples_1 * (_edges[1] - _edges[0]))
    _hmax = float(_dens.max())
    _bins = [{"x0": float(a), "x1": float(c), "density": float(h)} for a, c, h in zip(_edges[:-1], _edges[1:], _dens)]
    _gx = np.linspace(_lo, _hi, 241)
    _ekf_line = []
    if ekf_std_1 > 1e-3 * (_hi - _lo):
        _ekf_line = [{"x": float(a), "y": float(c)} for a, c in zip(_gx, gaussian_pdf(_gx, ekf_mean_1, ekf_std_1 ** 2))]
    _bars = [
        {"m": true_mean_1, "lo": true_mean_1 - 2 * true_std_1, "hi": true_mean_1 + 2 * true_std_1,
         "y": 1.14 * _hmax, "c": "#222222", "label": "true"},
        {"m": ekf_mean_1, "lo": ekf_mean_1 - 2 * ekf_std_1, "hi": ekf_mean_1 + 2 * ekf_std_1,
         "y": 1.28 * _hmax, "c": "#246bce", "label": "EKF"},
    ]
    histogram_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 44, marginRight: 12,
            x: { domain: xdom, label: "range z [m]" },
            y: { domain: [0, ytop], label: "density", grid: true },
            marks: [
                Plot.rect(impossible, { x1: "lo", x2: "hi", y1: "y1", y2: "y2", fill: "#888888", fillOpacity: 0.2, clip: true }),
                Plot.ruleY([0]),
                Plot.rectY(bins, { x1: "x0", x2: "x1", y: "density", fill: "#147a68", fillOpacity: 0.4 }),
                Plot.line(ekf, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.ruleY(bars, { y: "y", x1: "lo", x2: "hi", stroke: "c", strokeWidth: 3, clip: true }),
                Plot.dot(bars, { x: "m", y: "y", fill: "c", r: 4.5, clip: true }),
                Plot.text(bars, { x: "hi", y: "y", text: "label", fill: "c", dx: 6, textAnchor: "start", fontSize: 12 }),
            ],
            color: { type: "identity" },
        })
        """,
        variables={
            "bins": _bins,
            "ekf": _ekf_line,
            "bars": _bars,
            "impossible": [{"lo": _lo, "hi": _b, "y1": 0.0, "y2": 1.4 * _hmax}] if _near else [],
            "xdom": [_lo, _lo + 1.18 * (_hi - _lo)],
            "ytop": 1.4 * _hmax,
        },
        width=450,
        height=300,
    )
    if ekf_std_1 == 0.0:
        _impossible = "The EKF puts all its mass at the shortest range $b$."
    else:
        _impossible = (f"No position gives a range below $b$. The EKF Gaussian puts {100.0 * _mass_below:.1f} % of its mass there"
                       + (" (gray band)." if _near else "."))
    mo.vstack(
        [
            reading,
            mo.hstack([curve_plot, histogram_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the range $f(x)$ (black), its tangent at $\mu$ (blue) and the belief $\mu \pm 2\sigma$ (light orange band).
                The purple dotted line is the shortest range $b$. The dashed gray line is the tangent before your last drag.
                The blue dot is the EKF prediction $f(\mu) = {ekf_mean_1:.3f}$ m. The black dot is the true mean ${true_mean_1:.3f}$ m.
                Right: {n_samples_1:,} Monte Carlo ranges $z$ (teal), the true mean $\pm 2$ std (black) and the EKF mean $\pm 2$ std (blue).
                The blue curve is the Gaussian that the EKF believes in. {_impossible}
                """
            ),
        ],
        gap=0.6,
    )
    return curvature_term_1, ekf_mean_1, ekf_std_1, spread_to_range_1, true_mean_1, true_std_1


@app.cell(hide_code=True)
def _(curvature_term_1, ekf_mean_1, ekf_std_1, mo, spread_to_range_1, true_mean_1, true_std_1):
    _gap = max(true_mean_1 - ekf_mean_1, 1e-300)
    mo.md(rf"""
    **Analogy.** Stand next to a lamp post. One step left or one step right: the distance grows either way.
    The tangent at your feet is flat, so it predicts no change at all.

    **Do.** Predict first, then drag to check:

    1. Drag $\mu$ to 0, beside the beacon. What spread does the EKF give the range?
    2. Set $\sigma$ to 0.2, then halve it to 0.1. Does the gap below halve, or shrink to a quarter?
    3. Keep $\mu = 0$ and drag $b$ from 3 down to 0.1. When does the EKF mean miss most?

    **Observe.** The EKF predicts ${ekf_mean_1:.3f}$ m, and the true mean is ${true_mean_1:.3f}$ m.
    So the EKF misses by ${tex_number(_gap)}$ m.
    The curvature term $\tfrac12 f''(\mu)\,\sigma^2 = {tex_number(curvature_term_1)}$ m gives {100.0 * curvature_term_1 / _gap:.0f} % of this gap.
    The term is reliable only for $\sigma$ well below $f(\mu) = \sqrt{{\mu^2 + b^2}}$, the range at the mean.
    Here $\sigma / f(\mu) = {spread_to_range_1:.2f}$.
    The EKF spread is ${ekf_std_1:.3f}$ m, and the true spread is ${true_std_1:.3f}$ m.
    The curve bends up on both sides of every tangent. So the EKF range is always too short here.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_reading = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_reading])
    return (check_reading,)


@app.cell(hide_code=True)
def _(check_reading, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_reading.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. One move: the banana and $G\Sigma G^\top$

    A move is nonlinear too: an unsure heading bends the drive into an arc. Does the tangent of section 1 still serve?
    Now the robot starts at the origin and faces along $x$. Its pose $(x, y, \theta)$ has the covariance
    $\Sigma = \operatorname{diag}(\sigma_p^2, \sigma_p^2, \sigma_\theta^2)$, with the position spread $\sigma_p$.
    It drives $d$ meters: $g(x, y, \theta) = (x + d\cos\theta,\ y + d\sin\theta,\ \theta)$.
    This is the odometry model of sheet 07 without turns. Its Jacobian at the mean is

    $$G = \begin{pmatrix} 1 & 0 & -d\sin\mu_\theta \\ 0 & 1 & d\cos\mu_\theta \\ 0 & 0 & 1 \end{pmatrix}.$$

    The moved pose $(x', y', \theta')$ has the true mean $\mu'$ and the true covariance $\Sigma'$.
    The EKF uses the tangent (T2) and the linear rule (T1): $\mu' \approx g(\mu)$ and $\Sigma' \approx G\Sigma G^\top$.
    Sources: deck `11-ekf` p18, sheet 07 Ex 2.
    Both sources also add the motion noise $Q_t$. This notebook sets $Q_t = 0$ to show the linearization alone.
    At $\mu_\theta = 0$ the heading column of $G$ is $(0, d, 1)$. So the EKF moves a heading error only sideways, along $y'$.
    The formula shows $\operatorname{Cov}[p']$, the block of $\Sigma'$ for the position $p' = (x', y')$.
    A camera takes the same step. Gaussian splatting draws a 3D Gaussian on the image with $J\,W\,\Sigma\,W^\top J^\top$.
    The derivation "a camera draws a 3D Gaussian with the same tangent" measures the error of that step.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    motion = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\mu' &\approx g(\mu) = \big(\note{dd}{\tangle{d}},\ 0,\ 0\big) \\"
                r"\Sigma' &\approx G\,\Sigma\,G^\top \\"
                r"\operatorname{Cov}[p'] &\approx \begin{pmatrix} \tangle{sxy}^2 & 0 \\"
                r" 0 & \note{sx}{\tangle{sxy}}^2 + \tangle{d}^2 \cdot \note{st}{\tangle{sth}}^2 \end{pmatrix}"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": 1.0, "min_value": 0.2, "max_value": 2.0, "step": 0.05, "digits": 2, "color": MODEL},
                "sxy": {"value": 0.05, "min_value": 0.01, "max_value": 0.5, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "sth": {"value": 0.6, "min_value": 0.02, "max_value": 1.5, "step": 0.02, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "dd": "drive length in meters",
                "sx": "start position spread",
                "st": "heading spread in radians",
            },
            theme="light",
        )
    )
    return (motion,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, motion):
    _v, _v0 = motion.values, motion.committed_values
    _mu = np.zeros(3)

    def _pose_cov(v):
        return np.diag([v["sxy"] ** 2, v["sxy"] ** 2, v["sth"] ** 2])

    ekf_mean_2, ekf_cov_2 = ekf_drive(_mu, _pose_cov(_v), _v["d"])
    true_mean_2, true_cov_2 = drive_moments(_mu, _pose_cov(_v), _v["d"])
    nees_ekf_2 = mean_nees(ekf_mean_2[:2], ekf_cov_2[:2, :2], true_mean_2[:2], true_cov_2[:2, :2])
    consistent_2 = mean_nees(true_mean_2[:2], true_cov_2[:2, :2], true_mean_2[:2], true_cov_2[:2, :2])
    _p = 0.95
    _n_cloud = 1500
    _cloud = sample_drive(_mu, _pose_cov(_v), _v["d"], _n_cloud, seed=2)[:, :2]
    _before_mean, _before_cov = ekf_drive(_mu, _pose_cov(_v0), _v0["d"])

    def _ring(center, cov):
        return [{"x": float(a), "y": float(c)} for a, c in ellipse_points(center[:2], cov[:2, :2], _p)]

    # Equal scales on both axes: both spans are 2.75 d + 6 sigma_p. The view holds the start and the whole circle.
    _pad = 3.0 * _v["sxy"]
    _t = np.linspace(-math.pi, math.pi, 181)
    banana_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 48, marginRight: 14, marginTop: 18, marginBottom: 40,
            x: { domain: xdom, label: "x' [m]", grid: true },
            y: { domain: ydom, label: "y' [m]", grid: true },
            marks: [
                Plot.line(arc, { x: "x", y: "y", stroke: "#6f5cbd", strokeDasharray: "3,4", strokeWidth: 1.2 }),
                Plot.dot(cloud, { x: "x", y: "y", fill: "#147a68", fillOpacity: 0.35, r: 1.4 }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(truth, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2, clip: true }),
                Plot.line(ekf, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.dot([{x: 0, y: 0}], { x: "x", y: "y", stroke: "#222222", r: 4 }),
                Plot.dot(means, { x: "x", y: "y", fill: "c", stroke: "white", symbol: "diamond", r: 6 }),
                Plot.dot([truemean], { x: "x", y: "y", stroke: "#222222", strokeWidth: 2, symbol: "diamond", r: 9 }),
            ],
            color: { type: "identity" },
        })
        """,
        variables={
            "truemean": {"x": float(true_mean_2[0]), "y": float(true_mean_2[1])},
            "xdom": [-1.1 * _v["d"] - _pad, 1.65 * _v["d"] + _pad],
            "ydom": [-1.375 * _v["d"] - _pad, 1.375 * _v["d"] + _pad],
            "arc": [{"x": float(_v["d"] * math.cos(a)), "y": float(_v["d"] * math.sin(a))} for a in _t],
            "cloud": [{"x": float(a), "y": float(c)} for a, c in _cloud],
            "truth": _ring(true_mean_2, true_cov_2),
            "ekf": _ring(ekf_mean_2, ekf_cov_2),
            "before": _ring(_before_mean, _before_cov),
            "means": [{"x": float(ekf_mean_2[0]), "y": float(ekf_mean_2[1]), "c": "#246bce"}],
        },
        width=440,
        height=444,
    )
    _ekf_std, _true_std = np.sqrt(np.diag(ekf_cov_2)), np.sqrt(np.diag(true_cov_2))
    _table = mo.md(
        rf"""
        | Position after the drive | EKF | true |
        |---|---:|---:|
        | mean $x'$ [m] | {ekf_mean_2[0]:.3f} | {true_mean_2[0]:.3f} |
        | std $x'$ [m] | {_ekf_std[0]:.3f} | {_true_std[0]:.3f} |
        | std $y'$ [m] | {_ekf_std[1]:.3f} | {_true_std[1]:.3f} |
        | mean NEES | {nees_ekf_2:.2f} | {consistent_2:.0f} |
        """
    )
    mo.vstack(
        [
            motion,
            mo.hstack([banana_plot, _table], justify="start", gap=1.5),
            mo.md(
                rf"""
                Teal: {_n_cloud:,} Monte Carlo end positions. Black: the true mean (open diamond) and the {_p:.0%} ellipse of the true covariance.
                Blue: the EKF mean (diamond) and its {_p:.0%} ellipse. The open circle is the start.
                The purple dashed circle has radius $d$ around the start. The dashed gray ellipse is the EKF before your last drag.
                The mean NEES averages the squared error in units of the claimed covariance.
                A consistent estimate scores {consistent_2:.0f}, the dimension of the position.
                """
            ),
        ],
        gap=0.6,
    )
    return consistent_2, ekf_cov_2, ekf_mean_2, nees_ekf_2, true_cov_2, true_mean_2


@app.cell(hide_code=True)
def _(consistent_2, ekf_cov_2, ekf_mean_2, mo, nees_ekf_2, true_cov_2, true_mean_2):
    mo.md(rf"""
    **Analogy.** Walk one meter with your eyes closed, after a shaky first turn.
    With a perfectly known start, all your end points lie on a circle around it.
    The EKF replaces that arc by its straight tangent at the far end. So the EKF mean stays on the circle.

    **Do.** Predict first, then drag to check:

    1. Make $\sigma_\theta$ small, about 0.1 rad. Does the blue ellipse match the black one?
    2. Drag $\sigma_\theta$ to 1.2 rad. Is the true mean ahead of the EKF mean, or behind it?
    3. Raise $\sigma_p$ to 0.4 m. Does the mean NEES of the EKF move towards ${consistent_2:.0f}$?

    **Observe.** The EKF mean sits on the circle, at $x' = {ekf_mean_2[0]:.3f}$ m. The true mean sits inside the bend, at ${true_mean_2[0]:.3f}$ m.
    Along the drive the EKF claims a spread of ${math.sqrt(ekf_cov_2[0, 0]):.3f}$ m. The true spread is ${math.sqrt(true_cov_2[0, 0]):.3f}$ m.
    Call the EKF estimate of the position $\mathcal{{N}}(m, P)$.
    Its mean NEES $\mathbb{{E}}[(p' - m)^\top P^{{-1}} (p' - m)]$ is ${nees_ekf_2:.2f}$.
    A consistent estimate scores ${consistent_2:.0f}$, the dimension of $p'$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_drive = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_drive])
    return (check_drive,)


@app.cell(hide_code=True)
def _(check_drive, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_drive.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Sigma points: the unscented transform

    The tangent misses the bend in sections 1 and 2. Can a few well-chosen points do better than one tangent?
    The unscented transform does not linearize. It picks $2n + 1$ sigma points:
    the mean $\mu$, and $\mu \pm$ each column of $\sqrt{(n + \lambda)\Sigma}$.
    Each point goes through the true $g$. The weighted mean and covariance of the images give the new Gaussian.
    Here $n = 3$: the pose $(x, y, \theta)$ (Thrun, Burgard and Fox, Probabilistic Robotics, section 3.4).
    Julier and Uhlmann (1997) choose $n + \lambda = 3$: then the points match the fourth moment of a Gaussian (T4).
    Monte Carlo does the same with $N$ random samples and equal weights.
    Its typical error shrinks like $1/\sqrt{N}$ (Owen 2013, *Monte Carlo theory, methods and examples*, chapter 2).
    This section reuses the drive and the spreads of section 2. Press Reset under the section 2 formula to start from its defaults.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, NEUTRAL, TangleLatex, WEIGHT, mo):
    unscented = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{sigma points}\quad & \mu,\ \ \mu \pm \Big(\sqrt{(\note{nn}{3} + \note{lm}{\tangle{lam}})\,\Sigma}\,\Big)_i \\"
                r"\text{weights}\quad & w_0 = \frac{\tangle{lam}}{3 + \tangle{lam}},\quad w_i = \frac{1}{2\,(3 + \tangle{lam})} \\"
                r"\text{Monte Carlo}\quad & \log_{10} N \approx \note{kk}{\tangle{k}}"
                r"\end{aligned}"
            ),
            parameters={
                "lam": {"value": 2.0, "min_value": -2.0, "max_value": 10.0, "step": 0.1, "digits": 1, "color": WEIGHT},
                "k": {"value": 0.85, "min_value": 0.85, "max_value": 4.3, "step": 0.05, "digits": 2, "color": DATA},
            },
            notes={
                "nn": {"text": "state size n: x, y, heading", "color": NEUTRAL},
                "lm": "spreads the points, sets the weights",
                "kk": "N is ten to this power, rounded",
            },
            theme="light",
        )
    )
    return (unscented,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, motion, unscented):
    _s = motion.values
    _u, _u0 = unscented.values, unscented.committed_values
    _mu = np.zeros(3)
    _cov = np.diag([_s["sxy"] ** 2, _s["sxy"] ** 2, _s["sth"] ** 2])
    _d = _s["d"]
    spreads_3 = {"d": _d, "sp": _s["sxy"], "sth": _s["sth"]}
    lam_3 = _u["lam"]
    n_mc_3 = int(round(10.0 ** _u["k"]))
    true_mean_3, true_cov_3 = drive_moments(_mu, _cov, _d)
    ekf_mean_3, ekf_cov_3 = ekf_drive(_mu, _cov, _d)
    ut_mean_3, ut_cov_3, _images, ut_weights_3 = unscented_drive(_mu, _cov, _d, lam_3)
    _mc = sample_drive(_mu, _cov, _d, n_mc_3, seed=3)
    mc_mean_3, mc_cov_3 = sample_moments(_mc)

    def _gap(mean):
        return float(np.linalg.norm(mean[:2] - true_mean_3[:2]))

    def _nees(mean, cov):
        return mean_nees(mean[:2], cov[:2, :2], true_mean_3[:2], true_cov_3[:2, :2])

    gaps_3 = {"ekf": _gap(ekf_mean_3), "ut": _gap(ut_mean_3), "mc": _gap(mc_mean_3),
              "mc_rms": mc_mean_error(true_cov_3[:2, :2], n_mc_3)}
    nees_3 = {"ekf": _nees(ekf_mean_3, ekf_cov_3), "ut": _nees(ut_mean_3, ut_cov_3), "mc": _nees(mc_mean_3, mc_cov_3),
              "true": _nees(true_mean_3, true_cov_3)}
    n_match_3 = samples_for_error(true_cov_3[:2, :2], gaps_3["ut"])
    _lams = np.linspace(-2.0, 10.0, 121)
    _curve = ut_gap_curve(_mu, _cov, _d, _lams)
    best_lam_3 = float(_lams[int(np.argmin(_curve))])
    _p = 0.95

    def _ring(center, cov):
        return [{"x": float(a), "y": float(c)} for a, c in ellipse_points(center[:2], cov[:2, :2], _p)]

    _ut_before = unscented_drive(_mu, _cov, _d, _u0["lam"])
    _wmax = float(np.max(np.abs(ut_weights_3)))
    # The 2n outer sigma points: dot size shows the weight. The radius is at most 6 px, so the four position points stay
    # apart at lambda = 0 with the default spreads (10.7 px from g(mu)). The center point maps to g(mu), the EKF mean.
    # It is a circle of fixed size around the EKF diamond. Light fill: weight > 0. No fill: weight <= 0.
    # Order: center circle, MC and UT means, true mean, outer points, EKF mean. By default the image of the sigma point
    # with x = -sqrt(5) sigma_p lies 5 px from the UT mean: drawn above the means, it stays visible. The EKF diamond stays
    # whole on top of the outer points.
    _points = [{"x": float(a[0]), "y": float(a[1]), "r": 3.0 + 3.0 * abs(float(w)) / _wmax}
               for a, w in zip(_images[1:], ut_weights_3[1:])]
    _w0 = float(ut_weights_3[0])
    _means = [{"x": float(m[0]), "y": float(m[1]), "c": c} for m, c in [(mc_mean_3, "#147a68"), (ut_mean_3, "#a23b78")]]
    _pad = 3.0 * _s["sxy"]
    _t = np.linspace(-math.pi, math.pi, 181)
    _max_shown = 1500
    _n_shown = min(n_mc_3, _max_shown)
    _drawn = f" ({_n_shown:,} drawn)" if n_mc_3 > _max_shown else ""
    ut_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 48, marginRight: 14, marginTop: 18, marginBottom: 40,
            x: { domain: xdom, label: "x' [m]", grid: true },
            y: { domain: ydom, label: "y' [m]", grid: true },
            marks: [
                Plot.line(arc, { x: "x", y: "y", stroke: "#6f5cbd", strokeDasharray: "3,4", strokeWidth: 1.2 }),
                Plot.dot(cloud, { x: "x", y: "y", fill: "#147a68", fillOpacity: dotop, r: dotr }),
                Plot.line(mc, { x: "x", y: "y", stroke: "#147a68", strokeWidth: 1.5, clip: true }),
                Plot.line(truth, { x: "x", y: "y", stroke: "#222222", strokeWidth: 2, clip: true }),
                Plot.line(ekf, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 1.5, strokeDasharray: "6,4", clip: true }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(ut, { x: "x", y: "y", stroke: "#a23b78", strokeWidth: 2.5, clip: true }),
                Plot.dot([center], { x: "x", y: "y", r: 16, fill: centerfill, fillOpacity: 0.3, stroke: "#a23b78", strokeWidth: 2, clip: true }),
                Plot.dot(means, { x: "x", y: "y", fill: "c", stroke: "white", symbol: "diamond", r: 6, clip: true }),
                Plot.dot([truemean], { x: "x", y: "y", stroke: "#222222", strokeWidth: 2, symbol: "diamond", r: 9, clip: true }),
                Plot.dot(points, { x: "x", y: "y", r: "r", fill: "#a23b78", stroke: "white", strokeWidth: 1 }),
                Plot.dot([ekfmean], { x: "x", y: "y", fill: "#246bce", stroke: "white", symbol: "diamond", r: 6, clip: true }),
            ],
            r: { type: "identity" },
            color: { type: "identity" },
        })
        """,
        variables={
            "xdom": [-1.1 * _d - _pad, 1.65 * _d + _pad],
            "ydom": [-1.375 * _d - _pad, 1.375 * _d + _pad],
            "arc": [{"x": float(_d * math.cos(a)), "y": float(_d * math.sin(a))} for a in _t],
            "cloud": [{"x": float(a), "y": float(c)} for a, c in _mc[:_n_shown, :2]],
            "dotr": 3.0 if n_mc_3 < 100 else 1.4,
            "dotop": 0.8 if n_mc_3 < 100 else 0.45,
            "center": {"x": float(_images[0][0]), "y": float(_images[0][1])},
            "centerfill": "#a23b78" if _w0 > 0.0 else "none",
            "mc": _ring(mc_mean_3, mc_cov_3),
            "truth": _ring(true_mean_3, true_cov_3),
            "ekf": _ring(ekf_mean_3, ekf_cov_3),
            "ut": _ring(ut_mean_3, ut_cov_3),
            "before": _ring(_ut_before[0], _ut_before[1]),
            "points": _points,
            "means": _means,
            "truemean": {"x": float(true_mean_3[0]), "y": float(true_mean_3[1])},
            "ekfmean": {"x": float(ekf_mean_3[0]), "y": float(ekf_mean_3[1])},
        },
        width=440,
        height=444,
    )
    # Log scale: the gaps span several powers of ten. Values below the floor sit at the floor.
    _top = 2.0 * max(gaps_3["ekf"], gaps_3["mc_rms"], float(_curve.max()))
    _floor = max(1e-7, 0.5 * float(_curve.min()), 1e-6 * _top)
    _ticks = [10.0 ** e for e in range(-7, 2) if _floor <= 10.0 ** e <= _top]
    gap_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 56, marginRight: 14,
            x: { domain: [-2, 10], label: "λ" },
            y: { type: "log", domain: [floor, top], ticks: yticks, tickFormat: "~g", label: "gap of the mean [m], log scale", grid: true },
            marks: [
                Plot.ruleY([ekf], { stroke: "#246bce", strokeDasharray: "6,4", strokeWidth: 1.5 }),
                Plot.ruleY([mc], { stroke: "#147a68", strokeDasharray: "6,4", strokeWidth: 1.5 }),
                Plot.text([{x: 4, y: ekf, t: ekflabel}], { x: "x", y: "y", text: "t", fill: "#246bce", dy: ekfdy, textAnchor: "middle" }),
                Plot.text([{x: 10, y: mc, t: mclabel}], { x: "x", y: "y", text: "t", fill: "#147a68", dy: mcdy, textAnchor: "end" }),
                Plot.line(curve, { x: "lam", y: "gap", stroke: "#a23b78", strokeWidth: 2, clip: true }),
                Plot.dot([now], { x: "lam", y: "gap", fill: "#a23b78", r: 5, clip: true }),
            ],
        })
        """,
        variables={
            "curve": [{"lam": float(a), "gap": max(float(c), _floor)} for a, c in zip(_lams, _curve)],
            "now": {"lam": lam_3, "gap": max(gaps_3["ut"], _floor)},
            "ekf": gaps_3["ekf"],
            "mc": gaps_3["mc_rms"],
            "mclabel": f"Monte Carlo, N = {n_mc_3:,} (typical)",
            # The label sits in the middle, away from the tick labels, and carries the value of the line.
            "ekflabel": f"EKF: {gaps_3['ekf']:.3g} m",
            # Each label sits on the outer side of its line, so the two labels never cover the other line.
            "ekfdy": 12 if gaps_3["mc_rms"] > gaps_3["ekf"] else -7,
            "mcdy": -7 if gaps_3["mc_rms"] > gaps_3["ekf"] else 12,
            "top": _top,
            "floor": _floor,
            "yticks": _ticks,
        },
        width=440,
        height=280,
    )
    _table = mo.md(
        rf"""
        | Position after the drive | EKF | UT | Monte Carlo | true |
        |---|---:|---:|---:|---:|
        | evaluations of $g$ | 1 and $G$ | {len(ut_weights_3)} | {n_mc_3:,} | closed form |
        | mean $x'$ [m] | {ekf_mean_3[0]:.3f} | {ut_mean_3[0]:.3f} | {mc_mean_3[0]:.3f} | {true_mean_3[0]:.3f} |
        | std $x'$ [m] | {math.sqrt(ekf_cov_3[0, 0]):.3f} | {math.sqrt(ut_cov_3[0, 0]):.3f} | {math.sqrt(mc_cov_3[0, 0]):.3f} | {math.sqrt(true_cov_3[0, 0]):.3f} |
        | std $y'$ [m] | {math.sqrt(ekf_cov_3[1, 1]):.3f} | {math.sqrt(ut_cov_3[1, 1]):.3f} | {math.sqrt(mc_cov_3[1, 1]):.3f} | {math.sqrt(true_cov_3[1, 1]):.3f} |
        | mean NEES | {nees_3["ekf"]:.2f} | {nees_3["ut"]:.2f} | {nees_3["mc"]:.2f} | {nees_3["true"]:.0f} |
        """
    )
    mo.vstack(
        [
            unscented,
            mo.hstack([ut_plot, mo.vstack([gap_plot, _table], gap=0.4)], justify="start", gap=1),
            mo.md(
                rf"""
                The drive comes from section 2: $d = {_d:.2f}$ m, $\sigma_p = {_s["sxy"]:.2f}$ m and $\sigma_\theta = {_s["sth"]:.2f}$ rad.
                Magenta: the images of the {len(ut_weights_3)} sigma points, the UT mean (diamond) and the UT {_p:.0%} ellipse.
                The big circle around the blue diamond is the center sigma point: its image $g(\mu)$ is the EKF mean.
                A light fill marks a positive center weight. No fill marks a weight of zero or below.
                The size of the other {len(ut_weights_3) - 1} dots shows their weight.
                Teal: one run of {n_mc_3:,} Monte Carlo samples{_drawn}, their mean and their ellipse.
                Black: the true mean (open diamond) and ellipse. Blue: the EKF mean and its dashed ellipse.
                The dashed gray ellipse is the UT before your last drag.
                Right: the gap between the UT mean and the true mean for each $\lambda$.
                """
            ),
        ],
        gap=0.6,
    )
    return best_lam_3, gaps_3, lam_3, n_match_3, n_mc_3, nees_3, spreads_3, ut_weights_3


@app.cell(hide_code=True)
def _(best_lam_3, gaps_3, lam_3, mo, n_match_3, n_mc_3, nees_3, spreads_3, ut_weights_3):
    if n_match_3 < 1_000_000:
        _match = f"{n_match_3:,}"
    else:
        _exponent = int(math.floor(math.log10(n_match_3)))
        _match = rf"${n_match_3 / 10 ** _exponent:.1f} \times 10^{{{_exponent}}}$"
    _n = len(ut_weights_3)
    mo.md(rf"""
    **Analogy.** A cook tastes a soup at a few chosen spots, not at one spot only.
    The chosen spots sit at fixed distances around the center. Their weighted average usually beats the same number of random sips.

    **Do.** Predict first, then drag to check:

    1. Set $\lambda$ to 0. Which sigma point loses its weight?
    2. Predict the $\lambda$ with the smallest gap from the rule $n + \lambda = 3$. Then read the dip in the right plot.
    3. Raise $\log_{{10}} N$ to its maximum. Do that many random samples beat the {_n} sigma points at $\lambda = 0$?
       Then drag $\sigma_\theta$ in section 2 to 1.2 rad and compare again.

    **Observe.** Now $n + \lambda = {3 + lam_3:.1f}$, with $w_0 = {ut_weights_3[0]:.3f}$ and $w_i = {ut_weights_3[1]:.3f}$.
    With {_n} evaluations of $g$, the UT mean misses the true mean by ${tex_number(gaps_3["ut"])}$ m.
    The EKF misses by ${tex_number(gaps_3["ekf"])}$ m.
    The smallest UT gap lies at $\lambda = {best_lam_3:.1f}$. The rule $n + \lambda = 3$ removes the $\sigma_\theta^4$ term of the gap only.
    The $\sigma_\theta^6$ term moves the dip to about $\lambda = -\sigma_\theta^2/5 = {tex_number(-spreads_3["sth"] ** 2 / 5.0)}$.

    This run of {n_mc_3:,} Monte Carlo samples misses by ${tex_number(gaps_3["mc"])}$ m. A typical run misses by ${tex_number(gaps_3["mc_rms"])}$ m.
    Ten times more samples divide the typical gap by $\sqrt{{10}} = {math.sqrt(10.0):.2f}$, so the teal line drops in equal steps.
    A typical run needs {_match} samples to miss as little as the UT.
    With $n + \lambda = 3$ the UT gap grows like $\sigma_\theta^6$ for a small heading spread.
    For any other $\lambda$ it grows like $\sigma_\theta^4$.
    The typical Monte Carlo gap grows at most like $\sigma_\theta$. So a large heading spread costs the UT its edge.
    The mean NEES is ${nees_3["ut"]:.2f}$ for the UT and ${nees_3["ekf"]:.2f}$ for the EKF.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_sigma = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_sigma])
    return (check_sigma,)


@app.cell(hide_code=True)
def _(check_sigma, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_sigma.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _cam = splat_setup()
    _size, _depth, _width, _wide = _cam["size"], _cam["depth"], _cam["width"], max(_cam["lenses"])
    _splat_rows = []
    for _fov in _cam["lenses"]:
        for _where, _u0 in [("image centre", 0.0), ("image edge", 0.5 * _width)]:
            _c = splat_case(_fov, _u0, _size, _depth, _width)
            _splat_rows.append(
                f"| {_fov:.0f}° lens, {_where} | {_u0:.0f} | {math.degrees(math.atan(_c['t'])):.0f}° | {_c['first'][1]:.2f} "
                f"| {_c['exact'][1]:.2f} | {100.0 * (1.0 - _c['first'][1] / _c['exact'][1]):.2f} % | {round(_c['exact'][0] - _c['first'][0], 2) + 0.0:.2f} |"
            )
    _splat_table = ("\n" + " " * 12).join(_splat_rows)  # the indent of the text below, so mo.md can dedent it
    _edge = splat_case(_wide, 0.5 * _width, _size, _depth, _width)
    _tail = 0.5 * math.erfc(_depth / (_size * math.sqrt(2.0)))
    mo.accordion(
        {
            "Derivation: the EKF mean misses half the curvature times the variance": mo.md(r"""
            Why go to second order? The tangent keeps the first order only (T2). The next term shows what it drops.
            Expand $f$ to second order around $\mu$:

            $$f(x) \approx f(\mu) + f'(\mu)(x - \mu) + \tfrac12 f''(\mu)(x - \mu)^2.$$

            Take the mean term by term (T3). $\mathbb{E}[x - \mu] = 0$ and $\mathbb{E}[(x - \mu)^2] = \sigma^2$ (T4), so

            $$\mathbb{E}[f(x)] \approx f(\mu) + \tfrac12 f''(\mu)\,\sigma^2.$$

            This is the bias term of the second-order filter (Gelb, *Applied Optimal Estimation*, 1974, chapter 6).
            The EKF keeps the first two terms only. Its mean is $f(\mu)$, and its variance is $f'(\mu)^2\sigma^2$.
            For the range, $f''(x) = b^2/(x^2 + b^2)^{3/2} > 0$.

            The next term of the series is $\tfrac18 f^{(4)}(\mu)\,\sigma^4$, because $\mathbb{E}[(x - \mu)^4] = 3\sigma^4$.
            For the range this term is

            $$-\tfrac34\,\big(b^2 - 4\mu^2\big)\,\frac{\sigma^2}{f(\mu)^4} \ \text{times the curvature term, and at most}\ \frac{3\sigma^2}{f(\mu)^2} \ \text{times it.}$$

            So the curvature term is reliable only for $\sigma \ll f(\mu) = \sqrt{\mu^2 + b^2}$. Beside the beacon this means $\sigma \ll b$.
            Far from the beacon, the tail of the belief can still reach $x = 0$.
            Around $x = 0$ the range folds like $|x|$, and the series at $\mu$ does not see this fold.
            At $\mu = 0$ and $\sigma \ll b$ the gap is about $\sigma^2/(2b)$: it grows like $\sigma^2$ and like $1/b$.
            For $b \ll \sigma$ it levels off near $\sigma\sqrt{2/\pi}$, because $|x| \le f(x) \le |x| + b$ and $\mathbb{E}|x| = \sigma\sqrt{2/\pi}$.
            So the gap $\mathbb{E}[f(x)] - b$ lies between $\sigma\sqrt{2/\pi} - b$ and $\sigma\sqrt{2/\pi}$.

            Tests: `test_mean_gap_is_half_the_curvature_times_the_variance` and `test_the_next_term_needs_a_spread_below_the_range`
            check the series against a grid integral. `test_beside_the_beacon_the_gap_lies_within_b_below_sigma_sqrt_2_over_pi` checks both bounds.
            `test_the_ekf_range_is_always_too_short` checks Jensen's inequality.
            """),
            "Derivation: the true moments of the drive": mo.md(r"""
            Why the characteristic function? It gives the means of $\cos\theta$ and $\sin\theta$ in one step.
            For $\theta \sim \mathcal{N}(m, \sigma_\theta^2)$ the characteristic function gives $\mathbb{E}[e^{i\theta}] = e^{im - \sigma_\theta^2/2}$.
            Its real and imaginary parts give

            $$\mathbb{E}[\cos\theta] = e^{-\sigma_\theta^2/2}\cos m, \qquad \mathbb{E}[\sin\theta] = e^{-\sigma_\theta^2/2}\sin m.$$

            The same rule for $2\theta$ gives $\mathbb{E}[\cos^2\theta] = \tfrac12\big(1 + e^{-2\sigma_\theta^2}\cos 2m\big)$. At $m = 0$:

            $$\operatorname{Var}[x'] = \sigma_p^2 + \tfrac{d^2}{2}\big(1 - e^{-\sigma_\theta^2}\big)^2, \qquad
              \operatorname{Var}[y'] = \sigma_p^2 + \tfrac{d^2}{2}\big(1 - e^{-2\sigma_\theta^2}\big).$$

            The EKF claims $\sigma_p^2$ and $\sigma_p^2 + d^2\sigma_\theta^2$ instead.
            The sum of the true variances is $\operatorname{tr}\operatorname{Cov}[p'] = 2\sigma_p^2 + d^2\big(1 - e^{-\sigma_\theta^2}\big) \le 2\sigma_p^2 + d^2\sigma_\theta^2$.
            So the typical Monte Carlo gap $\sqrt{\operatorname{tr}\operatorname{Cov}[p'] / N}$ grows at most like $\sigma_\theta$.
            Stein's lemma $\mathbb{E}[(\theta - m)\,h(\theta)] = \sigma_\theta^2\,\mathbb{E}[h'(\theta)]$ gives the heading column.
            Source: Stein, *Estimation of the mean of a multivariate normal distribution*, Annals of Statistics 9(6), 1981, Lemma 1.
            The tests `test_drive_moments_match_a_grid_integral` and `test_drive_moments_match_monte_carlo` check the closed form.
            """),
            "Derivation: a camera draws a 3D Gaussian with the same tangent": mo.md(rf"""
            Why a camera? Its projection is nonlinear too, and Gaussian splatting uses the EKF tangent for it.
            Gaussian splatting stores a scene as 3D Gaussians. It draws each one on the image as a 2D Gaussian:

            $$\Sigma_{{2D}} = J\,W\,\Sigma\,W^\top J^\top, \qquad J = \Big(\frac{{f}}{{z}},\ -\frac{{f\,x}}{{z^2}}\Big).$$

            Source: Kerbl et al., *3D Gaussian Splatting for real-time radiance field rendering*, SIGGRAPH 2023, Eq. 5.
            $W$ turns world coordinates into camera coordinates. A rotation is linear, so $W\Sigma W^\top$ is exact.
            The pinhole column $u = f\,x/z$ is not linear, and $J$ is its tangent at the centre of the Gaussian.
            The chain rule gives $G = J\,W$, so this is the EKF step $G\Sigma G^\top$.
            Here one image row stands for the whole image, so $J$ has one row.

            Take a round Gaussian with the spread $\sigma$ at the depth $Z$. Put $s = \sigma/Z$ and $t = u_0/f$.
            Here $t$ is the tangent of the angle between the optical axis and the ray to the centre.
            Write $x = Z(t + e_x)$ and $z = Z(1 + e_z)$, with $e_x, e_z \sim \mathcal{{N}}(0, s^2)$. Then $u = f\,(t + e_x)/(1 + e_z)$.
            Expand $1/(1 + e_z)$ in powers of $e_z$ and take the means, as in the first derivation:

            $$\mathbb{{E}}[u] = u_0\,(1 + s^2) + O(s^4), \qquad \operatorname{{Var}}[u] = f^2\big(s^2(1 + t^2) + s^4(3 + 8t^2)\big) + O(s^6).$$

            The tangent keeps only $u_0$ and $f^2 s^2 (1 + t^2)$. So it puts the centre $u_0 s^2$ pixels too close to the image centre.
            Its spread is too small by about $\tfrac12 s^2 (3 + 8t^2)/(1 + t^2)$.
            That is $1.5\,s^2$ on the optical axis, and it grows towards $4 s^2$ far off the axis.
            A wide lens has a short $f$. So the same pixel column sits at a larger angle, and the error grows.
            The table uses $s = {_size / _depth:g}$: a Gaussian with $\sigma = {_size:g}$ m at {_depth:g} m depth, on an image row of {_width:.0f} pixels.

            | Where the centre lands | Column $u_0$ [px] | Angle off the axis | Spread, tangent [px] | Spread, exact [px] | Spread too small by | Centre shift [px] |
            |---|---|---|---|---|---|---|
            {_splat_table}

            Sigma points with $n + \lambda = 3$ (section 3) go through the true projection instead.
            At the edge of the {_wide:.0f}° lens their centre misses by ${tex_number(abs(_edge["ut"][0] - _edge["exact"][0]))}$ px.
            Their spread is still {100.0 * (1.0 - _edge["ut"][1] / _edge["exact"][1]):.2f} % too small.
            The CUDA rasterizer of 3DGS builds $J$ at the centre. It first clips $x/z$ to $\pm 1.3\tan(\text{{fov}}/2)$.
            Source: `cuda_rasterizer/forward.cu`, lines 80 to 85, of `diff-gaussian-rasterization` in VLSplat, commit `e70b805`.
            The exact column uses a Gauss-Hermite rule with {_cam["nodes"]} nodes on each axis.
            A Gaussian depth has a tail behind the camera, where $u$ has no value.
            Here that tail holds the probability ${tex_number(_tail)}$, and the rule never reaches it.
            Tests: `test_splat_tangent_is_j_w_sigma_w_j_transpose`, `test_splat_moments_match_monte_carlo`,
            `test_splat_series_matches_the_quadrature` and `test_splat_error_grows_off_axis_and_with_the_field_of_view`.
            """),
            "Derivation: sigma points keep the mean and the covariance": mo.md(r"""
            Why these points? Their weighted mean and covariance must return $\mu$ and $\Sigma$ exactly (T3).
            Let $L$ satisfy $LL^\top = (n + \lambda)\Sigma$, with column $L_i$. The pairs $\mu \pm L_i$ cancel around $\mu$.
            So the weighted mean is $\mu$, and the weighted covariance is

            $$\sum_{i=1}^{n} 2\cdot\frac{1}{2(n + \lambda)}\, L_i L_i^\top = \frac{LL^\top}{n + \lambda} = \Sigma.$$

            A linear $f$ therefore gives exactly $A\mu + c$ and $A\Sigma A^\top$, like the EKF.
            Along one axis the points give the fourth moment $(n + \lambda)\,\sigma^4$. A Gaussian has $3\sigma^4$.
            Hence the rule $n + \lambda = 3$ (Julier and Uhlmann, *A new extension of the Kalman filter to nonlinear systems*, 1997).

            For the drive at $\mu_\theta = 0$, write $k = n + \lambda$.
            The sigma points give the mean $x' = d - \tfrac{d}{k}\big(1 - \cos(\sqrt{k}\,\sigma_\theta)\big)$.
            The true mean is $d\,e^{-\sigma_\theta^2/2}$, and the series of the difference is

            $$d\,\frac{k - 3}{24}\,\sigma_\theta^4 + d\,\frac{15 - k^2}{720}\,\sigma_\theta^6 + \dots$$

            So $k = 3$ removes the $\sigma_\theta^4$ term only, and the error then starts at $d\,\sigma_\theta^6/120$.
            For any other $k$ the error starts at $d\,(k - 3)\,\sigma_\theta^4/24$.
            The two terms cancel near $\lambda = k - 3 \approx -\sigma_\theta^2/5$. So a large heading spread moves the best $\lambda$ below 0.
            Thrun's book and the PoRA notebook use $\lambda = \alpha^2(n + \kappa) - n$ and add $1 - \alpha^2 + \beta$ to the center weight of the covariance.
            With $\alpha = 1$ and $\beta = 0$ they give the transform of this notebook.
            Tests: `test_sigma_points_keep_the_mean_and_the_covariance`, `test_n_plus_lambda_3_matches_the_fourth_moment`,
            `test_unscented_mean_error_is_sixth_order_and_the_ekf_error_second_order`,
            `test_unscented_mean_error_is_fourth_order_unless_n_plus_lambda_is_3`, `test_best_lambda_moves_below_0_for_a_large_heading_spread`.
            """),
            "Derivation: the mean NEES": mo.md(r"""
            Why one score? A filter needs one number that says whether its claimed covariance fits its errors.
            Take any random vector $p'$ and an estimate $\mathcal{N}(m, P)$ of it. Then

            $$\mathbb{E}\big[(p' - m)^\top P^{-1}(p' - m)\big] = \operatorname{tr}\big(P^{-1}\operatorname{Cov}[p']\big) +
              \big(\mathbb{E}[p'] - m\big)^\top P^{-1}\big(\mathbb{E}[p'] - m\big).$$

            This is the mean of a quadratic form (Petersen and Pedersen, *The Matrix Cookbook*, 2012, eq. 380).
            It uses only the first two moments of $p'$, so it holds for the banana too.
            With $m = \mathbb{E}[p']$ and $P = \operatorname{Cov}[p']$ it equals the dimension of $p'$.
            A larger value means an over-confident or a biased estimate.
            Bar-Shalom, Li and Kirubarajan (*Estimation with Applications to Tracking and Navigation*, 2001, section 5.4) test filters with it.
            The lesson in `mobile_robotics/sheet07_ekf/` uses the same test on the pose.
            The test `test_mean_nees_formula_matches_monte_carlo` checks the formula on samples of the banana.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    # The question: a large heading spread, a small position spread, a 1 m drive, and sigma points with n + lambda = 3.
    _q = {"d": 1.0, "sp": 0.05, "sth": 1.0, "lam": 0.0}
    _mu, _cov = np.zeros(3), np.diag([_q["sp"] ** 2, _q["sp"] ** 2, _q["sth"] ** 2])
    _ekf_mean, _ekf_cov = ekf_drive(_mu, _cov, _q["d"])
    _true_mean, _true_cov = drive_moments(_mu, _cov, _q["d"])
    _ut_mean, _ut_cov, _ut_images, _ut_weights = unscented_drive(_mu, _cov, _q["d"], _q["lam"])
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A robot with $\sigma_\theta = {_q["sth"]:.0f}$ rad and $\sigma_p = {_q["sp"]:.2f}$ m drives $d = {_q["d"]:.0f}$ m straight ahead.
            Where does the EKF put the mean of $x'$, and where is the true mean?
            How close do {len(_ut_weights)} sigma points with $\lambda = {_q["lam"]:.0f}$ come? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The EKF keeps the mean on the circle: $x' = g(\mu) = {_ekf_mean[0]:.3f}$ m. Its tangent does not see the bend.
            The true mean lies inside the bend, at $x' = d\,e^{{-\sigma_\theta^2/2}} = {_true_mean[0]:.3f}$ m.
            So the EKF misses by ${tex_number(abs(_ekf_mean[0] - _true_mean[0]))}$ m. The bend moves the mean, as the curvature did in section 1.
            The sigma points go through the true $g$. Their mean ${_ut_mean[0]:.3f}$ m misses by only ${tex_number(abs(_ut_mean[0] - _true_mean[0]))}$ m.
            The EKF also claims the spread ${math.sqrt(_ekf_cov[0, 0]):.3f}$ m along the drive. The true spread is ${math.sqrt(_true_cov[0, 0]):.3f}$ m.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 2 and 3 and their derivations.
            Then read Thrun, Burgard and Fox, Probabilistic Robotics, sections 3.3 and 3.4.
            The Freiburg deck `11-ekf` p12 to p15 and p18 shows the same linearization (private copy).
            For the camera, read Task 1 of `integrations/vlsplat/README.md`. It checks $J\,W\,\Sigma\,W^\top J^\top$ against projected samples.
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
