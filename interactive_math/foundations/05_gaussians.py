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
def gaussian_pdf(x, mu, sigma):
    """Density of N(mu, sigma^2) at x (x can be an array). sigma is the standard deviation, not the variance."""
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (math.sqrt(2.0 * math.pi) * sigma)


@app.function
def peak_height(sigma):
    """Height of the bell at x = mu: 1 / (sqrt(2 pi) sigma). Half the width gives twice the height."""
    return 1.0 / (math.sqrt(2.0 * math.pi) * sigma)


@app.function
def band_probability(k):
    """P(|x - mu| <= k sigma) = erf(k / sqrt(2)). It is the same for every mu and every sigma."""
    return math.erf(k / math.sqrt(2.0))


@app.function
def trapezoid(y, x):
    """Trapezoid sum of the samples y over the grid x, written out so that it runs with any numpy."""
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


@app.function
def rounded(x, digits=0):
    """x rounded to digits decimals for the text, with 0.0 in place of -0.0: -0.004 prints as 0.00, not -0.00."""
    return round(float(x), digits) + 0.0


@app.function
def covariance_2d(sx, sy, rho):
    """Sigma = [[sx^2, rho sx sy], [rho sx sy, sy^2]] from two standard deviations and one correlation."""
    c = rho * sx * sy
    return np.array([[sx * sx, c], [c, sy * sy]])


@app.function
def mahalanobis2(z, mu, cov):
    """Squared Mahalanobis distance (z - mu)^T Sigma^-1 (z - mu).

    z is one point, shape (2,), or one point per row, shape (n, 2). The code solves
    Sigma v = z - mu instead of forming the inverse.
    """
    z = np.asarray(z, dtype=float)
    d = np.atleast_2d(z - np.asarray(mu, dtype=float))
    out = np.einsum("ij,ij->i", d, np.linalg.solve(cov, d.T).T)
    return float(out[0]) if z.ndim == 1 else out


@app.function
def gaussian_pdf_2d(points, mu, cov):
    """Density of N(mu, Sigma) in 2D at the rows of points: exp(-d_M^2 / 2) / (2 pi sqrt(det Sigma))."""
    d2 = mahalanobis2(np.atleast_2d(points), mu, cov)
    return np.exp(-0.5 * d2) / (2.0 * math.pi * math.sqrt(np.linalg.det(cov)))


@app.function
def ellipse_mass(d2):
    """Probability that a 2D Gaussian puts inside its ellipse d_M^2 <= d2: 1 - exp(-d2 / 2)."""
    return 1.0 - math.exp(-0.5 * d2)


@app.function
def gate(p):
    """The bound on d_M^2 whose ellipse holds the probability p in 2D: -2 ln(1 - p)."""
    return -2.0 * math.log(1.0 - p)


@app.function
def principal_axes(cov):
    """Standard deviations along the two axes of the ellipse (long axis first) and the tilt of the long axis.

    The tilt is in degrees, counterclockwise from the x axis, in (-90, 90].
    """
    vals, vecs = np.linalg.eigh(cov)
    tilt = math.degrees(math.atan2(vecs[1, 1], vecs[0, 1]))
    if tilt <= -90.0:
        tilt += 180.0
    elif tilt > 90.0:
        tilt -= 180.0
    return np.sqrt(np.maximum(vals[::-1], 0.0)), tilt


@app.function
def ellipse_points(mu, cov, d, n=121):
    """n points of the ellipse d_M = d around mu: mu + d V sqrt(Lambda) (cos t, sin t), with Sigma = V Lambda V^T.

    A singular Sigma gives a flat ellipse (a line segment), not an error.
    """
    vals, vecs = np.linalg.eigh(cov)
    t = np.linspace(0.0, 2.0 * math.pi, n)
    circle = np.vstack([np.cos(t), np.sin(t)])
    return (np.asarray(mu, dtype=float)[:, None] + d * (vecs * np.sqrt(np.maximum(vals, 0.0))) @ circle).T


@app.function
def sample_gaussian(mu, cov, n, seed):
    """n seeded samples of N(mu, Sigma), one per row: mu + L w with Sigma = L L^T (Cholesky) and w ~ N(0, I).

    The same seed gives the same w. So a small change of Sigma moves each sample only a little.
    """
    w = np.random.default_rng(seed).standard_normal((n, 2))
    return np.asarray(mu, dtype=float) + w @ np.linalg.cholesky(cov).T


@app.function
def affine_gaussian(mu, cov, A, b):
    """Mean and covariance of A x + b for x ~ N(mu, Sigma): (A mu + b, A Sigma A^T)."""
    A = np.asarray(A, dtype=float)
    return A @ np.asarray(mu, dtype=float) + np.asarray(b, dtype=float), A @ cov @ A.T


@app.function
def belief_mean():
    """Mean of the 2D belief in sections 2 and 3: the robot believes that it stands at (1, 1) m."""
    return np.array([1.0, 1.0])


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    one, two, three = (100.0 * band_probability(k) for k in (1.0, 2.0, 3.0))
    return [
        ("What do μ and σ do to the bell curve N(x; μ, σ²)?",
         "μ moves the center. σ sets the width. The peak 1/(√(2π) σ) drops as the bell widens, so the area stays 1."),
        ("Which share of a 1D Gaussian lies within μ ± kσ?",
         f"erf(k/√2): {one:.1f} %, {two:.1f} % and {three:.1f} % for k = 1, 2, 3. The share depends on k only."),
        ("Write the 2D covariance matrix for the standard deviations σx, σy and the correlation ρ.",
         "Σ = [σx², ρ σx σy; ρ σx σy, σy²] with -1 < ρ < 1. A larger |ρ| thins the ellipse. "
         "It also turns the long axis, except for σx = σy: there the tilt stays at ±45°."),
        ("What does the Mahalanobis distance d measure, and which bound on d² makes a 95 % gate in 2D?",
         f"d² = (z - μ)ᵀ Σ⁻¹ (z - μ) = |w|² with w = L⁻¹(z - μ) and Σ = L Lᵀ: the gap in whitened coordinates. "
         f"So d is the gap over the radius of the d = 1 ellipse in the direction of z. Gate: d² ≤ {gate(0.95):.3f}."),
        ("Why does the 2σ ellipse of a 2D Gaussian hold less than 95 % of the probability?",
         f"Both whitened coordinates must be small at once: w₁² + w₂² ≤ 4 is stricter than |w₁| ≤ 2. "
         f"d² = w₁² + w₂² is chi-square with 2 degrees of freedom: P(d ≤ 2) = 1 - e^(-2) = {100.0 * ellipse_mass(4.0):.1f} %."),
        ("x ~ N(μ, Σ). What is the law of A x + b, and where does the extended Kalman filter (EKF) use it?",
         "N(Aμ + b, A Σ Aᵀ). The EKF prediction computes G Σ Gᵀ + Q with the motion noise Q (Thrun writes R). "
         "The shift b moves only the mean."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Area under a density is probability",
         "A density gives probability as area: the area above an interval is the probability of that interval. "
         "The whole area is 1."),
        ("T2", "Variance: mean of squared gaps",
         r"The variance of $x$ is the mean of $(x - \mu)^2$. "
         r"The covariance of $x$ and $y$ is the mean of $(x - \mu_x)(y - \mu_y)$."),
        ("T3", "The mean is linear",
         "The mean of a sum is the sum of the means. A constant factor moves out of the mean."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("B", "Bell: a center and a width", ["T1", "T2"]),
        ("C", "Covariance matrix links two errors", ["T2", "T3"]),
        ("D", "Mahalanobis distance and its ellipse", ["B", "C"]),
        ("L", "A linear map keeps Gaussians", ["C", "T3"]),
        ("G", "Gate a reading, predict a belief", ["D", "L"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    mu, cov = belief_mean(), covariance_2d(1.5, 0.7, 0.6)
    d_with, d_against = (math.sqrt(mahalanobis2(mu + np.array(g), mu, cov)) for g in ([2.0, 1.0], [2.0, -1.0]))
    one, two = (100.0 * band_probability(k) for k in (1.0, 2.0))
    return [
        ("footing", "A reading is 1 m or 3 m, each with probability one half. What is its variance?",
         "1 m²", ["0 m²", "2 m²", "4 m²"],
         "The mean is 2 m. Both gaps from the mean are 1 m, so the mean squared gap is 1 m². "
         "The answer 0 averages the signed gaps, and these always cancel. "
         "If this was new, read Thrun, Burgard and Fox, Probabilistic Robotics, section 2.2."),
        ("footing", "The matrix A has the rows (1, 1) and (0, 1). Where does A send the point (1, 1)?",
         "(2, 1)", ["(1, 2)", "(1, 1)"],
         "Each new coordinate is one row times the point: 1 + 1 = 2 and 0 + 1 = 1. "
         "The answer (1, 2) reads the rows as columns. This A is the start map of section 3. "
         "If this was new, read [Matrices as maps](01_linear_maps.py), section 1."),
        ("footing", "A map has det A = 2. A shape of area 3 goes through it. What is the area of the image?",
         "6", ["12", "5", "1.5"],
         r"The map scales every area by $\lvert \det A \rvert$: $2 \cdot 3 = 6$. "
         r"The answer 12 uses $(\det A)^2$, the factor of $\det(A \Sigma A^\top)$ in section 3. "
         "If this was new, read [Matrices as maps](01_linear_maps.py), section 1."),
        (1, "You halve σ and keep μ. What happens to the peak height of the bell?",
         "It doubles", ["It halves", "It stays the same", "It grows four times"],
         r"The peak is $1/(\sqrt{2\pi}\,\sigma)$. The area stays 1 (T1), so a bell half as wide stands twice as high. "
         "Four times squares the factor: that holds for the variance, not for the peak."),
        (1, "Belief A has σ = 0.2 m, belief B has σ = 2 m. Which share of each lies within μ ± 2σ?",
         f"{two:.1f} % for both", ["More for belief A", "More for belief B", f"{one:.1f} % for both"],
         r"Count the gap in units of $\sigma$: $u = (x - \mu)/\sigma$. "
         r"Then the band is $\lvert u \rvert \le 2$ for every $\mu$ and $\sigma$ (first derivation). "
         rf"Its share is $\operatorname{{erf}}(2/\sqrt{{2}})$ = {two:.1f} %. The {one:.1f} % belong to the band $k = 1$."),
        (2, "ρ = 0.6, σx = 1.5 m, σy = 0.7 m. Reading A lies at the gap (2, 1) m from μ, "
            "reading B at (2, -1) m. Which has the larger $d_{M}$?",
         "Reading B", ["Reading A", "Both have the same d_M"],
         r"With $\rho > 0$, an error to the right comes with an error upwards. Reading B breaks this pattern. "
         rf"B has $d_M = {d_against:.2f}$, A has $d_M = {d_with:.2f}$. Both lie {math.hypot(2.0, 1.0):.2f} m from $\mu$. "
         "The answer \"the same\" measures the gap in meters, not in spreads."),
        (2, "Which holds more probability: the 2D ellipse $d_{M}$ = 2 or the 1D band μ ± 2σ?",
         "The 1D band", ["The 2D ellipse", "Both hold the same share"],
         r"In 2D both whitened coordinates must be small at once: $w_1^2 + w_2^2 \le 4$ is stricter than $\lvert w_1 \rvert \le 2$. "
         rf"The ellipse holds $1 - e^{{-2}}$ = {100.0 * ellipse_mass(4.0):.1f} %, the band {two:.1f} %."),
        (3, "You drag only the shift b. What happens to the covariance A Σ Aᵀ?",
         "It stays the same", ["It grows with the length of b", "It turns towards b"],
         r"The shift cancels in the gap from the mean: $Ax + b - (A\mu + b) = A(x - \mu)$. "
         "The covariance is a mean of such gaps (T2), so b never enters it. b moves only the mean."),
        (3, "Σ has σx² = 2.25 m², and A = diag(2, 1). What is the variance along x after the map?",
         "9 m²", ["4.5 m²", "3 m²", "2.25 m²"],
         "The map doubles every gap along x, and the variance squares the gap (T2): 4 · 2.25 = 9. "
         "The answer 4.5 doubles the variance like a length. 3 m is the new standard deviation."),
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
def test_density_has_area_one_mean_mu_and_variance_sigma2():
    # The helper trapezoid is exact for a straight line: 3x + 1 has the area 8 on [0, 2].
    line = np.linspace(0.0, 2.0, 7)
    assert abs(trapezoid(3.0 * line + 1.0, line) - 8.0) < 1e-12
    for mu, sigma in [(0.0, 1.0), (1.5, 0.3), (-2.0, 2.5)]:
        x = np.linspace(mu - 12.0 * sigma, mu + 12.0 * sigma, 200_001)
        p = gaussian_pdf(x, mu, sigma)
        mean = trapezoid(x * p, x)
        assert abs(trapezoid(p, x) - 1.0) < 1e-9
        assert abs(mean - mu) < 1e-9
        assert abs(trapezoid((x - mean) ** 2 * p, x) - sigma**2) < 1e-9 * max(1.0, sigma**2)


@app.function
def test_peak_and_bend_points():
    # The peak sits at mu with height 1/(sqrt(2 pi) sigma). The second derivative (central
    # differences) is zero at mu +- sigma, negative inside and positive outside.
    mu, sigma, h = 0.7, 1.3, 1e-4
    xs = np.linspace(mu - 5.0 * sigma, mu + 5.0 * sigma, 100_001)
    p = gaussian_pdf(xs, mu, sigma)
    assert abs(xs[np.argmax(p)] - mu) < 1e-3 and abs(p.max() - peak_height(sigma)) < 1e-9

    def second(x):
        return (gaussian_pdf(x + h, mu, sigma) - 2.0 * gaussian_pdf(x, mu, sigma) + gaussian_pdf(x - h, mu, sigma)) / h**2

    for side in (-1.0, 1.0):
        assert abs(second(mu + side * sigma)) < 1e-6
        assert second(mu + side * 0.9 * sigma) < 0.0 < second(mu + side * 1.1 * sigma)


@app.function
def test_band_probability_matches_a_grid_integral_and_the_table():
    # NIST/SEMATECH e-Handbook of Statistical Methods, section 1.3.6.7.1: the area under the standard
    # normal density from 0 to k, with five digits. The band holds twice this area, within 1e-5.
    for k, area in [(1.0, 0.34134), (2.0, 0.47725), (3.0, 0.49865)]:
        assert abs(band_probability(k) - 2.0 * area) < 1e-5
    # A midpoint sum of the density over [mu - k sigma, mu + k sigma].
    for mu, sigma, k in [(0.0, 1.0, 0.5), (2.0, 0.4, 1.7), (-1.0, 2.2, 2.9)]:
        edges = np.linspace(mu - k * sigma, mu + k * sigma, 100_001)
        mid = 0.5 * (edges[1:] + edges[:-1])
        riemann = float(np.sum(gaussian_pdf(mid, mu, sigma)) * (edges[1] - edges[0]))
        assert abs(riemann - band_probability(k)) < 1e-8
    # Section 1 prints erf(k / sqrt 2) and the 2001-point trapezoid sum of the band, both with four
    # decimals. The two texts agree for every k of the slider.
    for k in np.arange(1, 36) / 10.0:
        for mu, sigma in [(0.0, 1.0), (-3.0, 2.5), (3.0, 0.3)]:
            x = np.linspace(mu - k * sigma, mu + k * sigma, 2001)
            assert f"{trapezoid(gaussian_pdf(x, mu, sigma), x):.4f}" == f"{band_probability(k):.4f}"


@app.function
def test_covariance_matches_correlated_pairs():
    # Pairs built from two independent normals, the definition of rho, not from the helper.
    # sigma_x sigma_y = 0.51 is far from 1, so an off-diagonal rho in place of rho sigma_x sigma_y fails.
    # With 200,000 pairs each entry has a standard error below 0.6 % of its size. The 2 % tolerance
    # (plus 0.01) is more than 7 standard errors: a correct formula fails with a probability below 1e-9.
    sx, sy, rho = 1.7, 0.3, -0.45
    u1, u2 = np.random.default_rng(11).standard_normal((2, 200_000))
    x = sx * u1
    y = sy * (rho * u1 + math.sqrt(1.0 - rho**2) * u2)
    assert np.allclose(np.cov(np.vstack([x, y])), covariance_2d(sx, sy, rho), rtol=0.02, atol=0.01)


@app.function
def test_sampler_has_mean_mu_and_covariance_sigma():
    # 200,000 samples: the tolerances are more than 7 standard errors, so a correct sampler
    # fails with a probability below 1e-9.
    mu, cov = np.array([1.0, -2.0]), covariance_2d(1.2, 0.8, 0.7)
    s = sample_gaussian(mu, cov, 200_000, seed=2)
    assert np.allclose(s.mean(axis=0), mu, atol=0.02)
    assert np.allclose(np.cov(s.T), cov, rtol=0.02, atol=0.01)


@app.function
def test_mahalanobis_matches_the_bivariate_formula():
    # Textbook exponent of the bivariate normal, written without a matrix inverse.
    rng = np.random.default_rng(4)
    for _ in range(50):
        sx, sy = rng.uniform(0.2, 3.0, 2)
        rho = rng.uniform(-0.95, 0.95)
        mu, z = rng.normal(size=2), 3.0 * rng.normal(size=2)
        dx, dy = (z[0] - mu[0]) / sx, (z[1] - mu[1]) / sy
        textbook = (dx * dx - 2.0 * rho * dx * dy + dy * dy) / (1.0 - rho * rho)
        assert abs(mahalanobis2(z, mu, covariance_2d(sx, sy, rho)) - textbook) < 1e-9 * max(1.0, textbook)


@app.function
def test_whitening_gives_d_m_and_unit_covariance():
    # w = L^-1 (z - mu) with Sigma = L L^T (Cholesky). Its squared length is d_M^2 for any z.
    mu, cov = belief_mean(), covariance_2d(1.5, 0.7, 0.6)
    chol = np.linalg.cholesky(cov)
    zs = mu + 3.0 * np.random.default_rng(12).normal(size=(50, 2))
    w = np.linalg.solve(chol, (zs - mu).T).T
    assert np.allclose(np.sum(w * w, axis=1), mahalanobis2(zs, mu, cov), rtol=1e-12, atol=0.0)
    # For z drawn from N(mu, Sigma) (numpy's own sampler, 200,000 draws), w has the covariance I.
    # Each entry has a standard error of at most 0.0032. The tolerance 0.025 is more than 7 standard
    # errors, so a correct formula fails with a probability below 1e-11.
    x = np.random.default_rng(13).multivariate_normal(mu, cov, size=200_000)
    white = np.linalg.solve(chol, (x - mu).T).T
    assert np.allclose(np.cov(white.T), np.eye(2), rtol=0.0, atol=0.025)


@app.function
def test_d_m_is_the_gap_over_the_ellipse_radius():
    # Read the radius of the drawn d_M = 1 ellipse in the direction of z off a fine polygon
    # (linear interpolation in the polar angle). The gap |z - mu| over this radius is d_M.
    mu, cov = belief_mean(), covariance_2d(1.5, 0.7, 0.6)
    ring = ellipse_points(mu, cov, 1.0, n=20_001)[:-1] - mu
    angles, radii = np.arctan2(ring[:, 1], ring[:, 0]), np.hypot(ring[:, 0], ring[:, 1])
    rng = np.random.default_rng(14)
    for _ in range(50):
        z = mu + 3.0 * rng.normal(size=2)
        gap = z - mu
        radius = float(np.interp(math.atan2(gap[1], gap[0]), angles, radii, period=2.0 * math.pi))
        d_m = math.sqrt(mahalanobis2(z, mu, cov))
        assert abs(float(np.linalg.norm(gap)) / radius - d_m) < 1e-5 * d_m


@app.function
def test_ellipse_points_lie_at_the_requested_distance():
    mu, cov = belief_mean(), covariance_2d(2.0, 0.5, 0.8)
    for d in (0.5, 1.0, math.sqrt(gate(0.95))):
        assert np.allclose(mahalanobis2(ellipse_points(mu, cov, d), mu, cov), d * d, rtol=1e-10)


@app.function
def test_ellipse_mass_matches_a_grid_integral():
    # Sum the 2D density over the grid cells with d_M^2 <= c2. The jagged border of that region
    # costs about 2e-4 at this spacing, so the tolerance is 1e-3.
    mu, cov, h = belief_mean(), covariance_2d(1.5, 0.7, 0.6), 0.02
    g = np.arange(-9.0, 11.0, h) + h / 2.0
    gx, gy = np.meshgrid(g, g)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    p, d2 = gaussian_pdf_2d(pts, mu, cov), mahalanobis2(pts, mu, cov)
    assert abs(p.sum() * h * h - 1.0) < 1e-6
    for c2 in (1.0, 4.0, gate(0.95)):
        assert abs(p[d2 <= c2].sum() * h * h - ellipse_mass(c2)) < 1e-3
    # NIST/SEMATECH e-Handbook, section 1.3.6.7.4: chi-square, 2 degrees of freedom, 95 %: 5.991.
    assert abs(gate(0.95) - 5.991) < 5e-4


@app.function
def test_principal_axes_match_the_2x2_closed_form():
    # Eigenvalues of [[a, c], [c, d]]: (a + d)/2 +- sqrt(((a - d)/2)^2 + c^2). Tilt: atan2(2c, a - d) / 2.
    for sx, sy, rho in [(1.5, 0.7, 0.6), (0.5, 2.0, -0.3), (1.0, 1.0, 0.9)]:
        cov = covariance_2d(sx, sy, rho)
        a, c, d = cov[0, 0], cov[0, 1], cov[1, 1]
        r = math.hypot((a - d) / 2.0, c)
        stds, tilt = principal_axes(cov)
        assert np.allclose(stds**2, [(a + d) / 2.0 + r, (a + d) / 2.0 - r], rtol=1e-12)
        assert abs(tilt - math.degrees(0.5 * math.atan2(2.0 * c, a - d))) < 1e-9


@app.function
def test_affine_map_matches_monte_carlo():
    # numpy's own sampler, 200,000 draws. Every tolerance is more than 7 standard errors,
    # so a correct formula fails with a probability below 1e-9.
    mu, cov = belief_mean(), covariance_2d(1.5, 0.7, 0.6)
    A, b = np.array([[1.0, 1.0], [-0.5, 2.0]]), np.array([0.5, -2.0])
    x = np.random.default_rng(8).multivariate_normal(mu, cov, size=200_000)
    y = x @ A.T + b
    mean, cov_y = affine_gaussian(mu, cov, A, b)
    assert np.allclose(y.mean(axis=0), mean, atol=0.035)
    assert np.allclose(np.cov(y.T), cov_y, rtol=0.03, atol=0.02)


@app.function
def test_affine_density_matches_the_change_of_variables():
    # For an invertible A: p_y(y) = p_x(A^-1 (y - b)) / |det A|. Exact up to rounding.
    mu, cov = belief_mean(), covariance_2d(1.5, 0.7, 0.6)
    A, b = np.array([[0.8, -1.2], [0.6, 0.9]]), np.array([2.0, -1.0])
    mean, cov_y = affine_gaussian(mu, cov, A, b)
    ys = mean + 3.0 * np.random.default_rng(9).normal(size=(100, 2))
    xs = np.linalg.solve(A, (ys - b).T).T
    rhs = gaussian_pdf_2d(xs, mu, cov) / abs(np.linalg.det(A))
    assert np.allclose(gaussian_pdf_2d(ys, mean, cov_y), rhs, rtol=1e-9, atol=0.0)


@app.function
def test_ellipse_area_scales_with_abs_det_a():
    # Shoelace areas of the drawn 95 % ellipses before and after the map x -> A x + b.
    # Both polygons are linear images of one 120-gon, so the ratio is exact up to rounding.
    mu, cov, b = belief_mean(), covariance_2d(1.5, 0.7, 0.6), np.array([0.5, -2.0])
    r = math.sqrt(gate(0.95))

    def area(points):
        x, y = points[:, 0], points[:, 1]
        return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    before = area(ellipse_points(mu, cov, r))
    for rows in ([[1.0, 1.0], [-0.5, 2.0]], [[0.3, -1.2], [1.1, 0.4]], [[-2.0, 0.5], [0.0, 0.7]]):
        A = np.array(rows)
        mean, cov_y = affine_gaussian(mu, cov, A, b)
        det_a = abs(float(np.linalg.det(A)))
        assert abs(area(ellipse_points(mean, cov_y, r)) / before - det_a) < 1e-9 * det_a


@app.function
def test_quiz_answers():
    # Footing 1: 1 m or 3 m with probability 1/2 each. Mean 2 m, variance 1 m^2; the signed gaps average to 0.
    x, p = np.array([1.0, 3.0]), np.array([0.5, 0.5])
    mean = float(p @ x)
    assert mean == 2.0 and float(p @ (x - mean) ** 2) == 1.0 and float(p @ (x - mean)) == 0.0
    # Footing 2: the rows (1, 1) and (0, 1) send (1, 1) to (2, 1); the transpose would give (1, 2).
    shear = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert np.allclose(affine_gaussian([1.0, 1.0], np.eye(2), shear, [0.0, 0.0])[0], [2.0, 1.0])
    assert np.allclose(shear.T @ np.array([1.0, 1.0]), [1.0, 2.0])
    # Footing 3: det A = 2 maps a 3 x 1 rectangle (area 3) to area 6 (shoelace of the mapped corners).
    A = np.array([[2.0, 0.5], [0.0, 1.0]])
    corners = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 1.0], [0.0, 1.0]]) @ A.T
    xs, ys = corners[:, 0], corners[:, 1]
    assert abs(float(np.linalg.det(A)) - 2.0) < 1e-12
    assert abs(0.5 * abs(float(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1)))) - 6.0) < 1e-12
    # Section 1: half the width, twice the peak; the band k = 2 holds 95.4 % for sigma = 0.2 and 2 alike.
    assert abs(peak_height(0.5) / peak_height(1.0) - 2.0) < 1e-12
    for sigma in (0.2, 2.0):
        grid = np.linspace(-2.0 * sigma, 2.0 * sigma, 20_001)
        assert abs(trapezoid(gaussian_pdf(grid, 0.0, sigma), grid) - band_probability(2.0)) < 1e-7
    assert (f"{100 * band_probability(2.0):.1f}", f"{100 * band_probability(1.0):.1f}") == ("95.4", "68.3")
    # Section 2: the gap (2, -1) against rho = 0.6 has the larger d_M; both gaps are 2.24 m long.
    mu, cov = belief_mean(), covariance_2d(1.5, 0.7, 0.6)
    d_against = math.sqrt(mahalanobis2(mu + np.array([2.0, -1.0]), mu, cov))
    d_with = math.sqrt(mahalanobis2(mu + np.array([2.0, 1.0]), mu, cov))
    assert (f"{d_against:.2f}", f"{d_with:.2f}", f"{math.hypot(2.0, 1.0):.2f}") == ("3.09", "1.55", "2.24")
    # Section 2: the ellipse d_M = 2 holds 86.5 %, less than the 1D band k = 2.
    assert f"{100 * ellipse_mass(4.0):.1f}" == "86.5" and ellipse_mass(4.0) < band_probability(2.0)
    # Section 3: the shift b leaves A Sigma A^T alone; diag(2, 1) turns sigma_x^2 = 2.25 into 9.
    A = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert np.allclose(affine_gaussian(mu, cov, A, [0.0, 0.0])[1], affine_gaussian(mu, cov, A, [3.0, -4.0])[1])
    cov_y = affine_gaussian(mu, cov, np.diag([2.0, 1.0]), [0.0, 0.0])[1]
    assert abs(cov[0, 0] - 2.25) < 1e-12 and abs(cov_y[0, 0] - 9.0) < 1e-12 and abs(math.sqrt(cov_y[0, 0]) - 3.0) < 1e-12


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
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Gaussians in 1D and 2D

    A robot never knows its position exactly. It keeps a best guess and a measure of its doubt.
    A Gaussian holds both: a mean for the guess, and a variance or a covariance matrix for the doubt.
    Kalman filters carry these two objects through every step. This notebook lets you move them by hand.

    | Where this idea lives in the repository | File |
    |---|---|
    | Extended Kalman filter (EKF) of Freiburg sheet 07: Gaussian belief, prediction $G \Sigma G^\top + Q$, normalized innovation squared (NIS) of each step | [`mobile_robotics/sheet07_ekf/`](../../mobile_robotics/sheet07_ekf/README.md) |
    | Kalman filter of the control lesson: `predict` adds the motion noise $F R_v F^\top$ to $A P A^\top$ (line 32) | [`fundamentals/closed_loop/kalman.py`](../../fundamentals/closed_loop/kalman.py) |
    | Normalized estimation error squared (NEES) $e^\top P^{-1} e$, a squared Mahalanobis distance | [`fundamentals/landmark_slam/metrics.py`](../../fundamentals/landmark_slam/metrics.py) |
    | The 95&nbsp;% ellipse from the eigenvectors of $\Sigma$: function `ellipse` | [`fundamentals/landmark_slam/demo.py`](../../fundamentals/landmark_slam/demo.py) |

    Notation: $\mu$ is a mean, $\sigma$ a standard deviation, $\Sigma$ a covariance matrix and $\rho$ a correlation.
    $Q$ is the covariance of the motion noise, and $R$ is the covariance of the sensor noise.
    Freiburg sheet 07 and deck `10-kalman` use these names. Thrun, Burgard and Fox swap them: $R_t$ is their motion noise.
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
    ## 1. One dimension: a bell with a center and a width

    A robot on a rail has one coordinate $x$, and it never knows $x$ exactly.
    How can one formula hold both a best guess and the size of the doubt?
    A density can: the area above an interval is the probability of that interval (T1).
    The normal density needs two numbers, a center and a width:

    $$\mathcal{N}(x; \mu, \sigma^2) = \frac{1}{\sqrt{2\pi}\,\sigma}\, \exp\!\Big(-\frac{(x-\mu)^2}{2\sigma^2}\Big).$$

    The mean $\mu$ is the best guess. The standard deviation $\sigma$ is the typical size of the error.
    Its square $\sigma^2$ is the variance, the mean squared gap from $\mu$ (T2).
    The band $\mu \pm k\sigma$ holds the probability $\operatorname{erf}(k/\sqrt{2})$.
    Sources: Thrun, Burgard and Fox, Probabilistic Robotics, section 2.2, for the density.
    For the band, see the normal table of the NIST/SEMATECH e-Handbook of Statistical Methods, section 1.3.6.7.1.

    Drag the colored numbers sideways. Or click a number, type a value and press Enter.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    bell = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{gathered}"
                r"\mathcal{N}(x; \mu, \sigma^2) = \frac{1}{\sqrt{2\pi} \cdot \note{s}{\tangle{sigma}}}"
                r" \exp\!\Big(\!-\frac{\big(x - (\note{m}{\tangle{mu}})\big)^2}{2 \cdot \tangle{sigma}^2}\Big) \\"
                r"P\big(|x - \mu| \le \note{kk}{\tangle{k}} \cdot \sigma\big) = \operatorname{erf}\big(\tangle{k} / \sqrt{2}\big)"
                r"\end{gathered}"
            ),
            parameters={
                "mu": {"value": 0.0, "min_value": -3, "max_value": 3, "step": 0.1, "digits": 1, "color": STATE},
                "sigma": {"value": 1.0, "min_value": 0.3, "max_value": 2.5, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "k": {"value": 1.0, "min_value": 0.1, "max_value": 3.5, "step": 0.1, "digits": 1, "color": MODEL},
            },
            notes={
                "m": {"text": "center $\\mu$: the best guess", "side": "top"},
                "s": {"text": "width $\\sigma$: the standard deviation", "side": "top"},
                "kk": {"text": "band half-width, counted in $\\sigma$", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (bell,)


@app.cell(hide_code=True)
def _(ObservablePlot, bell, mo):
    _v, _v0 = bell.values, bell.committed_values
    _mu, _s, _k = _v["mu"], _v["sigma"], _v["k"]
    # The window [-12, 12] holds the whole band at every slider value: |mu| + k sigma <= 3 + 3.5 * 2.5 = 11.75.
    _xs = np.linspace(-12.0, 12.0, 961)
    _lo, _hi = _mu - _k * _s, _mu + _k * _s
    _band_x = np.linspace(_lo, _hi, 201)
    _band_fine = np.linspace(_lo, _hi, 2001)
    _wide = np.linspace(_mu - 12.0 * _s, _mu + 12.0 * _s, 4001)
    peak = peak_height(_s)
    band_p = band_probability(_k)
    band_width = _hi - _lo
    total_area = trapezoid(gaussian_pdf(_wide, _mu, _s), _wide)
    _band_grid = trapezoid(gaussian_pdf(_band_fine, _mu, _s), _band_fine)

    def _rows(xs, mu, s):
        return [{"x": float(a), "y": float(b)} for a, b in zip(xs, gaussian_pdf(xs, mu, s))]

    bell_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [-12, 12], label: "x" },
            y: { domain: [0, 1.4], grid: true, label: "density" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleY([1], { stroke: "#999999", strokeDasharray: "2,3" }),
                Plot.areaY(band, { x: "x", y: "y", fill: "#6f5cbd", fillOpacity: 0.18, clip: true }),
                Plot.ruleX(edges, { x: "x", y1: 0, y2: "y", stroke: "#6f5cbd", strokeWidth: 1.5, clip: true }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(curve, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2, clip: true }),
                Plot.link([knee], { x1: "x1", x2: "x2", y1: "y", y2: "y", stroke: "#b45b1b", strokeWidth: 3, clip: true }),
            ],
        })
        """,
        variables={
            "curve": _rows(_xs, _mu, _s),
            "before": _rows(_xs, _v0["mu"], _v0["sigma"]),
            "band": _rows(_band_x, _mu, _s),
            "edges": _rows(np.array([_lo, _hi]), _mu, _s),
            "knee": {"x1": _mu - _s, "x2": _mu + _s, "y": float(gaussian_pdf(_mu + _s, _mu, _s))},
        },
        width=560,
        height=270,
    )
    mo.vstack(
        [
            bell,
            mo.hstack(
                [
                    bell_plot,
                    mo.md(
                        rf"""
                        Peak height: $1/(\sqrt{{2\pi}}\,\sigma) = {peak:.3f}$.

                        The band from ${rounded(_lo, 2):.2f}$ to ${rounded(_hi, 2):.2f}$ holds $\operatorname{{erf}}(k/\sqrt{{2}}) = {band_p:.4f}$ of the probability.
                        A grid sum of the purple area gives ${_band_grid:.4f}$.

                        Blue: the density. Purple: the band $\mu \pm k\sigma$.
                        Orange bar: from $\mu - \sigma$ to $\mu + \sigma$, where the curve bends down.
                        Dotted gray: density 1. Dashed gray, while you drag: the curve from before the drag.
                        """
                    ),
                ],
                justify="start",
                align="center",
                gap=1.5,
                widths=[0, 1],
            ),
        ],
        gap=0.6,
    )
    return band_p, band_width, peak, total_area


@app.cell(hide_code=True)
def _(band_p, band_width, mo, peak, total_area):
    mo.md(rf"""
    **Analogy.** Pour one bucket of sand through a funnel onto a rail. The pile is highest under the funnel, at $\mu$.
    A shaky funnel makes a wide, low pile. The amount of sand stays the same.

    **Do.** Predict first, then drag to check:

    1. Halve $\sigma$. How does the peak change? Can it rise above density 1?
    2. Drag $\sigma$ and keep $k$. Does the band get wider on the $x$ axis? Does its probability change?
    3. Set $k$ to 1, then 2, then 3. Guess the three band probabilities first.

    **Observe.** Now the band is {band_width:.2f} wide and holds {100 * band_p:.2f}&nbsp;% of the probability.
    The peak is ${peak:.3f}$, {'above' if peak > 1 else 'below'} the dotted line at density 1.
    A density is not a probability: only its area must be 1. A grid sum of the whole curve gives ${total_area:.4f}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_bell = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_bell])
    return (check_bell,)


@app.cell(hide_code=True)
def _(check_bell, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_bell.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Two dimensions: covariance and the Mahalanobis distance

    A robot on a floor has two coordinates, $x$ and $y$. Two bells of section 1 would treat their errors as unrelated.
    But the errors can go together.
    For example, a robot that drove too far often also ended up too far to the left.
    The covariance of the two errors (T2) measures this link.
    The covariance matrix $\Sigma$ holds the two spreads and their correlation $\rho$, a number between $-1$ and $1$.
    How far is a reading from the belief, then? Meters ignore the shape of the doubt.
    The Mahalanobis distance $d_M$ measures the gap from the mean $\mu$ to a reading $z$ in units of the spread:

    $$\Sigma = \begin{bmatrix} \sigma_x^2 & \rho\sigma_x\sigma_y \\ \rho\sigma_x\sigma_y & \sigma_y^2 \end{bmatrix}, \qquad d_M^2 = (z-\mu)^\top \Sigma^{-1} (z-\mu).$$

    Write $\Sigma = L L^\top$ with the Cholesky factor $L$. Then $d_M$ is the length of $w = L^{-1}(z - \mu)$, the gap in whitened coordinates.
    All points with the same $d_M$ lie on one ellipse.
    Equivalently, $d_M$ is the gap over the radius of the $d_M = 1$ ellipse in the direction of $z$.
    Sources: Bishop, Pattern Recognition and Machine Learning, section 2.3, and Mahalanobis (1936).

    A gate rejects a reading outside the 95&nbsp;% ellipse as an outlier.
    The EKF-SLAM of [`ekf_slam.py`](../../fundamentals/landmark_slam/ekf_slam.py) gates the innovation $\nu = z - \hat z$, the reading minus the predicted reading.
    It uses $S = H \bar\Sigma H^\top + R$ in place of $\Sigma$.
    $H$ maps the predicted covariance $\bar\Sigma$ into the space of the readings, and $R$ adds the sensor noise.
    Here the reading measures the position directly, with no sensor noise: $H = I$, $R = 0$ and $S = \Sigma$.
    At each step, sheet 07 stacks its range readings into $\nu$.
    The normalized innovation squared (NIS) $\nu^\top S^{-1} \nu$ is a squared Mahalanobis distance, with one degree of freedom per reading.
    The chi-square law of $d_M^2$ sets the gate: NIST/SEMATECH e-Handbook of Statistical Methods, sections 1.3.6.6.6 and 1.3.6.7.4.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    _spread = {"min_value": 0.2, "max_value": 3.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY}
    _point = {"min_value": -4.0, "max_value": 6.0, "step": 0.1, "digits": 1, "color": DATA}
    shape = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\Sigma = \begin{bmatrix} \note{nsx}{\tangle{sx}}^2 & \note{nrho}{\tangle{rho}}\,\sigma_x\sigma_y \\"
                r" \tangle{rho}\,\sigma_x\sigma_y & \note{nsy}{\tangle{sy}}^2 \end{bmatrix},"
                r" \qquad z = \begin{bmatrix} \note{nz1}{\tangle{z1}} \\ \note{nz2}{\tangle{z2}} \end{bmatrix}"
            ),
            parameters={
                "sx": {"value": 1.5, **_spread},
                "sy": {"value": 0.7, **_spread},
                "rho": {"value": 0.6, "min_value": -0.95, "max_value": 0.95, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "z1": {"value": 3.0, **_point},
                "z2": {"value": 0.0, **_point},
            },
            notes={
                "nsx": {"text": "$\\sigma_x$: spread along x", "side": "top"},
                "nrho": {"text": "$\\rho$: correlation, couples the two errors", "side": "top"},
                "nsy": {"text": "$\\sigma_y$: spread along y", "side": "bottom"},
                "nz1": {"text": "reading $z_1$ along x", "side": "top"},
                "nz2": {"text": "reading $z_2$ along y", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (shape,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, shape):
    _v, _v0 = shape.values, shape.committed_values
    _mu = belief_mean()
    sigma2d = covariance_2d(_v["sx"], _v["sy"], _v["rho"])
    _before = covariance_2d(_v0["sx"], _v0["sy"], _v0["rho"])
    _z = np.array([_v["z1"], _v["z2"]])
    d2_z = mahalanobis2(_z, _mu, sigma2d)
    _meters = float(np.linalg.norm(_z - _mu))
    _g = gate(0.95)
    _samples = sample_gaussian(_mu, sigma2d, 4000, seed=5)
    _share = float(np.mean(mahalanobis2(_samples, _mu, sigma2d) <= d2_z))
    _chol = np.linalg.cholesky(sigma2d)
    _w = np.linalg.solve(_chol, _z - _mu)
    _white = np.linalg.solve(_chol, (_samples[:400] - _mu).T).T
    _zero, _eye = np.zeros(2), np.eye(2)
    # The whitened window grows with |w|, so the reading and its circle stay inside it.
    _wlim = max(4.0, 1.15 * float(np.linalg.norm(_w)))

    def _xy(points):
        return [{"x": float(a), "y": float(b)} for a, b in points]

    plane_plot = ObservablePlot(
        """
        Plot.plot({
            width, aspectRatio: 1,
            x: { domain: [-5, 7], label: "x [m]" },
            y: { domain: [-5, 7], grid: true, label: "y [m]" },
            marks: [
                Plot.frame({ stroke: "#dddddd" }),
                Plot.dot(cloud, { x: "x", y: "y", r: 1.6, fill: "#9a9a9a", fillOpacity: 0.55, clip: true }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(one, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 1.2, clip: true }),
                Plot.line(gate95, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2.5, clip: true }),
                Plot.line(circle, { x: "x", y: "y", stroke: "#444444", strokeDasharray: "1,3", strokeWidth: 1.5, clip: true }),
                Plot.line(through, { x: "x", y: "y", stroke: "#147a68", strokeDasharray: "6,3", strokeWidth: 1.5, clip: true }),
                Plot.dot([mu], { x: "x", y: "y", r: 5, fill: "#246bce" }),
                Plot.dot([z], { x: "x", y: "y", r: 5, fill: "#147a68", clip: true }),
            ],
        })
        """,
        variables={
            "cloud": _xy(_samples[:400]),
            "before": _xy(ellipse_points(_mu, _before, math.sqrt(_g))),
            "one": _xy(ellipse_points(_mu, sigma2d, 1.0)),
            "gate95": _xy(ellipse_points(_mu, sigma2d, math.sqrt(_g))),
            "circle": _xy(ellipse_points(_mu, _eye, _meters)),
            "through": _xy(ellipse_points(_mu, sigma2d, math.sqrt(d2_z))),
            "mu": {"x": float(_mu[0]), "y": float(_mu[1])},
            "z": {"x": float(_z[0]), "y": float(_z[1])},
        },
        width=400,
        height=400,
    )
    white_plot = ObservablePlot(
        """
        Plot.plot({
            width, aspectRatio: 1,
            x: { domain: [-lim, lim], label: "w₁" },
            y: { domain: [-lim, lim], grid: true, label: "w₂" },
            marks: [
                Plot.frame({ stroke: "#dddddd" }),
                Plot.dot(cloud, { x: "x", y: "y", r: 1.6, fill: "#9a9a9a", fillOpacity: 0.55, clip: true }),
                Plot.line(one, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 1.2 }),
                Plot.line(gate95, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2.5 }),
                Plot.line(through, { x: "x", y: "y", stroke: "#147a68", strokeDasharray: "6,3", strokeWidth: 1.5, clip: true }),
                Plot.dot([{ x: 0, y: 0 }], { x: "x", y: "y", r: 5, fill: "#246bce" }),
                Plot.dot([w], { x: "x", y: "y", r: 5, fill: "#147a68", clip: true }),
            ],
        })
        """,
        variables={
            "cloud": _xy(_white),
            "one": _xy(ellipse_points(_zero, _eye, 1.0)),
            "gate95": _xy(ellipse_points(_zero, _eye, math.sqrt(_g))),
            "through": _xy(ellipse_points(_zero, _eye, math.sqrt(d2_z))),
            "w": {"x": float(_w[0]), "y": float(_w[1])},
            "lim": _wlim,
        },
        width=280,
        height=280,
    )
    mo.vstack(
        [
            shape,
            mo.hstack(
                [
                    plane_plot,
                    white_plot,
                    mo.md(
                        rf"""
                        Now $d_M = {math.sqrt(d2_z):.2f}$, while $z$ lies {_meters:.2f} m from $\mu$.

                        The ellipse through $z$ holds $1 - e^{{-d_M^2/2}} = {ellipse_mass(d2_z):.3f}$ of the probability.
                        Of {len(_samples):,} samples, {100 * _share:.1f}&nbsp;% lie inside it.

                        The 95&nbsp;% gate {'accepts' if d2_z <= _g else 'rejects'} this reading.
                        """
                    ),
                ],
                justify="start",
                align="center",
                gap=1.2,
                widths=[0, 0, 1],
            ),
            mo.md(
                rf"""
                Left: the floor. Blue dot: the mean $\mu = ({_mu[0]:.0f}, {_mu[1]:.0f})$ m. Teal dot: the reading $z = (z_1, z_2)$.
                Gray dots: samples of the belief. Thin orange: $d_M = 1$. Thick orange: the 95&nbsp;% gate $d_M^2 \le {_g:.3f}$.
                Teal dashed: the ellipse through $z$. Dotted gray: all points as far from $\mu$ as $z$, in meters.
                Dashed gray, while you drag: the gate from before the drag.
                Middle: the same points $p$ in whitened coordinates $w = L^{{-1}}(p - \mu)$, with $\Sigma = L L^\top$.
                There every ellipse is a circle, and $d_M = |w|$.
                Its window widens for a large $|w|$, so $w$ and its circle stay in view.
                """
            ),
        ],
        gap=0.6,
    )
    return d2_z, sigma2d


@app.cell(hide_code=True)
def _(d2_z, mo, sigma2d):
    _stds, _tilt = principal_axes(sigma2d)
    # Whole degrees for the text: 0 in place of -0, and 90 in place of -90 (the same line).
    _deg = rounded(_tilt)
    _deg = 90.0 if _deg == -90.0 else _deg
    _tilt_text = (
        "The ellipse is a circle: it has no long axis."
        if _stds[0] - _stds[1] < 1e-9 * _stds[0]
        else f"Its long axis tilts by {_deg:.0f} degrees, counterclockwise from the $x$ axis."
    )
    _both = float(np.linalg.norm(np.array([3.0, 0.0]) - belief_mean()))
    mo.md(rf"""
    **Analogy.** Height and weight of adults go together. A tall, heavy person is common.
    A tall, light person is rare. Yet both people are one standard deviation from the average on each axis.

    **Do.** Predict first, then drag to check:

    1. Set $z = (3, 0)$, then drag $z_2$ to 2. Both readings lie {_both:.2f} m from $\mu$. Which one surprises more?
    2. Set $\rho$ to 0, then to $-0.6$. Which way does the ellipse tilt?
    3. Set $\sigma_x = \sigma_y$ and $\rho = 0$. How do $d_M$ and the distance in meters relate now?

    **Observe.** Now $\sigma_x^2 = {sigma2d[0, 0]:.3f}$, $\rho\sigma_x\sigma_y = {rounded(sigma2d[0, 1], 3):.3f}$ and $\sigma_y^2 = {sigma2d[1, 1]:.3f}$.
    The $d_M = 1$ ellipse has the semi-axes {_stds[0]:.2f} m and {_stds[1]:.2f} m. {_tilt_text}
    The reading has $d_M^2 = {d2_z:.2f}$. In 1D the band $k = 2$ holds {100 * band_probability(2.0):.1f}&nbsp;%.
    In 2D the ellipse $d_M = 2$ holds only {100 * ellipse_mass(4.0):.1f}&nbsp;%.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_shape = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_shape])
    return (check_shape,)


@app.cell(hide_code=True)
def _(check_shape, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_shape.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A linear map turns a Gaussian into a Gaussian

    The robot moves, so its belief must move with it.
    The prediction step of a Kalman filter moves the belief with a linear model. Each possible position $x$ goes to $Ax + b$.
    Must we describe the moved cloud from scratch? No. The mean moves with the map, since the mean is linear (T3).
    The covariance is a mean of products of gaps (T2), so it follows too.
    The matrix $A$ stretches, shears or turns the cloud. The vector $b$, for example a commanded step, shifts it.
    The result is again a Gaussian, with a new mean and a new covariance:

    $$x \sim \mathcal{N}(\mu, \Sigma) \quad\Longrightarrow\quad A x + b \sim \mathcal{N}(A\mu + b,\ A \Sigma A^\top).$$

    The input is the belief of section 2: change it there, and this plot follows.
    The EKF uses the same rule with the Jacobian $G$ in place of $A$. It adds the motion noise $Q$: $\bar\Sigma = G \Sigma G^\top + Q$.
    Sources: Thrun, Burgard and Fox, Probabilistic Robotics, sections 3.2 and 3.3. Freiburg deck `10-kalman`, pages 7, 8 and 11.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    _entry = {"min_value": -2.0, "max_value": 2.0, "step": 0.1, "digits": 1, "color": MODEL}
    _shift = {"min_value": -4.0, "max_value": 4.0, "step": 0.1, "digits": 1, "color": MODEL}
    linmap = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{bmatrix} \note{n11}{\tangle{a11}} & \note{n12}{\tangle{a12}} \\"
                r" \note{n21}{\tangle{a21}} & \note{n22}{\tangle{a22}} \end{bmatrix} x"
                r" + \begin{bmatrix} \note{nb1}{\tangle{b1}} \\ \note{nb2}{\tangle{b2}} \end{bmatrix}"
                r" \sim \mathcal{N}\big(A\mu + b,\ A \Sigma A^\top\big)"
            ),
            parameters={
                "a11": {"value": 1.0, **_entry},
                "a12": {"value": 1.0, **_entry},
                "a21": {"value": 0.0, **_entry},
                "a22": {"value": 1.0, **_entry},
                "b1": {"value": 0.0, **_shift},
                "b2": {"value": -3.0, **_shift},
            },
            notes={
                "n11": {"text": "stretches x", "side": "top"},
                "n12": {"text": "mixes y into the new x", "side": "top"},
                "n21": {"text": "mixes x into the new y", "side": "bottom"},
                "n22": {"text": "stretches y", "side": "bottom"},
                "nb1": {"text": "shifts the cloud along x", "side": "top"},
                "nb2": {"text": "shifts the cloud along y", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (linmap,)


@app.cell(hide_code=True)
def _(ObservablePlot, linmap, mo, shape):
    _s, _s0 = shape.values, shape.committed_values
    _m, _m0 = linmap.values, linmap.committed_values
    _mu = belief_mean()
    _cov = covariance_2d(_s["sx"], _s["sy"], _s["rho"])
    _cov0 = covariance_2d(_s0["sx"], _s0["sy"], _s0["rho"])
    map_a = np.array([[_m["a11"], _m["a12"]], [_m["a21"], _m["a22"]]])
    _b = np.array([_m["b1"], _m["b2"]])
    _a0 = np.array([[_m0["a11"], _m0["a12"]], [_m0["a21"], _m0["a22"]]])
    _b0 = np.array([_m0["b1"], _m0["b2"]])
    mean_y, cov_y = affine_gaussian(_mu, _cov, map_a, _b)
    _mean0, _cov_y0 = affine_gaussian(_mu, _cov0, _a0, _b0)
    _x = sample_gaussian(_mu, _cov, 4000, seed=5)
    _y = _x @ map_a.T + _b
    _mc_mean, _mc_cov = _y.mean(axis=0), np.cov(_y.T)
    gap_mc = float(np.max(np.abs(_mc_cov - cov_y)))
    _r = math.sqrt(gate(0.95))

    def _xy(points):
        return [{"x": float(a), "y": float(b)} for a, b in points]

    map_plot = ObservablePlot(
        """
        Plot.plot({
            width, aspectRatio: 1,
            x: { domain: [-5, 7], label: "x [m]" },
            y: { domain: [-5, 7], grid: true, label: "y [m]" },
            marks: [
                Plot.frame({ stroke: "#dddddd" }),
                Plot.dot(xs, { x: "x", y: "y", r: 1.5, fill: "#c4c4c4", fillOpacity: 0.7, clip: true }),
                Plot.dot(ys, { x: "x", y: "y", r: 1.5, fill: "#555555", fillOpacity: 0.55, clip: true }),
                Plot.line(inEll, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 1.2, strokeOpacity: 0.7, clip: true }),
                Plot.line(before, { x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(outEll, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2.5, clip: true }),
                Plot.arrow([move], { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: "#6f5cbd", strokeWidth: 2, clip: true }),
                Plot.dot([m0], { x: "x", y: "y", r: 5, stroke: "#246bce", strokeWidth: 2, fill: "white" }),
                Plot.dot([m1], { x: "x", y: "y", r: 5, fill: "#246bce", clip: true }),
            ],
        })
        """,
        variables={
            "xs": _xy(_x[:400]),
            "ys": _xy(_y[:400]),
            "inEll": _xy(ellipse_points(_mu, _cov, _r)),
            "before": _xy(ellipse_points(_mean0, _cov_y0, _r)),
            "outEll": _xy(ellipse_points(mean_y, cov_y, _r)),
            "move": {"x1": float(_mu[0]), "y1": float(_mu[1]), "x2": float(mean_y[0]), "y2": float(mean_y[1])},
            "m0": {"x": float(_mu[0]), "y": float(_mu[1])},
            "m1": {"x": float(mean_y[0]), "y": float(mean_y[1])},
        },
        width=420,
        height=420,
    )
    mo.vstack(
        [
            linmap,
            mo.hstack(
                [
                    map_plot,
                    mo.md(
                        rf"""
                        $A\mu + b = ({rounded(mean_y[0], 2):.2f}, {rounded(mean_y[1], 2):.2f})$.
                        The {len(_y):,} mapped samples have the mean $({rounded(_mc_mean[0], 2):.2f}, {rounded(_mc_mean[1], 2):.2f})$.

                        $A\Sigma A^\top$ has the entries {rounded(cov_y[0, 0], 3):.3f}, {rounded(cov_y[0, 1], 3):.3f} and {rounded(cov_y[1, 1], 3):.3f}.
                        The samples give {rounded(_mc_cov[0, 0], 3):.3f}, {rounded(_mc_cov[0, 1], 3):.3f} and {rounded(_mc_cov[1, 1], 3):.3f}.

                        Light gray: samples $x$ of the belief, with its 95&nbsp;% ellipse in thin orange.
                        Dark gray: the same samples after the map.
                        Thick orange: the 95&nbsp;% ellipse of $\mathcal{{N}}(A\mu + b, A\Sigma A^\top)$.
                        Open blue dot: $\mu$. Filled blue dot: $A\mu + b$.
                        Purple arrow: the mean moves from $\mu$ to $A\mu + b$.
                        Dashed gray, while you drag: the thick ellipse from before the drag.
                        """
                    ),
                ],
                justify="start",
                align="center",
                gap=1.5,
                widths=[0, 1],
            ),
        ],
        gap=0.6,
    )
    return cov_y, gap_mc, map_a


@app.cell(hide_code=True)
def _(cov_y, gap_mc, map_a, mo, sigma2d):
    _det_a = float(np.linalg.det(map_a))
    # A live sentence only for a flat map, so the text does not answer task 3 before the drag.
    _rank_text = {
        0: r"Now $A = 0$: every sample lands on the point $b$.",
        1: r"Now $\det A = 0$: the cloud collapses onto a line through $b$.",
        2: "",
    }[int(np.linalg.matrix_rank(map_a))]
    mo.md(rf"""
    **Analogy.** Draw an ellipse on a rubber sheet. Stretch, shear or turn the sheet, and the ellipse stays an ellipse.
    Slide the sheet, and the ellipse moves without a change of shape.

    **Do.** Predict first, then drag to check:

    1. Drag the two entries of $b$. Does the shape of the thick ellipse change?
    2. Set $A$ to the identity matrix, then set its top-left entry to 2. By what factor does the variance along $x$ grow?
    3. Make the second row of $A$ equal to the first row. What shape does the cloud take?

    **Observe.** Now $\lvert \det A \rvert = {abs(_det_a):.2f}$, so the ellipse area changes by this factor.
    Check: $\det(A \Sigma A^\top) = {max(0.0, float(np.linalg.det(cov_y))):.3f}$ and $(\det A)^2 \det \Sigma = {_det_a**2 * float(np.linalg.det(sigma2d)):.3f}$.
    {_rank_text} The sampled covariance differs from $A \Sigma A^\top$ by at most {gap_mc:.3f}.
    In [`kalman.py`](../../fundamentals/closed_loop/kalman.py), `predict` adds the motion noise $F R_v F^\top$ to exactly this product.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_map = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_map])
    return (check_map,)


@app.cell(hide_code=True)
def _(check_map, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_map.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _g = gate(0.95)
    mo.accordion(
        {
            r"Derivation: the bell has area 1, and the band ignores $\mu$ and $\sigma$": mo.md(r"""
            Why check the area? A density must have the whole area 1 (T1).
            Why substitute? The gap from $\mu$, counted in units of $\sigma$, removes both numbers.
            So substitute $u = (x - \mu)/\sigma$, with $dx = \sigma\,du$:

            $$\int_{-\infty}^{\infty} \frac{1}{\sqrt{2\pi}\,\sigma} \exp\!\Big(-\frac{(x-\mu)^2}{2\sigma^2}\Big)\,dx = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^{\infty} e^{-u^2/2}\,du = 1.$$

            The last step is the Gauss integral $\int e^{-u^2/2}\,du = \sqrt{2\pi}$.
            The same substitution turns the band $|x - \mu| \le k\sigma$ into $|u| \le k$, so $\mu$ and $\sigma$ drop out.
            The band probability is $\operatorname{erf}(k/\sqrt{2})$.
            Why two derivatives? The sign of the second derivative says where the curve bends down.
            Two derivatives give $p''(x) = p(x)\,\big((x-\mu)^2 - \sigma^2\big)/\sigma^4$: the curve bends down only between $\mu - \sigma$ and $\mu + \sigma$.
            `test_density_has_area_one_mean_mu_and_variance_sigma2`, `test_band_probability_matches_a_grid_integral_and_the_table` and `test_peak_and_bend_points` check this.
            """),
            r"Derivation: $\Sigma$ from $\sigma_x$, $\sigma_y$ and $\rho$": mo.md(r"""
            Why start from independent numbers? They share no link, so the recipe alone sets the link between $x$ and $y$.
            Build two linked errors from two independent standard normal numbers $u_1$ and $u_2$:

            $$x = \sigma_x u_1, \qquad y = \sigma_y\big(\rho\, u_1 + \sqrt{1-\rho^2}\, u_2\big).$$

            Why the root $\sqrt{1-\rho^2}$? It keeps the spread of $y$ at $\sigma_y$ for every $\rho$.
            Variances and covariances are means of products (T2), and the mean is linear (T3).
            Then $\operatorname{Var} x = \sigma_x^2$ and $\operatorname{Var} y = \sigma_y^2\,(\rho^2 + 1 - \rho^2) = \sigma_y^2$.
            The cross term gives $\operatorname{Cov}(x, y) = \rho\,\sigma_x\sigma_y$: the off-diagonal entry of $\Sigma$.
            In matrix form this recipe is $\Sigma = L L^\top$ with the Cholesky factor $L$. The helper `sample_gaussian` uses it.
            `test_covariance_matches_correlated_pairs` builds such pairs and compares their covariance with `covariance_2d`.
            """),
            "Derivation: the ellipse and the probability inside it": mo.md(rf"""
            Why whiten? A circle is easier than a tilted ellipse. Undo the recipe of the previous derivation.
            Write $\Sigma = L L^\top$ and set $w = L^{{-1}}(z - \mu)$. Then

            $$d_M^2 = (z-\mu)^\top L^{{-\top}} L^{{-1}} (z-\mu) = w^\top w = w_1^2 + w_2^2.$$

            So the points with $d_M = c$ form the circle $|w| = c$, and $z = \mu + L w$ maps this circle onto an ellipse.
            Why compare with a radius? A gap means more along a short axis of the ellipse than along a long one.
            Let $e$ be the unit vector along $z - \mu$. The point $\mu + r_e\, e$ lies on the $d_M = 1$ ellipse when $r_e^2\, e^\top \Sigma^{{-1}} e = 1$.
            So $d_M = |z - \mu| \sqrt{{e^\top \Sigma^{{-1}} e}} = |z - \mu| / r_e$: the gap over the radius $r_e$ of this ellipse.

            Why ask for the mass inside? A gate needs the bound that holds a chosen probability.
            For $z$ drawn from $\mathcal{{N}}(\mu, \Sigma)$, the vector $w$ has the covariance $L^{{-1}} \Sigma L^{{-\top}} = I$: two independent standard normal numbers.
            Their joint density is $e^{{-r^2/2}}/(2\pi)$, with $r = |w|$. In polar coordinates the area element is $r\,dr\,d\varphi$.
            The angle integral gives $2\pi$ and cancels the $2\pi$ of the density. So the mass inside the radius $c$ is

            $$P(d_M \le c) = \int_0^c r\, e^{{-r^2/2}}\, dr = 1 - e^{{-c^2/2}}.$$

            Thus $d_M^2$ follows the chi-square distribution with 2 degrees of freedom: NIST/SEMATECH e-Handbook, section 1.3.6.6.6.
            For 95&nbsp;% the bound is $c^2 = -2 \ln 0.05 = {_g:.3f}$. The chi-square table of the e-Handbook, section 1.3.6.7.4, gives the same value.
            In 1D the band $k = 2$ holds {100 * band_probability(2.0):.1f}&nbsp;%. In 2D the ellipse $d_M = 2$ holds only {100 * ellipse_mass(4.0):.1f}&nbsp;%.
            `test_whitening_gives_d_m_and_unit_covariance` checks $w^\top w = d_M^2$ and the covariance $I$ of $w$.
            `test_d_m_is_the_gap_over_the_ellipse_radius` reads the radius $r_e$ off the drawn $d_M = 1$ ellipse.
            `test_ellipse_mass_matches_a_grid_integral` compares $1 - e^{{-c^2/2}}$ with a grid sum of the density.
            """),
            "Derivation: the linear map": mo.md(r"""
            Why start with the mean? The covariance is a mean of products of gaps from the mean (T2).
            Expectation is linear (T3): $E[Ax + b] = A\,E[x] + b = A\mu + b$.
            Why subtract the mean? The covariance only sees the gaps.
            The shift cancels in the deviation from the mean: $Ax + b - (A\mu + b) = A(x - \mu)$. So

            $$\operatorname{Cov}(Ax + b) = E\big[A(x-\mu)(x-\mu)^\top A^\top\big] = A\,E\big[(x-\mu)(x-\mu)^\top\big]\,A^\top = A \Sigma A^\top.$$

            The shift $b$ never enters $A \Sigma A^\top$: it moves only the mean.
            Why is the result again a Gaussian, not only some cloud with this mean and covariance?
            For an invertible $A$ the change of variables gives $p_y(y) = p_x\big(A^{-1}(y - b)\big)/\lvert \det A \rvert$, again a Gaussian density.
            Why look at areas? A map scales every area by $\lvert \det A \rvert$ ([Matrices as maps](01_linear_maps.py), section 1).
            The ellipse $d_M \le c$ has the area $\pi c^2 \sqrt{\det \Sigma}$.
            The rule $\det(A \Sigma A^\top) = (\det A)^2 \det \Sigma$ makes this area scale by $\lvert \det A \rvert$.
            A matrix with $\det A = 0$ and $A \ne 0$ maps the plane onto a line. Then the cloud collapses onto a line through $b$.
            With $A = 0$, every sample lands on the point $b$.
            `test_affine_map_matches_monte_carlo` checks the mean and the covariance with samples.
            `test_affine_density_matches_the_change_of_variables` checks the density.
            `test_ellipse_area_scales_with_abs_det_a` measures both ellipse areas with the shoelace formula.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _mu = belief_mean()
    _sx, _sy = 1.5, 0.5
    _cov = covariance_2d(_sx, _sy, 0.0)
    _ra, _rb = np.array([3.0, 1.0]), np.array([1.0, 2.5])
    _da, _db = mahalanobis2(_ra, _mu, _cov), mahalanobis2(_rb, _mu, _cov)
    _g = gate(0.95)
    # A sensor with noise: S = H Sigma H^T + R with H = I.
    _noise = 0.25
    _db_noisy = mahalanobis2(_rb, _mu, _cov + _noise * np.eye(2))

    def _verdict(d2):
        return "accepts" if d2 <= _g else "rejects"

    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A robot believes it stands at $\mu = ({_mu[0]:.0f}, {_mu[1]:.0f})$ m, with $\sigma_x = {_sx}$ m, $\sigma_y = {_sy}$ m and $\rho = 0$.
            A perfect position sensor, without noise, gives reading A $({_ra[0]:.0f}, {_ra[1]:.0f})$ and reading B $({_rb[0]:.0f}, {_rb[1]:.1f})$.
            Which reading surprises the filter more? Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    Reading {'B' if _db > _da else 'A'}. For A, $d_M^2 = ({_ra[0] - _mu[0]:.0f}/{_sx})^2 = {_da:.2f}$. For B, $d_M^2 = ({_rb[1] - _mu[1]:.1f}/{_sy})^2 = {_db:.2f}$.
                    B is closer in meters, {np.linalg.norm(_rb - _mu):.1f} m against {np.linalg.norm(_ra - _mu):.1f} m, but it lies along the short axis, where $\sigma_y = {_sy}$ m.
                    A 95&nbsp;% gate with $d_M^2 \le {_g:.3f}$ {_verdict(_da)} A and {_verdict(_db)} B.
                    A real sensor with the noise $R = {_noise}\,I\,\mathrm{{m}}^2$ gives $S = \Sigma + R$.
                    Then B has $d_M^2 = {_db_noisy:.2f}$, and the gate {_verdict(_db_noisy)} it.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the ellipse.
            Then read Bishop, Pattern Recognition and Machine Learning, section 2.3.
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
