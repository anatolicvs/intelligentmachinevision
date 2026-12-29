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
    """Start values of sections 1 and 2.

    The defaults of BeamModel in fundamentals/mcl/sensor_models.py: r_max, the maximum range (m); sigma_hit,
    the noise of a hit (m); lam, the rate of the short part (1/m); z_short, z_max, z_rand, the weights of three
    causes (z_hit takes the rest). Our choice, not fields of BeamModel: z_exp, the range to the mapped wall (m),
    and z, the first reading of section 1 (m).
    """
    return {"r_max": 8.0, "sigma_hit": 0.2, "lam": 0.5, "z_short": 0.10, "z_max": 0.05, "z_rand": 0.05,
            "z_exp": 5.0, "z": 3.5}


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
    """ln(z_c p_c(z)) of the causes c = hit, short, rand for readings 0 <= z < r_max, shape (3, n).

    -inf where a part is 0. w = (z_hit, z_short, z_max, z_rand).
    The log form stays exact deep in the Gaussian tail, where p_hit underflows.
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
    """Bayes rule over the causes: P(hit | z), P(short | z), P(rand | z) = z_c p_c(z) / p(z), shape (3, n).

    Each column sums to 1. These shares are the E-step of the standard EM fit of a mixture, as in fit_beam_model
    of fundamentals/mcl/sensor_models.py. Table 6.2 of Thrun, Burgard, Fox (2005) fits the same parameters, but its
    E-step divides the unweighted p_c(z) by their sum: it leaves out the weights z_c.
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
    """Distance d from each point (px, py) to the nearest wall segment, and the nearest point itself. Exact geometry.

    For the wall from a to b, the foot point a + t (b - a) has t = (p - a).(b - a) / |b - a|^2, clipped to [0, 1].
    """
    px, py = np.broadcast_arrays(np.asarray(px, dtype=float), np.asarray(py, dtype=float))
    ax, ay = walls[:, 0], walls[:, 1]
    bx, by = walls[:, 2] - ax, walls[:, 3] - ay
    dx, dy = px[..., None] - ax, py[..., None] - ay
    t = np.clip((dx * bx + dy * by) / (bx * bx + by * by), 0.0, 1.0)
    ex, ey = dx - t * bx, dy - t * by  # from the foot point on each wall to the point
    i = (ex * ex + ey * ey).argmin(axis=-1)[..., None]
    ex, ey = np.take_along_axis(ex, i, axis=-1)[..., 0], np.take_along_axis(ey, i, axis=-1)[..., 0]
    return np.hypot(ex, ey), np.stack([px - ex, py - ey], axis=-1)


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
    """ln w = -sum_k d_k^2 / (2 sigma^2) for each pose row (x, y, theta): the log of prod_k exp(-d_k^2 / (2 sigma^2)).

    d_k is the distance from the end point of beam k to the nearest wall. A max-range reading has no end point,
    so it is skipped, as in Thrun, Burgard, Fox (2005), Table 6.3.
    """
    p = np.atleast_2d(np.asarray(poses, dtype=float))
    keep = z < r_max
    heading = p[:, 2:3] + angles[keep][None, :]
    d, _ = nearest_wall(p[:, :1] + z[keep] * np.cos(heading), p[:, 1:2] + z[keep] * np.sin(heading), walls)
    return -(d ** 2).sum(axis=1) / (2.0 * sigma ** 2)


@app.function
def half_width(xs, log_w, best=None):
    """Half width at half weight of the peak of w = exp(log_w) around the index best, by linear interpolation.

    best defaults to the top of log_w. Points higher than the peak count as above half, so a higher peak next to
    it joins its region.
    """
    best = int(np.argmax(log_w)) if best is None else int(best)
    w = np.exp(np.minimum(log_w - log_w[best], 0.0))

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
def x_slice(xs, py, th, z, angles, walls, sigma):
    """ln w of the particles (x, py, th) for each x in xs: the slice of the field along x."""
    return lf_log_weight(np.stack([xs, np.full_like(xs, py), np.full_like(xs, th)], axis=1), z, angles, walls, sigma)


@app.function
def peak_of_slice(xs, log_w, py, th, z, angles, walls, sigma):
    """Best x and half width at half weight of the highest peak of the slice log_w = x_slice(xs, py, th, ...).

    At a small sigma a peak is narrower than one step of xs. Then xs can miss its top, and a lower peak can look
    highest. So 801 points around each of the 3 highest local maxima of xs search for the best x.
    Then 801 points around the best x measure its peak. The points reach 0.1 m, or 4 half widths on xs
    if that is more, to each side.
    """
    up = np.concatenate([[True], log_w[1:] >= log_w[:-1]])
    down = np.concatenate([log_w[:-1] >= log_w[1:], [True]])
    tops = np.flatnonzero(up & down)
    best_x, best_lw, reach = 0.0, -np.inf, 0.1
    for i in tops[np.argsort(-log_w[tops], kind="stable")[:3]]:
        r = max(0.1, 4.0 * half_width(xs, log_w, i))
        fine = float(xs[i]) + np.linspace(-r, r, 801)
        fine_w = x_slice(fine, py, th, z, angles, walls, sigma)
        if fine_w.max() > best_lw:
            best_x, best_lw, reach = float(fine[int(np.argmax(fine_w))]), float(fine_w.max()), r
    fine = best_x + np.linspace(-reach, reach, 801)
    fine_w = x_slice(fine, py, th, z, angles, walls, sigma)
    return float(fine[int(np.argmax(fine_w))]), half_width(fine, fine_w)


@app.function
def nearest_foot(ex, ey, walls):
    """Index i of the nearest wall of each point (ex, ey), and the place t of the foot point on the line of wall i.

    t = (p - a).(b - a) / |b - a|^2 before the clip to [0, 1]: 0 < t < 1 inside the wall, else the nearest point
    is a wall end. The choice of the wall uses the clipped foot point, as nearest_wall does.
    """
    ex, ey = np.broadcast_arrays(np.asarray(ex, dtype=float), np.asarray(ey, dtype=float))
    ax, ay = walls[:, 0], walls[:, 1]
    bx, by = walls[:, 2] - ax, walls[:, 3] - ay
    dx, dy = ex[..., None] - ax, ey[..., None] - ay
    t = (dx * bx + dy * by) / (bx * bx + by * by)  # foot point on each wall: 0 at its start, 1 at its end
    tc = np.clip(t, 0.0, 1.0)
    i = ((dx - tc * bx) ** 2 + (dy - tc * by) ** 2).argmin(axis=-1)
    return i, np.take_along_axis(t, i[..., None], axis=-1)[..., 0]


@app.function
def x_votes(pose, z, angles, walls, r_max=8.0):
    """Number of beams whose miss d_k changes when the particle moves along x: half the curvature of sum_k d_k^2.

    At a wall along y (at x = c), d_k^2 = (end point x - c)^2 has the curvature 2 in x; so has d_k^2 at the end
    of a wall. At a wall along x, d_k does not change with x: curvature 0. A slanted wall with unit normal n
    gives 2 n_x^2. Max-range readings have no end point, as in lf_log_weight.
    """
    keep = z < r_max
    i, t = nearest_foot(*end_points(pose, z[keep], angles[keep]), walls)
    bx, by = walls[i, 2] - walls[i, 0], walls[i, 3] - walls[i, 1]
    return float(np.where((t > 0.0) & (t < 1.0), by ** 2 / (bx ** 2 + by ** 2), 1.0).sum())


@app.function
def wall_feature(ex, ey, walls):
    """Label of the nearest wall feature of each point: i for the inside of wall i, len(walls) + j for wall end j.

    Two walls that meet share the label of their common end, so a point that passes a corner keeps its label.
    """
    i, t = nearest_foot(ex, ey, walls)
    _, end = np.unique(np.round(walls.reshape(-1, 2), 9), axis=0, return_inverse=True)
    end = len(walls) + np.reshape(end, (-1, 2))  # the labels of the start and of the end of each wall
    return np.where(t <= 0.0, end[i, 0], np.where(t >= 1.0, end[i, 1], i))


@app.function
def switching_beams(best_x, hw, py, th, z, angles, walls, r_max=8.0):
    """Number of beams that switch to another wall or wall end between best_x - hw and best_x + hw.

    81 particles (x, py, th) span the peak. A beam counts if its label of wall_feature differs at one of them.
    While no beam switches, sum_k d_k^2 is one quadratic in x there, and x_votes gives its curvature.
    """
    keep = z < r_max
    ex, ey = end_points((best_x + np.linspace(-hw, hw, 81)[:, None], py, th), z[keep], angles[keep])
    labels = wall_feature(ex, ey, walls)
    return int((labels != labels[40]).any(axis=0).sum())


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Name the four causes of a range reading in the beam model, and the density of each.",
         "hit: Gaussian around $z_{\\mathrm{exp}}$. short: exponential before $z_{\\mathrm{exp}}$. max: point mass at $r_{\\mathrm{max}}$. "
         "rand: uniform on [0, $r_{\\mathrm{max}}$)."),
        ("Why is $p_{\\mathrm{short}}$ exponential, and what does eta do?",
         "People stand at random along the beam, lambda per meter. Nobody in the first z meters has the chance "
         "$e^{-\\lambda  z}$. The factor eta = 1/(1 - $e^{-\\lambda  z_{exp}}$) gives the part before the wall the area 1."),
        ("Why must $z_{\\mathrm{rand}}$ stay above 0 in a particle filter?",
         "It puts the floor $z_{\\mathrm{rand}}$/$r_{\\mathrm{max}}$ under p(z). Without it, one surprising reading can push the weight "
         "of the right particle to almost 0."),
        ("What does the likelihood field look at, and what does it ignore?",
         "Only the end point of each beam and its distance d to the nearest wall. "
         "It ignores the path of the beam, so it sees through walls."),
        ("You halve sigma in the likelihood field. What happens to ln w of a particle?",
         "ln w = -sum $d_{k}^{2}$ / (2 $\\sigma^{2}$) becomes 4 times as large in size. The weights get much sharper."),
        ("Why is the peak of w along x narrower than sigma, and by how much?",
         "Only the n beams whose miss changes with x vote on x. Their misses end on walls along y or at wall ends. "
         "They give a Gaussian in x with the spread sigma / sqrt(n). It halves at sigma sqrt(2 ln 2 / n). "
         "This holds while no beam switches to another wall or wall end inside the peak."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Total probability over causes",
         r"The density of a reading sums over its causes: $p(z) = \sum_c P(c)\,p(z \mid c)$."),
        ("T2", "Bayes: prior times likelihood",
         r"Bayes rule: $P(c \mid z) = P(c)\,p(z \mid c) / p(z)$."),
        ("T3", "Independent chances multiply",
         "The chance that independent events all happen is the product of their chances."),
        ("T4", "Gaussian: falls with squared miss",
         r"A Gaussian density with mean 0 and standard deviation $\sigma$ is proportional to $\exp(-d^2/(2\sigma^2))$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Short readings: exponential", ["T3"]),
        ("M", "Beam model: four weighted causes", ["T1", "S"]),
        ("C", "Share of each cause", ["M", "T2"]),
        ("F", "Field: sum of squared misses", ["T3", "T4"]),
        ("G", "Score a scan, explain each reading", ["C", "F"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Cause A has the prior 0.1 and fits the reading 5 times as well as cause B (prior 0.9). "
                    "What is the share of A after the reading?",
         "About 36 %", ["About 10 %", "About 83 %", "About 50 %"],
         r"Bayes rule weighs each cause by prior times fit: $0.1 \cdot 5 / (0.1 \cdot 5 + 0.9 \cdot 1) = 0.36$. "
         "The answer 10 % keeps the prior and ignores the reading. The answer 83 % = 5/6 ignores the prior. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 1."),
        ("footing", "On each of 10 pieces of a beam a person stands with the chance 0.1, independently. "
                    "What is the chance that nobody stands on any piece?",
         "About 0.35", ["0", "0.9", "About 0.65"],
         r"Independent chances multiply: $0.9^{10} = 0.35$. "
         r"The answer 0 adds the ten chances. A sum holds only if two pieces can never both hold a person. "
         "If this was new, read [Bayes rule](../foundations/04_bayes_rule.py), section 2."),
        ("footing", "At one standard deviation from its mean, a Gaussian density is what share of its peak?",
         "exp(-1/2), about 0.61", ["1/2, exactly half", "exp(-1), about 0.37"],
         r"The density falls as $\exp(-d^2/(2\sigma^2))$. At $d = \sigma$ this is $e^{-1/2} = 0.61$. "
         r"The answer $e^{-1}$ forgets the factor 2 under $\sigma^2$. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 1."),
        (1, "$z_{\\mathrm{rand}}$ = 0.05 and $r_{\\mathrm{max}}$ = 8 m. What is the lowest value of p(z) for readings below $r_{\\mathrm{max}}$?",
         "0.00625 per m", ["0 per m", "0.05 per m", "0.4 per m"],
         r"The random part adds $z_{rand}/r_{max} = 0.05/8$ at every reading below $r_{max}$. "
         r"The answer 0 forgets this floor. The answer 0.05 forgets that $p_{rand}$ spreads its area over $r_{max}$."),
        (1, "A reading lies exactly on the mapped wall, z = $z_{\\mathrm{exp}}$. Which cause gets the largest share?",
         "The hit", ["The short part", "The random part"],
         r"At $z_{exp}$ the hit density peaks, and $z_{hit}$ is the largest weight. "
         r"The answer 'short part' forgets that $p_{short}$ is 0 from $z_{exp}$ on: people stand before the wall."),
        (2, "You double lambda. Where do the short readings go?",
         "Closer to the robot", ["Farther from the robot", "Nowhere: they stay put"],
         "More people per meter means the first person stands nearer. The mean short reading of the Observe paragraph falls. "
         r"The answer 'farther' reads $\lambda$ as a distance, not as people per meter."),
        (2, "lambda = 0.5 per m and $z_{\\mathrm{exp}}$ = 5 m. What share of the beams do people cut?",
         "About 92 %", ["About 8 %", "About 50 %", "100 %"],
         r"The share is $1 - e^{-\lambda z_{exp}} = 1 - e^{-2.5} = 0.92$. "
         r"The answer 8 % is $e^{-2.5}$, the chance that nobody stands in the way. The answer 50 % reads $\lambda$ as a share."),
        (3, "You halve sigma. What happens to ln w of a particle?",
         "It grows 4 times in size", ["It grows 2 times in size", "It stays the same", "It shrinks to half its size"],
         r"$\ln w = -\sum_k d_k^2 / (2\sigma^2)$: half the $\sigma$ gives $\sigma^2/4$, so $\ln w$ is 4 times as large in size. "
         r"The answer 2 times treats $\sigma$ as if it stood without its square."),
        (3, "Only n beams have a miss that changes with x. How does the width of the peak along x change with n?",
         "It shrinks like 1/sqrt(n)", ["It shrinks like 1/n", "It stays at sigma sqrt(2 ln 2)"],
         r"The $n$ beams give $\ln w = -n\,(x - \bar c)^2 / (2\sigma^2)$: a Gaussian with the spread $\sigma/\sqrt{n}$. "
         r"They average their noise, as $n$ measurements of one number do. The answer $1/n$ forgets the square root."),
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
    # short and random at 2.0 m, all three at 4.5 m, random only at 6.5 m.
    # A share p counted from n readings has the standard error sqrt(p (1 - p) / n). The expected counts and shares
    # give at most 0.0061 (4.5 m: n = 3,309, p = 0.855). The test asserts that its own counts give less than 0.0065.
    # In a window a share differs from its value at z0 by at most 0.0011. So the tolerance 0.035 leaves more than
    # 5.5 expected standard errors for each share. Five shares are random (two at 2.0 m, three at 4.5 m),
    # so a correct model fails with a probability below 1e-6.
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
        assert np.all(np.sqrt(counted * (1.0 - counted) / near.sum()) < 0.0065)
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
    # The nearest point q lies on a wall, at the distance d from the point.
    assert np.allclose(np.hypot(px - q[:, 0], py - q[:, 1]), d)
    assert np.all(nearest_wall(q[:, 0], q[:, 1], walls)[0] < 1e-9)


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
    # With the noisy scan, a brute-force search over 2,601 poses (steps 0.05 m and 0.05 rad) ranks the truth first.
    gx, gy, gt = np.meshgrid(np.linspace(2.0, 2.8, 17), np.linspace(1.2, 2.0, 17), np.linspace(0.1, 0.5, 9),
                             indexing="ij")
    poses = np.stack([gx.ravel(), gy.ravel(), gt.ravel()], axis=1)
    best = poses[lf_log_weight(poses, s["z"], s["angles"], walls, 0.2).argmax()]
    assert np.allclose(best, s["truth"], rtol=0.0, atol=1e-9)


@app.function
def test_the_log_weight_sums_the_squared_misses():
    # An independent loop over the beams: points as complex numbers, the distance to each wall segment by hand.
    s, walls = scan_setup(), room()
    a, b = walls[:, 0] + 1j * walls[:, 1], walls[:, 2] + 1j * walls[:, 3]
    for pose in [s["truth"], np.array(s["start"]), np.array([1.1, 2.7, -2.0])]:
        total = 0.0
        for zk, ak in zip(s["z"], s["angles"]):
            e = complex(pose[0], pose[1]) + zk * np.exp(1j * (pose[2] + ak))
            u = np.clip(((e - a) / (b - a)).real, 0.0, 1.0)  # foot point on each wall: 0 at its start, 1 at its end
            total += float(np.abs(e - (a + u * (b - a))).min()) ** 2
        lw = float(lf_log_weight(pose, s["z"], s["angles"], walls, 0.2)[0])
        assert math.isclose(lw, -total / (2.0 * 0.2 ** 2), rel_tol=1e-9)
        # The end points of the plot give the same sum of squared misses, -2 sigma^2 ln w.
        d, _ = nearest_wall(*end_points(pose, s["z"], s["angles"]), walls)
        assert math.isclose(float((d ** 2).sum()), -2.0 * 0.2 ** 2 * lw, rel_tol=1e-9)
        # Half the sigma gives 4 times the ln w.
        assert math.isclose(float(lf_log_weight(pose, s["z"], s["angles"], walls, 0.1)[0]), 4.0 * lw, rel_tol=1e-12)
    # A max-range reading has no end point. The field skips it, as if the beam were not there.
    z = s["z"].copy()
    z[5] = s["r_max"]
    other = np.arange(z.size) != 5
    pose = np.array(s["start"])
    with_max = float(lf_log_weight(pose, z, s["angles"], walls, 0.2)[0])
    assert math.isclose(with_max, float(lf_log_weight(pose, z[other], s["angles"][other], walls, 0.2)[0]), rel_tol=1e-12)


@app.function
def test_half_width_of_a_gaussian():
    # exp(-(x - c)^2 / 2 s^2) falls to 1/2 at a distance s sqrt(2 ln 2) from c.
    xs = np.linspace(-3.0, 3.0, 6001)
    s = 0.37
    assert abs(half_width(xs, -0.5 * ((xs - 0.4) / s) ** 2) - s * math.sqrt(2.0 * math.log(2.0))) < 1e-4
    # A second Gaussian with the spread 0.2, twice as high, at x = -2. By default half_width measures its peak.
    # Given the index of x = 0.4, it measures the lower peak there.
    lw = np.logaddexp(-0.5 * ((xs - 0.4) / s) ** 2, math.log(2.0) - 0.5 * ((xs + 2.0) / 0.2) ** 2)
    assert abs(half_width(xs, lw) - 0.2 * math.sqrt(2.0 * math.log(2.0))) < 1e-4
    assert abs(half_width(xs, lw, int(np.argmin(np.abs(xs - 0.4)))) - s * math.sqrt(2.0 * math.log(2.0))) < 1e-4


@app.function
def test_the_slice_measures_a_peak_narrower_than_its_grid():
    # At sigma = 0.02 the peak of w along x is about 0.012 m wide, less than one 0.02 m step of the plotted slice.
    # At sigma = 1.0 its half width is 0.32 m to 0.55 m, more than the shortest reach of peak_of_slice, 0.1 m.
    # At y = 0.86 m and heading -0.26 rad the slice has two peaks of almost the same height, at 2.04 m and 2.31 m.
    # The 0.02 m grid puts the lower one first.
    # Reference: on 4,001 points, half the distance between the outermost x with w >= 1/2 of the top.
    # The points reach 0.1 m to each side (steps of 0.00005 m), or 0.8 m at sigma = 1.0 (steps of 0.0004 m).
    s, walls = scan_setup(), room()
    args = (s["z"], s["angles"], walls)
    xs = np.round(np.arange(0.2, 5.8001, 0.02), 4)
    for py, th in [(1.6, 0.3), (1.5, 0.36), (0.86, -0.26)]:
        # ln w scales with 1 / sigma^2, so the best x of the whole slice does not depend on sigma.
        top = x_slice(np.arange(0.2, 5.8, 0.001), py, th, *args, 1.0).max()
        for sigma in (0.02, 0.05, 0.2, 1.0):
            best, hw = peak_of_slice(xs, x_slice(xs, py, th, *args, sigma), py, th, *args, sigma)
            dense = best + np.linspace(-1.0, 1.0, 4001) * (0.8 if sigma > 0.2 else 0.1)
            lw = x_slice(dense, py, th, *args, sigma)
            above = dense[lw >= lw.max() - math.log(2.0)]
            assert abs(hw / (0.5 * (above.max() - above.min())) - 1.0) < 0.01, (py, th, sigma, hw)
            # The peak is the best of the whole slice: no x in 0.001 m steps from 0.2 m to 5.8 m beats it.
            assert lw.max() >= top / sigma ** 2 - 1e-3, (py, th, sigma, best)


@app.function
def test_beams_across_x_set_the_width_of_the_peak():
    # x_votes counts the beams whose miss changes with x. A central difference of sum_k d_k^2 checks the count.
    s, walls = scan_setup(), room()
    args = (s["z"], s["angles"], walls)
    h = 1e-4
    for pose in [s["truth"], np.array(s["start"]), np.array([2.46, 1.3, 0.5])]:
        sq = -2.0 * lf_log_weight(pose + np.array([[-h, 0.0, 0.0], [0.0, 0.0, 0.0], [h, 0.0, 0.0]]), *args, 1.0)
        assert abs((sq[0] - 2.0 * sq[1] + sq[2]) / (2.0 * h * h) - x_votes(pose, *args)) < 1e-4
    # Near the truth, n beams give ln w = -n (x - c)^2 / (2 sigma^2) + const: w halves at sigma sqrt(2 ln 2 / n).
    n = x_votes(s["truth"], *args)
    xs = s["truth"][0] + np.arange(-2000, 2001) * 0.00005
    for sigma in (0.05, 0.2):
        hw = half_width(xs, x_slice(xs, s["truth"][1], s["truth"][2], *args, sigma))
        assert abs(hw / (sigma * math.sqrt(2.0 * math.log(2.0) / n)) - 1.0) < 0.005


@app.function
def test_beams_that_switch_walls_change_the_width():
    # The count of x_votes at the best x sets the width only while no beam switches to another wall or wall end.
    # Independent count of the switches: a beam keeps one wall or wall end exactly when its d_k^2 is one quadratic
    # in x across the peak. Then its second differences stay constant. A switch adds a kink or a new curvature.
    s, walls = scan_setup(), room()
    args = (s["z"], s["angles"], walls)
    keep = s["z"] < s["r_max"]
    xs = np.round(np.arange(0.2, 5.8001, 0.02), 4)
    # The true pose: no beam switches, and the count predicts the width.
    # y = 1.46 m, heading 0.96 rad: 6 beams switch, and the peak is 2.8 times as wide as the count predicts.
    # y = 1.48 m, heading 0.46 rad, sigma = 0.05 m: 1 beam switches, and the peak is 1.6 times as wide.
    # y = 3.22 m, heading -1.12 rad: beam 4 ends 6 mm below the top wall. For about 12 mm of the peak it ends
    # nearer to the stub, then it returns to the top wall. Its dip of at most 0.006^2 m^2 leaves the width as it is.
    for py, th, sigma, n_switch, wide in [(1.6, 0.3, 0.2, 0, False), (1.46, 0.96, 0.2, 6, True),
                                          (1.48, 0.46, 0.05, 1, True), (3.22, -1.12, 0.2, 1, False)]:
        best, hw = peak_of_slice(xs, x_slice(xs, py, th, *args, sigma), py, th, *args, sigma)
        ratio = hw / (sigma * math.sqrt(2.0 * math.log(2.0) / x_votes(np.array([best, py, th]), *args)))
        k = switching_beams(best, hw, py, th, *args)
        x = np.linspace(best - hw, best + hw, 4001)
        d, _ = nearest_wall(x[:, None] + s["z"][keep] * np.cos(th + s["angles"][keep]),
                            py + s["z"][keep] * np.sin(th + s["angles"][keep]), walls)
        second = np.diff(d ** 2, 2, axis=0) / (x[1] - x[0]) ** 2  # row 1999 belongs to x = best
        assert k == n_switch == int((np.abs(second - second[1999]) > 1e-3).any(axis=0).sum()), (py, th, k)
        assert (ratio > 1.15) if wide else (abs(ratio - 1.0) < 1e-3), (py, th, ratio)


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Only the cut share draws random numbers; its false-failure chance is stated there.
    assert abs(0.1 * 5.0 / (0.1 * 5.0 + 0.9 * 1.0) - 0.357) < 1e-3 and abs(5.0 / 6.0 - 0.833) < 1e-3
    assert abs(0.9 ** 10 - 0.349) < 1e-3
    assert abs(math.exp(-0.5) - 0.607) < 1e-3 and abs(math.exp(-1.0) - 0.368) < 1e-3
    b = beam_defaults()
    w = mixture_weights(b["z_short"], b["z_max"], b["z_rand"])
    args = (b["z_exp"], b["sigma_hit"], b["lam"], b["r_max"])
    floor = w[3] / b["r_max"]
    assert abs(floor - 0.00625) < 1e-12
    density = np.exp(log_beam_density(np.linspace(0.0, b["r_max"], 8001)[:-1], w, *args))
    assert density.min() >= floor and density.min() < floor * (1.0 + 1e-6)
    assert int(np.argmax(causes(b["z_exp"], w, *args)[:, 0])) == 0  # the hit wins on the wall
    assert short_mean(2.0 * b["lam"], b["z_exp"]) < short_mean(b["lam"], b["z_exp"])
    share = -math.expm1(-b["lam"] * b["z_exp"])
    assert abs(share - 0.918) < 1e-3
    # 40,000 seeded beams: the cut share has a standard error of sqrt(0.918 * 0.082 / 40,000) = 0.0014.
    # A tolerance of 0.01 is 7 standard errors: a correct model fails with p < 1e-11.
    assert abs(people_in_the_way(b["lam"], b["z_exp"], 40_000, seed=21)[1] - share) < 0.01
    s, walls = scan_setup(), room()
    lw = lf_log_weight(np.array(s["start"]), s["z"], s["angles"], walls, 0.2)[0]
    assert math.isclose(lf_log_weight(np.array(s["start"]), s["z"], s["angles"], walls, 0.1)[0], 4.0 * lw, rel_tol=1e-12)
    # n beams give a Gaussian in x with the spread sigma / sqrt(n): four times the beams, half the width.
    xs = np.linspace(-1.0, 1.0, 20_001)
    widths = [half_width(xs, -n * xs ** 2 / (2.0 * 0.2 ** 2)) for n in (4, 16)]
    assert abs(widths[0] / widths[1] - 2.0) < 1e-3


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
    # The three continuous causes of a reading in the plots of section 1 (not roles, so not role colors).
    # No gray: gray marks the curve from before a drag.
    CAUSE_COLORS = {"hit": "#c98f00", "short": "#d1495b", "random": "#6b8e23"}
    return CAUSE_COLORS, DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The beam sensor model and the likelihood field

    A robot with a laser scanner must find its pose in a known map.
    A particle filter keeps many guesses of the pose and scores each guess with a sensor model.
    The score answers one question: how likely is this scan from this pose?
    This notebook builds two sensor models and lets you move the main numbers in them.

    | Where this idea lives in the repository | File |
    |---|---|
    | Likelihood of a distance reading and of a range-bearing reading, Freiburg sheet 05 | [`mobile_robotics/sheet05_sensor_models/`](../../mobile_robotics/sheet05_sensor_models/README.md) |
    | Beam model, likelihood field and EM fit | [`fundamentals/mcl/sensor_models.py`](../../fundamentals/mcl/sensor_models.py) |
    | Both models inside MCL, stage 4 | [`fundamentals/mcl/README.md`](../../fundamentals/mcl/README.md) |

    Notation: $z$ is one range reading, $z_{exp}$ is the range that the map predicts, $r_{max}$ is the maximum range.
    Thrun's book writes $z_{max}$ for a weight and also for the maximum range. Here $z_{max}$ is only the weight.
    The bold $\mathbf{x} = (x, y, \theta)$ is the pose of the robot: position in m and heading in rad.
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
    _b = beam_defaults()
    mo.md(rf"""
    ## 1. The beam model: four causes of one reading

    A particle needs a score: how likely is this reading from this pose? One Gaussian around the wall seems enough.
    But a laser reading does not always show the mapped wall at $z_{{exp}}$.
    It can come from a hit with noise $\sigma_{{hit}}$, a person in the way, or crosstalk at a random range.
    Glass sends no echo, so the scanner reports $r_{{max}}$.
    The density of a reading sums over its causes (T1).
    So the beam model mixes one density or point mass per cause, with weights that sum to 1:
    $p(z) = z_{{hit}}\,p_{{hit}} + z_{{short}}\,p_{{short}} + z_{{max}}\,p_{{max}} + z_{{rand}}\,p_{{rand}}$.
    Thrun, Burgard and Fox (2005) give it in section 6.3.1, the Freiburg deck `07-sensor-models` on pages 7 to 11.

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
                "z": {"value": _b["z"], "min_value": 0.05, "max_value": 7.95, "step": 0.05, "digits": 2, "color": DATA},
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
    _total = log_beam_density(_zs, weights, *_args)
    log_p = float(log_beam_density(_v["z"], weights, *_args)[0])
    shares = causes(_v["z"], weights, *_args)[:, 0]
    # Near the left edge the label of the reading goes right of the dot. Below the plot the dot sits on its edge.
    _here = {"z": _v["z"], "y": max(log_p, _lo), "left": bool(_v["z"] < 2.0),
             "label": f"ln p = {log_p:.2f}" + (", below the plot" if log_p < _lo else "")}
    _floor = weights[3] / _b["r_max"]
    _peak = float(np.exp(_total.max()))
    density_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, rmax + 0.2], label: "reading z (m)" },
            y: { domain: [lo, hi], grid: true, label: "ln p(z)" },
            color: { legend: true, domain: Object.keys(colors), range: Object.values(colors) },
            marks: [
                Plot.ruleX([zexp], { stroke: "#246bce", strokeWidth: 1.5 }),
                Plot.arrow([rmax], { x1: d => d, x2: d => d, y1: lo, y2: hi - 0.4, stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.text([zexp], { x: d => d, y: hi, text: () => "z_exp", dy: 8, dx: 4, textAnchor: "start", fill: "#246bce" }),
                Plot.text([rmax], { x: d => d, y: hi, text: () => "r_max", dy: 8, dx: -6, textAnchor: "end", fill: "#6f5cbd" }),
                Plot.text([rmax], { x: d => d, y: hi, text: () => zmax, dy: 22, dx: -6, textAnchor: "end", fill: "#6f5cbd" }),
                Plot.line(parts, { x: "z", y: "y", stroke: "part", strokeWidth: 1.5 }),
                Plot.line(before, { x: "z", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(total, { x: "z", y: "y", stroke: "#222222", strokeWidth: 2.5 }),
                Plot.ruleX([here], { x: "z", stroke: "#147a68", strokeWidth: 2 }),
                Plot.dot([here], { x: "z", y: "y", fill: "#147a68", r: 5 }),
                Plot.text([here], { x: "z", y: "y", text: "label", dx: here.left ? 6 : -6, dy: -20,
                                    textAnchor: here.left ? "start" : "end", fill: "#147a68",
                                    stroke: "white", strokeWidth: 4, fontSize: 12 }),
            ],
        })
        """,
        variables={
            "parts": _parts,
            "total": _rows(_total),
            "before": _rows(log_beam_density(_zs, _w0, *_args)),
            "here": _here,
            "colors": CAUSE_COLORS,
            "zexp": _b["z_exp"],
            "rmax": _b["r_max"],
            "zmax": f"point mass z_max = {weights[2]:.2f}",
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
                Black: $\ln p(z)$ of the mixture. Thin lines: $\ln(z_c\,p_c)$ of hit (gold), short (red) and random (olive).
                On this $\ln p$ axis the Gaussian is a parabola, the exponential a line, the uniform part a flat line.
                On a linear axis the floor $z_{{rand}}/r_{{max}} = {_floor:.4f}$ per m would reach {100.0 * _floor / _peak:.1f} % of the peak, {_peak:.2f} per m.
                Blue line: $z_{{exp}}$. Purple arrow: the point mass $z_{{max}}$ at $r_{{max}}$. Teal: your reading.
                The bars split your reading among the causes. A reading below $r_{{max}}$ cannot come from the max cause,
                so that cause gets no bar.
                While you drag, a dashed gray line keeps $\ln p(z)$ from before the drag.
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
    **Analogy.** A noise at night could come from the cat, the wind or a burglar.
    You weigh each story by how often it happens and by how well it fits the sound.

    **Do.** Predict first, then drag to check:

    1. Leave $z$ at {_b['z']:.2f}, before the wall. Which cause explains it best? Check the bars.
    2. Drag $z$ to {_b['z_exp'] + 1.5:.2f}, behind the wall. Predict $\ln p(z)$ before you read the Observe line.
       Then predict what $z_{{rand}} = 0$ does to it, and set it.
    3. Drag $z$ onto the wall at {_b['z_exp']:.2f}. Which bar wins now, and why?

    **Observe.** Your reading lies {_where}. The mixture gives $\ln p(z) = {log_p:.2f}$.
    A pure Gaussian hit model gives $\ln p(z) = {_pure:.2f}$ for the same reading.
    The random part puts a floor under the mixture: $\ln p(z) \ge \ln(z_{{rand}} / r_{{max}}) = {_floor}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_mixture = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_mixture])
    return (check_mixture,)


@app.cell(hide_code=True)
def _(check_mixture, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_mixture.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The short part: people in front of the wall

    Section 1 gives the short part an exponential shape. Why this shape, and not a flat one?
    People stand at random between the robot and the wall, $\lambda$ per meter on average.
    The beam stops at the first person. Independent chances multiply (T3).
    So nobody stands in the first $z$ meters with the chance $e^{-\lambda z}$ (second derivation).
    So the stop points have the density $\lambda e^{-\lambda z}$: near people block the beam more often.
    The factor $\eta = 1 / (1 - e^{-\lambda z_{exp}})$ gives the part before the wall the area 1:
    $p_{short}(z) = \eta\,\lambda e^{-\lambda z}$ for $0 \le z < z_{exp}$.
    Thrun, Burgard and Fox (2005) give this part in section 6.3.1, the deck `07-sensor-models` on page 9 as "unexp".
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
    # Bins of at most 0.2 m and at most a quarter of the mean gap 1/lambda between people. The last bin ends at the wall.
    _edges = np.linspace(0.0, _ze, math.ceil(_ze / min(0.2, 0.25 / _lam)) + 1)
    _counts, _ = np.histogram(stops, bins=_edges)
    _width = _edges[1] - _edges[0]
    _bars = [{"x1": float(a), "x2": float(b), "y": float(c / (stops.size * _width))}
             for a, b, c in zip(_edges[:-1], _edges[1:], _counts)]
    _zs = np.linspace(0.0, _r_max, 801)
    short_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, xmax], label: "reading z (m)" },
            y: { grid: true, label: "density (1/m)" },
            marks: [
                Plot.rectY(bars, { x1: "x1", x2: "x2", y: "y", fill: "#147a68", fillOpacity: 0.35 }),
                Plot.ruleX([zexp], { stroke: "#246bce", strokeWidth: 2 }),
                Plot.line(before, { x: "z", y: "p", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(curve, { x: "z", y: "p", stroke: "#222222", strokeWidth: 2, clip: true }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={
            "bars": _bars,
            "curve": [{"z": float(z), "p": float(p)} for z, p in zip(_zs, p_short(_zs, _lam, _ze))],
            "before": [{"z": float(z), "p": float(p)} for z, p in zip(_zs, p_short(_zs, _v0["lam"], _v0["zexp"]))],
            "zexp": _ze,
            "xmax": max(_ze + 1.0, 3.0),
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
                Blue line: the wall at $z_{{exp}} = {_ze:.1f}$ m. Each bar is {_width:.3f} m wide.
                While you drag, a dashed gray line keeps $p_{{short}}$ from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return cut_share, n_beams, stops


@app.cell(hide_code=True)
def _(cut_share, mixture, mo, short_part, stops):
    _lam, _ze = short_part.values["lam"], short_part.values["zexp"]
    _area = -math.expm1(-_lam * _ze)
    mo.md(rf"""
    **Analogy.** A ball rolls down a forest path and stops at the first tree in its way.
    In a dense forest it seldom rolls far.

    **Do.** Predict first, then drag to check:

    1. Double $\lambda$. Do the short readings move closer to the robot or farther away?
    2. Drag $z_{{exp}}$ down to 1.0. Does $\eta$ grow or shrink?
    3. Make $\lambda$ tiny. What shape does $p_{{short}}$ take before the wall?

    **Observe.** People cut {100 * cut_share:.1f} % of the simulated beams.
    The formula $1 - e^{{-\lambda z_{{exp}}}}$ predicts {100 * _area:.1f} %.
    The mixture of section 1 keeps its own weight, now $z_{{short}} = {mixture.values['zs']:.2f}$.
    It takes only the shape of $p_{{short}}$ from this story.
    Without $\eta$ the part before the wall has the area {_area:.3f}. The factor $\eta = {1 / _area:.3f}$ lifts it to 1.
    The mean of an exponential cut off at the wall,
    $1/\lambda - z_{{exp}}\,e^{{-\lambda z_{{exp}}}} / (1 - e^{{-\lambda z_{{exp}}}})$, is {short_mean(_lam, _ze):.2f} m.
    The simulation gives {stops.mean():.2f} m for the mean short reading.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_short = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_short])
    return (check_short,)


@app.cell(hide_code=True)
def _(check_short, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_short.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The likelihood field: look only at the end point

    The beam model of section 1 needs $z_{exp}$, so it casts a ray for each beam of each particle.
    A ray for each beam of each particle costs time, and the score of the beam model jumps at edges.
    Is there a cheaper score? The likelihood field skips the ray.
    It reads $d$, the distance from the end point of a beam to the nearest wall.
    It treats $d$ as Gaussian noise (T4): $p(z \mid \mathbf{x}, m) \propto \exp\big(-d^2 / (2\sigma^2)\big)$.
    The beams count as independent, so their factors multiply (T3).
    The weight $w$ of a particle thus has $\ln w = -\sum_k d_k^2 / (2\sigma^2)$.
    Thrun, Burgard and Fox (2005) give the field in section 6.4 and Table 6.3.
    The deck `07-sensor-models` covers it on pages 24 to 30.
    Table 6.3 also adds the floor $z_{rand}/r_{max}$ of section 1 to each beam.
    This section leaves the floor out, so you see the Gaussian part alone.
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
                r"\mathbf{x} &= (\note{nx}{\tangle{px}},\ \note{ny}{\tangle{py}},\ \note{nt}{\tangle{th}}) \\"
                r"p(z_k \mid \mathbf{x}, m) &\propto \exp\!\Big(\!-\frac{d_k^2}{2 \cdot \note{ns}{\tangle{sg}}^2}\Big)"
                r"\end{aligned}"
            ),
            parameters={
                "px": {"value": _px, "max_value": 5.8, **_pose},
                "py": {"value": _py, "max_value": 3.8, **_pose},
                "th": {"value": _th, "min_value": -3.14, "max_value": 3.14, "step": 0.02, "digits": 2, "color": STATE},
                # From 0.05 m: below it the 0.1 m cells of the magenta field show almost nothing.
                "sg": {"value": 0.2, "min_value": 0.05, "max_value": 1.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "nx": "particle: guessed x, in m",
                "ny": "guessed y, in m",
                "nt": "guessed heading, in rad",
                "ns": "spread of the misses, in m",
            },
            theme="light",
        )
    )
    show_truth = mo.ui.checkbox(label="Show the true pose (gray)")
    return particle, show_truth


@app.cell(hide_code=True)
def _(ObservablePlot, field, mo, particle, scan, show_truth, walls):
    _v, _v0 = particle.values, particle.committed_values
    _pose = np.array([_v["px"], _v["py"], _v["th"]])
    _sg = _v["sg"]
    _scan = (scan["z"], scan["angles"], walls)
    _ex, _ey = end_points(_pose, scan["z"], scan["angles"])
    _d, _q = nearest_wall(_ex, _ey, walls)
    miss_sq = float((_d ** 2).sum())
    lw_particle = float(lf_log_weight(_pose, *_scan, _sg)[0])
    lw_truth = float(lf_log_weight(scan["truth"], *_scan, _sg)[0])
    # The plot samples the slice every 0.02 m. peak_of_slice measures the peak on a finer grid.
    _xs = np.round(np.arange(0.2, 5.8001, 0.02), 4)
    _lw = x_slice(_xs, _v["py"], _v["th"], *_scan, _sg)
    _same = all(_v0[k] == _v[k] for k in ("py", "th", "sg"))  # outside a drag
    _lw0 = _lw if _same else x_slice(_xs, _v0["py"], _v0["th"], *_scan, _v0["sg"])
    best_x, peak_half_width = peak_of_slice(_xs, _lw, _v["py"], _v["th"], *_scan, _sg)
    votes = x_votes(np.array([best_x, _v["py"], _v["th"]]), *_scan)
    switches = switching_beams(best_x, peak_half_width, _v["py"], _v["th"], *_scan)
    _top = float(max(_lw.max(), lw_particle))
    _show = bool(show_truth.value)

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
                Plot.vector(truth, { x: "x", y: "y", rotate: "rot", length: 26, anchor: "start", stroke: "#444444", strokeWidth: 2.5 }),
                Plot.dot(truth, { x: "x", y: "y", fill: "#444444", r: 5 }),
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
            "truth": [_arrow(scan["truth"])] if _show else [],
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
                Plot.ruleX(truthx, { stroke: "#444444", strokeWidth: 1.5 }),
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
            "truthx": [float(scan["truth"][0])] if _show else [],
            "lo": _top - 60.0,
            "hi": _top + 3.0,
        },
        width=340,
        height=365,
    )
    mo.vstack(
        [
            particle,
            show_truth,
            mo.hstack([map_plot, slice_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: walls (black), the field $e^{{-d^2/(2\sigma^2)}}$ (magenta) and your particle (blue).
                Teal dots: the {scan['z'].size} end points of the measured scan, placed at your particle. Orange lines: the misses $d_k$.
                Right: $\ln w$ (magenta) of particles along x, with your $y$ and heading. Blue line: your particle.
                Tick the box to see the true pose and the true x in gray.
                While you drag, a dashed gray line keeps the curve from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return best_x, lw_particle, lw_truth, miss_sq, peak_half_width, switches, votes


@app.cell(hide_code=True)
def _(best_x, lw_particle, lw_truth, miss_sq, mo, particle, peak_half_width, scan, switches, votes):
    _k = scan["z"].size
    _one = particle.values["sg"] * math.sqrt(2.0 * math.log(2.0))
    _switch = ""
    if votes > 0:
        _vote = (rf"At the best x, only {votes:.0f} beams have a miss that changes with x. "
                 r"Their misses end on walls along $y$ or at wall ends. "
                 r"If no beam switches to another wall or wall end inside the peak, they halve the weight "
                 rf"at $\sigma\sqrt{{2 \ln 2 / {votes:.0f}}} = {_one / math.sqrt(votes):.3f}$ m.")
        # The count holds across the peak only while no beam switches (switching_beams). Without a switch, sum_k d_k^2
        # is one quadratic across the peak, and the two widths agree (to 1e-3 in test_beams_that_switch_walls_change_the_width).
        _off = 100.0 * (peak_half_width * math.sqrt(votes) / _one - 1.0)
        if switches > 0 and abs(_off) >= 1.0:
            _who = "1 beam switches" if switches == 1 else f"{switches} beams switch"
            _switch = (f"Here {_who} to another wall or wall end inside the peak. "
                       f"So the slice is {abs(_off):.0f} % {'wider' if _off > 0 else 'narrower'} than the count predicts.")
    else:
        _vote = r"At the best x no miss changes with x, so no beam pins down x."
    mo.md(rf"""
    **Analogy.** The scan is a stamp with {_k} ink dots, pressed onto the map at the pose of the particle.
    The closer the dots land to the printed walls, the higher the score.

    **Do.** Predict first, then drag to check:

    1. Keep the box unticked, so the true pose stays hidden. Predict: must $x$ grow or shrink to put the left-wall dots
       on that wall? Drag $x$, $y$ and the heading until the dots sit on the walls. Then tick the box to check.
    2. Halve $\sigma$. Predict the new $\ln w$ of your particle.
    3. Shift $x$ by 0.5 m. Which dots miss: the dots on the side walls, or the dots on the top and bottom walls?

    **Observe.** Your particle: $\sum_k d_k^2 = {miss_sq:.3f}\ \text{{m}}^2$, so $\ln w = {lw_particle:.2f}$.
    The true pose gets $\ln w = {lw_truth:.2f}$. Its weight is $e^{{{lw_truth - lw_particle:.1f}}}$ times the weight of your particle.
    One beam alone halves its weight {_one:.3f} m from its best x, at $\sigma\sqrt{{2 \ln 2}}$.
    {_vote}
    The slice halves its weight {peak_half_width:.3f} m from its best x at {best_x:.2f} m.
    {_switch}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_field = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_field])
    return (check_field,)


@app.cell(hide_code=True)
def _(check_field, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_field.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: each part has the area 1, so p(z) is a distribution": mo.md(r"""
            Why must each part have the area 1? Only then do the weights alone set the total probability (T1).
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
            Why cut the beam into pieces? On a short piece a person stands or not, and independent chances multiply (T3).

            1. Cut the first $z$ meters of the beam into $n$ short pieces. A person stands on each piece with the chance $\lambda z / n$.
            2. Nobody stands on any piece with the chance $(1 - \lambda z / n)^n$. For large $n$ this tends to $e^{-\lambda z}$.
            3. The beam stops in $[z, z + dz)$ if nobody stands before $z$ and somebody stands there: $\lambda e^{-\lambda z}\,dz$.
            4. The beam stops before the wall with the chance $\int_0^{z_{exp}} \lambda e^{-\lambda z}\,dz = 1 - e^{-\lambda z_{exp}}$.
            5. Condition on that event: divide by it. This gives $p_{short}(z) = \eta\,\lambda e^{-\lambda z}$ with $\eta = 1/(1 - e^{-\lambda z_{exp}})$.
            6. The mean follows from integration by parts, $\int z\,\lambda e^{-\lambda z}\,dz = -z\,e^{-\lambda z} + \int e^{-\lambda z}\,dz$:
               $\bar z_{short} = \eta \int_0^{z_{exp}} z\,\lambda e^{-\lambda z}\,dz = \dfrac{1}{\lambda} - \dfrac{z_{exp}\,e^{-\lambda z_{exp}}}{1 - e^{-\lambda z_{exp}}}$.
               The wall cuts off the long readings, so the mean stays below $1/\lambda$, the mean of the uncut exponential.

            The test `test_random_people_give_p_short` places people at random and compares the stop points with this formula.
            The test `test_eta_short_and_the_mean_match_grid_integrals` checks $\eta$ and the mean on a fine grid.
            Thrun's book keeps $z_{short}$ fixed. In this story the share of cut beams, $1 - e^{-\lambda z_{exp}}$, grows with $z_{exp}$.
            """),
            "Derivation: which cause made the reading": mo.md(r"""
            Why ask which cause made a reading? The EM fit of the weights needs the share of each cause.

            1. Treat the cause $c$ of a reading as a hidden variable. Its prior is the weight: $P(c) = z_c$.
            2. Given the cause, the reading has the density $p_c(z)$.
            3. Bayes rule (T2) gives the share of each cause: $P(c \mid z) = z_c\,p_c(z) / p(z)$.

            These shares are the E-step of the standard EM fit of the weights, $\sigma_{hit}$ and $\lambda$.
            The function `fit_beam_model` in `fundamentals/mcl/sensor_models.py` runs this fit.
            Thrun, Burgard and Fox (2005) fit the same parameters in Table 6.2.
            Its E-step divides each $p_c(z)$ by $\sum_c p_c(z)$, so it leaves out the weights $z_c$.
            The test `test_causes_match_counted_causes` draws readings from the four causes and counts the causes near one $z$.
            """),
            "Derivation: the likelihood field": mo.md(r"""
            Why look at the end point only? A stored table of $d$ then replaces a ray for each beam.

            1. Beam $k$ has the reading $z_k$ and the angle $\alpha_k$ relative to the heading.
               At the pose $\mathbf{x} = (x, y, \theta)$ its end point is $(x + z_k \cos(\theta + \alpha_k),\ y + z_k \sin(\theta + \alpha_k))$.
            2. Let $d_k$ be the distance from this end point to the nearest wall. The model treats $d_k$ as zero-mean Gaussian noise (T4).
            3. Independent beams multiply (T3): $\prod_k e^{-d_k^2/(2\sigma^2)} = e^{-\sum_k d_k^2 / (2\sigma^2)}$.
            4. The factor $(2\pi\sigma^2)^{-K/2}$ is the same for every particle. Normalizing the weights removes it, hence $\propto$.
            5. Near a wall along $y$ at $x = c$, the miss is $d_k = |x + z_k \cos(\theta + \alpha_k) - c| = |x - c_k|$,
               with $c_k = c - z_k \cos(\theta + \alpha_k)$.
               Near the end of a wall, $d_k^2$ has the same form plus a constant. Near a wall along $x$, $d_k$ does not change with $x$.
            6. So the $n$ beams whose miss changes with $x$ give $\ln w = -n\,(x - \bar c)^2 / (2\sigma^2) + \text{const}$, with $\bar c$ the mean of their $c_k$.
               This holds while no beam switches to another wall or wall end.
               Along $x$, $w$ is then a Gaussian with the spread $\sigma / \sqrt{n}$. It halves at $\sigma\sqrt{2 \ln 2 / n}$ from its peak.
               The $n$ beams average their noise, as $n$ measurements of one number do.
               A beam that switches inside the peak changes $n$ or its $c_k$ there. Then the width can differ.

            The lesson `fundamentals/mcl` stores $d$ for every map cell once, so each beam costs one table lookup.
            Thrun's Table 6.3 also adds the floor $z_{rand}/r_{max}$ to each beam and skips max-range readings.
            The test `test_the_log_weight_sums_the_squared_misses` checks $\ln w$ and the skip against a loop over the beams.
            The tests `test_nearest_wall_matches_dense_sampling`, `test_ray_casting_matches_sphere_tracing` and
            `test_the_field_ranks_the_true_pose_first` check the geometry.
            The tests `test_beams_across_x_set_the_width_of_the_peak`, `test_beams_that_switch_walls_change_the_width` and
            `test_the_slice_measures_a_peak_narrower_than_its_grid` check steps 5 and 6.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _b = beam_defaults()
    _w = mixture_weights(_b["z_short"], _b["z_max"], _b["z_rand"])
    _args = (_b["z_exp"], _b["sigma_hit"], _b["lam"], _b["r_max"])
    # The reading r_max: the point mass of the max part gives the factor z_max, the hit part adds almost nothing.
    _lm = float(np.logaddexp(math.log(_w[2]), log_beam_parts(_b["r_max"], _w, *_args)[0, 0]))
    # A pure Gaussian hit model at the same reading, cut to [0, r_max] as p_hit is.
    _lg = float(log_beam_parts(_b["r_max"], (1.0, 0.0, 0.0, 0.0), *_args)[0, 0])
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A glass door stands where the map predicts the wall, at $z_{{exp}} = {_b['z_exp']:.1f}$ m.
            The laser passes through the glass and reads $r_{{max}} = {_b['r_max']:.1f}$ m.
            What does the beam model give this beam? What does the likelihood field of section 3 do with it?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            The beam model explains the reading with its max part.
            The point mass gives the factor $z_{{max}} = {_w[2]:.2f}$, so $\ln p = {_lm:.2f}$.
            A pure Gaussian hit model with $\sigma_{{hit}} = {_b['sigma_hit']:.2f}$ m gives $\ln p = {_lg:.2f}$.
            This one beam would then cost the particle at the true pose a factor of $e^{{{_lm - _lg:.1f}}}$.
            The likelihood field finds no end point for a max-range reading, so it skips the beam, as Table 6.3 does.
            Every particle keeps its weight.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 3 and the derivation of the likelihood field.
            Then read Thrun, Burgard and Fox (2005), sections 6.3 and 6.4.
            The deck `07-sensor-models` covers both models on pages 9 to 11 and 24 to 30.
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
