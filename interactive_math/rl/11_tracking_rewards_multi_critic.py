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
def halo_link(path, first, last=None):
    """Web address of a file of the HALO repository at the pinned commit 35d8334, with a line range.

    The repository is under the Apple sample-code license: this notebook cites its files and copies no code.
    """
    base = "https://github.com/apple-aiml-research/ml-halo/blob/35d8334e9f7dc3e2b7a7737a9a3ec34f170c809f/"
    lines = f"#L{first}" if last is None else f"#L{first}-L{last}"
    return base + path + lines


@app.function
def halo_sources():
    """The HALO files that this notebook cites, as web addresses with line ranges."""
    g1 = "tracker/training/source/halo_tracker/halo_tracker/tasks/manager_based/tracking/g1/"
    ext = "tracker/training/source/halo_tracker/halo_tracker/rsl_rl_ext/"
    env = g1 + "motion_tracking_scene_env_cfg.py"
    return {
        "phases": halo_link(g1 + "__init__.py", 8, 17),
        "anchor_term": halo_link(g1 + "mdp/rewards.py", 34, 39),
        "body_term": halo_link(g1 + "mdp/rewards.py", 50, 61),
        "reward_cfg": halo_link(env, 192, 229),
        "velocity_comment": halo_link(env, 218, 219),
        "survival": halo_link(env, 254),
        "bodies": halo_link(env, 362, 377),
        "object_terms": halo_link(env, 653, 685),
        "scene_rewards": halo_link(env, 1051),
        "multi_critic": halo_link(ext + "multi_critic_ppo.py", 7, 15),
        "compute_returns": halo_link(ext + "multi_critic_ppo.py", 139, 157),
        "standardize": halo_link(ext + "utils.py", 44, 67),
        "flag": halo_link(g1 + "agents/local_rsl_rl_cfg.py", 56, 68),
        "distillation": halo_link(ext + "multi_teacher_distillation.py", 7, 12),
        "time_index": halo_link(g1 + "mdp/commands.py", 599, 603),
    }


@app.function
def halo_tracking_terms():
    """The six motion-tracking terms of MotionTrackingRewardsCfg: config lines 192 to 229 at commit 35d8334.

    Each term pays exp(-error / std^2), with error the squared norm, averaged over the bodies of the term.
    """
    return [
        {"term": "motion_global_anchor_pos", "what": "pelvis position", "unit": "m", "std": 0.3, "weight": 1.0},
        {"term": "motion_global_anchor_ori", "what": "pelvis orientation", "unit": "rad", "std": 0.4, "weight": 1.0},
        {"term": "motion_body_pos", "what": "body positions", "unit": "m", "std": 0.3, "weight": 1.0},
        {"term": "motion_body_ori", "what": "body orientations", "unit": "rad", "std": 0.4, "weight": 1.0},
        {"term": "motion_body_lin_vel", "what": "body linear velocities", "unit": "m/s", "std": 0.5, "weight": 1.0},
        {"term": "motion_body_ang_vel", "what": "body angular velocities", "unit": "rad/s", "std": 1.5, "weight": 1.0},
    ]


@app.function
def halo_bounded_bonus_terms():
    """Positive terms with a pay of at most 1 besides the tracking terms: (name, weight, object motions only).

    survival: config line 254. The object terms: config lines 653 to 685; they pay only in envs with an object.
    """
    return [
        ("survival", 0.1, False),
        ("object_pos", 1.0, True),
        ("object_ori", 1.0, True),
        ("object_hand_contact", 0.3, True),
    ]


@app.function
def halo_tracked_bodies():
    """The bodies of the body terms on the G1: config lines 362 to 377 at commit 35d8334."""
    return [
        "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
        "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
        "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
        "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
    ]


@app.function
def halo_postrl_reset_std():
    """postrl_reset_std of MultiCriticPpoAlgorithmCfg (local_rsl_rl_cfg.py line 67): exploration std at PostRL start."""
    return 0.2


@app.function
def halo_std(term):
    """The std of one tracking term of halo_tracking_terms()."""
    return [t["std"] for t in halo_tracking_terms() if t["term"] == term][0]


@app.function
def step_pay_bound(with_object):
    """Upper bound of the positive pay per step: tracking terms plus bounded bonus terms (penalties left out).

    Each exp term pays at most 1, so its weight is its largest pay. Object terms count only for object motions.
    """
    tracking = sum(t["weight"] for t in halo_tracking_terms())
    bonus = sum(w for _, w, obj in halo_bounded_bonus_terms() if with_object or not obj)
    return tracking + bonus


@app.function
def kernel(e, sigma):
    """Tracking pay r = exp(-e^2 / sigma^2) of one term, as in HALO's mdp/rewards.py. e and sigma can be arrays."""
    e = np.asarray(e, dtype=float)
    return np.exp(-(e * e) / (sigma * sigma))


@app.function
def kernel_slope(e, sigma):
    """dr/de = -(2 e / sigma^2) r: the learning signal of one term."""
    e = np.asarray(e, dtype=float)
    return -2.0 * e / (sigma * sigma) * kernel(e, sigma)


@app.function
def slope_peak(sigma):
    """Where |dr/de| peaks and how high: e = sigma / sqrt(2), height sqrt(2) exp(-1/2) / sigma."""
    return {"error": sigma / math.sqrt(2.0), "height": math.sqrt(2.0) * math.exp(-0.5) / sigma}


@app.function
def best_tolerance(e):
    """The sigma with the largest |dr/de| at a fixed error e, and that slope: sigma = e, slope 2 exp(-1) / e."""
    return {"sigma": e, "slope": 2.0 * math.exp(-1.0) / e}


@app.function
def half_pay_error(sigma):
    """The error where the pay falls to one half: e = sigma sqrt(ln 2)."""
    return sigma * math.sqrt(math.log(2.0))


@app.function
def swing_setup():
    """The swing of the timing section: amplitude (rad), period (s), control step (s), length (s) and seed.

    One link swings about one axis as q = A sin(2 pi phi), so its orientation error is the angle error.
    sigma is the std of HALO's body orientation term.
    """
    return {"amplitude": 0.5, "period": 1.0, "dt": 0.02, "duration": 12.0, "seed": 4,
            "sigma": halo_std("motion_body_ori")}


@app.function
def lag_error(phi, d, amplitude):
    """Error A sin(2 pi (phi - d)) - A sin(2 pi phi) of a swing that lags its reference by d cycles at the phase phi."""
    phi, d = np.asarray(phi, dtype=float), np.asarray(d, dtype=float)
    return amplitude * (np.sin(2.0 * np.pi * (phi - d)) - np.sin(2.0 * np.pi * phi))


@app.function
def lag_rms(d, amplitude):
    """Root mean square of lag_error over one cycle: sqrt(2) A |sin(pi d)|."""
    return math.sqrt(2.0) * amplitude * np.abs(np.sin(np.pi * np.asarray(d, dtype=float)))


@app.function
def cycle_mean_pay(d, amplitude, sigma):
    """Mean kernel pay over one cycle at the lag d: exp(-k/2) I0(k/2) with k = (2 A sin(pi d) / sigma)^2."""
    k = (2.0 * amplitude * np.sin(np.pi * np.asarray(d, dtype=float)) / sigma) ** 2
    return np.exp(-k / 2.0) * np.i0(k / 2.0)


@app.function
def swing_pays(tempo, eps, setup):
    """Pay at each control step for two references of the same swing.

    time: the reference runs on the clip clock, and a tempo error of `tempo` % makes the lag d = tempo / 100 * t / T.
    phase: the reference reads an estimate of the robot's own phase; its error is seeded noise with the std eps cycles.
    """
    t = np.arange(0.0, setup["duration"] + 1e-9, setup["dt"])
    phi = t / setup["period"]
    d_phase = eps * np.random.default_rng(setup["seed"]).standard_normal(t.size)
    amp, sigma = setup["amplitude"], setup["sigma"]
    return {
        "t": t,
        "time": kernel(lag_error(phi, tempo / 100.0 * phi, amp), sigma),
        "phase": kernel(lag_error(phi, d_phase, amp), sigma),
    }


@app.function
def body_pay_inside(e_hand, e_rest, n, sigma):
    """HALO's body term with one lost hand: exp(-(mean of the n squared errors) / sigma^2), rewards.py line 61."""
    e_hand = np.asarray(e_hand, dtype=float)
    return np.exp(-(e_hand * e_hand + (n - 1) * e_rest * e_rest) / (n * sigma * sigma))


@app.function
def body_pay_outside(e_hand, e_rest, n, sigma):
    """The other choice: the mean of n kernels, one kernel for each body."""
    return (kernel(e_hand, sigma) + (n - 1) * kernel(e_rest, sigma)) / n


@app.function
def body_slope_inside(e_hand, e_rest, n, sigma):
    """d/d(e_hand) of body_pay_inside: -(2 e_hand / (n sigma^2)) r. One lost body sees a kernel of width sigma sqrt(n)."""
    e_hand = np.asarray(e_hand, dtype=float)
    return -2.0 * e_hand / (n * sigma * sigma) * body_pay_inside(e_hand, e_rest, n, sigma)


@app.function
def body_slope_outside(e_hand, n, sigma):
    """d/d(e_hand) of body_pay_outside: one n-th of the slope of one kernel."""
    return kernel_slope(e_hand, sigma) / n


@app.function
def mean_inside(errors, sigma):
    """exp(-mean_b ||e_b||^2 / sigma^2) for body errors in the last axis of an array."""
    errors = np.asarray(errors, dtype=float)
    return np.exp(-np.mean(errors * errors, axis=-1) / (sigma * sigma))


@app.function
def mean_outside(errors, sigma):
    """mean_b exp(-||e_b||^2 / sigma^2) for body errors in the last axis of an array."""
    return np.mean(kernel(errors, sigma), axis=-1)


@app.function
def expected_pay(m, target, s, sigma):
    """E[exp(-(a - target)^2 / sigma^2)] for a ~ N(m, s^2), in closed form.

    The value is sigma / sqrt(sigma^2 + 2 s^2) * exp(-(m - target)^2 / (sigma^2 + 2 s^2)): a product of two Gaussians.
    """
    m = np.asarray(m, dtype=float)
    w2 = sigma * sigma + 2.0 * s * s
    return sigma / math.sqrt(w2) * np.exp(-((m - target) ** 2) / w2)


@app.function
def expected_pay_square(m, target, s, sigma):
    """E[kernel^2] for a ~ N(m, s^2): the square of the kernel is the kernel with sigma / sqrt(2)."""
    return expected_pay(m, target, s, sigma / math.sqrt(2.0))


@app.function
def pay_sd(m, target, s, sigma):
    """Standard deviation of the kernel pay for a ~ N(m, s^2)."""
    var = expected_pay_square(m, target, s, sigma) - expected_pay(m, target, s, sigma) ** 2
    return np.sqrt(np.maximum(var, 0.0))


@app.function
def expected_pay_slope(m, target, s, sigma):
    """d/dm of expected_pay: -(2 (m - target) / (sigma^2 + 2 s^2)) times expected_pay."""
    m = np.asarray(m, dtype=float)
    w2 = sigma * sigma + 2.0 * s * s
    return -2.0 * (m - target) / w2 * expected_pay(m, target, s, sigma)


@app.function
def toy_setup():
    """The two-skill toy of section 3.

    Skill k sees the features x_k (rows of x). The shared actor plays a ~ N(w . x_k, s^2). Skill k pays
    c_k exp(-(a - a*_k)^2 / sigma^2). s is HALO's postrl_reset_std; sigma is the std of motion_body_pos.
    alpha and steps set the plain gradient steps; tol is the error that counts as on target.
    """
    return {
        "x": np.array([[1.0, 0.5], [0.5, 1.0]]),
        "targets": np.array([0.45, -0.35]),
        "s": halo_postrl_reset_std(),
        "sigma": halo_std("motion_body_pos"),
        "alpha": 0.05,
        "steps": 60,
        "tol": 0.05,
        "box": (-0.3, 1.0, -0.95, 0.35),
    }


@app.function
def expected_updates(w, ratio, share, setup):
    """Expected update of the shared weights w for pay scales c = (1, ratio) and sample shares p = (share, 1 - share).

    Each critic knows the mean pay of its skill, so A = c_k (kernel - E kernel) has mean 0 within each skill.
    Per critic: sum_k p_k grad J_k / sd_k. Global: sum_k p_k c_k grad J_k / sqrt(sum_k p_k c_k^2 sd_k^2).
    J_k is the expected kernel pay of skill k and sd_k its standard deviation. 1e-8 guards the division, as in HALO.
    pull_* are the coefficients of the update in the basis x_1, x_2; own holds the gradient rows grad J_k.
    """
    x, targets, s, sigma = setup["x"], setup["targets"], setup["s"], setup["sigma"]
    c = np.array([1.0, ratio])
    p = np.array([share, 1.0 - share])
    m = x @ w
    slope = expected_pay_slope(m, targets, s, sigma)
    sd = pay_sd(m, targets, s, sigma)
    pull_pc = p * slope / (sd + 1e-8)
    pull_g = p * c * slope / (math.sqrt(float(np.sum(p * c * c * sd * sd))) + 1e-8)
    return {
        "per_critic": pull_pc @ x,
        "global": pull_g @ x,
        "pull_per_critic": pull_pc,
        "pull_global": pull_g,
        "own": slope[:, None] * x,
    }


@app.function
def learning_run(ratio, share, mode, setup):
    """Plain gradient steps w <- w + alpha * (expected update) from w = 0, in one mode ("global" or "per_critic").

    Returns the weights of each step and the errors |w . x_k - a*_k| of both skills.
    """
    w = np.zeros(2)
    path = [w.copy()]
    for _ in range(setup["steps"]):
        w = w + setup["alpha"] * expected_updates(w, ratio, share, setup)[mode]
        path.append(w.copy())
    path = np.array(path)
    return {"w": path, "errors": np.abs(path @ setup["x"].T - setup["targets"])}


@app.function
def first_update_summary(ratio, share, setup):
    """For both modes at w = 0: the share of skill 2 in the update (%) and the angles to the gradient of each skill."""
    up = expected_updates(np.zeros(2), ratio, share, setup)
    lengths = np.linalg.norm(setup["x"], axis=1)
    out = {}
    for mode in ("global", "per_critic"):
        pull = np.abs(up["pull_" + mode]) * lengths
        g = up[mode]
        angles = []
        for own in up["own"]:
            cos = float(g @ own / (np.linalg.norm(g) * np.linalg.norm(own)))
            angles.append(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
        out[mode] = {"share2": 100.0 * pull[1] / pull.sum(), "angle1": angles[0], "angle2": angles[1]}
    own1, own2 = up["own"]
    cos = float(own1 @ own2 / (np.linalg.norm(own1) * np.linalg.norm(own2)))
    out["between"] = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
    return out


@app.function
def tex_number(x, digits=3):
    """x as LaTeX with `digits` significant digits; small numbers get a power of ten."""
    if x == 0.0:
        return "0"
    exponent = int(math.floor(math.log10(abs(x))))
    if -3 <= exponent < 4:
        return f"{x:.{max(digits - 1 - exponent, 0)}f}"
    mantissa = x / 10.0**exponent
    return rf"{mantissa:.{digits - 1}f} \times 10^{{{exponent}}}"


@app.function
def steps_until(errors, tol):
    """The first step at which the error of every skill is at most tol, or None."""
    on_target = np.all(np.asarray(errors) <= tol, axis=1)
    return int(np.argmax(on_target)) if on_target.any() else None


@app.function
def target_point(setup):
    """The weights w* where both skills hit their targets: x w* = a*."""
    return np.linalg.solve(setup["x"], setup["targets"])


@app.function
def line_in_box(row, target, box):
    """End points of the segment of the line row . w = target inside the box (x0, x1, y0, y1)."""
    x0, x1, y0, y1 = box
    a, b = row
    points = []
    for x in (x0, x1):
        if b != 0:
            y = (target - a * x) / b
            if y0 - 1e-12 <= y <= y1 + 1e-12:
                points.append((x, y))
    for y in (y0, y1):
        if a != 0:
            x = (target - b * y) / a
            if x0 - 1e-12 <= x <= x1 + 1e-12:
                points.append((x, y))
    points = sorted(set(points))
    return [points[0], points[-1]] if len(points) >= 2 else []


@app.function
def standardize_groups(adv, groups, n_groups):
    """Advantages shifted to mean 0 and scaled to std 1 (n - 1 in the std) within each group.

    A group of one sample is only centered. This is the rule of standardize() in HALO's rsl_rl_ext/utils.py,
    lines 44 to 67, written here in NumPy.
    """
    adv = np.asarray(adv, dtype=float)
    groups = np.asarray(groups)
    count = np.bincount(groups, minlength=n_groups).astype(float)
    mean = np.bincount(groups, weights=adv, minlength=n_groups) / np.maximum(count, 1.0)
    dev = adv - mean[groups]
    squares = np.bincount(groups, weights=dev * dev, minlength=n_groups)
    sd = np.where(count > 1, np.sqrt(squares / np.maximum(count - 1.0, 1.0)), 0.0)
    return dev / (sd[groups] + 1e-8)


@app.function
def sample_batch(w, ratio, share, size, seed, setup):
    """One seeded batch of the toy: routes k_i, advantages A_i = r_i - V_k(i), scores grad_w log pi(a_i)."""
    rng = np.random.default_rng(seed)
    n1 = int(round(share * size))
    k = np.concatenate([np.zeros(n1, dtype=int), np.ones(size - n1, dtype=int)])
    x = setup["x"][k]
    m = x @ w
    a = m + setup["s"] * rng.standard_normal(size)
    c = np.array([1.0, ratio])[k]
    target = setup["targets"][k]
    adv = c * (kernel(a - target, setup["sigma"]) - expected_pay(m, target, setup["s"], setup["sigma"]))
    score = ((a - m) / setup["s"] ** 2)[:, None] * x
    return {"k": k, "adv": adv, "score": score}


@app.function
def sampled_update(batch, mode):
    """The batch gradient (1/B) sum_i A_hat_i grad log pi(a_i) and its standard error, per critic or global."""
    if mode == "per_critic":
        a_hat = standardize_groups(batch["adv"], batch["k"], 2)
    else:
        a_hat = standardize_groups(batch["adv"], np.zeros_like(batch["k"]), 1)
    terms = a_hat[:, None] * batch["score"]
    return terms.mean(axis=0), terms.std(axis=0, ddof=1) / math.sqrt(len(terms))


@app.function
def teach_back_case():
    """Numbers of the teach-back question: typical pay per step of two skills with equal sample shares."""
    return {"pay_a": 8.0, "pay_b": 2.0}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does sigma do in the tracking pay r = exp(-$e^{2}$ / $\\sigma^{2}$)?",
         "It sets the tolerance. The pay falls to exp(-1) at e = sigma, and the slope |dr/de| peaks at e = sigma / sqrt(2)."),
        ("Why can a sigma that is too small stop the learning?",
         "Far from the reference (e much larger than sigma) the pay and its slope are almost zero. "
         "The advantages then carry no signal about the direction to the reference."),
        ("For a typical error e, which sigma gives the largest slope of the pay?",
         "sigma = e. Then |dr/de| = 2 exp(-1) / e."),
        ("HALO averages the squared body errors inside the exponent. What does that do for one lost body?",
         "For that body the term is a kernel of width sigma sqrt(N), so the body keeps a slope far beyond sigma. "
         "The pay is never larger than the mean of one kernel for each body (Jensen)."),
        ("What does normalize_advantage_per_critic do, and what does it not change?",
         "It standardizes the advantages within the samples of each critic, so the pay scale of each skill cancels. "
         "It keeps the sample share: a skill with more samples still pulls harder."),
        ("A reference advances one clip frame per control step. Why can a robot with the right poses lose its pay?",
         "A small tempo error makes the lag d grow with time. For a swing A sin(2 pi phi), the error has the RMS "
         "sqrt(2) A |sin(pi d)|, so pay and slope fade. A reference read at the robot's own motion phase keeps d at the "
         "error of the phase estimate, but it no longer pays for the tempo."),
        ("Name the three phases of the HALO tracker.",
         "PreRL: one PPO teacher for each scene. Distillation: one student copies the routed teachers (DAgger). "
         "PostRL: PPO with one critic for each teacher fine-tunes the student."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Policy gradient weighs by advantage",
         "The policy-gradient step sums $A_{i}$ times grad log pi($a_{i}$) over the samples of the batch."),
        ("T2", "A gradient step follows the slope",
         "A gradient step changes the weights by the step size times the slope. Zero slope, no change."),
        ("T3", "Exp turns sums into products",
         "exp(x + y) = exp(x) exp(y) for all real numbers x and y."),
        ("T4", "Scaling scales mean and spread",
         "Multiplying every value by c > 0 multiplies their mean and their standard deviation by c."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("K", "Tolerance sigma sets the slope", ["T2"]),
        ("L", "Clock lag fades the pay", ["K"]),
        ("B", "One lost body widens the kernel", ["K", "T3"]),
        ("N", "Per-critic scaling cancels pay scale", ["T1", "T4"]),
        ("G", "One actor tracks every skill", ["L", "B", "N"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Every advantage of a batch is multiplied by 10. What happens to the plain policy-gradient step?",
         "It grows ten times", ["It stays the same", "It flips its direction"],
         r"The step is the mean of $\hat A_i\,\nabla \log \pi(a_i)$, so it is linear in the advantages. "
         "Only a normalization would remove the factor 10. "
         "If this was new, read [Policy gradient](06_policy_gradient.py), section 2."),
        ("footing", "What does exp(-$e^{2}$ / $\\sigma^{2}$) give at the error e = σ?",
         "About 0.37", ["About 0.61", "0.5"],
         r"$e^2/\sigma^2 = 1$, so the value is $e^{-1} \approx 0.37$. "
         r"0.61 is $e^{-1/2}$: the Gaussian bell divides by $2\sigma^2$, and this kernel has no factor 2. "
         "If this was new, read [Gaussians](../foundations/05_gaussians.py), section 1."),
        ("footing", "A group of rewards is standardized: minus the mean, divided by the standard deviation. "
         "Then every reward is multiplied by 10. What happens to the standardized values?",
         "They stay the same", ["They grow ten times", "They shrink ten times"],
         "The factor 10 multiplies both the gap to the mean and the standard deviation, so it cancels. "
         "If this was new, read [GRPO](../post_training/04_grpo_group_advantage.py), section 1."),
        (1, "Your error is e = 0.5. Which tolerance σ gives the largest slope of the pay at this error?",
         "σ = 0.5", ["σ = 0.71", "The smallest σ, 0.05"],
         r"For a fixed error the slope $2e\,u\,e^{-e^2 u}$ with $u = 1/\sigma^2$ peaks at $\sigma = e$. "
         r"0.71 mixes this up with the peak error $\sigma/\sqrt2$ of a fixed $\sigma$. "
         "A tiny σ gives almost no pay and no slope far from the reference."),
        (1, "The robot is 10 % slow and the clip swings once per second. When does the clock reference pay least?",
         "After about 5 s", ["After about 10 s", "Right at the start"],
         r"The lag grows as $d = 0.1\,t/T$ and reaches half a cycle at $t = 5$ s. There the swing is out of step. "
         "At 10 s the lag is a full cycle, and the swing is back in step."),
        (2, "14 bodies, σ = 0.3 m, and only the hand drifts away. How wide is HALO's kernel for the hand?",
         "About 1.12 m", ["0.3 m", "About 0.08 m"],
         r"By T3 the term splits into a factor for the hand: a kernel of width $\sigma\sqrt N = 0.3\sqrt{14} \approx 1.12$ m. "
         r"0.3 m treats the hand as a term of its own. 0.08 m divides by $\sqrt N$ instead of multiplying."),
        (2, "Can HALO's term pay more than the mean of one kernel for each body?",
         "No, never", ["Yes, when one body is lost", "Yes, when all errors are equal"],
         r"$\exp(-x)$ is convex, so Jensen gives $\exp(-\bar x) \le \overline{\exp(-x)}$ for every set of errors. "
         "With equal errors the two pays are equal. The larger slope of HALO's term is no larger pay."),
        (3, "Pay ratio c2/c1 = 10 and equal shares. With per-critic normalization, how much of the first update comes from skill 2?",
         "About 51 %", ["About 93 %", "About 9 %"],
         "Per critic, the pay scale cancels (T4), so skill 2 gives about as much as skill 1. "
         "93 % is the global normalization, where the loud skill steers. 9 % assumes that the normalization turns the order around."),
        (3, "Pay ratio c2/c1 = 1, but skill 1 has 90 % of the batch. Does per-critic normalization balance the skills?",
         "No, skill 1 gives about 90 %", ["Yes, each skill gives about 50 %", "No, skill 2 gives about 90 %"],
         r"Per-critic normalization cancels the pay scale, not the share $p_k$ (last derivation). "
         "A skill with more samples still pulls harder."),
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
def test_kernel_slope_matches_finite_differences():
    h = 1e-6
    for e, sigma in [(0.1, 0.3), (0.5, 0.3), (1.2, 1.5), (0.02, 0.05)]:
        fd = (kernel(e + h, sigma) - kernel(e - h, sigma)) / (2.0 * h)
        assert abs(fd - kernel_slope(e, sigma)) < 1e-6 * max(1.0, abs(fd))


@app.function
def test_slope_peaks_at_sigma_over_root_two():
    for sigma in (0.05, 0.3, 0.4, 1.5):
        e = np.linspace(0.0, 5.0 * sigma, 500_001)
        slope = np.abs(kernel_slope(e, sigma))
        i = int(np.argmax(slope))
        peak = slope_peak(sigma)
        assert abs(e[i] - peak["error"]) <= 2.0 * (e[1] - e[0])
        assert abs(slope[i] - peak["height"]) < 1e-8 * peak["height"]


@app.function
def test_best_tolerance_for_an_error_is_the_error():
    for e in (0.05, 0.3, 1.0):
        sigmas = np.linspace(0.01 * e, 10.0 * e, 400_001)
        slopes = np.abs(kernel_slope(e, sigmas))
        i = int(np.argmax(slopes))
        best = best_tolerance(e)
        assert abs(sigmas[i] - best["sigma"]) <= 2.0 * (sigmas[1] - sigmas[0])
        assert abs(slopes[i] - best["slope"]) < 1e-8 * best["slope"]


@app.function
def test_half_pay_error_halves_the_pay():
    for sigma in (0.3, 0.4, 1.5):
        e = np.linspace(0.0, 3.0 * sigma, 300_001)
        crossing = e[int(np.argmin(np.abs(kernel(e, sigma) - 0.5)))]
        assert abs(crossing - half_pay_error(sigma)) <= e[1] - e[0]


@app.function
def test_one_lost_body_acts_like_a_kernel_of_width_sigma_root_n():
    sigma = halo_std("motion_body_pos")
    e = np.linspace(0.0, 2.0, 201)
    for n in (1, 4, len(halo_tracked_bodies())):
        errors = np.zeros((len(e), n))
        errors[:, 0] = e
        assert np.allclose(mean_inside(errors, sigma), kernel(e, sigma * math.sqrt(n)), rtol=1e-12, atol=0.0)
        errors[:, 1:] = 0.07
        assert np.allclose(body_pay_inside(e, 0.07, n, sigma), mean_inside(errors, sigma), rtol=1e-12, atol=0.0)
        assert np.allclose(body_pay_outside(e, 0.07, n, sigma), mean_outside(errors, sigma), rtol=1e-12, atol=0.0)


@app.function
def test_body_slopes_match_finite_differences():
    h, sigma = 1e-6, halo_std("motion_body_pos")
    for e_hand, e_rest, n in [(0.2, 0.0, 14), (0.6, 0.05, 14), (1.1, 0.2, 3), (0.4, 0.1, 1)]:
        fd_in = (body_pay_inside(e_hand + h, e_rest, n, sigma) - body_pay_inside(e_hand - h, e_rest, n, sigma)) / (2 * h)
        fd_out = (body_pay_outside(e_hand + h, e_rest, n, sigma) - body_pay_outside(e_hand - h, e_rest, n, sigma)) / (2 * h)
        assert abs(fd_in - body_slope_inside(e_hand, e_rest, n, sigma)) < 1e-6
        assert abs(fd_out - body_slope_outside(e_hand, n, sigma)) < 1e-6


@app.function
def test_mean_inside_never_pays_more_than_the_mean_of_kernels():
    # Jensen's inequality for the convex function exp(-x). It holds for every draw, so the test cannot fail by chance.
    rng = np.random.default_rng(11)
    errors = rng.uniform(0.0, 1.0, size=(20_000, len(halo_tracked_bodies())))
    sigma = halo_std("motion_body_pos")
    assert np.all(mean_inside(errors, sigma) <= mean_outside(errors, sigma) + 1e-15)
    equal = np.full((5, 14), 0.2)
    assert np.allclose(mean_inside(equal, sigma), mean_outside(equal, sigma), rtol=1e-12, atol=0.0)


@app.function
def test_expected_pay_matches_monte_carlo():
    # 10^6 seeded draws for each case. A tolerance of 6 standard errors fails a correct closed form
    # with a probability of about 2e-9 for each check.
    rng = np.random.default_rng(5)
    for m, target, s, sigma in [(0.0, 0.45, 0.2, 0.3), (0.3, -0.35, 0.2, 0.3), (1.0, 0.0, 0.5, 1.5)]:
        a = m + s * rng.standard_normal(1_000_000)
        k = kernel(a - target, sigma)
        assert abs(k.mean() - expected_pay(m, target, s, sigma)) < 6.0 * k.std() / 1000.0
        assert abs((k * k).mean() - expected_pay_square(m, target, s, sigma)) < 6.0 * (k * k).std() / 1000.0


@app.function
def test_expected_pay_slope_matches_finite_differences():
    h = 1e-6
    for m, target, s, sigma in [(0.0, 0.45, 0.2, 0.3), (0.7, -0.35, 0.2, 0.3), (-1.0, 0.5, 0.5, 1.5)]:
        fd = (expected_pay(m + h, target, s, sigma) - expected_pay(m - h, target, s, sigma)) / (2.0 * h)
        assert abs(fd - expected_pay_slope(m, target, s, sigma)) < 1e-7


@app.function
def test_standardization_gives_mean_zero_and_std_one_for_each_critic():
    rng = np.random.default_rng(2)
    groups = rng.integers(0, 3, size=5000)
    adv = np.where(groups == 0, 10.0, 0.1) * rng.standard_normal(5000) + 4.0 * groups
    a_hat = standardize_groups(adv, groups, 3)
    for g in range(3):
        part = a_hat[groups == g]
        assert abs(part.mean()) < 1e-10
        assert abs(part.std(ddof=1) - 1.0) < 1e-6
    lonely = standardize_groups(np.array([5.0, 1.0, 3.0]), np.array([0, 1, 1]), 2)
    assert lonely[0] == 0.0


@app.function
def test_per_critic_update_ignores_the_pay_scale():
    # The same seed gives the same actions; only c_2 differs. The per-critic gradient stays the same up to the
    # 1e-8 guard of the normalizer, so this test is exact and cannot fail by chance.
    setup = toy_setup()
    w = np.array([0.1, -0.2])
    small = sampled_update(sample_batch(w, 0.5, 0.5, 4000, 9, setup), "per_critic")[0]
    large = sampled_update(sample_batch(w, 8.0, 0.5, 4000, 9, setup), "per_critic")[0]
    assert np.allclose(small, large, rtol=1e-6, atol=1e-9)
    g_small = sampled_update(sample_batch(w, 0.5, 0.5, 4000, 9, setup), "global")[0]
    g_large = sampled_update(sample_batch(w, 8.0, 0.5, 4000, 9, setup), "global")[0]
    cos = g_small @ g_large / (np.linalg.norm(g_small) * np.linalg.norm(g_large))
    assert cos < 0.99


@app.function
def test_sampled_update_matches_the_expected_update():
    # 400,000 seeded samples for each case. The tolerance is 6 standard errors plus 1e-3 for the O(1/n) bias of the
    # batch mean and std. A correct closed form fails with a probability below 1e-8 for each component.
    setup = toy_setup()
    for w, ratio, share in [(np.zeros(2), 5.0, 0.5), (np.array([0.3, -0.4]), 0.4, 0.8)]:
        expected = expected_updates(w, ratio, share, setup)
        batch = sample_batch(w, ratio, share, 400_000, 4, setup)
        for mode in ("global", "per_critic"):
            g, se = sampled_update(batch, mode)
            assert np.all(np.abs(g - expected[mode]) < 6.0 * se + 1e-3)


@app.function
def test_global_share_grows_with_the_pay_scale_and_per_critic_share_does_not():
    setup = toy_setup()
    ratios = (0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
    shares_g = [first_update_summary(r, 0.5, setup)["global"]["share2"] for r in ratios]
    shares_pc = [first_update_summary(r, 0.5, setup)["per_critic"]["share2"] for r in ratios]
    assert np.all(np.diff(shares_g) > 0.0)
    assert max(shares_pc) - min(shares_pc) < 1e-9


@app.function
def test_learning_runs_stay_in_the_plot_box_and_per_critic_tracks_both_skills():
    setup = toy_setup()
    x0, x1, y0, y1 = setup["box"]
    for ratio in (0.1, 0.5, 1.0, 3.0, 10.0):
        for share in (0.05, 0.3, 0.5, 0.7, 0.95):
            for mode in ("global", "per_critic"):
                w = learning_run(ratio, share, mode, setup)["w"]
                assert np.all((w[:, 0] >= x0) & (w[:, 0] <= x1) & (w[:, 1] >= y0) & (w[:, 1] <= y1))
    per_critic = learning_run(10.0, 0.5, "per_critic", setup)["errors"][-1]
    global_mode = learning_run(10.0, 0.5, "global", setup)["errors"][-1]
    assert per_critic.max() < setup["tol"] and global_mode[0] > 0.3


@app.function
def test_lag_error_is_a_product_and_its_rms_matches():
    # Identity sin x - sin y = 2 cos((x + y) / 2) sin((x - y) / 2) on a grid, and the RMS over one cycle
    # (200,000 grid points, exact for trigonometric polynomials of low degree up to rounding).
    phi = np.linspace(0.0, 1.0, 200_001)[:-1]
    for amp in (0.2, 0.5, 1.3):
        for d in (0.0, 0.07, 0.25, 0.5, 0.8, 1.0):
            e = lag_error(phi, d, amp)
            assert np.allclose(e, -2.0 * amp * np.sin(np.pi * d) * np.cos(2.0 * np.pi * phi - np.pi * d), atol=1e-12)
            assert abs(math.sqrt(float(np.mean(e * e))) - float(lag_rms(d, amp))) < 1e-9


@app.function
def test_cycle_mean_pay_matches_a_grid_average():
    # The Bessel form against the mean of the kernel over 200,000 phases of one cycle.
    phi = np.linspace(0.0, 1.0, 200_001)[:-1]
    for amp, sigma in [(0.5, 0.4), (0.5, 0.3), (1.0, 1.5), (0.2, 0.05)]:
        for d in (0.0, 0.1, 0.25, 0.5, 0.9):
            grid = float(np.mean(kernel(lag_error(phi, d, amp), sigma)))
            assert abs(grid - float(cycle_mean_pay(d, amp, sigma))) < 1e-9


@app.function
def test_time_index_pay_beats_and_phase_index_pay_does_not_drift():
    # The seeded runs are deterministic. Without a tempo error the clip clock pays 1 everywhere. With 10 %, the lag
    # reaches half a cycle at t = 5 T, the lowest cycle mean; at t = 10 T the swing is back in step.
    # With eps = 0, the phase reference pays 1. With eps > 0 its pay stays the same in the first and the second half.
    setup = swing_setup()
    flat = swing_pays(0.0, 0.0, setup)
    assert np.allclose(flat["time"], 1.0) and np.allclose(flat["phase"], 1.0)
    run = swing_pays(10.0, 0.03, setup)
    t, period = run["t"], setup["period"]
    cycles = [float(run["time"][(t >= c * period) & (t < (c + 1) * period)].mean()) for c in range(10)]
    assert int(np.argmin(cycles)) in (4, 5)
    worst = float(cycle_mean_pay(0.5, setup["amplitude"], setup["sigma"]))
    assert min(cycles) < worst + 0.05 and cycles[0] > 0.9 and cycles[9] > 0.9
    half = t.size // 2
    assert abs(float(run["phase"][:half].mean()) - float(run["phase"][half:].mean())) < 0.02
    again = swing_pays(10.0, 0.03, setup)
    assert np.array_equal(run["phase"], again["phase"])


@app.function
def test_quiz_answers():
    # Footing: the plain batch gradient is linear in the advantages; exp(-1) = 0.37 and exp(-1/2) = 0.61;
    # standardization ignores a common factor of the rewards.
    setup = toy_setup()
    batch = sample_batch(np.array([0.1, -0.2]), 1.0, 0.5, 2000, 3, setup)
    plain = (batch["adv"][:, None] * batch["score"]).mean(axis=0)
    assert np.allclose((10.0 * batch["adv"][:, None] * batch["score"]).mean(axis=0), 10.0 * plain, rtol=1e-12)
    assert f"{float(kernel(0.3, 0.3)):.2f}" == "0.37" and f"{math.exp(-0.5):.2f}" == "0.61"
    rewards, groups = np.array([2.0, 4.0, 6.0, 1.0]), np.zeros(4, dtype=int)
    assert np.allclose(standardize_groups(10.0 * rewards, groups, 1), standardize_groups(rewards, groups, 1), atol=1e-8)
    # Section 1: the best tolerance for e = 0.5 is 0.5, not 0.5 sqrt(2) = 0.71. With 10 % tempo error and T = 1 s
    # the lag is half a cycle at 5 s, and the lowest cycle mean of the clock pay is cycle 4 or 5.
    assert best_tolerance(0.5)["sigma"] == 0.5 and f"{0.5 * math.sqrt(2.0):.2f}" == "0.71"
    assert np.max(np.abs(kernel_slope(0.5, np.linspace(0.05, 1.5, 2901)))) <= abs(float(kernel_slope(0.5, 0.5))) + 1e-12
    swing = swing_setup()
    assert 50.0 * swing["period"] / 10.0 == 5.0
    run, t = swing_pays(10.0, 0.0, swing), swing_pays(10.0, 0.0, swing)["t"]
    cycles = [float(run["time"][(t >= c) & (t < c + 1)].mean()) for c in range(10)]
    assert int(np.argmin(cycles)) in (4, 5) and cycles[0] > 0.9 and cycles[9] > 0.9
    # Section 2: 14 bodies with sigma 0.3 m: width 0.3 sqrt(14) = 1.12 m (0.3 / sqrt(14) = 0.08). Jensen on seeded
    # draws holds for every draw, so this part cannot fail by chance.
    sigma, n = halo_std("motion_body_pos"), len(halo_tracked_bodies())
    assert n == 14 and f"{sigma * math.sqrt(n):.2f}" == "1.12" and f"{sigma / math.sqrt(n):.2f}" == "0.08"
    e = np.linspace(0.0, 2.0, 201)
    lost = np.zeros((e.size, n))
    lost[:, 0] = e
    assert np.allclose(mean_inside(lost, sigma), kernel(e, sigma * math.sqrt(n)), rtol=1e-12, atol=0.0)
    errors = np.random.default_rng(8).uniform(0.0, 1.0, size=(2000, n))
    assert np.all(mean_inside(errors, sigma) <= mean_outside(errors, sigma) + 1e-15)
    # Section 3: c2/c1 = 10, equal shares: skill 2 gives 51 % per critic and 93 % globally (and 1/11 = 9 %).
    # c2/c1 = 1 with share 0.9: per critic, skill 2 gives 10 %, so skill 1 gives 90 %.
    first = first_update_summary(10.0, 0.5, setup)
    assert f"{first['per_critic']['share2']:.0f}" == "51" and f"{first['global']['share2']:.0f}" == "93"
    assert f"{100.0 / 11.0:.0f}" == "9"
    assert f"{100.0 - first_update_summary(1.0, 0.9, setup)['per_critic']['share2']:.0f}" == "90"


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
    # An error is uncertainty; a tolerance and a body count are model settings; a pay scale is data (reward);
    # a sample share is a probability, so a weight.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _src = halo_sources()
    mo.md(rf"""
    # Motion tracking rewards and multi-critic advantages (HALO)

    HALO teaches a Unitree G1 humanoid to follow reference motions: walk, push a box, sit on a sofa.
    A reward pays the robot at each step for staying close to the reference motion.
    One shared policy learns all motions, so no skill may drown the others.

    | Where this idea lives in the repository | File |
    |---|---|
    | HALO in the map of repositories: status and notes | [`third_party/NAVIGATION.md`](../../third_party/NAVIGATION.md) |
    | A humanoid walking policy trained with PPO | [`integrations/asimov_1/README.md`](../../integrations/asimov_1/README.md) |
    | A motion phase learned from data, and the phase as a gait clock: Stage 2 and section 11 | [`integrations/ai4animation/README.md`](../../integrations/ai4animation/README.md) |
    | `fft_parameters`, `manifold` and `advance` of that phase | [`integrations/ai4animation/phase.py`](../../integrations/ai4animation/phase.py) |
    | PPO, DQN and SAC by hand | [`reinforcement_learning/README.md`](../../reinforcement_learning/README.md) |
    | Score function and baseline | [`interactive_math/rl/06_policy_gradient.py`](06_policy_gradient.py) |
    | Advantage estimates with GAE | [`interactive_math/rl/07_gae.py`](07_gae.py) |
    | The clipped objective of PPO | [`interactive_math/rl/08_ppo_clip.py`](08_ppo_clip.py) |
    | DAgger, the method of the distillation phase | [`interactive_math/learning/01_compounding_error.py`](../learning/01_compounding_error.py) |

    Paper: Hu et al. (2026), "Perceptive Humanoid Motion from Simulation", [arXiv 2611.06908](https://arxiv.org/abs/2611.06908).
    Code: [`apple-aiml-research/ml-halo`](https://github.com/apple-aiml-research/ml-halo/tree/35d8334e9f7dc3e2b7a7737a9a3ec34f170c809f) at commit `35d8334`, under the Apple sample-code license.
    This notebook cites its files and copies no code. The repository ships no weights and no data.

    | Phase of the HALO tracker ([`__init__.py`]({_src["phases"]})) | What trains | Where in this notebook |
    |---|---|---|
    | PreRL | One PPO teacher for each scene: robot only, box, sofa. | Sections 1 and 2: the tracking pay |
    | Distillation ([source]({_src["distillation"]})) | One student copies the teacher of each motion (DAgger). | [`learning/01_compounding_error.py`](../learning/01_compounding_error.py) |
    | PostRL | PPO fine-tunes the student, with one critic for each teacher. | Section 3: advantages for each critic |

    Notation: $e$ is a tracking error, and $r$ is the pay of a term. $\sigma$ is the tolerance of a term, `std` in the code.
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
    _src = halo_sources()
    mo.md(rf"""
    ## 1. The tracking kernel: tolerance and slope

    How should a reward pay for copying a motion? The policy learns from changes of the pay: a gradient step follows the slope (T2).
    Each tracking term compares one quantity of the robot with the reference motion: a position, an orientation or a velocity.
    The term pays $r = \exp(-e^2/\sigma^2)$ for the error $e$. The pay lies between zero and one.
    So the policy gets a learning signal only where the pay changes with the error.
    That change is the slope $dr/de = -(2e/\sigma^2)\,r$.
    Source: the anchor position term in [`mdp/rewards.py`]({_src["anchor_term"]}).
    The header of that file names BeyondMimic `whole_body_tracking` as its base.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    kernel_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"r &= \exp\!\big(-\note{ee}{\tangle{e}}^2 \,/\, \note{ss}{\tangle{sigma}}^2\big) \\[6pt]"
                r"\frac{dr}{de} &= -\frac{2 \cdot \tangle{e}}{\tangle{sigma}^2} \cdot r"
                r"\end{aligned}"
            ),
            parameters={
                "e": {"value": 0.5, "min_value": 0.01, "max_value": 1.5, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "sigma": {"value": 0.3, "min_value": 0.05, "max_value": 1.5, "step": 0.01, "digits": 2, "color": MODEL},
            },
            notes={"ee": "tracking error: robot minus reference", "ss": "tolerance: the std of the term"},
            theme="light",
        )
    )
    return (kernel_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, kernel_widget, mo):
    _v, _v0 = kernel_widget.values, kernel_widget.committed_values
    _e, _sig = _v["e"], _v["sigma"]
    pay_now = float(kernel(_e, _sig))
    slope_now = float(kernel_slope(_e, _sig))
    peak_now = slope_peak(_sig)
    _grid = np.linspace(0.0, 1.5, 301)
    _rows = [{"e": float(a), "r": float(b), "slope": float(-c)}
             for a, b, c in zip(_grid, kernel(_grid, _sig), kernel_slope(_grid, _sig))]
    _before = [{"e": float(a), "r": float(b), "slope": float(-c)}
               for a, b, c in zip(_grid, kernel(_grid, _v0["sigma"]), kernel_slope(_grid, _v0["sigma"]))]
    _now = {"e": _e, "r": pay_now, "slope": -slope_now}
    _peak = {"e": peak_now["error"], "slope": peak_now["height"]}
    _pay_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 1.5], label: "error e" },
            y: { domain: [0, 1], grid: true, label: "pay r" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "e", y: "r", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "e", y: "r", stroke: "#147a68", strokeWidth: 2 }),
                Plot.ruleX([now.e], { stroke: "#b45b1b" }),
                Plot.dot([now], { x: "e", y: "r", fill: "#b45b1b", r: 4 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "now": _now},
        width=330,
        height=250,
    )
    _slope_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 1.5], label: "error e" },
            y: { grid: true, label: "slope |dr/de|" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "e", y: "slope", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "e", y: "slope", stroke: "#222222", strokeWidth: 2 }),
                Plot.ruleX([now.e], { stroke: "#b45b1b" }),
                Plot.dot([peak], { x: "e", y: "slope", fill: "#6f5cbd", r: 5 }),
                Plot.dot([now], { x: "e", y: "slope", fill: "#b45b1b", r: 4 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "now": _now, "peak": _peak},
        width=330,
        height=250,
    )
    mo.vstack(
        [
            kernel_widget,
            mo.hstack([_pay_plot, _slope_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the pay $r = {pay_now:.3f}$ against the error. Right: the slope, now $|dr/de| = {-slope_now:.3f}$.
                The orange rule marks your error. The purple dot marks the peak of the slope.
                The dashed gray curves show the state before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return pay_now, peak_now, slope_now


@app.cell(hide_code=True)
def _(kernel_widget, mo, pay_now, peak_now, slope_now):
    _e, _sig = kernel_widget.values["e"], kernel_widget.values["sigma"]
    _best = best_tolerance(_e)
    _src = halo_sources()
    _terms = halo_tracking_terms()
    _rows = "\n".join(
        f"    | `{t['term']}` | {t['what']} | {t['std']:.1f} {t['unit']} | {slope_peak(t['std'])['error']:.2f} {t['unit']}"
        f" | {half_pay_error(t['std']):.2f} {t['unit']} |"
        for t in _terms
    )
    _bonus = {name: w for name, w, _ in halo_bounded_bonus_terms()}
    mo.md(rf"""
    **Analogy.** A metal detector beeps louder near the coin. Far away it stays silent, and you get no hint where to walk.
    The tolerance $\sigma$ sets how far the detector reaches.

    **Do.** Predict first, then drag to check:

    1. Set $\sigma$ to 0.1 and $e$ to 0.5. Is any slope left?
    2. Set $\sigma$ to 0.4. At which error does the slope peak?
    3. Keep $e$ and drag $\sigma$. Which $\sigma$ gives the largest slope at your error?

    **Observe.** Now $r = {pay_now:.3f}$ and $dr/de = {slope_now:.3f}$.
    The slope peaks at $e = \sigma/\sqrt2 = {peak_now["error"]:.3f}$ with the height {peak_now["height"]:.2f}.
    At your error the slope reaches {100 * abs(slope_now) / peak_now["height"]:.0f} % of that peak.
    For the error $e = {_e:.2f}$ the largest slope comes from $\sigma = e$: it is {_best["slope"]:.2f}.
    The [HALO config]({_src["reward_cfg"]}) sets one $\sigma$ for each of its {len(_terms)} tracking terms:

    | Term | Quantity | $\sigma$ | Peak slope at $\sigma/\sqrt2$ | Half pay at $\sigma\sqrt{{\ln 2}}$ |
    |---|---|---|---|---|
{_rows}

    Each tracking term has the weight {_terms[0]["weight"]:.0f}, so the tracking terms pay at most {step_pay_bound(False) - _bonus["survival"]:.0f} per step.
    The [survival term]({_src["survival"]}) adds {_bonus["survival"]:.1f}.
    A [comment above the velocity terms]({_src["velocity_comment"]}) states the rule of this section.
    A wider kernel saturates near the pay of one, and then its slope fades.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _src = halo_sources()
    _s = swing_setup()
    mo.md(rf"""
    A robot with the right poses can still lose its pay. Why? The error $e$ also has a part in time.
    HALO moves its reference one clip frame forward at each control step.
    Source: [`mdp/commands.py`]({_src["time_index"]}). So the reference runs on the clock of the clip.
    Take one link that swings about one axis as $q = A\sin(2\pi\phi)$. The motion phase $\phi$ counts cycles.
    A robot that lags the reference by $d$ cycles has the error $e = -2A\sin(\pi d)\cos(2\pi\phi - \pi d)$.
    Over one cycle its root mean square is $\sqrt2\,A\,|\sin(\pi d)|$.
    A tempo error of $\Delta$ makes the lag grow: $d = \Delta\,t/T$ for the period $T$.
    So the pay of a clock-driven reference fades, and the slope fades with it.
    A second reference looks up the pose at an estimate $\hat\phi$ of the robot's own phase.
    Then $d$ is only the error of that estimate, and it does not grow.
    The price: this reference no longer pays for the tempo. Another term must ask for it.
    DeepPhase learns such a phase from motion data. A periodic autoencoder fits $A\sin(2\pi(Ft - S)) + B$ to each latent curve.
    The phase is the point $(A\sin 2\pi S,\ A\cos 2\pi S)$ on a circle. It turns with the frequency $F$.
    Source: Starke, Mason and Komura (2022), DeepPhase, *ACM Transactions on Graphics* 41(4), equations 2 to 5, 8 and 9.
    The widget uses $A = {_s["amplitude"]}$ rad, $T = {_s["period"]:.0f}$ s and $\sigma = {_s["sigma"]}$ rad, the tolerance of the body orientation term.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, mo):
    swing_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"d_{\text{clock}}(t) &= \note{tp}{\tangle{tempo}}\,\% \cdot t / T \\"
                r"d_{\text{phase}}(t) &= \note{pe}{\tangle{eps}} \cdot \eta_t"
                r"\end{aligned}"
            ),
            parameters={
                "tempo": {"value": 8, "min_value": 0, "max_value": 25, "step": 1, "digits": 0, "color": UNCERTAINTY},
                "eps": {"value": 0.03, "min_value": 0.0, "max_value": 0.2, "step": 0.01, "digits": 2,
                        "color": UNCERTAINTY},
            },
            notes={"tp": "tempo error of the robot", "pe": "phase estimate error, in cycles"},
            theme="light",
        )
    )
    return (swing_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, swing_widget):
    _s = swing_setup()
    _v, _v0 = swing_widget.values, swing_widget.committed_values
    swing_now = swing_pays(_v["tempo"], _v["eps"], _s)
    _before = swing_pays(_v0["tempo"], _v0["eps"], _s)
    _names = ["clock of the clip", "own phase of the robot"]
    _rows = [{"t": float(a), "r": float(b), "ref": _names[0]} for a, b in zip(swing_now["t"], swing_now["time"])]
    _rows += [{"t": float(a), "r": float(b), "ref": _names[1]} for a, b in zip(swing_now["t"], swing_now["phase"])]
    _gone = [{"t": float(a), "r": float(b)} for a, b in zip(_before["t"], _before["time"])]
    _plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginTop: 30, marginBottom: 40, style: { fontSize: "12px" },
            color: { legend: true, domain: names, range: ["#b45b1b", "#147a68"] },
            x: { domain: [0, span], label: "time t in s →", labelOffset: 34 },
            y: { domain: [0, 1.02], grid: true, label: "↑ pay r of the swing" },
            marks: [
                Plot.line(gone, { x: "t", y: "r", stroke: "#888888", strokeDasharray: "4,4", strokeWidth: 1 }),
                Plot.line(rows, { x: "t", y: "r", stroke: "ref", z: "ref", strokeWidth: 1.4 }),
            ],
        })
        """,
        variables={"rows": _rows, "gone": _gone, "names": _names, "span": _s["duration"]},
        width=680,
        height=260,
    )
    mo.vstack(
        [
            swing_widget,
            _plot,
            mo.md(
                rf"""
                The pay $r = \exp(-e^2/\sigma^2)$ at each control step of {_s["dt"]} s, for one swing and two references.
                Orange: the reference runs on the clock of the clip. Green: it reads the robot's phase, with a seeded error $\eta_t$.
                The dashed gray line is the orange pay before your last drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (swing_now,)


@app.cell(hide_code=True)
def _(mo, swing_now, swing_widget):
    _s = swing_setup()
    _tempo = swing_widget.values["tempo"]
    _half = rf"The lag reaches half a cycle after {50.0 * _s['period'] / _tempo:.1f} s." if _tempo > 0 else "The lag stays zero."
    mo.md(rf"""
    **Analogy.** A dancer follows a recording of the music. If she dances a little slow, she drifts off the beat, even with perfect steps.
    A drummer who plays to her steps never drifts. But he also never tells her to hurry.

    **Do.** Predict first, then drag to check:

    1. Set the tempo error to 0. Which reference pays more now?
    2. Set the tempo error to 10 %. At which time does the orange pay reach its lowest level?
    3. Raise the phase error until the green pay drops to the orange mean. Is that phase error large?

    **Observe.** Over {_s["duration"]:.0f} s the clock reference pays {float(swing_now["time"].mean()):.3f} on average, the phase reference {float(swing_now["phase"].mean()):.3f}.
    {_half} One cycle at that lag pays {float(cycle_mean_pay(0.5, _s["amplitude"], _s["sigma"])):.3f} on average.
    There the error has the root mean square {float(lag_rms(0.5, _s["amplitude"])):.3f} rad, against $\sigma = {_s["sigma"]}$ rad.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_kernel = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_kernel])
    return (check_kernel,)


@app.cell(hide_code=True)
def _(check_kernel, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_kernel.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _src = halo_sources()
    _n = len(halo_tracked_bodies())
    mo.md(rf"""
    ## 2. Many bodies in one term: the mean sits inside the exponent

    The slope of section 1 fades far beyond $\sigma$. A body term must pay for many bodies, and one of them can drift far.
    The body terms track {_n} bodies of the G1 at once ([body list]({_src["bodies"]})).
    The code averages the squared errors first and then applies the kernel:
    $r = \exp\big(-\tfrac{{1}}{{N}}\sum_b \|e_b\|^2/\sigma^2\big)$. By T3 this is a product of one factor for each body.
    Another choice is the mean of $N$ kernels, one kernel for each body.
    Let one hand drift away while the other bodies stay close. Which choice still pulls the hand back?
    Source: [`mdp/rewards.py`]({_src["body_term"]}), with $\sigma = {halo_std("motion_body_pos"):.1f}$ m for the body positions.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    body_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"r &= \exp\Big(-\frac{1}{N} \sum_{b=1}^{N} \frac{\|e_b\|^2}{\sigma^2}\Big), \quad N = \note{nn}{\tangle{n}} \\[6pt]"
                r"\|e_{\text{hand}}\| &= \note{eh}{\tangle{eh}}, \quad \|e_{\text{rest}}\| = \note{er}{\tangle{er}}"
                r"\end{aligned}"
            ),
            parameters={
                "n": {"value": len(halo_tracked_bodies()), "min_value": 1, "max_value": 30, "step": 1, "digits": 0,
                      "color": MODEL},
                "eh": {"value": 0.6, "min_value": 0.01, "max_value": 1.5, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "er": {"value": 0.05, "min_value": 0.0, "max_value": 0.5, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "nn": "number of tracked bodies",
                "eh": "error of one lost hand, in m",
                "er": "error of each other body, in m",
            },
            theme="light",
        )
    )
    return (body_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, body_widget, mo):
    _v, _v0 = body_widget.values, body_widget.committed_values
    _sig = halo_std("motion_body_pos")
    _n, _eh, _er = int(round(_v["n"])), _v["eh"], _v["er"]
    _n0 = int(round(_v0["n"]))
    body_now = {
        "inside": float(body_pay_inside(_eh, _er, _n, _sig)),
        "outside": float(body_pay_outside(_eh, _er, _n, _sig)),
        "slope_inside": float(-body_slope_inside(_eh, _er, _n, _sig)),
        "slope_outside": float(-body_slope_outside(_eh, _n, _sig)),
        "width": _sig * math.sqrt(_n),
        "n": _n,
    }
    _grid = np.linspace(0.0, 1.5, 301)
    _names = ["mean inside the exp (HALO)", "mean of kernels"]
    _rows = []
    for _name, _pay, _slope in [
        (_names[0], body_pay_inside(_grid, _er, _n, _sig), -body_slope_inside(_grid, _er, _n, _sig)),
        (_names[1], body_pay_outside(_grid, _er, _n, _sig), -body_slope_outside(_grid, _n, _sig)),
    ]:
        _rows += [{"e": float(a), "r": float(b), "slope": float(c), "form": _name} for a, b, c in zip(_grid, _pay, _slope)]
    _before = [{"e": float(a), "r": float(b), "slope": float(c)} for a, b, c in zip(
        _grid, body_pay_inside(_grid, _v0["er"], _n0, _sig), -body_slope_inside(_grid, _v0["er"], _n0, _sig))]
    _marks = """
        Plot.plot({
            width, height,
            x: { domain: [0, 1.5], label: "hand error (m)" },
            y: { grid: true, label: LABEL },
            color: { legend: LEGEND, domain: names, range: ["#147a68", "#6f5cbd"] },
            marks: [
                Plot.ruleY([0]),
                Plot.line(before, { x: "e", y: KEY, stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "e", y: KEY, stroke: "form", strokeWidth: 2 }),
                Plot.ruleX([hand], { stroke: "#b45b1b" }),
            ],
        })
    """
    _vars = {"rows": _rows, "before": _before, "names": _names, "hand": _eh}
    _pay_plot = ObservablePlot(
        _marks.replace("LABEL", '"pay r"').replace("KEY", '"r"').replace("LEGEND", "true"),
        variables=_vars, width=330, height=270,
    )
    _slope_plot = ObservablePlot(
        _marks.replace("LABEL", '"slope for the hand"').replace("KEY", '"slope"').replace("LEGEND", "false"),
        variables=_vars, width=330, height=270,
    )
    mo.vstack(
        [
            body_widget,
            mo.hstack([_pay_plot, _slope_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Teal: HALO's term, the mean inside the exponent. Purple: the mean of {_n} kernels.
                At your hand error the HALO term pays {body_now["inside"]:.3f}; the mean of kernels pays {body_now["outside"]:.3f}.
                The dashed gray curve shows the HALO term before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (body_now,)


@app.cell(hide_code=True)
def _(body_now, body_widget, mo):
    _eh = body_widget.values["eh"]
    _ratio = body_now["slope_inside"] / body_now["slope_outside"]
    mo.md(rf"""
    **Analogy.** HALO's term is a product: $\exp(-\tfrac{{1}}{{N}}\sum_b x_b) = \prod_b \exp(-x_b/N)$.
    A team grade that multiplies the member grades drops for everybody when one member fails.
    So the team helps that member. An average lets the team ignore the member.

    **Do.** Predict first, then drag to check:

    1. Drag the hand error to 1.0 m. Which curve still has a slope?
    2. Set $N$ to 1. Why do the two curves meet?
    3. Raise the error of the other bodies. What happens to the HALO pay and to the slope for the hand?

    **Observe.** With $N = {body_now["n"]}$, the HALO term acts on the hand like one kernel of width $\sigma\sqrt N = {body_now["width"]:.2f}$ m.
    At the hand error {_eh:.2f} m its slope is ${tex_number(body_now["slope_inside"])}$.
    The mean of kernels gives the slope ${tex_number(body_now["slope_outside"])}$, so the HALO slope is ${tex_number(_ratio)}$ times larger.
    The HALO term never pays more than the mean of kernels, here {body_now["inside"]:.3f} against {body_now["outside"]:.3f}.
    The reason is Jensen's inequality: $\exp(-x)$ is convex.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_bodies = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_bodies])
    return (check_bodies,)


@app.cell(hide_code=True)
def _(check_bodies, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_bodies.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _src = halo_sources()
    _setup = toy_setup()
    mo.md(rf"""
    ## 3. One actor, many critics: advantages for each critic

    One actor learns all motions, so the advantages of all skills enter one policy gradient (T1).
    Can one loud skill drown the others? In the PostRL phase one actor plays every motion.
    Each motion routes to the critic of its teacher.
    The skills earn different pay: a box push adds the [object terms]({_src["object_terms"]}).
    So a box push pays up to {step_pay_bound(True):.1f} per step, a motion without object up to {step_pay_bound(False):.1f}.
    The policy gradient sums $\hat A_i\,\nabla_w \log\pi(a_i)$ over the batch.
    With one global normalization, the skill with the larger pay has the larger advantages and steers the shared weights.
    HALO normalizes within the samples of each critic: $\hat A_i = (A_i - \mu_k)/\sigma_k$.
    A pay scale multiplies both $A_i - \mu_k$ and $\sigma_k$ (T4), so it cancels.
    Sources: [`compute_returns`]({_src["compute_returns"]}), [`standardize`]({_src["standardize"]}),
    and the flag `normalize_advantage_per_critic` in [`local_rsl_rl_cfg.py`]({_src["flag"]}).

    The toy: two skills share one actor $a \sim \mathcal{{N}}(w^\top x_k,\ s^2)$ with two weights $w$.
    The exploration std $s = {_setup["s"]:.1f}$ is the PostRL start value of HALO.
    Skill $k$ pays $c_k \exp(-(a - a_k^\star)^2/\sigma^2)$ with $\sigma = {_setup["sigma"]:.1f}$, and its critic knows its mean pay.
    The curves use the expected update, the limit of a large batch, with plain gradient steps of size {_setup["alpha"]:.2f}.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, WEIGHT, mo):
    critic_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"g &= \frac{1}{B} \sum_{i} \hat A_i \, \nabla_w \log \pi(a_i \mid x_{k_i}) \\[6pt]"
                r"\hat A_i &= (A_i - \mu_{k_i}) \,/\, \sigma_{k_i} \\[6pt]"
                r"\frac{c_2}{c_1} &= \note{cc}{\tangle{ratio}}, \qquad \frac{n_1}{B} = \note{pp}{\tangle{share}}"
                r"\end{aligned}"
            ),
            parameters={
                "ratio": {"value": 5.0, "min_value": 0.1, "max_value": 10.0, "step": 0.1, "digits": 1, "color": DATA},
                "share": {"value": 0.5, "min_value": 0.05, "max_value": 0.95, "step": 0.05, "digits": 2, "color": WEIGHT},
            },
            notes={"cc": "pay scale of skill 2 over skill 1", "pp": "share of the batch from skill 1"},
            theme="light",
        )
    )
    return (critic_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, critic_widget, mo):
    _setup = toy_setup()
    _ratio, _share = critic_widget.values["ratio"], critic_widget.values["share"]
    runs = {mode: learning_run(_ratio, _share, mode, _setup) for mode in ("global", "per_critic")}
    _labels = {"global": "global normalization", "per_critic": "per critic (HALO)"}
    _paths = [{"w1": float(w[0]), "w2": float(w[1]), "mode": _labels[mode], "t": t}
              for mode, run in runs.items() for t, w in enumerate(run["w"])]
    _lines = []
    for _k in range(2):
        _seg = line_in_box(_setup["x"][_k], _setup["targets"][_k], _setup["box"])
        _lines += [{"w1": p[0], "w2": p[1], "skill": f"skill {_k + 1}"} for p in _seg]
    _star = target_point(_setup)
    _x0, _x1, _y0, _y1 = _setup["box"]
    _path_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [x0, x1], label: "weight w1" },
            y: { domain: [y0, y1], label: "weight w2" },
            color: { legend: true, domain: modes, range: ["#444444", "#246bce"] },
            marks: [
                Plot.line(lines.filter(d => d.skill === "skill 1"), { x: "w1", y: "w2", stroke: "#147a68" }),
                Plot.line(lines.filter(d => d.skill === "skill 2"),
                          { x: "w1", y: "w2", stroke: "#147a68", strokeDasharray: "6,3" }),
                Plot.line(paths, { x: "w1", y: "w2", stroke: "mode", strokeWidth: 2 }),
                Plot.dot(paths, { x: "w1", y: "w2", fill: "mode", r: 1.5 }),
                Plot.dot([{ w1: 0, w2: 0 }], { x: "w1", y: "w2", fill: "#222222", r: 4 }),
                Plot.dot([star], { x: "w1", y: "w2", stroke: "#222222", r: 6 }),
            ],
        })
        """,
        variables={"paths": _paths, "lines": _lines, "modes": list(_labels.values()),
                   "star": {"w1": float(_star[0]), "w2": float(_star[1])},
                   "x0": _x0, "x1": _x1, "y0": _y0, "y1": _y1},
        width=330,
        height=330,
    )
    _errors = [{"t": t, "error": float(err[k]), "mode": _labels[mode], "skill": f"skill {k + 1}"}
               for mode, run in runs.items() for t, err in enumerate(run["errors"]) for k in range(2)]
    _error_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "gradient step" },
            y: { grid: true, label: "error |w·x_k − a*_k|" },
            color: { legend: true, domain: modes, range: ["#444444", "#246bce"] },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleY([tol], { stroke: "#147a68", strokeDasharray: "2,3" }),
                Plot.line(errors.filter(d => d.skill === "skill 1"), { x: "t", y: "error", stroke: "mode", strokeWidth: 2 }),
                Plot.line(errors.filter(d => d.skill === "skill 2"),
                          { x: "t", y: "error", stroke: "mode", strokeWidth: 2, strokeDasharray: "6,3" }),
            ],
        })
        """,
        variables={"errors": _errors, "modes": list(_labels.values()), "tol": _setup["tol"]},
        width=330,
        height=330,
    )
    mo.vstack(
        [
            critic_widget,
            mo.hstack([_path_plot, _error_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Left: the shared weights over {_setup["steps"]} steps from the black dot. On each teal line one skill hits its target.
                The open circle is the point where both skills hit. Right: the error of each skill.
                Solid lines: skill 1. Dashed lines: skill 2. The dotted teal rule marks the error {_setup["tol"]:.2f}.
                """
            ),
        ],
        gap=0.6,
    )
    return (runs,)


@app.cell(hide_code=True)
def _(critic_widget, mo, runs):
    _setup = toy_setup()
    _first = first_update_summary(critic_widget.values["ratio"], critic_widget.values["share"], _setup)
    _end = {mode: run["errors"][-1] for mode, run in runs.items()}
    _until = {mode: steps_until(run["errors"], _setup["tol"]) for mode, run in runs.items()}

    def _steps(n):
        return f"after {n} steps" if n is not None else f"not within {_setup['steps']} steps"

    mo.md(rf"""
    **Analogy.** Two teams share one coach. One team reports its scores in points, the other in thousands of points.
    With one common scale, the coach hears only the loud team. Per-critic normalization grades each team on its own curve.

    **Do.** Predict first, then drag to check:

    1. Set $c_2/c_1$ to 1 and the share to 0.5. Do the two modes differ much?
    2. Drag $c_2/c_1$ to 10. Predict the error of skill 1 with global normalization.
    3. Set $c_2/c_1$ to 1 and drag the share to 0.9. Does per-critic normalization still balance the skills?

    **Observe.** In the first step skill 2 gives {_first["global"]["share2"]:.0f} % of the global update.
    It gives {_first["per_critic"]["share2"]:.0f} % of the per-critic update.
    The global step points {_first["global"]["angle1"]:.0f}° away from the gradient of skill 1; the per-critic step {_first["per_critic"]["angle1"]:.0f}°.

    | After {_setup["steps"]} steps | Error of skill 1 | Error of skill 2 | Both within {_setup["tol"]:.2f} |
    |---|---|---|---|
    | Global normalization | {_end["global"][0]:.3f} | {_end["global"][1]:.3f} | {_steps(_until["global"])} |
    | Per critic (HALO) | {_end["per_critic"][0]:.3f} | {_end["per_critic"][1]:.3f} | {_steps(_until["per_critic"])} |

    The per-critic numbers do not move with $c_2/c_1$: the pay scale cancels.
    They move with the share $n_1/B$. Normalization for each critic does not fix the sample share.
    The gradients of the two skills form an angle of {_first["between"]:.0f}°. So the loud skill can push the quiet skill off its target.
    Far from the target the slope of section 1 fades, and the quiet skill does not come back soon.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_critics = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_critics])
    return (check_critics,)


@app.cell(hide_code=True)
def _(check_critics, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_critics.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: where the slope peaks": mo.md(r"""
            Why find the peak? The slope is the learning signal (T2), so its peak shows the errors that learn fastest.
            The slope magnitude is $f(e) = \tfrac{2e}{\sigma^2}\exp(-e^2/\sigma^2)$. Its derivative is
            $f'(e) = \tfrac{2}{\sigma^2}\exp(-e^2/\sigma^2)\,(1 - 2e^2/\sigma^2)$.
            It is zero at $e = \sigma/\sqrt2$. There $f = \sqrt2\,\exp(-1/2)\,/\,\sigma$.

            Why also vary $\sigma$? The designer picks $\sigma$, and the robot shows a typical error.
            Now fix the error and vary $\sigma$. Put $u = 1/\sigma^2$: $f = 2e\,u\exp(-e^2 u)$.
            The derivative in $u$ is zero at $u = 1/e^2$, so the best tolerance is $\sigma = e$.
            There the slope is $2\exp(-1)/e$.
            The tests `test_slope_peaks_at_sigma_over_root_two` and `test_best_tolerance_for_an_error_is_the_error` check both on fine grids.
            """),
            "Derivation: a timing lag as a tracking error": mo.md(r"""
            Why write the lag as an error? Then the kernel of section 1 tells how much pay a lag costs.
            The reference swings as $A\sin(2\pi\phi)$ and the robot as $A\sin(2\pi(\phi - d))$.
            The identity $\sin x - \sin y = 2\cos\frac{x + y}{2}\sin\frac{x - y}{2}$ gives $e = -2A\sin(\pi d)\cos(2\pi\phi - \pi d)$.
            The mean of $\cos^2$ over one cycle is $1/2$, so the root mean square is $\sqrt2\,A\,|\sin(\pi d)|$.
            Write $k = (2A\sin(\pi d)/\sigma)^2$ and $\theta = 2\pi\phi - \pi d$. The pay is $\exp(-k\cos^2\theta)$.
            With $\cos^2\theta = (1 + \cos 2\theta)/2$, its mean over one cycle is
            $$\bar r(d) = e^{-k/2}\,\frac{1}{2\pi}\int_0^{2\pi} e^{-(k/2)\cos u}\,du = e^{-k/2}\,I_0(k/2).$$
            $I_0$ is the modified Bessel function of order zero, `np.i0`. The mean is lowest at $d = 1/2$.
            Only a periodic swing gets its pay back after a full cycle of lag. A walk also moves the pelvis forward.
            DeepPhase turns the phase forward with the learned frequency: $S(t + \Delta t) = S(t) - F\,\Delta t$, the rotation in equation 9.
            Tests: `test_lag_error_is_a_product_and_its_rms_matches`, `test_cycle_mean_pay_matches_a_grid_average`,
            `test_time_index_pay_beats_and_phase_index_pay_does_not_drift`.
            """),
            "Derivation: one lost body widens the kernel": mo.md(r"""
            Why split the exponent? T3 turns its sum into a product, and one factor holds the lost body.
            Let one body have the error $e_h$ and the other $N-1$ bodies the error $e_r$. Then
            $$\begin{aligned} r &= \exp\Big(-\frac{e_h^2 + (N-1)\,e_r^2}{N\sigma^2}\Big) \\[4pt] &= \exp\Big(-\frac{(N-1)\,e_r^2}{N\sigma^2}\Big)\,\exp\Big(-\frac{e_h^2}{(\sigma\sqrt N)^2}\Big). \end{aligned}$$
            The first factor does not depend on $e_h$. For the hand, the term is a kernel of width $\sigma\sqrt N$.
            The mean of kernels gives the hand the kernel of width $\sigma$, with the weight $1/N$.
            The function $\exp(-x)$ is convex, so Jensen's inequality gives $\exp(-\bar x) \le \overline{\exp(-x)}$.
            Tests: `test_one_lost_body_acts_like_a_kernel_of_width_sigma_root_n`, `test_mean_inside_never_pays_more_than_the_mean_of_kernels`.
            """),
            "Derivation: the expected pay of a Gaussian policy": mo.md(r"""
            Why an expected pay? The toy of section 3 follows the mean update of a random policy.
            For $a \sim \mathcal{N}(m, s^2)$, the expected kernel is an integral of two Gaussian shapes:
            $$J(m) = \mathbb{E}\big[e^{-(a - a^\star)^2/\sigma^2}\big] = \frac{\sigma}{\sqrt{\sigma^2 + 2s^2}}\,\exp\Big(-\frac{(m - a^\star)^2}{\sigma^2 + 2s^2}\Big).$$
            The exploration widens the kernel from $\sigma^2$ to $\sigma^2 + 2s^2$. The square of the kernel is the kernel with $\sigma/\sqrt2$.
            That gives $\mathbb{E}[\kappa^2]$ and the standard deviation $\mathrm{sd}(m)$ of the pay.
            The product of two Gaussians is the same algebra as the Kalman update in [`robotics/06_kalman_1d.py`](../robotics/06_kalman_1d.py).
            Tests: `test_expected_pay_matches_monte_carlo`, `test_expected_pay_slope_matches_finite_differences`.
            """),
            "Derivation: why the pay scale cancels for each critic": mo.md(r"""
            Why compare the expected updates? They show which numbers steer the shared weights.
            Skill $k$ has the advantage $A = c_k\,(\kappa - J_k)$. The score has mean zero, so a baseline changes no expectation
            (see [`rl/06_policy_gradient.py`](06_policy_gradient.py)). Thus $\mathbb{E}[A\,\nabla_w\log\pi] = c_k\,\nabla_w J_k$.
            Per critic, $\sigma_k = c_k\,\mathrm{sd}_k$ (T4), and the expected update is
            $$g_{\text{critic}} = \sum_k p_k\,\frac{c_k\,\nabla_w J_k}{c_k\,\mathrm{sd}_k} = \sum_k p_k\,\frac{\nabla_w J_k}{\mathrm{sd}_k}.$$
            The pay scale $c_k$ cancels; the share $p_k$ stays. One global normalization divides by one number for all skills:
            $$g_{\text{global}} = \frac{\sum_k p_k\,c_k\,\nabla_w J_k}{\sqrt{\sum_k p_k\,c_k^2\,\mathrm{sd}_k^2}}.$$
            Tests: `test_per_critic_update_ignores_the_pay_scale`, `test_sampled_update_matches_the_expected_update`,
            `test_standardization_gives_mean_zero_and_std_one_for_each_critic`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _case = teach_back_case()
    _src = halo_sources()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** Skill A pays about {_case["pay_a"]:.0f} per step, skill B about {_case["pay_b"]:.0f}. Both have the same share of the batch.
            With one global normalization, which skill steers the shared policy?
            What does per-critic normalization change, and what does it leave alone? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            Skill A steers. Its advantages are about {_case["pay_a"] / _case["pay_b"]:.0f} times larger.
            One global normalization divides all advantages by the same number, so the ratio stays.
            Per-critic normalization divides the advantages of each skill by their own standard deviation. The pay scale cancels.
            It leaves the sample share alone: a skill with more samples still pulls harder.
            """)}),
            mo.md(rf"""
            **Gap check.** If the answer did not come, reread section 3 and the last derivation.
            Then read the baseline part of [`rl/06_policy_gradient.py`](06_policy_gradient.py) and the [docstring of `multi_critic_ppo.py`]({_src["multi_critic"]}).
            For the timing part of section 1, read Stage 2 of [`integrations/ai4animation/README.md`](../../integrations/ai4animation/README.md).
            It tests how well a learned phase works as a clock. Its gap check notes that a real gait changes its frequency.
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
