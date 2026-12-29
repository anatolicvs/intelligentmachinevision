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
def code_constants():
    """Settings of the G1 walking task and of its PPO, as the code sets them.

    weights, tracking_sigma: real2sim2real/robots/g1_loco/env.py lines 53 to 64. reward_clip: env.py line 296.
    lean_ref: the wanted torso up direction of Playground joystick.py _cost_orientation (lines 704 to 705).
    dt: robots/g1_loco/layout.py line 35 (CTRL_DT). episode_steps: env.py line 42.
    gamma, learning_rate, unroll, minibatches, updates: Playground config/locomotion_params.py lines 37 to 41;
    clip_eps and entropy_cost: lines 99 and 101. robots/g1_loco/train.py lines 41 to 48 keeps them.
    num_evals: train.py line 57. gae_lambda: Brax 0.14.2 ppo/train.py line 208 (default, kept by train.py).
    """
    return {
        "weights": {"tracking_lin_vel": 1.0, "tracking_ang_vel": 0.75, "ang_vel_xy": -0.15, "orientation": -2.0,
                    "action_rate": -0.01, "feet_air_time": 2.0, "feet_slip": -0.25, "feet_phase": 1.0,
                    "stand_still": -1.0, "termination": -100.0, "contact_force": -0.01,
                    "joint_deviation_knee": -0.1, "joint_deviation_hip": -0.5, "dof_pos_limits": -1.0,
                    "pose": -0.1},
        "tracking_sigma": 0.25, "reward_clip": 10000.0, "lean_ref": (0.073, 0.0, 1.0), "dt": 0.02,
        "episode_steps": 1000, "gamma": 0.97, "gae_lambda": 0.95, "clip_eps": 0.2, "entropy_cost": 0.005,
        "learning_rate": 3e-4, "unroll": 20, "minibatches": 32, "updates": 4, "num_evals": 21,
    }


@app.function
def term_meaning():
    """What each of the 15 reward terms of env.py _get_reward (lines 376 to 397) measures, in a few words."""
    return {
        "tracking_lin_vel": "follows the walking speed of the command",
        "tracking_ang_vel": "follows the turning speed of the command",
        "ang_vel_xy": "torso rocks forward, back or sideways",
        "orientation": "torso up direction leaves the wanted lean",
        "action_rate": "targets jump from one step to the next",
        "feet_air_time": "a foot stays up long enough in a step",
        "feet_slip": "a foot on the floor while the body slides",
        "feet_phase": "foot height follows the gait clock",
        "stand_still": "joints leave the default pose while the command says stand",
        "termination": "the episode ends: a fall, or the two feet touch",
        "contact_force": "a foot hits the floor harder than 500 N",
        "joint_deviation_knee": "knees leave the default pose",
        "joint_deviation_hip": "hip roll and yaw leave the default pose",
        "dof_pos_limits": "joints come close to their limits",
        "pose": "legs and waist leave the default pose",
    }


@app.function
def measured():
    """Numbers of the selected walking policy (run seed3), from real2sim2real/results/g1_loco.json.

    run, num_envs, num_timesteps: runs[3] (selected_policy.run is "seed3").
    curve: runs[3].curve.eval_reward_by_step, pairs (environment step, mean evaluation reward of an episode).
    length_first, length_last: runs[3].curve.first and .last, key eval_episode_length (steps).
    """
    return {
        "run": "seed3", "num_envs": 16384, "num_timesteps": 600_000_000,
        "curve": [(0, -4.88), (30146560, -1.66), (60293120, 1.86), (90439680, 10.01), (120586240, 20.25),
                  (150732800, 23.23), (180879360, 26.88), (211025920, 28.93), (241172480, 31.05),
                  (271319040, 31.24), (301465600, 32.42), (331612160, 32.25), (361758720, 32.09),
                  (391905280, 33.22), (422051840, 32.68), (452198400, 33.6), (482344960, 34.64),
                  (512491520, 34.32), (542638080, 35.47), (572784640, 34.94), (602931200, 34.57)],
        "length_first": 44.4, "length_last": 968.3,
    }


@app.function
def tracking_term(error, sigma):
    """Playground tracking reward exp(-error^2 / sigma) (joystick.py lines 674 to 688)."""
    return math.exp(-error * error / sigma)


@app.function
def orientation_cost(tilt_deg, lean_ref=(0.073, 0.0, 1.0)):
    """Squared distance between the torso up direction and the wanted one (joystick.py lines 704 to 705).

    A forward lean by tilt_deg turns the up direction (0, 0, 1) into (sin t, 0, cos t).
    """
    t = math.radians(tilt_deg)
    up = (math.sin(t), 0.0, math.cos(t))
    return sum((a - b) ** 2 for a, b in zip(up, lean_ref))


@app.function
def step_score(walk_err, turn_err, tilt_deg, fell, other_terms=0.0):
    """Four of the 15 terms of one step, each times its weight and times dt, as env.py step (lines 294 to 296).

    other_terms is the weighted sum of the remaining 11 terms (0 here). Returns the four parts and the total.
    """
    c = code_constants()
    w, dt, sig = c["weights"], c["dt"], c["tracking_sigma"]
    parts = {
        "walking": w["tracking_lin_vel"] * tracking_term(walk_err, sig) * dt,
        "turning": w["tracking_ang_vel"] * tracking_term(turn_err, sig) * dt,
        "tilt": w["orientation"] * orientation_cost(tilt_deg, c["lean_ref"]) * dt,
        "fall": w["termination"] * float(fell) * dt,
    }
    total = min(max(sum(parts.values()) + other_terms * dt, -c["reward_clip"]), c["reward_clip"])
    return parts, total


@app.function
def perfect_tracking_score():
    """The most the two tracking terms can give in one step: (1.0 + 0.75) * dt."""
    c = code_constants()
    return (c["weights"]["tracking_lin_vel"] + c["weights"]["tracking_ang_vel"]) * c["dt"]


@app.function
def policy_targets():
    """Joint targets of the walking policy: 2 x 6 leg joints and 3 waist joints (layout.py lines 14 to 22)."""
    return 2 * 6 + 3


@app.function
def tracking_ceiling(steps):
    """The most the two tracking terms can add in an episode of `steps` steps."""
    return perfect_tracking_score() * steps


@app.function
def best_lean_deg():
    """The lean with the smallest orientation cost: tan(t) = 0.073 / 1 (zero slope of the cost)."""
    ref = code_constants()["lean_ref"]
    return math.degrees(math.atan2(ref[0], ref[2]))


@app.function
def horizon(gamma, dt):
    """Sum of all weights gamma^k: 1 / (1 - gamma) steps, and the same in seconds."""
    steps = 1.0 / (1.0 - gamma)
    return steps, steps * dt


@app.function
def discounted_sum(rewards, gamma):
    """The return of a list of rewards: r_0 + gamma r_1 + gamma^2 r_2 + ... (T1)."""
    return float(sum(r * gamma ** k for k, r in enumerate(rewards)))


@app.function
def fall_cost_now(gamma, k, step_reward, penalty):
    """How much more the future is worth now without a fall at step k than with it.

    Toy: the walker earns step_reward on every step. With a fall at step k it gets -penalty there and nothing after.
    The difference of the two returns is gamma^k (penalty + step_reward / (1 - gamma)) (no end of the episode).
    """
    return gamma ** k * (penalty + step_reward / (1.0 - gamma))


@app.function
def clipped_objective(rho, adv, eps):
    """PPO clipped surrogate of one action: min(rho A, clip(rho, 1 - eps, 1 + eps) A) (Schulman et al. 2017, eq. 7)."""
    return min(rho * adv, min(max(rho, 1.0 - eps), 1.0 + eps) * adv)


@app.function
def clipped_slope(rho, adv, eps):
    """d L / d rho of the clipped objective: A while the plain branch rho A is the smaller one, else 0."""
    if adv >= 0.0:
        return adv if rho < 1.0 + eps else 0.0
    return adv if rho > 1.0 - eps else 0.0


@app.function
def ppo_rounds(num_timesteps, num_envs, unroll, minibatches, num_evals):
    """Brax 0.14.2 PPO bookkeeping (ppo/train.py lines 367 to 379), with batch_size = num_envs // minibatches.

    Returns steps per round, rounds between two evaluations, all rounds, all environment steps.
    """
    per_round = (num_envs // minibatches) * unroll * minibatches
    per_eval = math.ceil(num_timesteps / ((num_evals - 1) * per_round))
    rounds = per_eval * (num_evals - 1)
    return per_round, per_eval, rounds, rounds * per_round


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    c = code_constants()
    steps, secs = horizon(c["gamma"], c["dt"])
    return [
        ("How does the G1 walking task turn 15 reward terms into one step score?",
         "Each term times its weight; the sum times dt = 0.02 s; then a clip to plus or minus 10,000 (env.py step)."),
        ("Why does one fall outweigh many good steps?",
         f"The fall weight is -100, so a fall step gives {-100 * c['dt']:.0f}. "
         f"A perfect tracking step gives at most {perfect_tracking_score():.3f}."),
        ("What is the return, and what does the discount do?",
         "The sum of the rewards after a step, each multiplied by gamma once per step of delay. "
         "Far rewards count less."),
        ("How far ahead does the walker's coach look with gamma = 0.97 and dt = 0.02 s?",
         f"1 / (1 - gamma) = {steps:.1f} steps, which is {secs:.2f} s."),
        ("What is the advantage of an action?",
         "The return after the action minus the usual return from the same state: A = Q - V."),
        ("When does the PPO clip stop pushing?",
         "When the ratio has left the band [1 - eps, 1 + eps] on the side that the advantage wants: "
         "above 1 + eps for A > 0, below 1 - eps for A < 0."),
        ("How many environment steps does one PPO round of the selected G1 run collect?",
         "16,384 worlds times 20 steps = 327,680 steps, then 4 passes of 32 minibatches."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Return: rewards, discounted per step",
         "The return after a step is G = r₀ + γ r₁ + γ² r₂ + ...: "
         "each reward is multiplied by the discount γ once for every step of delay."),
        ("T2", "Advantage: better than usual",
         "The advantage of an action is A = Q - V: the expected return after this action, "
         "minus the expected return from the same state under the policy."),
        ("T3", "PPO clips the probability ratio",
         "The PPO objective of one action is min(ρA, clip(ρ, 1 - ε, 1 + ε) A), where ρ is the new "
         "probability of the action divided by the old one."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("S", "Score card of one step", ["T1"]),
        ("H", "Discount sets the look-ahead", ["T1", "S"]),
        ("A", "Advantage from discounted scores", ["T2", "H"]),
        ("C", "Small clipped policy updates", ["T3", "A"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A runner earns 1 point on every step. With γ = 0.5, what are the next three steps worth now?",
         "1.75", ["3", "1.5", "0.875"],
         "1 + 0.5 + 0.25 = 1.75: each step of delay halves a point. The answer 3 forgets the discount. "
         "If this was new, read [Markov decision processes](../rl/01_mdp_bellman.py), section 1."),
        ("footing", "From a state the usual return is 10. After action a the expected return is 12. "
         "What is the advantage of a?",
         "+2", ["12", "-2", "22"],
         "A = Q - V = 12 - 10 = 2. The answer 12 forgets to subtract the usual return. "
         "If this was new, read [Generalized advantage estimation](../rl/07_gae.py), section 1."),
        ("footing", "The new policy makes an action 1.5 times as likely as the old one. ε = 0.2. "
         "What is the clipped ratio?",
         "1.2", ["1.5", "0.8", "1.0"],
         "clip(1.5, 0.8, 1.2) = 1.2: the ratio stops at the upper edge. The answer 1.5 skips the clip. "
         "If this was new, read [PPO: the clipped objective](../rl/08_ppo_clip.py), section 1."),
        (1, "A step follows the command perfectly, but the walker falls in it. What sets the sign of its score?",
         "The fall term", ["The walking term", "The turning term", "The tilt term"],
         "The fall term gives -100 times 0.02 = -2. The two tracking terms give at most 0.035 together. "
         "The tempting answer thinks good walking still saves the step."),
        (1, "The walking error grows from 0.25 to 0.5 m/s. What does the walking term exp(-e²/0.25) do?",
         "It falls from 0.78 to 0.37", ["It halves, from 0.78 to 0.39", "It stays near 0.78",
                                         "It falls from 0.78 to 0"],
         "exp(-0.0625/0.25) = 0.78 and exp(-0.25/0.25) = 0.37. The error is squared, so doubling it "
         "quadruples the exponent. Halving the term would be a straight line."),
        (2, "γ = 0.97 and one step lasts 0.02 s. How far ahead does the coach look?",
         "About 0.67 s", ["About 0.02 s", "About 33 s", "About 20 s"],
         "1 / (1 - 0.97) = 33.3 steps, times 0.02 s = 0.67 s. The answer 33 s mixes up steps and seconds."),
        (2, "You raise γ from 0.97 to 0.99. How much does a fall 50 steps ahead count now?",
         "More: 0.61 instead of 0.22", ["Less: 0.05 instead of 0.22", "The same: 0.22",
                                        "All of it: 1.0"],
         "$0.99^{50}$ = 0.61 and $0.97^{50}$ = 0.22. A γ closer to 1 forgets more slowly. "
         "The tempting answer thinks a larger number shrinks faster when raised to a power."),
        (3, "The advantage is positive and the ratio is already 1.3, with ε = 0.2. What does the objective do?",
         "It stops pushing the ratio up", ["It pushes the ratio up harder", "It pushes the ratio back down",
                                           "It pushes at the same rate"],
         "Above 1 + ε = 1.2 the clipped branch (1.2 A) is the smaller one, and it does not change with ρ. "
         "The slope is 0. The clip never pushes back; it only stops pushing."),
        (3, "The advantage is negative and the ratio is 0.7, with ε = 0.2. What is the slope of L in ρ?",
         "Zero", ["Equal to the advantage", "Equal to minus the advantage", "One"],
         "Below 1 - ε = 0.8 a negative advantage has already done its work: L = 0.8 A, flat. "
         "Above 0.8 the slope would be A."),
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


# flow figure: begin (generated by interactive_math/real2sim2real/robot_policy_flows.py, do not edit)
@app.function
def flow_svg():
    """The tile flow picture of this notebook (shared/flow_figure.py style)."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 110 970 338" width="100%" style="max-width:970px;height:auto" role="img" aria-labelledby="r2s56-ppo-title r2s56-ppo-desc">
<title id="r2s56-ppo-title">Learning by trial and error</title>
<desc id="r2s56-ppo-desc">Thousands of robots try at once. Each step gets a score. The advantage says which actions did better than usual. A clipped update changes the policy a little, and the robots try again.</desc>
<defs><marker id="r2s56-ppo-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect y="110" width="100%" height="100%" fill="#ffffff"/>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s56-ppo-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s56-ppo-head)"/>
<line x1="665.0" y1="210.0" x2="781.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s56-ppo-head)"/>
<path d="M845 350.0 V398.0 Q845 408.0 835 408.0 H135 Q125 408.0 125 398.0 V350.0" fill="none" stroke="#1b1b1b" stroke-width="3" stroke-dasharray="10 7" marker-end="url(#r2s56-ppo-head)"/>
<rect x="328.2" y="392.0" width="313.6" height="32" fill="#ffffff"/>
<text x="485.0" y="414.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-style="italic" fill="#1b1b1b" text-anchor="middle">repeat for 600 million steps</text>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M30 14 H70"/><path d="M36 14 L30 48 L38 80 H22"/><path d="M64 14 L74 44 L66 74 H82"/><circle cx="30" cy="48" r="5" fill="#fff"/><circle cx="74" cy="44" r="5" fill="#fff"/><path d="M10 92 H90" stroke-width="3.5" stroke-dasharray="7 6"/></g></g>
<g transform="translate(161.0 230.0) scale(1.0909)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Try</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">16,384 worlds</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-linecap="round" stroke-linejoin="round"><path d="M14 10 V86 H92" stroke-width="5"/><path d="M22 22 C30 56 40 64 52 68 S76 74 88 75" stroke-width="5"/><path d="M22 78 C34 74 42 60 52 46 S72 26 88 24" stroke-width="4" stroke-dasharray="7 6"/></g></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Score</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">15 reward terms</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M50 12 V86 M30 90 H70 M14 26 H86"/><path d="M14 26 L4 54 H24 Z M86 26 L76 54 H96 Z" stroke-width="4"/><circle cx="50" cy="12" r="5" fill="#fff"/></g></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Advantage</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">better than usual?</text>
<rect x="785.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(804.2 169.2) scale(0.8160)"><g stroke="#fff" stroke-width="3" stroke-linecap="round"><line x1="16" y1="26" x2="50" y2="16"/><line x1="16" y1="26" x2="50" y2="38"/><line x1="16" y1="26" x2="50" y2="62"/><line x1="16" y1="26" x2="50" y2="84"/><line x1="16" y1="50" x2="50" y2="16"/><line x1="16" y1="50" x2="50" y2="38"/><line x1="16" y1="50" x2="50" y2="62"/><line x1="16" y1="50" x2="50" y2="84"/><line x1="16" y1="74" x2="50" y2="16"/><line x1="16" y1="74" x2="50" y2="38"/><line x1="16" y1="74" x2="50" y2="62"/><line x1="16" y1="74" x2="50" y2="84"/><line x1="50" y1="16" x2="84" y2="36"/><line x1="50" y1="16" x2="84" y2="64"/><line x1="50" y1="38" x2="84" y2="36"/><line x1="50" y1="38" x2="84" y2="64"/><line x1="50" y1="62" x2="84" y2="36"/><line x1="50" y1="62" x2="84" y2="64"/><line x1="50" y1="84" x2="84" y2="36"/><line x1="50" y1="84" x2="84" y2="64"/></g><g fill="#fff"><circle cx="16" cy="26" r="8"/><circle cx="16" cy="50" r="8"/><circle cx="16" cy="74" r="8"/><circle cx="50" cy="16" r="8"/><circle cx="50" cy="38" r="8"/><circle cx="50" cy="62" r="8"/><circle cx="50" cy="84" r="8"/><circle cx="84" cy="36" r="8"/><circle cx="84" cy="64" r="8"/></g></g>
<g transform="translate(881.0 230.0) scale(1.0909)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Update</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">clip 0.2</text>
</svg>
"""
# flow figure: end


@app.function
def test_discounted_constant_sum_closed_form():
    # Geometric series: sum_{k<T} r gamma^k = r (1 - gamma^T) / (1 - gamma), against a plain loop.
    for r, gamma, n in [(0.035, 0.97, 1000), (1.0, 0.5, 3), (-2.0, 0.99, 250)]:
        closed = r * (1.0 - gamma ** n) / (1.0 - gamma)
        assert abs(discounted_sum([r] * n, gamma) - closed) < 1e-9


@app.function
def test_fall_cost_matches_two_streams():
    # Two reward streams of 20,000 steps: no fall, and a fall at step k. gamma^20000 is below 1e-90, so the
    # finite streams stand for the endless ones of the closed form.
    for gamma, k in [(0.97, 50), (0.9, 3), (0.99, 120)]:
        n, r, pen = 20_000, perfect_tracking_score(), 2.0
        keep = discounted_sum([r] * n, gamma)
        fall = discounted_sum([r] * k + [-pen] + [0.0] * (n - k - 1), gamma)
        assert abs((keep - fall) - fall_cost_now(gamma, k, r, pen)) < 1e-9


@app.function
def test_clip_is_flat_on_the_side_the_advantage_pushes():
    # Central differences of L(rho): slope 0 past the band edge that A pushes towards, slope A on the other side.
    h, eps = 1e-6, 0.2
    for adv in (1.3, -0.7):
        for rho in (0.5, 0.7, 0.95, 1.1, 1.3, 1.6):
            slope = (clipped_objective(rho + h, adv, eps) - clipped_objective(rho - h, adv, eps)) / (2 * h)
            assert abs(slope - clipped_slope(rho, adv, eps)) < 1e-6
    assert clipped_slope(1.3, 1.0, eps) == 0.0 and clipped_slope(0.7, -1.0, eps) == 0.0
    assert clipped_slope(0.7, 1.0, eps) == 1.0 and clipped_slope(1.3, -1.0, eps) == -1.0


@app.function
def test_orientation_cost_is_smallest_at_the_reference_lean():
    # Grid search over leans of -30 to 45 degrees against the closed form atan(0.073); the cost against the
    # distance of two vectors turned by an explicit rotation matrix about y.
    grid = np.linspace(-30.0, 45.0, 75_001)
    costs = np.array([orientation_cost(t) for t in grid])
    assert abs(grid[int(np.argmin(costs))] - best_lean_deg()) < 2e-3
    t = math.radians(17.0)
    rot_y = np.array([[math.cos(t), 0.0, math.sin(t)], [0.0, 1.0, 0.0], [-math.sin(t), 0.0, math.cos(t)]])
    up = rot_y @ np.array([0.0, 0.0, 1.0])
    assert abs(orientation_cost(17.0) - float(np.sum((up - np.array([0.073, 0.0, 1.0])) ** 2))) < 1e-12


@app.function
def test_step_score_of_a_perfect_step_and_of_a_fall():
    # A perfect step at the best lean earns the two tracking weights times dt, minus a tiny tilt cost
    # (the wanted up direction (0.073, 0, 1) is not of unit length). A fall adds -100 * 0.02 = -2.
    parts, total = step_score(0.0, 0.0, best_lean_deg(), 0)
    assert abs(parts["walking"] + parts["turning"] - perfect_tracking_score()) < 1e-12
    assert abs(total - perfect_tracking_score()) < 1e-6
    _, fallen = step_score(0.0, 0.0, best_lean_deg(), 1)
    assert abs((fallen - total) - (-2.0)) < 1e-12


@app.function
def test_round_count_matches_the_measured_curve():
    # Brax bookkeeping with the settings of the selected run gives the steps of the results file:
    # one evaluation every 92 rounds of 327,680 steps, 602,931,200 steps in all.
    c, m = code_constants(), measured()
    per_round, per_eval, rounds, total = ppo_rounds(m["num_timesteps"], m["num_envs"], c["unroll"],
                                                    c["minibatches"], c["num_evals"])
    steps = [s for s, _ in m["curve"]]
    assert per_round == 327_680 and per_eval == 92 and rounds == 1840
    assert steps[-1] == total and all(b - a == per_eval * per_round for a, b in zip(steps, steps[1:]))
    assert len(steps) == c["num_evals"]


@app.function
def test_quiz_answers():
    # Footing: 1 + 0.5 + 0.25; 12 - 10; clip(1.5, 0.8, 1.2).
    assert abs(discounted_sum([1.0, 1.0, 1.0], 0.5) - 1.75) < 1e-12
    assert min(max(1.5, 0.8), 1.2) == 1.2
    # Section 1: the fall term and the tracking ceiling; the walking term at 0.25 and 0.5 m/s.
    parts, _ = step_score(0.0, 0.0, 0.0, 1)
    assert abs(parts["fall"] + 2.0) < 1e-12 and abs(perfect_tracking_score() - 0.035) < 1e-12
    assert round(tracking_term(0.25, 0.25), 2) == 0.78 and round(tracking_term(0.5, 0.25), 2) == 0.37
    # Section 2: horizon 33.3 steps = 0.67 s; 0.97^50 = 0.22 and 0.99^50 = 0.61.
    steps, secs = horizon(0.97, 0.02)
    assert round(steps, 1) == 33.3 and round(secs, 2) == 0.67
    assert round(0.97 ** 50, 2) == 0.22 and round(0.99 ** 50, 2) == 0.61
    # Section 3: slope 0 past the band on the push side.
    assert clipped_slope(1.3, 1.0, 0.2) == 0.0 and clipped_slope(0.7, -1.0, 0.2) == 0.0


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


@app.function
def test_flow_figure_is_current():
    # flow_svg() must equal a fresh render of its spec in robot_policy_flows.py (same folder).
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).resolve().parent / "robot_policy_flows.py"
    if not path.exists():
        return
    spec = importlib.util.spec_from_file_location("robot_policy_flows", path)
    flows = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flows)
    assert flows.svg("56_ppo_trial_and_error") == flow_svg()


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
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    mo.vstack(
        [
            mo.md(rf"""
            # Learning to walk by trial and error: a score card, a coach and small steps

            **Analogy.** You learn to ride a bike. Nobody tells you the right leg moves. You try, you wobble,
            and sometimes you fall. A coach watches and says "better than usual" or "worse than usual".
            The coach also says: "do not change too much at once."

            The G1 humanoid must turn a walking command into {policy_targets()} joint targets,
            {1 / _c["dt"]:.0f} times a second.
            The walker learns them by trial and error. The method is PPO, short for proximal policy optimization.
            The **policy** is the walker's rule: it turns what the robot senses into joint targets.
            This notebook builds PPO from three parts: a score card, a coach who looks ahead, and small steps.
            """),
            mo.Html(flow_svg()),
            mo.md(rf"""
            Read the picture from left to right. Orange is where the work starts; the yellow tiles are the steps of
            one round. A GPU badge marks a step that runs on the graphics card.
            The dashed arrow goes back: the robots try again with the changed policy.

            | Where this idea lives in the repository | File |
            |---|---|
            | Reward terms, weights and the score of one step | [`real2sim2real/robots/g1_loco/env.py`](../../real2sim2real/robots/g1_loco/env.py) |
            | PPO settings and the training run | [`real2sim2real/robots/g1_loco/train.py`](../../real2sim2real/robots/g1_loco/train.py) |
            | Measured training curve of the selected run | [`real2sim2real/results/g1_loco.json`](../../real2sim2real/results/g1_loco.json) |

            | Notebooks that go deeper | Topic |
            |---|---|
            | [Policy gradient](../rl/06_policy_gradient.py) | why a score makes good actions more likely |
            | [Generalized advantage estimation](../rl/07_gae.py) | how to estimate the advantage |
            | [PPO: the clipped objective](../rl/08_ppo_clip.py) | the clip in depth |
            | [Tracking rewards](../rl/11_tracking_rewards_multi_critic.py) | the shape of exp tracking terms |
            | [The G1 walking controller](11_g1_walking.py) | observation, gait clock, tracking error |
            | [Walking with surprises](57_walking_with_surprises.py) | arm motion, hand load and pushes in training |
            """),
        ]
    )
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
    _n = len(code_constants()["weights"])
    mo.md(rf"""
    ## 1. The score card: {_n} terms become one number

    Trial and error needs a judge. After each step the walker needs one number that says how well it did.
    That number is the **reward** of the step.
    We want many things at once: follow the command, stay upright, step cleanly, never fall.
    Each wish becomes one **term**, a number measured on this step.
    Each term gets a **weight**: positive for what we want, negative for what we do not want.
    The reward is the weighted sum. The return (T1) then adds up the rewards of many steps.

    **Analogy.** A school report card has many subjects. Some subjects count more than others.
    The school still needs one final grade. So it weighs the subjects and adds them up.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, score_widget):
    _v = score_widget.values
    score_parts, score_total = step_score(_v["ev"], _v["ew"], _v["th"], _v["fall"])
    _rows = [{"term": k, "v": float(x)} for k, x in score_parts.items()] + [{"term": "total", "v": float(score_total)}]
    score_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 70,
            x: { grid: true, label: "share of the step score" },
            y: { domain: ["walking", "turning", "tilt", "fall", "total"], label: null },
            marks: [
                Plot.barX(rows, { x: "v", y: "term",
                                  fill: d => d.term === "total" ? "#444444" : (d.v >= 0 ? "#147a68" : "#b45b1b") }),
                Plot.ruleX([0], { stroke: "#222222" }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=620,
        height=220,
    )
    mo.vstack(
        [
            score_plot,
            mo.md("Green bars add to the score, orange bars take away, the gray bar is the total of the four. "
                  "Drag the numbers in the formula below. Set the fall to 1 and watch the scale of the axis."),
        ]
    )
    return score_parts, score_total


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    mo.md(rf"""
    The rule in steps, as `env.py` runs it after every policy step:

    1. Measure each of the {len(_c["weights"])} terms on this step: a speed error, a tilt, a fall (1 or 0).
    2. Turn errors into terms. A tracking term is $e^{{-\text{{error}}^2/\sigma}}$: 1 for no error, near 0 for a big one.
    3. Multiply each term by its weight.
    4. Add the products and multiply the sum by the step time $dt = {_c["dt"]}$ s.
    5. Clip the result to $\pm${_c["reward_clip"]:,.0f}.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    score_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"r &= dt\,\big(w_v\,e^{-e_v^2/\sigma} + w_\omega\,e^{-e_\omega^2/\sigma} \\"
                r"&\qquad + w_\theta\,c(\theta) + w_F\,F\big) \\[6pt]"
                r"e_v &= \note{a}{\tangle{ev}},\ \ e_\omega = \note{b}{\tangle{ew}},"
                r"\ \ \theta = \note{c}{\tangle{th}}^\circ,\ \ F = \note{d}{\tangle{fall}}"
                r"\end{aligned}"
            ),
            parameters={
                "ev": {"value": 0.3, "min_value": 0.0, "max_value": 1.5, "step": 0.01, "digits": 2,
                       "color": UNCERTAINTY},
                "ew": {"value": 0.2, "min_value": 0.0, "max_value": 1.5, "step": 0.01, "digits": 2,
                       "color": UNCERTAINTY},
                "th": {"value": 10.0, "min_value": -30.0, "max_value": 45.0, "step": 0.5, "digits": 1,
                       "color": STATE},
                "fall": {"value": 0, "min_value": 0, "max_value": 1, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"a": "walk error, m/s", "b": "turn error, rad/s", "c": "torso lean", "d": "1 if it fell"},
            theme="light",
        )
    )
    return (score_widget,)


@app.cell(hide_code=True)
def _(mo, score_parts, score_total, score_widget):
    _c = code_constants()
    _w = _c["weights"]
    _best = perfect_tracking_score()
    mo.vstack(
        [
            score_widget,
            mo.md(
                rf"""
                Weights: $w_v = {_w["tracking_lin_vel"]}$, $w_\omega = {_w["tracking_ang_vel"]}$,
                $w_\theta = {_w["orientation"]}$, $w_F = {_w["termination"]:.0f}$, $\sigma = {_c["tracking_sigma"]}$,
                $dt = {_c["dt"]}$ s. The tilt cost $c(\theta)$ is the squared distance between the torso's up arrow
                and the wanted one, $({_c["lean_ref"][0]}, 0, 1)$.
                Now: walking {score_parts["walking"]:+.4f}, turning {score_parts["turning"]:+.4f},
                tilt {score_parts["tilt"]:+.4f}, fall {score_parts["fall"] + 0.0:+.4f}.
                The step score is **{score_total:+.4f}**; a perfect tracking step earns {_best:.3f}.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _c, _m = code_constants(), measured()
    _rows = "\n".join(f"| `{k}` | {w:+g} | {term_meaning()[k]} |" for k, w in _c["weights"].items())
    _curve = [{"s": s / 1e6, "r": r} for s, r in _m["curve"]]
    curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "environment steps (millions)" },
            y: { grid: true, label: "evaluation score of an episode" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(rows, { x: "s", y: "r", stroke: "#147a68", strokeWidth: 2 }),
                Plot.dot(rows, { x: "s", y: "r", fill: "#147a68", r: 3 }),
            ],
        })
        """,
        variables={"rows": _curve},
        width=620,
        height=260,
    )
    _steps = _c["episode_steps"]
    mo.vstack(
        [
            mo.md(rf"""
            Our code computes all {len(_c["weights"])} terms in `_get_reward`
            ([`robots/g1_loco/env.py`](../../real2sim2real/robots/g1_loco/env.py), lines 376 to 397).
            `step` multiplies each term by its weight, the sum by $dt$, and clips it (lines 294 to 296).
            The weights sit in `default_config` (lines 53 to 64). They follow the G1 task of MuJoCo Playground
            ([`joystick.py`](https://github.com/google-deepmind/mujoco_playground/blob/ed49b250021e827ef1bb296e66df6b1e80b2794f/rss2025/mujoco_playground/_src/locomotion/g1/joystick.py),
            lines 52 to 85). Three things differ. The action rate counts, and the hip term weighs twice as much
            (comments in `env.py`). The upstream collision term (line 77) is left out.
            The tracking terms are those of `joystick.py` lines 674 to 688; the tilt cost is lines 704 to 705.
            """),
            mo.md("| Term | Weight | It grows when |\n|---|---|:---|\n" + _rows),
            curve_plot,
            mo.md(rf"""
            The curve shows the selected run ({_m["run"]}) of
            [`results/g1_loco.json`](../../real2sim2real/results/g1_loco.json): the mean score of an evaluation
            episode, every {(_m["curve"][1][0]) / 1e6:.1f} million steps. At the start the score is
            {_m["curve"][0][1]} and an episode lasts {_m["length_first"]} steps on average: the walker falls fast.
            At the end the score is {_m["curve"][-1][1]} and an episode lasts {_m["length_last"]} of {_steps:,} steps.
            The two tracking terms alone can add at most {tracking_ceiling(_steps):.0f} in one episode.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Do.** Predict first, then drag to check:

    1. Set $F$ to 1. Can perfect walking still save the step?
    2. Drag the walking error from 0 to 0.5 m/s. How much of the walking term is left?
    3. Find the lean with the smallest tilt cost. Is it 0°?
    """)
    return


@app.cell(hide_code=True)
def _(mo, score_widget):
    _v = score_widget.values
    _fall = -code_constants()["weights"]["termination"] * code_constants()["dt"]
    mo.md(rf"""
    **Observe.** The walking term keeps {100 * tracking_term(_v["ev"], code_constants()["tracking_sigma"]):.0f} %
    of its best value at an error of {_v["ev"]:.2f} m/s. The smallest tilt cost sits at a lean of
    {best_lean_deg():.1f}°, not at 0°: the wanted torso leans a little forward.
    One fall costs {_fall:.0f}, as much as {_fall / perfect_tracking_score():.0f} perfect tracking steps.

    **Gap check.** The widget shows 4 of the {len(code_constants()["weights"])} terms.
    The other terms (feet, joints, smooth targets) also change the score of a step in training.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_score = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_score])
    return (check_score,)


@app.cell(hide_code=True)
def _(check_score, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_score.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. How far ahead the coach looks

    One step score says little on its own. A step that leans far forward can score well now and cause a fall later.
    So PPO judges an action by the return after it (T1), not by one reward.
    The return multiplies a reward $k$ steps ahead by $\gamma^k$. The number $\gamma$ is the **discount**.
    With $\gamma < 1$ a far reward counts less, and the sum of all weights is $1/(1-\gamma)$ steps.
    That sum is the **horizon**: how far ahead the coach looks.
    The coach then compares (T2): the return after this action minus the usual return from here.
    That difference is the **advantage**. A positive advantage means "better than usual".

    **Analogy.** You walk on ice. A slippery patch two steps ahead changes where you put your foot now.
    A slippery patch next week does not.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, horizon_widget, mo):
    _v, _v0 = horizon_widget.values, horizon_widget.committed_values
    _dt = code_constants()["dt"]
    _ks = np.arange(0, 301)
    _rows = [{"t": float(k * _dt), "w": float(_v["gamma"] ** k)} for k in _ks]
    _before = [{"t": float(k * _dt), "w": float(_v0["gamma"] ** k)} for k in _ks]
    look_steps, look_secs = horizon(_v["gamma"], _dt)
    _fall = {"t": float(_v["k"] * _dt), "w": float(_v["gamma"] ** _v["k"])}
    horizon_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 6], label: "time ahead (s)" },
            y: { domain: [0, 1], grid: true, label: "weight of a reward" },
            marks: [
                Plot.areaY(rows, { x: "t", y: "w", fill: "#6f5cbd", fillOpacity: 0.15 }),
                Plot.line(before, { x: "t", y: "w", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "t", y: "w", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.ruleX([h], { stroke: "#6f5cbd", strokeDasharray: "6,3" }),
                Plot.dot([fall], { x: "t", y: "w", fill: "#147a68", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "before": _before, "h": float(min(look_secs, 6.0)), "fall": _fall},
        width=620,
        height=260,
    )
    mo.vstack(
        [
            horizon_plot,
            mo.md("Purple: the weight $\\gamma^k$ of a reward that comes later. Dashed purple line: the horizon. "
                  "Teal dot: the fall in the formula below. Dashed gray: the curve before your last drag."),
        ]
    )
    return look_secs, look_steps


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps, for one action:

    1. Write down the step scores that follow the action.
    2. Multiply the score $k$ steps ahead by $\gamma^k$.
    3. Add them up: that is the return after the action.
    4. Subtract the usual return from the same state: that is the advantage.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    horizon_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{weight} &= \gamma^{k},\quad H = \frac{1}{1 - \gamma}\ \text{steps} \\[4pt]"
                r"\gamma &= \note{g}{\tangle{gamma}},\quad k = \note{k}{\tangle{k}}\ \text{steps}"
                r"\end{aligned}"
            ),
            parameters={
                "gamma": {"value": 0.97, "min_value": 0.5, "max_value": 0.995, "step": 0.005, "digits": 3,
                          "color": MODEL},
                "k": {"value": 50, "min_value": 0, "max_value": 300, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"g": "discount per step", "k": "steps until a fall"},
            theme="light",
        )
    )
    return (horizon_widget,)


@app.cell(hide_code=True)
def _(horizon_widget, look_secs, look_steps, mo):
    _v = horizon_widget.values
    _c = code_constants()
    _pen = -_c["weights"]["termination"] * _c["dt"]
    _cost = fall_cost_now(_v["gamma"], _v["k"], perfect_tracking_score(), _pen)
    mo.vstack(
        [
            horizon_widget,
            mo.md(
                rf"""
                The coach looks {look_steps:.1f} steps ahead, which is {look_secs:.2f} s at $dt = {_c["dt"]}$ s.
                A fall {int(_v["k"])} steps ahead ({_v["k"] * _c["dt"]:.2f} s) counts with weight
                {_v["gamma"] ** _v["k"]:.3f}. Toy: the walker earns {perfect_tracking_score():.3f} on every step.
                Then that fall makes the future worth {_cost:.3f} less now: the penalty {_pen:.0f} plus every lost step.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    _steps, _secs = horizon(_c["gamma"], _c["dt"])
    mo.md(rf"""
    Our code takes $\gamma = {_c["gamma"]}$ from the Playground G1 settings
    ([`locomotion_params.py`](https://github.com/google-deepmind/mujoco_playground/blob/ed49b250021e827ef1bb296e66df6b1e80b2794f/rss2025/mujoco_playground/config/locomotion_params.py),
    line 40), through `ppo_config` in
    [`robots/g1_loco/train.py`](../../real2sim2real/robots/g1_loco/train.py) (lines 41 to 48).
    One policy step lasts $dt = {_c["dt"]}$ s ([`layout.py`](../../real2sim2real/robots/g1_loco/layout.py), line 35).
    So the coach looks {_steps:.1f} steps ahead: {_secs:.2f} s.
    Brax estimates the advantage with GAE, $\lambda = {_c["gae_lambda"]}$, and rescales it in each batch
    ([`ppo/train.py`](https://github.com/google/brax/blob/v0.14.2/brax/training/agents/ppo/train.py), lines 208 and 210).
    A second network, the **critic**, learns the usual return $V$ of each state.
    In the selected run the last evaluation episodes lasted {_m["length_last"]} steps on average.
    That is {_m["length_last"] * _c["dt"]:.1f} s of walking, from a coach who looks only {_secs:.2f} s ahead.

    **Do.** Predict first, then drag to check:

    1. Set $\gamma$ to 0.99. How far ahead does the coach look now?
    2. Put the fall {round(1 / _c["dt"])} steps ahead (1 s). How much does it count at $\gamma = {_c["gamma"]}$?
    3. Set $k$ to the horizon. What weight is left there?
    """)
    return


@app.cell(hide_code=True)
def _(horizon_widget, look_steps, mo):
    _g = horizon_widget.values["gamma"]
    mo.md(rf"""
    **Observe.** At the horizon, {look_steps:.1f} steps ahead, the weight is
    $\gamma^H = {_g ** look_steps:.3f}$, close to $1/e = {math.exp(-1):.3f}$ for $\gamma$ near 1.
    A larger $\gamma$ stretches the curve: the coach cares about later falls, but its view gets noisier.

    **Gap check.** The toy pretends that every step earns the full tracking score.
    In training the critic only estimates the usual return, and its estimate carries errors.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_horizon = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_horizon])
    return (check_horizon,)


@app.cell(hide_code=True)
def _(check_horizon, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_horizon.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Small steps: the clipped update

    The advantage says which actions to make more likely. Why not change the policy a lot at once?
    A walker that changes too much visits states that the collected steps never showed.
    Its advantages belong to the old walker, so they no longer hold. PPO keeps each change small.
    The new word is the **ratio** $\rho$: how many times more likely the new policy makes the same action.
    T3 gives the objective $L = \min(\rho A,\ \operatorname{clip}(\rho, 1-\varepsilon, 1+\varepsilon)A)$.
    Inside the band the objective rises with the advantage. Past the edge that the advantage pushes towards, it goes flat.
    A flat objective gives no push.

    **Analogy.** The coach says: "lean a bit more forward next time." You lean a bit more.
    The coach does not want a big jump, because one big jump can end in a fall.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, clip_widget, mo):
    _v = clip_widget.values
    _rhos = np.linspace(0.2, 1.8, 321)
    _rows = [{"rho": float(r), "L": clipped_objective(float(r), _v["adv"], _v["eps"]), "id": "clipped"} for r in _rhos]
    _rows += [{"rho": float(r), "L": float(r * _v["adv"]), "id": "no clip"} for r in _rhos]
    clip_value = clipped_objective(_v["rho"], _v["adv"], _v["eps"])
    clip_push = clipped_slope(_v["rho"], _v["adv"], _v["eps"])
    clip_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0.2, 1.8], label: "ratio ρ (new over old probability)" },
            y: { grid: true, label: "objective L" },
            color: { legend: true, domain: ["clipped", "no clip"], range: ["#a23b78", "#888888"] },
            marks: [
                Plot.ruleX([lo, hi], { stroke: "#6f5cbd", strokeDasharray: "4,4" }),
                Plot.ruleY([0]),
                Plot.line(rows, { x: "rho", y: "L", stroke: "id", z: "id", strokeWidth: 2,
                                  strokeDasharray: d => d.id === "no clip" ? "3,3" : null }),
                Plot.dot([now], { x: "rho", y: "L", fill: "#222222", r: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "lo": 1.0 - _v["eps"], "hi": 1.0 + _v["eps"],
                   "now": {"rho": _v["rho"], "L": clip_value}},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            clip_plot,
            mo.md("Purple: the clipped objective. Dashed gray: $\\rho A$ without the clip. "
                  "Dashed lines: the band edges $1 \\pm \\varepsilon$. Black dot: your ratio."),
        ]
    )
    return clip_push, clip_value


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    mo.md(rf"""
    The rule in steps, for one round:

    1. Let the old policy act; note how likely each action was.
    2. Compute the advantage of each action (section 2).
    3. For the new policy, compute the ratio $\rho$ of each action.
    4. Average $L$ over all actions; nudge the network to make that average larger.
    5. Repeat step 4 for {_c["updates"]} passes of {_c["minibatches"]} small batches, then collect new steps.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    clip_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"L &= \min\big(\rho A,\ \operatorname{clip}(\rho,\,1-\varepsilon,\,1+\varepsilon)\,A\big) \\[4pt]"
                r"\rho &= \note{r}{\tangle{rho}},\quad A = \note{a}{\tangle{adv}},"
                r"\quad \varepsilon = \note{e}{\tangle{eps}}"
                r"\end{aligned}"
            ),
            parameters={
                "rho": {"value": 1.1, "min_value": 0.3, "max_value": 1.7, "step": 0.01, "digits": 2, "color": WEIGHT},
                "adv": {"value": 1.0, "min_value": -2.0, "max_value": 2.0, "step": 0.1, "digits": 1, "color": DATA},
                "eps": {"value": 0.2, "min_value": 0.05, "max_value": 0.5, "step": 0.01, "digits": 2, "color": MODEL},
            },
            notes={"r": "new over old probability", "a": "better than usual?", "e": "half width of the band"},
            theme="light",
        )
    )
    return (clip_widget,)


@app.cell(hide_code=True)
def _(clip_push, clip_value, clip_widget, mo):
    _v = clip_widget.values
    _state = "flat: no push" if clip_push == 0.0 else "rising: the update pushes" if clip_push > 0 else \
        "falling: the update pushes the ratio down"
    mo.vstack(
        [
            clip_widget,
            mo.md(
                rf"""
                $L = {clip_value:.3f}$. Its slope in $\rho$ is ${clip_push:.2f}$: {_state}.
                The band runs from ${1 - _v["eps"]:.2f}$ to ${1 + _v["eps"]:.2f}$.
                """
            ),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    _per_round, _per_eval, _rounds, _total = ppo_rounds(_m["num_timesteps"], _m["num_envs"], _c["unroll"],
                                                        _c["minibatches"], _c["num_evals"])
    mo.md(rf"""
    Our code takes the PPO settings of the Playground G1 task
    ([`locomotion_params.py`](https://github.com/google-deepmind/mujoco_playground/blob/ed49b250021e827ef1bb296e66df6b1e80b2794f/rss2025/mujoco_playground/config/locomotion_params.py),
    lines 37 to 41, 99 and 101). The settings: $\varepsilon = {_c["clip_eps"]}$, learning rate {_c["learning_rate"]:g},
    {_c["updates"]} passes of {_c["minibatches"]} minibatches, {_c["unroll"]} steps per world in a round.
    An **entropy** bonus of {_c["entropy_cost"]} keeps some randomness in the actions, so the walker keeps trying.
    `ppo_config` in [`robots/g1_loco/train.py`](../../real2sim2real/robots/g1_loco/train.py) (lines 41 to 48)
    keeps them. Brax computes $L$ in
    [`losses.py`](https://github.com/google/brax/blob/v0.14.2/brax/training/agents/ppo/losses.py), lines 240 to 245.
    The selected run used {_m["num_envs"]:,} worlds ([`results/g1_loco.json`](../../real2sim2real/results/g1_loco.json)).
    One round collects {_m["num_envs"]:,} × {_c["unroll"]} = {_per_round:,} steps and then makes
    {_c["updates"] * _c["minibatches"]} small updates. After {_rounds:,} rounds the walker had taken {_total:,} steps.

    **Do.** Predict first, then drag to check:

    1. Keep $A$ positive and drag $\rho$ above $1 + \varepsilon$. Does $L$ still rise?
    2. Make $A$ negative and drag $\rho$ below $1 - \varepsilon$. Is there still a push?
    3. Set $\varepsilon$ to 0.05. How wide is the band of free change now?
    """)
    return


@app.cell(hide_code=True)
def _(clip_push, clip_widget, mo):
    _v = clip_widget.values
    _side = "above" if _v["adv"] >= 0 else "below"
    _edge = 1 + _v["eps"] if _v["adv"] >= 0 else 1 - _v["eps"]
    mo.md(rf"""
    **Observe.** With $A = {_v["adv"]:.1f}$ the push stops {_side} $\rho = {_edge:.2f}$. Now the slope is
    ${clip_push:.2f}$. On the other side of the band the slope stays $A$: the clip never pushes back,
    it only stops pushing.

    **Gap check.** The clip limits the push from each single action, not the total change of the network.
    The small learning rate and the few passes over the data also keep each round small.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_clip = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_clip])
    return (check_clip,)


@app.cell(hide_code=True)
def _(check_clip, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_clip.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    _per_round, _per_eval, _rounds, _total = ppo_rounds(_m["num_timesteps"], _m["num_envs"], _c["unroll"],
                                                        _c["minibatches"], _c["num_evals"])
    mo.accordion(
        {
            "Derivation: the return of a constant reward": mo.md(r"""
            Why a closed form? It shows at once how much a long future is worth.
            Take the same reward $r$ on each of $T$ steps (T1): $G = r(1 + \gamma + \dots + \gamma^{T-1})$.
            Multiply by $\gamma$ and subtract: $G - \gamma G = r(1 - \gamma^T)$.
            So $G = r\,\dfrac{1-\gamma^T}{1-\gamma}$, and for a long episode $G \to r/(1-\gamma)$.
            That is why $1/(1-\gamma)$ counts the steps the coach looks ahead.
            The test `test_discounted_constant_sum_closed_form` checks it against a plain loop.
            """),
            "Derivation: what a fall costs now": mo.md(r"""
            Why compare two futures? The advantage (T2) is a difference of two returns.
            Without a fall the walker earns $r$ on every step: $r/(1-\gamma)$ in all.
            With a fall at step $k$ it earns $r$ before $k$, gets $-p$ at $k$, and nothing after.
            The first $k$ steps are the same in both futures, so they cancel.
            What is left is $\gamma^k\,(p + r/(1-\gamma))$.
            The test `test_fall_cost_matches_two_streams` checks it with two streams of 20,000 steps.
            """),
            "Derivation: where the clipped objective goes flat": mo.md(r"""
            Why look at two cases? The sign of $A$ decides which branch of the minimum is smaller (T3).
            For $A > 0$ and $\rho > 1+\varepsilon$: the clipped branch is $(1+\varepsilon)A < \rho A$, a constant.
            The slope is 0. Below $1+\varepsilon$ the plain branch $\rho A$ wins, slope $A$.
            For $A < 0$ the picture turns around: flat below $1-\varepsilon$, slope $A$ above it.
            The test `test_clip_is_flat_on_the_side_the_advantage_pushes` checks it with finite differences.
            """),
            "Derivation: how many rounds the walker trained": mo.md(rf"""
            Why count rounds? The results file lists steps, and each round adds a fixed number of them.
            One round: {_m["num_envs"]:,} worlds × {_c["unroll"]} steps = {_per_round:,} steps.
            Brax spreads the {_m["num_timesteps"]:,} asked steps over {_c["num_evals"] - 1} evaluation gaps:
            $\lceil {_m["num_timesteps"]:,} / ({_c["num_evals"] - 1} \cdot {_per_round:,}) \rceil = {_per_eval}$
            rounds per gap. So {_rounds:,} rounds took {_total:,} steps, the last step of the measured curve.
            The test `test_round_count_matches_the_measured_curve` checks every step of the curve.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _steps, _secs = horizon(0.5, code_constants()["dt"])
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A friend trains the walker with $\gamma = 0.5$ instead of 0.97.
            What goes wrong? Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                rf"""The coach looks only $1/(1 - 0.5) = {_steps:.0f}$ steps ahead: {_secs:.2f} s.
                A fall 10 steps ahead ({10 * code_constants()["dt"]:.1f} s) counts with weight {0.5 ** 10:.3f}.
                The return almost ignores that fall. It scores each step, not staying up."""
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the first derivation.
            Then open [Generalized advantage estimation](../rl/07_gae.py) for the advantage itself.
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
