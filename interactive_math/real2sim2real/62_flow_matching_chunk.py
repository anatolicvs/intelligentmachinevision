# SPDX-License-Identifier: Apache-2.0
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
def openpi_flow():
    """Flow matching in openpi at commit 215abfb (src/openpi/models/pi0.py) and in our configs.

    pi0.py line 197: t = Beta(1.5, 1) * 0.999 + 0.001. Line 196: noise from N(0, 1). Line 222: 10 sampling steps
    by default; line 228: dt = -1 / steps. pi0_config.py line 25: 32 numbers in each action.
    training/config.py line 514: the training loop writes its metrics every 100 steps (log_interval).
    real2sim2real/policy/openpi_r2s.py line 97: a chunk of 10 actions; line 76: the TidyBot uses 11 numbers.
    """
    return {"alpha": 1.5, "beta": 1.0, "scale": 0.999, "shift": 0.001, "steps": 10, "horizon": 10,
            "action_dim": 32, "robot_dims": 11, "log_interval": 100}


@app.function
def measured():
    """The pi0.5 LoRA training of the TidyBot in the Slurm job 26307420 log (four seeds), printed by openpi scripts/train.py.

    batch_actions: the shape of the action batch ("Initialized data loader"). loss: the value `loss=` of the lines
    "Step N: ..." for N = 5100, 5200, ..., 9900 (the log of this job starts at step 5100). Each value is the mean
    of the training loss over the 100 steps before N (train.py, log_interval 100).
    """
    return {
        "batch_actions": (32, 10, 32),
        "steps": list(range(5100, 10_000, 100)),
        "loss": {
            0: [0.0031, 0.0027, 0.0028, 0.0037, 0.0024, 0.0029, 0.0026, 0.0024, 0.0021, 0.0024, 0.0026, 0.0023, 0.0022,
                0.0024, 0.0028, 0.0026, 0.0021, 0.0026, 0.0023, 0.0026, 0.0025, 0.0021, 0.0019, 0.0021, 0.0023, 0.0018,
                0.0020, 0.0025, 0.0017, 0.0021, 0.0020, 0.0020, 0.0018, 0.0021, 0.0022, 0.0017, 0.0019, 0.0018, 0.0023,
                0.0016, 0.0017, 0.0022, 0.0021, 0.0018, 0.0019, 0.0017, 0.0017, 0.0018, 0.0016],
            1: [0.0032, 0.0028, 0.0028, 0.0030, 0.0024, 0.0027, 0.0031, 0.0023, 0.0027, 0.0023, 0.0026, 0.0023, 0.0033,
                0.0026, 0.0024, 0.0021, 0.0022, 0.0023, 0.0022, 0.0024, 0.0020, 0.0020, 0.0020, 0.0021, 0.0018, 0.0022,
                0.0020, 0.0023, 0.0018, 0.0028, 0.0019, 0.0021, 0.0018, 0.0023, 0.0022, 0.0018, 0.0022, 0.0016, 0.0020,
                0.0016, 0.0021, 0.0017, 0.0017, 0.0017, 0.0023, 0.0017, 0.0014, 0.0016, 0.0017],
            2: [0.0030, 0.0026, 0.0025, 0.0024, 0.0026, 0.0039, 0.0028, 0.0027, 0.0024, 0.0037, 0.0023, 0.0028, 0.0027,
                0.0024, 0.0023, 0.0028, 0.0025, 0.0020, 0.0020, 0.0020, 0.0020, 0.0019, 0.0021, 0.0024, 0.0020, 0.0021,
                0.0018, 0.0020, 0.0020, 0.0025, 0.0025, 0.0015, 0.0020, 0.0020, 0.0020, 0.0017, 0.0020, 0.0019, 0.0017,
                0.0019, 0.0018, 0.0016, 0.0015, 0.0019, 0.0015, 0.0018, 0.0016, 0.0016, 0.0015],
            3: [0.0032, 0.0026, 0.0029, 0.0028, 0.0026, 0.0028, 0.0024, 0.0027, 0.0023, 0.0025, 0.0022, 0.0027, 0.0024,
                0.0024, 0.0023, 0.0022, 0.0024, 0.0023, 0.0028, 0.0022, 0.0023, 0.0022, 0.0020, 0.0022, 0.0022, 0.0022,
                0.0021, 0.0020, 0.0020, 0.0020, 0.0018, 0.0017, 0.0016, 0.0020, 0.0020, 0.0017, 0.0020, 0.0015, 0.0019,
                0.0016, 0.0028, 0.0017, 0.0014, 0.0021, 0.0019, 0.0015, 0.0019, 0.0019, 0.0018],
        },
    }


@app.function
def last_losses():
    """The loss of each seed at the last logged step (9,900), with its smallest and largest value."""
    m = measured()
    last = {seed: series[-1] for seed, series in m["loss"].items()}
    return {"step": m["steps"][-1], "by_seed": last, "low": min(last.values()), "high": max(last.values())}


@app.function
def smoothstep(u):
    """3u^2 - 2u^3: from 0 to 1 with zero slope at both ends."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


@app.function
def toy_chunk(height, horizon=10):
    """A toy action chunk: the hand height over the steps of one chunk, a smooth lift to `height`."""
    return height * smoothstep(np.arange(horizon) / (horizon - 1))


@app.function
def noise_chunk(seed, horizon=10):
    """One seeded noise chunk, one N(0, 1) number for each action number (pi0.py line 196)."""
    return np.random.default_rng(int(seed)).normal(size=horizon)


@app.function
def blend(noise, chunk, t):
    """The training input of openpi: x_t = t * noise + (1 - t) * chunk (pi0.py line 199). t = 1 is noise, t = 0 the chunk."""
    return t * np.asarray(noise) + (1.0 - t) * np.asarray(chunk)


@app.function
def euler(x1, velocity, steps):
    """Integrate dx/dt = velocity(x, t) from t = 1 to t = 0 with `steps` Euler steps of dt = -1/steps,
    the loop of sample_actions (pi0.py lines 228 to 278). Returns the list of points, first the start."""
    x, t, dt = np.asarray(x1, dtype=float), 1.0, -1.0 / steps
    path = [x]
    for _ in range(steps):
        x = x + dt * velocity(x, t)
        t = t + dt
        path.append(x)
    return path


@app.function
def mean_chunk(x, t, gap):
    """Mean of the chunk a given x_t = x, for two chunks -gap and +gap of equal chance and noise from N(0, 1).

    Bayes rule: P(a | x) is proportional to exp(-(x - (1 - t) a)^2 / (2 t^2)). The two weights give gap * tanh(...)."""
    return gap * np.tanh((1.0 - t) * gap * np.asarray(x, dtype=float) / (t * t))


@app.function
def best_velocity(x, t, gap):
    """The best arrow under squared error: the mean of u = noise - a over the pairs that pass x at time t.

    With x = t noise + (1 - t) a, the target is u = (x - a) / t, so its mean is (x - E[a | x]) / t."""
    return (np.asarray(x, dtype=float) - mean_chunk(x, t, gap)) / t


@app.function
def sample_two_chunks(steps, gap, n=2000, seed=0):
    """Draw n samples with the best arrow and `steps` Euler steps. Returns the path array (steps + 1, n)."""
    start = np.random.default_rng(seed).normal(size=n)
    return np.array(euler(start, lambda x, t: best_velocity(x, t, gap), steps))


@app.function
def end_summary(ends, gap):
    """Share of end points closer to the middle than gap / 2, and mean distance to the nearer chunk."""
    ends = np.asarray(ends)
    return {"middle": float(np.mean(np.abs(ends) < gap / 2.0)),
            "miss": float(np.mean(np.minimum(np.abs(ends - gap), np.abs(ends + gap))))}


@app.function
def share_above(alpha, threshold=0.5):
    """P(t > threshold) for t = 0.001 + 0.999 b, b ~ Beta(alpha, 1): 1 - ((threshold - 0.001) / 0.999)^alpha."""
    f = openpi_flow()
    return 1.0 - ((threshold - f["shift"]) / f["scale"]) ** alpha


@app.function
def mean_time(alpha):
    """The mean of t = 0.001 + 0.999 b with b ~ Beta(alpha, 1): 0.001 + 0.999 alpha / (alpha + 1)."""
    f = openpi_flow()
    return f["shift"] + f["scale"] * alpha / (alpha + 1.0)


@app.function
def draw_times(alpha, n=4000, seed=3):
    """n seeded training times, drawn the way pi0.py line 197 does it."""
    f = openpi_flow()
    return np.random.default_rng(seed).beta(alpha, f["beta"], size=n) * f["scale"] + f["shift"]


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("In openpi, which time is pure noise and which is the action chunk?",
         "t = 1 is pure noise, t = 0 is the chunk. The blend is $x_{t}$ = t noise + (1 - t) chunk."),
        ("What arrow does the network learn to output for the blend $x_{t}$?",
         "u = noise - chunk. It is the same at every t of one straight path."),
        ("Two chunks are possible for one picture. What does the best arrow do?",
         "It averages the arrows of all pairs that pass through x at time t: (x - E[a | x]) / t."),
        ("Why does one Euler step from pure noise give a bad chunk when two chunks are possible?",
         "One step lands on the mean chunk, here between the two good chunks. More steps let each sample pick one."),
        ("How does openpi draw the training time t?",
         "t = 0.001 + 0.999 b with b from Beta(1.5, 1). The density grows like the square root of t: noisy times come more often."),
        ("What does the flow loss of 0.0015 to 0.0018 of our runs say?",
         "It is the mean squared arrow error on the training data, in normalized units. It says nothing about task success."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "A blend lies on the segment",
         "For every t from 0 to 1, the point t e + (1 - t) a lies on the straight segment from a to e, "
         "at the fraction t of the way."),
        ("T2", "Squared error picks the mean",
         "Of all single numbers c, the mean of a list has the smallest mean squared distance to the list."),
        ("T3", "Euler: add step times velocity",
         "An Euler step moves a point x with velocity v over the time step dt to x + dt v."),
        ("T4", "Beta of alpha and 1",
         "A number b drawn from Beta(alpha, 1) has P(b at most x) = x to the power alpha, for every x from 0 to 1."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("P", "Straight path, constant arrow", ["T1"]),
        ("F", "The best arrow is an average", ["T2", "P"]),
        ("E", "Ten Euler steps draw a chunk", ["T3", "F"]),
        ("W", "Training times lean to noise", ["T4"]),
        ("G", "How pi0.5 learns and draws", ["E", "W"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    f = openpi_flow()
    ten = end_summary(sample_two_chunks(f["steps"], 1.0)[-1], 1.0)["middle"]
    return [
        ("footing", "A constant guess c is scored by its mean squared error to the numbers 1, 2 and 6. Which c scores best?",
         "3", ["2", "3.5", "6"],
         "The mean (1 + 2 + 6) / 3 = 3 has the smallest mean squared error (T2). The middle number 2 is the median; "
         "it wins for the mean absolute error. "
         "If this was new, read [diffusion and flow](../learning/03_diffusion_flow.py), section 3."),
        ("footing", "A point at x = 2 has the velocity v = -4. Where does one Euler step of dt = 0.25 put it?",
         "1", ["3", "-2", "0"],
         "x + dt v = 2 + 0.25 x (-4) = 1 (T3). The answer 3 adds the step instead of the product. "
         "If this was new, read [diffusion and flow](../learning/03_diffusion_flow.py), section 3."),
        (1, "At t = 0.25, where does the blend $x_{t}$ lie?",
         "A quarter of the way from the chunk to the noise",
         ["Three quarters of the way from the chunk to the noise", "Halfway between the chunk and the noise"],
         "$x_{t}$ = 0.25 noise + 0.75 chunk: a quarter of the way from the chunk (T1). "
         "The answer three quarters uses the time convention of the pi0 paper, where t = 1 is the chunk."),
        (1, "Along one straight path, how does the arrow u change from t = 1 to t = 0?",
         "It stays the same", ["It grows as t falls", "It shrinks to zero at t = 0"],
         "u = noise - chunk holds no t. A straight path at an even pace has one velocity."),
        (2, "Two chunks, -d and +d, are equally likely. Where does one Euler step from pure noise land?",
         "At 0, between the two chunks", ["At the nearer of the two chunks", "At one of the two chunks, by chance"],
         "At t = 1 the blend is pure noise, so it says nothing about the chunk. The best arrow then points to the "
         "mean chunk, 0, and one step lands there (T2, T3)."),
        (2, "You raise the number of steps from 1 to 10 at d = 1. What happens to the share of ends near the middle?",
         "It falls close to zero", ["It stays the same", "It rises"],
         f"With 1 step all ends sit at 0. With 10 steps the share near the middle is {100 * ten:.1f} %: "
         "each sample picks a chunk on its way."),
        (3, "You set alpha = 1. How are the training times spread?",
         "Evenly from 0.001 to 1", ["Mostly near 1, the noise end", "Mostly near 0.001, the chunk end"],
         "Beta(1, 1) is the even spread (T4). Only alpha above 1 tilts the draws to the noise end."),
        (3, "One of our runs ends with a flow loss of 0.0016. What does this number tell you?",
         "The mean squared arrow error on training data",
         ["The share of episodes in which the robot failed", "The distance of the tin from its goal in metres"],
         "The loss is the mean of (v - u) squared over the numbers of a chunk and a batch. "
         "Only a rollout can tell whether the robot succeeds."),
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
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 110 970 338" width="100%" style="max-width:970px;height:auto" role="img" aria-labelledby="r2s62-flow-title r2s62-flow-desc">
<title id="r2s62-flow-title">Drawing an action chunk from noise</title>
<desc id="r2s62-flow-desc">Sampling starts from random noise. The action expert gives a velocity, an Euler step follows it, and after 10 steps the noise has become an action chunk.</desc>
<defs><marker id="r2s62-flow-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect y="110" width="100%" height="100%" fill="#ffffff"/>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s62-flow-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s62-flow-head)"/>
<line x1="665.0" y1="210.0" x2="791.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s62-flow-head)"/>
<path d="M605 350.0 V398.0 Q605 408.0 595 408.0 H375 Q365 408.0 365 398.0 V350.0" fill="none" stroke="#1b1b1b" stroke-width="3" stroke-dasharray="10 7" marker-end="url(#r2s62-flow-head)"/>
<rect x="430.2" y="392.0" width="109.6" height="32" fill="#ffffff"/>
<text x="485.0" y="414.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-style="italic" fill="#1b1b1b" text-anchor="middle">10 times</text>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><rect x="14" y="14" width="72" height="72" rx="12"/><circle cx="32" cy="32" r="6" fill="#fff" stroke="none"/><circle cx="68" cy="32" r="6" fill="#fff" stroke="none"/><circle cx="50" cy="50" r="6" fill="#fff" stroke="none"/><circle cx="32" cy="68" r="6" fill="#fff" stroke="none"/><circle cx="68" cy="68" r="6" fill="#fff" stroke="none"/></g></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Noise</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">random chunk</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g stroke="#fff" stroke-width="3" stroke-linecap="round"><line x1="16" y1="26" x2="50" y2="16"/><line x1="16" y1="26" x2="50" y2="38"/><line x1="16" y1="26" x2="50" y2="62"/><line x1="16" y1="26" x2="50" y2="84"/><line x1="16" y1="50" x2="50" y2="16"/><line x1="16" y1="50" x2="50" y2="38"/><line x1="16" y1="50" x2="50" y2="62"/><line x1="16" y1="50" x2="50" y2="84"/><line x1="16" y1="74" x2="50" y2="16"/><line x1="16" y1="74" x2="50" y2="38"/><line x1="16" y1="74" x2="50" y2="62"/><line x1="16" y1="74" x2="50" y2="84"/><line x1="50" y1="16" x2="84" y2="36"/><line x1="50" y1="16" x2="84" y2="64"/><line x1="50" y1="38" x2="84" y2="36"/><line x1="50" y1="38" x2="84" y2="64"/><line x1="50" y1="62" x2="84" y2="36"/><line x1="50" y1="62" x2="84" y2="64"/><line x1="50" y1="84" x2="84" y2="36"/><line x1="50" y1="84" x2="84" y2="64"/></g><g fill="#fff"><circle cx="16" cy="26" r="8"/><circle cx="16" cy="50" r="8"/><circle cx="16" cy="74" r="8"/><circle cx="50" cy="16" r="8"/><circle cx="50" cy="38" r="8"/><circle cx="50" cy="62" r="8"/><circle cx="50" cy="84" r="8"/><circle cx="84" cy="36" r="8"/><circle cx="84" cy="64" r="8"/></g></g>
<g transform="translate(401.0 230.0) scale(1.0909)"><rect x="0" y="0" width="44" height="44" rx="7" fill="#2b2b2b" stroke="#fff" stroke-width="2"/><rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/><path d="M14 4 V10 M14 34 V40 M4 14 H10 M34 14 H40 M22 4 V10 M22 34 V40 M4 22 H10 M34 22 H40 M30 4 V10 M30 34 V40 M4 30 H10 M34 30 H40" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/><text x="22" y="25.5" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="8.5" font-weight="700" fill="#fff" text-anchor="middle">GPU</text></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Velocity</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">from the expert</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-linecap="round"><path d="M12 88 C30 88 32 60 50 58 S70 30 90 28" stroke-width="3" opacity=".7"/><path d="M12 80 C28 80 28 52 46 50 S66 22 88 20" stroke-width="5" stroke-dasharray="9 7"/><circle cx="12" cy="80" r="7" fill="#fff"/><circle cx="46" cy="50" r="7" fill="#fff"/><circle cx="88" cy="20" r="7" fill="#fff"/></g></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Euler step</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">x plus dt times v</text>
<rect x="795.0" y="160.0" width="100" height="100" fill="#5ba829"/>
<g transform="translate(811.0 176.0) scale(0.6800)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M14 90 H62 M24 90 V80 H52 V90"/><path d="M38 80 V66 L26 38 L66 20"/><circle cx="38" cy="66" r="6" fill="#fff"/><circle cx="26" cy="38" r="6" fill="#fff"/><path d="M66 20 L76 16 M84 6 L74 10 L80 26 L90 22"/></g></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Action chunk</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">10 by 11 numbers</text>
</svg>
"""
# flow figure: end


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
    assert flows.svg("62_flow_matching_chunk") == flow_svg()


@app.function
def test_one_chunk_gives_a_straight_path_that_euler_follows_exactly():
    # One possible chunk: the arrow (x - a) / t equals noise - a at every point of the path, and the Euler steps
    # of sample_actions land on the chunk for every step count. The blend is on the segment at the fraction t.
    a, e = toy_chunk(0.8), noise_chunk(4)
    for t in (0.1, 0.5, 0.9):
        x = blend(e, a, t)
        assert np.allclose((x - a) / t, e - a, atol=1e-12)
        assert np.allclose(np.linalg.norm(x - a), t * np.linalg.norm(e - a), atol=1e-12)
    for steps in (1, 3, 10):
        assert np.allclose(euler(e, lambda x, t: (x - a) / t, steps)[-1], a, atol=1e-12)
    assert np.allclose(smoothstep([0.0, 0.5, 1.0]), [0.0, 0.5, 1.0])


@app.function
def test_best_velocity_matches_a_monte_carlo_average():
    # What a network trained with squared error converges to: the mean of u = e - a among pairs with nearly the same
    # x_t. 1,000,000 seeded pairs at t = 0.5 and t = 0.8, bins of width 0.05. Within a bin u = (x - a) / t takes the
    # two values (x -+ d) / t, so its standard deviation is at most d / t = 2. Each checked bin holds at least 2,500
    # pairs, so the standard error is at most 0.04. Across a bin the field changes by at most 0.05 (slope at most 2).
    # The tolerance 0.3 leaves 6 standard errors: all 26 checks pass with probability above 1 - 1e-7.
    rng = np.random.default_rng(7)
    d, n = 1.0, 1_000_000
    a = np.where(rng.random(n) < 0.5, -d, d)
    e = rng.normal(size=n)
    for t in (0.5, 0.8):
        x = t * e + (1 - t) * a
        u = e - a
        for centre in np.arange(-1.5, 1.51, 0.25):
            inside = np.abs(x - centre) < 0.025
            assert inside.sum() >= 2500
            assert abs(u[inside].mean() - float(best_velocity(centre, t, d))) < 0.3
        # The mean chunk from Bayes rule on a fine grid of x, against the closed form with tanh.
        grid = np.linspace(-2, 2, 9)
        w_plus = np.exp(-(grid - (1 - t) * d) ** 2 / (2 * t * t))
        w_minus = np.exp(-(grid + (1 - t) * d) ** 2 / (2 * t * t))
        assert np.allclose(d * (w_plus - w_minus) / (w_plus + w_minus), mean_chunk(grid, t, d), atol=1e-12)


@app.function
def test_one_step_gives_the_mean_and_many_steps_reach_the_chunks():
    # One step from t = 1: the arrow is x - E[a] = x, so every sample lands on 0, the mean chunk.
    one = sample_two_chunks(1, 1.0)[-1]
    assert np.allclose(one, 0.0, atol=1e-12)
    # 2,000 steps: each sample ends on a chunk, on the side of its noise sign (the exact flow keeps the order).
    paths = sample_two_chunks(2000, 1.0, n=400)
    ends, start = paths[-1], paths[0]
    keep = np.abs(start) > 0.05
    assert np.allclose(np.abs(ends[keep]), 1.0, atol=1e-3)
    assert np.all(np.sign(ends[keep]) == np.sign(start[keep]))
    # Ten steps already leave almost no sample in the middle at d = 1, more than one step does.
    assert end_summary(sample_two_chunks(10, 1.0)[-1], 1.0)["middle"] < 0.01
    assert end_summary(sample_two_chunks(3, 1.0)[-1], 1.0)["middle"] > 0.05


@app.function
def test_time_draw_matches_samples():
    # 200,000 draws of the generator of NumPy, mapped as in pi0.py line 197. The share above 0.5 has a standard
    # error of 0.0011; the mean has a standard error below 0.0006. Tolerances of 0.006 and 0.004 are above 5 standard
    # errors, so a false failure has a probability below 1e-6.
    f = openpi_flow()
    t = draw_times(f["alpha"], n=200_000, seed=11)
    assert abs(float(np.mean(t > 0.5)) - share_above(f["alpha"])) < 0.006
    assert abs(float(np.mean(t)) - mean_time(f["alpha"])) < 0.004
    # Textbook values of Beta(1.5, 1): mean 1.5 / 2.5 = 0.6, P(b > 0.5) = 1 - 0.5^1.5.
    assert abs(f["alpha"] / (f["alpha"] + 1) - 0.6) < 1e-12
    assert abs(share_above(f["alpha"], 0.5) - (1 - ((0.5 - 0.001) / 0.999) ** 1.5)) < 1e-12
    assert abs((1 - 0.5 ** 1.5) - 0.6464) < 1e-4
    assert abs(share_above(1.0) - (1 - 0.499 / 0.999)) < 1e-12


@app.function
def test_logged_losses():
    # The derived numbers of the text: the four losses at step 9,900 and their range, from the logged series.
    m, last = measured(), last_losses()
    assert m["steps"][0] == 5100 and m["steps"][-1] == 9900 and len(m["steps"]) == 49
    assert all(len(s) == len(m["steps"]) for s in m["loss"].values())
    assert last["by_seed"] == {0: 0.0016, 1: 0.0017, 2: 0.0015, 3: 0.0018}
    assert (last["low"], last["high"]) == (0.0015, 0.0018)
    assert m["batch_actions"][1:] == (openpi_flow()["horizon"], openpi_flow()["action_dim"])


@app.function
def test_quiz_answers():
    # Footing: the mean of 1, 2, 6 beats every other constant on a grid; the Euler step 2 + 0.25 (-4) = 1.
    grid = np.linspace(0, 7, 7001)
    errors = [np.mean((np.array([1, 2, 6]) - c) ** 2) for c in grid]
    assert abs(grid[int(np.argmin(errors))] - 3.0) < 1e-9
    assert 2.0 + 0.25 * (-4.0) == 1.0
    # Section 1: at t = 0.25 the blend is a quarter of the way from the chunk.
    assert np.allclose(blend(1.0, 0.0, 0.25), 0.25)
    # Section 2: one step gives 0; ten steps leave under 1 % near the middle at d = 1.
    assert np.allclose(sample_two_chunks(1, 1.0)[-1], 0.0)
    assert end_summary(sample_two_chunks(10, 1.0)[-1], 1.0)["middle"] < 0.01
    # Section 3: alpha = 1 gives the even spread: P(t > 0.5) = (1 - 0.499) / 0.999 within 0.001 of 0.5.
    assert abs(share_above(1.0) - 0.5) < 0.001
    assert 0.0016 in last_losses()["by_seed"].values()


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
    # The chunk is data, the noise is uncertainty, the blend is the state, step counts and gaps are model numbers.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _f = openpi_flow()
    mo.vstack(
        [
            mo.md(rf"""
            # Flow matching: an action chunk drawn out of noise

            **Analogy.** A heap of sand lies on the beach. At each step you push every grain a little.
            After {_f["steps"]} pushes the heap has the shape of a castle.
            Flow matching pushes random numbers into an action chunk in the same way.

            The model pi0.5 must answer with {_f["horizon"]} actions at once: a chunk.
            For one picture, several chunks can be right. The hand may grasp from the left or from the right.
            The action expert of pi0.5 draws one chunk. It starts from random numbers and improves them in {_f["steps"]} steps.
            This notebook shows how it learns the pushes, and how it uses them.
            """),
            mo.Html(flow_svg()),
            mo.md(r"""
            Read the picture from left to right: noise goes in, the expert gives a velocity, an Euler step follows it.
            The dashed arrow repeats the last two tiles until the noise has become a chunk.

            | Where this idea lives in the repository | File |
            |---|---|
            | Our chunk length, LoRA and training settings | [`real2sim2real/policy/openpi_r2s.py`](../../real2sim2real/policy/openpi_r2s.py) |
            | The loop that asks the policy for chunks | [`real2sim2real/policy/rollout.py`](../../real2sim2real/policy/rollout.py) |
            | Training loss and sampling loop in openpi | [`pi0.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py) |
            | The paper of pi0: Black et al. (2024), section IV and appendix B | [arXiv 2410.24164](https://arxiv.org/abs/2410.24164) |

            | Notebooks that go deeper | What they add |
            |---|---|
            | [Diffusion and flow](../learning/03_diffusion_flow.py) | noise levels, straight paths, few Euler steps |
            | [pi0 as a flow policy](../vla/01_pi0_flow_policy.py) | the best arrow, the error of N steps, the time draw |
            | [pi0.5 in one picture](61_pi05_picture.py) | where the action expert sits in the model |
            | [LoRA: small extra parts](63_lora_small_parts.py) | which weights our training changes |
            | [The closed loop](64_closed_loop_rollout.py) | how the robot runs the chunks and counts successes |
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
    _f = openpi_flow()
    mo.md(rf"""
    ## 1. The straight path from a chunk to noise

    How can a network learn to turn noise into a chunk? Training needs examples with a question and an answer.
    The code builds them from a demonstration chunk $a$ and a noise chunk $\varepsilon$ of the same size.
    The noise holds one random number for each action number.
    It picks a time $t$ between 0 and 1 and blends: $x_t = t\,\varepsilon + (1 - t)\,a$.
    The blend lies on the straight line from the chunk to the noise (T1). It sits at the fraction $t$ of the way.
    So $t = 1$ is pure noise and $t = 0$ is the chunk.
    Along this segment the blend moves at an even pace. Its velocity is the arrow $u = \varepsilon - a$.
    The network sees the blend and the time, and it must output this arrow.

    **Analogy.** Fog lies over a garden. The amount of fog is $t$. With no fog you see the garden: the chunk.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, path_widget):
    _v = path_widget.values
    _a, _e = toy_chunk(_v["h"]), noise_chunk(_v["seed"])
    _x = blend(_e, _a, _v["t"])
    _rows = []
    for _k in range(len(_a)):
        _rows += [{"k": _k + 1, "y": float(_a[_k]), "line": "chunk a"},
                  {"k": _k + 1, "y": float(_e[_k]), "line": "noise"},
                  {"k": _k + 1, "y": float(_x[_k]), "line": "blend x_t"}]
    _arrows = [{"k": _k + 1, "y1": float(_x[_k]), "y2": float(_a[_k])} for _k in range(len(_a)) if abs(_x[_k] - _a[_k]) > 0.05]
    path_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "action step inside the chunk", ticks: 10 },
            y: { label: "hand height (scaled)", grid: true, domain: [-3, 3] },
            color: { legend: true, domain: ["chunk a", "noise", "blend x_t"], range: ["#147a68", "#b45b1b", "#246bce"] },
            marks: [
                Plot.ruleY([0], { stroke: "#cccccc" }),
                Plot.line(rows, { x: "k", y: "y", stroke: "line", strokeWidth: 2, z: "line" }),
                Plot.dot(rows, { x: "k", y: "y", fill: "line", r: 3 }),
                Plot.arrow(arrows, { x1: "k", y1: "y1", x2: "k", y2: "y2", stroke: "#222222", headLength: 6 }),
            ],
        })
        """,
        variables={"rows": _rows, "arrows": _arrows},
        width=620,
        height=300,
    )
    mo.vstack(
        [
            path_plot,
            mo.md(f"A toy chunk of {len(_a)} actions: the hand height at each step of a smooth lift. Green: the chunk. Orange: "
                  "the noise. Blue: the blend. Each black arrow is the way still left from the blend back to the chunk."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. Draw a noise chunk: one random number for each action number.
    2. Draw a time $t$ between 0 and 1.
    3. Blend: take $t$ parts noise and $1 - t$ parts chunk.
    4. The arrow from the chunk to the noise is $u = \varepsilon - a$, the same for every $t$.
    5. Train the network to output $u$ when it sees the blend.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, STATE, TangleLatex, UNCERTAINTY, mo):
    path_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_t &= \note{nt}{\tangle{t}} \cdot \varepsilon + (1 - \tangle{t}) \cdot a,\quad u = \varepsilon - a \\"
                r"a_k &= \note{nh}{\tangle{h}} \cdot s(k/9),\quad \varepsilon\ \text{seed}\ \note{ns}{\tangle{seed}}"
                r"\end{aligned}"
            ),
            parameters={
                "t": {"value": 0.6, "min_value": 0.0, "max_value": 1.0, "step": 0.05, "digits": 2, "color": STATE},
                "h": {"value": 1.0, "min_value": -2.0, "max_value": 2.0, "step": 0.1, "digits": 1, "color": DATA},
                "seed": {"value": 0, "min_value": 0, "max_value": 50, "step": 1, "digits": 0, "color": UNCERTAINTY},
            },
            notes={"nt": "noise left in the blend", "nh": "lift height of the toy chunk", "ns": "which noise draw"},
            theme="light",
        )
    )
    return (path_widget,)


@app.cell(hide_code=True)
def _(mo, path_widget):
    _v = path_widget.values
    _a, _e = toy_chunk(_v["h"]), noise_chunk(_v["seed"])
    _x = blend(_e, _a, _v["t"])
    gap_now = float(np.sqrt(np.mean((_x - _a) ** 2)))
    arrow_size = float(np.sqrt(np.mean((_e - _a) ** 2)))
    mo.vstack(
        [
            path_widget,
            mo.md(rf"""
            The blend is {100 * _v["t"]:.0f} % noise and {100 * (1 - _v["t"]):.0f} % chunk.
            Its typical distance from the chunk is {gap_now:.3f}: $t$ times the typical size of $u$, {arrow_size:.3f}.
            Here $s(x) = 3x^2 - 2x^3$ makes the toy lift smooth.
            """),
        ],
        gap=0.6,
    )
    return arrow_size, gap_now


@app.cell(hide_code=True)
def _(mo):
    _f, _m = openpi_flow(), measured()
    mo.md(rf"""
    The openpi code does exactly this. `compute_loss` draws the noise and the time, blends, and forms the arrow
    ([`pi0.py`, lines 196 to 200](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L196-L200)).
    The network answers with $v$. The loss is the mean of $(v - u)^2$ over the numbers of each action
    ([`pi0.py`, lines 212 to 214](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L212-L214)).
    Our chunk has {_f["horizon"]} actions ([`openpi_r2s.py`](../../real2sim2real/policy/openpi_r2s.py), line 97).
    Inside the model each action has {_f["action_dim"]} numbers; the TidyBot fills the first {_f["robot_dims"]}.
    The log of Slurm job 26307420 shows the action batch: {_m["batch_actions"][0]} chunks of
    {_m["batch_actions"][1]} by {_m["batch_actions"][2]} numbers.

    **Do.** Predict first, then drag to check:

    1. Set $t$ to 0. Where is the blue line?
    2. Set $t$ to 1. Where is it now?
    3. Change the seed. Do the black arrows still point toward the green line?
    """)
    return


@app.cell(hide_code=True)
def _(arrow_size, gap_now, mo, path_widget):
    _t = path_widget.values["t"]
    _f = openpi_flow()
    mo.md(rf"""
    **Observe.** At $t = {_t:.2f}$ the blend lies {gap_now:.3f} from the chunk, and $t \cdot {arrow_size:.3f} = {_t * arrow_size:.3f}$.
    The arrow $u$ does not change when you drag $t$: the path is straight, and its pace is even.
    Each black arrow is $-t\,u$: the way back to the chunk. Sampling walks it in small steps, from $t = 1$ to $t = 0$.

    **Gap check.** The toy chunk has {_f["horizon"]} numbers and one right answer. The real chunk has {_f["horizon"]} by {_f["action_dim"]} numbers, and the network also sees two pictures.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_path = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_path])
    return (check_path,)


@app.cell(hide_code=True)
def _(check_path, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_path.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _f = openpi_flow()
    mo.md(rf"""
    ## 2. The learned arrow is an average

    Now take a picture with two right chunks: grasp the tin from the left, or from the right.
    Training holds pairs from both. One blend $x$ can lie on a path to either chunk.
    The network sees only $x$ and $t$, not which chunk made the blend. What arrow should it give?
    Squared error picks the mean (T2). So the best arrow is the mean of $u$ over all pairs that pass through $x$ at time $t$.
    With $u = (x - a)/t$, this mean is $v^*(x, t) = (x - \bar a)/t$.
    Here $\bar a$ is the mean chunk among the pairs that pass through $x$.
    Sampling then follows this arrow with Euler steps (T3), from $t = 1$ to $t = 0$.

    In our toy, the chunk is one number: how far the hand ends up to the side.
    The two chunks are $-d$ and $+d$, equally likely. Bayes rule gives $\bar a = d \tanh\big((1 - t)\,d\,x / t^2\big)$.

    **Analogy.** A crowd walks out of a fog toward two doors. Far in the fog, nobody knows which door is nearer.
    Each person walks toward the middle. As the fog clears, each person turns to one door.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, two_widget):
    _v = two_widget.values
    _steps, _d = int(_v["N"]), float(_v["d"])
    _paths = sample_two_chunks(_steps, _d)
    _times = 1.0 - np.arange(_steps + 1) / _steps
    _lines = [{"t": float(_times[_k]), "x": float(_paths[_k, _i]), "id": _i}
              for _i in range(40) for _k in range(_steps + 1)]
    fan_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "time t (1 is noise, 0 is the chunk)", reverse: true, domain: [0, 1] },
            y: { label: "side position x", domain: [-3.5, 3.5], grid: true },
            marks: [
                Plot.ruleY([-d, d], { stroke: "#147a68", strokeWidth: 2, strokeDasharray: "5,4" }),
                Plot.line(lines, { x: "t", y: "x", z: "id", stroke: "#246bce", strokeOpacity: 0.55 }),
            ],
        })
        """,
        variables={"lines": _lines, "d": _d},
        width=330,
        height=300,
    )
    _counts, _edges = np.histogram(_paths[-1], bins=71, range=(-3.55, 3.55))  # bin centres on multiples of 0.1
    _ends = [{"lo": float(_edges[_k]), "hi": float(_edges[_k + 1]), "n": int(_counts[_k])} for _k in range(71)]
    hist_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "end position x", domain: [-3.5, 3.5] },
            y: { label: "samples", grid: true },
            marks: [
                Plot.ruleX([-d, d], { stroke: "#147a68", strokeWidth: 2, strokeDasharray: "5,4" }),
                Plot.rect(ends, { x1: "lo", x2: "hi", y1: 0, y2: "n", fill: "#246bce" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"ends": _ends, "d": _d},
        width=300,
        height=300,
    )
    mo.vstack(
        [
            mo.hstack([fan_plot, hist_plot], justify="start", gap=1),
            mo.md(f"Left: the paths of {len({_r['id'] for _r in _lines})} samples from noise ($t = 1$) to the end ($t = 0$). "
                  f"Right: where {_paths.shape[1]:,} samples end. Green dashed lines: the two right chunks."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. Start each sample at a noise number, at $t = 1$.
    2. Ask for the best arrow at the sample and its time.
    3. Take one Euler step against the arrow: $x \leftarrow x - v^*/N$, and lower $t$ by $1/N$.
    4. Repeat until $t = 0$. The sample is now a chunk.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    _f = openpi_flow()
    two_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\bar a &= \note{nd}{\tangle{d}} \cdot \tanh\big((1 - t)\, \tangle{d}\, x / t^2\big) \\"
                r"v^*(x, t) &= \big(x - \bar a\big) / t \\"
                r"x &\leftarrow x - v^* / \note{nn}{\tangle{N}}"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": 1.0, "min_value": 0.2, "max_value": 3.0, "step": 0.1, "digits": 1, "color": DATA},
                "N": {"value": _f["steps"], "min_value": 1, "max_value": 40, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"nd": "where the right chunk lies", "nn": "Euler steps from noise to chunk"},
            theme="light",
        )
    )
    return (two_widget,)


@app.cell(hide_code=True)
def _(mo, two_widget):
    _v = two_widget.values
    two_ends = end_summary(sample_two_chunks(int(_v["N"]), float(_v["d"]))[-1], float(_v["d"]))
    mo.vstack(
        [
            two_widget,
            mo.md(rf"""
            With $N = {int(_v["N"])}$ steps, {100 * two_ends["middle"]:.1f} % of the samples end nearer to the middle than $d/2$.
            On average a sample ends {two_ends["miss"]:.4f} from the nearer right chunk.
            """),
        ],
        gap=0.6,
    )
    return (two_ends,)


@app.cell(hide_code=True)
def _(mo):
    _f = openpi_flow()
    mo.md(rf"""
    The openpi code does exactly this. `sample_actions` starts at $t = 1$ with noise and sets $dt = -1/N$
    ([`pi0.py`, lines 226 to 231](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L226-L231)).
    Each step asks the network for $v$ and moves to $x + dt\,v$ (line 271).
    It stops when $t$ falls below $-dt/2$ (line 276). The default is $N = {_f["steps"]}$ (line 222).
    Our policy server keeps this default: `serve` passes no other step count
    ([`openpi_r2s.py`](../../real2sim2real/policy/openpi_r2s.py), lines 193 to 199).

    **Do.** Predict first, then drag to check:

    1. Set $N$ to 1. Where do all samples end?
    2. Set $N$ to 3, then to {_f["steps"]}. How fast does the middle empty?
    3. Move the chunks apart with $d$. Does one step still land in the middle?
    """)
    return


@app.cell(hide_code=True)
def _(mo, two_ends, two_widget):
    _f = openpi_flow()
    _ten = end_summary(sample_two_chunks(_f["steps"], float(two_widget.values["d"]))[-1], float(two_widget.values["d"]))
    mo.md(rf"""
    **Observe.** Now {100 * two_ends["middle"]:.1f} % of the samples end near the middle.
    With one step every sample lands on 0: the mean chunk, where the hand would hit the tin.
    With {_f["steps"]} steps at your $d$, {100 * _ten["middle"]:.1f} % end near the middle.
    Each sample picks a side early, while the fog is still thick, and keeps it.

    **Gap check.** Here the two chunks are exact points and the arrow is exact. Real chunks spread, and the network only learns an approximate arrow.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_two = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_two])
    return (check_two,)


@app.cell(hide_code=True)
def _(check_two, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_two.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _f = openpi_flow()
    mo.md(rf"""
    ## 3. Which fog the training practises, and our loss

    Training must teach the arrow at every time $t$. But each example gets only one $t$. Which times deserve the most examples?
    The code draws $t = {_f["shift"]} + {_f["scale"]}\,b$. Here $b$ comes from a Beta distribution with the numbers $\alpha$ and 1.
    For such a draw, $P(b \le x) = x^\alpha$ (T4). With $\alpha = {_f["alpha"]}$ the times near 1, the thick fog, come more often.
    The pi0 paper gives the reason in appendix B. Near pure noise, the arrow must know the mean chunk for this picture.
    Section 3 of [pi0 as a flow policy](../vla/01_pi0_flow_policy.py) works this out.

    **Analogy.** A swimming teacher spends more lessons in deep water than in the shallow end. Deep water is where you can get lost.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, time_widget):
    _f = openpi_flow()
    _alpha = float(time_widget.values["alpha"])
    _t = draw_times(_alpha)
    _counts, _edges = np.histogram(_t, bins=10, range=(0.0, 1.0))
    _bars = [{"lo": float(_edges[_k]), "hi": float(_edges[_k + 1]), "n": int(_counts[_k])} for _k in range(10)]
    _grid = np.linspace(0.002, 1.0, 120)
    _curve = [{"t": float(_x), "n": float(len(_t) * 0.1 * _alpha * ((_x - _f["shift"]) / _f["scale"]) ** (_alpha - 1) / _f["scale"])}
              for _x in _grid]
    _asks = [float(1.0 - _k / _f["steps"]) for _k in range(_f["steps"])]
    time_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "training time t (1 is noise)", domain: [0, 1] },
            y: { label: "draws in each tenth", grid: true },
            marks: [
                Plot.rect(bars, { x1: "lo", x2: "hi", y1: 0, y2: "n", fill: "#a23b78", fillOpacity: 0.55, inset: 1 }),
                Plot.line(curve, { x: "t", y: "n", stroke: "#222222", strokeWidth: 2 }),
                Plot.dot(asks, { x: d => d, y: 0, symbol: "triangle", fill: "#6f5cbd", r: 6 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"bars": _bars, "curve": _curve, "asks": _asks},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            time_plot,
            mo.md(f"Bars: {len(_t):,} seeded training times in ten bins. Black: the expected count. "
                  f"Purple triangles: the {_f['steps']} times at which sampling asks for an arrow."),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _f = openpi_flow()
    mo.md(rf"""
    The rule in steps:

    1. Draw $b$ from the Beta distribution with $\alpha$ and 1.
    2. Map it to $t = {_f["shift"]} + {_f["scale"]}\, b$, so that $t$ is never 0.
    3. Blend the noise and the chunk at this $t$ (section 1).
    4. Score the arrow by its squared error, and average over the batch.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, WEIGHT, mo):
    _f = openpi_flow()
    time_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                rf"t &= {_f['shift']} + {_f['scale']}\, b,\quad b \sim \mathrm{{Beta}}(\note{{na}}{{\tangle{{alpha}}}}, 1) \\"
                rf"P(t > 0.5) &= 1 - \left(\tfrac{{{0.5 - _f['shift']:.3f}}}{{{_f['scale']}}}\right)^{{\tangle{{alpha}}}}"
                r"\end{aligned}"
            ),
            parameters={
                "alpha": {"value": _f["alpha"], "min_value": 1.0, "max_value": 4.0, "step": 0.1, "digits": 1, "color": WEIGHT},
            },
            notes={"na": "tilt toward the noise end"},
            theme="light",
        )
    )
    return (time_widget,)


@app.cell(hide_code=True)
def _(mo, time_widget):
    _alpha = float(time_widget.values["alpha"])
    _t = draw_times(_alpha)
    above = share_above(_alpha)
    mo.vstack(
        [
            time_widget,
            mo.md(rf"""
            With $\alpha = {_alpha:.1f}$, a share of {100 * above:.1f} % of the times lies above 0.5; the draws give {100 * float(np.mean(_t > 0.5)):.1f} %.
            The mean time is {mean_time(_alpha):.3f}.
            """),
        ],
        gap=0.6,
    )
    return (above,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _f, _m, _last = openpi_flow(), measured(), last_losses()
    _rows = [{"step": _s, "loss": _l, "seed": f"seed {_seed}"}
             for _seed, _series in _m["loss"].items() for _s, _l in zip(_m["steps"], _series)]
    loss_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 55,
            x: { label: "training step", tickFormat: d => String(d) },
            y: { label: "flow loss (mean of the last 100 steps)", grid: true, domain: [0, 0.004] },
            color: { legend: true },
            marks: [ Plot.line(rows, { x: "step", y: "loss", stroke: "seed", strokeWidth: 1.5 }) ],
        })
        """,
        variables={"rows": _rows},
        width=620,
        height=260,
    )
    mo.vstack(
        [
            mo.md(rf"""
            The openpi code does exactly this. `compute_loss` draws $t$ with $\alpha = {_f["alpha"]}$
            ([`pi0.py`, line 197](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L197)).
            The training loop averages the loss over the batch
            ([`train.py`, lines 146 to 151](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/scripts/train.py#L146-L151)).
            Every {_f["log_interval"]} steps it writes the mean of the last {_f["log_interval"]} values
            ([`train.py`, lines 263 to 267](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/scripts/train.py#L263-L267)).

            Our measured loss comes from the log of Slurm job 26307420: four LoRA runs of pi0.5 on the TidyBot demonstrations.
            At step {_last["step"]:,} the four seeds show a flow loss from {_last["low"]} to {_last["high"]}.
            This number is the mean squared arrow error on the training data.
            It uses scaled action units ([the common scale](60_lerobot_dataset.py), section 3).
            Its square root, about {math.sqrt(_last["low"]):.2f}, is a typical miss of one arrow number.
            It is not a success rate. Only a closed-loop test tells success ([the closed loop](64_closed_loop_rollout.py)).
            """),
            loss_plot,
            mo.md(r"""
            **Do.** Predict first, then drag to check:

            1. Set $\alpha$ to 1. How do the bars look?
            2. Raise $\alpha$ to 3. Which tenth gets the most draws?
            3. Compare the bar near $t = 0.1$ with the purple triangle there. Does training still practise that fog?
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(above, mo, time_widget):
    _alpha = float(time_widget.values["alpha"])
    _t = draw_times(_alpha)
    _low = int(np.sum(_t < 0.1))
    mo.md(rf"""
    **Observe.** With $\alpha = {_alpha:.1f}$ the training spends {100 * above:.1f} % of its examples in the thicker half of the fog.
    The lowest tenth, where sampling asks last, gets {_low} of the {len(_t):,} draws; the formula expects {100 * (1 - share_above(_alpha, 0.1)):.2f} %.

    **Gap check.** The loss shows how well the arrows fit the training data. It does not show how the robot does on a new table.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_time = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_time])
    return (check_time,)


@app.cell(hide_code=True)
def _(check_time, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_time.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the arrow of a straight path is constant": mo.md(r"""
            Why a straight path? The blend $x_t = t\,\varepsilon + (1 - t)\,a$ is a straight segment (T1).
            Take its derivative with respect to $t$: $\tfrac{d}{dt} x_t = \varepsilon - a$. No $t$ is left, so the arrow is constant.
            Why does this make Euler exact here? An Euler step assumes a constant velocity over the step (T3).
            With one possible chunk, $(x - a)/t = \varepsilon - a$ at every point of the path, so each step is exact.
            The test `test_one_chunk_gives_a_straight_path_that_euler_follows_exactly` checks it for 1, 3 and 10 steps.
            """),
            "Derivation: the best arrow is a mean": mo.md(r"""
            Why a mean? The loss is a squared error, and squared error picks the mean (T2).
            Fix $x$ and $t$. Among the training pairs with $x_t = x$, the target is $u = \varepsilon - a$.
            Replace the noise: $\varepsilon = (x - (1 - t)\,a)/t$, so $u = (x - a)/t$. Its mean is $(x - \bar a)/t$.
            Why $\tanh$? Bayes rule weighs each chunk by how likely it makes $x$: $\exp\!\big(-(x - (1 - t)a)^2/(2t^2)\big)$.
            For $a = \pm d$ the ratio of the two weights gives $\bar a = d \tanh\big((1 - t)\,d\,x/t^2\big)$.
            The test `test_best_velocity_matches_a_monte_carlo_average` compares this with 1,000,000 sampled pairs.
            """),
            "Derivation: one step lands on the mean chunk": mo.md(r"""
            Why the middle? At $t = 1$ the blend is pure noise. It holds no hint of the chunk, so $\bar a$ is the plain mean, 0.
            One step of size 1 moves $x$ to $x - (x - 0)/1 = 0$.
            The test `test_one_step_gives_the_mean_and_many_steps_reach_the_chunks` checks this, and that 2,000 steps reach $\pm d$.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _f = openpi_flow()
    mo.vstack(
        [
            mo.md(rf"""
            ## 4. Teach back

            **Teach back.** A friend asks: "Why not train the network to output the chunk directly, and save the {_f["steps"]} steps?"
            Use the two grasps of section 2 in your answer. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            With squared error, a direct answer is the mean of the right chunks: the middle, between the two grasps.
            That is the result of one Euler step. Many small steps let each sample pick one grasp, so the chunk is a real grasp.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the third derivation.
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
