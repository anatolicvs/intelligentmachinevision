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
def gain_and_offset(t, m, s):
    """The best velocity for actions from N(m, s^2) is v*(x, t) = gain(t) x + offset(t).

    gain = (t - (1-t) s^2) / c^2 and offset = -m t / c^2, with c^2 = (1-t)^2 s^2 + t^2. t = 1 is noise, t = 0 is the action.
    """
    t = np.asarray(t, dtype=float)
    c2 = (1.0 - t) ** 2 * s * s + t * t
    return (t - (1.0 - t) * s * s) / c2, -m * t / c2


@app.function
def ada_rms_norm(x, cond, kernel, bias):
    """The adaptive RMS norm of openpi (gemma.py, lines 113 to 131) for one token x and one time feature cond.

    A linear layer turns cond into scale, shift and gate, each as wide as x. Returns (normed, gate).
    """
    x = np.asarray(x, dtype=float)
    normed = x / np.sqrt(np.mean(x * x) + 1e-6)
    scale, shift, gate = np.split(np.asarray(cond) @ kernel + bias, 3)
    return normed * (1.0 + scale) + shift, gate


@app.function
def expert_weights(adaptive):
    """Number of weights of the action expert, from the sizes of `gemma_300m` (gemma.py, lines 69 to 78).

    Each of the 18 layers has an attention, an MLP and 2 norms. One more norm closes the stack.
    """
    width, depth, mlp, heads, head = 1024, 18, 4096, 8, 256
    attention = heads * width * head + 2 * width * head + heads * head * width
    norm = width * 3 * width + 3 * width if adaptive else width
    return depth * (attention + 3 * width * mlp) + (2 * depth + 1) * norm


@app.function
def measured_expert_weights():
    """Weights of the action expert in the checkpoint pi05_libero (integrations/openpi/results/real_model.json, key parameters)."""
    return 427_932_672


@app.function
def state_bins(q):
    """The bin of each normalized state number, as line 26 of tokenizer.py computes it: 256 bins between -1 and 1."""
    return np.digitize(np.asarray(q, dtype=float), bins=np.linspace(-1.0, 1.0, 256 + 1)[:-1]) - 1


@app.function
def state_prompt(task, state):
    """The prompt of pi0.5 with the state as text (tokenizer.py, lines 26 to 28). The line break shows as backslash and n."""
    return f"Task: {task}, State: {' '.join(map(str, state_bins(state)))};\\nAction: "


@app.function
def pretrained():
    """Feature weights w of the toy VLM after its pretraining. The token loss of the toy is 0 here."""
    return np.array([1.0, 0.0])


@app.function
def action_need(theta_deg, size=1.0):
    """The action target u: the feature that the actions need, at an angle theta from the pretrained feature."""
    return size * np.array([math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))])


@app.function
def token_loss(w):
    """0.5 E[(w x - e x)^2] = 0.5 |w - e|^2 for inputs x with unit covariance. e is the pretrained feature."""
    return 0.5 * np.sum((np.asarray(w) - pretrained()) ** 2, axis=-1)


@app.function
def flow_loss(w, a, u):
    """0.5 E[(a w x - u x)^2] = 0.5 |a w - u|^2: the expert reads the feature w x and multiplies it with its weight a."""
    return 0.5 * np.sum((np.asarray(a)[..., None] * np.asarray(w) - u) ** 2, axis=-1)


@app.function
def gradients(w, a, u):
    """(d token / d w, d flow / d w, d flow / d a) by the chain rule."""
    error = a * w - u
    return w - pretrained(), a * error, float(error @ w)


@app.function
def recipes():
    """The three ways to train: does the VLM get the token loss, and does the flow gradient stop at the VLM?"""
    return {
        "flow loss only": {"token": False, "stop": False},
        "both losses, no stop": {"token": True, "stop": False},
        "both losses, with stop": {"token": True, "stop": True},
    }


@app.function
def train(a0, u, token, stop, alpha=1.0, lr=0.05, steps=200):
    """Gradient descent on (token loss) + alpha (flow loss) from the pretrained w and the expert weight a0.

    Returns the path as an array with the columns w1, w2, a and steps + 1 rows.
    """
    w, a = pretrained(), float(a0)
    path = [(w[0], w[1], a)]
    for _ in range(steps):
        by_token, by_flow, by_expert = gradients(w, a, u)
        to_vlm = (by_token if token else 0.0) + (0.0 if stop else alpha * by_flow)
        w, a = w - lr * to_vlm, a - lr * alpha * by_expert
        path.append((w[0], w[1], a))
    return np.array(path)


@app.function
def flow_only_end(a0, u):
    """Where the recipe "flow loss only" ends for small steps, with w = 1 at the start and the target u > 0 on the same axis.

    w^2 - a^2 = C stays constant, and a w = u at the end. So w^2 = (C + sqrt(C^2 + 4 u^2)) / 2.
    The weight with the larger size at the start keeps its sign. Returns (w, a).
    """
    c = 1.0 - a0 * a0
    w = math.sqrt((c + math.sqrt(c * c + 4.0 * u * u)) / 2.0)
    if a0 == -1.0:
        return 0.0, 0.0  # the one start that runs into the saddle point
    if a0 < -1.0:
        w = -w
    return w, u / w


@app.function
def flip_share():
    """P(a0 < -1) for a start a0 ~ N(0, 1): the share of random starts that turn the sign of the pretrained feature."""
    return 0.5 * (1.0 + math.erf(-1.0 / math.sqrt(2.0)))


@app.function
def best_angle(alpha, theta_deg):
    """Angle of the feature that minimizes token loss + alpha flow loss without a stop, in degrees. |u| = 1.

    tan(2 phi) = alpha sin(2 theta) / (1 + alpha cos(2 theta)).
    """
    two = 2.0 * math.radians(theta_deg)
    return math.degrees(0.5 * math.atan2(alpha * math.sin(two), 1.0 + alpha * math.cos(two)))


@app.function
def final_losses(alpha, theta_deg, stop):
    """(token loss, flow loss) at the end of the training with both losses, in closed form."""
    phi = 0.0 if stop else best_angle(alpha, theta_deg)
    return 0.5 * math.sin(math.radians(phi)) ** 2, 0.5 * math.sin(math.radians(theta_deg - phi)) ** 2


@app.function
def attention_read(key_features, value_features, q, k, v):
    """One action query reads the prefix tokens: sum_j p_j v h_j with p = softmax(q k h). Keys and values can get separate copies."""
    logits = q * k * np.asarray(key_features, dtype=float)
    p = np.exp(logits - logits.max())
    return float(np.sum(p / p.sum() * v * np.asarray(value_features, dtype=float)))


@app.function
def attention_gradient(h, q, k, v):
    """d attention_read / d h_i in two parts: (through the values, through the keys)."""
    h = np.asarray(h, dtype=float)
    p = np.exp(q * k * h - np.max(q * k * h))
    p = p / p.sum()
    return p * v, v * q * k * p * (h - np.sum(p * h))


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Which two things change from pi0 to pi0.5 in the model code of openpi?",
         "The time enters through adaptive RMS norms in each layer of the action expert. "
         "The state becomes text in the prompt instead of one continuous token in the suffix."),
        ("Write the adaptive RMS norm.",
         "y = x / RMS(x) * (1 + scale) + shift. A linear layer makes scale, shift and gate from the time feature. "
         "The gate multiplies the output of the block before the residual sum."),
        ("Why do a gain and an offset suit a flow policy?",
         "For actions from one narrow Gaussian, the best velocity is exactly gain(t) x + offset(t). Only the time sets both numbers."),
        ("What is knowledge insulation?",
         "The action expert reads the keys and values of the VLM, but its flow gradient stops there. "
         "The VLM learns from the token loss, which includes FAST action tokens."),
        ("Why can a random action expert harm a pretrained VLM?",
         "The gradient in the feature weight is a (a w - u). It holds the random expert weight a and the large first error. "
         "So the feature moves for a fault of the expert."),
        ("Why is a gradient stop alone not enough?",
         "Without a token loss the VLM gets no gradient and stays frozen. It can then lack features that the actions need."),
        ("What does alpha do in $L_{\\mathrm{token}}$ + alpha $L_{\\mathrm{flow}}$, with and without the stop?",
         "Without the stop, alpha trades the two tasks. With the stop, the VLM update does not depend on alpha."),
        ("Does the open training code of openpi insulate the VLM?",
         "No. At commit 215abfb, pi0.py and gemma.py hold no gradient stop, and the loss of pi0.5 is the flow loss alone."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Chain rule multiplies derivatives",
         "The derivative of a function of a function is the product of the two derivatives."),
        ("T2", "A stop: same value, zero derivative",
         "A gradient stop passes its input forward unchanged and passes the derivative 0 back."),
        ("T3", "Gaussian conditioning is linear",
         r"For jointly Gaussian $a$ and $x$, the mean $\mathbb{E}[a \mid x]$ is a linear function of $x$."),
        ("T4", "Descent steps against the gradient",
         "A gradient descent step moves each weight by minus the step size times the derivative of the loss in that weight."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("V", "Best velocity: gain and offset", ["T3"]),
        ("N", "Norm layers take the time", ["V"]),
        ("H", "Flow gradient moves the VLM", ["T1", "T4"]),
        ("S", "The stop protects the feature", ["T2", "H"]),
        ("A", "Without stop, alpha trades tasks", ["H"]),
        ("G", "Insulate the VLM, teach with tokens", ["N", "S", "A"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Many training pairs fit one noisy point $x_{t}$. Which answer does a squared error reward there?",
         "The mean of their targets", ["The target of the likeliest pair", "The target of the nearest pair"],
         r"A squared error is smallest at the mean of the targets, so $v^* = \mathbb{E}[\varepsilon - a \mid x_t]$. "
         "'The likeliest pair' would need a loss that rewards the mode. "
         "If this was new, read [pi0 flow policy](01_pi0_flow_policy.py), section 1."),
        ("footing", "h = w x and v = a h. What is the derivative of v with respect to w?",
         "a x", ["a", "x", "w x"],
         r"The chain rule multiplies $\partial v/\partial h = a$ and $\partial h/\partial w = x$ (T1). "
         "The answer a stops after the first factor. "
         "If this was new, read the last derivation of [Attention](../learning/05_attention.py), section 2."),
        ("footing", "An action token reads prefix tokens through attention. Which parts of a prefix token does it use?",
         "Its key and its value", ["Its value and its query", "Its key and its query", "Its value alone"],
         "The query of the action token meets the keys of the prefix, and the weights mix their values. "
         "'Its value alone' forgets that the key sets the weights. The query belongs to the reader. "
         "If this was new, read [Attention](../learning/05_attention.py), section 1."),
        (1, "Actions come from N(m, $s^{2}$). Which gain and offset does the best velocity have at t = 1?",
         "Gain 1 and offset -m", ["Gain -1 and offset 0", "Gain 0 and offset m", "Gain 1 and offset 0"],
         r"At $t = 1$, $c^2 = 1$, so the gain is $1$ and the offset is $-m$: $v^* = x - m$. "
         "'Gain -1 and offset 0' is the value at t = 0, the other end of the way."),
        (1, "A state number q = 0.25 goes into the prompt of pi0.5. Which bin number does the VLM read?",
         "160", ["32", "64", "159"],
         r"$\lfloor 128 \cdot (0.25 + 1) \rfloor = 160$. 32 forgets the shift by 1, so it measures from 0, not from -1. "
         "64 uses 256 bins on the range 0 to 1."),
        (2, "a0 = -1.5, u = 1 and w = 1. What is the first flow gradient in w?",
         "3.75", ["0", "-2.5"],
         r"$a_0\,(a_0 w - u) = -1.5 \cdot (-2.5) = 3.75$ (T1). "
         "0 assumes that a correct pretrained feature gets no gradient. -2.5 is the error alone, without the factor a."),
        (2, "Knowledge insulation is on. From which loss does the VLM weight w learn?",
         "The token loss only", ["The flow loss only", "Both losses, weighted by α"],
         "The stop sets the flow gradient into the VLM to 0 (T2), so only the token loss moves w. "
         "'Both losses' describes the training without the stop."),
        (3, "α = 1 and θ = 50 degrees, without the stop. At which angle φ does the feature end?",
         "25 degrees", ["0 degrees", "50 degrees", "45 degrees"],
         r"For $\alpha = 1$ the formula gives $\varphi = \theta/2 = 25$ degrees: both needs pull equally. "
         "0 degrees is the end with the stop. 50 degrees lets the actions win alone."),
        (3, "The stop is on. You raise α from 1 to 10. What happens to the update of the VLM?",
         "It stays the same", ["It grows ten times", "It shrinks ten times"],
         r"With the stop the VLM follows the token loss alone (T2), and $\alpha$ does not appear in it. "
         "'Ten times larger' holds without the stop."),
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
def numeric_gradient(f, x, h=1e-6):
    """Central differences of f at the point x, one entry at a time."""
    x = np.asarray(x, dtype=float)
    return np.array([(f(x + s) - f(x - s)) / (2.0 * h) for s in np.eye(x.size) * h])


@app.function
def test_gain_and_offset_match_a_grid_posterior():
    # Bayes' rule on a grid of actions, without any Gaussian formula. The target of a pair is eps - a = (x - a) / t.
    a = np.linspace(-6.0, 6.0, 120_001)
    for m, s in [(1.0, 0.3), (-0.6, 0.8)]:
        for t in (0.15, 0.5, 1.0):
            gain, offset = gain_and_offset(t, m, s)
            for x in (-1.0, 0.4, 2.0):
                log_weight = -0.5 * ((a - m) / s) ** 2 - 0.5 * ((x - (1.0 - t) * a) / t) ** 2
                p = np.exp(log_weight - log_weight.max())
                assert abs(np.sum(p / p.sum() * (x - a) / t) - (gain * x + offset)) < 1e-6


@app.function
def test_adaptive_norm_starts_as_a_plain_norm_and_an_empty_block():
    rng = np.random.default_rng(0)
    x, cond = rng.normal(size=8), rng.normal(size=5)
    zero = np.zeros((5, 24)), np.zeros(24)
    y, gate = ada_rms_norm(x, cond, *zero)
    assert np.allclose(np.mean(y * y), 1.0, atol=1e-5) and np.all(gate == 0.0)
    # The norm removes the size of the token.
    assert np.allclose(ada_rms_norm(10.0 * x, cond, *zero)[0], y, atol=1e-5)
    # Residual block x + gate * f(norm(x), feature of the VLM): with zero weights it ignores the VLM, also in the gradient.
    block = lambda h, kernel: float(np.sum(x + ada_rms_norm(x, cond, kernel, zero[1])[1] * np.tanh(y * h[0])))
    assert numeric_gradient(lambda h: block(h, zero[0]), [0.7])[0] == 0.0
    # After a small change of these weights, the gate opens and the gradient reaches the VLM.
    assert abs(numeric_gradient(lambda h: block(h, np.full((5, 24), 0.1)), [0.7])[0]) > 1e-3


@app.function
def test_expert_weight_count_matches_the_checkpoint():
    # The formula uses only the layer sizes of the code. The other number is the count over the arrays of the checkpoint.
    assert expert_weights(True) == measured_expert_weights()
    # Explicit shapes of one plain layer, as gemma.py declares them.
    shapes = [(8, 1024, 256), (2, 1, 1024, 256), (8, 256, 1024), (2, 1024, 4096), (4096, 1024), (1024,), (1024,)]
    assert expert_weights(False) == 18 * sum(math.prod(s) for s in shapes) + 1024


@app.function
def test_state_bins_match_the_floor_formula():
    q = np.random.default_rng(1).uniform(-1.0, 1.0, 20_000)
    assert np.array_equal(state_bins(q), np.floor(128.0 * (q + 1.0)).astype(int))
    assert list(state_bins([-1.2, -1.0, 0.0, 0.999, 1.0, 1.2])) == [-1, 0, 128, 255, 255, 255]
    # Width of a bin: 2 / 256. The center of the bin is at most half a bin away.
    assert np.max(np.abs((state_bins(q) + 0.5) / 128.0 - 1.0 - q)) <= 1.0 / 256.0 + 1e-12
    assert state_prompt("pick up the cup", [0.0, -1.0]) == "Task: pick up the cup, State: 128 0;\\nAction: "


@app.function
def test_gradients_match_finite_differences_on_samples():
    # Forward pass on four inputs with unit covariance: no closed form of the loss and no chain rule.
    x = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    rng = np.random.default_rng(2)
    for _ in range(50):
        w, a, u = rng.normal(size=2), float(rng.normal()), rng.normal(size=2)
        token = lambda p: 0.5 * np.mean((x @ p - x @ pretrained()) ** 2)
        flow = lambda p: 0.5 * np.mean((p[2] * (x @ p[:2]) - x @ u) ** 2)
        assert abs(token(w) - token_loss(w)) < 1e-12 and abs(flow(np.array([*w, a])) - flow_loss(w, a, u)) < 1e-12
        by_token, by_flow, by_expert = gradients(w, a, u)
        assert np.allclose(numeric_gradient(token, w), by_token, atol=1e-7)
        assert np.allclose(numeric_gradient(flow, [*w, a]), [*by_flow, by_expert], atol=1e-7)


@app.function
def test_flow_only_end_matches_small_steps():
    # 200,000 steps of size 0.0005 from the pretrained weight against the closed form. The path must also keep w^2 - a^2.
    for a0, u in [(-2.0, 1.0), (-1.5, 1.0), (-0.5, 1.0), (0.0, 1.0), (2.5, 0.6), (-1.2, 2.0)]:
        w, a = 1.0, a0
        for _ in range(200_000):
            error = a * w - u
            w, a = w - 0.0005 * a * error, a - 0.0005 * w * error
            if abs(error) < 1e-12:
                break
        end_w, end_a = flow_only_end(a0, u)
        assert abs(w - end_w) < 5e-3 and abs(a - end_a) < 5e-3
        assert abs((w * w - a * a) - (1.0 - a0 * a0)) < 2e-2


@app.function
def test_random_starts_flip_the_feature_as_often_as_predicted():
    # 4,000 starts a0 ~ N(0, 1), each trained with "flow loss only" until it settles.
    # The share has a standard error of 0.0058. The tolerance 0.035 is 6 standard errors: false failure below 1e-8.
    a = np.random.default_rng(3).standard_normal(4000)
    w = np.ones_like(a)
    for _ in range(4000):
        error = a * w - 1.0
        w, a = w - 0.02 * a * error, a - 0.02 * w * error
    assert abs(float(np.mean(w < 0.0)) - flip_share()) < 0.035


@app.function
def test_the_stop_protects_the_vlm_for_every_alpha():
    u, lr, steps = action_need(50.0), 0.05, 200
    reference = None
    for alpha in (0.1, 1.0, 10.0):
        path = train(-1.5, u, token=True, stop=True, alpha=alpha, lr=lr, steps=steps)
        reference = path[:, :2] if reference is None else reference
        assert np.array_equal(path[:, :2], reference)
        # With w fixed at (1, 0), the expert follows a_n = u_1 + (a_0 - u_1) (1 - lr alpha)^n.
        n = np.arange(steps + 1)
        assert np.allclose(path[:, 2], u[0] + (-1.5 - u[0]) * (1.0 - lr * alpha) ** n, atol=1e-9)
    moved = [train(-1.5, u, token=True, stop=False, alpha=alpha, steps=1)[1, :2] - pretrained() for alpha in (0.1, 1.0)]
    assert np.allclose(moved[1], 10.0 * moved[0], atol=1e-12) and np.linalg.norm(moved[1]) > 0.1


@app.function
def test_final_losses_match_a_grid_search_and_gradient_descent():
    axis = np.linspace(-0.2, 1.2, 701)
    grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1)
    size = np.sum(grid**2, axis=-1) + 1e-12
    for alpha, theta in [(1.0, 50.0), (0.3, 70.0), (6.0, 80.0), (3.0, 20.0)]:
        u = action_need(theta)
        a = grid @ u / size  # the best expert for each feature
        total = token_loss(grid) + alpha * flow_loss(grid, a, u)
        i = np.unravel_index(np.argmin(total), total.shape)
        token, flow = final_losses(alpha, theta, stop=False)
        assert abs(total[i] - (token + alpha * flow)) < 1e-4
        assert abs(math.degrees(math.atan2(grid[i][1], grid[i][0])) - best_angle(alpha, theta)) < 0.6
    # Gradient descent on all three weights reaches the same losses. These cases settle within the given steps.
    for alpha, theta in [(1.0, 50.0), (0.3, 70.0), (4.0, 40.0), (3.0, 20.0)]:
        u = action_need(theta)
        for stop in (False, True):
            end = train(0.5, u, token=True, stop=stop, alpha=alpha, lr=0.02, steps=12_000)[-1]
            got = token_loss(end[:2]), flow_loss(end[:2], end[2], u)
            assert np.allclose(got, final_losses(alpha, theta, stop), atol=1e-4)


@app.function
def test_attention_has_two_ways_back():
    rng = np.random.default_rng(4)
    for _ in range(30):
        h, (q, k, v) = rng.normal(size=4), rng.normal(size=3)
        by_value, by_key = attention_gradient(h, q, k, v)
        assert np.allclose(numeric_gradient(lambda z: attention_read(z, z, q, k, v), h), by_value + by_key, atol=1e-7)
        # A stop on one path: that copy of the features stays fixed while the other one moves.
        assert np.allclose(numeric_gradient(lambda z: attention_read(h, z, q, k, v), h), by_value, atol=1e-7)
        assert np.allclose(numeric_gradient(lambda z: attention_read(z, h, q, k, v), h), by_key, atol=1e-7)


@app.function
def test_quiz_answers():
    # Footing 1: at one x, the mean target (x - a) / t over a grid posterior is the best velocity (gain x + offset).
    a = np.linspace(-6.0, 6.0, 120_001)
    log_weight = -0.5 * ((a - 1.0) / 0.3) ** 2 - 0.5 * ((0.4 - 0.5 * a) / 0.5) ** 2
    p = np.exp(log_weight - log_weight.max())
    gain, offset = gain_and_offset(0.5, 1.0, 0.3)
    assert abs(np.sum(p / p.sum() * (0.4 - a) / 0.5) - (gain * 0.4 + offset)) < 1e-6
    # Footing 2: d(a w x)/dw = a x, by central differences.
    a0, x0 = 1.7, -0.6
    assert abs(numeric_gradient(lambda w: a0 * w[0] * x0, [0.3])[0] - a0 * x0) < 1e-6
    # Footing 3: the output moves with both the key path and the value path.
    by_value, by_key = attention_gradient(np.array([0.5, -1.0, 1.5]), 1.0, 1.0, 1.0)
    assert np.any(np.abs(by_value) > 0.0) and np.any(np.abs(by_key) > 0.0)
    # Section 1: at t = 1 the gain is 1 and the offset is -m; at t = 0 the gain is -1 and the offset 0.
    assert np.allclose(gain_and_offset(1.0, 0.7, 0.3), (1.0, -0.7), atol=1e-12)
    assert np.allclose(gain_and_offset(0.0, 0.7, 0.3), (-1.0, 0.0), atol=1e-12)
    # Section 1: q = 0.25 gives bin 160; 128 q = 32; 256 q = 64.
    assert int(state_bins(0.25)) == 160 and 128 * 0.25 == 32.0 and 256 * 0.25 == 64.0
    # Section 2: the first flow gradient in w is 3.75 at a0 = -1.5, u = 1, w = 1; the error alone is -2.5.
    by_token, by_flow, by_expert = gradients(pretrained(), -1.5, np.array([1.0, 0.0]))
    assert abs(by_flow[0] - 3.75) < 1e-12 and abs(-1.5 * 1.0 - 1.0 + 2.5) < 1e-12
    # Section 2: with the stop, w follows the token loss alone: the same path as a training without any flow loss.
    u = action_need(50.0)
    assert np.array_equal(train(-1.5, u, token=True, stop=True)[:, :2], train(-1.5, u, token=True, stop=True, alpha=0.0)[:, :2])
    # Section 3: alpha = 1 and theta = 50 give phi = 25 degrees; with the stop the VLM path does not depend on alpha.
    assert abs(best_angle(1.0, 50.0) - 25.0) < 1e-9
    assert np.array_equal(train(-1.5, u, token=True, stop=True, alpha=1.0)[:, :2],
                          train(-1.5, u, token=True, stop=True, alpha=10.0)[:, :2])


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
    # The expert weight is a policy parameter (state). Action targets and robot readings are data.
    # alpha is a weight. Times, step counts and angles are model numbers.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    RECIPE_COLORS = ["#b45b1b", "#a23b78", "#246bce"]
    return DATA, MODEL, ObservablePlot, RECIPE_COLORS, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # pi0.5: time in the norm layers, and knowledge insulation

    A vision-language model (VLM) knows words and objects from web data. A robot policy adds a new part to it, the action expert.
    The expert starts with random weights and learns by flow matching. Its first gradients can damage what the VLM already knows.
    The model $\pi_{0.5}$ changes how the time and the state enter the model. Knowledge insulation changes how the two parts learn together.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The real $\pi_{0.5}$ opened up: tokens, steps, weights, the missing state | [`integrations/openpi/README.md`](../../integrations/openpi/README.md) |
    | A small model with two experts and one attention | [`integrations/openpi/tiny_pi.py`](../../integrations/openpi/tiny_pi.py) |
    | The flow policy of $\pi_0$: path, target, Euler steps | [`interactive_math/vla/01_pi0_flow_policy.py`](01_pi0_flow_policy.py) |
    | Attention: queries, keys and values | [`interactive_math/learning/05_attention.py`](../learning/05_attention.py) |

    | Source on the web | Link |
    |:---|:---|
    | $\pi_{0.5}$: Physical Intelligence (2025), section IV and appendix E | [arXiv 2504.16054](https://arxiv.org/abs/2504.16054) |
    | Knowledge insulation: Driess et al. (2025), section 5 | [arXiv 2505.23705](https://arxiv.org/abs/2505.23705) |
    | Adaptive norm in openpi | [`gemma.py`, lines 113 to 131](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py#L113-L131) |
    | The two forms of the suffix | [`pi0.py`, lines 140 to 186](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L140-L186) |

    As in the code of openpi, the time $t = 1$ is pure noise and $t = 0$ is the clean action. $\varepsilon$ is a noise draw.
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
    ## 1. The time and the state take new ways

    The action expert must answer differently at each time $t$. Where should the time enter the network?
    openpi builds $\pi_0$ and $\pi_{0.5}$ with one class. A comment in
    [`pi0_config.py`, lines 28 to 30](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0_config.py#L28-L30),
    names two differences.

    The first one is the time. $\pi_0$ mixes the time feature $\phi(t)$ into each action token, once, before the first layer.
    $\pi_{0.5}$ leaves the token alone and gives the time to each norm layer of the action expert:

    $$\pi_0:\; W_3\, \mathrm{swish}\big(W_2\,[W_1 x_t;\, \phi(t)]\big), \qquad
      \pi_{0.5}:\; y = \frac{z}{\mathrm{RMS}(z)}\,\big(1 + \gamma(t)\big) + \beta(t).$$

    Here $z$ is the token inside a layer. The norm first removes the size of the token. Then $\gamma$ scales each channel, and $\beta$ shifts it.
    A small linear layer makes $\gamma$, $\beta$ and a gate $g$ from the time feature. The layer output counts with the weight $g$: $z + g\, f(y)$.
    These linear layers start at 0. So at first each norm is a plain norm, and each gate is closed.

    Why a gain and an offset? Let the right action come from one Gaussian $\mathcal{N}(m, s^2)$.
    Gaussian conditioning is linear (T3), so the best velocity is exactly a gain times $x$ plus an offset. For given $m$ and $s$, only the time sets the two numbers:

    $$v^*(x, t) = \frac{t - (1 - t)\,s^2}{c^2}\; x - \frac{m\,t}{c^2}, \qquad c^2 = (1 - t)^2 s^2 + t^2.$$

    The second difference is the state of the robot. $\pi_0$ sends it through a linear layer as one extra token.
    $\pi_{0.5}$ writes it into the prompt. Each state number has a range from $-1$ to 1, split into 256 bins.
    The prompt holds the bin numbers, and the VLM reads them as text.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, mo):
    norm_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"a &\sim \mathcal{N}\big(\note{nm}{\tangle{m}},\ \note{ns}{\tangle{s}}^2\big), \quad t = \note{nt}{\tangle{t}} \\"
                r"v^*(x, t) &= \big(1 + \gamma(t)\big)\, x + \beta(t) \\[10pt]"
                r"\text{bin} &= \lfloor 128 \cdot (q + 1) \rfloor, \quad q = \note{nq}{\tangle{q}}"
                r"\end{aligned}"
            ),
            parameters={
                "t": {"value": 0.4, "min_value": 0.02, "max_value": 1.0, "step": 0.02, "digits": 2, "color": MODEL},
                "m": {"value": 1.0, "min_value": -1.5, "max_value": 1.5, "step": 0.1, "digits": 1, "color": DATA},
                "s": {"value": 0.3, "min_value": 0.1, "max_value": 1.0, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
                "q": {"value": 0.25, "min_value": -1.3, "max_value": 1.3, "step": 0.01, "digits": 2, "color": DATA},
            },
            notes={
                "nt": "time: 1 is noise",
                "nm": "mean of the right actions",
                "ns": "their spread",
                "nq": "one state number, normalized",
            },
            theme="light",
        )
    )
    return (norm_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, norm_widget):
    _v = norm_widget.values
    _t, _m, _s = _v["t"], _v["m"], _v["s"]
    norm_gain, norm_offset = (float(_x) for _x in gain_and_offset(_t, _m, _s))
    _rng = np.random.default_rng(5)
    _a, _eps = _m + _s * _rng.standard_normal(160), _rng.standard_normal(160)
    _pairs = [{"x": float(_p), "u": float(_q)} for _p, _q in zip(_t * _eps + (1.0 - _t) * _a, _eps - _a)]
    _ends = np.array([-3.0, 3.0])
    layer_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 42, marginBottom: 40,
            x: { domain: [-3, 3], label: "noisy action x" },
            y: { domain: [-5, 5], grid: true, label: "velocity" },
            marks: [
                Plot.ruleY([0], { stroke: "#bbbbbb" }), Plot.ruleX([0], { stroke: "#bbbbbb" }),
                Plot.dot(pairs, { x: "x", y: "u", fill: "#147a68", fillOpacity: 0.45, r: 2.6, clip: true }),
                Plot.line(start, { x: "x", y: "v", stroke: "#888888", strokeWidth: 1.8, strokeDasharray: "5,4", clip: true }),
                Plot.line(now, { x: "x", y: "v", stroke: "#246bce", strokeWidth: 3, clip: true }),
            ],
        })
        """,
        variables={"pairs": _pairs,
                   "now": [{"x": float(_x), "v": float(norm_gain * _x + norm_offset)} for _x in _ends],
                   "start": [{"x": float(_x), "v": float(_x - _m)} for _x in _ends]},
        width=400,
        height=310,
    )
    _ts = np.linspace(0.0, 1.0, 201)
    _curves = [{"t": float(_x), "y": float(_y), "part": _n}
               for _n, _ys in zip(("gain 1 + γ", "offset β"), gain_and_offset(_ts, _m, _s)) for _x, _y in zip(_ts, _ys)]
    _ys = [_r["y"] for _r in _curves]
    time_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 42, marginBottom: 40,
            color: { legend: true, domain: ["gain 1 + γ", "offset β"], range: ["#246bce", "#b45b1b"] },
            x: { domain: [1, 0], label: "time t: noise (left) to action (right)", labelAnchor: "center" },
            y: { domain: [low, high], grid: true, label: "what the time sets" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX([t], { stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.line(curves, { x: "t", y: "y", z: "part", stroke: "part", strokeWidth: 2.6 }),
                Plot.dot(dots, { x: "t", y: "y", fill: "part", stroke: "white", r: 6 }),
            ],
        })
        """,
        variables={"curves": _curves, "t": _t, "low": min(_ys) - 0.3, "high": max(_ys) + 0.3,
                   "dots": [{"t": _t, "y": norm_gain, "part": "gain 1 + γ"}, {"t": _t, "y": norm_offset, "part": "offset β"}]},
        width=420,
        height=310,
    )
    mo.vstack(
        [
            norm_widget,
            mo.hstack([layer_plot, time_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: training pairs at your time (teal dots) and the best velocity (blue line). The dashed gray line is the best velocity at $t = 1$.
                Right: the gain and the offset over the whole way from noise to action.
                """
            ),
        ],
        gap=0.6,
    )
    return norm_gain, norm_offset


@app.cell(hide_code=True)
def _(mo, norm_gain, norm_offset, norm_widget):
    _v = norm_widget.values
    _bin = int(state_bins(_v["q"]))
    _zero = np.zeros((1, 6)), np.zeros(6)
    _small, _large = (ada_rms_norm(_x, [1.0], *_zero)[0] for _x in ([3.0, 1.0], [30.0, 10.0]))
    _plain, _adaptive = expert_weights(False), expert_weights(True)
    if _bin < 0:
        _edge = "Your value lies below $-1$. The code then writes $-1$, not the result of the formula."
    elif _v["q"] >= 1.0:
        _edge = "Your value lies at or above 1. The code then writes the last bin, 255."
    else:
        _edge = (rf"The center of this bin is ${(_bin + 0.5) / 128.0 - 1.0:.4f}$. A bin has the width {2.0 / 256.0:.4f}, "
                 rf"so the error is at most {1.0 / 256.0:.4f}.")
    mo.md(rf"""
    **Analogy.** A note with the time hangs at the kitchen door. A cook reads it once and must remember it at every pot.
    The other way is a clock above each pot. $\pi_{{0.5}}$ hangs up the clocks.

    **Do.** Predict first, then drag to check:

    1. Drag $t$ from 1 to 0.02. When is the gain largest? What sign does it have at the end?
    2. Set $m = 0$. Which of the two curves vanishes?
    3. Drag $q$ below $-1$ and above 1. Which text does the VLM get?

    **Observe.** At $t = {_v["t"]:.2f}$ the gain is ${norm_gain:.3f}$ and the offset is ${norm_offset:.3f}$.
    No single line fits all times. A layer that gets the time can turn and shift its line. A layer without the time keeps one line.
    A real layer applies this to {1024} channels, and the numbers come from training.
    The norm removes the size of a token: $(3, 1)$ and $(30, 10)$ both give $({_small[0]:.3f}, {_small[1]:.3f})$.

    | | $\pi_0$ | $\pi_{{0.5}}$ |
    |:---|:---|:---|
    | Where the time enters | once, in each action token | in each of the {2 * 18 + 1} norms of the action expert |
    | State of the robot | one token from a linear layer, in the suffix | bins as text, in the prompt |
    | Weights of the action expert | {_plain:,} | {_adaptive:,} |

    The {2 * 18 + 1} linear layers account for the {_adaptive - _plain:,} extra weights.
    The count for $\pi_{{0.5}}$ agrees with the checkpoint `pi05_libero`: {measured_expert_weights():,} weights in
    [`integrations/openpi/results/real_model.json`](../../integrations/openpi/results/real_model.json).

    Your state number $q = {_v["q"]:.2f}$ becomes the text `{_bin}`. {_edge}
    With two state numbers, $q$ and 0, the prompt is `{state_prompt("pick up the cup", [_v["q"], 0.0])}`.

    The checkpoint `pi05_libero` switches this input off:
    [`config.py`, line 745](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L745),
    sets `discrete_state_input=False`. Its suffix has no state token either, so this model never sees the state.
    The lesson measured it: a random state changes the action chunk by exactly 0.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_norm = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_norm])
    return (check_norm,)


@app.cell(hide_code=True)
def _(check_norm, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_norm.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The gradient that damages pretrained features

    Section 1 joined the time to the expert. But the expert also reads the VLM, and reading has a price in training.
    In each layer the action tokens read the keys and values of the VLM. In the backward pass, a gradient runs along the same way back.
    So the flow loss of the expert also changes the weights of the VLM.

    A toy shows what this does. The VLM is one feature $h = w\,x$. Its pretraining gave $w = 1$, and its own task needs this value.
    The expert multiplies the feature with one weight $a$. The right output is $u\,x$. Here $x$ has the variance 1:

    $$L_{\text{token}} = \tfrac12\,(w - 1)^2, \qquad L_{\text{flow}} = \tfrac12\,(a\,w - u)^2.$$

    The token loss of a real VLM is a cross-entropy. The toy takes a squared error with the same lowest point.
    The pretrained feature already holds all that the action needs: with $a = u$ both losses are 0.
    But the expert starts at a random $a_0$. The chain rule (T1) gives two gradients of the flow loss:

    $$\frac{\partial L_{\text{flow}}}{\partial a} = (a\,w - u)\,w, \qquad \frac{\partial L_{\text{flow}}}{\partial w} = a\,(a\,w - u).$$

    The second one carries the random weight $a$ and the large first error into the VLM.
    Knowledge insulation stops it (T2): the forward pass stays the same, and the backward pass sets this term to 0.
    The VLM then learns from the token loss alone. Driess et al. (2025) put the stop on the keys and the values, Eqs. (5) and (6).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, STATE, TangleLatex, mo):
    harm_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\frac{\partial L_{\text{flow}}}{\partial w} &= a\,(a\,w - u), \quad a_0 = \note{na}{\tangle{a0}}, \quad u = \note{nu}{\tangle{u}} \\"
                r"w &\leftarrow w - 0.05 \cdot (\text{gradient in } w), \quad \note{nk}{\tangle{k}}\ \text{times}"
                r"\end{aligned}"
            ),
            parameters={
                "a0": {"value": -1.5, "min_value": -3.0, "max_value": 3.0, "step": 0.1, "digits": 1, "color": STATE},
                "u": {"value": 1.0, "min_value": 0.2, "max_value": 2.0, "step": 0.1, "digits": 1, "color": DATA},
                "k": {"value": 20, "min_value": 0, "max_value": 200, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "na": "random start of the expert",
                "nu": "weight that the action needs",
                "nk": "training steps",
            },
            theme="light",
        )
    )
    return (harm_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, RECIPE_COLORS, harm_widget, mo):
    _v = harm_widget.values
    _k, _u = int(round(_v["k"])), np.array([_v["u"], 0.0])
    _names = list(recipes())
    harm_paths = {_n: train(_v["a0"], _u, **_r) for _n, _r in recipes().items()}
    _plane = [{"a": float(_p[2]), "w": float(_p[0]), "recipe": _n} for _n, _path in harm_paths.items() for _p in _path]
    _here = [{"a": float(_path[_k, 2]), "w": float(_path[_k, 0]), "recipe": _n} for _n, _path in harm_paths.items()]
    _right = np.linspace(0.05, 3.4, 120)
    _perfect = [{"a": float(_q * _g), "w": float(_q * _v["u"] / _g), "side": _q} for _q in (-1, 1) for _g in _right]
    plane_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40, marginBottom: 40, marginTop: 28,
            color: { domain: names, range: colors },
            x: { domain: [-3.3, 3.3], label: "expert weight a" },
            y: { domain: [-2, 2.4], grid: true, label: "VLM weight w" },
            marks: [
                Plot.ruleY([1], { stroke: "#147a68", strokeWidth: 2, strokeDasharray: "6,4" }),
                Plot.text([0], { x: 3.2, y: 1, text: () => "pretrained", dy: -8, textAnchor: "end", fill: "#147a68" }),
                Plot.line(perfect, { x: "a", y: "w", z: "side", stroke: "#999999", strokeWidth: 1.6, clip: true }),
                Plot.line(plane, { x: "a", y: "w", z: "recipe", stroke: "recipe", strokeWidth: 2.6, clip: true }),
                Plot.dot(here, { x: "a", y: "w", fill: "recipe", stroke: "white", r: 6.5, clip: true }),
                Plot.dot([0], { x: a0, y: 1, stroke: "#222222", fill: "white", strokeWidth: 2, r: 4 }),
            ],
        })
        """,
        variables={"plane": _plane, "here": _here, "perfect": _perfect, "names": _names, "colors": RECIPE_COLORS, "a0": _v["a0"]},
        width=345,
        height=320,
    )

    def _loss_plot(rows, label, top, legend):
        return ObservablePlot(
            """
            Plot.plot({
                width, height, marginLeft: 40, marginBottom: 40,
                color: { legend, domain: names, range: colors, columns: 1 },
                x: { domain: [0, 200], label: "training step" },
                y: { domain: [0, top], grid: true, label },
                marks: [
                    Plot.ruleX([k], { stroke: "#6f5cbd", strokeWidth: 1.5 }),
                    Plot.ruleY([0]),
                    Plot.line(rows, { x: "k", y: "l", z: "recipe", stroke: "recipe", strokeWidth: 2.6, clip: true }),
                    Plot.dot(rows.filter(d => d.k === k), { x: "k", y: "l", fill: "recipe", stroke: "white", r: 5 }),
                ],
            })
            """,
            variables={"rows": rows, "label": label, "top": top, "names": _names, "colors": RECIPE_COLORS, "k": _k, "legend": legend},
            width=345,
            height=320,
        )

    harm_losses = {_n: (token_loss(_p[:, :2]), flow_loss(_p[:, :2], _p[:, 2], _u)) for _n, _p in harm_paths.items()}
    _rows = [[{"k": _j, "l": float(_x), "recipe": _n} for _n, _l in harm_losses.items() for _j, _x in enumerate(_l[_which])]
             for _which in (0, 1)]
    _tops = [max(_low, 1.08 * max(_r["l"] for _r in _rs)) for _low, _rs in zip((0.05, 0.05), _rows)]
    mo.vstack(
        [
            harm_widget,
            mo.hstack([plane_plot, _loss_plot(_rows[0], "error of the pretrained task", _tops[0], True),
                       _loss_plot(_rows[1], "flow loss", _tops[1], False)], justify="start", align="end", gap=0.5),
            mo.md(
                r"""
                Left: the way of the two weights during training. The white dot is the start, and the colored dots show your step.
                On the gray curves $a\,w = u$, the action is right. The dashed teal line is the pretrained feature.
                Center: the error of the pretrained task, $L_{\text{token}}$. Right: the flow loss. The purple line is your step.
                """
            ),
        ],
        gap=0.6,
    )
    return harm_losses, harm_paths


@app.cell(hide_code=True)
def _(harm_losses, harm_paths, harm_widget, mo):
    _v = harm_widget.values
    _k, _a0, _u = int(round(_v["k"])), _v["a0"], _v["u"]
    _first = _a0 * (_a0 - _u)
    _end = flow_only_end(round(_a0, 1), _u)
    _table = "\n    ".join(
        f"| {_n} | {harm_paths[_n][_k, 0]:.3f} | {_t[_k]:.3f} | {_t.max():.3f} | {_f[_k]:.3f} |"
        for _n, (_t, _f) in harm_losses.items())
    if _a0 < -1.05:
        _case = rf"The feature ends at $w = {_end[0]:.3f}$: the flow loss has turned its sign. The action is right, and the pretrained task is lost."
    elif _a0 < -0.95:
        _case = "This start runs towards $a = w = 0$. There both gradients vanish, and the expert learns nothing."
    elif abs(_end[0] - 1.0) < 5e-4:
        _case = "From this start, the feature ends at the pretrained value 1. Only the starts $a_0 = u$ and $a_0 = -u$ with $u < 1$ do this."
    else:
        _case = rf"The feature ends at $w = {_end[0]:.3f}$. It keeps its sign, but it leaves the pretrained value 1."
    mo.md(rf"""
    **Analogy.** A new trainee joins an experienced team. At first, most mistakes are the trainee's own.
    If the whole team changes its habits after each mistake, the team forgets what it did well.

    **Do.** Predict first, then drag to check:

    1. Set $a_0 = u$. How large is the first gradient? Which recipes move the feature?
    2. Drag $a_0$ from $-0.5$ to $-2$. Where does the orange path change from the upper to the lower gray curve?
    3. Set $a_0 = 0$. The first gradient in $w$ is 0. Does the feature stay at 1 without the stop?

    **Observe.** The first gradient in $w$ is $a_0\,(a_0 - u) = {_first:.2f}$. The pretrained feature did nothing wrong, and still it moves.

    | Recipe | $w$ at step {_k} | Pretrained-task error at step {_k} | Its largest value | Flow loss at step {_k} |
    |:---|---:|---:|---:|---:|
    {_table}

    With the flow loss only, nothing holds the feature at its pretrained value. {_case}
    This end has a closed form, because $w^2 - a^2$ stays constant for small steps.
    For random starts from $\mathcal{{N}}(0, 1)$, the feature turns its sign in {100.0 * flip_share():.1f} % of the cases.
    With both losses and no stop, the token loss can only pull the feature back after the damage. With the stop, no damage occurs.

    The toy shows the mechanism, not the size of the effect in a real model.
    Driess et al. (2025) report an effect on robots. In a drawer task, policies without the stop follow language commands less well (Figure 4b).
    Web data in the same training also protects the language skill (section 6).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_harm = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_harm])
    return (check_harm,)


@app.cell(hide_code=True)
def _(check_harm, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_harm.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. One weight for two losses, or no conflict

    Section 2 protected a feature that already served the actions. What if the actions need something else?
    Both papers train with a sum of two losses. The token loss covers text and FAST action tokens, and $\alpha$ weights the flow loss:

    $$L = L_{\text{token}} + \alpha\, L_{\text{flow}}.$$

    Sources: Eq. (1) of the $\pi_{0.5}$ paper and Eq. (4) of Driess et al. (2025).
    The $\pi_{0.5}$ paper uses $\alpha = 10$ after its pretraining. Driess et al. use the stop and set $\alpha = 1$.

    In section 2 the pretrained feature was enough for the action. Now it is not.
    The input has two parts, $x = (x_1, x_2)$, and the VLM can keep only one mixture of them: $h = w_1 x_1 + w_2 x_2$.
    The token loss wants the direction $e$, and the actions need the direction $u$. The angle between them is $\theta$.
    The expert still has one weight $a$. It can change the size of the feature, but not its direction.

    Without the stop, the feature ends between the two directions, at an angle $\varphi$ from $e$:

    $$\tan 2\varphi = \frac{\alpha \sin 2\theta}{1 + \alpha \cos 2\theta}, \qquad
      L_{\text{token}} = \tfrac12 \sin^2\varphi, \qquad L_{\text{flow}} = \tfrac12 \sin^2(\theta - \varphi).$$

    With the stop, $\varphi = 0$ for every $\alpha$. The flow loss then keeps the value $\tfrac12 \sin^2\theta$.
    Only a smaller $\theta$ helps: the token loss itself must teach what the actions need. This is the job of the FAST action tokens.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, WEIGHT, mo):
    trade_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"L &= L_{\text{token}} + \note{na}{\tangle{alpha}} \cdot L_{\text{flow}} \\[4pt]"
                r"\theta &= \angle(e, u) = \note{nt}{\tangle{theta}}^{\circ}"
                r"\end{aligned}"
            ),
            parameters={
                "alpha": {"value": 1.0, "min_value": 0.1, "max_value": 20.0, "step": 0.1, "digits": 1, "color": WEIGHT},
                "theta": {"value": 50, "min_value": 0, "max_value": 85, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "na": r"$\alpha$: weight of the flow loss",
                "nt": "angle between the two needs",
            },
            theme="light",
        )
    )
    return (trade_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, trade_widget):
    _v = trade_widget.values
    _alpha, _theta = _v["alpha"], _v["theta"]
    trade_angle = best_angle(_alpha, _theta)
    _arrow = lambda _name, _deg, _size, _color: {
        "x": _size * math.cos(math.radians(_deg)), "y": _size * math.sin(math.radians(_deg)), "name": _name, "color": _color}
    _arrows = [
        _arrow("u: actions", _theta, 1.0, "#b45b1b"),
        _arrow("w, no stop", trade_angle, math.cos(math.radians(trade_angle)), "#a23b78"),
        _arrow("e = w, with stop", 0.0, 1.0, "#246bce"),
    ]
    direction_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 40, marginBottom: 40, marginTop: 30, marginRight: 30,
            x: { domain: [0, 1.25], label: "weight of x₁", ticks: 5 },
            y: { domain: [-0.1, 1.15], label: "weight of x₂", ticks: 5 },
            marks: [
                Plot.ruleY([0], { stroke: "#cccccc" }),
                Plot.arrow(arrows, { x1: 0, y1: 0, x2: "x", y2: "y", stroke: "color", strokeWidth: 3.2, headLength: 5 }),
                Plot.text(arrows.slice(0, 2), { x: "x", y: "y", text: "name", fill: "color", fontSize: 12, dy: -12 }),
                Plot.text(arrows.slice(2), { x: "x", y: "y", text: "name", fill: "color", fontSize: 12, dy: 14 }),
            ],
        })
        """,
        variables={"arrows": _arrows},
        width=390,
        height=340,
    )
    _alphas = np.geomspace(0.1, 20.0, 60)
    _rows = [{"alpha": float(_x), "loss": float(_l), "which": _n, "stop": _s, "line": f"{_n} {_s}"}
             for _s in (False, True) for _x in _alphas
             for _n, _l in zip(("token loss", "flow loss"), final_losses(_x, _theta, _s))]
    _now = [{"loss": float(_l), "which": _n, "stop": _s}
            for _s in (False, True) for _n, _l in zip(("token loss", "flow loss"), final_losses(_alpha, _theta, _s))]
    alpha_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 40,
            color: { legend: true, domain: ["token loss", "flow loss"], range: ["#147a68", "#b45b1b"] },
            x: { type: "log", domain: [0.1, 20], ticks: [0.1, 0.3, 1, 3, 10], tickFormat: "~g", label: "weight α" },
            y: { domain: [-0.01, 0.52], grid: true, label: "loss at the end of the training" },
            marks: [
                Plot.ruleX([alpha], { stroke: "#a23b78", strokeWidth: 1.5 }),
                Plot.line(rows.filter(d => !d.stop), { x: "alpha", y: "loss", z: "line", stroke: "which", strokeWidth: 2.8 }),
                Plot.line(rows.filter(d => d.stop), { x: "alpha", y: "loss", z: "line", stroke: "which", strokeWidth: 2.2, strokeDasharray: "6,4" }),
                Plot.dot(now, { x: alpha, y: "loss", fill: d => d.stop ? "white" : d.which, stroke: "which", strokeWidth: 2, r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "now": _now, "alpha": _alpha},
        width=430,
        height=320,
    )
    mo.vstack(
        [
            trade_widget,
            mo.hstack([direction_plot, alpha_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the direction that the actions need (orange). The trained feature is magenta without the stop and blue with it.
                Right: both losses after a long training, for each $\alpha$. Solid lines are without the stop, and dashed lines are with it.
                """
            ),
        ],
        gap=0.6,
    )
    return (trade_angle,)


@app.cell(hide_code=True)
def _(mo, trade_angle, trade_widget):
    _v = trade_widget.values
    _alpha, _theta = _v["alpha"], _v["theta"]
    _a0 = -1.5
    _by_flow = float(np.linalg.norm(gradients(pretrained(), _a0, action_need(_theta))[1]))
    _rows = "\n    ".join(
        f"| {_x:g}{' (yours)' if _mine else ''} | {final_losses(_x, _theta, False)[0]:.3f} | {final_losses(_x, _theta, False)[1]:.3f} "
        f"| {_x * _by_flow:.2f} | {final_losses(_x, _theta, True)[0]:.3f} | {final_losses(_x, _theta, True)[1]:.3f} | {0.0:.2f} |"
        for _x, _mine in ((0.1, False), (_alpha, True), (10.0, False)))
    _token, _flow = final_losses(_alpha, _theta, False)
    mo.md(rf"""
    **Analogy.** Two people steer one boat and want different harbours. The number $\alpha$ says who pulls harder.
    With the stop, one person steers, and the other one works with the place where the boat lands.

    **Do.** Predict first, then drag to check:

    1. Keep $\theta = 50$ and drag $\alpha$ from 0.1 to 20. Which solid line rises, and which one falls? What do the dashed lines do?
    2. At which $\alpha$ are the two solid lines equal?
    3. Set $\theta = 0$. Does $\alpha$ still matter for the end? Compare with the start in section 2.

    **Observe.** Without the stop, the feature turns by $\varphi = {trade_angle:.1f}$ of the ${_theta:.0f}$ degrees. The token loss is ${_token:.3f}$ and the flow loss is ${_flow:.3f}$.

    | $\alpha$ | Token loss, no stop | Flow loss, no stop | First flow gradient in $w$ | Token loss, stop | Flow loss, stop | First flow gradient in $w$, stop |
    |---:|---:|---:|---:|---:|---:|---:|
    {_rows}

    The gradient columns give the size for the pretrained feature and an expert that starts at $a_0 = {_a0}$. Without the stop it grows with $\alpha$.
    With the stop, $\alpha$ changes only the step size of the expert. Driess et al. (2025) give this as the reason for $\alpha = 1$.
    The stop has a price: at your $\theta$ the flow loss stays at ${final_losses(_alpha, _theta, True)[1]:.3f}$.
    The authors call the stop sensible only if the VLM also learns to predict the actions itself (section 5.2).
    Their policy with a frozen VLM reached 0 % in a shirt-folding test (Figure 8).

    The README of openpi says that $\pi_{{0.5}}$ comes from a training with knowledge insulation. The open training code is simpler:

    | Question | Answer at commit `215abfb` | Where |
    |:---|:---|:---|
    | Does the expert read the keys and values of the VLM? | Yes, in one attention over both parts | [`gemma.py`, lines 201 to 214](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py#L201-L214) |
    | Does the flow gradient stop there? | No. `pi0.py` and `gemma.py` hold no `stop_gradient` | same lines |
    | Is there a token loss for $\pi_{{0.5}}$? | No, only the flow loss | [`pi0.py`, lines 189 to 214](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L189-L214) |
    | What trains in `pi05_libero`? | All weights, from the base checkpoint | [`config.py`, lines 744 to 763](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L744-L763) |

    So a fine-tuning with this code is the recipe "flow loss only". But its expert is already trained and does not start at random.
    In the toy, this is like a start near $a_0 = u$: the first gradient is small, and the feature moves little.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_alpha = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_alpha])
    return (check_alpha,)


@app.cell(hide_code=True)
def _(check_alpha, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_alpha.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Derivations
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    _h, _q, _k, _val = np.array([0.5, -1.0, 1.5]), 1.0, 1.0, 1.0
    _by_value, _by_key = attention_gradient(_h, _q, _k, _val)
    _fmt = lambda _xs: "(" + ",\\ ".join(f"{_x:.3f}" for _x in _xs) + ")"
    mo.accordion(
        {
            "Derivation: the best velocity is a gain and an offset": mo.md(r"""
            Why condition? The best velocity is the mean target at $x$, and the target holds $a$.
            Let $a \sim \mathcal{N}(m, s^2)$ and $x_t = t\,\varepsilon + (1 - t)\,a$. Both are jointly Gaussian (T3).
            The mean of $x_t$ is $(1 - t)\,m$, its variance is $c^2 = (1 - t)^2 s^2 + t^2$, and its covariance with $a$ is $(1 - t)\,s^2$.
            Gaussian conditioning gives

            $$\mathbb{E}[a \mid x] = m + \frac{(1 - t)\,s^2}{c^2}\,\big(x - (1 - t)\,m\big).$$

            The target is $\varepsilon - a = (x - a)/t$, so $v^* = (x - \mathbb{E}[a \mid x])/t$. Collect the terms with $x$:

            $$\frac{1}{t}\Big(1 - \frac{(1 - t)\,s^2}{c^2}\Big) = \frac{c^2 - (1 - t)\,s^2}{t\,c^2} = \frac{t - (1 - t)\,s^2}{c^2}.$$

            The last step uses $(1 - t)^2 s^2 - (1 - t)\,s^2 = -t\,(1 - t)\,s^2$. The terms with $m$ give

            $$-\frac{m}{t}\Big(1 - \frac{(1 - t)^2 s^2}{c^2}\Big) = -\frac{m}{t} \cdot \frac{t^2}{c^2} = -\frac{m\,t}{c^2}.$$

            At $t = 1$ the gain is 1 and the offset is $-m$. At $t = 0$ the gain is $-1$ and the offset is 0: the mean noise minus the action.
            With two possible actions, $v^*$ is no straight line in $x$. Then the network also needs its nonlinear parts.
            Test: `test_gain_and_offset_match_a_grid_posterior`.
            """),
            "Derivation: the weights of the adaptive norms, and the closed gate": mo.md(rf"""
            Why count the weights? The count checks the formula against the real checkpoint.
            A plain RMS norm has one scale for each of the 1024 channels. The adaptive norm has a linear layer instead.
            It maps the time feature with 1024 numbers to $3 \cdot 1024$ numbers: scale, shift and gate.
            With its bias it has $1024 \cdot 3072 + 3072 = {1024 * 3072 + 3072:,}$ weights.

            Each of the 18 layers has two norms, and one norm closes the stack. So the difference is

            $$37 \cdot ({1024 * 3072 + 3072:,} - 1024) = {37 * (1024 * 3072 + 3072 - 1024):,}.$$

            The linear layers start at 0, so the gate starts at 0, and each block returns its input.
            Then the output of the expert does not depend on the VLM. The first gradient into the VLM is exactly 0.
            The gates move in the first step. From the second step on, the gradient reaches the VLM.
            The toy of section 2 shows the same at $a_0 = 0$. A closed gate delays the gradient, but it does not stop it.
            Source: [`gemma.py`, lines 127 to 131](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py#L127-L131)
            and [lines 453 to 459](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py#L453-L459).
            Tests: `test_expert_weight_count_matches_the_checkpoint`, `test_adaptive_norm_starts_as_a_plain_norm_and_an_empty_block`.
            """),
            "Derivation: the two gradients, and what the stop removes": mo.md(r"""
            Why follow the chain? Each step of the forward pass adds one factor to the gradient (T1).
            Write the forward pass in three steps: $h = w \cdot x$, then $v = a\,h$, then $L_{\text{flow}} = \tfrac12\,\mathbb{E}[(v - u \cdot x)^2]$.
            The chain rule goes back through the same steps:

            $$\frac{\partial L_{\text{flow}}}{\partial w}
              = \mathbb{E}\Big[\underbrace{(v - u \cdot x)}_{\partial L/\partial v}\; \underbrace{a}_{\partial v/\partial h}\; \underbrace{x}_{\partial h/\partial w}\Big]
              = a\; \mathbb{E}[x\,x^\top]\,(a\,w - u) = a\,(a\,w - u).$$

            The last step uses inputs with unit covariance. For the expert weight, the chain ends earlier: $\partial v/\partial a = h$ gives $(a\,w - u) \cdot w$.

            The stop, written $\mathrm{sg}(h)$, has the value $h$ and the derivative 0 (T2). So $v = a\,\mathrm{sg}(h)$ has the same value as before.
            The factor $\partial h/\partial w$ becomes 0, and with it the whole first gradient. The gradient in $a$ does not change.
            The VLM then follows $w - e$, the gradient of the token loss, and $\alpha$ does not appear in it.
            Tests: `test_gradients_match_finite_differences_on_samples`, `test_the_stop_protects_the_vlm_for_every_alpha`.
            """),
            "Derivation: where the flow loss alone leaves the feature": mo.md(r"""
            Why look for a conserved number? It fixes where the path ends without running the steps.
            Take small steps, so training follows $\dot w = -a\,r$ and $\dot a = -w\,r$ with the error $r = a\,w - u$ (T4). Then

            $$\frac{d}{dt}\big(w^2 - a^2\big) = 2\,w\,\dot w - 2\,a\,\dot a = -2\,a\,w\,r + 2\,a\,w\,r = 0.$$

            So $C = w^2 - a^2 = 1 - a_0^2$ stays constant. At the end $r = 0$, so $a = u/w$. Insert it:

            $$w^4 - C\,w^2 - u^2 = 0, \qquad w^2 = \tfrac12\Big(C + \sqrt{C^2 + 4u^2}\Big).$$

            For $C > 0$, $w$ cannot reach 0, because $w^2 \ge C$. So it keeps its sign.
            For $C < 0$, the same holds for $a$. A start $a_0 < -1$ keeps $a$ negative, and $a\,w = u > 0$ makes $w$ negative.
            At $a_0 = -1$ the path runs into the point $a = w = 0$. Both gradients are 0 there.
            The VLM keeps its feature only if $C = 1 - u^2$, that is for $a_0 = u$, or also for $a_0 = -u$ with $u < 1$.
            Tests: `test_flow_only_end_matches_small_steps`, `test_random_starts_flip_the_feature_as_often_as_predicted`.
            """),
            "Derivation: the angle between two needs": mo.md(r"""
            Why split length and angle? The expert can fix the length, so only the angle costs.
            Let the feature have the length $r$ and the angle $\varphi$ from $e$. The best expert weight puts $a\,w$ at the foot of the perpendicular from $u$.
            The rest of the flow loss is $\tfrac12 \sin^2(\theta - \varphi)$ for $|u| = 1$, and it does not depend on $r$.

            The token loss is $\tfrac12\,(r^2 - 2\,r\cos\varphi + 1)$. It is lowest at $r = \cos\varphi$, with the value $\tfrac12 \sin^2\varphi$.
            Only the angle remains. Set the derivative of $\tfrac12 \sin^2\varphi + \tfrac{\alpha}{2} \sin^2(\theta - \varphi)$ to 0:

            $$\sin 2\varphi = \alpha \sin(2\theta - 2\varphi) = \alpha\,\big(\sin 2\theta \cos 2\varphi - \cos 2\theta \sin 2\varphi\big).$$

            Divide by $\cos 2\varphi$ and solve for $\tan 2\varphi$. This gives the formula of section 3. For $\alpha = 1$ the result is $\varphi = \theta/2$.
            Test: `test_final_losses_match_a_grid_search_and_gradient_descent`.
            """),
            "Derivation: attention has two ways back": mo.md(rf"""
            Why two ways? The feature enters the output twice: once in the value, once in the attention weight.
            One action token with the query $q$ reads prefix tokens with the features $h_j$. Their keys are $k\,h_j$ and their values are $\nu\,h_j$:

            $$o = \sum_j p_j\, \nu\, h_j, \qquad p = \mathrm{{softmax}}(q\,k\,h).$$

            The feature $h_i$ appears in the value and in the attention probability. The product rule gives both parts:

            $$\frac{{\partial o}}{{\partial h_i}} = \underbrace{{p_i\,\nu}}_{{\text{{through the value}}}} \;+\;
              \underbrace{{\nu\,q\,k\;p_i\,\big(h_i - \textstyle\sum_j p_j h_j\big)}}_{{\text{{through the key}}}}.$$

            For $h = (0.5, -1, 1.5)$ and $q = k = \nu = 1$, the first part is ${_fmt(_by_value)}$ and the second part is ${_fmt(_by_key)}$.
            A stop on the values alone leaves the second way open. So Driess et al. (2025) stop the keys in Eq. (5) and the values in Eq. (6).
            The queries of the VLM need no stop. An action token reads with its own query, so the VLM queries are not on its way.
            Test: `test_attention_has_two_ways_back`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _a0, _u = 2.0, 0.5
    mo.vstack(
        [
            mo.md(rf"""
            ## 5. Teach back

            **Teach back.** A colleague adds a gradient stop on the keys and values in `gemma.py` and changes nothing else.
            Then the colleague trains `pi05_libero` on a new robot. What does the VLM learn? Which part of the method is missing?
            In the toy, the expert starts at $a_0 = {_a0:.0f}$ with $u = {_u}$ and $w = 1$. Compute the first flow gradient in $w$, with and without the stop.
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    The VLM learns nothing. The open loss holds only the flow loss, and the stop removes its gradient. So the VLM is frozen.
                    The token loss on FAST action tokens is missing. It must teach the VLM the features that the actions need.

                    Without the stop, the gradient is $a_0\,(a_0\,w - u) = {_a0:.0f} \cdot ({_a0:.0f} - {_u}) = {gradients(pretrained(), _a0, np.array([_u, 0.0]))[1][0]:.1f}$.
                    With the stop it is 0. The gradient in $a$ is ${gradients(pretrained(), _a0, np.array([_u, 0.0]))[2]:.1f}$ in both cases.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the frozen VLM surprised you, reread the table of the open code in section 3.
            If the gradient was wrong, set the same numbers in section 2 and read the first gradient there.
            Then follow one training step in
            [`train.py`, lines 137 to 191](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/scripts/train.py#L137-L191).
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
