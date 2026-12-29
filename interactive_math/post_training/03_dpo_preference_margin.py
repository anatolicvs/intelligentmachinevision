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
def sigmoid(u):
    """sigma(u) = 1 / (1 + e^-u), computed without overflow. u can be an array."""
    return np.exp(-np.logaddexp(0.0, -np.asarray(u, dtype=float)))


@app.function
def dpo_loss(delta_w, delta_l, beta, eps):
    """Loss of one preference pair: -(1 - eps) log sigma(u) - eps log sigma(-u), u = beta (delta_w - delta_l).

    delta_w and delta_l are the log-probability shifts of the chosen and the rejected response against the reference.
    eps is the label smoothing: the weight of the reversed preference. eps = 0 gives Eq. (7) of arXiv 2305.18290.
    """
    u = beta * (np.asarray(delta_w, dtype=float) - delta_l)
    return (1.0 - eps) * np.logaddexp(0.0, -u) + eps * np.logaddexp(0.0, u)


@app.function
def dpo_grads(delta_w, delta_l, beta, eps):
    """(dL/d delta_w, dL/d delta_l) of dpo_loss. The second is the negative of the first.

    dL/d delta_w = beta (sigma(u) - (1 - eps)). For eps = 0 this is -beta sigma(-u).
    """
    u = beta * (np.asarray(delta_w, dtype=float) - delta_l)
    slope = beta * (eps * sigmoid(u) - (1.0 - eps) * sigmoid(-u))
    return slope, -slope


@app.function
def best_scaled_margin(eps):
    """The u = beta m with the lowest smoothed loss: log((1 - eps) / eps). It is infinite for eps = 0."""
    return math.inf if eps <= 0.0 else math.log((1.0 - eps) / eps)


@app.function
def cookbook_settings():
    """Defaults of DPOConfig in the cookbook, post_training_cookbook/dpo/config.py: beta and label_smoothing."""
    return {"beta": 0.1, "eps": 0.0}


@app.function
def softmax(z):
    """Probabilities exp(z_k) / sum_j exp(z_j), computed with the largest z at 0."""
    z = np.asarray(z, dtype=float)
    p = np.exp(z - z.max())
    return p / p.sum()


@app.function
def kl(p, q):
    """KL(p || q) = sum_i p_i log(p_i / q_i) in nats, with 0 log 0 = 0. p can hold one distribution in each row."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    return np.sum(np.where(p > 0.0, p * (np.log(np.where(p > 0.0, p, 1.0)) - np.log(q)), 0.0), axis=-1)


@app.function
def reference_policy():
    """pi_ref of the toy: the probabilities of three complete responses A, B and C before training."""
    return np.array([0.5, 0.3, 0.2])


@app.function
def optimal_policy(pi_ref, rewards, beta):
    """pi*(y) = pi_ref(y) exp(R(y) / beta) / Z. Eq. (4) of arXiv 2305.18290."""
    return softmax(np.log(pi_ref) + np.asarray(rewards, dtype=float) / beta)


@app.function
def objective(pi, pi_ref, rewards, beta):
    """J(pi) = E_pi[R] - beta KL(pi || pi_ref). Eq. (3) of arXiv 2305.18290 for one prompt."""
    return np.asarray(pi, dtype=float) @ np.asarray(rewards, dtype=float) - beta * kl(pi, pi_ref)


@app.function
def log_z(pi_ref, rewards, beta):
    """log Z = log sum_y pi_ref(y) exp(R(y) / beta), computed without overflow."""
    a = np.log(pi_ref) + np.asarray(rewards, dtype=float) / beta
    return float(a.max() + math.log(np.sum(np.exp(a - a.max()))))


@app.function
def frontier(pi_ref, rewards, betas):
    """(KL(pi* || pi_ref), E_pi*[R]) for each beta: the best average reward at each distance from the reference."""
    policies = np.array([optimal_policy(pi_ref, rewards, b) for b in betas])
    return kl(policies, pi_ref), policies @ np.asarray(rewards, dtype=float)


@app.function
def random_policies(n, seed=0):
    """n seeded policies over three responses, uniform on the triangle of all policies."""
    return np.random.default_rng(seed).dirichlet([1.0, 1.0, 1.0], size=n)


@app.function
def toy_model():
    """A model with two weights and four tokens, and one preference pair.

    The logits of a slot are theta_1 * features[0] + theta_2 * features[1] + bias[previous token].
    theta_1 moves "yes" against "no". theta_2 moves "end", the token that stops a response.
    Row 0 of the bias is the start of the response; row k + 1 follows token k.
    """
    return {
        "vocab": ("yes", "no", "maybe", "end"),
        "features": np.array([[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
        "bias": np.array([[0.5, 0.5, 0.0, -1.0], [-1.0, -1.0, 0.0, 1.0], [-1.0, -1.0, 1.0, 0.0], [-1.0, -1.0, -1.0, 1.5]]),
        "chosen": (0, 3),
        "rejected": (1, 2, 3),
        "theta_ref": (0.0, 0.0),
    }


@app.function
def slot_logprobs(theta, tokens):
    """l_t = log pi_theta(token t | tokens before it) for each token of one response of the toy model."""
    m = toy_model()
    out = []
    for t, y in enumerate(tokens):
        z = np.asarray(theta, dtype=float) @ m["features"] + m["bias"][tokens[t - 1] + 1 if t else 0]
        out.append(math.log(softmax(z)[y]))
    return np.array(out)


@app.function
def slot_slopes(theta, tokens):
    """d l_t / d theta, shape (tokens, 2): features of the token minus their mean under the model."""
    m = toy_model()
    out = []
    for t, y in enumerate(tokens):
        z = np.asarray(theta, dtype=float) @ m["features"] + m["bias"][tokens[t - 1] + 1 if t else 0]
        out.append(m["features"][:, y] - m["features"] @ softmax(z))
    return np.array(out)


@app.function
def pair_shifts(theta):
    """(Delta_w, Delta_l) of the toy pair: summed log-probabilities minus the same sums of the reference."""
    m = toy_model()
    return tuple(float(np.sum(slot_logprobs(theta, m[k]) - slot_logprobs(m["theta_ref"], m[k]))) for k in ("chosen", "rejected"))


@app.function
def pair_loss(theta, beta):
    """DPO loss of the toy pair as a function of the weights (eps = 0)."""
    return float(dpo_loss(*pair_shifts(theta), beta, 0.0))


@app.function
def two_pass(theta, beta, drift=0.0):
    """The two passes of a custom loss on the toy pair.

    Pass 1 at theta gives l_t. The loss code returns g_t = dL/dl_t. Pass 2 sums g_t dl_t/dtheta.
    `drift` moves theta_1 between the passes; 0 is the correct procedure.
    Returns one row for each slot, the gradient with respect to theta, and the two shifts.
    """
    m = toy_model()
    later = (theta[0] + drift, theta[1])
    shifts = pair_shifts(theta)
    rows, grad = [], np.zeros(2)
    for name, g in zip(("chosen", "rejected"), dpo_grads(*shifts, beta, 0.0)):
        now, ref = slot_logprobs(theta, m[name]), slot_logprobs(m["theta_ref"], m[name])
        for y, l, l_ref, slope in zip(m[name], now, ref, slot_slopes(later, m[name])):
            rows.append({"response": name, "token": m["vocab"][y], "l": float(l), "ref": float(l_ref),
                         "g": float(g), "slope": float(slope[0]), "part": float(g * slope[0])})
            grad = grad + float(g) * slope
    return {"rows": rows, "grad": grad, "shifts": shifts}


@app.function
def numeric_slope(f, x, h=1e-5):
    """Central difference (f(x + h) - f(x - h)) / (2 h)."""
    return (f(x + h) - f(x - h)) / (2.0 * h)


@app.function
def teach_back_case():
    """A training log for the teach-back question: the two mean shifts and beta."""
    return {"dw": -12.0, "dl": -30.0, "beta": 0.1}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What are $\\Delta_{w}$, $\\Delta_{l}$ and the margin m in DPO?",
         "$\\Delta_{w}$ = log pi($y_{w}$) - log $\\pi_{\\mathrm{ref}}$($y_{w}$), the shift of the chosen response. $\\Delta_{l}$ is the same for the "
         "rejected response. m = $\\Delta_{w}$ - $\\Delta_{l}$."),
        ("How does DPO turn the policy into a reward model?",
         "It sets the reward to beta log(pi / $\\pi_{\\mathrm{ref}}$). The Bradley-Terry model then gives P(chosen wins) = sigma(beta m), "
         "and the loss is the negative log of that probability."),
        ("What is dL/dDelta_w of the DPO loss without label smoothing, and what is its largest size?",
         "-beta sigma(-beta m). Its size is below beta. At m = 0 it is beta / 2, and it fades when the margin grows."),
        ("The margin grows and the loss falls. Is the chosen response now more probable than before training?",
         "Not always. Both responses can lose probability, if the rejected one loses more. Read the mean chosen shift too."),
        ("Which policy maximizes E[R] - beta KL(pi || $\\pi_{\\mathrm{ref}}$), and what does a larger beta do?",
         "pi* = $\\pi_{\\mathrm{ref}}$ exp(R / beta) / Z. A larger beta keeps pi* closer to the reference."),
        ("With label smoothing eps, where does the DPO loss have its minimum?",
         "At beta m = log((1 - eps) / eps). There sigma(beta m) = 1 - eps. Without smoothing the loss has no finite minimum."),
        ("Why does a custom loss need two forward passes?",
         "Pass 1 returns the log-probabilities $l_{t}$. Your code returns $g_{t}$ = dL/dl_t. Pass 2 runs the model again and "
         "backpropagates the sum of $g_{t}$ $l_{t}$ with $g_{t}$ constant."),
        ("When does the two-pass gradient equal the gradient of the loss?",
         "When the weights are the same in both passes. Then the sum of $g_{t}$ dl_t/dtheta is the chain rule."),
        ("Why is the preference accuracy 0 before the first update?",
         "The policy equals the reference, so every margin is 0. A tie counts as wrong."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Response log-probability is a token sum",
         "The log-probability of a response is the sum of the log-probabilities of its tokens, "
         "each given the tokens before it."),
        ("T2", "Bradley-Terry: sigmoid of reward gap",
         "The Bradley-Terry model sets the probability that a person prefers $y_{w}$ to $y_{l}$ to sigma(r($y_{w}$) - r($y_{l}$))."),
        ("T3", "Log never above its tangent",
         "For every positive number u, log u is at most u - 1. The two are equal only at u = 1."),
        ("T4", "Chain rule of derivatives",
         "The derivative of L($l_{1}$(theta), ..., $l_{T}$(theta)) by theta is the sum over t of dL/dl_t times dl_t/dtheta."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("L", "Loss: minus log sigmoid of margin", ["T2"]),
        ("O", "Best policy tilts the reference", ["T3"]),
        ("R", "Scaled margin equals reward gap", ["L", "O"]),
        ("G", "Two passes give the exact gradient", ["T1", "T4"]),
        ("D", "Train and read a DPO run", ["R", "G"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "pi = (1, 0) and $\\pi_{\\mathrm{ref}}$ = (0.5, 0.5). What is KL(pi || $\\pi_{\\mathrm{ref}}$)?",
         "0.69 nats", ["0.00 nats", "0.50 nats", "infinite"],
         r"$\mathrm{KL}(\pi \,\|\, \pi_{ref}) = 1 \cdot \log(1 / 0.5) = \log 2 = 0.69$ nats. The term with $\pi = 0$ adds 0. "
         r"The answer infinite mixes up the direction: $\mathrm{KL}(\pi_{ref} \,\|\, \pi)$ is the infinite one. "
         "The answer 0.50 subtracts probabilities instead of taking the log of their ratio. "
         "If this was new, read [Entropy, cross-entropy and KL divergence](../foundations/08_entropy_kl.py), section 2."),
        ("footing", "A response has two tokens with the probabilities 0.5 and 0.2. What is its log-probability?",
         "-2.30", ["-0.36", "-1.15"],
         r"The probabilities multiply, so the logs add: $\log 0.5 + \log 0.2 = \log 0.1 = -2.30$. "
         r"The answer -0.36 is $\log 0.7$: it adds the probabilities. The answer -1.15 takes the mean of the two logs. "
         "If this was new, read [Supervised fine-tuning](01_sft_masked_cross_entropy.py), section 1."),
        ("footing", "L depends on l, and l depends on theta. dL/dl = -0.5 and dl/dtheta = 2. What is dL/dtheta?",
         "-1", ["1.5", "-0.25", "2"],
         "The chain rule multiplies the two slopes: -0.5 x 2 = -1. The answer 1.5 adds them. "
         "The answer -0.25 divides them. "
         "If this was new, read [Supervised fine-tuning](01_sft_masked_cross_entropy.py), section 2."),
        (1, "The margin is m = 0 and beta = 0.1, without smoothing. How large is the pull on log pi($y_{w}$)?",
         "0.05", ["0.10", "0.00", "0.50"],
         r"The pull is $\beta\,\sigma(-\beta m) = 0.1 \cdot 0.5 = 0.05$. The answer 0.00 expects no pull at a tie. "
         r"But the loss falls fastest there. The answer 0.10 forgets the factor $\sigma(0) = 0.5$. The answer 0.50 forgets $\beta$."),
        (1, "A pair has $\\Delta_{w}$ = -10 and $\\Delta_{l}$ = -18. How does the preference accuracy count it?",
         "As correct", ["As wrong", "As a tie"],
         "The accuracy reads only the margin: m = -10 - (-18) = 8 > 0. "
         "Yet the chosen response lost probability. Its shift is -10. The loss equals the loss of the shifts 0 and -8."),
        (2, "All three rewards grow by 1. What happens to the best policy pi*?",
         "It stays where it is", ["It moves to the best response", "It moves to the reference"],
         "A common term in the rewards becomes a common factor $e^{1/\\beta}$. Z divides it out again. "
         "Only reward differences move pi*, as only margins move the DPO loss."),
        (2, "beta grows from 1 to 5, and the rewards stay. Where does pi* move?",
         "Closer to the reference", ["Closer to the best response", "It stays where it is"],
         "beta is the price of one nat of KL divergence. A higher price buys less distance from the reference. "
         "The answer \"closer to the best response\" holds when beta falls."),
        (3, "The chosen response has three tokens. Which $g_{t}$ does DPO return for them?",
         "The same gₜ for all three", ["Its own gₜ for each token", "A gₜ for the last token only"],
         r"$\Delta_w$ is a plain sum over the tokens (T1), so $\partial L / \partial l_t$ is the same for each of them. "
         "The sum holds every token, not only the last one."),
        (3, "The weights change between the two passes. What does the two-pass result give?",
         "A mix of two models", ["The gradient of the old model", "The gradient of the new model"],
         "The numbers $g_{t}$ come from the first pass, and the slopes from the second. "
         "The chain rule (T4) needs both at the same weights, so the sum matches neither model."),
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
def test_dpo_grads_match_finite_differences():
    rng = np.random.default_rng(0)
    for _ in range(200):
        dw, dl = rng.uniform(-20.0, 20.0, 2)
        beta, eps = rng.uniform(0.05, 1.0), rng.choice([0.0, 0.1, 0.4])
        gw, gl = dpo_grads(dw, dl, beta, eps)
        assert abs(gw - numeric_slope(lambda x: float(dpo_loss(x, dl, beta, eps)), dw)) < 1e-7
        assert abs(gl - numeric_slope(lambda x: float(dpo_loss(dw, x, beta, eps)), dl)) < 1e-7


@app.function
def test_loss_is_the_bradley_terry_likelihood():
    # Eq. (1) of the DPO paper gives the probability as a ratio of exponentials. Insert the reward beta log(pi / pi_ref)
    # plus any constant: the constant cancels. The loss must be the negative log of that ratio.
    rng = np.random.default_rng(1)
    for _ in range(100):
        pi, ref = rng.dirichlet(np.ones(3)), rng.dirichlet(np.ones(3))
        beta, constant = rng.uniform(0.1, 2.0), rng.uniform(-3.0, 3.0)
        power = (pi / ref) ** beta * math.exp(constant)
        likelihood = power[0] / (power[0] + power[1])
        loss = dpo_loss(math.log(pi[0] / ref[0]), math.log(pi[1] / ref[1]), beta, 0.0)
        assert abs(float(loss) + math.log(likelihood)) < 1e-10


@app.function
def test_smoothing_is_the_mean_loss_under_flipped_labels():
    # Flip the label of one pair with probability eps. A flipped pair swaps the two responses. The mean loss of
    # 200,000 seeded labels has a standard error below 0.0045 here (the two losses differ by 4, eps = 0.3).
    # The tolerance 0.04 is more than 8 standard errors, so a false failure has a probability below 1e-14.
    dw, dl, beta, eps = 3.0, -5.0, 0.5, 0.3
    flipped = np.random.default_rng(2).random(200_000) < eps
    straight, reversed_pair = float(dpo_loss(dw, dl, beta, 0.0)), float(dpo_loss(dl, dw, beta, 0.0))
    assert abs(float(np.mean(np.where(flipped, reversed_pair, straight))) - float(dpo_loss(dw, dl, beta, eps))) < 0.04


@app.function
def test_smoothed_loss_has_its_minimum_at_the_closed_form():
    margins = np.linspace(-80.0, 80.0, 1_600_001)
    for beta in (0.1, 0.5, 1.0):
        for eps in (0.02, 0.1, 0.4):
            found = margins[np.argmin(dpo_loss(margins, 0.0, beta, eps))]
            assert abs(beta * found - best_scaled_margin(eps)) < 1e-3
    # Without smoothing the loss falls over the whole range: no finite minimum.
    assert np.all(np.diff(dpo_loss(np.linspace(-80.0, 80.0, 1001), 0.0, 0.1, 0.0)) < 0.0)


@app.function
def test_no_policy_on_a_grid_beats_the_closed_form():
    # All policies over three responses with probabilities that are multiples of 1/250.
    n = 250
    grid = np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)]) / n
    ref = reference_policy()
    for rewards, beta in [((1.0, 0.0, 2.0), 1.0), ((-1.0, 2.0, 0.5), 2.5), ((0.3, 0.2, -2.0), 0.4)]:
        values = objective(grid, ref, rewards, beta)
        best = optimal_policy(ref, rewards, beta)
        top = float(objective(best, ref, rewards, beta))
        assert float(values.max()) <= top + 1e-12
        assert top - float(values.max()) < 1e-3
        assert np.max(np.abs(grid[np.argmax(values)] - best)) < 2.0 / n
        assert abs(top - beta * log_z(ref, rewards, beta)) < 1e-12


@app.function
def test_gradient_descent_on_pairs_reaches_the_closed_form():
    # Bradley-Terry people with the true rewards label every pair. A pair (i, j) says "i wins" with a share p, so its
    # mean loss is the smoothed loss with eps = 1 - p. Descent on the logits uses dpo_grads only, never pi*.
    ref = reference_policy()
    for rewards, beta in [((1.0, 0.0, 2.0), 1.0), ((-0.5, 1.0, 0.2), 0.5)]:
        z = np.log(ref)
        for _ in range(6000):
            shift = np.log(softmax(z)) - np.log(ref)
            push = np.zeros(3)
            for i, j in [(0, 1), (0, 2), (1, 2)]:
                wins = math.exp(rewards[i]) / (math.exp(rewards[i]) + math.exp(rewards[j]))
                gi, gj = dpo_grads(shift[i], shift[j], beta, 1.0 - wins)
                push[i] += gi
                push[j] += gj
            # d log pi_i / d z_k = 1[i = k] - pi_k, so dL/dz_k = push_k - pi_k sum(push).
            z = z - (push - softmax(z) * push.sum()) / beta**2
        assert np.max(np.abs(softmax(z) - optimal_policy(ref, rewards, beta))) < 1e-9


@app.function
def test_beta_is_the_slope_of_the_frontier():
    ref, rewards = reference_policy(), (1.0, 0.0, 2.0)
    for beta in (0.5, 1.0, 3.0):
        distance, reward = frontier(ref, rewards, [beta * 0.9999, beta * 1.0001])
        assert abs((reward[1] - reward[0]) / (distance[1] - distance[0]) - beta) < 1e-4 * beta


@app.function
def test_token_gradients_match_finite_differences():
    # Perturb one log-probability l_t of the toy pair at a time, as autograd sees it: the other l_t stay fixed.
    m, theta, beta, h = toy_model(), (0.6, -0.4), 0.8, 1e-6
    l = {k: slot_logprobs(theta, m[k]) for k in ("chosen", "rejected")}
    ref = {k: float(np.sum(slot_logprobs(m["theta_ref"], m[k]))) for k in l}
    numeric = []
    for k in l:
        for t in range(len(l[k])):
            ends = []
            for sign in (1.0, -1.0):
                moved = {n: v.copy() for n, v in l.items()}
                moved[k][t] += sign * h
                ends.append(-math.log(1.0 / (1.0 + math.exp(-beta * (
                    moved["chosen"].sum() - ref["chosen"] - moved["rejected"].sum() + ref["rejected"])))))
            numeric.append((ends[0] - ends[1]) / (2.0 * h))
    assert np.allclose(numeric, [row["g"] for row in two_pass(theta, beta)["rows"]], atol=1e-8)


@app.function
def test_two_passes_give_the_gradient_of_the_loss():
    rng = np.random.default_rng(3)
    for _ in range(50):
        theta, beta = tuple(rng.uniform(-3.0, 3.0, 2)), rng.uniform(0.1, 2.0)
        numeric = [numeric_slope(lambda x: pair_loss((x, theta[1]), beta), theta[0]),
                   numeric_slope(lambda x: pair_loss((theta[0], x), beta), theta[1])]
        assert np.allclose(two_pass(theta, beta)["grad"], numeric, atol=1e-8)


@app.function
def test_a_weight_change_between_the_passes_breaks_the_gradient():
    theta, beta = (0.6, -0.4), 1.0
    true = numeric_slope(lambda x: pair_loss((x, theta[1]), beta), theta[0])
    errors = [abs(two_pass(theta, beta, d)["grad"][0] - true) for d in (0.0, 0.01, 0.1, 1.0)]
    assert errors[0] < 1e-8 and errors[1] > 1e-5 and errors[1] < errors[2] < errors[3]


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Every check is exact arithmetic or a deterministic toy run: no false failure.
    # Footing: KL((1, 0) || (0.5, 0.5)) = log 2; log 0.5 + log 0.2 = -2.30 (not log 0.7 or the mean); chain rule -1.
    assert round(float(kl([1.0, 0.0], [0.5, 0.5])), 2) == 0.69 and abs(float(kl([1.0, 0.0], [0.5, 0.5])) - math.log(2.0)) < 1e-12
    assert round(math.log(0.5) + math.log(0.2), 2) == -2.30 and round(math.log(0.7), 2) == -0.36
    assert round((math.log(0.5) + math.log(0.2)) / 2.0, 2) == -1.15
    assert abs(numeric_slope(lambda t: -0.5 * (2.0 * t), 0.3) + 1.0) < 1e-9
    # Section 1: the pull at m = 0 is beta / 2 = 0.05; the shifts -10 and -18 give m = 8 > 0 and the loss of 0 and -8.
    assert abs(-float(dpo_grads(0.0, 0.0, 0.1, 0.0)[0]) - 0.05) < 1e-12
    assert -10.0 - (-18.0) == 8.0 and abs(float(dpo_loss(-10.0, -18.0, 0.1, 0.0)) - float(dpo_loss(0.0, -8.0, 0.1, 0.0))) < 1e-12
    # Section 2: rewards + 1 leave pi* in place; beta 1 -> 5 brings pi* closer to the reference.
    ref = reference_policy()
    assert np.allclose(optimal_policy(ref, (2.0, 1.0, 3.0), 1.0), optimal_policy(ref, (1.0, 0.0, 2.0), 1.0), atol=1e-12)
    near, far = (float(kl(optimal_policy(ref, (1.0, 0.0, 2.0), b), ref)) for b in (5.0, 1.0))
    assert 0.0 < near < far
    # Section 3: one g_t for all tokens of a response; a weight change between the passes matches neither model.
    rows = two_pass((0.6, -0.4), 1.0)["rows"]
    assert len({round(r["g"], 12) for r in rows if r["response"] == "chosen"}) == 1
    mixed = two_pass((0.6, -0.4), 1.0, 0.5)["grad"][0]
    for t1 in (0.6, 1.1):
        assert abs(mixed - numeric_slope(lambda x: pair_loss((x, -0.4), 1.0), t1)) > 1e-3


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
    # The chosen response is a target (data). The rejected response takes the color of an error (uncertainty).
    # beta is a temperature and eps a probability: both are weights. The policy and its weights theta are the state.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    return DATA, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # DPO: the preference margin and a custom loss in two passes

    Relative judgments of two answers are often easier to collect than expert answers (Rafailov et al. 2023, section 2).
    Direct preference optimization (DPO) trains a language model on such pairs of answers.
    It needs no separate reward model, and it takes no samples from the model during training.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The post-training lesson | [`reinforcement_learning/post_training/README.md`](../../reinforcement_learning/post_training/README.md) |
    | The built-in losses of the service in PyTorch. DPO is not one of them, so it needs section 3. | [`reinforcement_learning/post_training/losses.py`](../../reinforcement_learning/post_training/losses.py) |
    | KL divergence from first principles | [`interactive_math/foundations/08_entropy_kl.py`](../foundations/08_entropy_kl.py) |

    | Source on the web | Link |
    |:---|:---|
    | DPO loss of the Together Post-Training Cookbook | [`dpo/loss.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/dpo/loss.py) |
    | Its two-pass helper for a custom loss | [`custom_loss.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/custom_loss.py) |
    | Its training loop and its validation metrics | [`dpo/train.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/dpo/train.py) |
    | Documentation of the service | [DPO](https://docs.together.ai/docs/post-training/dpo), [custom loss functions](https://docs.together.ai/docs/post-training/custom-loss-functions), [monitoring](https://docs.together.ai/docs/post-training/monitoring) |
    | DPO paper: Rafailov et al. (2023) | [arXiv 2305.18290](https://arxiv.org/abs/2305.18290) |

    A token is a word or a piece of a word. A language model gives each possible next token a probability.
    The log-probability of a token is the natural logarithm of that probability.
    The log-probability of a complete response is the sum over its tokens.
    The policy $\pi_\theta(y \mid x)$ is the probability of the response $y$ to the prompt $x$, with the model weights $\theta$.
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
    ## 1. The preference margin

    People label pairs, not rewards. How can a loss learn from the single word "better"?
    The Bradley-Terry model (T2) turns a difference of two rewards into a preference probability.
    But DPO has no reward model, so it needs a reward that the policy itself provides.
    One preference pair holds a prompt $x$, a chosen response $y_w$ and a rejected response $y_l$.
    The reference policy $\pi_{ref}$ is a frozen copy of the model from before the training.
    DPO measures how far training moved each response away from this copy. Each log-probability is a sum over tokens (T1):

    $$\Delta_w = \log \frac{\pi_\theta(y_w \mid x)}{\pi_{ref}(y_w \mid x)}, \qquad
      \Delta_l = \log \frac{\pi_\theta(y_l \mid x)}{\pi_{ref}(y_l \mid x)}, \qquad m = \Delta_w - \Delta_l.$$

    The difference $m$ is the margin. The Bradley-Terry model
    says that a person prefers $y_w$ with probability $\sigma\big(r(y_w) - r(y_l)\big)$, where $\sigma(u) = 1/(1 + e^{-u})$.
    DPO uses the policy itself as the reward: $r(y) = \beta \log \big(\pi_\theta(y \mid x) / \pi_{ref}(y \mid x)\big)$.
    So the model predicts the label with probability $\sigma(\beta m)$. The loss is $-\log \sigma(\beta m)$.
    Label smoothing $\epsilon$ gives a small weight to the reversed preference, because some labels are wrong.

    Sources: Rafailov et al. (2023), Eq. (1) for Bradley-Terry and Eq. (7) for the loss; `make_dpo_loss` in the cookbook.
    The smoothed loss is Eq. (11) of [arXiv 2403.00409](https://arxiv.org/abs/2403.00409), there called conservative DPO.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    margin_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"m &= \note{nw}{\tangle{dw}} - \big(\note{nl}{\tangle{dl}}\big), \qquad u = \note{nb}{\tangle{beta}} \cdot m \\"
                r"L &= -\big(1 - \note{ne}{\tangle{eps}}\big) \log \sigma(u) - \tangle{eps} \log \sigma(-u)"
                r"\end{aligned}"
            ),
            parameters={
                "dw": {"value": 3.0, "min_value": -30, "max_value": 30, "step": 0.5, "digits": 1, "color": DATA},
                "dl": {"value": -5.0, "min_value": -30, "max_value": 30, "step": 0.5, "digits": 1, "color": UNCERTAINTY},
                "beta": {"value": 0.1, "min_value": 0.05, "max_value": 1, "step": 0.05, "digits": 2, "color": WEIGHT},
                "eps": {"value": 0.0, "min_value": 0, "max_value": 0.4, "step": 0.01, "digits": 2, "color": WEIGHT},
            },
            notes={
                "nw": r"$\Delta_w$: shift of the chosen response",
                "nl": r"$\Delta_l$: shift of the rejected response",
                "nb": r"$\beta$: scale of the margin",
                "ne": r"$\epsilon$: weight of the reversed label",
            },
            theme="light",
        )
    )
    return (margin_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, margin_widget, mo):
    _v, _v0 = margin_widget.values, margin_widget.committed_values
    margin_now = _v["dw"] - _v["dl"]
    loss_now = float(dpo_loss(_v["dw"], _v["dl"], _v["beta"], _v["eps"]))
    pull_w, pull_l = (-float(_g) for _g in dpo_grads(_v["dw"], _v["dl"], _v["beta"], _v["eps"]))
    _m = np.linspace(-60.0, 60.0, 241)
    _curve = lambda _s: [{"m": float(_x), "L": float(_y)} for _x, _y in zip(_m, dpo_loss(_m, 0.0, _s["beta"], _s["eps"]))]
    _best = best_scaled_margin(_v["eps"]) / _v["beta"]
    _minimum = [{"m": _best, "L": float(dpo_loss(_best, 0.0, _v["beta"], _v["eps"]))}] if _best <= 60.0 else []
    _half = 12.0
    _tangent = [{"m": margin_now + _d, "L": loss_now - pull_w * _d} for _d in (-_half, _half)]
    loss_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45,
            x: { domain: [-60, 60], label: "margin m" },
            y: { domain: [0, top], grid: true, label: "loss L" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX([0], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "m", y: "L", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "m", y: "L", stroke: "#246bce", strokeWidth: 2.5, clip: true }),
                Plot.line(tangent, { x: "m", y: "L", stroke: "#a23b78", strokeWidth: 2, clip: true }),
                Plot.dot(minimum, { x: "m", y: "L", stroke: "#222222", strokeWidth: 2, r: 6 }),
                Plot.dot(point, { x: "m", y: "L", fill: "#246bce", r: 5 }),
            ],
        })
        """,
        variables={"rows": _curve(_v), "before": _curve(_v0), "tangent": _tangent, "minimum": _minimum,
                   "point": [{"m": margin_now, "L": loss_now}], "top": 1.05 * float(dpo_loss(-60.0, 0.0, _v["beta"], _v["eps"]))},
        width=380,
        height=320,
    )
    # The plane of the two shifts. Every line parallel to the diagonal holds one margin, so one loss.
    _share = pull_w / _v["beta"]
    _line = [{"l": _x, "w": _x + margin_now} for _x in (max(-32.0, -32.0 - margin_now), min(32.0, 32.0 - margin_now))]
    plane_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45,
            x: { domain: [-32, 32], label: "shift of the rejected response" },
            y: { domain: [-32, 32], grid: true, label: "shift of the chosen response" },
            marks: [
                Plot.line([[-32, -32], [-32, 0], [0, 0]], { fill: "#b45b1b", fillOpacity: 0.18, stroke: "none" }),
                Plot.text([[31, -27]], { text: ["orange: both lose,\\nm is positive"], fill: "#8a4312", fontSize: 12, textAnchor: "end" }),
                Plot.ruleX([0], { stroke: "#444444" }),
                Plot.ruleY([0], { stroke: "#444444" }),
                Plot.line([[-32, -32], [32, 32]], { stroke: "#444444", strokeDasharray: "2,3" }),
                Plot.line(same, { x: "l", y: "w", stroke: "#246bce", strokeWidth: 2 }),
                Plot.arrow(push, { x1: "l1", y1: "w1", x2: "l2", y2: "w2", stroke: "#a23b78", strokeWidth: 2.5, headLength: 9, clip: true }),
                Plot.dot(point, { x: "l", y: "w", fill: "#246bce", r: 5 }),
            ],
        })
        """,
        variables={"same": _line, "point": [{"l": _v["dl"], "w": _v["dw"]}],
                   "push": [{"l1": _v["dl"], "w1": _v["dw"], "l2": _v["dl"] - 14.0 * _share, "w2": _v["dw"] + 14.0 * _share}]},
        width=360,
        height=320,
    )
    mo.vstack(
        [
            margin_widget,
            mo.hstack([loss_plot, plane_plot], justify="start", align="end", gap=1),
            mo.md(
                rf"""
                $m = {margin_now:.1f}$, $u = \beta m = {_v["beta"] * margin_now:.2f}$ and $L = {loss_now:.4f}$.
                Left: the loss over the margin. The magenta line is the slope at the dot. A black ring marks a finite minimum.
                Right: the two shifts. Every point on the blue line has the same margin and the same loss.
                The dotted diagonal is $m = 0$. The magenta arrow shows the push of one gradient step on the two shifts.
                In the orange triangle both responses lose probability, although the margin is positive.
                While you drag, the dashed gray curve keeps the loss curve from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return loss_now, margin_now, pull_l, pull_w


@app.cell(hide_code=True)
def _(loss_now, margin_now, margin_widget, mo, pull_l, pull_w):
    _v, _c = margin_widget.values, cookbook_settings()
    _u = _v["beta"] * margin_now
    if margin_now == 0.0:
        _case = "The margin is 0, as before the first update. This pair is a tie, and the accuracy counts a tie as wrong."
    elif margin_now < 0.0:
        _case = "The margin is negative. The policy moved towards the rejected response, and the accuracy counts this pair as wrong."
    elif _v["dw"] < 0.0:
        _case = (rf"The accuracy counts this pair as correct. But the chosen response is now $e^{{{_v['dw']:.1f}}}$ times as probable "
                 "as before the training. The rejected response only fell further.")
    else:
        _case = "The margin is positive, so the accuracy counts this pair as correct."
    _target = ""
    if _v["eps"] > 0.0:
        _target = (rf"With $\epsilon = {_v['eps']:.2f}$ the minimum lies at $\beta m = {best_scaled_margin(_v['eps']):.2f}$, "
                   rf"so at $m = {best_scaled_margin(_v['eps']) / _v['beta']:.1f}$. Beyond it, the loss pulls the margin back.")
    mo.md(rf"""
    **Analogy.** Two runners start together. The judge looks only at the distance between them.
    The leader also wins when both run backwards, if the other one runs backwards faster.

    **Do.** Predict first, then drag to check:

    1. Set $\Delta_w = 0$ and $\Delta_l = 0$. How large are the loss and the two pulls?
    2. Keep $m = 8$, but set $\Delta_w = -10$ and $\Delta_l = -18$. Does the loss change?
    3. Raise $\beta$ from 0.1 to 1 at $m = 8$. Does the pull grow or fade?
    4. Set $\epsilon = 0.1$. At which margin does the arrow turn around?

    **Observe.** The model predicts the label with probability $\sigma(u) = {float(sigmoid(_u)):.3f}$.
    Gradient descent pushes $\log \pi_\theta(y_w \mid x)$ with ${pull_w:+.4f}$ and $\log \pi_\theta(y_l \mid x)$ with ${pull_l:+.4f}$.
    The two pushes are equal and opposite. At $m = 0$ and $\epsilon = 0$ their size is $\beta / 2 = {_v["beta"] / 2.0:.3f}$.
    The loss there is $\log 2 = {math.log(2.0):.3f}$; now it is ${loss_now:.3f}$. {_case} {_target}
    The cookbook starts from $\beta = {_c["beta"]}$ and $\epsilon = {_c["eps"]:.0f}$.

    The validation of the cookbook logs four numbers. Read them together:

    | Pattern in the log | What happened |
    |:---|:---|
    | `val/preference_accuracy` is 0, and all three means are 0 | Step 0: the policy still equals the reference, so every pair ties. |
    | `val/mean_chosen_delta` > 0 and `val/mean_rejected_delta` < 0 | Both responses moved in the wanted direction. |
    | Both deltas are negative, and `val/mean_margin` grows | The loss falls, but the chosen responses lose probability. Read new samples of the model. |

    Pal et al. (2024) show in theory that DPO can do this, and they measure it: [arXiv 2402.13228](https://arxiv.org/abs/2402.13228).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_margin = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_margin])
    return (check_margin,)


@app.cell(hide_code=True)
def _(check_margin, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_margin.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The policy that DPO aims at

    Section 1 used $\beta \log(\pi_\theta/\pi_{ref})$ as a reward, without a reason. Why this form, and where does training end?
    Suppose that each response has a true reward $R(y)$. We want a high average reward, but we want to stay near the reference.
    The KL divergence measures how far a policy is from the reference, in nats. It is 0 only for equal policies (T3, third derivation).
    The number $\beta$ is the price of one nat:

    $$J(\pi) = \mathbb{E}_{y \sim \pi}[R(y)] - \beta\, \mathrm{KL}(\pi \,\|\, \pi_{ref}), \qquad
      \mathrm{KL}(\pi \,\|\, \pi_{ref}) = \sum_y \pi(y) \log\frac{\pi(y)}{\pi_{ref}(y)}.$$

    One policy maximizes $J$. It multiplies the reference by an exponential of the reward, and $Z$ makes the sum 1:

    $$\pi^*(y) = \frac{1}{Z}\, \pi_{ref}(y)\, e^{R(y)/\beta}
      \quad \Longrightarrow \quad \beta \log \frac{\pi^*(y)}{\pi_{ref}(y)} = R(y) - \beta \log Z.$$

    The right side is the reward minus a constant. The constant cancels in every margin.
    So at $\pi^*$ the scaled margin $\beta m$ of a pair equals its reward difference.
    That is why section 1 can use $\beta \log(\pi_\theta/\pi_{ref})$ as the reward.
    The toy model knows three complete responses A, B and C, with $\pi_{ref} = (0.5,\ 0.3,\ 0.2)$.
    Sources: Rafailov et al. (2023), Eqs. (3) and (4), with the derivation in appendix A.1.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, WEIGHT, mo):
    _reward = {"min_value": -3, "max_value": 3, "step": 0.1, "digits": 1, "color": DATA}
    target_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"R &= \big(\note{na}{\tangle{ra}},\ \ \note{nb}{\tangle{rb}},\ \ \note{nc}{\tangle{rc}}\big) \\"
                r"\pi^*(y) &= \frac{1}{Z}\, \pi_{ref}(y)\, \exp\!\Big(\frac{R(y)}{\note{nt}{\tangle{beta}}}\Big)"
                r"\end{aligned}"
            ),
            parameters={
                "ra": {"value": 1.0, **_reward},
                "rb": {"value": 0.0, **_reward},
                "rc": {"value": 2.0, **_reward},
                "beta": {"value": 1.0, "min_value": 0.1, "max_value": 5, "step": 0.1, "digits": 1, "color": WEIGHT},
            },
            notes={
                "na": "reward of A",
                "nb": "reward of B",
                "nc": "reward of C",
                "nt": r"$\beta$: price of leaving the reference",
            },
            theme="light",
        )
    )
    return (target_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, target_widget):
    _v = target_widget.values
    _ref = reference_policy()
    target_rewards = (_v["ra"], _v["rb"], _v["rc"])
    target_policy = optimal_policy(_ref, target_rewards, _v["beta"])
    _bars = [{"y": _n, "p": float(_p), "policy": _k}
             for _k, _pi in (("reference", _ref), ("best policy", target_policy)) for _n, _p in zip("ABC", _pi)]
    policy_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginBottom: 35,
            color: { legend: true, domain: ["reference", "best policy"], range: ["#888888", "#246bce"] },
            fx: { label: "response", domain: ["A", "B", "C"] },
            x: { axis: null, domain: ["reference", "best policy"] },
            y: { domain: [0, 1.05], grid: true, label: "probability" },
            marks: [
                Plot.barY(bars, { fx: "y", x: "policy", y: "p", fill: "policy" }),
                Plot.text(bars, { fx: "y", x: "policy", y: "p", text: d => d.p.toFixed(2), dy: -7, fontSize: 12 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"bars": _bars},
        width=340,
        height=300,
    )
    _cloud = random_policies(400)
    _dots = [{"kl": float(_k), "r": float(_r)} for _k, _r in zip(kl(_cloud, _ref), _cloud @ np.asarray(target_rewards))]
    _far, _high = frontier(_ref, target_rewards, np.geomspace(0.02, 200.0, 160))
    target_kl, target_reward = float(kl(target_policy, _ref)), float(target_policy @ np.asarray(target_rewards))
    _lo, _hi = min(target_rewards) - 0.2, max(target_rewards) + 0.2
    frontier_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45,
            x: { domain: [0, 1.75], label: "KL from the reference (nats)" },
            y: { domain: [lo, hi], grid: true, label: "average reward" },
            marks: [
                Plot.dot(cloud, { x: "kl", y: "r", fill: "#888888", fillOpacity: 0.5, r: 2 }),
                Plot.line(edge, { x: "kl", y: "r", stroke: "#222222", strokeWidth: 2 }),
                Plot.line(price, { x: "kl", y: "r", stroke: "#a23b78", strokeWidth: 2, clip: true }),
                Plot.dot(point, { x: "kl", y: "r", fill: "#246bce", r: 6 }),
            ],
        })
        """,
        variables={"cloud": _dots, "edge": [{"kl": float(_a), "r": float(_b)} for _a, _b in zip(_far, _high)],
                   "price": [{"kl": _x, "r": target_reward + _v["beta"] * (_x - target_kl)} for _x in (0.0, 1.75)],
                   "point": [{"kl": target_kl, "r": target_reward}], "lo": _lo, "hi": _hi},
        width=400,
        height=300,
    )
    mo.vstack(
        [
            target_widget,
            mo.hstack([policy_plot, frontier_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the reference (gray) and the best policy $\pi^*$ (blue).
                Right: each gray dot is one random policy. No policy lies above the black curve.
                The black curve joins the best policies of all values of $\beta$. The blue dot is $\pi^*$ for your $\beta$.
                The magenta line has the slope $\beta$. It touches the curve at the blue dot.
                """
            ),
        ],
        gap=0.6,
    )
    return target_kl, target_policy, target_reward, target_rewards


@app.cell(hide_code=True)
def _(mo, target_kl, target_policy, target_reward, target_rewards, target_widget):
    _b, _ref = target_widget.values["beta"], reference_policy()
    _shift = np.log(target_policy) - np.log(_ref)
    _gap = target_rewards[2] - target_rewards[0]
    _value = target_reward - _b * target_kl
    _start = float(objective(_ref, _ref, target_rewards, _b))
    mo.md(rf"""
    **Analogy.** The reference is your home, and the reward is the pay in other towns. $\beta$ is the fare for each kilometer.
    A high fare keeps you near home. A low fare lets you move to the town with the best pay.

    **Do.** Predict first, then drag to check:

    1. Raise $\beta$ to 5, then lower it to 0.1. Which policy appears at each end?
    2. Set the rewards to 2, 1 and 3. They all grew by 1. Does $\pi^*$ move?
    3. Set the rewards to 2, 0 and 4 and $\beta$ to 2. You doubled all four numbers. Does $\pi^*$ move?

    **Observe.** Compare C with A. The scaled margin is $\beta(\Delta_C - \Delta_A) = {_b * (_shift[2] - _shift[0]):.3f}$.
    The reward difference is $R_C - R_A = {_gap:.3f}$. The two numbers agree, whatever you drag.
    A Bradley-Terry person prefers C to A with probability ${float(sigmoid(_gap)):.3f}$.
    The best policy reaches the average reward ${target_reward:.3f}$ at a KL of ${target_kl:.3f}$ nats.
    So $J(\pi^*) = {_value:.3f}$, and the reference itself has $J(\pi_{{ref}}) = {_start:.3f}$.
    The gain is never negative, because the reference is one of the policies to choose from.

    A real run sees pairs and no rewards. If people follow the Bradley-Terry model, the loss over many labels still points at $\pi^*$.
    A pair with $R_w - R_l = \log\frac{{1 - \epsilon}}{{\epsilon}}$ gets the reversed label in a share $\epsilon$ of all cases.
    Its best scaled margin is the same number as the minimum under label smoothing in section 1.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_target = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_target])
    return (check_target,)


@app.cell(hide_code=True)
def _(check_target, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_target.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. A custom loss in two passes

    Sections 1 and 2 give the loss. But the service computes gradients only on its own GPUs.
    How can a loss in your own process train the model there?
    The trainer is the copy of the model that gets gradients. It runs on remote GPUs. Your loss runs in your own process.
    DPO needs no generator, the copy of the model that samples. The documentation describes four steps for a custom loss:

    | Step | Where it runs | What it returns |
    |:---|:---|:---|
    | `forward` | trainer | $l_t$: the log-probability of each target token. It stores no gradient. |
    | Your loss | your process | $g_t = \partial L / \partial l_t$: one number for each token |
    | `custom_forward_backward` | trainer | It runs the model again and backpropagates $\sum_t g_t\, l_t$ with $g_t$ constant. |
    | `optim_step` | trainer | It changes the weights. |

    The chain rule (T4) says that this is enough. The loss depends on the weights only through the numbers $l_t$:

    $$\frac{\partial L}{\partial \theta} = \sum_t \frac{\partial L}{\partial l_t}\, \frac{\partial l_t}{\partial \theta}
      = \sum_t g_t\, \frac{\partial l_t}{\partial \theta}.$$

    The toy model has two weights and four tokens. The chosen response is "yes end". The rejected response is "no maybe end".
    $\theta_1$ moves "yes" against "no", and $\theta_2$ moves "end". The reference has $\theta = (0, 0)$.
    The number $d$ moves $\theta_1$ between the passes. A correct loop has $d = 0$.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    pass_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"g_t &= \partial L / \partial l_t \quad \text{at } \theta = \big(\note{n1}{\tangle{t1}},\ \note{n2}{\tangle{t2}}\big),"
                r"\ \ \beta = \note{nb}{\tangle{beta}} \\"
                r"\widehat{\nabla L} &= \textstyle\sum_t g_t\, \partial l_t / \partial \theta \quad \text{at } \theta + \big(\note{nd}{\tangle{d}},\ 0\big)"
                r"\end{aligned}"
            ),
            parameters={
                "t1": {"value": -0.5, "min_value": -3, "max_value": 3, "step": 0.1, "digits": 1, "color": STATE},
                "t2": {"value": -0.4, "min_value": -3, "max_value": 3, "step": 0.1, "digits": 1, "color": STATE},
                "beta": {"value": 1.0, "min_value": 0.1, "max_value": 2, "step": 0.1, "digits": 1, "color": WEIGHT},
                "d": {"value": 0.0, "min_value": -2, "max_value": 2, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            },
            notes={
                "n1": '"yes" against "no"',
                "n2": 'weight of "end"',
                "nb": "scale of the margin",
                "nd": "$d$: weight change between the passes",
            },
            theme="light",
        )
    )
    return (pass_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pass_widget):
    _v = pass_widget.values
    _theta = (_v["t1"], _v["t2"])
    passes = two_pass(_theta, _v["beta"], _v["d"])
    true_slope = numeric_slope(lambda _x: pair_loss((_x, _v["t2"]), _v["beta"]), _v["t1"])
    _l = pair_loss(_theta, _v["beta"])
    _xs = np.linspace(-4.5, 4.5, 181)
    _line = lambda _s: [{"x": _v["t1"] + _d, "L": _l + _s * _d} for _d in (-1.5, 1.5)]
    _curve = [{"x": float(_x), "L": pair_loss((_x, _v["t2"]), _v["beta"])} for _x in _xs]
    slope_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45,
            x: { domain: [-4.5, 4.5], label: "weight θ₁" },
            y: { domain: [0, top], grid: true, label: "loss L" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(rows, { x: "x", y: "L", stroke: "#246bce", strokeWidth: 2.5 }),
                Plot.line(truth, { x: "x", y: "L", stroke: "#444444", strokeWidth: 1.5, strokeDasharray: "4,4", clip: true }),
                Plot.line(passes, { x: "x", y: "L", stroke: "#a23b78", strokeWidth: 2.5, strokeOpacity: 0.8, clip: true }),
                Plot.dot(point, { x: "x", y: "L", fill: "#246bce", r: 5 }),
            ],
        })
        """,
        variables={"rows": _curve, "truth": _line(true_slope), "passes": _line(float(passes["grad"][0])),
                   "point": [{"x": _v["t1"], "L": _l}], "top": 1.1 * max(_r["L"] for _r in _curve)},
        width=360,
        height=300,
    )
    _rows = "\n".join(
        f"| {_r['response']} | {_r['token']} | {_r['l']:.3f} | {_r['ref']:.3f} | {_r['g']:+.3f} | {_r['slope']:+.3f} | {_r['part']:+.3f} |"
        for _r in passes["rows"])
    _table = mo.md(
        "| response | token | $l_t$ | $l_t$ of $\\pi_{ref}$ | $g_t$ | $\\partial l_t/\\partial\\theta_1$ | product |\n"
        "|:---|:---|---:|---:|---:|---:|---:|\n" + _rows
        + f"\n| | | | | | **sum** | **{float(passes['grad'][0]):+.3f}** |"
    )
    mo.vstack(
        [
            pass_widget,
            mo.hstack([slope_plot, _table], justify="start", align="center", gap=1.5),
            mo.md(
                r"""
                Left: the loss over $\theta_1$ (blue). The magenta line has the slope of the two-pass gradient.
                The dashed gray line has the true slope, from a central difference of the loss.
                Right: one row for each token. The sum of the products is the magenta slope.
                """
            ),
        ],
        gap=0.6,
    )
    return passes, true_slope


@app.cell(hide_code=True)
def _(mo, pass_widget, passes, true_slope):
    _v = pass_widget.values
    _dw, _dl = passes["shifts"]
    _g = float(passes["grad"][0])
    _m = _dw - _dl
    _correct = "correct" if _m > 1e-12 else "wrong"
    if abs(_v["d"]) < 1e-9:
        _verdict = "The weights did not change between the passes, so the two numbers agree."
    else:
        _verdict = (rf"The weights changed by $d = {_v['d']:+.1f}$ between the passes, so the result is off by ${_g - true_slope:+.4f}$. "
                    "It mixes $g_t$ from one model with slopes from another.")
    mo.md(rf"""
    **Analogy.** A cook sends one spoon of each dish to a critic by mail. The critic returns one number for each dish.
    The cook can use these numbers only if the recipes did not change in the meantime.

    **Do.** Predict first, then drag to check:

    1. Compare $g_t$ inside one response. Why is it the same number for every token?
    2. Set $\theta_1 = 0$ and $\theta_2 = 0$, the reference. What are the margin and the preference accuracy?
    3. Set $d = -2$. Is the magenta line still parallel to the dashed line with the true slope?

    **Observe.** The shifts are $\Delta_w = {_dw:.3f}$ and $\Delta_l = {_dl:.3f}$, so $m = {_m:.3f}$.
    The accuracy counts this pair as {_correct}.
    Two passes give $\partial L/\partial\theta_1 = {_g:+.4f}$. A central difference of the loss gives ${true_slope:+.4f}$. {_verdict}
    Each $\Delta$ is a plain sum over tokens (T1). So DPO gives one $g_t$ to all tokens of a response.
    Both responses hold the token "end". The chosen response pushes it up, and the rejected response pushes it down.

    A built-in loss needs one forward pass and one backward pass. A custom loss needs a second forward pass.
    `forward` returns 0 at every position with weight 0, for example in the prompt.
    Divide a mean by the sum of the weights and not by the length of the row.
    Source: the documentation on [loss functions](https://docs.together.ai/docs/post-training/loss-functions) and
    [custom loss functions](https://docs.together.ai/docs/post-training/custom-loss-functions).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_passes = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_passes])
    return (check_passes,)


@app.cell(hide_code=True)
def _(check_passes, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_passes.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Derivations
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the pull on the two responses": mo.md(r"""
            Why differentiate by $u$? The loss depends on the two shifts only through $u$.
            Write $u = \beta(\Delta_w - \Delta_l)$. The logistic function has the slope $\sigma'(u) = \sigma(u)\,\sigma(-u)$.
            So $\frac{d}{du}\big[-\log\sigma(u)\big] = -\sigma(-u)$ and $\frac{d}{du}\big[-\log\sigma(-u)\big] = \sigma(u)$.
            The smoothed loss adds them with the weights $1 - \epsilon$ and $\epsilon$:

            $$\frac{dL}{du} = -(1 - \epsilon)\,\sigma(-u) + \epsilon\,\sigma(u) = \sigma(u) - (1 - \epsilon).$$

            The last step uses $\sigma(-u) = 1 - \sigma(u)$. Why the chain rule (T4)? The shifts reach the loss only through $u$.
            The chain rule gives the factor $\beta$ for $\Delta_w$ and $-\beta$ for $\Delta_l$:

            $$\frac{\partial L}{\partial \Delta_w} = \beta\big(\sigma(u) - 1 + \epsilon\big) = -\frac{\partial L}{\partial \Delta_l}.$$

            For $\epsilon = 0$ this is $-\beta\,\sigma(-\beta m)$. The reference is constant, so
            $\partial L/\partial \log\pi_\theta(y_w \mid x)$ is the same number.
            The loss holds $\Delta_w$ and $\Delta_l$ only as a difference. Add the same number to both, and nothing changes.
            Tests: `test_dpo_grads_match_finite_differences`, `test_loss_is_the_bradley_terry_likelihood`.
            """),
            "Derivation: the finite optimum under label smoothing": mo.md(r"""
            Why look for a zero slope? Without smoothing, the slope never vanishes. With smoothing it can.
            Set $dL/du = \sigma(u) - (1 - \epsilon) = 0$. Then $\sigma(u) = 1 - \epsilon$. Solve $1/(1 + e^{-u}) = 1 - \epsilon$ for $u$:

            $$e^{-u} = \frac{\epsilon}{1 - \epsilon} \quad \Longrightarrow \quad \beta m = \log\frac{1 - \epsilon}{\epsilon}.$$

            The second derivative is $\sigma(u)\,\sigma(-u) > 0$. So the loss is convex in $u$, and this is its only minimum.
            For $\epsilon = 0$ the slope $-\sigma(-u)$ is negative everywhere. The loss falls forever, and only the pull fades.
            The weights $1 - \epsilon$ and $\epsilon$ are the mean over labels that are wrong with probability $\epsilon$.
            Tests: `test_smoothed_loss_has_its_minimum_at_the_closed_form`, `test_smoothing_is_the_mean_loss_under_flipped_labels`.
            """),
            "Derivation: the best policy for a reward and a price": mo.md(r"""
            Why solve for the reward? Then $J$ becomes a distance to $\pi^*$, and a distance has a clear minimum.
            Take $\pi^*(y) = \pi_{ref}(y)\,e^{R(y)/\beta}/Z$ and solve it for the reward: $R(y) = \beta\log\frac{\pi^*(y)}{\pi_{ref}(y)} + \beta\log Z$.
            Insert this into $J(\pi)$. The two terms with $\log\pi_{ref}$ cancel:

            $$J(\pi) = \mathbb{E}_{\pi}\Big[\beta\log\frac{\pi^*}{\pi_{ref}} + \beta\log Z - \beta\log\frac{\pi}{\pi_{ref}}\Big]
              = \beta\log Z - \beta\,\mathrm{KL}(\pi \,\|\, \pi^*).$$

            Why is a KL divergence never negative? T3 with $u = \pi^*(y)/\pi(y)$ gives $-\mathrm{KL}(\pi \,\|\, \pi^*) \le \sum_y (\pi^*(y) - \pi(y)) = 0$.
            So a KL divergence is never negative, and it is 0 only for $\pi = \pi^*$. So $\pi^*$ is the only maximum, with $J(\pi^*) = \beta\log Z$.
            Take any small change of the policy at $\pi^*$. $J$ does not change to first order, so $d\,\mathbb{E}[R] = \beta\, d\,\mathrm{KL}$.
            That is the slope of the magenta line on the frontier.

            Why does training on pairs find $\pi^*$? Take many Bradley-Terry labels (T2) for one pair. The first response wins with the share $\sigma(R_1 - R_2)$.
            The mean loss is the smoothed loss with $1 - \epsilon = \sigma(R_1 - R_2)$. Its minimum is $\beta m = R_1 - R_2$.
            $\pi^*$ reaches this minimum for every pair at the same time.
            A real model shares weights between responses, so it can miss this point.
            Tests: `test_no_policy_on_a_grid_beats_the_closed_form`, `test_gradient_descent_on_pairs_reaches_the_closed_form`,
            `test_beta_is_the_slope_of_the_frontier`.
            """),
            "Derivation: why the two passes are exact": mo.md(r"""
            Why a helper function? The trainer can only backpropagate a weighted sum of log-probabilities.
            The loss is a function of the numbers $l_1, \dots, l_T$, and each $l_t$ is a function of the weights $\theta$.
            Define the helper $H(\theta) = \sum_t g_t\, l_t(\theta)$ with constant numbers $g_t$. Its gradient is $\sum_t g_t\, \partial l_t/\partial\theta$.
            Why choose these $g_t$? The chain rule (T4) needs the slopes of $L$ at the same weights.
            Choose $g_t = \partial L/\partial l_t$ at the weights $\theta_0$ of the first pass. Then at $\theta_0$

            $$\nabla H(\theta_0) = \sum_t \frac{\partial L}{\partial l_t}\bigg|_{\theta_0} \frac{\partial l_t}{\partial\theta}\bigg|_{\theta_0} = \nabla L(\theta_0).$$

            $H$ and $L$ have different values and the same gradient at $\theta_0$. Only there: $g_t$ itself changes with $\theta$.
            So `optim_step` must not run between `forward` and `custom_forward_backward`.
            Random layers such as dropout would also give two different models in the two passes.

            For a token $y$ of the toy model, $\partial l_t/\partial\theta_j = f_j(y) - \sum_k p_k f_j(k)$.
            Here $f_j$ is the input that multiplies $\theta_j$, and $p_k$ is the probability of token $k$.
            Tests: `test_token_gradients_match_finite_differences`, `test_two_passes_give_the_gradient_of_the_loss`,
            `test_a_weight_change_between_the_passes_breaks_the_gradient`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = teach_back_case()
    _m = _c["dw"] - _c["dl"]
    _loss = float(dpo_loss(_c["dw"], _c["dl"], _c["beta"], 0.0))
    _pull = -float(dpo_grads(_c["dw"], _c["dl"], _c["beta"], 0.0)[0])
    mo.vstack(
        [
            mo.md(rf"""
            ## 5. Teach back

            **Teach back.** Assume that every pair of a run has $\Delta_w = {_c["dw"]:.0f}$ and $\Delta_l = {_c["dl"]:.0f}$, with $\beta = {_c["beta"]}$.
            Did the loss fall since step 0? What is the preference accuracy? Would you ship this model?
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    The margin is $m = {_m:.0f}$, so $\beta m = {_c["beta"] * _m:.1f}$.
                    The loss fell from $\log 2 = {math.log(2.0):.3f}$ to ${_loss:.3f}$. Every margin is positive, so the accuracy is 1.
                    But each chosen response is now $e^{{{_c["dw"]:.0f}}}$ times as probable as before.
                    The probability went to other texts, and the loss says nothing about them.
                    So read samples of the model before you trust the accuracy.
                    The pull is still ${_pull:.4f}$, or {100.0 * _pull / (_c["beta"] / 2.0):.0f} % of its start value, so the margin keeps growing.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the accuracy surprised you, reread section 1 and the table of log patterns.
            If you cannot explain $\beta$, reread section 2 and drag $\beta$ to both ends.
            Then read `_eval_preference_accuracy` in
            [`dpo/train.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/dpo/train.py).
            It compares the two shifts with a strict `>`, so a tie is not correct.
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
