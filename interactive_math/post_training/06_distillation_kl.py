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
def softmax(z):
    """Probabilities exp(z_k) / sum_j exp(z_j), computed with the largest z at 0."""
    z = np.asarray(z, dtype=float)
    p = np.exp(z - z.max())
    return p / p.sum()


@app.function
def kl(p, q):
    """KL(p || q) = sum_k p_k log(p_k / q_k) in nats, over the last axis. 0 log 0 counts 0; q must be positive."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    return np.sum(np.where(p > 0.0, p * (np.log(np.where(p > 0.0, p, 1.0)) - np.log(q)), 0.0), axis=-1)


@app.function
def entropy(p):
    """H(p) = -sum_k p_k log p_k in nats, for positive p."""
    p = np.asarray(p, dtype=float)
    return float(-np.sum(p * np.log(p)))


@app.function
def token_line():
    """The 41 tokens of section 1 as numbers on a line from -8 to 8. A real vocabulary has no such order."""
    return np.linspace(-8.0, 8.0, 41)


@app.function
def bell(mu, sd):
    """A one-mode distribution over token_line(): weights exp(-(x - mu)^2 / (2 sd^2)), normalized to 1."""
    return softmax(-0.5 * ((token_line() - mu) / sd) ** 2)


@app.function
def teacher_shape():
    """Position and spread of the two modes of the teacher in section 1."""
    return {"left": -2.0, "right": 2.0, "sd": 0.6}


@app.function
def two_mode_teacher(w):
    """T = w * (left mode) + (1 - w) * (right mode)."""
    s = teacher_shape()
    return w * bell(s["left"], s["sd"]) + (1.0 - w) * bell(s["right"], s["sd"])


@app.function
def student_grid():
    """Every setting of the student sliders of section 1: centers mu and spreads sd."""
    return np.round(np.linspace(-4.0, 4.0, 81), 1), np.round(np.linspace(0.4, 3.2, 29), 1)


@app.function
def student_table():
    """All students of student_grid() as one array of shape (centers, spreads, tokens)."""
    mus, sds = student_grid()
    z = -0.5 * ((token_line() - mus[:, None, None]) / sds[None, :, None]) ** 2
    p = np.exp(z - z.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


@app.function
def best_student(teacher, direction):
    """(mu, sd, KL) of the slider setting with the lowest KL. direction: "forward" KL(T||S) or "reverse" KL(S||T)."""
    mus, sds = student_grid()
    table = student_table()
    values = kl(teacher, table) if direction == "forward" else kl(table, teacher)
    i, j = np.unravel_index(int(np.argmin(values)), values.shape)
    return float(mus[i]), float(sds[j]), float(values[i, j])


@app.function
def token_advantages(student_logp, teacher_logp, coef, clip):
    """A_t = coef (log T(x_t) - log S(x_t)) for each sampled token, clipped to [-clip, clip]. clip = None: no clip.

    The same signal as token_advantages in post_training_cookbook/mopd/distill.py of the cookbook.
    """
    a = coef * (np.asarray(teacher_logp, dtype=float) - np.asarray(student_logp, dtype=float))
    return a if clip is None else np.clip(a, -clip, clip)


@app.function
def reverse_kl_grad(student_logits, teacher_probs):
    """d KL(S || T) / d z for S = softmax(z): S_k (log(S_k / T_k) - KL(S || T)). The entries add up to 0."""
    s = softmax(student_logits)
    log_ratio = np.log(s) - np.log(np.asarray(teacher_probs, dtype=float))
    return s * (log_ratio - np.sum(s * log_ratio))


@app.function
def missing_term(student_logits, later_kl):
    """The part of the gradient that the per-token signal leaves out: S_k (K_k - sum_j S_j K_j).

    later_kl[k] = K_k is the expected reverse KL of all later positions after token k.
    """
    s, later = softmax(student_logits), np.asarray(later_kl, dtype=float)
    return s * (later - np.sum(s * later))


@app.function
def toy_teacher_logits():
    """Logits of the teacher over the three tokens of section 2. T = softmax(2, 1, 0)."""
    return (2.0, 1.0, 0.0)


@app.function
def clip_domains():
    """Student and teacher probabilities over four tokens, for the two domains of section 3.

    Domain 1 has a teacher close to the student. In domain 2 the teacher almost never uses token 4.
    """
    student = np.array([0.55, 0.25, 0.15, 0.05])
    return {
        "domain 1": (student, np.array([0.50, 0.28, 0.16, 0.06])),
        "domain 2": (student, np.array([0.62, 0.28, 0.0999, 0.0001])),
    }


@app.function
def mean_abs_advantage(student, teacher, clip):
    """E_S |A|: the mean size of the per-token signal over tokens that the student samples."""
    return float(np.sum(student * np.abs(token_advantages(np.log(student), np.log(teacher), 1.0, clip))))


@app.function
def domain_shares(lengths, sizes):
    """Share of each domain in a sum over tokens: n_d a_d / sum_j n_j a_j, with one answer per domain.

    lengths: tokens per answer. sizes: mean size of one token's contribution; all 1 gives the share of the tokens.
    """
    mass = np.asarray(lengths, dtype=float) * np.asarray(sizes, dtype=float)
    return mass / mass.sum()


@app.function
def cookbook_clip():
    """advantage_clip of MOPDConfig in the cookbook, post_training_cookbook/mopd/config.py."""
    return 5.0


@app.function
def numeric_gradient(f, x, h=1e-6):
    """Central differences of f at the point x, one entry at a time."""
    x = np.asarray(x, dtype=float)
    steps = np.eye(x.size) * h
    return np.array([(f(x + s) - f(x - s)) / (2.0 * h) for s in steps])


@app.function
def two_token_policies(seed):
    """Seeded logits of a student and a teacher over sequences of two tokens, three choices each.

    first: shape (3,). second: shape (3, 3), one row of logits for each first token.
    """
    rng = np.random.default_rng(seed)
    return {who: {"first": rng.normal(0.0, 1.0, 3), "second": rng.normal(0.0, 1.0, (3, 3))} for who in ("student", "teacher")}


@app.function
def sequence_probs(first, second):
    """Probabilities of all nine sequences of two tokens, shape (3, 3)."""
    return np.array([softmax(first)[a] * softmax(second[a]) for a in range(3)])


@app.function
def teach_back_case():
    """One sampled token for the teach-back question: log-probabilities of the student and the teacher, and the clip."""
    return {"student": -0.7, "teacher": -9.2, "clip": 5.0}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Cross-entropy on teacher samples minimizes which KL divergence?",
         "The forward KL, KL(T || S). The loss is H(T) + KL(T || S), and the entropy H(T) does not depend on the student."),
        ("A teacher has two modes and the student only one. Where do the two KL directions put the student?",
         "Forward KL: over both modes, also in the gap between them. Reverse KL: on one mode, with a KL near log(1/w) "
         "for a mode of weight w."),
        ("What is the per-token signal $A_{t}$ of on-policy distillation?",
         "$A_{t}$ = log T($x_{t}$) - log S($x_{t}$) for a token $x_{t}$ that the student sampled. Its mean under the student is -KL(S || T)."),
        ("Why is the policy gradient with the advantage $A_{t}$ a descent on the reverse KL of one position?",
         "grad KL(S || T) = $E_{S}$[(log S - log T) grad log S], because $E_{S}$[grad log S] = 0. That is -$E_{S}$[A grad log S]."),
        ("What does the per-token signal leave out?",
         "A token also changes the later positions. The full gradient adds $S_{k}$ ($K_{k}$ - mean K), where $K_{k}$ is the reverse KL "
         "that follows token k."),
        ("Why does the forward KL have no such missing term?",
         "The teacher writes the sequences, so their probabilities do not depend on the student's weights."),
        ("The advantage is clipped to [-c, c]. What stays and what changes?",
         "S = T still gives 0 for every token, and each sign stays. The mean is no longer -KL, and rare tokens that the "
         "teacher finds very unlikely lose weight."),
        ("The loss sums over tokens. Domain 1 writes 800 tokens per answer and domain 2 writes 100. What follows?",
         "Domain 1 holds 8/9 of the tokens, so it gets most of the update if the signals have equal size. "
         "A mean over each answer would give both domains the same weight."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "KL: mean log ratio",
         r"$\mathrm{KL}(P \,\Vert\, Q)$ is the mean of $\log P(x) - \log Q(x)$ over tokens $x$ drawn from $P$."),
        ("T2", "Probabilities add up to 1",
         "At one position, the probabilities of all tokens add up to 1."),
        ("T3", "Log of a product: a sum",
         "The log of a product is the sum of the logs of its factors."),
        ("T4", "Gradient of S: S times score",
         "For every positive probability S(x), the gradient of S(x) is S(x) times the gradient of log S(x)."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("D", "Forward covers, reverse picks one", ["T1", "T3"]),
        ("G", "Token signal: one-position gradient", ["T1", "T2", "T4"]),
        ("M", "Signal misses later positions", ["G", "T3"]),
        ("C", "Clip keeps the teacher target", ["G", "T2"]),
        ("R", "Distill a student, read its log", ["D", "M", "C"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "P = (0.5, 0.5) and Q = (0.9, 0.1). Which value is larger?",
         "KL(P || Q)", ["KL(Q || P)", "Neither, the two are equal"],
         r"$\mathrm{KL}(P \,\|\, Q) = 0.51$ nats and $\mathrm{KL}(Q \,\|\, P) = 0.37$ nats. "
         "The KL divergence is not symmetric: the first argument decides whose tokens the mean runs over (T1). "
         "If this was new, read [Entropy, cross-entropy and KL divergence](../foundations/08_entropy_kl.py), section 2."),
        ("footing", "Tokens x come from T. What is the mean of -log S(x)?",
         "H(T) + KL(T || S)", ["KL(T || S)", "H(S) + KL(S || T)"],
         r"The mean is the cross-entropy: $H(T) + \mathrm{KL}(T \,\|\, S)$. "
         "The answer KL(T || S) forgets the entropy of the teacher, the floor that no student goes below. "
         "If this was new, read [Entropy, cross-entropy and KL divergence](../foundations/08_entropy_kl.py), section 2."),
        ("footing", "Tokens x come from S. What is the mean of the gradient of log S(x)?",
         "0", ["1", "The gradient of the entropy of S"],
         r"$\mathbb{E}_S[\nabla \log S] = \sum_x \nabla S(x) = \nabla 1 = 0$ (T2, T4). "
         "This zero mean makes a baseline free in a policy gradient. "
         "If this was new, read [Policy gradient](../rl/06_policy_gradient.py), section 2."),
        (1, "The teacher has two modes, and the student is one bell. Where does the best forward-KL student sit?",
         "Between the two modes", ["On the heavier mode", "On the lighter mode"],
         "The forward KL averages over teacher tokens (T1). A teacher token where the student is near 0 costs a lot. "
         "So the student covers both modes and copies their mean. The heavier mode is the answer of the reverse KL."),
        (1, "The heavier mode of the teacher has the weight 0.6. What reverse KL does the best one-mode student reach?",
         "0.51 nats", ["0.40 nats", "0.00 nats", "0.92 nats"],
         r"On one mode the teacher is about $0.6\,S$, so the KL is about $\log(1/0.6) = 0.51$ nats. "
         "The answer 0.40 is the missing weight, not its log. The answer 0.92 sits on the lighter mode."),
        (2, "The student gives a sampled token the probability 0.1, and the teacher gives it 0.4. What is its signal?",
         "+1.39", ["-1.39", "+0.30", "+4.00"],
         r"$A_t = \log 0.4 - \log 0.1 = \log 4 = +1.39$. The teacher likes the token more, so the sign is positive. "
         "The answer -1.39 swaps the two models. The answer 0.30 subtracts the probabilities, not their logs."),
        (2, "The student equals the teacher here, but token 1 leads to a later error. What does the per-token signal do to token 1?",
         "It leaves token 1 alone", ["It pushes token 1 down", "It pushes token 1 up"],
         r"$S = T$ gives $A_k = 0$ for every token, so the signal is silent. "
         r"The full gradient would push token 1 down. That is the left-out part $S_k(K_k - \bar K)$."),
        (3, "A raw signal is -9.0, and the clip is c = 5. Which signal enters the loss?",
         "-5.0", ["-9.0", "0.0", "+5.0"],
         "The clip limits each signal to the range from -5 to 5 and keeps its sign. "
         "The answer 0.0 drops the token, but the clip keeps it at the edge of the range."),
        (3, "Domain 1 answers have 800 tokens, and domain 2 answers have 100. Signals have equal size. "
         "What share of the summed loss does domain 1 hold?",
         "89 %", ["50 %", "11 %"],
         "A sum over tokens gives domain 1 the share 800 / 900 = 89 %. "
         "The answer 50 % holds only for a mean over each answer first."),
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
def test_sampled_cross_entropy_is_entropy_plus_forward_kl():
    # Sample 400,000 tokens from the teacher and average -log S. The standard error comes from the same samples.
    # The tolerance is 6 standard errors, so a false failure has a probability near 2e-9 for each of the 3 cases.
    rng = np.random.default_rng(0)
    for w, mu, sd in [(0.5, 0.0, 2.0), (0.2, 1.5, 1.2), (0.8, -1.0, 1.6)]:
        teacher, student = two_mode_teacher(w), bell(mu, sd)
        losses = -np.log(student)[rng.choice(teacher.size, size=400_000, p=teacher)]
        error = float(losses.std()) / math.sqrt(losses.size)
        assert abs(float(losses.mean()) - entropy(teacher) - float(kl(teacher, student))) < 6.0 * error


@app.function
def test_forward_minimum_matches_the_moments_of_the_teacher():
    # The best bell for the forward KL copies the mean and the variance of the teacher. The search over the slider
    # grid never uses the moments. It must land within one slider step of them.
    s = teacher_shape()
    for w in (0.3, 0.5, 0.8):
        mean = w * s["left"] + (1.0 - w) * s["right"]
        spread = math.sqrt(s["sd"] ** 2 + w * (1.0 - w) * (s["right"] - s["left"]) ** 2)
        mu, sd, _ = best_student(two_mode_teacher(w), "forward")
        assert abs(mu - mean) < 0.1 and abs(sd - spread) < 0.1


@app.function
def test_reverse_minimum_sits_on_the_heavier_mode():
    s = teacher_shape()
    for w, center in [(0.2, s["right"]), (0.35, s["right"]), (0.7, s["left"])]:
        mu, sd, value = best_student(two_mode_teacher(w), "reverse")
        assert abs(mu - center) < 0.11 and abs(sd - s["sd"]) < 0.11
        # On one mode, T is close to (weight of the mode) * S. So KL(S || T) is close to -log(weight).
        assert abs(value + math.log(max(w, 1.0 - w))) < 0.01


@app.function
def test_reverse_kl_grad_matches_finite_differences():
    rng = np.random.default_rng(1)
    for _ in range(100):
        z, teacher = rng.normal(0.0, 1.5, 5), rng.dirichlet(np.ones(5)) * 0.95 + 0.01
        numeric = numeric_gradient(lambda x: float(kl(softmax(x), teacher)), z)
        assert np.allclose(reverse_kl_grad(z, teacher), numeric, atol=1e-7)


@app.function
def test_policy_gradient_with_the_signal_is_descent_on_the_reverse_kl():
    # Enumerate the tokens: E_S[A grad log S], with grad log S from finite differences of the log-probability.
    # The closed form -reverse_kl_grad must agree, and E_S[A] must be -KL(S || T).
    rng = np.random.default_rng(2)
    for _ in range(50):
        z, teacher = rng.normal(0.0, 1.0, 4), rng.dirichlet(np.ones(4)) * 0.96 + 0.01
        s = softmax(z)
        a = token_advantages(np.log(s), np.log(teacher), 1.0, None)
        scores = [numeric_gradient(lambda x, k=k: math.log(softmax(x)[k]), z) for k in range(4)]
        policy_gradient = sum(s[k] * a[k] * scores[k] for k in range(4))
        assert np.allclose(policy_gradient, -reverse_kl_grad(z, teacher), atol=1e-7)
        assert abs(sum(s[k] * a[k] for k in range(4)) + float(kl(s, teacher))) < 1e-12


@app.function
def test_two_token_enumeration_shows_the_missing_term():
    # All nine sequences: the reverse KL of the whole sequence, and its finite differences in the first logits.
    for seed in range(20):
        p = two_token_policies(seed)
        s, t = p["student"], p["teacher"]
        teacher = sequence_probs(t["first"], t["second"])
        sequence_kl = lambda z: float(kl(sequence_probs(z, s["second"]).ravel(), teacher.ravel()))
        numeric = numeric_gradient(sequence_kl, s["first"])
        later = [float(kl(softmax(s["second"][a]), softmax(t["second"][a]))) for a in range(3)]
        signal = reverse_kl_grad(s["first"], softmax(t["first"]))
        assert np.allclose(signal + missing_term(s["first"], later), numeric, atol=1e-7)
        assert np.max(np.abs(signal - numeric)) > 1e-3
        # The second position has no later position. Its exact gradient is S(a) times the one-position gradient.
        for a in range(3):
            def moved(z, a=a):
                second = s["second"].copy()
                second[a] = z
                return float(kl(sequence_probs(s["first"], second).ravel(), teacher.ravel()))
            exact = softmax(s["first"])[a] * reverse_kl_grad(s["second"][a], softmax(t["second"][a]))
            assert np.allclose(numeric_gradient(moved, s["second"][a]), exact, atol=1e-7)


@app.function
def test_the_forward_kl_has_no_missing_term():
    # Forward KL of the two-token sequence: its gradient in the first logits is S - T of the first position alone.
    for seed in range(20):
        p = two_token_policies(seed)
        s, t = p["student"], p["teacher"]
        teacher = sequence_probs(t["first"], t["second"])
        numeric = numeric_gradient(lambda z: float(kl(teacher.ravel(), sequence_probs(z, s["second"]).ravel())), s["first"])
        assert np.allclose(numeric, softmax(s["first"]) - softmax(t["first"]), atol=1e-7)


@app.function
def test_the_clipped_signal_rests_only_at_the_teacher():
    # Follow the expected clipped push from seeded students. Every run must end at S = T, also for a small clip.
    rng = np.random.default_rng(3)
    for clip in (0.2, 1.0, 5.0):
        for _ in range(5):
            teacher = rng.dirichlet(np.ones(4)) * 0.8 + 0.05
            z = rng.normal(0.0, 1.5, 4)
            for _ in range(4000):
                s = softmax(z)
                a = token_advantages(np.log(s), np.log(teacher), 1.0, clip)
                z = z + 2.0 * s * (a - np.sum(s * a))
            assert np.max(np.abs(softmax(z) - teacher)) < 1e-4


@app.function
def test_shares_match_sampled_answers():
    # Sample 16,000 answers of each domain, token by token, and add up |A| as a summed loss does.
    # |A| in domain 2 has the mean 0.47 and the spread 1.32, so its sum over 320,000 tokens has a relative standard
    # error of 0.5 %. The share then has a standard error below 0.0015. The tolerance 0.012 is 8 standard errors:
    # a false failure has a probability below 1e-14.
    rng = np.random.default_rng(4)
    lengths, answers = (80, 20), 16_000
    for clip in (None, 1.0):
        mass = []
        for n, (student, teacher) in zip(lengths, clip_domains().values()):
            tokens = rng.choice(4, size=n * answers, p=student)
            mass.append(sum(abs(float(x)) * c for x, c in zip(
                token_advantages(np.log(student), np.log(teacher), 1.0, clip), np.bincount(tokens, minlength=4))))
        sizes = [mean_abs_advantage(s, t, clip) for s, t in clip_domains().values()]
        assert abs(mass[0] / sum(mass) - domain_shares(lengths, sizes)[0]) < 0.012


@app.function
def test_token_advantages_on_known_numbers():
    # The teacher halves, keeps, doubles and nearly removes the student's probability. log 2 is the textbook value.
    student, teacher = np.array([0.5, 0.2, 0.1, 0.2]), np.array([0.25, 0.2, 0.2, 0.2 * math.exp(-9.0)])
    raw = token_advantages(np.log(student), np.log(teacher), 1.0, None)
    assert np.allclose(raw, [-0.6931471805599453, 0.0, 0.6931471805599453, -9.0], atol=1e-12)
    assert np.allclose(token_advantages(np.log(student), np.log(teacher), 2.0, 5.0),
                       [-1.3862943611198906, 0.0, 1.3862943611198906, -5.0], atol=1e-12)


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards(). Every check is deterministic, so no check can fail by chance.
    # Footing: the two KL directions 0.51 and 0.37; cross-entropy = H(T) + KL(T || S); the score has mean 0.
    assert round(float(kl([0.5, 0.5], [0.9, 0.1])), 2) == 0.51 and round(float(kl([0.9, 0.1], [0.5, 0.5])), 2) == 0.37
    teacher, student = two_mode_teacher(0.3), bell(0.5, 1.4)
    assert abs(float(np.sum(teacher * -np.log(student))) - entropy(teacher) - float(kl(teacher, student))) < 1e-12
    z = np.array([0.3, -1.0, 0.8])
    scores = [numeric_gradient(lambda x, k=k: math.log(softmax(x)[k]), z) for k in range(3)]
    assert np.allclose(sum(softmax(z)[k] * scores[k] for k in range(3)), 0.0, atol=1e-8)
    # Section 1 (teacher weight 0.4 on the left mode): the forward student sits between the modes,
    # the reverse student on the heavier right mode with a KL of log(1/0.6) = 0.51; the lighter mode gives 0.92.
    mu_forward, _, _ = best_student(two_mode_teacher(0.4), "forward")
    mu_reverse, _, value = best_student(two_mode_teacher(0.4), "reverse")
    assert -1.0 < mu_forward < 1.0 and mu_reverse == teacher_shape()["right"] and round(value, 2) == 0.51
    assert round(math.log(1.0 / 0.4), 2) == 0.92
    # Section 2: the signal log 0.4 - log 0.1 = +1.39; at S = T the signal is silent, the full gradient pushes token 1 down.
    assert round(float(token_advantages([math.log(0.1)], [math.log(0.4)], 1.0, None)[0]), 2) == 1.39
    z = np.array(toy_teacher_logits())
    push = -reverse_kl_grad(z, softmax(z))
    assert np.max(np.abs(push)) < 1e-12 and (push - missing_term(z, (1.0, 0.0, 0.0)))[0] < -0.1
    # Section 3: the clip turns -9.0 into -5.0; 800 against 100 tokens gives domain 1 the share 8/9 = 89 %.
    assert float(token_advantages([0.0], [-9.0], 1.0, cookbook_clip())[0]) == -5.0
    assert round(100.0 * float(domain_shares((800, 100), (1.0, 1.0))[0])) == 89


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
    # The teacher is the target (data). The student is the policy (state). A later KL is an error (uncertainty).
    # The clip is a threshold and n a length: both are model numbers. The weight of a mode is a probability.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Distillation: forward KL, reverse KL and the per-token teacher signal

    Distillation trains one model, the student, to behave like another model, the teacher.
    A small student can learn from a large teacher, and one student can learn from several experts.
    Two choices decide the result: who writes the training text, and which error the loss measures.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The post-training lesson | [`reinforcement_learning/post_training/README.md`](../../reinforcement_learning/post_training/README.md) |
    | Cross-entropy and importance sampling, the two losses of this notebook | [`reinforcement_learning/post_training/losses.py`](../../reinforcement_learning/post_training/losses.py) |
    | Entropy and KL divergence from first principles | [`interactive_math/foundations/08_entropy_kl.py`](../foundations/08_entropy_kl.py) |

    | Source on the web | Link |
    |:---|:---|
    | Together Post-Training Cookbook: per-token signal of on-policy distillation | [`mopd/distill.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/mopd/distill.py) |
    | Its training loop with several teachers | [`mopd/train.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/mopd/train.py) |
    | Its training on text that the teacher wrote | [`distillation/train.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/distillation/train.py) |
    | Generalized knowledge distillation: Agarwal et al. (2023) | [arXiv 2306.13649](https://arxiv.org/abs/2306.13649) |
    | MiniLLM, reverse KL by policy gradient: Gu et al. (2023) | [arXiv 2306.08543](https://arxiv.org/abs/2306.08543) |
    | MOPD, several teachers and one student: Ma et al. (2026) | [arXiv 2606.30406](https://arxiv.org/abs/2606.30406) |

    A token is a word or a piece of a word. A completion is the list of tokens that a model writes after a prompt.
    At each position a model gives every possible next token a probability. Its natural logarithm is the log-probability.
    $T(x)$ is the probability of token $x$ under the teacher, and $S(x)$ is the probability under the student.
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
    ## 1. Two directions of the KL divergence

    The student must copy the teacher. So the loss needs one number for the distance between two distributions.
    The KL divergence (T1) gives that number. But it averages over the tokens of one model, so it has two directions:

    $$\mathrm{KL}(T \,\|\, S) = \sum_x T(x) \log\frac{T(x)}{S(x)}, \qquad
      \mathrm{KL}(S \,\|\, T) = \sum_x S(x) \log\frac{S(x)}{T(x)}.$$

    The first one is the forward KL. It averages over tokens that the teacher writes.
    The second one is the reverse KL. It averages over tokens that the student writes.
    Both are 0 only for $S = T$. With the natural logarithm, the unit is the nat.

    In off-policy distillation the teacher writes the text, and the student trains with cross-entropy.
    The mean loss is $H(T) + \mathrm{KL}(T \,\|\, S)$ (T3, first derivation). The entropy $H(T)$ does not depend on the student, so training lowers the forward KL.
    In on-policy distillation the student writes the text, and the teacher scores it.
    Then both directions are possible if the code sees all probabilities of both models.
    Agarwal et al. (2023) define on-policy distillation with the forward KL at each position, and they also test the reverse KL.
    The cookbook sees only the log-probability of the sampled token, and section 2 shows why this fits the reverse KL.

    The toy has 41 tokens on a line. The teacher likes two groups of tokens. The student can form only one group.
    Sources: Agarwal et al. (2023), section 2 and Figure A.16; Gu et al. (2023), section 2.1 and Figure 2.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    shape_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"T &= \note{nw}{\tangle{w}} \cdot \mathcal{N}(-2,\ 0.6^2) + (1 - \tangle{w}) \cdot \mathcal{N}(2,\ 0.6^2) \\"
                r"S &= \mathcal{N}\big(\note{nm}{\tangle{mu}},\ \note{ns}{\tangle{sd}}^2\big)"
                r"\end{aligned}"
            ),
            parameters={
                "w": {"value": 0.4, "min_value": 0.05, "max_value": 0.95, "step": 0.05, "digits": 2, "color": WEIGHT},
                "mu": {"value": 0.5, "min_value": -4, "max_value": 4, "step": 0.1, "digits": 1, "color": STATE},
                "sd": {"value": 1.0, "min_value": 0.4, "max_value": 3.2, "step": 0.1, "digits": 1, "color": STATE},
            },
            notes={
                "nw": "teacher weight of the left mode",
                "nm": r"$\mu$: center of the student",
                "ns": r"$\sigma$: spread of the student",
            },
            theme="light",
        )
    )
    return (shape_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, shape_widget):
    _v, _x = shape_widget.values, token_line()
    shape_teacher, shape_student = two_mode_teacher(_v["w"]), bell(_v["mu"], _v["sd"])
    best_forward, best_reverse = best_student(shape_teacher, "forward"), best_student(shape_teacher, "reverse")
    _names = ["student S", "best for forward KL", "best for reverse KL"]
    _lines = []
    for _name, _p in zip(_names, (shape_student, bell(*best_forward[:2]), bell(*best_reverse[:2]))):
        _lines += [{"x": float(_a), "p": float(_b), "curve": _name} for _a, _b in zip(_x, _p)]
    shape_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45,
            color: { legend: true, domain: names, range: ["#246bce", "#b45b1b", "#6f5cbd"] },
            x: { domain: [-6, 6], label: "token (its place on the line)" },
            y: { domain: [0, 0.42], grid: true, label: "probability" },
            marks: [
                Plot.rectY(teacher, { x1: "x1", x2: "x2", y: "p", fill: "#147a68", fillOpacity: 0.35, clip: true }),
                Plot.ruleY([0]),
                Plot.line(lines.filter(d => d.curve !== names[0]), { x: "x", y: "p", stroke: "curve", strokeWidth: 1.5, strokeDasharray: "5,3", clip: true }),
                Plot.line(lines.filter(d => d.curve === names[0]), { x: "x", y: "p", stroke: "curve", strokeWidth: 3, clip: true }),
            ],
        })
        """,
        variables={"teacher": [{"x1": float(_a) - 0.17, "x2": float(_a) + 0.17, "p": float(_b)} for _a, _b in zip(_x, shape_teacher)],
                   "lines": _lines, "names": _names},
        width=400,
        height=310,
    )
    _mus, _sds = student_grid()
    _row = student_table()[:, int(np.argmin(np.abs(_sds - _v["sd"])))]
    _forward_row, _reverse_row = kl(shape_teacher, _row), kl(_row, shape_teacher)
    # A narrow student has a high forward KL everywhere. The axis grows so that the lowest point stays in view.
    _top = max(4.0, math.ceil(1.6 * float(_forward_row.min())))
    _curves = [{"mu": float(_m), "kl": float(_k), "curve": _c}
               for _c, _values in (("forward KL(T‖S)", _forward_row), ("reverse KL(S‖T)", _reverse_row))
               for _m, _k in zip(_mus, _values)]
    forward_now, reverse_now = float(kl(shape_teacher, shape_student)), float(kl(shape_student, shape_teacher))
    _points = [{"mu": _v["mu"], "kl": min(_k, _top), "curve": _c, "on": _k <= _top}
               for _c, _k in (("forward KL(T‖S)", forward_now), ("reverse KL(S‖T)", reverse_now))]
    direction_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45,
            color: { legend: true, domain: ["forward KL(T‖S)", "reverse KL(S‖T)"], range: ["#b45b1b", "#6f5cbd"] },
            x: { domain: [-4, 4], label: "center μ of the student" },
            y: { domain: [0, top], grid: true, label: "KL in nats, at your σ" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(curves, { x: "mu", y: "kl", stroke: "curve", strokeWidth: 2.5, clip: true }),
                Plot.dot(points.filter(d => d.on), { x: "mu", y: "kl", fill: "curve", r: 5 }),
                Plot.dot(points.filter(d => !d.on), { x: "mu", y: "kl", stroke: "curve", strokeWidth: 2.5, fill: "white", r: 5 }),
            ],
        })
        """,
        variables={"curves": _curves, "points": _points, "top": _top},
        width=370,
        height=310,
    )
    _off = " A hollow dot marks a value above the axis." if max(forward_now, reverse_now) > _top else ""
    mo.vstack(
        [
            shape_widget,
            mo.hstack([shape_plot, direction_plot], justify="start", align="end", gap=1),
            mo.md(
                rf"""
                Left: the teacher (teal bars) and your student (blue line).
                The dashed lines are the best students for each direction, from a search over all slider settings.
                Right: both KL values while only $\mu$ moves. The dots are your student.{_off}
                """
            ),
        ],
        gap=0.6,
    )
    return best_forward, best_reverse, forward_now, reverse_now, shape_student, shape_teacher


@app.cell(hide_code=True)
def _(best_forward, best_reverse, forward_now, mo, reverse_now, shape_student, shape_teacher, shape_widget):
    _w = shape_widget.values["w"]
    _gap = np.abs(token_line()) < 0.9
    _heavy = max(_w, 1.0 - _w)
    _side = ("The two modes have equal weight, so both are equally good for the reverse KL. The search shows one of them."
             if abs(_w - 0.5) < 1e-9 else f"The best reverse student sits on the {'left' if _w > 0.5 else 'right'} mode, the heavier one.")
    _best_gap = float(bell(*best_forward[:2])[_gap].sum())
    mo.md(rf"""
    **Analogy.** A teacher knows two songs, and a student can learn one tune.
    The forward KL counts every note of the teacher that the student leaves out. So the student plays an average of both songs.
    The reverse KL counts only notes that the teacher never plays. So the student learns one song well.

    **Do.** Predict first, then drag to check:

    1. Set $\sigma = 0.6$ and drag $\mu$ from $-2$ to 2. Which curve has two valleys?
    2. Find the lowest forward KL by hand. Where does the student put most of its tokens?
    3. Move $w$ from 0.4 to 0.6. Which dashed student jumps, and which one only shifts?

    **Observe.** Your student has a forward KL of ${forward_now:.3f}$ and a reverse KL of ${reverse_now:.3f}$ nats.
    The cross-entropy on teacher samples is $H(T) + \mathrm{{KL}}(T\,\|\,S) = {entropy(shape_teacher):.3f} + {forward_now:.3f} = {entropy(shape_teacher) + forward_now:.3f}$.
    So the cross-entropy does not go to 0, even for a perfect student. Its floor is $H(T)$.

    | Best student for | $\mu$ | $\sigma$ | KL in nats | What it does |
    |:---|---:|---:|---:|:---|
    | forward KL | {best_forward[0]:.1f} | {best_forward[1]:.1f} | {best_forward[2]:.3f} | It covers both modes and copies the mean and the spread of the teacher. |
    | reverse KL | {best_reverse[0]:.1f} | {best_reverse[1]:.1f} | {best_reverse[2]:.3f} | It takes one mode and ignores the other. |

    The gap $|x| < 0.9$ gets ${100.0 * float(shape_teacher[_gap].sum()):.1f}$ % of the tokens of the teacher.
    The best forward student puts ${100.0 * _best_gap:.1f}$ % there, and yours puts ${100.0 * float(shape_student[_gap].sum()):.1f}$ %.
    The teacher rarely writes these tokens.
    {_side} Its KL is close to $\log(1/{_heavy:.2f}) = {math.log(1.0 / _heavy):.3f}$.
    A student that can form every distribution reaches $S = T$ in both directions. The choice matters when it cannot.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_directions = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_directions])
    return (check_directions,)


@app.cell(hide_code=True)
def _(check_directions, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_directions.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. One signal for each token

    Section 1 needs every probability of both models at each position. The cookbook gets less from the teacher.
    It gets one log-probability for each token that the student sampled. Can one number per token still give a gradient?

    The generator is the copy of the student that samples. The trainer is the copy that gets gradients.
    The generator writes a completion, and the teacher reports its own log-probability for each of these tokens.
    The cookbook turns the two numbers into one advantage for each token $x_t$.
    An advantage is the weight of a token in the loss.
    A positive advantage raises the probability of the token, and a negative one lowers it.

    $$A_t = \log T(x_t) - \log S(x_t).$$

    A positive $A_t$ says: the teacher likes this token more than the student does. Its mean over student samples is $-\mathrm{KL}(S \,\|\, T)$.
    The built-in importance-sampling loss is $-r_t A_t$, with the ratio $r_t$ of the trainer's probability to the generator's probability.
    While both copies hold the same weights, $r_t = 1$, and the gradient of the loss is $-A_t \nabla \log S(x_t)$.
    For one position, the mean of this gradient is exactly the gradient of the reverse KL (T4, second derivation):

    $$\nabla\, \mathrm{KL}(S \,\|\, T) = \mathbb{E}_{x \sim S}\big[(\log S(x) - \log T(x))\, \nabla \log S(x)\big].$$

    A completion has many positions, and a token also decides which positions come next.
    Let $K_k$ be the reverse KL that still follows after token $k$. The full gradient holds a second part that depends on $K_k$.
    The per-token signal leaves this part out. Ma et al. (2026) also use the per-token form, Eqs. (2) and (3).
    Gu et al. (2023), Eq. (2), keep the second part: they add up the signals of all later tokens.

    The toy has three tokens and a teacher $T = \mathrm{softmax}(2, 1, 0)$. Only token 1 leads to a later error $K_1$.
    The softmax turns three scores, the logits $z_k$, into probabilities that add up to 1.
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, UNCERTAINTY, mo):
    signal_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"S &= \operatorname{softmax}\big(\note{n1}{\tangle{z1}},\ \note{n2}{\tangle{z2}},\ 0\big), \quad A_k = \log T_k - \log S_k \\"
                r"-\frac{\partial\, \mathrm{KL}}{\partial z_k} &= S_k\big(A_k - \bar A\big) - S_k\big(K_k - \bar K\big), \quad K_1 = \note{nk}{\tangle{k1}}"
                r"\end{aligned}"
            ),
            parameters={
                "z1": {"value": 0.5, "min_value": -3, "max_value": 4, "step": 0.1, "digits": 1, "color": STATE},
                "z2": {"value": 1.5, "min_value": -3, "max_value": 4, "step": 0.1, "digits": 1, "color": STATE},
                "k1": {"value": 0.5, "min_value": 0, "max_value": 3, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            },
            notes={
                "n1": "student logit of token 1",
                "n2": "student logit of token 2",
                "nk": "KL that follows token 1",
            },
            theme="light",
        )
    )
    return (signal_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, signal_widget):
    _v = signal_widget.values
    _z = (_v["z1"], _v["z2"], 0.0)
    signal_s, signal_t = softmax(_z), softmax(toy_teacher_logits())
    signal_a = token_advantages(np.log(signal_s), np.log(signal_t), 1.0, None)
    signal_push = -reverse_kl_grad(_z, signal_t)
    signal_full = signal_push - missing_term(_z, (_v["k1"], 0.0, 0.0))
    _tokens = ["token 1", "token 2", "token 3"]
    _bars = [{"token": _n, "p": float(_p), "who": _who} for _who, _ps in (("student S", signal_s), ("teacher T", signal_t))
             for _n, _p in zip(_tokens, _ps)]
    _labels = [{"token": _n, "p": float(max(_a, _b)), "text": f"A = {_c:+.2f}"}
               for _n, _a, _b, _c in zip(_tokens, signal_s, signal_t, signal_a)]
    probability_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 35,
            color: { legend: true, domain: ["student S", "teacher T"], range: ["#246bce", "#147a68"] },
            fx: { label: null, domain: tokens },
            x: { axis: null, domain: ["student S", "teacher T"] },
            y: { domain: [0, 1.1], grid: true, label: "probability" },
            marks: [
                Plot.barY(bars, { fx: "token", x: "who", y: "p", fill: "who" }),
                Plot.text(labels, { fx: "token", y: "p", text: "text", dy: -10, fontSize: 13, frameAnchor: "bottom" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"bars": _bars, "labels": _labels, "tokens": _tokens},
        width=380,
        height=300,
    )
    _pushes = [{"token": _n, "g": float(_g), "part": _part} for _part, _gs in (("per-token signal", signal_push), ("full gradient", signal_full))
               for _n, _g in zip(_tokens, _gs)]
    _reach = max(0.3, 1.15 * max(abs(_r["g"]) for _r in _pushes))
    push_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 35,
            color: { legend: true, domain: ["per-token signal", "full gradient"], range: ["#a23b78", "#222222"] },
            fx: { label: null, domain: tokens },
            x: { axis: null, domain: ["per-token signal", "full gradient"] },
            y: { domain: [-reach, reach], grid: true, label: "push on the student logit" },
            marks: [
                Plot.barY(pushes, { fx: "token", x: "part", y: "g", fill: "part" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"pushes": _pushes, "tokens": _tokens, "reach": _reach},
        width=390,
        height=300,
    )
    mo.vstack(
        [
            signal_widget,
            mo.hstack([probability_plot, push_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the probabilities of the student (blue) and the teacher (teal), with the signal $A_k$ above each token.
                Right: the push of gradient descent on each logit of the student.
                Magenta is the mean push of the per-token signal. Black is the full gradient of the sequence KL.
                A bar over a symbol in the formula is a mean under the student: $\bar A = \sum_k S_k A_k$.
                """
            ),
        ],
        gap=0.6,
    )
    return signal_a, signal_full, signal_push, signal_s, signal_t


@app.cell(hide_code=True)
def _(mo, signal_a, signal_full, signal_push, signal_s, signal_t, signal_widget):
    _k1 = signal_widget.values["k1"]
    _kl = float(kl(signal_s, signal_t))
    _size = float(np.max(np.abs(signal_push - signal_full)))
    if _k1 == 0.0:
        _case = "With $K_1 = 0$ nothing follows token 1, so the two pushes agree."
    elif float(np.max(np.abs(signal_push))) < 1e-9:
        _case = (r"The student equals the teacher here, so every $A_k$ is 0 and the signal is silent. "
                 rf"The full gradient still pushes token 1 with ${signal_full[0]:+.3f}$, away from the place where the later error waits.")
    else:
        _case = (rf"The signal pushes token 1 with ${signal_push[0]:+.3f}$, and the full gradient pushes it with ${signal_full[0]:+.3f}$. "
                 rf"The largest missing part is ${_size:.3f}$.")
    mo.md(rf"""
    **Analogy.** A driving teacher rates each turn of the wheel at the moment of the turn.
    The rating does not say that this street leads into a traffic jam. Only the ratings inside the jam show it.

    **Do.** Predict first, then drag to check:

    1. Set $K_1 = 0$, $z_1 = 2$ and $z_2 = 1$. What are the three signals and the pushes?
    2. Keep this student and raise $K_1$ to 2. What does the per-token signal say? What does the full gradient say?
    3. Set $z_1 = -3$. Token 1 gets the largest $A_1$. Why is its push still small?

    **Observe.** The mean of the signal is $\sum_k S_k A_k = {float(np.sum(signal_s * signal_a)):.4f}$, and $-\mathrm{{KL}}(S\,\|\,T) = {-_kl:.4f}$.
    Training sees only sampled tokens, so it estimates this mean from the batch. The cookbook logs the negative mean as `reverse_kl`.
    The three pushes always add up to 0, because the probabilities always add up to 1. {_case}

    The missing part is the price of a signal that needs only one number for each token.
    The later positions still get their own signals, so each of them moves towards the teacher.
    At $S = T$ on every position, all $K_k$ are 0 and both gradients vanish. So the two methods share this target.
    They differ on the way, and for a student that cannot copy the teacher.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_signal = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_signal])
    return (check_signal,)


@app.cell(hide_code=True)
def _(check_signal, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_signal.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _s, _t = clip_domains()["domain 2"]
    mo.md(rf"""
    ## 3. The clip and the share of each domain

    The signal of section 2 has no bound. Suppose that the student samples a token that the teacher finds almost impossible.
    Then $A_t$ is a large negative number.
    A few such tokens can dominate a batch. The cookbook clips each signal to the range from $-c$ to $c$.
    Its default is $c = {cookbook_clip():.0f}$. Ma et al. (2026) name the same default for their per-token form.
    Does the clipped signal still rest only at the teacher? The fourth derivation proves it with T2.

    With several teachers, each prompt belongs to a domain, and the teacher of that domain scores the answer.
    The loss of the cookbook is a sum over all tokens of the batch. So a domain with long answers holds more terms of the sum.
    The log shows this share as `token_frac`. The loss of Ma et al. (2026), Eq. (4), differs here: it takes a mean over each answer first.

    The toy has one answer for each of two domains. Both use a student with the probabilities ${tuple(float(_p) for _p in _s)}$ over four tokens.
    In domain 1 the teacher is close to the student. In domain 2 the teacher gives token 4 a probability of only {_t[3]:.4f}.
    Source: `token_advantages` and `_step_metrics` in the cookbook.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, mo):
    share_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\hat A_t &= \operatorname{clip}\big(A_t,\ -\tangle{c},\ \note{nc}{\tangle{c}}\big) \\[4pt]"
                r"\text{token share of domain 1} &= \frac{\tangle{n1}}{\note{n1}{\tangle{n1}} + \note{n2}{\tangle{n2}}}"
                r"\end{aligned}"
            ),
            parameters={
                "c": {"value": cookbook_clip(), "min_value": 0.1, "max_value": 8, "step": 0.1, "digits": 1, "color": MODEL},
                "n1": {"value": 800, "min_value": 50, "max_value": 2000, "step": 50, "digits": 0, "color": MODEL},
                "n2": {"value": 100, "min_value": 50, "max_value": 2000, "step": 50, "digits": 0, "color": MODEL},
            },
            notes={
                "nc": "$c$: largest size of one signal",
                "n1": "tokens per answer, domain 1",
                "n2": "tokens per answer, domain 2",
            },
            theme="light",
        )
    )
    return (share_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, share_widget):
    _v, _domains = share_widget.values, clip_domains()
    _s, _t = _domains["domain 2"]
    clip_raw = token_advantages(np.log(_s), np.log(_t), 1.0, None)
    clip_now = token_advantages(np.log(_s), np.log(_t), 1.0, _v["c"])
    _tokens = [f"token {_k} ({100.0 * _p:.0f} %)" for _k, _p in enumerate(_s, start=1)]
    clip_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 92,
            x: { domain: [-8.2, 2.5], grid: true, label: "signal A" },
            y: { domain: tokens, label: null },
            marks: [
                Plot.ruleX([-c, c].filter(v => v <= 2.5), { stroke: "#6f5cbd", strokeWidth: 2, strokeDasharray: "5,3" }),
                Plot.barX(rows, { x: "raw", y: "token", fill: "#888888", fillOpacity: 0.35, insetTop: 4, insetBottom: 4 }),
                Plot.barX(rows, { x: "now", y: "token", fill: "#a23b78", insetTop: 12, insetBottom: 12 }),
                Plot.ruleX([0]),
            ],
        })
        """,
        variables={"rows": [{"token": _n, "raw": float(_a), "now": float(_b)} for _n, _a, _b in zip(_tokens, clip_raw, clip_now)],
                   "tokens": _tokens, "c": _v["c"]},
        width=380,
        height=260,
    )
    _lengths = (_v["n1"], _v["n2"])
    _size = lambda _clip: [mean_abs_advantage(*_domains[_d], _clip) for _d in _domains]
    share_rows = {
        "tokens in the sum": domain_shares(_lengths, (1.0, 1.0)),
        "signal size, no clip": domain_shares(_lengths, _size(None)),
        "signal size, clipped": domain_shares(_lengths, _size(_v["c"])),
        "tokens, mean per answer": domain_shares((1.0, 1.0), (1.0, 1.0)),
    }
    _bars = [{"row": _r, "x1": _a, "x2": _b, "domain": _d, "text": f"{100.0 * (_b - _a):.0f} %"}
             for _r, (_p, _q) in share_rows.items()
             for _d, _a, _b in (("domain 1", 0.0, float(_p)), ("domain 2", float(_p), 1.0))]
    share_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 140,
            color: { legend: true, domain: ["domain 1", "domain 2"], range: ["#246bce", "#b45b1b"] },
            x: { domain: [0, 1], label: "share of the batch", tickFormat: ".0%" },
            y: { domain: order, label: null },
            marks: [
                Plot.barX(bars, { x1: "x1", x2: "x2", y: "row", fill: "domain", insetTop: 4, insetBottom: 4 }),
                Plot.text(bars.filter(d => d.x2 - d.x1 > 0.1), { x: d => (d.x1 + d.x2) / 2, y: "row", text: "text", fill: "white", fontSize: 13 }),
            ],
        })
        """,
        variables={"bars": _bars, "order": list(share_rows)},
        width=460,
        height=260,
    )
    mo.vstack(
        [
            share_widget,
            mo.hstack([clip_plot, share_plot], justify="start", align="end", gap=1),
            mo.md(
                r"""
                Left: the four signals of domain 2, raw (gray) and clipped (magenta). The dashed lines mark $-c$ and $c$.
                The percentage after each token is how often the student samples it.
                Right: the share of each domain. "Signal size" weights each token with the mean of $|A_t|$ or $|\hat A_t|$.
                The last row shows the share of the tokens if each answer counts as one mean.
                """
            ),
        ],
        gap=0.6,
    )
    return clip_now, clip_raw, share_rows


@app.cell(hide_code=True)
def _(clip_now, clip_raw, mo, share_rows, share_widget):
    _c = share_widget.values["c"]
    _s, _t = clip_domains()["domain 2"]
    _hit = float(_s[np.abs(clip_raw) > _c].sum())
    _part = lambda _a: 100.0 * float(_s[3] * abs(_a[3]) / np.sum(_s * np.abs(_a)))
    mo.md(rf"""
    **Analogy.** A choir director listens to the sum of all voices. A large group is loud because it is large.
    One singer with a scream is loud alone. The clip limits the scream, but it does not change the size of the groups.

    **Do.** Predict first, then drag to check:

    1. Lower $c$ from 8 to 1. At which $c$ does the clip begin to act?
    2. Set $n_1 = n_2$. Which rows of the right plot change, and which one stays?
    3. Keep $c = 5$ and make domain 2 hold half of the total signal size. How long must its answers be?

    **Observe.** Token 4 has the raw signal ${clip_raw[3]:.2f}$ and the clipped signal ${clip_now[3]:.2f}$.
    The student samples it in {100.0 * float(_s[3]):.0f} % of the cases. It holds ${_part(clip_raw):.0f}$ % of the signal size of domain 2 without the clip.
    With the clip it holds ${_part(clip_now):.0f}$ %. The clip acts on ${100.0 * _hit:.0f}$ % of the sampled tokens; the cookbook logs this as `advantage/clipped_frac`.
    Domain 1 holds ${100.0 * float(share_rows["tokens in the sum"][0]):.0f}$ % of the tokens and ${100.0 * float(share_rows["signal size, clipped"][0]):.0f}$ % of the clipped signal size.
    So `token_frac` is the share of the update only if the signals of the domains have equal mean size.

    | Property of the clipped signal | Kept? |
    |:---|:---|
    | $S = T$ gives $\hat A = 0$ for every token | yes |
    | No other student with positive probabilities has a mean push of 0 | yes, for every $c > 0$ |
    | The sign of each $A_t$ | yes |
    | The mean equals $-\mathrm{{KL}}(S\,\|\,T)$ | no: the raw mean is ${float(np.sum(_s * clip_raw)):.3f}$ and the clipped mean is ${float(np.sum(_s * clip_now)):.3f}$ |
    | The relative strength of the pushes | no: strong disagreements count less |

    In a log, read `reverse_kl` for each domain beside `token_frac`.
    Suppose that the share is small and the reverse KL does not fall. Then the domain may get too little of the update.
    Longer answers are not the only fix: more prompts for this domain also raise its share.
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
    mo.md(r"""
    ## 4. Derivations
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: cross-entropy on teacher text, and the two best students": mo.md(r"""
            Why add and subtract $\log T(x)$? It splits the loss into a part that the student cannot change and the forward KL.
            The log of a ratio is a difference of logs (T3). Add and subtract $\log T(x)$ in the mean loss:

            $$\mathbb{E}_{x \sim T}[-\log S(x)] = \mathbb{E}_T[-\log T(x)] + \mathbb{E}_T\Big[\log\frac{T(x)}{S(x)}\Big]
              = H(T) + \mathrm{KL}(T \,\|\, S).$$

            Why look at the derivatives? The best student sits where the loss stops falling in $\mu$ and in $\sigma$.
            For a bell with center $\mu$ and spread $\sigma$, the loss is
            $\mathbb{E}_T\big[(x - \mu)^2\big]/(2\sigma^2) + \log\sigma$ plus a constant.
            Its derivative in $\mu$ is 0 at the mean of the teacher. Its derivative in $\sigma$ is 0 at $\sigma^2 = \mathbb{E}_T[(x - \mu)^2]$.
            So the best forward student copies the mean and the variance. With the two modes at $\pm 2$ the variance is
            $0.6^2 + w(1 - w)\,4^2$.

            Why one mode for the reverse KL? It averages over student tokens (T1), and a teacher gap there costs a lot.
            For the reverse KL, put the student on one mode with the weight $w$. The other mode is almost 0 there, so $T(x) \approx w\,S(x)$.
            Then $\mathrm{KL}(S \,\|\, T) \approx \mathbb{E}_S[\log(1/w)] = \log(1/w)$. The heavier mode gives the lower value.
            The lighter mode is still a valley. Gradient descent that starts near it can stay there.
            The line of 41 tokens ends at $\pm 8$. This changes the numbers by less than one slider step.
            Tests: `test_sampled_cross_entropy_is_entropy_plus_forward_kl`, `test_forward_minimum_matches_the_moments_of_the_teacher`,
            `test_reverse_minimum_sits_on_the_heavier_mode`.
            """),
            "Derivation: the per-token signal gives the gradient of one position": mo.md(r"""
            Why differentiate the KL itself? The signal is useful only if its mean push matches this gradient.
            Differentiate $\mathrm{KL}(S \,\|\, T) = \sum_x S(x)\,\big(\log S(x) - \log T(x)\big)$ with the product rule.
            Use $\nabla S = S\, \nabla\log S$ (T4) in the first term. The teacher has no gradient:

            $$\nabla\,\mathrm{KL} = \sum_x S(x)\,\nabla\log S(x)\,\big(\log S(x) - \log T(x)\big) + \sum_x S(x)\,\nabla\log S(x).$$

            The second sum is $\sum_x \nabla S(x) = \nabla 1 = 0$ (T2). The first sum is $-\mathbb{E}_S[A\,\nabla\log S]$.
            For logits $z$, $\partial\log S(x)/\partial z_k = \mathbf{1}[x = k] - S_k$. Insert it:

            $$\frac{\partial\,\mathrm{KL}}{\partial z_k} = S_k\big(\log S_k - \log T_k\big) - S_k \sum_x S(x)\big(\log S(x) - \log T(x)\big)
              = -S_k\big(A_k - \bar A\big).$$

            The factor $S_k$ explains task 3 of section 2. A token that the student never samples gets no push from samples of the student.
            Tests: `test_reverse_kl_grad_matches_finite_differences`,
            `test_policy_gradient_with_the_signal_is_descent_on_the_reverse_kl`, `test_token_advantages_on_known_numbers`.
            """),
            "Derivation: the part that the signal leaves out": mo.md(r"""
            Why two tokens? Two positions are the smallest case where one token decides what comes next.
            Take a sequence of two tokens $a$ and $b$. The log of a product is a sum (T3), so the reverse KL of the sequence splits:

            $$\mathrm{KL}_{seq} = \mathrm{KL}\big(S(a) \,\|\, T(a)\big) + \sum_a S(a)\, K_a, \qquad
              K_a = \mathrm{KL}\big(S(b \mid a) \,\|\, T(b \mid a)\big).$$

            Differentiate in the logits $z$ of the first position. $K_a$ does not depend on them, but the weight $S(a)$ does:

            $$\frac{\partial\,\mathrm{KL}_{seq}}{\partial z_k} = -S_k\big(A_k - \bar A\big) + S_k\big(K_k - \bar K\big), \qquad \bar K = \sum_j S_j K_j.$$

            The second part is 0 if the same error follows after every token. A longer sequence works the same way.
            Then $K_k$ is the expected sum of the reverse KL values of all later positions.
            For the last position there is no later position, so the per-token signal is exact there.
            A policy gradient with the sum of all signals from $t$ to the end estimates the full gradient.
            Gu et al. (2023) use this sum and report a high variance for it.

            The forward KL has no such part. The teacher writes the sequence, so the weight of each position does not depend on the student.
            In its first logits the gradient is $S_k - T_k$, whatever happens later.
            Tests: `test_two_token_enumeration_shows_the_missing_term`, `test_the_forward_kl_has_no_missing_term`.
            """),
            "Derivation: the clip keeps the target": mo.md(r"""
            Why prove a resting point? The clipped push is no gradient of a KL, so the KL does not tell where it stops.
            The mean push of the clipped signal on the logit $z_k$ is $S_k\big(\hat A_k - \mathbb{E}_S[\hat A]\big)$.
            It is 0 for all $k$ only if every $\hat A_k$ is the same number $a$, because every $S_k$ is positive.

            Suppose that $a = c$. Then $A_k \ge c$ for all $k$, so $T_k \ge S_k\,e^{c}$. The sum over $k$ gives $1 \ge e^{c}$ (T2), which is false for $c > 0$.
            The case $a = -c$ fails in the same way. So $-c < a < c$, and no signal is clipped: $A_k = a$ for all $k$.
            Then $T_k = e^{a} S_k$, and the sum over $k$ gives $e^{a} = 1$. So $a = 0$ and $S = T$.

            The clipped push is not the gradient of the reverse KL. This proof covers the mean push, not the noise of a small batch.
            Test: `test_the_clipped_signal_rests_only_at_the_teacher` follows the mean push from seeded students.

            Why count shares? A sum over tokens gives each domain as much weight as its terms carry.
            For the shares, let domain $d$ have answers of $n_d$ tokens and a mean signal size $a_d = \mathbb{E}_S|\hat A|$.
            A sum over tokens gives domain 1 the share $n_1 a_1/(n_1 a_1 + n_2 a_2)$. Equal sizes $a_1 = a_2$ leave $n_1/(n_1 + n_2)$.
            In a real model, the size of a signal is not the size of its gradient. So this share is only a guide.
            Test: `test_shares_match_sampled_answers`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _c = teach_back_case()
    _raw = float(token_advantages([_c["student"]], [_c["teacher"]], 1.0, None)[0])
    _cut = float(token_advantages([_c["student"]], [_c["teacher"]], 1.0, _c["clip"])[0])
    mo.vstack(
        [
            mo.md(rf"""
            ## 5. Teach back

            **Teach back.** The student samples a token with log-probability ${_c["student"]}$. The teacher gives it ${_c["teacher"]}$. The clip is $c = {_c["clip"]:.0f}$.
            What is the clipped signal, and what does the update do to this token?
            A second token has the same log-probability under both models, but a wrong path starts behind it. What does its signal say?
            Answer aloud before you open the answer.
            """),
            mo.accordion(
                {
                    "Answer": mo.md(rf"""
                    The raw signal is ${_c["teacher"]} - ({_c["student"]}) = {_raw:.1f}$, so the clipped signal is ${_cut:.1f}$.
                    The update makes the token less probable in this context. Without the clip the push would be {_raw / _cut:.1f} times as strong.
                    The second token has the signal 0. The per-token signal does not see the wrong path behind it.
                    The tokens on the wrong path get their own signals when the student samples them.
                    """)
                }
            ),
            mo.md(r"""
            **Gap check.** If the sign was unclear, reread section 2 and compute one $A_k$ by hand from the left plot.
            If the second token surprised you, set $z_1 = 2$ and $z_2 = 1$ there and drag $K_1$.
            Then read `token_advantages` in
            [`mopd/distill.py`](https://github.com/togethercomputer/post-training-cookbook/blob/2c14662349b2487a4f369ee4176f2729a9e989d8/post_training_cookbook/mopd/distill.py).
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
