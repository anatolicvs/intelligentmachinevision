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
def bayes_rule(prior, hit, false_alarm):
    """Bayes rule for a binary state x after one reading z. Works on an array of priors, too.

    prior = P(x), hit = P(z | x), false_alarm = P(z | not x).
    Returns P(z), eta = 1 / P(z), the posterior P(x | z) = eta * P(z | x) * P(x)
    and the likelihood ratio P(z | x) / P(z | not x).
    """
    evidence = hit * prior + false_alarm * (1.0 - prior)
    eta = 1.0 / evidence
    return {"evidence": evidence, "eta": eta, "posterior": eta * hit * prior, "ratio": hit / false_alarm}


@app.function
def natural_frequencies(prior, hit, false_alarm, total=10_000):
    """Expected counts among `total` cases. Gigerenzer and Hoffrage (1995) show that counts make Bayes rule easier.

    x: cases with the state x. hits: cases with x and the reading z. false_alarms: cases without x, with z.
    The share of hits among all readings z is P(x | z).
    """
    n_x = total * prior
    hits = n_x * hit
    false_alarms = (total - n_x) * false_alarm
    return {"x": n_x, "not_x": total - n_x, "hits": hits, "false_alarms": false_alarms,
            "share": hits / (hits + false_alarms)}


@app.function
def share_standard_error(q, m):
    """Standard error sqrt(q (1 - q) / m) of the share of m independent yes/no draws with probability q.

    This is sigma / sqrt(m) of sheet 00, Ex 3 (mobile_robotics/sheet00_setup/README.md),
    with the variance sigma^2 = q (1 - q) of one yes/no draw.
    """
    return math.sqrt(q * (1.0 - q) / m)


@app.function
def simulate_doors(prior, hit, false_alarm, n, seed):
    """Draw n doors and one reading per door, then count. Seeded.

    Returns the number m of readings "open", the number k of open doors among them, their share s = k / m,
    and the plug-in standard error sqrt(s (1 - s) / m) of that share. The plug-in value is 0 for s = 0 or s = 1,
    so the live text of section 1 uses the standard error at the exact posterior instead.
    """
    rng = np.random.default_rng(seed)
    is_open = rng.random(n) < prior
    reads_open = rng.random(n) < np.where(is_open, hit, false_alarm)
    m = int(reads_open.sum())
    k = int(is_open[reads_open].sum())
    return {"readings": m, "open": k, "share": k / m, "se": share_standard_error(k / m, m)}


@app.function
def odds(p):
    """Odds of a probability: O = p / (1 - p)."""
    return p / (1.0 - p)


@app.function
def probability(o):
    """Probability of the odds o: p = o / (1 + o)."""
    return o / (1.0 + o)


@app.function
def posterior_odds(prior, ratio, n):
    """Odds form of Bayes rule after n readings with the same likelihood ratio, independent given the state.

    posterior odds = ratio**n * prior odds. For n reports "open" of one detector, ratio = P(z | x) / P(z | not x).
    """
    return ratio**n * odds(prior)


@app.function
def log_odds_track(prior, ratio, n_max):
    """Log odds after k = 0, 1, ..., n_max readings: log O_k = log O_0 + k log(ratio)."""
    k = np.arange(n_max + 1)
    return math.log(odds(prior)) + k * math.log(ratio)


@app.function
def readings_to_flip(prior, ratio):
    """The fewest readings that put P(x | z_1:k) strictly on the side of 0.5 that the readings favor.

    Returns 0 if the prior already lies on that side, and None for ratio == 1: no reading moves the belief.
    The belief sits at exactly 0.5 after r = -log O_0 / log(ratio) readings, so the answer is floor(r) + 1.
    The 1e-9 guard keeps an exact tie at 0.5 a tie in spite of round-off.
    """
    step = math.log(ratio)
    if step == 0.0:
        return None
    r = -math.log(odds(prior)) / step
    if r < -1e-9:
        return 0
    return math.floor(r + 1e-9) + 1


@app.function
def sig_latex(v, digits):
    r"""The number v as LaTeX with `digits` significant digits.

    Fixed point for 1e-3 <= |v| < 1e4, else m \times 10^{e}. The exponent e comes from the e format
    after the rounding, so the mantissa m always lies in [1, 10): 99,997 gives 1.000 \times 10^{5}.
    """
    mantissa, exponent = f"{v:.{digits - 1}e}".split("e")
    e = int(exponent)
    if -3 <= e < 4:
        return f"{v:.{max(digits - 1 - e, 0)}f}"
    return rf"{mantissa} \times 10^{{{e}}}"


@app.function
def odds_line_numbers(prior, ratio, n):
    """The numbers of the live equations of section 2 as LaTeX strings.

    O_0 gets 5 significant digits and O_n gets 4. Then ratio**n times the shown O_0 lies within one unit
    of the last digit of the shown O_n. log O_0 and log O_n get 3 decimals, log(ratio) gets 5. For n <= 30
    the shown log O_0 + n log(ratio) then rounds to the shown log O_n within one unit of the last digit.
    "step_term" is the step in parentheses when it is negative, for the product n * step.
    """
    track = log_odds_track(prior, ratio, n)
    o_n = posterior_odds(prior, ratio, n)
    step = f"{math.log(ratio):.5f}"
    return {
        "o0": sig_latex(odds(prior), 5),
        "on": sig_latex(o_n, 4),
        "p": sig_latex(probability(o_n), 4),
        "l0": f"{track[0]:.3f}",
        "step": step,
        "step_term": f"({step})" if step.startswith("-") else step,
        "ln": f"{track[n]:.3f}",
    }


@app.function
def cue_cards():
    """Recall cues: (map id, question, answer). Each cue reaches one node of idea_map() from its own situation.

    recall_cards() gives the same questions and answers to interactive_math/recall/build_deck.py.
    """
    return [
        ("B", "What does the normalizer eta in P(x | z) = eta P(z | x) P(x) stand for?",
         "The factor eta equals 1 / P(z), with P(z) = P(z | x) P(x) + P(z | not x) P(not x). It makes the posterior sum to 1."),
        ("B", "A detector fires for 90 % of the real events. Why can an alarm still mean that no event is likely?",
         "When the base rate is small, the false alarms of the many negatives outnumber the hits of the few positives."),
        ("O", "Write Bayes rule in odds form.",
         "Posterior odds = likelihood ratio times prior odds. The likelihood ratio is P(z | x) / P(z | not x). The factor eta cancels."),
        ("O", "The prior odds are 1/4. After one reading the odds are 1. What is the likelihood ratio of that reading?",
         "4: the posterior odds are the likelihood ratio times the prior odds, so the ratio is 1 / (1/4)."),
        ("L", "Why do occupancy grids store log odds?",
         "Independent readings multiply the odds. The logarithm turns the product into a sum: one addition per reading and cell. "
         "Log odds also avoid round-off for probabilities near 0 or 1."),
        ("L", "A map cell adds the same number to its log odds at each reading 'occupied'. Which number?",
         "The log of the likelihood ratio, log P(z | occupied) - log P(z | free)."),
        ("O", "When does a reading leave the belief unchanged?",
         "When P(z | x) = P(z | not x). The likelihood ratio is 1, so the posterior odds equal the prior odds. "
         "A prior of exactly 0 or 1 also stays, for every reading that can occur."),
        ("N", "Which assumption lets you multiply the likelihood ratios of several readings?",
         "The readings are independent given the state (Markov assumption). One reading used twice breaks it and overcounts."),
    ]


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them. They come from cue_cards()."""
    return [(question, answer) for _, question, answer in cue_cards()]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Product rule: joint in two ways",
         r"Product rule: the joint probability splits in two ways, $P(x, z) = P(z \mid x)\,P(x) = P(x \mid z)\,P(z)$."),
        ("T2", "Total probability: sum over causes",
         r"Total probability: the probability of a reading sums over both states, $P(z) = P(z \mid x)\,P(x) + P(z \mid \neg x)\,P(\neg x)$."),
        ("T3", "Independent readings: likelihoods multiply",
         r"Readings that are independent given the state have the likelihood $P(z_{1:n} \mid x) = \prod_k P(z_k \mid x)$."),
        ("T4", "Log: products become sums",
         r"For all positive $a$ and $b$, $\log(a\,b) = \log a + \log b$."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("B", "Bayes rule: prior times likelihood", ["T1", "T2"]),
        ("O", "Odds form: eta cancels", ["B"]),
        ("N", "Each reading multiplies the odds", ["O", "T3"]),
        ("L", "Log odds: add one step each", ["N", "T4"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on), "predict N" (a guess before section N teaches the step),
    or the number N of the section that the question checks. The wrong answers map each wrong option to its note:
    the wrong model that picks it. quiz_feedback() shows the note of a wrong pick. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "Of 100 doors, 30 stand open. The detector reads open at 21 of the open doors. "
                    "What is P(reads open | door open)?",
         "0.7", {"0.21": "This divides by all 100 doors. It gives the joint share of doors that are open and read open.",
                 "0.3": "This is the share of open doors. It ignores the reading."},
         r"The condition keeps only the 30 open doors: $21 / 30 = 0.7$. "
         r"The answer 0.21 is $21/100$, the joint share of doors that are open and read open. "
         "If this was new, read Thrun, Burgard and Fox, *Probabilistic Robotics* (2005), section 2.2."),
        ("footing", "A detector reads open at 70 % of the open doors and at 20 % of the closed doors. "
                    "30 % of the doors stand open. What share of all doors reads open?",
         "0.35", {"0.9": "This adds the two rates. But each rate applies to a different group of doors.",
                  "0.45": "This averages the two rates, as if half of the doors stood open.",
                  "0.21": "This counts only the open doors that read open. The false alarms of the closed doors are missing."},
         r"Sum over both states (T2): $0.7 \cdot 0.3 + 0.2 \cdot 0.7 = 0.35$. "
         r"The answer 0.9 adds the two rates and forgets how many doors each rate applies to. "
         "If this was new, read Thrun, Burgard and Fox, *Probabilistic Robotics* (2005), section 2.2."),
        ("footing", "What is log 2 + log 8?",
         "log 16", {"log 10": "This adds the numbers inside the logarithm. A sum of logarithms multiplies them.",
                    "log 6": "This takes the difference 8 - 2 inside the logarithm. A sum of logarithms multiplies."},
         r"The logarithm turns a product into a sum (T4): $\log 2 + \log 8 = \log(2 \cdot 8) = \log 16$. "
         r"The answer $\log 10$ adds the numbers inside the logarithm. "
         "If this was new, read Strang, *Calculus* (1991), section 6.4."),
        ("predict 1", "A detector reads open at 80 % of the open doors and at 20 % of the closed doors. "
                      "15 % of the doors stand open. It reads open. How likely is the door open?",
         "About 41 %", {"About 80 %": "This takes the hit rate for the answer. It forgets how rare open doors are.",
                        "About 15 %": "This keeps the base rate. It ignores the reading.",
                        "About 12 %": r"This is the joint share $0.8 \cdot 0.15$ of doors that are open and read open. "
                                      r"It still needs the division by $P(z)$."},
         r"Section 1 derives it: $0.8 \cdot 0.15 / (0.8 \cdot 0.15 + 0.2 \cdot 0.85) = 0.41$. "
         "Most reports open come from the many closed doors. The answer 80 % takes the hit rate for the answer."),
        (1, "The detector rates stay at 0.8 and 0.2. The base rate falls from 0.15 to 0.01. What happens to P(x | z)?",
         "It falls to about 0.04",
         {"It stays at about 0.8": "This takes the hit rate for the posterior. The base rate drops out of the picture.",
          "It stays at about 0.41": "This keeps the old posterior. But the posterior moves with the base rate."},
         r"At $P(x) = 0.01$ the false alarms outweigh the hits: $0.198$ against $0.008$. So $P(x \mid z) = 0.039$. "
         r"The answer 0.8 takes the hit rate for the posterior and ignores the base rate."),
        (1, "You halve both detector rates, from 0.8 and 0.2 to 0.4 and 0.1. What happens to P(x | z)?",
         "It stays the same",
         {"It falls to half": "This expects the posterior to scale with the rates. Only their ratio counts.",
          "It falls a little": r"This expects a weaker detector to say less. The common factor cancels in $\eta$."},
         r"Only the ratio $\lambda = P(z \mid x) / P(z \mid \neg x)$ counts. The common factor cancels in $\eta$ (first derivation). "
         r"Both settings give $P(x \mid z) = 0.414$. The other answers expect that a weaker detector says less."),
        ("predict 2", "One reading open moved the belief from 0.15 to 0.41. A second reading, independent given the state, "
                      "also reads open. Where does the belief land?",
         "About 0.74", {"About 0.68": "This adds the first jump of the probability again. Readings multiply the odds instead.",
                        "About 0.41": "This treats the second reading as a copy of the first. An independent reading is new evidence."},
         r"Section 2 shows why: each independent reading multiplies the odds by $\lambda = 4$. "
         r"The odds go from $0.18$ to $0.71$ to $2.82$, so $P = 0.74$. The answer 0.68 adds the first jump again."),
        (2, "The base rate is 0.15 and λ = 4. What are the odds after two independent readings open?",
         "2.82", {"0.71": "This counts one reading only.",
                  "1.41": r"This multiplies by $2\lambda$. Two readings multiply by $\lambda^2$.",
                  "2.40": "This multiplies the probability 0.15 by 16. Readings multiply the odds, not the probability."},
         r"Each reading multiplies the odds by $\lambda$ (T3): $4^2 \cdot 0.15 / 0.85 = 2.82$. "
         r"The answer 0.71 counts one reading, 1.41 multiplies by $2\lambda$, "
         r"and 2.40 multiplies the probability instead of the odds."),
        (2, "The log odds start at -2.0, and each reading open adds 0.5. After how many readings does P(x | z) first pass 0.5?",
         "5", {"4": "This stops at the tie. Log odds 0 mean exactly 0.5, and a tie is no pass.",
               "3": r"This takes log odds for $\log P$ and stops at $\log 0.5$."},
         r"$P = 0.5$ means log odds 0. After 4 readings the log odds are exactly 0: a tie, not a pass. "
         r"The fifth reading passes 0.5. The answer 3 takes log odds for $\log P$ and stops at $\log 0.5$."),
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
    """(title, text) for each quiz question of `where`, given the chosen options (None: no answer yet).

    A wrong pick shows the note of its option first: the wrong model that picks it (misconception_cards).
    """
    cards = [c for c in quiz_cards() if c[0] == where]
    notes = {(question, option): note for question, option, note in misconception_cards()}
    kind = "Prediction" if str(where).startswith("predict") else "Question"
    out = []
    for k, (card, value) in enumerate(zip(cards, values), start=1):
        right, why = card[2], card[4]
        if value is None:
            out.append((f"{kind} {k}: answer first, then open", f"The answer: {right}. {why}"))
        elif value == right:
            out.append((f"{kind} {k}: right", why))
        else:
            note = notes.get((card[1], value), "")
            out.append((f"{kind} {k}: not this one", f"You picked: {value}. {note}\n\nThe answer: {right}. {why}"))
    return out


@app.function
def misconception_cards():
    """(question, wrong option, note) for each wrong option of quiz_cards(): the wrong model that picks it."""
    return [(c[1], option, note) for c in quiz_cards() if isinstance(c[3], dict) for option, note in c[3].items()]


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
def confidence_levels():
    """The choices of "How sure are you?" beside each check. The first one says: no answer, a gap."""
    return ("I do not know", "A guess", "Fairly sure", "Sure")


@app.function
def answer_summary(groups):
    """Sort the answers of one visit. groups: [(where, chosen options, chosen confidence levels)].

    "I do not know" counts as a gap, whatever the pick. A wrong pick marked "Fairly sure" or "Sure" is a
    confident error: the note of its option names the wrong model. A right pick marked "A guess" is a lucky hit:
    the idea is not held yet. Each group with a miss, a gap or a lucky hit goes on the list to reread.
    """
    levels = confidence_levels()
    out = {"right": 0, "wrong": 0, "open": 0, "gap": 0, "confident_errors": [], "lucky": [], "reread": []}
    for where, chosen, sure in groups:
        cards = [c for c in quiz_cards() if c[0] == where]
        for k, (card, value, level) in enumerate(zip(cards, chosen, sure), start=1):
            if level == levels[0]:
                out["gap"] += 1
                miss = True
            elif value is None:
                out["open"] += 1
                miss = False
            elif value == card[2]:
                out["right"] += 1
                miss = level == levels[1]
                if miss:
                    out["lucky"].append((where, k))
            else:
                out["wrong"] += 1
                miss = True
                if level in levels[2:]:
                    out["confident_errors"].append((where, k))
            if miss and where not in out["reread"]:
                out["reread"].append(where)
    return out


@app.function
def summary_markdown(summary):
    """The live text of the gap check: counts, confident errors, lucky hits and the parts to reread."""
    def place(where, k=None):
        name = "the footing quiz" if where == "footing" else f"section {where}"
        return name if k is None else f"{name}, question {k}"

    s = summary
    if s["right"] + s["wrong"] + s["gap"] == 0:
        return "No check answered yet. Answer the checks above, and say how sure you are."
    parts = ["| Right | Wrong | I do not know | Not answered |\n|---|---|---|---|\n"
             f"| {s['right']} | {s['wrong']} | {s['gap']} | {s['open']} |"]
    if s["confident_errors"]:
        parts.append("Sure, but wrong: " + "; ".join(place(w, k) for w, k in s["confident_errors"])
                     + ". Read the note of the option you picked: it names the wrong idea.")
    if s["lucky"]:
        parts.append("Right, but by a guess: " + "; ".join(place(w, k) for w, k in s["lucky"])
                     + ". Read the reason in the answer line.")
    if s["reread"]:
        parts.append("Reread: " + ", ".join(place(w) for w in s["reread"]) + ".")
    else:
        parts.append("Each answered check is right, and you were sure of it.")
    return "\n\n".join(parts)


@app.function
def practice_cards():
    """Problems for a later day: (mode, map ids, statement, hints, solution).

    The mode is recall, discrimination or composition. The statement never names the idea that it needs.
    The 3 hints go from the least to the most revealing. test_practice_answers checks the numbers.
    """
    return [
        ("recall", ["B"],
         "A factory tests chips. 2 % of the chips are faulty. The test flags 95 % of the faulty chips "
         "and 10 % of the good chips. What share of the flagged chips is faulty?",
         ("Reread the share of faulty chips. Where do most flags come from?",
          "Two kinds of chips raise flags. Count the flags of each kind in 1000 chips.",
          "Section 1 applies: weigh each kind of chip by how common it is, then divide by all flags."),
         "In 1000 chips, 20 are faulty, and the test flags 19 of them. It also flags 98 of the 980 good chips. "
         "So 19 of 117 flags come from faulty chips: about 0.16. The flag rate 0.95 is far from the answer."),
        ("discrimination", ["N"],
         r"Two robots stand at a door with the base rate 0.15. Their detector has $\lambda = 4$. "
         "Robot A gets the report open at two moments, with fresh sensor noise each time. "
         "Robot B logs one report open twice. Which belief should each robot hold?",
         ("Look at where each second report comes from.",
          "Only evidence that is new, given the state, may count again. Which second report is new?",
          "Section 2 applies to independent readings only. A copy of a reading is no second reading."),
         r"Robot A: the odds go $0.18 \cdot 4 \cdot 4 = 2.82$, so $P = 0.74$. "
         r"Robot B has one reading: the odds are $0.71$, so $P = 0.41$. Counting the copy would overstate its belief."),
        ("composition", ["L"],
         "A map cell starts at P = 0.3. Its sensor reports occupied, occupied, free, occupied. "
         "A report occupied has the likelihood ratio 3, a report free has 1/3. "
         "The reports are independent given the state. What is P now?",
         ("Take the reports one at a time. What does each one do to the belief?",
          "A long product of ratios is easier to handle as a sum.",
          r"Work in log odds: start at $\log(0.3/0.7)$, add $\log 3$ for each occupied, subtract it for each free."),
         r"The start is $\log(0.3/0.7) = -0.85$. Three reports occupied add $3 \cdot 1.10$, and one report free "
         r"subtracts $1.10$. The sum is $-0.85 + 2.20 = 1.35$. So the odds are $e^{1.35} = 3.86$, and $P = 0.79$."),
    ]


@app.function
def test_posterior_matches_a_monte_carlo_count():
    # 400,000 doors at P(x) = 0.3, P(z | x) = 0.7, P(z | not x) = 0.2 give about 140,000 readings "open".
    # The share of open doors among them has a standard error of about 0.0013; P(z) has one of about 0.0008.
    # The tolerance 0.01 is more than 7 standard errors: a correct formula fails with a probability below 1e-12.
    prior, hit, false_alarm = 0.3, 0.7, 0.2
    run = simulate_doors(prior, hit, false_alarm, 400_000, seed=5)
    exact = bayes_rule(prior, hit, false_alarm)
    assert run["open"] / run["readings"] == run["share"]
    assert abs(run["share"] - exact["posterior"]) < 0.01
    assert abs(run["readings"] / 400_000 - exact["evidence"]) < 0.01
    assert abs(natural_frequencies(prior, hit, false_alarm)["share"] - exact["posterior"]) < 1e-12


@app.function
def test_simulation_spread_matches_its_standard_error():
    # 400 seeded runs of 4000 doors each. For normal draws, a sample standard deviation has a relative error of
    # about 1 / sqrt(2 (N - 1)) (Ahn and Fessler 2003, "Standard errors of mean, variance, and standard deviation
    # estimators"). Here that is 1 / sqrt(2 * 399) = 3.5 %. The tolerance 20 % is more than 5 such errors:
    # a correct formula fails with a probability below 1e-7.
    prior, hit, false_alarm = 0.3, 0.7, 0.2
    runs = [simulate_doors(prior, hit, false_alarm, 4000, seed) for seed in range(400)]
    spread = float(np.std([r["share"] for r in runs], ddof=1))
    reported = float(np.mean([r["se"] for r in runs]))
    assert abs(spread / reported - 1.0) < 0.2
    # The standard error at the exact posterior, as in the live text of section 1, matches the spread, too.
    at_exact = share_standard_error(bayes_rule(prior, hit, false_alarm)["posterior"], np.mean([r["readings"] for r in runs]))
    assert abs(spread / at_exact - 1.0) < 0.2


@app.function
def test_cab_problem_textbook_value():
    # Kahneman (2011), chapter 16, after Tversky and Kahneman (1982): 15 % of the cabs are blue,
    # the witness is right in 80 % of the cases, and Bayes rule gives 41 %.
    assert round(bayes_rule(0.15, 0.80, 0.20)["posterior"], 2) == 0.41


@app.function
def test_mammography_textbook_value():
    # Gigerenzer and Hoffrage (1995), the mammography problem: base rate 1 %, hit rate 80 %,
    # false alarm rate 9.6 %. Their answer is 7.8 %.
    assert round(100 * bayes_rule(0.01, 0.80, 0.096)["posterior"], 1) == 7.8


@app.function
def test_only_the_likelihood_ratio_matters():
    base = bayes_rule(0.15, 0.8, 0.2)["posterior"]
    for scale in (0.1, 0.5, 1.2):
        assert abs(bayes_rule(0.15, 0.8 * scale, 0.2 * scale)["posterior"] - base) < 1e-12
    # Equal rates carry no information: the posterior equals the prior.
    assert abs(bayes_rule(0.37, 0.6, 0.6)["posterior"] - 0.37) < 1e-12


@app.function
def test_likelihood_ratio_turns_prior_odds_into_posterior_odds():
    # Independent path: the odds of the posterior of the probability form against ratio * prior odds.
    for prior, hit, false_alarm in [(0.15, 0.8, 0.2), (0.01, 0.9, 0.05), (0.62, 0.3, 0.7), (0.5, 1.0, 0.01), (0.97, 0.2, 0.9)]:
        b = bayes_rule(prior, hit, false_alarm)
        assert abs(odds(b["posterior"]) / (b["ratio"] * odds(prior)) - 1.0) < 1e-12
    # The cab problem of Kahneman (2011), chapter 16: the start values of section 1 give lambda = 0.8 / 0.2 = 4.
    assert abs(bayes_rule(0.15, 0.80, 0.20)["ratio"] - 4.0) < 1e-12


@app.function
def test_odds_form_equals_repeated_bayes_rule():
    # Independent path: the probability form of Bayes rule, applied once per reading.
    prior, hit, false_alarm = 0.15, 0.8, 0.2
    belief = prior
    for n in range(1, 13):
        belief = bayes_rule(belief, hit, false_alarm)["posterior"]
        assert abs(belief - probability(posterior_odds(prior, hit / false_alarm, n))) < 1e-12


@app.function
def test_order_of_readings_does_not_matter():
    readings = [(0.9, 0.2), (0.3, 0.6), (0.7, 0.1), (0.5, 0.45)]  # (P(z_k | x), P(z_k | not x))
    results = []
    for order in (readings, readings[::-1], readings[1:] + readings[:1]):
        belief = 0.2
        for hit, false_alarm in order:
            belief = bayes_rule(belief, hit, false_alarm)["posterior"]
        results.append(belief)
    product = probability(odds(0.2) * math.prod(h / f for h, f in readings))
    assert max(results) - min(results) < 1e-12
    assert abs(results[0] - product) < 1e-12


@app.function
def test_log_odds_grow_by_a_constant_step():
    track = log_odds_track(0.3, 2.5, 20)
    assert np.allclose(np.diff(track), math.log(2.5), rtol=0.0, atol=1e-12)
    for k in (0, 7, 20):
        assert abs(math.exp(track[k]) / posterior_odds(0.3, 2.5, k) - 1.0) < 1e-12


@app.function
def test_readings_to_flip_matches_brute_force():
    # Exact brute force with integers on every slider state of section 2: P(x) = a / 100 and lambda = b / 10.
    # After k readings the odds are a b^k / ((100 - a) 10^k). Integers have no round-off, so a tie at 0.5 stays a tie.
    for a in range(1, 100):
        for b in range(1, 101):
            if b == 10:
                assert readings_to_flip(a / 100, b / 10) is None
                continue
            k, num, den = 0, a, 100 - a
            while (num <= den) if b > 10 else (num >= den):
                num, den, k = num * b, den * 10, k + 1
            assert readings_to_flip(a / 100, b / 10) == k
    # Ties that need the 1e-9 guard: there the float r falls just below a whole number, for example 0.9999999999999998.
    assert readings_to_flip(0.1, 9.0) == 2 and readings_to_flip(0.4, 1.5) == 2 and readings_to_flip(0.1, 3.0) == 3
    # P(x) = 0.5 is a tie before any reading: one reading is needed in either direction.
    assert readings_to_flip(0.5, 4.0) == 1 and readings_to_flip(0.5, 0.5) == 1


@app.function
def test_live_equations_hold_for_the_shown_numbers():
    # Recompute the live equations of section 2 from their shown, rounded numbers on a grid of slider states.
    def value(text):
        if r"\times" in text:
            mantissa, power = text.split(r" \times 10^")
            assert 1.0 <= float(mantissa) < 10.0  # normalized: never 10.00 x 10^4
            return float(mantissa) * 10.0 ** int(power.strip("{}"))
        return float(text.strip("()"))

    for a in sorted(set(range(1, 100, 6)) | {24, 50, 99}):
        for b in range(1, 101):
            for n in range(0, 31):
                shown = odds_line_numbers(a / 100, b / 10, n)
                o_n = value(shown["on"])
                unit = 10.0 ** (int(f"{o_n:e}".split("e")[1]) - 3)  # last digit of 4 significant digits
                assert abs((b / 10) ** n * value(shown["o0"]) - o_n) <= unit
                assert value(shown["p"]) <= o_n  # P = O / (1 + O) is below O
                assert abs(value(shown["l0"]) + n * value(shown["step_term"]) - value(shown["ln"])) < 0.0015
                assert value(shown["step_term"]) == value(shown["step"])


@app.function
def test_quiz_answers():
    # Footing: 21 of 30 open doors read open (0.7), the joint share 0.21, the evidence 0.35 and its traps.
    counts = natural_frequencies(0.3, 0.7, 0.2, total=100)
    assert (counts["x"], counts["hits"]) == (30.0, 21.0)
    assert abs(counts["hits"] / counts["x"] - 0.7) < 1e-12 and abs(counts["hits"] / 100 - 0.21) < 1e-12
    assert abs(bayes_rule(0.3, 0.7, 0.2)["evidence"] - 0.35) < 1e-12
    assert abs((0.7 + 0.2) / 2 - 0.45) < 1e-12 and abs(0.7 * 0.3 - 0.21) < 1e-12
    assert abs(math.log(2.0) + math.log(8.0) - math.log(16.0)) < 1e-12
    # Section 1: base rate 0.01 gives 0.039 (hits 0.008, false alarms 0.198); halving both rates keeps 0.414.
    low = bayes_rule(0.01, 0.8, 0.2)
    assert f"{low['posterior']:.3f}" == "0.039" and round(low["posterior"], 2) == 0.04
    assert abs(0.01 * 0.8 - 0.008) < 1e-15 and abs(0.99 * 0.2 - 0.198) < 1e-15
    assert f"{bayes_rule(0.15, 0.8, 0.2)['posterior']:.3f}" == "0.414"
    assert abs(bayes_rule(0.15, 0.4, 0.1)["posterior"] - bayes_rule(0.15, 0.8, 0.2)["posterior"]) < 1e-12
    # Section 2: odds after two readings with lambda = 4 from P(x) = 0.15, and the three traps.
    assert f"{posterior_odds(0.15, 4.0, 2):.2f}" == "2.82" and f"{posterior_odds(0.15, 4.0, 1):.2f}" == "0.71"
    assert f"{odds(0.15) * 2 * 4.0:.2f}" == "1.41" and f"{0.15 * 4.0**2:.2f}" == "2.40"
    # Log odds -2.0 plus 0.5 per reading: a tie at 4 readings, the pass at 5; log 0.5 is passed at 3 readings.
    prior = probability(math.exp(-2.0))
    track = log_odds_track(prior, math.exp(0.5), 5)
    assert abs(track[4]) < 1e-12 and readings_to_flip(prior, math.exp(0.5)) == 5
    assert min(k for k in range(6) if track[k] > math.log(0.5)) == 3
    # Prediction 1: the start values of section 1 give 41 % (traps: the hit rate, the base rate, the joint 0.12).
    start = bayes_rule(0.15, 0.8, 0.2)
    assert f"{100 * start['posterior']:.0f}" == "41" and abs(0.8 * 0.15 - 0.12) < 1e-12
    # Prediction 2: a second independent reading gives 0.74; the first jump added again gives 0.68.
    assert f"{start['posterior']:.2f}" == "0.41" and f"{probability(posterior_odds(0.15, 4.0, 2)):.2f}" == "0.74"
    assert f"{0.15 + 2 * (start['posterior'] - 0.15):.2f}" == "0.68"
    assert [f"{posterior_odds(0.15, 4.0, n):.2f}" for n in range(3)] == ["0.18", "0.71", "2.82"]
    # The cue on the odds form: prior odds 1/4 and posterior odds 1 give the likelihood ratio 4.
    assert abs(1.0 / 0.25 - 4.0) < 1e-12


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
    # Each wrong option has a note. Each cue and each practice problem names ids of the map; every node has a cue.
    assert all(isinstance(c[3], dict) and all(n.strip() for n in c[3].values()) for c in quiz_cards())
    ids = {t[0] for t in given_truths()} | {n[0] for n in idea_map()}
    assert {t for t, _, _ in cue_cards()} <= ids and {n[0] for n in idea_map()} <= {t for t, _, _ in cue_cards()}
    assert all(set(p[1]) <= ids for p in practice_cards())


@app.function
def test_practice_answers():
    # Chips: 20 faulty of 1000, 19 of them flagged; 98 of the 980 good chips flagged; 19 of 117 flags: 0.16.
    chips = natural_frequencies(0.02, 0.95, 0.10, total=1000)
    counts = (chips["x"], chips["hits"], chips["false_alarms"], chips["not_x"])
    assert tuple(round(c) for c in counts) == (20, 19, 98, 980) and round(chips["hits"] + chips["false_alarms"]) == 117
    assert f"{chips['share']:.2f}" == "0.16" and abs(chips["share"] - bayes_rule(0.02, 0.95, 0.10)["posterior"]) < 1e-12
    # Two robots: two independent reports give 0.74; one report, logged twice, still gives 0.41.
    assert f"{odds(0.15):.2f}" == "0.18" and f"{posterior_odds(0.15, 4.0, 2):.2f}" == "2.82"
    assert f"{probability(posterior_odds(0.15, 4.0, 2)):.2f}" == "0.74"
    assert f"{posterior_odds(0.15, 4.0, 1):.2f}" == "0.71" and f"{probability(posterior_odds(0.15, 4.0, 1)):.2f}" == "0.41"
    # Map cell: log odds -0.85 + 2 * 1.10 = 1.35, odds 3.86, P = 0.79. Bayes rule four times gives the same.
    start = math.log(odds(0.3))
    end = start + 3 * math.log(3.0) - math.log(3.0)
    assert (f"{start:.2f}", f"{math.log(3.0):.2f}", f"{2 * math.log(3.0):.2f}") == ("-0.85", "1.10", "2.20")
    assert f"{end:.2f}" == "1.35" and f"{math.exp(end):.2f}" == "3.86" and f"{probability(math.exp(end)):.2f}" == "0.79"
    belief = 0.3
    for ratio in (3.0, 3.0, 1.0 / 3.0, 3.0):
        belief = probability(ratio * odds(belief))
    assert abs(belief - probability(math.exp(end))) < 1e-12


@app.function
def test_answer_summary():
    # One visit: a sure right footing answer, a lucky guess, an open question, a confident error and a gap.
    levels = confidence_levels()
    footing = [c for c in quiz_cards() if c[0] == "footing"]
    first = [c for c in quiz_cards() if c[0] == 1]
    wrong = next(iter(first[0][3]))
    visit = [("footing", [footing[0][2], footing[1][2], None], [levels[3], levels[1], None]),
             (1, [wrong, first[1][2]], [levels[2], levels[0]])]
    s = answer_summary(visit)
    assert (s["right"], s["wrong"], s["open"], s["gap"]) == (2, 1, 1, 1)
    assert s["confident_errors"] == [(1, 1)] and s["lucky"] == [("footing", 2)] and s["reread"] == ["footing", 1]
    assert summary_markdown(answer_summary([])).startswith("No check answered yet")
    assert "section 1, question 1" in summary_markdown(s) and "the footing quiz, question 2" in summary_markdown(s)
    # The note of a wrong pick comes first in the feedback.
    assert quiz_feedback(1, [wrong, None])[0][1].startswith(f"You picked: {wrong}. {first[0][3][wrong]}")


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Bayes rule and base rates

    A robot drives along a corridor, and its door detector reports "open". How sure should the robot be?
    Bayes rule answers from the error rates of the detector and the base rate, the share of open doors.

    | Where this idea lives in the repository | File |
    |---|---|
    | Bayes rule lesson, Freiburg sheet 03: `bayes_rule`, `natural_frequencies`, `repeated_measurements` | [`mobile_robotics/sheet03_bayes/`](../../mobile_robotics/sheet03_bayes/README.md), [`exercise.py`](../../mobile_robotics/sheet03_bayes/exercise.py) |
    | Bayes rule over two places, sheet 05 Ex 1c: `posterior` | [`mobile_robotics/sheet05_sensor_models/`](../../mobile_robotics/sheet05_sensor_models/README.md), [`exercise.py`](../../mobile_robotics/sheet05_sensor_models/exercise.py) |
    | Odds and log odds of one map cell, sheet 08 Ex 2: `prob_to_logodds`, `logodds_to_prob` | [`mobile_robotics/sheet08_mapping/`](../../mobile_robotics/sheet08_mapping/README.md), [`exercise.py`](../../mobile_robotics/sheet08_mapping/exercise.py) |

    Notation: $x$ means "the door stands open", and $\neg x$ means "the door stands closed". The reading $z$ is the report "open".
    All logarithms here are natural logarithms.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    footing_quiz = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group("footing")])
    sure_footing = mo.ui.array(
        [mo.ui.radio(options=confidence_levels(), label="How sure are you?", inline=True) for _ in footing_quiz]
    )
    mo.vstack(
        [
            mo.md(r"""
            ## Before you start

            These questions check what this notebook builds on. Pick an answer and say how sure you are.
            Then open its line below. A wrong answer names the notebook to read first.
            """),
            *[_x for _pair in zip(footing_quiz, sure_footing) for _x in _pair],
        ]
    )
    return footing_quiz, sure_footing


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
    predict_bayes = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group("predict 1")])
    mo.vstack(
        [
            mo.md(r"""
            ## 1. Bayes rule: weigh each cause by how often it occurs

            Predict before you read on. A wrong guess is fine: this section answers it.
            """),
            *predict_bayes,
        ]
    )
    return (predict_bayes,)


@app.cell(hide_code=True)
def _(mo, predict_bayes):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback("predict 1", predict_bayes.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The robot knows the error rates of its detector: $P(z \mid x)$ and $P(z \mid \neg x)$.
    But it needs the reverse, $P(x \mid z)$. How does it turn a conditional around?
    The report "open" has two possible causes. Either the door stands open and the detector works.
    Or the door stands closed and the detector errs.
    The product rule (T1) links the two conditionals, and the sum over both causes (T2) gives $P(z)$.
    Together they give Bayes rule. It weighs each cause by its prior:

    $$P(x \mid z) = \eta\, P(z \mid x)\, P(x), \qquad \eta^{-1} = P(z \mid x)\, P(x) + P(z \mid \neg x)\, P(\neg x).$$

    The normalizer $\eta$ makes the two weights sum to one. The prior $P(x)$ is the base rate.
    Source: Thrun, Burgard and Fox, *Probabilistic Robotics* (2005), section 2.2, and Freiburg deck `05-prob-intro` p14-15.

    The formula below starts at the numbers of the prediction, and the plot answers it.
    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    sensor = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"P(x \mid z) &= \eta\, P(z \mid x)\, P(x) = \eta \cdot \note{h}{\tangle{hit}} \cdot \note{p}{\tangle{prior}} \\"
                r"\eta^{-1} &= \tangle{hit} \cdot \tangle{prior} + \note{f}{\tangle{fa}} \cdot (1 - \tangle{prior})"
                r"\end{aligned}"
            ),
            parameters={
                "hit": {"value": 0.80, "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2, "color": DATA},
                "prior": {"value": 0.15, "min_value": 0.01, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "fa": {"value": 0.20, "min_value": 0.01, "max_value": 1.0, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={
                "h": {"text": "hit rate: reads open at open doors", "side": "top"},
                "p": {"text": "base rate: share of open doors", "side": "top"},
                "f": {"text": "false alarms: reads open at closed doors", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (sensor,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, sensor):
    _v, _v0 = sensor.values, sensor.committed_values
    bayes = bayes_rule(_v["prior"], _v["hit"], _v["fa"])
    counts = natural_frequencies(_v["prior"], _v["hit"], _v["fa"], total=10_000)
    simulated = simulate_doors(_v["prior"], _v["hit"], _v["fa"], 20_000, seed=4)
    # The standard error at the exact posterior. The plug-in value of the simulation is 0 for a share of 0 or 1.
    _se = share_standard_error(bayes["posterior"], simulated["readings"])
    _gap = abs(simulated["share"] - bayes["posterior"]) / _se
    # Each reading "open" sits under its door: the hits under the open doors, the false alarms under the closed doors.
    _parts = [
        ("all 10,000 doors", "open door", 0.0, counts["x"]),
        ("all 10,000 doors", "closed door", counts["x"], 10_000.0),
        ("doors that read open", "hit", 0.0, counts["hits"]),
        ("doors that read open", "false alarm", counts["x"], counts["x"] + counts["false_alarms"]),
    ]
    # The legend names carry the counts, so a bar too narrow for its label still shows its number.
    _names = [f"{p}: {b - a:.0f}" for _, p, a, b in _parts]
    _bars = [{"row": r, "part": name, "x1": float(a), "x2": float(b), "mid": float((a + b) / 2),
              "label": f"{b - a:.0f}" if b - a >= 900 else "", "dark": p == "closed door"}
             for (r, p, a, b), name in zip(_parts, _names)]
    doors_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 140,
            x: { domain: [0, 10000], grid: true, label: "number of doors" },
            y: { domain: ["all 10,000 doors", "doors that read open"], label: null },
            color: { legend: true, domain: names, range: ["#a23b78", "#cfcfcf", "#147a68", "#b45b1b"] },
            marks: [
                Plot.barX(bars, { y: "row", x1: "x1", x2: "x2", fill: "part", inset: 1 }),
                Plot.text(bars.filter(d => !d.dark),
                          { y: "row", x: "mid", text: "label", fill: "white", fontSize: 12, fontWeight: 600 }),
                Plot.text(bars.filter(d => d.dark),
                          { y: "row", x: "mid", text: "label", fill: "#222222", fontSize: 12, fontWeight: 600 }),
            ],
        })
        """,
        variables={"bars": _bars, "names": _names},
        width=520,
        height=200,
    )
    _grid = np.linspace(0.0, 1.0, 101)
    _now = bayes_rule(_grid, _v["hit"], _v["fa"])["posterior"]
    _then = bayes_rule(_grid, _v0["hit"], _v0["fa"])["posterior"]
    curve_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, 1], grid: true, label: "base rate P(x)" },
            y: { domain: [0, 1], grid: true, label: "P(x | z)" },
            marks: [
                Plot.line(diagonal, { x: "p", y: "q", stroke: "#888888", strokeDasharray: "1,4" }),
                Plot.line(before, { x: "p", y: "q", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "p", y: "q", stroke: "#222222", strokeWidth: 2 }),
                Plot.ruleX(point, { x: "p", y1: 0, y2: "q", stroke: "#a23b78", strokeWidth: 2 }),
                Plot.dot(beforePoint, { x: "p", y: "q", stroke: "#888888", strokeWidth: 1.5, r: 7 }),
                Plot.dot(point, { x: "p", y: "q", fill: "#222222", r: 5 }),
            ],
        })
        """,
        variables={
            "curve": [{"p": float(p), "q": float(q)} for p, q in zip(_grid, _now)],
            "before": [{"p": float(p), "q": float(q)} for p, q in zip(_grid, _then)],
            "diagonal": [{"p": 0.0, "q": 0.0}, {"p": 1.0, "q": 1.0}],
            "point": [{"p": float(_v["prior"]), "q": float(bayes["posterior"])}],
            "beforePoint": [{"p": float(_v0["prior"]),
                             "q": float(bayes_rule(_v0["prior"], _v0["hit"], _v0["fa"])["posterior"])}],
        },
        width=380,
        height=260,
    )
    mo.vstack(
        [
            sensor,
            mo.hstack([doors_plot, curve_plot], justify="start", gap=1),
            mo.md(
                rf"""
                Of 10,000 doors, {counts["x"]:.0f} stand open and {counts["not_x"]:.0f} stand closed.
                The detector reads "open" at {counts["hits"]:.0f} open doors and at {counts["false_alarms"]:.0f} closed doors.
                So $P(x \mid z) = {counts["hits"]:.0f} / ({counts["hits"]:.0f} + {counts["false_alarms"]:.0f}) = {sig_latex(counts["share"], 3)}$.
                Gigerenzer and Hoffrage (1995) show that such counts make Bayes rule easier.
                The formula agrees: $\eta = 1 / {bayes["evidence"]:.4f} = {bayes["eta"]:.3f}$ and $\eta \cdot {_v["hit"]:.2f} \cdot {_v["prior"]:.2f} = {sig_latex(bayes["posterior"], 3)}$.
                A seeded simulation of 20,000 doors gives $m = {simulated["readings"]}$ readings "open".
                Of these, {simulated["open"]} come from open doors: a share of ${sig_latex(simulated["share"], 3)}$.
                At the exact value $q = P(x \mid z)$, that share has the standard error $\sqrt{{q (1 - q) / m}} = {sig_latex(_se, 2)}$.
                So the count lies {_gap:.1f} standard errors from the formula.
                The notebook `06_sampling_monte_carlo.py` shows that most random counts stay within 2 standard errors.

                Left: open doors (magenta), closed doors (gray), hits (teal) and false alarms (orange).
                Each reading "open" sits under its door. Right: $P(x \mid z)$ for every base rate (black).
                The dotted diagonal means "no information".
                While you drag, the dashed gray curve and the gray ring keep the state from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return (bayes,)


@app.cell(hide_code=True)
def _(bayes, mo, sensor):
    _v = sensor.values
    mo.md(rf"""
    **Analogy.** Most beeps of a beach metal detector come from bottle caps, because caps are far more common than rings.
    A detector that seldom beeps at caps changes this, but a more sensitive detector barely does.

    **Do.** Predict first, then drag to check:

    1. Drag the base rate $P(x)$ down to 0.01. Is $P(x \mid z)$ then closer to the hit rate or to the base rate?
    2. Halve both detector rates. Does $P(x \mid z)$ change?
    3. Set the false alarm rate equal to the hit rate. What does the report tell the robot now?

    **Observe.** The report multiplies the odds $P(x) / P(\neg x)$ by $\lambda = P(z \mid x) / P(z \mid \neg x) = {sig_latex(bayes["ratio"], 3)}$.
    Section 2 explains odds. Here the report moves the belief from the base rate ${_v["prior"]:.2f}$ to ${sig_latex(bayes["posterior"], 3)}$.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_bayes = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    sure_bayes = mo.ui.array(
        [mo.ui.radio(options=confidence_levels(), label="How sure are you?", inline=True) for _ in check_bayes]
    )
    mo.vstack(
        [
            mo.md("Check section 1 before you go on. Answer, say how sure you are, then open the line below."),
            *[_x for _pair in zip(check_bayes, sure_bayes) for _x in _pair],
        ]
    )
    return check_bayes, sure_bayes


@app.cell(hide_code=True)
def _(check_bayes, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_bayes.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    predict_odds = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group("predict 2")])
    mo.vstack(
        [
            mo.md(r"""
            ## 2. Odds: each reading multiplies the odds

            Predict before you read on. A wrong guess is fine: this section answers it.
            """),
            *predict_odds,
        ]
    )
    return (predict_odds,)


@app.cell(hide_code=True)
def _(mo, predict_odds):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback("predict 2", predict_odds.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    One report seldom settles the question, so the robot reads again and again.
    Section 1 needs a new normalizer $\eta$ after every reading. Can the robot skip it?
    Odds compare the two causes directly: $O(x) = P(x) / P(\neg x)$. The way back is $P(x) = O / (1 + O)$.
    Divide Bayes rule for $x$ by Bayes rule for $\neg x$. The normalizer $\eta$ cancels, and the odds form remains:

    $$\text{posterior odds} = \text{likelihood ratio} \times \text{prior odds}, \qquad \lambda = \frac{P(z \mid x)}{P(z \mid \neg x)}.$$

    Now the robot gets $n$ readings $z_{1:n}$, each one the report "open", independent given the state (T3).
    Each one multiplies the odds by the same $\lambda$. After $n$ readings the odds are $O_n = \lambda^n O_0$, from the prior odds $O_0$.
    The logarithm turns the product into a sum (T4): $\log O_n = \log O_0 + n \log \lambda$. Occupancy grids use this sum in every cell.
    A reading "closed" has its own ratio $(1 - P(z \mid x)) / (1 - P(z \mid \neg x))$, below 1 when $\lambda > 1$.
    Mixed readings add their own log ratios. One reading used twice is no second reading: sheet 03 shows this trap.
    Sources: Jaynes, *Probability Theory* (2003), chapter 4; Thrun et al. (2005), section 4.2; Freiburg deck `12-occupancy-mapping` p26-30.
    Drag $n$ to 2 below: the right plot then answers the prediction.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, WEIGHT, mo):
    n_max = 30
    repeat = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\underbrace{O(x \mid z_{1:n})}_{\text{posterior odds}} &= "
                r"\underbrace{\note{lr}{\tangle{lam}}^{\,n}}_{\text{likelihood ratio}^{\,n}} \cdot "
                r"\underbrace{\frac{\note{p}{\tangle{p0}}}{1 - \tangle{p0}}}_{\text{prior odds}} \\"
                r"\log O(x \mid z_{1:n}) &= \log \frac{\tangle{p0}}{1 - \tangle{p0}} + \note{nn}{\tangle{n}} \cdot \log \tangle{lam}"
                r"\end{aligned}"
            ),
            parameters={
                "lam": {"value": 4.0, "min_value": 0.1, "max_value": 10.0, "step": 0.1, "digits": 1, "color": DATA},
                "p0": {"value": 0.15, "min_value": 0.01, "max_value": 0.99, "step": 0.01, "digits": 2, "color": WEIGHT},
                "n": {"value": 3, "min_value": 0, "max_value": n_max, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "lr": {"text": "likelihood ratio: hit rate over false alarms", "side": "top"},
                "p": {"text": "base rate before any reading", "side": "top"},
                "nn": {"text": "readings \"open\", independent given x", "side": "bottom"},
            },
            theme="light",
        )
    )
    return n_max, repeat


@app.cell(hide_code=True)
def _(ObservablePlot, mo, repeat):
    _v, _v0 = repeat.values, repeat.committed_values
    n_read = int(round(_v["n"]))
    flip = readings_to_flip(_v["p0"], _v["lam"])
    # Show the readings up to n and up to the flip, with a margin of two, and at least 10.
    _k_max = max(10, n_read + 2, (flip or 0) + 2)
    track = log_odds_track(_v["p0"], _v["lam"], _k_max)
    _then = log_odds_track(_v0["p0"], _v0["lam"], _k_max)
    shown = odds_line_numbers(_v["p0"], _v["lam"], n_read)
    _rows =[{"k": k, "l": float(l), "p": float(probability(math.exp(l))), "taken": k <= n_read}
             for k, l in enumerate(track)]
    _before = [{"k": k, "l": float(l), "p": float(probability(math.exp(l)))} for k, l in enumerate(_then)]
    _steps = [{"k": k, "lo": float(track[k - 1]), "hi": float(track[k])} for k in range(1, n_read + 1)]
    _shared = {"rows": _rows, "before": _before, "steps": _steps, "n": n_read, "kmax": _k_max}
    log_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, kmax], label: "readings k" },
            y: { grid: true, label: "log odds" },
            marks: [
                Plot.ruleX([n], { stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.ruleY([0], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "k", y: "l", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "k", y: "l", stroke: "#bbbbbb" }),
                Plot.ruleX(steps, { x: "k", y1: "lo", y2: "hi", stroke: "#147a68", strokeWidth: 3 }),
                Plot.dot(rows.filter(d => d.taken), { x: "k", y: "l", fill: "#222222", r: 3 }),
                Plot.dot(rows.filter(d => !d.taken), { x: "k", y: "l", fill: "#bbbbbb", r: 2.5 }),
                Plot.dot(rows.slice(0, 1), { x: "k", y: "l", fill: "#a23b78", r: 6 }),
            ],
        })
        """,
        variables=_shared,
        width=450,
        height=260,
    )
    prob_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { domain: [0, kmax], label: "readings k" },
            y: { domain: [0, 1], grid: true, label: "P(x | z_1:k)" },
            marks: [
                Plot.ruleX([n], { stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.ruleY([0.5], { stroke: "#888888", strokeDasharray: "2,3" }),
                Plot.line(before, { x: "k", y: "p", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "k", y: "p", stroke: "#bbbbbb" }),
                Plot.line(rows.filter(d => d.taken), { x: "k", y: "p", stroke: "#222222", strokeWidth: 2 }),
                Plot.dot(rows.filter(d => d.taken), { x: "k", y: "p", fill: "#222222", r: 3 }),
                Plot.dot(rows.slice(0, 1), { x: "k", y: "p", fill: "#a23b78", r: 6 }),
            ],
        })
        """,
        variables=_shared,
        width=450,
        height=260,
    )
    _readings = "reading" if n_read == 1 else "readings"
    mo.vstack(
        [
            repeat,
            mo.hstack([log_plot, prob_plot], justify="start", gap=1),
            mo.md(
                rf"""
                After $n = {n_read}$ {_readings} "open" the odds are $O_n = \lambda^n O_0 = {_v["lam"]:.1f}^{{{n_read}}} \cdot {shown["o0"]} = {shown["on"]}$.
                So $P(x \mid z_{{1:n}}) = O_n / (1 + O_n) = {shown["p"]}$.
                In log odds: $\log O_n = \log O_0 + n \log \lambda = {shown["l0"]} + {n_read} \cdot {shown["step_term"]} = {shown["ln"]}$.

                Left: log odds after $k$ readings. Right: $P(x \mid z_{{1:k}})$.
                The dotted lines mark log odds 0, which is $P = 0.5$.
                Magenta: the base rate. Teal: the step $\log \lambda$ of each reading so far. Purple: reading $n$.
                Gray: later readings. While you drag, the dashed gray lines keep the state from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return flip, shown


@app.cell(hide_code=True)
def _(flip, mo, n_max, repeat, shown):
    _v = repeat.values
    if flip is None:
        _passes = r"With $\lambda = 1$ no reading moves the belief. The dots stay flat."
    elif flip == 0:
        _passes = "The base rate already lies on the side that the readings favor."
    else:
        _readings = "reading" if flip == 1 else "readings"
        _passes = f'From the base rate {_v["p0"]:.2f}, the belief passes 0.5 after {flip} {_readings} "open".'
        if flip > n_max:
            _passes += f" The slider for $n$ stops at {n_max}, but the gray part of each plot reaches the crossing."
    mo.md(rf"""
    **Analogy.** Log odds work like a bank balance: the base rate opens it, and each reading "open" pays in $\log \lambda$.
    A ratio below 1 makes each payment a withdrawal, and the belief flips when the balance crosses zero.

    **Do.** Predict first, then drag to check:

    1. Set $n = 1$ and keep $\lambda = 4.0$ and $P(x) = 0.15$. Predict $P(x \mid z_{{1:1}})$. Then press Reset in section 1 and compare.
    2. Drag the base rate $P(x)$ down to 0.01. How many readings "open" does the robot need before $P(x \mid z_{{1:n}})$ passes 0.5?
    3. Drag $\lambda$ below 1, as for a reading "closed". Which way do the teal steps point now?

    **Observe.** Each reading "open" adds $\log \lambda = {shown["step"]}$ to the log odds.
    Equal steps put the black dots of the left plot on a straight line. {_passes}
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_odds = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    sure_odds = mo.ui.array(
        [mo.ui.radio(options=confidence_levels(), label="How sure are you?", inline=True) for _ in check_odds]
    )
    mo.vstack(
        [
            mo.md("Check section 2 before you go on. Answer, say how sure you are, then open the line below."),
            *[_x for _pair in zip(check_odds, sure_odds) for _x in _pair],
        ]
    )
    return check_odds, sure_odds


@app.cell(hide_code=True)
def _(check_odds, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_odds.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: Bayes rule and the normalizer": mo.md(r"""
            Why start from the joint probability? It holds $x$ and $z$ at once, so it links $P(z \mid x)$ to $P(x \mid z)$.
            The product rule (T1) writes the joint probability in two ways:

            $$P(x, z) = P(z \mid x)\, P(x) = P(x \mid z)\, P(z).$$

            Divide by $P(z)$: $P(x \mid z) = P(z \mid x)\, P(x) / P(z)$.
            Why total probability? The robot does not know $P(z)$, but it knows the detector rates.
            The law of total probability (T2) gives $P(z) = P(z \mid x)\, P(x) + P(z \mid \neg x)\, P(\neg x)$.
            The value $\eta = 1/P(z)$ is the same for $x$ and $\neg x$, so it only rescales the two weights.
            Scale both detector rates by the same factor $c$. Then $\eta^{-1}$ scales by $c$, too, and $c$ cancels: only their ratio counts.
            Why a standard error? The simulation counts a finite number of doors, so its share scatters.
            In the simulation, each reading "open" comes from an open door with the probability $q = P(x \mid z)$.
            The share of $m$ such independent yes/no draws has the standard error $\sqrt{q(1-q)/m}$.
            This is $\sigma/\sqrt{m}$ of sheet 00, Ex 3, with the variance $\sigma^2 = q(1-q)$ of one draw.
            The test `test_posterior_matches_a_monte_carlo_count` counts simulated doors.
            The test `test_simulation_spread_matches_its_standard_error` checks the standard error over 400 seeds.
            The test `test_only_the_likelihood_ratio_matters` scales both rates.
            The test `test_cab_problem_textbook_value` reproduces the cab problem of Kahneman (2011): the start values of section 1.
            The test `test_mammography_textbook_value` reproduces 7.8 % from Gigerenzer and Hoffrage (1995).
            """),
            "Derivation: the odds form and log odds": mo.md(r"""
            Why divide? Both lines carry the same unknown $\eta$, and a ratio drops it.
            Write Bayes rule for $x$ and for $\neg x$, then divide the two lines:

            $$\frac{P(x \mid z)}{P(\neg x \mid z)} = \frac{\eta\, P(z \mid x)\, P(x)}{\eta\, P(z \mid \neg x)\, P(\neg x)} = \lambda\, O(x).$$

            The factor $\eta$ appears above and below the fraction bar, so it cancels.
            Why assume independence? Without it, $P(z_{1:n} \mid x)$ needs a model of all readings at once.
            Assume that the readings are independent given the state (T3, deck `05-prob-intro` p22).
            Then $P(z_{1:n} \mid x) = \prod_k P(z_k \mid x)$, and so $O(x \mid z_{1:n}) = O(x) \prod_k \lambda_k$.
            A product ignores the order of its factors, so the order of the readings does not matter.
            Why take the logarithm? A sum needs one addition per reading.
            The logarithm turns the product into the sum (T4) $\log O_n = \log O_0 + \sum_k \log \lambda_k$.
            If each reading is the report "open", every $\lambda_k$ equals $\lambda$, and the sum is $n \log \lambda$.
            For $\lambda \neq 1$ the belief sits at 0.5 when $\log O_n = 0$, so at $n = -\log O_0 / \log \lambda$.
            The next whole number above it passes 0.5. A negative $n$ means zero readings: the prior already lies on that side.
            Tests: `test_likelihood_ratio_turns_prior_odds_into_posterior_odds`, `test_odds_form_equals_repeated_bayes_rule`, `test_order_of_readings_does_not_matter`.
            More tests: `test_log_odds_grow_by_a_constant_step`, `test_readings_to_flip_matches_brute_force`, `test_live_equations_hold_for_the_shown_numbers`.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _p, _h, _f = 0.02, 0.90, 0.05
    _c = natural_frequencies(_p, _h, _f, total=1000)
    _b = bayes_rule(_p, _h, _f)
    _k = readings_to_flip(_p, _b["ratio"])
    _o1, _ok = posterior_odds(_p, _b["ratio"], 1), posterior_odds(_p, _b["ratio"], _k)
    mo.vstack(
        [
            mo.md(rf"""
            ## 3. Teach back

            **Teach back.** A robot in a hall checks floor cells for people. On its map, {100 * _p:.0f} % of the cells hold a person.
            Its person detector fires at {100 * _h:.0f} % of the people and at {100 * _f:.0f} % of the empty cells. It fires once at a cell.
            Is a person there now likely? How many firings at that cell, independent given the state, make a person more likely than not?
            Explain both to a friend, the first with counts. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            No. Picture 1000 cells: {_c["x"]:.0f} hold a person, and the detector fires at {_c["hits"]:.0f} of them.
            It also fires at {_c["false_alarms"]:.0f} of the {_c["not_x"]:.0f} empty cells.
            So only {_c["hits"]:.0f} of {_c["hits"] + _c["false_alarms"]:.0f} alarms come from people: $P = {_b["posterior"]:.2f}$.
            In odds: $\lambda \cdot O(x) = {_b["ratio"]:.0f} \cdot {odds(_p):.4f} = {_o1:.3f}$,
            which is the probability ${probability(_o1):.2f}$ again.
            Each further firing multiplies the odds by $\lambda = {_b["ratio"]:.0f}$ again.
            After {_k} firings the odds are ${_ok:.2f}$ and $P = {probability(_ok):.2f}$: a person is more likely than not.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread sections 1 and 2 and the two derivations.
            Then do Ex 1a and 1b of [sheet 03](../../mobile_robotics/sheet03_bayes/README.md): the same count table, for taxis.
            Read deck `05-prob-intro` pages 14 to 24 of the Freiburg course (private copy).
            Thrun et al. (2005), section 2.2, explains the same rule.
            Kahneman (2011), chapter 16, shows how often people ignore base rates.
            Gigerenzer and Hoffrage (1995) show that counts make Bayes rule easier.
            The table below lists the checks of this visit that you missed, did not know or only guessed.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(check_bayes, check_odds, footing_quiz, mo, sure_bayes, sure_footing, sure_odds):
    _visit = answer_summary(
        [
            ("footing", footing_quiz.value, sure_footing.value),
            (1, check_bayes.value, sure_bayes.value),
            (2, check_odds.value, sure_odds.value),
        ]
    )
    mo.vstack(
        [
            mo.md("Your answers in this visit. The table follows the checks above as you answer them."),
            mo.md(summary_markdown(_visit)),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 4. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _items = []
    for _k, (_mode, _ids, _statement, _hints, _solution) in enumerate(practice_cards(), start=1):
        _items += [
            mo.md(f"### Problem {_k}\n\n{_statement}"),
            mo.accordion(
                {"Hint 1": mo.md(_hints[0]), "Hint 2": mo.md(_hints[1]), "Hint 3": mo.md(_hints[2]),
                 "Solution": mo.md(_solution)}
            ),
        ]
    mo.vstack(
        [
            mo.md(r"""
            ## 5. Practice on a later day

            Come back in a day or more, when this notebook has left your mind.
            Each problem needs an idea of this notebook, but it does not name the idea.
            Recall after a pause makes a memory last longer than recall at once (Cepeda et al. 2006).
            Solve each problem on paper first. If you are stuck, open one hint at a time, and the solution last.
            """),
            *_items,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
