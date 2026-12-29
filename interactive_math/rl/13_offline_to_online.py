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
def chain_task():
    """The toy of section 1: a robot carries a cube over H control steps to the goal, which pays 1.

    At each step it can also drop the cube into a tray, which pays `tray` at once and ends the episode. The demonstrations
    always go on. explore: share of random actions online. strength: how many updates one batch share buys in one round.
    """
    return {"H": 20, "gamma": 0.99, "tray": 0.5, "explore": 0.1, "strength": 10.0, "temperature": 0.02, "rounds": 120}


@app.function
def go_values():
    """True value of going on at each step, if the robot always goes on: gamma^(H - 1 - s)."""
    k = chain_task()
    return k["gamma"] ** np.arange(k["H"] - 1, -1, -1)


@app.function
def safe_error():
    """The gap between the goal and the tray at the first step, where it is smallest: gamma^(H - 1) - tray."""
    return float(go_values()[0]) - chain_task()["tray"]


@app.function
def sigmoid(x):
    """1 / (1 + e^-x) without overflow."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


@app.function
def run_switch(e_data, e_unseen, rho, rounds=None):
    """The first online rounds after offline training, as exact averages (no random numbers).

    The offline critic is wrong by e_data on the demonstrated action "go on" and by e_unseen on the action "tray".
    One round: play one episode, store it, then update the critic table from a batch with the offline share rho. Each entry
    moves toward its Bellman target in proportion to its share of the batch. The three inputs can be arrays.
    Returns the success rate of the policy for rounds 0, 1, ... and the critic at every step: (inputs, rounds, steps, 2).
    """
    k, v = chain_task(), go_values()
    e_data, e_unseen, rho = np.broadcast_arrays(*(np.atleast_1d(np.asarray(x, dtype=float)) for x in (e_data, e_unseen, rho)))
    go, tray = v + e_data[:, None], np.full(v.shape, k["tray"]) + e_unseen[:, None]
    seen_go, seen_tray = np.zeros_like(go), np.zeros_like(go)
    success, history = [], []
    for _ in range((rounds or k["rounds"]) + 1):
        p = sigmoid((go - tray) / k["temperature"])
        success.append(np.prod(p, axis=1))
        history.append(np.stack([go, tray], axis=2))
        play = 0.5 * k["explore"] + (1.0 - k["explore"]) * p
        reach = np.concatenate([np.ones((len(go), 1)), np.cumprod(play, axis=1)[:, :-1]], axis=1)
        seen_go, seen_tray = seen_go + reach * play, seen_tray + reach * (1.0 - play)
        total = (seen_go + seen_tray).sum(axis=1, keepdims=True)
        share_go = (1.0 - rho[:, None]) * seen_go / total + rho[:, None] / k["H"]
        share_tray = (1.0 - rho[:, None]) * seen_tray / total
        value = p * go + (1.0 - p) * tray
        target = np.concatenate([k["gamma"] * value[:, 1:], np.ones((len(go), 1))], axis=1)
        go = go + (1.0 - np.exp(-k["strength"] * share_go)) * (target - go)
        tray = tray + (1.0 - np.exp(-k["strength"] * share_tray)) * (k["tray"] - tray)
    return np.array(success).T, np.stack(history, axis=1)


@app.function
def weakest_step(history):
    """The step at which "go on" comes closest to losing against the tray, over all rounds."""
    return int(np.argmin((history[..., 0] - history[..., 1]).min(axis=0)))


@app.function
def dip_summary(success):
    """Success at the switch, lowest success, its round, and the first later round with 90 % of the start (or None)."""
    low = int(np.argmin(success))
    back = np.nonzero(success[low:] >= 0.9 * success[0])[0]
    return {"start": float(success[0]), "low": float(success[low]), "round": low, "back": low + int(back[0]) if back.size else None}


@app.function
def retained_share(K, steps):
    """Offline share of a uniform batch when K offline transitions start the buffer and `steps` online ones follow."""
    return K / (K + steps)


@app.function
def chunk_error(h, delta, kappa, gamma=0.99):
    """Error budget of a critic over chunks of h actions: (bootstrap part, open-loop part).

    Bootstrap: each backup adds at most delta, and the next one counts with gamma^h: delta / (1 - gamma^h).
    Open loop: j steps after the last look the drift costs kappa j, summed over all chunks with discount.
    """
    h = int(h)
    stale = sum(gamma**j * j for j in range(h))
    return delta / (1.0 - gamma**h), kappa * stale / (1.0 - gamma**h)


@app.function
def plain_backup_bias(h, q):
    """Mean error of the plain h-step target, in steps: -(h - 1)(1 - q). Each wrong data action costs one step."""
    return -(h - 1) * (1.0 - q)


@app.function
def backups_needed(steps, h):
    """Backups that carry a reward back over `steps` control steps with chunks of h."""
    return math.ceil(steps / h)


@app.function
def normal_pdf(x):
    """Density of N(0, 1)."""
    return np.exp(-0.5 * np.asarray(x, dtype=float) ** 2) / math.sqrt(2.0 * math.pi)


@app.function
def normal_cdf(x):
    """Phi(x), the CDF of N(0, 1), elementwise."""
    return 0.5 * (1.0 + np.vectorize(math.erf, otypes=[float])(np.asarray(x, dtype=float) / math.sqrt(2.0)))


@app.function
def hole_values():
    """Draws in a hole: the critic promises `promise` (with a spread), the true value is `truth`."""
    return {"promise": 5.0, "spread": 0.5, "truth": -4.0}


@app.function
def selection_curve(counts, s, sigma, f):
    """Best of N draws by a noisy critic: mean critic value and mean true value of the winner, for each N in counts.

    A normal draw has the true value x ~ N(0, s^2) and the critic value x + N(0, sigma^2). With the probability f a draw
    lies in a hole. The winner has the highest critic value y: its density is N F(y)^(N-1) f(y), integrated on a grid.
    """
    k, total = hole_values(), math.sqrt(s**2 + sigma**2)
    y = np.linspace(-9.0 * total, max(9.0 * total, k["promise"] + 9.0 * k["spread"]), 4001)
    good = (1.0 - f) * normal_pdf(y / total) / total
    hole = f * normal_pdf((y - k["promise"]) / k["spread"]) / k["spread"]
    cdf = (1.0 - f) * normal_cdf(y / total) + f * normal_cdf((y - k["promise"]) / k["spread"])
    step = y[1] - y[0]
    critic, true = [], []
    for n in counts:
        rank = n * cdf ** (n - 1) * step
        critic.append(float(np.sum(rank * (good + hole) * y)))
        true.append(float(np.sum(rank * (good * y * s**2 / total**2 + hole * k["truth"]))))
    return np.array(critic), np.array(true)


@app.function
def expected_max(n):
    """e_N: the mean of the largest of n standard normal draws."""
    x = np.linspace(-9.0, 9.0, 4001)
    return float(np.sum(x * n * normal_cdf(x) ** (n - 1) * normal_pdf(x)) * (x[1] - x[0]))


@app.function
def selection_kl(n):
    """KL divergence of the best of n draws from the policy itself, for distinct scores: ln n - (n - 1) / n."""
    return math.log(n) - (n - 1) / n


@app.function
def best_chunk(delta, kappa):
    """The chunk length from 1 to 20 with the smallest error budget, and the square-root rule sqrt(2 delta / kappa)."""
    budget = [sum(chunk_error(h, delta, kappa)) for h in range(1, 21)]
    return int(np.argmin(budget)) + 1, math.sqrt(2.0 * delta / kappa)


@app.function
def reactive_chunk(c):
    """The chunk (close, lift) if a grasp slips with the probability c: its success in reactive data, and played blind.

    The data policy looks and lifts only after a good grasp, so this chunk always succeeds in the data.
    """
    return 1.0, 1.0 - c


@app.function
def measured_dip():
    """cube-single, seeds 0 and 1: BC weight, success at the switch, dip in the first 20,000 online steps, final success (%).

    Source: s1_sacbc and s1_fql of reinforcement_learning/offline_to_online/results/results.json.
    """
    return {"SAC+BC": [(30, 70, 34, 97.5), (100, 92, 6, 97), (300, 96, 8, 93), (1000, 82, 30, 52)],
            "FQL": [(10, 16, 16, 8.5), (30, 66, 56, 31), (100, 86, 46, 67), (300, 90, 14, 87.5), (1000, 90, 8, 96.5)]}


@app.function
def measured_retained():
    """FQL with K offline transitions in the online buffer, final success (%) after 100,000 online steps, seeds 0 and 1.

    Source: s1_fql, s2_fql (K = 0) and s2_offline of the same file, at the BC weight a300 (cubes) and a10 (antsoccer).
    """
    return {"cube-single": [(0, 87.5), (10_000, 97.5), (100_000, 99.5), (1_000_000, 97)],
            "cube-double": [(0, 0), (10_000, 61.5), (100_000, 95), (1_000_000, 86)],
            "antsoccer": [(0, 0.5), (10_000, 1.5), (100_000, 43.5), (1_000_000, 62.5)]}


@app.function
def measured_ablation():
    """The lesson's own agent (QCFQL) and three versions without one part: final success (%) of the seeds 2 to 9.

    Source: s3_compare and s3_ablation of the same file. Full agent: chunks of 5, best of 16, half of each batch offline.
    """
    return {
        "cube-double": {"all parts": [100, 98, 99, 100, 100, 96, 100, 98], "no chunks, h = 1": [91, 88, 94, 85, 96, 97, 88, 87],
                        "no best-of-N, N = 1": [99, 99, 96, 100, 100, 100, 100, 99], "no offline data": [96, 72, 92, 0, 95, 92, 0, 0]},
        "antsoccer": {"all parts": [58, 54, 54, 55, 67, 64, 69, 62], "no chunks, h = 1": [0, 0, 2, 0, 2, 0, 2, 1],
                      "no best-of-N, N = 1": [62, 55, 59, 59, 61, 53, 44, 40], "no offline data": [0, 0, 0, 0, 0, 0, 0, 0]},
    }


@app.function
def measured_chunks():
    """Final success (%) of QCFQL with chunks of 1, 5 and 10 actions, seeds 0 and 1. Source: s3_yours of the same file."""
    return {"cube-double": {1: 91.5, 5: 99, 10: 98.5}, "antsoccer": {1: 2.5, 5: 30.5, 10: 1.5}}


@app.function
def measured_draws():
    """Final success (%) of QCFQL with the best of 16 and of 32 draws, seeds 0 and 1. Source: s3_yours of the same file."""
    return {"cube-double": {16: 99, 32: 99}, "antsoccer": {16: 30.5, 32: 35}}


@app.function
def teach_back_case():
    """The teach-back question: a critic that is too high by 0.7 on unseen actions and 0.5 on the data."""
    return {"e_data": 0.5, "e_unseen": 0.7, "N": 16}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is the unlearning dip?",
         "The drop of the success rate right after the switch from offline training to online training. "
         "The lesson measures it as the success at the switch minus the lowest success in the first 20,000 online steps."),
        ("Why can a pessimistic critic cause a dip?",
         "Online data lifts the value of a poor action to its true value. A good action that is still too low then loses the comparison. "
         "The long way to the goal gets its value back only step by step."),
        ("Why can an optimistic critic cause a dip?",
         "Online data corrects the action that the policy plays. Unseen actions keep their false promise until the policy tries them. "
         "So the policy changes to them and fails."),
        ("What does calibration of a critic mean, and what does it prevent?",
         "The learned value of the policy is at least the true value of a reference policy. "
         "Then a poor action with its true value cannot beat the good action."),
        ("K offline transitions start the buffer. Which share of a batch is offline after t online steps?",
         "K / (K + t). It falls during the run. Symmetric sampling keeps a fixed share instead, for example one half."),
        ("Why is a plain h-step backup biased, and a chunk backup not?",
         "The plain target books the later actions of the data under the first action alone. "
         "A chunk critic Q(s, $a_{1}$..$a_{h}$) takes all h actions as its input, so the rewards belong to its input."),
        ("What do longer chunks buy, and what do they cost?",
         "Fewer backups, so less error from bootstrapping: delta / (1 - $\\gamma^{h}$). "
         "The robot does not react inside a chunk, so drift costs more. The best length is near sqrt(2 delta / kappa)."),
        ("What is the winner's curse in best-of-N selection?",
         "The winner is partly good and partly lucky. The critic value of the winner lies above its true value on average. "
         "With true spread s and critic noise sigma, only the part $s^{2}$ / ($s^{2}$ + $\\sigma^{2}$) is real."),
        ("When does a larger N hurt?",
         "If a share f of the draws lies where the critic promises a false value. "
         "The chance to meet at least one such draw is 1 - (1 - f)${}^{N}$, and the maximum picks it."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Bellman target: reward plus next value",
         "The Bellman target of an action is its reward plus gamma times the value of the next state."),
        ("T2", "Greedy: play the highest score",
         "A greedy policy plays the action with the highest critic value."),
        ("T3", "Entries learn only from their samples",
         "A table critic changes an entry only when a batch holds that state and action."),
        ("T4", "Independent variances add",
         "The variance of a sum of independent random numbers is the sum of their variances."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("D", "Uneven correction makes the dip", ["T1", "T2", "T3"]),
        ("C", "Chunks: fewer backups, no reaction", ["T1", "T4"]),
        ("W", "Best of N picks lucky errors", ["T2", "T4"]),
        ("G", "Three tools for the switch", ["D", "C", "W"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "An entry holds 0.5. Its reward is 0, the next state is worth 1, and gamma = 0.99. What is its target?",
         "0.99", ["1", "0.5", "1.49"],
         "The target is the reward plus gamma times the next value: 0 + 0.99 times 1 = 0.99 (T1). "
         "The old entry 0.5 is not part of the target. It only moves toward it. "
         "If this was new, read [TD learning](04_td_learning.py), section 1."),
        ("footing", "Ten actions all have the true value 0, and each estimate has its own noise. Where is the largest estimate on average?",
         "Above 0", ["Exactly at 0", "Below 0"],
         "The maximum picks the draw with the luckiest noise. With ten standard normal errors, its mean is about 1.54 noise units. "
         "The answer 0 assumes that the noise averages out in the maximum, as it does in the mean. "
         "If this was new, read [Q-learning and the maximization bias](05_q_learning_double_q.py), section 2."),
        ("footing", "During offline training, what corrects the critic on an action that no demonstration shows?",
         "Nothing", ["Its Bellman target", "The penalty on the distance to the data"],
         "No batch holds that action, so no target ever reaches its entry (T3). Its error stays as it was. "
         "The penalty keeps the actor away from it, but it does not fix the critic. "
         "If this was new, read [Offline actor-critic](12_offline_actor_critic.py), section 1."),
        (1, "Critic too low: $e_{d}$ = -0.6, $e_{u}$ = -0.8. Raise rho from 0 to 0.5. What happens to the dip?",
         "It disappears", ["It gets deeper", "It stays the same"],
         "Offline data holds go on at every step. So the value of the goal travels back while the robot uses the tray. "
         "The lowest success rises from about 1 % to 100 %. The tempting answer treats old data as a brake in every case."),
        (1, "Critic too high: $e_{d}$ = 0.6, $e_{u}$ = 0.8. Raise rho from 0 to 0.9. What happens to the lowest success?",
         "It falls from 27 % to 0 %", ["It rises to near 100 %", "It stays near 27 %"],
         "Offline data never shows the tray, so only own trials remove its false promise (T3). "
         "Each offline sample delays these trials. The tempting answer transfers the cure of the low critic to the high one."),
        (2, "delta = 0.1 and kappa = 0.01. Which chunk length h gives the smallest error budget E(h)?",
         "h = 5", ["h = 1", "h = 20"],
         r"The rule $\sqrt{2\delta/\kappa} = \sqrt{20} \approx 4.5$, and the exact search gives $h = 5$. "
         "The answer h = 1 counts only the missing reaction. h = 20 counts only the backups."),
        (2, "Data actions are right with q = 0.8. How wrong is the plain 5-step target on average?",
         "0.8 steps too low", ["0.8 steps too high", "No error at all"],
         r"The error is $-(h-1)(1-q) = -4 \cdot 0.2 = -0.8$ steps. Each wrong data action costs a step that the policy would not pay. "
         "The answer of no error holds only for the chunk critic, which takes all h actions as input."),
        (3, "No holes, s = 1 and sigma = 1. Which share of the winner's promised value is real?",
         "50 %", ["100 %", "71 %"],
         r"The real share is $s^2/(s^2 + \sigma^2) = 1/2$ for every $N$. The variances of $x$ and the noise add (T4). "
         r"71 % is $s/\sqrt{s^2 + \sigma^2}$, the share of the spread, not of the value."),
        (3, "f = 0.01 and N = 64. How likely is it that at least one draw lies in a hole?",
         "About 47 %", ["About 1 %", "About 64 %"],
         r"$1 - (1 - f)^N = 1 - 0.99^{64} \approx 0.47$. The maximum then picks the hole (T2). "
         "1 % is the chance of one draw. 64 % adds the chances of all draws, which counts overlaps twice."),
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
def test_go_values_solve_the_bellman_equation():
    k, v = chain_task(), 1.0
    for s in range(k["H"] - 1, -1, -1):
        assert abs(go_values()[s] - v) < 1e-12
        v = k["gamma"] * v
    assert safe_error() > 0.0 and np.all(go_values() > k["tray"])


@app.function
def test_the_exact_averages_match_sampled_episodes():
    # A second simulator without any formula for the visits: 20,000 robots play each round and count what they do. It is
    # seeded, so the result is fixed. Over 20 other seeds the largest gap was 0.010 in the critic values and 0.079 in the
    # success, so the tolerances 0.03 and 0.12 also hold there.
    k, rng, n = chain_task(), np.random.default_rng(0), 20_000
    for e_data, e_unseen, rho in [(-0.6, -0.8, 0.0), (0.6, 0.8, 0.5)]:
        go, tray = go_values() + e_data, np.full(k["H"], k["tray"] + e_unseen)
        counts, success, first = np.zeros((k["H"], 2)), [], []
        for _ in range(61):
            p = 1.0 / (1.0 + np.exp((tray - go) / k["temperature"]))
            success.append(math.prod(p))
            first.append((go[0], tray[0]))
            alive = n
            for s in range(k["H"]):
                random_action = rng.random(alive) < k["explore"]
                goes = np.where(random_action, rng.random(alive) < 0.5, rng.random(alive) < p[s])
                counts[s] += (goes.sum(), alive - goes.sum())
                alive = int(goes.sum())
            batch = (1.0 - rho) * counts / counts.sum()
            batch[:, 0] += rho / k["H"]
            value = p * go + (1.0 - p) * tray
            for s in range(k["H"]):  # ascending, with the values of before the update
                target = k["gamma"] * value[s + 1] if s + 1 < k["H"] else 1.0
                go[s] += (1.0 - math.exp(-k["strength"] * batch[s, 0])) * (target - go[s])
                tray[s] += (1.0 - math.exp(-k["strength"] * batch[s, 1])) * (k["tray"] - tray[s])
        exact, history = run_switch(e_data, e_unseen, rho, rounds=60)
        assert np.max(np.abs(np.array(first) - history[0, :, 0])) < 0.03
        assert np.max(np.abs(np.array(success) - exact[0])) < 0.12


@app.function
def test_small_errors_give_no_dip_and_large_ones_do():
    # Safe: the policy starts right, the data error is above -gap, and the unseen error is below +gap (a margin of 0.1 for
    # the soft policy). Then no share of offline data gives a dip. The simulation does not know the gap.
    gap, grid = safe_error(), np.linspace(-0.8, 0.8, 33)
    d, u = (x.ravel() for x in np.meshgrid(grid, grid))
    right = u - d < gap - 0.1
    safe = right & (d > -gap + 0.1) & (u < gap - 0.1)
    for rho in (0.0, 0.3, 0.6, 0.9):
        success, _ = run_switch(d[safe], u[safe], rho)
        assert np.max(success[:, 0] - success.min(axis=1)) < 0.01
    for e_data, e_unseen in [(-0.6, -0.8), (0.6, 0.8)]:
        success, _ = run_switch(e_data, e_unseen, 0.0)
        assert success[0, 0] > 0.99 and success[0].min() < 0.3


@app.function
def test_offline_data_helps_one_error_and_hurts_the_other():
    lows = {sign: [run_switch(0.6 * sign, 0.8 * sign, rho)[0][0].min() for rho in (0.0, 0.25, 0.5)] for sign in (-1.0, 1.0)}
    assert lows[-1.0][0] < 0.05 < 0.95 < lows[-1.0][1] and lows[-1.0] == sorted(lows[-1.0])
    assert lows[1.0] == sorted(lows[1.0], reverse=True)


@app.function
def test_retained_share_matches_draws_from_a_buffer():
    # 200,000 uniform draws: the standard error is below 0.0012, so 0.01 is over 8 of them (false failure below 1e-15).
    rng = np.random.default_rng(5)
    for K, t in [(10_000, 100_000), (100_000, 100_000), (1_000_000, 100_000)]:
        offline = rng.integers(0, K + t, size=200_000) < K
        assert abs(offline.mean() - retained_share(K, t)) < 0.01


@app.function
def test_chunk_error_matches_a_time_loop():
    for h in (1, 4, 10):
        # Bootstrap: repeat the backup with the same error until nothing changes.
        q = 0.0
        for _ in range(4000):
            q = 0.99**h * q + 0.1
        # Open loop: walk over control steps. The cost grows with the steps since the last look at the state.
        cost = sum(0.99**t * 0.01 * (t % h) for t in range(5000))
        boot, stale = chunk_error(h, 0.1, 0.01)
        assert abs(q - boot) < 1e-9 and abs(cost - stale) < 1e-9
    # The drift itself: after j steps without a look, a random walk has the mean square j sigma^2. 200,000 seeded walks,
    # relative standard error sqrt(2 / 200,000) = 0.32 %. The tolerance 3 % is over 9 of them.
    walk = np.cumsum(np.random.default_rng(6).normal(0.0, 0.3, size=(200_000, 8)), axis=1)
    assert np.allclose((walk**2).mean(axis=0) / (0.09 * np.arange(1, 9)), 1.0, atol=0.03)


@app.function
def test_the_square_root_rule_finds_the_best_chunk():
    for delta in (0.02, 0.05, 0.1, 0.2):
        for kappa in (0.005, 0.01, 0.02, 0.04):
            best, rule = best_chunk(delta, kappa)
            if 1.0 < rule < 12.0:
                assert abs(best - rule) <= 1.0


@app.function
def test_plain_backup_is_biased_and_the_chunk_backup_is_not():
    # A corridor: each step costs 1, a right action moves one cell, a wrong one stands still. The policy is always right, so
    # its true value is -distance. Enumerate every action sequence of the data.
    def play(distance, actions):
        reward = 0
        for a in actions:
            reward -= 1
            distance -= a
        return reward - distance  # the rest of the way with the policy

    for h in (1, 2, 3, 5):
        for q in (0.6, 0.9):
            plain = 0.0
            for later in np.ndindex(*([2] * (h - 1))):
                chance = math.prod(q if a else 1.0 - q for a in later)
                plain += chance * play(9, (1, *later))
                # A chunk critic stores this number under the whole sequence, and playing the sequence earns exactly that.
                wrong = (h - 1) - sum(later)
                assert play(9, (1, *later)) == -9 - wrong
            assert abs((plain + 9.0) - plain_backup_bias(h, q)) < 1e-12
            assert play(9, (1,) * h) == -9


@app.function
def test_a_reactive_data_set_flatters_a_chunk():
    # 200,000 seeded episodes of a data policy that looks before its second action. Then play the chunk blind. The standard
    # error is below 0.0012, and 0.01 is over 8 of them: a false failure has a probability below 1e-15.
    rng = np.random.default_rng(8)
    for c in (0.1, 0.4):
        slipped = rng.random(200_000) < c
        lifts = ~slipped  # the data policy lifts if nothing slipped, else it grasps again
        success = np.where(slipped, ~lifts, lifts)
        in_data, blind = reactive_chunk(c)
        assert abs(success[lifts].mean() - in_data) < 1e-12
        assert abs((rng.random(200_000) >= c).mean() - blind) < 0.01


@app.function
def test_selection_curve_matches_monte_carlo():
    # 100,000 seeded selections for each case. The standard error of a mean is at most 0.015. The tolerance 0.1 is over
    # 6 of them: a false failure has a probability below 1e-9 for each of the 18 comparisons.
    rng, k = np.random.default_rng(7), hole_values()
    for s, sigma, f in [(1.0, 1.0, 0.0), (0.5, 2.0, 0.02), (1.5, 0.0, 0.1)]:
        for n in (1, 4, 16):
            hole = rng.random((100_000, n)) < f
            x = np.where(hole, k["truth"], rng.normal(0.0, s, size=hole.shape))
            y = np.where(hole, rng.normal(k["promise"], k["spread"], size=hole.shape), x + rng.normal(0.0, 1.0, size=hole.shape) * sigma)
            pick = np.argmax(y, axis=1)
            rows = np.arange(len(pick))
            critic, true = selection_curve([n], s, sigma, f)
            assert abs(y[rows, pick].mean() - critic[0]) < 0.1 and abs(x[rows, pick].mean() - true[0]) < 0.1


@app.function
def test_expected_max_and_the_shrinkage():
    # Closed forms: e_2 = 1/sqrt(pi), e_3 = 3/(2 sqrt(pi)).
    assert abs(expected_max(2) - 1.0 / math.sqrt(math.pi)) < 1e-6
    assert abs(expected_max(3) - 1.5 / math.sqrt(math.pi)) < 1e-6
    # e_10 by 1,000,000 seeded maxima of 10 draws. Their spread is below 0.6, so the standard error is below 0.0006.
    # The tolerance 0.004 is over 6 standard errors: a false failure has a probability below 1e-9.
    top = np.random.default_rng(9).standard_normal((1_000_000, 10)).max(axis=1)
    assert abs(float(top.mean()) - expected_max(10)) < 0.004
    # Without holes: critic value e_N sqrt(s^2 + sigma^2), true value e_N s^2 / sqrt(s^2 + sigma^2).
    for s, sigma in [(1.0, 1.0), (0.4, 2.0)]:
        critic, true = selection_curve([1, 5, 40], s, sigma, 0.0)
        e = np.array([0.0, expected_max(5), expected_max(40)])
        total = math.sqrt(s**2 + sigma**2)
        assert np.allclose(critic, e * total, atol=1e-6) and np.allclose(true, e * s**2 / total, atol=1e-6)


@app.function
def test_selection_kl_matches_a_finite_policy():
    # 20,000 equally likely actions with distinct scores. The best of n has rank i with (i/M)^n - ((i-1)/M)^n.
    M = 20_000
    edge = np.arange(M + 1) / M
    for n in (1, 2, 16, 64):
        pmf = np.diff(edge**n)
        pmf = pmf[pmf > 0.0]
        assert abs(float(np.sum(pmf * np.log(pmf * M))) - selection_kl(n)) < 1e-2


@app.function
def test_quiz_answers():
    k = chain_task()
    # Footing: reward 0 plus gamma times the next value 1 is 0.99, the go value one step before the goal.
    assert abs(0.0 + k["gamma"] * 1.0 - 0.99) < 1e-12 and abs(go_values()[-2] - 0.99) < 1e-12
    # Footing: the largest of ten standard normal errors has the mean 1.54 (e_10), above 0.
    assert f"{expected_max(10):.2f}" == "1.54"
    # Footing: with only offline batches (rho = 1) the tray entry never moves from its offline value 0.5 + 0.3.
    tray = run_switch(0.0, 0.3, 1.0)[1][0, :, :, 1]
    assert np.allclose(tray, k["tray"] + 0.3, atol=1e-12)
    # Section 1: too low (-0.6, -0.8): rho = 0 falls to about 1 %, rho = 0.5 keeps 100 %.
    low = [dip_summary(run_switch(-0.6, -0.8, rho)[0][0])["low"] for rho in (0.0, 0.5)]
    assert f"{100 * low[0]:.0f}" == "1" and f"{100 * low[1]:.0f}" == "100"
    # Section 1: too high (0.6, 0.8): the lowest success falls from 27 % at rho = 0 to 0 % at rho = 0.9.
    high = [dip_summary(run_switch(0.6, 0.8, rho)[0][0])["low"] for rho in (0.0, 0.9)]
    assert f"{100 * high[0]:.0f}" == "27" and f"{100 * high[1]:.0f}" == "0"
    # Section 2: delta = 0.1, kappa = 0.01: the best h is 5, the rule gives 4.5; q = 0.8, h = 5: 0.8 steps too low.
    best, rule = best_chunk(0.1, 0.01)
    assert best == 5 and f"{rule:.1f}" == "4.5"
    assert abs(plain_backup_bias(5, 0.8) + 0.8) < 1e-12
    # Section 3: s = sigma = 1, no holes: the true value of the winner is half of its critic value, for every N.
    critic, true = selection_curve([2, 16, 64], 1.0, 1.0, 0.0)
    assert np.allclose(true / critic, 0.5, atol=1e-9) and f"{100 / math.sqrt(2.0):.0f}" == "71"
    # Section 3: f = 0.01, N = 64: at least one hole with 47 %; the sum of the chances would be 64 %.
    assert f"{100 * (1.0 - 0.99**64):.0f}" == "47" and abs(64 * 0.01 - 0.64) < 1e-12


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
    # Plots: blue is the policy or the good action, orange the critic error or the poor action, teal the data, dark the truth.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Offline to online: the unlearning dip, action chunks and the best of N draws

    A robot first learns from recorded data, then it acts and learns from its own trials.
    One could expect that the success rate only rises from there. Often it falls first, sometimes to zero.
    This notebook shows why in a model that is small enough to compute exactly.
    Then it takes apart three tools of the lesson. They are offline data in each batch, action chunks, and the best of $N$ draws.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | The lesson: eight methods, three robot tasks, 372 training runs | [`reinforcement_learning/offline_to_online/README.md`](../../reinforcement_learning/offline_to_online/README.md) |
    | Chunks and the best of $N$ in one agent | [`qcfql_agent.py`](../../reinforcement_learning/offline_to_online/src/agents/qcfql_agent.py) |
    | The rewards and the end flag of a chunk | [`chunk_buffer.py`](../../reinforcement_learning/offline_to_online/src/infrastructure/chunk_buffer.py) |
    | How an offline critic goes wrong, and what SAC+BC and FQL do about it | [`interactive_math/rl/12_offline_actor_critic.py`](12_offline_actor_critic.py) |
    | The maximum of noisy estimates in Q-learning | [`interactive_math/rl/05_q_learning_double_q.py`](05_q_learning_double_q.py) |
    | Targets over several steps | [`interactive_math/rl/04_td_learning.py`](04_td_learning.py) |

    | Term | Meaning |
    |:---|:---|
    | critic $\hat Q(s, a)$ | The learned estimate of the return after action $a$ in state $s$ |
    | backup | One update of the critic toward a target that contains the critic of a later state |
    | bootstrap | To use the own estimate of a later state inside a target |
    | batch | The transitions that one update reads |
    | chunk | $h$ actions that the policy chooses at once and plays without a new look |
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
    _k = chain_task()
    mo.md(rf"""
    ## 1. The unlearning dip: new data corrects the critic unevenly

    Offline training leaves errors in the critic. Online data corrects them. So why can the success fall first?
    A greedy policy compares two critic values (T2). A batch corrects only the entries that it holds (T3).
    So the two values can move at different speeds, and their order can flip. A small chain shows this exactly.

    A robot carries a cube over $H = {_k["H"]}$ control steps to a goal. The goal pays 1.
    At each step the robot can also drop the cube into a tray. The tray pays {_k["tray"]} at once and ends the episode.
    Going on is better at every step. Its value is $\gamma^{{H-1-s}}$: {go_values()[0]:.3f} at the start and 1 at the end.
    All demonstrations go on. So the offline critic can be wrong in two ways:

    - by $e_d$ on the demonstrated action "go on", or "go" in the formula,
    - by $e_u$ on the unseen action "tray".

    After the switch, the robot plays one episode per round, with {100 * _k["explore"]:.0f} % random actions.
    Then the critic learns from a batch. A share $\rho$ of the batch comes from the demonstrations, the rest from the own episodes.
    Each entry of the critic moves toward its target (T1) in proportion to its share of the batch.

    The sources describe two mechanisms. A critic that is too low gets corrected first on poor actions
    ([Nakamoto et al. 2023](https://arxiv.org/abs/2303.05479), section 4.1).
    Without offline data, the fit on the old data decays ([Zhou et al. 2024](https://arxiv.org/abs/2412.07762), section 3.1).
    This toy shows the first one, and its mirror image: a critic that is too high.
    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    switch_widget = mo.ui.anywidget(TangleLatex(
        latex=(
            r"\begin{aligned}"
            r"\hat Q(\text{go}) &= \gamma^{H - 1 - s} + \big(\note{nd}{\tangle{ed}}\big), \ \  \hat Q(\text{tray}) = 0.5 + \big(\note{nu}{\tangle{eu}}\big) \\[4pt]"
            r"\text{batch} &= \note{nr}{\tangle{rho}} \cdot \text{offline} + (1 - \tangle{rho}) \cdot \text{online}"
            r"\end{aligned}"
        ),
        parameters={
            "ed": {"value": -0.6, "min_value": -0.8, "max_value": 0.8, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            "eu": {"value": -0.8, "min_value": -0.8, "max_value": 0.8, "step": 0.05, "digits": 2, "color": UNCERTAINTY},
            "rho": {"value": 0.0, "min_value": 0.0, "max_value": 0.95, "step": 0.05, "digits": 2, "color": DATA},
        },
        notes={"nd": {"text": "error on the demonstrated action", "side": "top"},
               "nu": {"text": "error on the unseen action", "side": "top"},
               "nr": {"text": "offline share of each batch", "side": "bottom"}},
        theme="light",
    ))
    return (switch_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, switch_widget):
    _v, _v0, _k, _gap = switch_widget.values, switch_widget.committed_values, chain_task(), safe_error()
    _ed, _eu, _rho = float(_v["ed"]), float(_v["eu"]), float(_v["rho"])
    switch_success, switch_history = (_x[0] for _x in run_switch(_ed, _eu, _rho))
    _weak = weakest_step(switch_history)
    _pairs = switch_history[:, _weak]
    _old, _ = run_switch(float(_v0["ed"]), float(_v0["eu"]), float(_v0["rho"]))
    _curve = lambda _ys: [{"n": _n, "y": float(_y)} for _n, _y in enumerate(_ys)]
    success_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 44,
            x: { domain: [0, rounds], label: "online rounds after the switch", ticks: 6 },
            y: { domain: [0, 1.02], grid: true, tickFormat: ".0%", label: "success: the cube reaches the goal" },
            marks: [
                Plot.line(before, { x: "n", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "n", y: "y", stroke: "#246bce", strokeWidth: 3 }), Plot.ruleY([0]),
            ],
        })""",
        variables={"rows": _curve(switch_success), "before": _curve(_old[0]), "rounds": _k["rounds"]},
        width=345, height=310,
    )
    _names = ["go on", "tray"]
    _lines = [{"n": _n, "y": float(_pair[_j]), "action": _names[_j]} for _n, _pair in enumerate(_pairs) for _j in (0, 1)]
    _all = np.concatenate([_pairs.ravel(), [0.0, 1.0]])
    first_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 44,
            color: { legend: true, domain: names, range: ["#246bce", "#b45b1b"] },
            x: { domain: [0, rounds], label: "online rounds after the switch", ticks: 6 },
            y: { domain: [low, high], grid: true, label: "critic at step " + step },
            marks: [
                Plot.ruleY([go], { stroke: "#246bce", strokeDasharray: "2,4", strokeWidth: 2 }),
                Plot.ruleY([tray], { stroke: "#b45b1b", strokeDasharray: "2,4", strokeWidth: 2 }),
                Plot.line(lines, { x: "n", y: "y", z: "action", stroke: "action", strokeWidth: 3 }),
            ],
        })""",
        variables={"lines": _lines, "names": _names, "rounds": _k["rounds"], "go": float(go_values()[_weak]), "tray": _k["tray"], "step": _weak + 1,
                   "low": float(_all.min() - 0.05), "high": float(_all.max() + 0.05)},
        width=345, height=310,
    )
    _grid = np.round(np.linspace(-0.8, 0.8, 17), 2)
    _d, _u = (_x.ravel() for _x in np.meshgrid(_grid, _grid))
    _s, _ = run_switch(_d, _u, _rho)
    _cells = [{"d": float(_a), "u": float(_b), "dip": float(_c[0] - _c.min()), "ok": bool(_c[0] > 0.5)} for _a, _b, _c in zip(_d, _u, _s)]
    map_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 46,
            color: { type: "linear", domain: [0, 1], range: ["#fbf3ec", "#b45b1b"] },
            x: { domain: [-0.85, 0.85], label: "error on the demonstrated action" },
            y: { domain: [-0.85, 0.85], label: "error on the unseen action" },
            marks: [
                Plot.rect(cells.filter(d => d.ok), { x1: d => d.d - 0.05, x2: d => d.d + 0.05, y1: d => d.u - 0.05, y2: d => d.u + 0.05, fill: "dip" }),
                Plot.rect(cells.filter(d => !d.ok), { x1: d => d.d - 0.05, x2: d => d.d + 0.05, y1: d => d.u - 0.05, y2: d => d.u + 0.05, fill: "#d5d5d5" }),
                Plot.text([{}], { x: -0.45, y: 0.5, text: () => "the offline policy\\nalready uses the tray", fill: "#444444" }),
                Plot.ruleX([-gap], { y1: -0.85, y2: gap, stroke: "#147a68", strokeWidth: 2, strokeDasharray: "6,4" }),
                Plot.ruleY([gap], { x1: -gap, x2: 0.85, stroke: "#147a68", strokeWidth: 2, strokeDasharray: "6,4" }),
                Plot.dot([{}], { x: ed, y: eu, r: 7, fill: "#246bce", stroke: "white", strokeWidth: 2 }),
            ],
        })""",
        variables={"cells": _cells, "gap": _gap, "ed": _ed, "eu": _eu},
        width=375, height=310,
    )
    mo.vstack([
        switch_widget,
        mo.hstack([success_plot, first_plot, map_plot], justify="start", align="end", gap=0.5),
        mo.md(rf"""
        Left: the success rate after the switch. Center: the critic for both actions at step {_weak + 1} of {_k["H"]}, where going on is closest to losing.
        The dotted lines are the true values.
        Right: the depth of the dip for every pair of errors, at your $\rho$. Pale cells have no dip, dark orange cells lose all success.
        The blue dot is your pair.
        Well inside the dashed teal lines, no dip can start. In the gray area the policy was wrong before the switch.
        While you drag, the dashed gray curve keeps the success rate from before the drag.
        """),
    ], gap=0.6)
    return switch_history, switch_success


@app.cell(hide_code=True)
def _(mo, switch_history, switch_success, switch_widget):
    _v, _k, _gap = switch_widget.values, chain_task(), safe_error()
    _ed, _eu, _rho, _weak = float(_v["ed"]), float(_v["eu"]), float(_v["rho"]), weakest_step(switch_history)
    _d = dip_summary(switch_success)
    _other = dip_summary(run_switch(_ed, _eu, 0.5 if _rho < 0.25 else 0.0)[0][0])
    _other_rho = 0.5 if _rho < 0.25 else 0.0
    _back = f"It is back at 90 % of the start in round {_d['back']}." if _d["back"] is not None else f"It does not come back within {_k['rounds']} rounds."
    if _d["start"] < 0.5:
        _cause = "The offline policy already prefers the tray, so there is no success to lose. Online data then teaches it the goal." if switch_success[-1] > 0.5 else "The offline policy already prefers the tray."
    elif _d["start"] - _d["low"] < 0.05:
        _cause = "There is no visible dip."
    elif _ed < 0:
        _cause = "The critic was too low. The tray reached its true value before the goal did."
    else:
        _cause = "The critic was too high. Going on lost its extra value first, and the tray kept its false promise until the robot tried it."
    mo.md(rf"""
    **Analogy.** You know a good restaurant but remember it as worse than it is. A snack bar around the corner turns out to be decent.
    You eat snacks until you correct the memory of the restaurant. If you remember everything as too good, you first have to try every bad place once.

    **Do.** Predict first, then drag to check:

    1. Raise $\rho$ from 0 to 0.5. What happens to the dip, and which curve in the center plot moved?
    2. Set $\rho = 0$ and raise $e_d$ to $-0.30$. Why is the dip gone, although the critic is still wrong?
    3. Set $e_d = 0.6$ and $e_u = 0.8$. Now compare $\rho = 0$ with $\rho = 0.9$. Why does offline data hurt here?

    **Observe.** The success starts at {100 * _d["start"]:.0f} % and falls to {100 * _d["low"]:.0f} % in round {_d["round"]}. {_back if _d["start"] - _d["low"] >= 0.05 else ""}
    {_cause}
    At step {_weak + 1}, the critic starts at ${switch_history[0, _weak, 0]:.2f}$ for going on and at ${switch_history[0, _weak, 1]:.2f}$ for the tray.
    The true values are ${go_values()[_weak]:.2f}$ and ${_k["tray"]:.2f}$.
    With $\rho = {_other_rho}$ and the same errors, the lowest success is {100 * _other["low"]:.0f} %.

    The two true values are closest at the first step. Their gap is $\Delta = \gamma^{{H-1}} - {_k["tray"]} = {_gap:.3f}$. It decides whether a dip can start:

    - Too low: the tray at its true value wins only if $e_d < -\Delta$. A critic above this limit is *calibrated* against the tray.
    - Too high: the promise of the tray beats the true value of going on only if $e_u > \Delta$.

    Offline data holds "go on" at every step. So the value of the goal travels back even while the robot uses the tray.
    This cures a critic that is too low. But offline data never shows the tray. A false promise needs own trials, and each offline sample delays them.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_dip = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_dip])
    return (check_dip,)


@app.cell(hide_code=True)
def _(check_dip, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_dip.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Action chunks: fewer backups, less reaction

    In section 1, the value of the goal travels back one step for each backup (T1).
    A long task needs many backups, and each one adds an error. Can one backup cover several steps?
    A policy over *chunks* chooses $h$ actions at once and plays them without a new look. Its critic $\hat Q(s, a_{1:h})$ takes all $h$ actions.
    One backup then covers $h$ steps:

    $$\hat Q(s_t, a_{t:t+h}) \leftarrow \sum_{k=0}^{h-1} \gamma^k r_{t+k} + \gamma^h\, \hat Q(s_{t+h}, a_{t+h:t+2h}).$$

    Two effects pull in opposite directions. Each backup adds an error, and $1/(1-\gamma^h)$ of them add up.
    During a chunk the robot does not react, so disturbances grow until the next look (T4).
    The toy adds both. $\delta$ is the error of one backup, and $\kappa j$ is the cost of acting $j$ steps after the last look.

    Why not keep a critic for one action and sum $h$ rewards of the data? That target is biased.
    It books the later actions of the data under the first action, also when the policy would act better.
    Let a share $q$ of the data actions be right, and let each wrong one cost one step. The error is then $-(h-1)(1-q)$ steps.
    The chunk critic has no such error: the later actions are part of its input.

    Source: [Li et al. (2025)](https://arxiv.org/abs/2507.07969), Eqs. 4 to 7 and Proposition A.1.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    chunk_widget = mo.ui.anywidget(TangleLatex(
        latex=(
            r"\begin{aligned}"
            r"E(h) &= \frac{\note{ne}{\tangle{delta}} + \note{nk}{\tangle{kappa}} \cdot \sum_{j<h} \gamma^j j}{1 - \gamma^{h}}, \quad h = \note{nh}{\tangle{h}} \\[6pt]"
            r"\text{plain bias} &= -(\tangle{h} - 1) \cdot (1 - \note{nq}{\tangle{q}})"
            r"\end{aligned}"
        ),
        parameters={
            "delta": {"value": 0.1, "min_value": 0.01, "max_value": 0.3, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            "kappa": {"value": 0.01, "min_value": 0.002, "max_value": 0.05, "step": 0.002, "digits": 3, "color": UNCERTAINTY},
            "h": {"value": 5, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": MODEL},
            "q": {"value": 0.8, "min_value": 0.5, "max_value": 1.0, "step": 0.05, "digits": 2, "color": WEIGHT},
        },
        notes={"ne": {"text": "error of one backup", "side": "top"},
               "nk": {"text": "cost for each step without a look", "side": "top"},
               "nh": {"text": "chunk length", "side": "top"},
               "nq": {"text": "share of right data actions", "side": "bottom"}},
        theme="light",
    ))
    return (chunk_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, chunk_widget, mo):
    _v, _v0 = chunk_widget.values, chunk_widget.committed_values
    _h, _names = int(round(_v["h"])), ["both", "backup errors", "no reaction"]
    _hs = range(1, 21)
    _parts = [chunk_error(_n, float(_v["delta"]), float(_v["kappa"])) for _n in _hs]
    _rows = [{"h": _n, "y": _y, "part": _name} for _n, (_a, _b) in zip(_hs, _parts) for _name, _y in zip(_names, (_a + _b, _a, _b))]
    _now = sum(chunk_error(_h, float(_v["delta"]), float(_v["kappa"])))
    budget_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 46,
            color: { legend: true, domain: names, range: ["#222222", "#b45b1b", "#a23b78"] },
            x: { domain: [1, 20], label: "chunk length h", ticks: 10 },
            y: { domain: [0, top], grid: true, label: "error of the return, E(h)" },
            marks: [
                Plot.ruleX([now.h], { stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(before, { x: "h", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "h", y: "y", z: "part", stroke: "part", strokeWidth: d => d.part === "both" ? 3.2 : 2, clip: true }),
                Plot.dot([now], { x: "h", y: "y", fill: "#222222", stroke: "white", r: 6.5 }), Plot.ruleY([0]),
            ],
        })""",
        variables={"rows": _rows, "names": _names, "now": {"h": _h, "y": _now},
                   "before": [{"h": _n, "y": sum(chunk_error(_n, float(_v0["delta"]), float(_v0["kappa"])))} for _n in _hs],
                   "top": float(1.08 * max(sum(_parts[0]), sum(_parts[-1])))},
        width=540, height=310,
    )
    _kinds = ["plain h-step target", "chunk critic"]
    _bias = [{"h": _n, "y": plain_backup_bias(_n, float(_v["q"])), "kind": _kinds[0]} for _n in _hs] + [{"h": _n, "y": 0.0, "kind": _kinds[1]} for _n in _hs]
    bias_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 46,
            color: { legend: true, domain: names, range: ["#b45b1b", "#246bce"] },
            x: { domain: [1, 20], label: "steps h in one target", ticks: 10 },
            y: { domain: [-10, 1], grid: true, label: "mean error of the target, in steps" },
            marks: [
                Plot.ruleX([h], { stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(before, { x: "h", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "h", y: "y", z: "kind", stroke: "kind", strokeWidth: 3 }),
                Plot.dot(rows.filter(d => d.h === h), { x: "h", y: "y", fill: "kind", stroke: "white", r: 6.5 }),
            ],
        })""",
        variables={"rows": _bias, "names": _kinds, "h": _h,
                   "before": [{"h": _n, "y": plain_backup_bias(_n, float(_v0["q"]))} for _n in _hs]},
        width=470, height=310,
    )
    mo.vstack([
        chunk_widget,
        mo.hstack([budget_plot, bias_plot], justify="start", align="end", gap=1),
        mo.md(r"""
        Left: the two parts of $E(h)$ and their sum (dark). Right: the bias of both targets. The purple line marks your $h$.
        While you drag, the dashed gray curves keep the sum and the plain bias from before the drag.
        """),
    ], gap=0.6)
    return


@app.cell(hide_code=True)
def _(chunk_widget, mo):
    _v = chunk_widget.values
    _h, _delta, _kappa, _q = int(round(_v["h"])), float(_v["delta"]), float(_v["kappa"]), float(_v["q"])
    _boot, _stale = chunk_error(_h, _delta, _kappa)
    _one = sum(chunk_error(1, _delta, _kappa))
    _best, _rule = best_chunk(_delta, _kappa)
    mo.md(rf"""
    **Analogy.** Each trip to the market costs time, so you buy for several days. But the bread gets old.
    An expensive trip means more days for each trip. Bread that gets old fast means fewer days.

    **Do.** Predict first, then drag to check:

    1. Set $h = 1$. Which of the two parts is zero, and how large is the other one compared with $\delta$?
    2. Multiply $\kappa$ by four. Does the best $h$ fall to a quarter or to a half?
    3. Set $q = 1$. Why does the plain target have no error now?

    **Observe.** With $h = {_h}$ the backups cost ${_boot:.2f}$ and the missing reaction costs ${_stale:.2f}$. The sum is ${_boot + _stale:.2f}$, against ${_one:.2f}$ for $h = 1$.
    The best length is $h = {_best}$. The rule $\sqrt{{2\delta/\kappa}}$ gives ${_rule:.1f}$.
    A reward at the end of 500 steps needs {backups_needed(500, 1)} backups with single actions and {backups_needed(500, _h)} with your chunks.
    An episode of `cube-double` in the lesson can last that long.

    With {100 * _q:.0f} % right data actions, the plain {_h}-step target is wrong by ${abs(plain_backup_bias(_h, _q)):.1f}$ steps on average, and always too low.

    The proof in the paper lets the data choose its chunk from the state $s_t$ alone.
    A data policy that looks at every step reacts inside the chunk. If a grasp slips in {100 * 0.2:.0f} % of the cases, a human looks and lifts only after a good grasp.
    The chunk "close, lift" then succeeds in {100 * reactive_chunk(0.2)[0]:.0f} % of the data, but in {100 * reactive_chunk(0.2)[1]:.0f} % of the blind trials. The fourth derivation shows this case.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_chunks = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_chunks])
    return (check_chunks,)


@app.cell(hide_code=True)
def _(check_chunks, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_chunks.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _k = hole_values()
    mo.md(rf"""
    ## 3. The best of N draws, and the winner's curse

    Sections 1 and 2 shape the critic. How should the agent use it at run time?
    The agent of the lesson draws $N$ chunks from its policy. It plays the one with the highest critic value (T2).
    The draws differ in their true value $x$, with a spread $s$. The critic sees $y = x + \text{{noise}}$, with the noise level $\sigma$.
    Independent variances add (T4), so $y$ has the spread $\sqrt{{s^2 + \sigma^2}}$.
    The mean of the largest of $N$ standard normal numbers is $e_N$. So without other errors

    $$\mathbb E[y_{{\text{{win}}}}] = e_N \sqrt{{s^2 + \sigma^2}}, \qquad \mathbb E[x_{{\text{{win}}}}] = e_N\,\frac{{s^2}}{{\sqrt{{s^2 + \sigma^2}}}}.$$

    The winner is partly good and partly lucky. The gap between the two means is the *winner's curse*.

    A second error is worse. With probability $f$, a draw lands in a hole of the data. There the critic promises a high value, and the true one is low.
    More draws find the hole more often, and the maximum takes it (T2). Here the hole promises about {_k["promise"]:+.0f} and gives {_k["truth"]:.0f}. The mean draw has the value 0.

    Source of the method: [Li et al. (2025)](https://arxiv.org/abs/2507.07969), section 4.3. The model with $s$, $\sigma$ and $f$ is ours.
    Notebook [05](05_q_learning_double_q.py) treats the same bias inside the Q-learning target.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    best_widget = mo.ui.anywidget(TangleLatex(
        latex=(
            r"\begin{aligned}"
            r"\text{win} &= \arg\max_{i \le N} y_i, \quad N = \note{nn}{\tangle{N}}, \quad y_i = x_i + \mathcal N(0,\ \note{no}{\tangle{sigma}}^2) \\"
            r"x_i &\sim \mathcal N(0,\ \note{ns}{\tangle{s}}^2), \qquad P(\text{hole}) = \note{nf}{\tangle{f}}"
            r"\end{aligned}"
        ),
        parameters={
            "N": {"value": 16, "min_value": 1, "max_value": 64, "step": 1, "digits": 0, "color": MODEL},
            "sigma": {"value": 1.0, "min_value": 0.0, "max_value": 3.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            "s": {"value": 1.0, "min_value": 0.1, "max_value": 2.0, "step": 0.1, "digits": 1, "color": DATA},
            "f": {"value": 0.01, "min_value": 0.0, "max_value": 0.2, "step": 0.005, "digits": 3, "color": WEIGHT},
        },
        notes={"nn": {"text": "draws from the policy", "side": "top"}, "no": {"text": "noise of the critic", "side": "top"},
               "ns": {"text": "spread of the true values", "side": "bottom"},
               "nf": {"text": "chance of a draw in a hole", "side": "bottom"}},
        theme="light",
    ))
    return (best_widget,)


@app.cell(hide_code=True)
def _(ObservablePlot, best_widget, mo):
    _v, _v0, _k = best_widget.values, best_widget.committed_values, hole_values()
    _n, _sigma, _s, _f = int(round(_v["N"])), float(_v["sigma"]), float(_v["s"]), float(_v["f"])
    # Fixed random numbers: the same 64 draws move when you drag, and N decides how many of them count.
    _rng = np.random.default_rng(11)
    _zx, _zy, _u = _rng.normal(size=64), _rng.normal(size=64), _rng.random(64)
    _hole = _u < _f
    _x = np.where(_hole, _k["truth"], _s * _zx)
    _y = np.where(_hole, _k["promise"] + _k["spread"] * _zy, _s * _zx + _sigma * _zy)
    _win = int(np.argmax(_y[:_n]))
    best_sample = {"critic": float(_y[_win]), "true": float(_x[_win]), "best": float(_x[:_n].max())}
    _lim = float(max(6.5, np.abs(_y).max() + 0.5))
    draw_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 44,
            x: { domain: [-lim, lim], grid: true, label: "critic value y of a draw" },
            y: { domain: [-6.5, 6.5], grid: true, label: "true value x of the draw" },
            marks: [
                Plot.line([[-6.5, -6.5], [6.5, 6.5]], { stroke: "#222222", strokeDasharray: "5,4" }),
                Plot.text([[-5.2, -4.4]], { text: () => "exact critic", rotate: -38, fill: "#222222" }),
                Plot.dot(draws, { x: "y", y: "x", r: 4, fill: d => d.hole ? "#b45b1b" : "#246bce", fillOpacity: 0.65 }),
                Plot.dot([win], { x: "y", y: "x", r: 11, stroke: "#a23b78", strokeWidth: 3 }),
            ],
        })""",
        variables={"draws": [{"x": float(_a), "y": float(_b), "hole": bool(_c)} for _a, _b, _c in zip(_x[:_n], _y[:_n], _hole[:_n])],
                   "win": {"x": float(_x[_win]), "y": float(_y[_win])}, "lim": _lim},
        width=430, height=320,
    )
    _counts = sorted({1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, _n})
    _names = ["critic value of the winner", "true value of the winner", "with an exact critic"]
    _critic, _true = selection_curve(_counts, _s, _sigma, _f)
    _ideal, _ = selection_curve(_counts, _s, 0.0, 0.0)
    _old = selection_curve(_counts, float(_v0["s"]), float(_v0["sigma"]), float(_v0["f"]))[1]
    _rows = [{"n": _c, "y": float(_q), "curve": _name} for _name, _qs in zip(_names, (_critic, _true, _ideal)) for _c, _q in zip(_counts, _qs)]
    best_now = {"critic": float(_critic[_counts.index(_n)]), "true": float(_true[_counts.index(_n)]), "ideal": float(_ideal[_counts.index(_n)])}
    curve_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 44,
            color: { legend: true, domain: names, range: ["#b45b1b", "#246bce", "#222222"] },
            x: { type: "log", base: 2, domain: [1, 64], ticks: 7, tickFormat: "d", label: "draws N" },
            y: { domain: [low, high], grid: true, label: "mean value, in units of x" },
            marks: [
                Plot.ruleY([0], { stroke: "#888888" }), Plot.ruleX([now], { stroke: "#6f5cbd", strokeWidth: 1.5 }),
                Plot.line(before, { x: "n", y: "y", stroke: "#888888", strokeDasharray: "4,4", clip: true }),
                Plot.line(rows, { x: "n", y: "y", z: "curve", stroke: "curve", strokeWidth: d => d.curve === names[2] ? 1.8 : 3 }),
                Plot.dot(rows.filter(d => d.n === now), { x: "n", y: "y", fill: "curve", stroke: "white", r: 5.5 }),
            ],
        })""",
        variables={"rows": _rows, "names": _names, "now": _n, "before": [{"n": _c, "y": float(_q)} for _c, _q in zip(_counts, _old)],
                   "low": float(min(_true.min(), 0.0) - 0.3), "high": float(max(_critic.max(), _ideal.max()) + 0.3)},
        width=580, height=320,
    )
    mo.vstack([
        best_widget,
        mo.hstack([draw_plot, curve_plot], justify="start", align="end", gap=1),
        mo.md(r"""
        Left: $N$ seeded draws. Blue draws are normal, orange draws lie in a hole. The magenta ring marks the winner.
        Right: the exact means over all draws. While you drag, the dashed gray curve keeps the true value from before the drag.
        """),
    ], gap=0.6)
    return best_now, best_sample


@app.cell(hide_code=True)
def _(best_now, best_sample, best_widget, mo):
    _v = best_widget.values
    _n, _sigma, _s, _f = int(round(_v["N"])), float(_v["sigma"]), float(_v["s"]), float(_v["f"])
    _counts = list(range(1, 65))
    _true = selection_curve(_counts, _s, _sigma, _f)[1]
    _top = int(np.argmax(_true))
    _best = (f"The best number of draws is $N = {_counts[_top]}$, with a true value of ${_true[_top]:.2f}$." if _counts[_top] < 64
             else f"The true value still rises at $N = 64$, where it is ${_true[-1]:.2f}$.")
    mo.md(rf"""
    **Analogy.** You pick the best-looking melon out of a pile. Its look is partly ripeness and partly luck.
    A large pile also holds one that looks perfect and is rotten inside. The longer you search, the surer you find it.

    **Do.** Predict first, then drag to check:

    1. Set the chance of a hole to 0. Can a larger $N$ still lower the true value?
    2. Set $\sigma = 3$. Which share of the promised gain is real?
    3. Set $f = 0.02$. Find the best $N$, then halve $f$. Does the best $N$ double?

    **Observe.** In the left plot the winner has the critic value ${best_sample["critic"]:.2f}$ and the true value ${best_sample["true"]:.2f}$. The best of the {_n} draws has ${best_sample["best"]:.2f}$.
    On average over all draws, the critic promises ${best_now["critic"]:.2f}$ and the robot gets ${best_now["true"]:.2f}$. An exact critic would give ${best_now["ideal"]:.2f}$.
    Without holes, the real share of the promise is $s^2/(s^2 + \sigma^2) = {100 * _s**2 / (_s**2 + _sigma**2):.0f}$ %, for every $N$.
    At least one of the {_n} draws lies in a hole with probability $1 - (1 - f)^N = {100 * (1 - (1 - _f) ** _n):.0f}$ %. {_best}

    Best-of-$N$ also limits how far the choice can move from the policy.
    For distinct scores, the KL divergence is $\ln N - (N-1)/N = {selection_kl(_n):.2f}$, whatever the critic says.
    So $N$ works like the weight of a penalty: a small $N$ stays close to the policy.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_draws = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_draws])
    return (check_draws,)


@app.cell(hide_code=True)
def _(check_draws, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_draws.value)})
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _dips, _kept, _abl = measured_dip(), measured_retained(), measured_ablation()
    dip_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 40,
            color: { legend: true, domain: ["SAC+BC", "FQL"], range: ["#246bce", "#6f5cbd"] },
            x: { type: "log", domain: [8, 1250], ticks: [10, 30, 100, 300, 1000], tickFormat: "d", label: "BC weight α (cube-single)" },
            y: { domain: [0, 60], grid: true, label: "dip after the switch, in points" },
            marks: [
                Plot.line(rows, { x: "alpha", y: "dip", z: "agent", stroke: "agent", strokeWidth: 2.4 }),
                Plot.dot(rows, { x: "alpha", y: "dip", fill: "agent", r: 4.5 }), Plot.ruleY([0]),
            ],
        })""",
        variables={"rows": [{"agent": _a, "alpha": _r[0], "dip": _r[2]} for _a, _rs in _dips.items() for _r in _rs]},
        width=325, height=300,
    )
    _tasks = list(_kept)
    kept_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 40,
            color: { legend: true, domain: tasks, range: ["#246bce", "#147a68", "#b45b1b"] },
            x: { type: "point", domain: ["0", "10k", "100k", "1M"], label: "offline transitions K in the online buffer" },
            y: { domain: [0, 100], grid: true, label: "final success of FQL in %" },
            marks: [
                Plot.line(rows, { x: "K", y: "y", z: "task", stroke: "task", strokeWidth: 2.4 }),
                Plot.dot(rows, { x: "K", y: "y", fill: "task", r: 4.5 }), Plot.ruleY([0]),
            ],
        })""",
        variables={"tasks": _tasks, "rows": [{"task": _t, "K": {0: "0", 10_000: "10k", 100_000: "100k", 1_000_000: "1M"}[_c], "y": _y}
                                             for _t, _rs in _kept.items() for _c, _y in _rs]},
        width=325, height=300,
    )
    _parts = list(_abl["cube-double"])
    part_plot = ObservablePlot("""
        Plot.plot({
            width, height, marginTop: 28, marginBottom: 40, marginLeft: 132,
            color: { legend: true, domain: tasks, range: ["#147a68", "#b45b1b"] },
            x: { domain: [0, 100], grid: true, label: "final success of each seed in %" },
            y: { domain: parts, label: null },
            marks: [
                Plot.dot(rows.filter(d => d.task === tasks[0]), { x: "y", y: "part", fill: "task", fillOpacity: 0.45, r: 5, dy: -9 }),
                Plot.dot(rows.filter(d => d.task === tasks[1]), { x: "y", y: "part", fill: "task", fillOpacity: 0.45, r: 5, dy: 9 }),
                Plot.text(means.filter(d => d.task === tasks[0]), { x: "y", y: "part", text: () => "▼", fill: "task", fontSize: 13, dy: -21 }),
                Plot.text(means.filter(d => d.task === tasks[1]), { x: "y", y: "part", text: () => "▲", fill: "task", fontSize: 13, dy: 22 }),
            ],
        })""",
        variables={"tasks": list(_abl), "parts": _parts,
                   "rows": [{"task": _t, "part": _q, "y": _y} for _t, _d in _abl.items() for _q, _ys in _d.items() for _y in _ys],
                   "means": [{"task": _t, "part": _q, "y": float(np.mean(_ys))} for _t, _d in _abl.items() for _q, _ys in _d.items()]},
        width=410, height=300,
    )
    _c, _w = measured_chunks(), measured_draws()
    _share = lambda _K: f"{100 * retained_share(_K, 100_000):.0f} %"
    _mean = lambda _t, _q: f"{np.mean(_abl[_t][_q]):.0f} %"
    mo.vstack([
        mo.md(r"""
        ## 4. What the lesson measured, and what the toy does not show

        The lesson trains for 500,000 updates on recorded data and then for 100,000 online steps, in simulation.
        `cube-single` and `cube-double` move cubes with an arm. In `antsoccer`, a walking robot brings a ball to a goal.
        The tasks come from OGBench ([Park et al. (2024)](https://arxiv.org/abs/2410.20092)).
        The first two plots show means of 2 training seeds. The third shows 8 other seeds of the lesson's own agent. The triangles mark the means.
        This agent uses chunks of 5 actions and the best of 16 draws. Half of each batch comes from the recorded data.
        """),
        mo.hstack([dip_plot, kept_plot, part_plot], justify="start", align="end", gap=0.5),
        mo.md(rf"""
    Source: [`results/results.json`](../../reinforcement_learning/offline_to_online/results/results.json) of the lesson.
    Each point is a success rate over 100 episodes, except the dip, which uses 25 episodes for each evaluation.

    | Idea | Measurement |
    |:---|:---|
    | A weak penalty leaves a wrong critic, and the dip is deep. | FQL with $\alpha = 30$ loses {_dips["FQL"][1][2]} points, with $\alpha = 1000$ only {_dips["FQL"][4][2]}. But SAC+BC with $\alpha = 1000$ loses {_dips["SAC+BC"][3][2]}. |
    | $K$ offline transitions in the buffer give the share $K/(K+t)$. | After $t = 100{{,}}000$ steps it is {_share(10_000)}, {_share(100_000)} and {_share(1_000_000)} for the three values of $K$. Without any, FQL ends near 0 on the two hard tasks. |
    | Half of each batch offline keeps the critic in place. | Without it, the mean falls from {_mean("cube-double", "all parts")} to {_mean("cube-double", "no offline data")} and from {_mean("antsoccer", "all parts")} to {_mean("antsoccer", "no offline data")}. |
    | Chunks have a best length. | `antsoccer` with $h = 1, 5, 10$: {_c["antsoccer"][1]} %, {_c["antsoccer"][5]} %, {_c["antsoccer"][10]} %. `cube-double`: {_c["cube-double"][1]} %, {_c["cube-double"][5]} %, {_c["cube-double"][10]} %. |
    | More draws give a small gain or none. | $N = 1$ against 16: {_mean("cube-double", "no best-of-N, N = 1")} and {_mean("cube-double", "all parts")}, then {_mean("antsoccer", "no best-of-N, N = 1")} and {_mean("antsoccer", "all parts")}. $N = 32$ on `antsoccer`: {_w["antsoccer"][32]} % against {_w["antsoccer"][16]} % (2 seeds). |

    The toy has limits:

    - A table keeps the value of every action that no batch shows. A network can forget it, because all values share their weights. So the toy can understate the use of offline data.
    - The toy does not tell which sign the error of a real critic has. The lesson reports one case. For SAC+BC with $\alpha = 30$, the mean of the critic fell from -22 to about -40 after the switch. This fits a critic that was too high. But a worse policy also has lower true values, so the fall alone proves nothing.
    - In the toy, offline data delays the correction of a critic that is too high. The lesson tested offline data only at its selected BC weights, and there it helped.
    - The budget $E(h)$ adds a worst case to a mean cost. The lesson measured neither $\delta$ nor $\kappa$. Longer chunks also need a larger network output.
    - The lesson did not measure how many draws of its policy lie in a hole.
        """),
    ], gap=0.6)
    return


@app.cell(hide_code=True)
def _(mo):
    _k = chain_task()
    mo.accordion({
        "Derivation: when a dip can start": mo.md(rf"""
        Why look for a bound? A dip needs the order of the two values to flip at some step (T2).
        Let $v_s = \gamma^{{H-1-s}}$ be the true value of going on and $x = {_k["tray"]}$ the value of the tray. All $v_s$ lie above $x$.
        The policy goes on if $\hat Q(s, \text{{go on}}) > \hat Q(s, \text{{tray}})$. Follow both values during the online phase:

        1. The tray has the fixed target $x$. So its value stays between $x + e_u$ and $x$.
        2. Suppose that the policy goes on at every later step. Then the target of going on is $\gamma \hat Q(s+1, \text{{go on}})$. Its error is at most $\gamma\lvert e_d\rvert$, with the same sign.

        So the value of going on never falls below $v_s + \min(0, e_d)$, and the tray never rises above $x + \max(0, e_u)$.
        The policy keeps going on if the first bound lies above the second one at every step. The first step is the critical one, because $v_0$ is the smallest value:

        $$v_0 + \min(0, e_d) > x + \max(0, e_u).$$

        If both errors are negative, this is $e_d > -\Delta$, with $\Delta = v_0 - x = {safe_error():.3f}$. If both are positive, it is $e_u < \Delta$.
        If $e_d < 0 < e_u$, it is $e_u - e_d < \Delta$: the offline policy already goes on.

        The condition is enough to exclude a dip. The toy chooses a little softly, so its limits are slightly blurred. Outside of it, a race decides: which of the two values reaches its target first?
        Offline data speeds up one runner only. Exploration feeds the other one.
        Cal-QL enforces a condition of this kind. The learned value of the policy stays above the value of a reference policy (Definition 4.1).
        Tests: `test_small_errors_give_no_dip_and_large_ones_do`, `test_the_exact_averages_match_sampled_episodes`,
        `test_offline_data_helps_one_error_and_hurts_the_other`.
        """),
        "Derivation: the share of offline data": mo.md(r"""
        Why count the share? Only offline data refreshes the entries that the robot no longer visits (T3).
        A buffer starts with $K$ offline transitions, and the robot adds one transition in each step.
        After $t$ steps, a uniform draw is offline with probability $K/(K+t)$. The share is 1 at the switch and one half at $t = K$.
        *Symmetric sampling* ([Ball et al. 2023](https://arxiv.org/abs/2302.02948)) draws half of each batch from each source. The share stays at one half.

        In one round of the toy, an entry with the batch share $c$ closes the part $1 - e^{-10c}$ of its gap.
        Offline data gives each of the $H$ steps the share $\rho/H$. Online data gives a share only to the steps that the robot visits.
        If the robot drops the cube early, the later steps get almost nothing. Then only offline data refreshes them.
        Test: `test_retained_share_matches_draws_from_a_buffer`.
        """),
        "Derivation: the error budget of a chunk": mo.md(r"""
        Why add two errors? A longer chunk lowers one and raises the other (section 2).
        Let each backup add an error of at most $\delta$. The critic error then obeys $\epsilon \leftarrow \gamma^h \epsilon + \delta$, because the next value counts with $\gamma^h$.
        The fixed point is $\epsilon = \delta/(1-\gamma^h)$. For $h = 1$ and $\gamma = 0.99$ this is $100\,\delta$.

        Let a disturbance with the variance $\sigma_w^2$ push the state in each step. The policy corrects it only at the start of a chunk.
        Independent pushes add their variances (T4). After $j$ steps the deviation has the variance $j\sigma_w^2$. A quadratic cost then grows like $\kappa j$.
        One chunk costs $\kappa \sum_{j<h} \gamma^j j$, and all chunks together cost this number divided by $1-\gamma^h$.

        For $\gamma^h$ close to 1, $1-\gamma^h \approx h(1-\gamma)$ and $\sum_{j<h} j = h(h-1)/2$. So

        $$E(h) \approx \frac{1}{1-\gamma}\Big(\frac{\delta}{h} + \kappa\,\frac{h-1}{2}\Big).$$

        Set the slope $-\delta/h^2 + \kappa/2$ to 0: $h^* = \sqrt{2\delta/\kappa}$.
        Tests: `test_chunk_error_matches_a_time_loop`, `test_the_square_root_rule_finds_the_best_chunk`.
        """),
        "Derivation: the biased target, the chunk target, and data that reacts": mo.md(rf"""
        Why is the plain target biased? A corridor makes the bookkeeping exact.
        In a corridor, each step costs 1. A right action moves one cell toward the goal, a wrong action stands still.
        The policy is always right, so its true value at the distance $D$ is $-D$.
        The data starts with a right action. Each of the next $h-1$ actions is right with probability $q$, and $m$ of them are wrong.
        The plain target is $-h - (D - (h - m)) = -D - m$. Its mean is $-D - (h-1)(1-q)$.

        The target of the chunk critic is the same number. But it is stored under the $h$ actions that earned it.
        Playing these actions costs exactly $D + m$ steps, so the entry is right. The chunk with $m = 0$ gets $-D$, and the policy finds it.

        The last step needs that the data chose the $h$ actions without a look at the states between.
        Let a grasp slip with probability $c$. A data policy that looks plays "close, lift" only if nothing slipped. So this chunk has the success 1 in the data.
        Played without a look, it succeeds with $1 - c$. For $c = 0.2$ the critic is too high by {reactive_chunk(0.2)[0] - reactive_chunk(0.2)[1]:.1f}.
        In a world without randomness, nothing can happen between the actions, and this error is 0.
        Tests: `test_plain_backup_is_biased_and_the_chunk_backup_is_not`, `test_a_reactive_data_set_flatters_a_chunk`.
        """),
        "Derivation: the winner's curse and the KL divergence": mo.md(r"""
        Why does the winner disappoint? The choice looks at $y$, but the robot gets $x$.
        $y = x + \text{noise}$ is normal with the variance $s^2 + \sigma^2$ (T4). So the largest of $N$ values has the mean $e_N\sqrt{s^2+\sigma^2}$.
        For jointly normal numbers, $\mathbb E[x \mid y] = \frac{s^2}{s^2+\sigma^2}\,y$. The choice looks only at $y$, so this rule also holds for the winner:

        $$\mathbb E[x_{\text{win}}] = \frac{s^2}{s^2+\sigma^2}\,\mathbb E[y_{\text{win}}].$$

        With holes, let $F$ be the cumulative distribution and $p(y)$ the density of one critic value.
        All $N - 1$ other draws lie below $y$ with probability $F(y)^{N-1}$. So the winner has the density $N F(y)^{N-1} p(y)$.
        The code integrates the mean true value at $y$ with this density. A draw in a hole enters with its low true value.

        The same density gives the KL divergence of the winner from one draw of the policy. The ratio of the two densities is $N F^{N-1}$.
        For the winner, $F(y)$ is the largest of $N$ uniform numbers $U$, and $\mathbb E[\ln U] = -1/N$. So

        $$D_{KL} = \mathbb E\big[\ln N + (N-1)\ln U\big] = \ln N - \frac{N-1}{N}.$$

        Li et al. give it as an upper bound (their Eq. 10). It is exact if no two draws have the same score.
        Tests: `test_selection_curve_matches_monte_carlo`, `test_expected_max_and_the_shrinkage`, `test_selection_kl_matches_a_finite_policy`.
        """),
    })
    return


@app.cell(hide_code=True)
def _(mo):
    _c = teach_back_case()
    _runs = {_r: dip_summary(run_switch(_c["e_data"], _c["e_unseen"], _r)[0][0]) for _r in (0.0, 0.5, 0.9)}
    _text = lambda _d: f"{100 * _d['low']:.0f} %"
    mo.vstack([
        mo.md(rf"""
        ## 5. Teach back

        **Teach back.** Take the chain of section 1 with a critic that is too high. The error is {_c["e_data"]} on the demonstrated action and {_c["e_unseen"]} on the tray.
        A colleague fears the dip and fills 90 % of each batch with offline data. Does this help? What would you watch in the log?
        Then the colleague raises $N$ from 1 to {_c["N"]} to make up for the loss. Which draws will win? Answer aloud before you open the answer.
        """),
        mo.accordion({"Answer": mo.md(rf"""
            It does not help. Offline data corrects "go on" downward and never shows the tray.
            The tray keeps its false promise above $\Delta = {safe_error():.2f}$, so the robot changes to it.
            Only own trials remove the promise, and 90 % offline data makes them rare.
            The lowest success is {_text(_runs[0.0])} with $\rho = 0$, {_text(_runs[0.5])} with $\rho = 0.5$ and {_text(_runs[0.9])} with $\rho = 0.9$.
            In the log, the mean of the critic falls after the switch.

            A larger $N$ makes it worse while the promise exists. The maximum over the draws prefers exactly the actions whose value is too high.
            """)}),
        mo.md(r"""
        **Gap check.** If you expected help from the offline data, repeat task 3 of section 1. Watch the orange curve in the center plot.
        If the winner was not clear, set $f = 0.05$ in section 3 and raise $N$ step by step.
        Then read `sample_chunks` in [`qcfql_agent.py`](../../reinforcement_learning/offline_to_online/src/agents/qcfql_agent.py).
        The next notebook moves to language models, where the same question returns: what is a critic worth? See [`14_llm_agent_rl.py`](14_llm_agent_rl.py).
        """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack([
        mo.md("## 6. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
        mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
    ])
    return


if __name__ == "__main__":
    app.run()
