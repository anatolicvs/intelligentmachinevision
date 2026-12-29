"""The same objective for a model that picks one of eight answers, as a language model picks words.

The generator of generator.py can follow the slope of the reward, because a shape is a pair of numbers. An answer in
words has no slope. RL post-training then uses the policy gradient: sample answers, score them, make the good ones
more likely. The KL term to the reference model stays the same, and so does the exact answer p exp(r / beta).
"""

import numpy as np


def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()


def best(log_p, r, beta):
    """The exact answer of max E_q[r] - beta KL(q || p)."""
    return softmax(log_p + r / beta)


def kl(q, log_p):
    return float((q * (np.log(np.maximum(q, 1e-300)) - log_p)).sum())


def policy_gradient(log_p, r, beta, steps=4000, batch=256, lr=0.2, seed=0):
    """REINFORCE with a batch mean as baseline. The score of an answer is r - beta log(q / p). Returns the policy."""
    rng = np.random.default_rng(seed)
    logits = np.array(log_p, dtype=float)
    for k in range(steps):
        q = softmax(logits)
        pick = rng.choice(len(q), batch, p=q)
        score = r[pick] - beta * (np.log(q[pick]) - log_p[pick])
        gain = (score - score.mean()) / batch
        slope = np.bincount(pick, weights=gain, minlength=len(q)) - gain.sum() * q
        logits = logits + lr * (1 - k / steps) * slope
    return softmax(logits)
