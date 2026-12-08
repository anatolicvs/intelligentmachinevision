"""The feedback loop: run the program, read the records, edit the program, run again.

In the benchmark a coding agent (a language model) writes and edits the program. Here
a rule table stands in for the agent, so the loop runs in a second and its choices
are easy to follow. The lesson compares three editors that differ in one thing only:
what they read before they choose an edit.

    record  reads the full record with the privileged state (diagnose_record)
    event   reads only the error message of the program (diagnose_event)
    blind   reads only "failed" and picks one of the open edits by chance
"""

from collections import Counter

import numpy as np

from .sampler import sample_instance
from .scoring import median_cycle_time, rates
from .world import STAGES, Cell, Policy, diagnose_event, diagnose_record, run_episode, with_edit


def run_cell(policy, level, seed, n=30, cell=None, run_seed=0, with_truth=False):
    """Runs the program on the n instances of one benchmark cell. Returns the episodes."""
    cell = cell or Cell()
    rng = np.random.default_rng([run_seed, seed, int(str(level)[-1])])
    return [run_episode(sample_instance(level, seed, episode), policy, cell, rng, with_truth) for episode in range(n)]


def summary(episodes):
    out = rates(episodes)
    out["cycle_s"] = median_cycle_time(episodes)
    return out


def failure_sources(episodes, diagnose, cell):
    """How often each stage is named as the source, over the failed attempts."""
    counts = Counter()
    for episode in episodes:
        for step in episode["steps"]:
            stage = diagnose(step, cell)
            if stage:
                counts[stage] += 1
    return counts


def choose_edit(policy, episodes, editor, cell, rng):
    """The next program of one editor. Returns (policy, reason). The policy stays when no edit is open."""
    open_edits = {stage: with_edit(policy, stage) for stage in STAGES}
    open_edits = {stage: p for stage, p in open_edits.items() if p is not None}
    if not open_edits:
        return policy, "no edit left"
    if editor == "blind":
        stage = sorted(open_edits)[int(rng.integers(len(open_edits)))]
        return open_edits[stage], f"{stage}: by chance"
    diagnose = diagnose_record if editor == "record" else diagnose_event
    counts = failure_sources(episodes, diagnose, cell)
    for stage, count in counts.most_common():
        if stage in open_edits:
            return open_edits[stage], f"{stage}: {count} of {sum(counts.values())} failures"
    return policy, "no failure with an open edit"


def improve(editor, level, rounds=2, dev_seed=1000, test_seed=2000, n=30, cell=None, start=None, editor_seed=0):
    """Runs the loop. Returns one row for each round: the program, its score on the test set, the edit that follows.

    The editor reads only the development instances (dev_seed). The score comes from
    other instances (test_seed), which no edit has seen.
    """
    cell = cell or Cell()
    policy = start or Policy()
    rng = np.random.default_rng([editor_seed, dev_seed])
    rows = []
    for r in range(rounds + 1):
        test = summary(run_cell(policy, level, test_seed, n, cell, run_seed=r))
        row = {"round": r, "policy": policy.label(), "object_rate": test["object_rate"],
               "instance_rate": test["instance_rate"], "cycle_s": test["cycle_s"], "edit": ""}
        if r < rounds:
            dev = run_cell(policy, level, dev_seed, n, cell, run_seed=100 + r)
            policy, row["edit"] = choose_edit(policy, dev, editor, cell, rng)
        rows.append(row)
    return rows
