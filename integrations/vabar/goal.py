"""Evaluate a success condition: thresholds, "And", and the hold clause.

A goal of a task document is a tree. Its leaves compare one measured value with a
limit, for example (<= (speed wrench_1) 0.15). "And" joins leaves. (hold-for T X)
is true when X stayed true for T seconds without a break. The reward "(fraction)"
is the share of the leaves that are true now.

Source of the meaning: the goal blocks of the upstream documents and the comments in
third_party/VABAR/tasks/tool_hanging/tool_hanging.suite.
"""

import numpy as np

COMPARE = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, "<": lambda a, b: a < b}


def leaf_true(leaf, value):
    """One leaf with its measured value. A leaf with no comparison is true when the value is true."""
    if isinstance(leaf, list) and leaf and leaf[0] in COMPARE:
        return bool(COMPARE[leaf[0]](float(value), float(leaf[2])))
    return bool(value)


def fraction(leaves, values):
    """The reward "(fraction)": the share of the leaves that are true."""
    return sum(leaf_true(leaf, value) for leaf, value in zip(leaves, values)) / len(leaves)


def first_hold(t, ok, seconds):
    """The first time at which `ok` has been true for `seconds` without a break. None when that never occurs.

    t   times of the samples, s
    ok  truth of the condition at each sample
    """
    start = None
    for time, value in zip(t, ok):
        if not value:
            start = None
            continue
        if start is None:
            start = time
        if time - start >= seconds - 1e-9:
            return float(time)
    return None


def speed(t, xyz):
    """Speed of a point from its sampled positions, m/s. The first sample gets 0."""
    t, xyz = np.asarray(t, dtype=float), np.asarray(xyz, dtype=float)
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.diff(t)
    return np.concatenate(([0.0], step))


def upstream_values(metrics, group, clauses):
    """The measured value of each clause of one goal group, from the metrics of an upstream episode record.

    Upstream names them goal.<group>.<clause>.<quantity>, for example goal.0.1.force.
    """
    values = []
    for c in range(clauses):
        prefix = f"goal.{group}.{c}."
        found = {k[len(prefix):]: v for k, v in metrics.items() if k.startswith(prefix)}
        names = [k for k, v in found.items() if isinstance(v, (int, float, bool)) and "." not in k]
        preferred = [k for k in names if k in ("force", "speed", "distance", "fraction", "encloses", "value")]
        values.append(found[(preferred or names)[0]] if (preferred or names) else None)
    return values
