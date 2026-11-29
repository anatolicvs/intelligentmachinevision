"""Three algorithms of the GR00T 2 whitepaper as plain NumPy code.

GR00T 2 weights are not public (checked 2026-11-28), but these three tools need no model:

1. ``bradley_terry_elo`` / ``bootstrap_elo``: rank policies from blinded A/B runs (whitepaper Eq. 4 and 6, p67-68).
2. ``grpo_advantages``: leave-one-out advantages with a running memory per start state (Eq. 12-14, p85-86).
3. ``steering_marks`` / ``draw_marks``: grasp and release pixels from gripper events (visual steering, p102-103).

Source PDF: research/gr00t2_whitepaper.pdf. Digest: third_party/_digests/gr00t-2.md.
Choices that the paper does not state are marked "ours" in the docstrings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------------------------------------------------
# 1. Bradley-Terry ratings and Elo (Eq. 4: P(i beats j) = p_i / (p_i + p_j); Eq. 6: Elo_i = 1500 + 400 log10(p_i / p_bar))
# ---------------------------------------------------------------------------------------------------------------------


def bradley_terry_elo(comparisons, n_policies: int, prior: float = 0.1, iters: int = 2000, tol: float = 1e-10) -> np.ndarray:
    """Elo score of each policy from pairwise results.

    comparisons: iterable of (i, j, outcome). outcome 1.0: i won, 0.0: j won, 0.5: tie (ours: half a win each).
    prior: weight of one virtual tie between every pair (ours). It keeps a policy without wins at a finite score.
    Fit: the minorization-maximization update of Hunter (2004), p_i <- W_i / sum_j n_ij / (p_i + p_j).
    p_bar is the geometric mean of all p_i (ours), so the mean Elo is exactly 1500.
    """
    wins = np.zeros(n_policies)
    games = np.zeros((n_policies, n_policies))
    for i, j, outcome in comparisons:
        if i == j:
            raise ValueError("a policy cannot play itself")
        wins[i] += outcome
        wins[j] += 1.0 - outcome
        games[i, j] += 1.0
        games[j, i] += 1.0
    off_diag = 1.0 - np.eye(n_policies)
    wins = wins + prior * 0.5 * off_diag.sum(axis=1)
    games = games + prior * off_diag
    if np.any(wins <= 0.0):
        raise ValueError("each policy needs a win, a tie or prior > 0")
    p = np.ones(n_policies)
    for _ in range(iters):
        denom = (games / (p[:, None] + p[None, :])).sum(axis=1)
        p_new = wins / denom
        p_new /= np.exp(np.mean(np.log(p_new)))  # fix the scale: geometric mean 1
        if np.max(np.abs(np.log(p_new) - np.log(p))) < tol:
            p = p_new
            break
        p = p_new
    return 1500.0 + 400.0 * np.log10(p)


def bootstrap_elo(comparisons_by_task: dict, n_policies: int, n_boot: int = 500, seed: int = 0, prior: float = 0.1):
    """Elo with a 95 % interval. Tasks, not trials, are the independent units (whitepaper p71-72).

    Returns (elo, low, high), each of shape (n_policies,).
    """
    rng = np.random.default_rng(seed)
    tasks = list(comparisons_by_task)
    every = [c for t in tasks for c in comparisons_by_task[t]]
    elo = bradley_terry_elo(every, n_policies, prior=prior)
    samples = np.empty((n_boot, n_policies))
    for b in range(n_boot):
        picked = rng.choice(len(tasks), size=len(tasks), replace=True)
        samples[b] = bradley_terry_elo([c for k in picked for c in comparisons_by_task[tasks[k]]], n_policies, prior=prior)
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return elo, low, high


# ---------------------------------------------------------------------------------------------------------------------
# 2. GRPO advantages with a leave-one-out baseline and context memory (Eq. 12-14)
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class GroupRollouts:
    """N_g rollouts that start from the same start state (group g)."""

    key: str  # identifies the start state, for the memory m_g
    returns: np.ndarray  # R_{g,i}, shape (N_g,). Binary on real robots (p89).
    lengths: np.ndarray  # T_{g,i}: decisions (action chunks) in rollout i, shape (N_g,)


def grpo_advantages(groups: list[GroupRollouts], memory: dict[str, float], h: float = 2.0, alpha: float = 0.25):
    """Per-decision advantages for each group, and the updated memory.

    Eq. 12: b_{g,i} = (h_g m_g + sum_{j != i} R_{g,j}) / (h_g + N_g - 1), A_{g,i} = R_{g,i} - b_{g,i}.
            h_g = 0 on the first visit of start state g, else h (2 in the paper).
    Eq. 13: A_hat_{g,i,t} = c A_{g,i} / T_{g,i}, c = sum T_{g,i} / sum |A_{g,i}| (over the whole batch).
    Eq. 14: m_g <- alpha mu_g + (1 - alpha) m_g, mu_g = mean return of the group, alpha = 0.25.
            On the first visit m_g = mu_g (ours: the paper gives no initial value).
    Returns (list of per-decision advantage arrays, new memory dict). The input memory is not changed.
    """
    raw = []
    for g in groups:
        r = np.asarray(g.returns, dtype=float)
        n = len(r)
        if n < 2:
            raise ValueError("a group needs two rollouts or more")
        h_g = h if g.key in memory else 0.0
        m_g = memory.get(g.key, 0.0)
        baseline = (h_g * m_g + (r.sum() - r)) / (h_g + n - 1)
        raw.append(r - baseline)
    total_t = float(sum(np.sum(g.lengths) for g in groups))
    total_abs = float(sum(np.abs(a).sum() for a in raw))
    c = total_t / total_abs if total_abs > 0.0 else 0.0
    per_decision = [c * a / np.asarray(g.lengths, dtype=float) for a, g in zip(raw, groups)]
    new_memory = dict(memory)
    for g in groups:
        mu = float(np.mean(g.returns))
        new_memory[g.key] = alpha * mu + (1.0 - alpha) * memory[g.key] if g.key in memory else mu
    return per_decision, new_memory


# ---------------------------------------------------------------------------------------------------------------------
# 3. Visual steering marks (p102-103)
# ---------------------------------------------------------------------------------------------------------------------

ARM_COLORS = {"left": (255, 0, 255), "right": (0, 255, 255)}  # magenta = left, cyan = right (p102)


def project_points(points_world: np.ndarray, intrinsic, t_cam_world: np.ndarray) -> np.ndarray:
    """World points (n, 3) to pixels (n, 2). OpenCV camera: x right, y down, z forward."""
    fx, fy, cx, cy = intrinsic
    p = np.c_[np.atleast_2d(points_world), np.ones(len(np.atleast_2d(points_world)))] @ np.asarray(t_cam_world).T
    z = p[:, 2]
    if np.any(z <= 0.0):
        raise ValueError("a mark lies behind the camera")
    return np.c_[fx * p[:, 0] / z + cx, fy * p[:, 1] / z + cy]


def steering_marks(tcp_world: np.ndarray, gripper_closed: np.ndarray, intrinsic, t_cam_world: np.ndarray,
                   arm: str = "right") -> list[dict]:
    """One mark pair per manipulation step: grasp pixel and release pixel.

    The paper extracts marks from grasp and release events of existing demonstrations, with no manual labels:
    grasp = the gripper closes, release = the gripper opens; the end-effector position at that time is projected
    into the scene camera (p102-103). gripper_closed: boolean array (T,), e.g. width < threshold.
    A grasp without a later release (the episode ends holding the object) gives no step (ours).
    """
    closed = np.asarray(gripper_closed, dtype=bool)
    change = np.diff(closed.astype(int))
    grasps = list(np.nonzero(change == 1)[0] + 1)
    releases = list(np.nonzero(change == -1)[0] + 1)
    steps = []
    for tg in grasps:
        later = [tr for tr in releases if tr > tg]
        if not later:
            continue
        tr = later[0]
        px = project_points(np.asarray(tcp_world)[[tg, tr]], intrinsic, t_cam_world)
        steps.append({"arm": arm, "t_grasp": int(tg), "t_release": int(tr),
                      "grasp_px": px[0].tolist(), "release_px": px[1].tolist()})
    return steps


def draw_marks(image: np.ndarray, steps: list[dict], radius: int = 6) -> np.ndarray:
    """Filled disc at the grasp pixel, plus-shaped cross at the release pixel, colored by arm (p102)."""
    out = np.array(image, copy=True)
    h, w = out.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    for s in steps:
        color = np.array(ARM_COLORS[s["arm"]], dtype=out.dtype)
        gx, gy = s["grasp_px"]
        out[(xx - gx) ** 2 + (yy - gy) ** 2 <= radius**2] = color
        rx, ry = s["release_px"]
        bar = max(1, radius // 3)
        cross = ((np.abs(xx - rx) <= radius) & (np.abs(yy - ry) <= bar)) | (
            (np.abs(yy - ry) <= radius) & (np.abs(xx - rx) <= bar))
        out[cross] = color
    return out
