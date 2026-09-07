"""Reference solution: data valuation and curation toolkit on synthetic
demonstration-episode embeddings.

See exercise.py for the full interview framing, problem statement, and
hints. This file is a clean, typed, commented implementation of the same
API. Dependencies: python stdlib, numpy, torch only.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

# ──────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────
@dataclass
class DemoDataset:
    """A synthetic set of demonstration-episode embeddings with a hidden
    ground-truth regression target and hidden ground-truth curation labels.

    The regression target is a stand-in for "some scalar signal a downstream
    model needs to fit" (in a real pipeline: an action, a value estimate, a
    success probability). It lets the valuation methods in this file be
    checked against a known-correct answer, exactly like the course's hw3
    imitation-learning pipeline can be checked with `check_success`.

    Attributes:
        episode_ids: (N,) list of unique string ids, "ep_0000", "ep_0001", ...
        embeddings: (N, D) float64 per-episode feature embeddings.
        targets: (N,) float64 regression targets = embeddings @ w_true + noise.
        cluster_id: (N,) int, the near-duplicate cluster index (>=0) an
            episode belongs to, or -1 if it is not part of a planted
            duplicate cluster. Ground truth, for test/eval use only -- a
            real pipeline would not have this label available.
        is_rare_high_value: (N,) bool, True for the small set of planted
            rare episodes whose private embedding dimension carries a clean
            signal no other episode carries. Ground truth, for test/eval
            use only.
        probe_embeddings: (M, D) a held-out "probe"/eval set standing in for
            target-task rollouts or a validation split -- the set curation
            and valuation methods are trying to serve well.
        probe_targets: (M,) targets for the probe set.
    """

    episode_ids: list[str]
    embeddings: np.ndarray
    targets: np.ndarray
    cluster_id: np.ndarray
    is_rare_high_value: np.ndarray
    probe_embeddings: np.ndarray
    probe_targets: np.ndarray


@dataclass
class DiversityScore:
    """Two complementary diversity summaries of a set of embeddings.

    Attributes:
        mean_pairwise_distance: average Euclidean distance over all unordered
            pairs -- cheap, intuitive, but dominated by scale/outliers.
        vendi_score: exp(entropy of the eigenvalues of the trace-normalized
            similarity kernel) -- the "effective number of distinct samples",
            in [1, n]. 1 if all embeddings are identical, n if all are
            mutually orthogonal (Friedman & Dieng, TMLR 2023).
    """

    mean_pairwise_distance: float
    vendi_score: float


@dataclass
class CurationDecision:
    """One keep/discard decision for a single episode, with a human-readable
    justification a data-pipeline audit log would want to see.

    Attributes:
        episode_id: which episode this decision is about.
        keep: True = keep in the curated dataset, False = discard.
        justification: short free-text explanation of *why*.
    """

    episode_id: str
    keep: bool
    justification: str


# ──────────────────────────────────────────────────────────────────────────
# Synthetic dataset generation (provided -- not a TODO)
# ──────────────────────────────────────────────────────────────────────────
# Embedding layout: dim = n_shared_dims + n_rare.
#   - dims [0, n_shared_dims): a "shared" subspace every episode has signal
#     in (background episodes, duplicate-cluster episodes, and rare episodes
#     all populate it).
#   - dims [n_shared_dims, n_shared_dims + n_rare): "private" dims. Private
#     dim i is large (~PRIVATE_SIGNAL) *only* for rare episode i and the
#     probe points built to test that direction; every other episode has
#     only tiny noise there. This is what makes the rare episodes
#     information-theoretically necessary to fit w_true along those
#     directions -- and hence gives leave-one-out and TracIn value a
#     deterministic, testable top-10% ranking instead of a "usually" one.
PRIVATE_SIGNAL = 2.5
PRIVATE_NOISE_STD = 0.05


def generate_synthetic_dataset(
    seed: int = 0,
    n_background: int = 26,
    n_clusters: int = 4,
    cluster_size: int = 5,
    n_rare: int = 4,
    n_shared_dims: int = 3,
    n_probe_per_rare: int = 3,
    n_probe_background: int = 10,
) -> DemoDataset:
    """Generate a synthetic demonstration-episode dataset.

    Composition (default args): 26 background episodes + 4 clusters x 5
    near-duplicate episodes (20) + 4 rare high-value episodes = 50 episodes
    total, plus a 22-point probe set (10 background-like + 4 x 3 aimed at
    each rare episode's private direction).

    Returns:
        A DemoDataset. See the class docstring for field semantics.
    """
    rng = np.random.default_rng(seed)
    dim = n_shared_dims + n_rare
    # Shared-dim weights are random per seed; private-dim weights are fixed
    # at a sizable, non-random magnitude so every rare episode's private
    # direction is *guaranteed* to matter for the target, regardless of
    # seed -- otherwise a random near-zero weight would occasionally make a
    # rare episode's information genuinely worthless, which is a legitimate
    # possibility in the real world but would make the planted-value test
    # flaky rather than a reliable check of the ranking methods themselves.
    w_shared = rng.normal(loc=0.0, scale=1.0, size=n_shared_dims)
    w_private = np.full(n_rare, 2.0)
    w_true = np.concatenate([w_shared, w_private])

    embeddings: list[np.ndarray] = []
    targets: list[float] = []
    cluster_ids: list[int] = []
    is_rare: list[bool] = []

    def _target(emb: np.ndarray, noise_std: float) -> float:
        return float(emb @ w_true + rng.normal(0.0, noise_std))

    # -- background episodes: shared-dim signal only, near-zero private dims.
    for _ in range(n_background):
        shared = rng.normal(0.0, 1.0, size=n_shared_dims)
        private = rng.normal(0.0, PRIVATE_NOISE_STD, size=n_rare)
        emb = np.concatenate([shared, private])
        embeddings.append(emb)
        targets.append(_target(emb, noise_std=0.3))
        cluster_ids.append(-1)
        is_rare.append(False)

    # -- near-duplicate clusters: pick centers with low pairwise cosine
    #    similarity (rejection sampling) so clusters never collide with each
    #    other, then replicate each center with a tiny perturbation.
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    centers = []
    margin = 0.5
    # Rejection sampling with an adaptively relaxed margin: nearly always
    # succeeds well within the tight margin, but this guarantees termination
    # (instead of occasionally raising) for any (n_clusters, n_shared_dims).
    while len(centers) < n_clusters:
        found_this_round = False
        for _ in range(2_000):
            cand_shared = rng.normal(0.0, 1.2, size=n_shared_dims)
            cand_private = rng.normal(0.0, PRIVATE_NOISE_STD, size=n_rare)
            cand = np.concatenate([cand_shared, cand_private])
            if all(abs(_cosine(cand, c)) < margin for c in centers):
                centers.append(cand)
                found_this_round = True
                break
        if not found_this_round:
            margin = min(margin + 0.1, 0.95)

    for c_idx, center in enumerate(centers):
        # A shared per-cluster noise offset so *targets* are also
        # near-duplicate within the cluster, not just embeddings.
        cluster_noise = rng.normal(0.0, 0.3)
        for _ in range(cluster_size):
            jitter = rng.normal(0.0, 1e-3, size=dim)
            emb = center + jitter
            embeddings.append(emb)
            targets.append(float(emb @ w_true + cluster_noise + rng.normal(0.0, 1e-3)))
            cluster_ids.append(c_idx)
            is_rare.append(False)

    # -- rare high-value episodes: one-hot private-dim signal, clean target.
    rare_embeddings = []
    for r_idx in range(n_rare):
        shared = rng.normal(0.0, 0.3, size=n_shared_dims)
        private = np.zeros(n_rare)
        private[r_idx] = PRIVATE_SIGNAL
        emb = np.concatenate([shared, private])
        embeddings.append(emb)
        targets.append(_target(emb, noise_std=0.01))
        cluster_ids.append(-1)
        is_rare.append(True)
        rare_embeddings.append(emb)

    embeddings_arr = np.stack(embeddings).astype(np.float64)
    targets_arr = np.array(targets, dtype=np.float64)
    cluster_id_arr = np.array(cluster_ids, dtype=np.int64)
    is_rare_arr = np.array(is_rare, dtype=bool)
    episode_ids = [f"ep_{i:04d}" for i in range(embeddings_arr.shape[0])]

    # -- probe set: background-like queries (tests the shared subspace) plus
    #    queries aimed at each rare episode's private direction (tests
    #    whether that direction's weight was learnable at all).
    probe_embeddings = []
    probe_targets = []
    for _ in range(n_probe_background):
        shared = rng.normal(0.0, 1.0, size=n_shared_dims)
        private = rng.normal(0.0, PRIVATE_NOISE_STD, size=n_rare)
        emb = np.concatenate([shared, private])
        probe_embeddings.append(emb)
        probe_targets.append(_target(emb, noise_std=0.05))

    for r_idx in range(n_rare):
        for _ in range(n_probe_per_rare):
            shared = rng.normal(0.0, 0.3, size=n_shared_dims)
            private = np.zeros(n_rare)
            private[r_idx] = PRIVATE_SIGNAL + rng.normal(0.0, 0.1)
            emb = np.concatenate([shared, private])
            probe_embeddings.append(emb)
            probe_targets.append(_target(emb, noise_std=0.01))

    return DemoDataset(
        episode_ids=episode_ids,
        embeddings=embeddings_arr,
        targets=targets_arr,
        cluster_id=cluster_id_arr,
        is_rare_high_value=is_rare_arr,
        probe_embeddings=np.stack(probe_embeddings).astype(np.float64),
        probe_targets=np.array(probe_targets, dtype=np.float64),
    )


# ──────────────────────────────────────────────────────────────────────────
# Diversity: mean pairwise distance and Vendi score
# ──────────────────────────────────────────────────────────────────────────
def mean_pairwise_distance(embeddings: np.ndarray) -> float:
    """Average Euclidean distance over all unordered pairs of rows.

    Args:
        embeddings: (N, D), N >= 2.
    Returns:
        Scalar mean pairwise distance.
    """
    n = embeddings.shape[0]
    diffs = embeddings[:, None, :] - embeddings[None, :, :]  # (N, N, D)
    dist = np.linalg.norm(diffs, axis=-1)  # (N, N)
    iu = np.triu_indices(n, k=1)
    return float(dist[iu].mean())


def vendi_score(embeddings: np.ndarray) -> float:
    """Vendi score: exp(Shannon entropy of the eigenvalues of K/n), where K
    is the cosine-similarity Gram matrix of the (L2-normalized) embeddings.

    K = X_norm @ X_norm.T is a Gram matrix of unit vectors, so it is PSD by
    construction, K_ii = 1, and eigenvalues of K/n are automatically
    non-negative and sum to 1 (trace(K/n) = n * (1/n) = 1) -- exactly the
    probability distribution over "effective modes" the Vendi score is
    defined over.

    Args:
        embeddings: (N, D), N >= 2.
    Returns:
        Scalar in [1, N].
    """
    n = embeddings.shape[0]
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    x_norm = embeddings / norms
    kernel = x_norm @ x_norm.T  # (N, N), PSD, diag == 1
    eigvals = np.linalg.eigvalsh(kernel) / n
    eigvals = np.clip(eigvals, 0.0, None)  # guard tiny negative numerical noise
    eigvals = eigvals[eigvals > 1e-12]  # 0 * log(0) := 0, so just drop them
    entropy = -np.sum(eigvals * np.log(eigvals))
    return float(np.exp(entropy))


def diversity_score(embeddings: np.ndarray) -> DiversityScore:
    """Bundle mean_pairwise_distance and vendi_score for one embedding set."""
    return DiversityScore(
        mean_pairwise_distance=mean_pairwise_distance(embeddings),
        vendi_score=vendi_score(embeddings),
    )


# ──────────────────────────────────────────────────────────────────────────
# Coverage
# ──────────────────────────────────────────────────────────────────────────
def coverage(dataset_emb: np.ndarray, target_emb: np.ndarray, radius: float) -> float:
    """Fraction of target_emb points that have a dataset_emb neighbor within
    `radius` (Euclidean). This is a recall-style coverage metric: "if the
    target set is the distribution we actually care about (e.g. a real-robot
    eval set), what fraction of it does our collected dataset represent?"

    Args:
        dataset_emb: (N, D) the collected/candidate dataset.
        target_emb: (M, D) the distribution we want covered.
        radius: non-negative distance threshold.
    Returns:
        Fraction in [0, 1].
    """
    diffs = target_emb[:, None, :] - dataset_emb[None, :, :]  # (M, N, D)
    dist = np.linalg.norm(diffs, axis=-1)  # (M, N)
    min_dist = dist.min(axis=1)  # (M,)
    return float(np.mean(min_dist <= radius))


# ──────────────────────────────────────────────────────────────────────────
# Redundancy / near-duplicate detection
# ──────────────────────────────────────────────────────────────────────────
def find_near_duplicates(embeddings: np.ndarray, cosine_threshold: float) -> list[list[int]]:
    """Group indices whose pairwise cosine similarity is >= cosine_threshold
    into near-duplicate groups via union-find over a similarity graph.

    Only groups of size >= 2 are returned (singleton "groups" carry no
    redundancy information).

    Args:
        embeddings: (N, D).
        cosine_threshold: similarity threshold in (0, 1], e.g. 0.99.
    Returns:
        List of groups, each a sorted list of >= 2 indices. Groups are
        disjoint and cover every duplicated index exactly once.
    """
    n = embeddings.shape[0]
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    x_norm = embeddings / norms
    sim = x_norm @ x_norm.T  # (N, N)

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= cosine_threshold:
                union(i, j)

    groups_by_root: dict[int, list[int]] = {}
    for i in range(n):
        groups_by_root.setdefault(find(i), []).append(i)

    return [sorted(g) for g in groups_by_root.values() if len(g) >= 2]


def redundancy_fraction(embeddings: np.ndarray, cosine_threshold: float) -> float:
    """Fraction of episodes that are "extra" copies within a near-duplicate
    group (group size - 1 summed over groups, divided by N). 0 = no
    redundancy, close to 1 = almost everything is a duplicate of something.
    """
    n = embeddings.shape[0]
    groups = find_near_duplicates(embeddings, cosine_threshold)
    redundant_count = sum(len(g) - 1 for g in groups)
    return float(redundant_count) / float(n)


# ──────────────────────────────────────────────────────────────────────────
# k-center greedy coreset selection
# ──────────────────────────────────────────────────────────────────────────
def k_center_greedy(embeddings: np.ndarray, k: int, seed: int = 0) -> list[int]:
    """Greedy k-center coreset selection (Sener & Savarese, 2018): a
    2-approximation to the NP-hard k-center problem.

    Start from one random point; repeatedly add the point whose distance to
    its nearest already-selected point is largest (the point currently
    "worst covered"), until k points are selected.

    Args:
        embeddings: (N, D).
        k: number of points to select. If k >= N, returns all indices.
        seed: seed for the random initial point (for reproducibility).
    Returns:
        List of k selected indices (or N if k >= N), in selection order.
    """
    n = embeddings.shape[0]
    if k >= n:
        return list(range(n))
    rng = np.random.default_rng(seed)
    start = int(rng.integers(0, n))
    selected = [start]
    min_dist = np.linalg.norm(embeddings - embeddings[start], axis=1)
    min_dist[start] = -1.0  # never re-select the start point
    for _ in range(k - 1):
        next_idx = int(np.argmax(min_dist))
        selected.append(next_idx)
        d = np.linalg.norm(embeddings - embeddings[next_idx], axis=1)
        min_dist = np.minimum(min_dist, d)
        min_dist[next_idx] = -1.0
    return selected


# ──────────────────────────────────────────────────────────────────────────
# Ridge regression proxy model + closed-form leave-one-out value
# ──────────────────────────────────────────────────────────────────────────
def ridge_fit(x: np.ndarray, y: np.ndarray, ridge_lambda: float) -> np.ndarray:
    """Closed-form ridge regression with an explicit bias term.

    w* = argmin_w ||X_b w - y||^2 + lambda * ||w||^2 (bias excluded from the
    penalty is a common convention, but for this toy proxy we penalize the
    whole augmented vector for simplicity -- it does not change the ranking
    behaviour used by the tests).

    Args:
        x: (N, D) features.
        y: (N,) targets.
        ridge_lambda: L2 penalty, > 0 for numerical stability even when
            N < D or X is rank-deficient (e.g. after leaving one point out).
    Returns:
        w: (D + 1,) weights, with w[-1] the bias term.
    """
    n, d = x.shape
    x_aug = np.hstack([x, np.ones((n, 1))])
    a = x_aug.T @ x_aug + ridge_lambda * np.eye(d + 1)
    b = x_aug.T @ y
    return np.linalg.solve(a, b)


def ridge_predict(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Apply ridge weights (with bias in w[-1]) to features x -> (N,) predictions."""
    n = x.shape[0]
    x_aug = np.hstack([x, np.ones((n, 1))])
    return x_aug @ w


def loo_value_ridge(
    train_x: np.ndarray,
    train_y: np.ndarray,
    probe_x: np.ndarray,
    probe_y: np.ndarray,
    ridge_lambda: float = 1.0,
) -> np.ndarray:
    """Leave-one-out value of every training point, measured as the change in
    probe-set MSE when that point is removed and the ridge model is refit.

    value[i] = mse(without i) - mse(with everyone) . Positive = removing it
    *hurts* (valuable); negative or ~0 = removing it doesn't matter (or even
    helps slightly, e.g. noisy/mislabeled points).

    Args:
        train_x: (N, D).
        train_y: (N,).
        probe_x: (M, D) held-out probe/eval set.
        probe_y: (M,).
        ridge_lambda: L2 penalty passed to ridge_fit.
    Returns:
        (N,) value array.
    """
    n = train_x.shape[0]
    w_full = ridge_fit(train_x, train_y, ridge_lambda)
    loss_full = float(np.mean((ridge_predict(probe_x, w_full) - probe_y) ** 2))

    values = np.zeros(n)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        mask[i] = False
        w_loo = ridge_fit(train_x[mask], train_y[mask], ridge_lambda)
        loss_loo = float(np.mean((ridge_predict(probe_x, w_loo) - probe_y) ** 2))
        values[i] = loss_loo - loss_full
        mask[i] = True
    return values


# ──────────────────────────────────────────────────────────────────────────
# TracIn-style gradient-similarity influence for a small torch linear model
# ──────────────────────────────────────────────────────────────────────────
class LinearProbe(nn.Module):
    """A one-layer linear regressor: state_dim -> 1 scalar prediction."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, dim) -> (B,) predictions."""
        return self.linear(x).squeeze(-1)


def train_linear_probe_with_checkpoints(
    train_x: np.ndarray,
    train_y: np.ndarray,
    lr: float = 0.1,
    epochs: int = 60,
    n_checkpoints: int = 4,
    seed: int = 0,
) -> tuple[LinearProbe, list[dict], float]:
    """Train a LinearProbe with full-batch SGD, snapshotting `n_checkpoints`
    evenly-spaced parameter states *before* their epoch's update (the
    checkpoints TracIn sums gradient-similarity over).

    Returns:
        model: the fully-trained LinearProbe.
        checkpoints: list of state_dict deep copies, oldest first.
        lr: the (constant) learning rate used -- TracIn's per-checkpoint
            weight eta_i.
    """
    torch.manual_seed(seed)
    dim = train_x.shape[1]
    model = LinearProbe(dim)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    x_t = torch.tensor(train_x, dtype=torch.float32)
    y_t = torch.tensor(train_y, dtype=torch.float32)

    checkpoint_epochs = set(np.linspace(0, epochs - 1, n_checkpoints, dtype=int).tolist())
    checkpoints: list[dict] = []

    for epoch in range(epochs):
        if epoch in checkpoint_epochs:
            checkpoints.append(copy.deepcopy(model.state_dict()))
        optimizer.zero_grad()
        pred = model(x_t)
        loss = ((pred - y_t) ** 2).mean()
        loss.backward()
        optimizer.step()

    return model, checkpoints, lr


def _per_example_grad(model: LinearProbe, x_row: torch.Tensor, y_val: torch.Tensor) -> torch.Tensor:
    """Flat gradient vector of the *per-example* squared error (x_row, y_val)
    w.r.t. every model parameter, at the model's current weights.
    """
    model.zero_grad()
    pred = model(x_row.unsqueeze(0))
    loss = (pred.squeeze(0) - y_val) ** 2
    grads = torch.autograd.grad(loss, list(model.parameters()))
    return torch.cat([g.reshape(-1) for g in grads])


def tracin_influence(
    checkpoints: list[dict],
    lr: float,
    train_x: np.ndarray,
    train_y: np.ndarray,
    probe_x: np.ndarray,
    probe_y: np.ndarray,
) -> np.ndarray:
    """TracIn-style influence of every training point on the *mean* probe
    loss, summed over checkpoints (Pruthi et al., 2020):

        value[i] = sum_c  lr_c * grad_L(theta_c, z_i) . mean_j grad_L(theta_c, z_probe_j)

    Positive = this training point's gradient, at the checkpoints it was
    seen, pointed in the direction that reduces probe loss (valuable);
    negative = it pointed the opposite way (harmful/mislabeled-like).

    Args:
        checkpoints: from train_linear_probe_with_checkpoints.
        lr: the learning rate used during training (per-checkpoint weight).
        train_x, train_y: (N, D), (N,) training set to score.
        probe_x, probe_y: (M, D), (M,) probe/eval set.
    Returns:
        (N,) value array.
    """
    dim = train_x.shape[1]
    n_train = train_x.shape[0]
    model = LinearProbe(dim)

    x_tr = torch.tensor(train_x, dtype=torch.float32)
    y_tr = torch.tensor(train_y, dtype=torch.float32)
    x_pr = torch.tensor(probe_x, dtype=torch.float32)
    y_pr = torch.tensor(probe_y, dtype=torch.float32)
    n_probe = x_pr.shape[0]

    values = np.zeros(n_train)
    for state in checkpoints:
        model.load_state_dict(state)

        n_params = sum(p.numel() for p in model.parameters())
        probe_grad_sum = torch.zeros(n_params)
        for j in range(n_probe):
            probe_grad_sum += _per_example_grad(model, x_pr[j], y_pr[j])
        probe_grad_mean = probe_grad_sum / n_probe

        for i in range(n_train):
            g = _per_example_grad(model, x_tr[i], y_tr[i])
            values[i] += lr * float(torch.dot(g, probe_grad_mean))

    return values


# ──────────────────────────────────────────────────────────────────────────
# Active-learning acquisition: uncertainty + diversity
# ──────────────────────────────────────────────────────────────────────────
def _min_dist_to_selected(candidate_embeddings: np.ndarray, selected_embeddings: np.ndarray) -> np.ndarray:
    """(N,) Euclidean distance from each candidate to its nearest selected
    point, or +inf for every candidate if nothing is selected yet."""
    n = candidate_embeddings.shape[0]
    if selected_embeddings.shape[0] == 0:
        return np.full(n, np.inf)
    diffs = candidate_embeddings[:, None, :] - selected_embeddings[None, :, :]
    return np.linalg.norm(diffs, axis=-1).min(axis=1)


def _min_max_normalize(values: np.ndarray) -> np.ndarray:
    """Scale to [0, 1]; a constant array maps to all-zeros (no signal to rank by)."""
    finite = np.where(np.isfinite(values), values, np.nan)
    lo = np.nanmin(finite) if np.any(np.isfinite(finite)) else 0.0
    hi = np.nanmax(finite) if np.any(np.isfinite(finite)) else 1.0
    out = np.where(np.isinf(values), 1.0, values)  # +inf (no selection yet) -> max diversity
    if hi - lo < 1e-12:
        return np.zeros_like(out)
    return np.clip((out - lo) / (hi - lo), 0.0, 1.0)


def active_learning_acquisition(
    uncertainty: np.ndarray,
    candidate_embeddings: np.ndarray,
    selected_embeddings: np.ndarray,
    diversity_weight: float = 0.5,
) -> np.ndarray:
    """Acquisition score combining model uncertainty and embedding-space
    diversity from what has already been selected (BADGE/BatchBALD-style
    "informative *and* different from what we already have").

    score = diversity_weight * normalize(min_dist_to_selected)
          + (1 - diversity_weight) * normalize(uncertainty)

    Args:
        uncertainty: (N,) per-candidate uncertainty (e.g. ensemble
            disagreement / predictive variance). Higher = more uncertain.
        candidate_embeddings: (N, D).
        selected_embeddings: (K, D) already-selected points (K may be 0).
        diversity_weight: in [0, 1]; 0 = pure uncertainty sampling, 1 = pure
            diversity (coreset-style) sampling.
    Returns:
        (N,) acquisition scores, higher = more worth collecting next.
    """
    diversity = _min_dist_to_selected(candidate_embeddings, selected_embeddings)
    return diversity_weight * _min_max_normalize(diversity) + (1 - diversity_weight) * _min_max_normalize(
        uncertainty
    )


def select_next_batch(
    uncertainty: np.ndarray,
    candidate_embeddings: np.ndarray,
    selected_embeddings: np.ndarray,
    batch_size: int,
    diversity_weight: float = 0.5,
) -> list[int]:
    """Greedily pick `batch_size` candidates, recomputing the diversity term
    against the growing selected set after each pick (so the batch doesn't
    collapse onto a single uncertain-but-redundant neighborhood).

    Args:
        uncertainty: (N,) per-candidate uncertainty.
        candidate_embeddings: (N, D).
        selected_embeddings: (K, D) already-selected points (K may be 0).
        batch_size: number of candidates to pick (<= N).
        diversity_weight: passed through to active_learning_acquisition.
    Returns:
        List of `batch_size` indices into candidate_embeddings, in pick order.
    """
    n = candidate_embeddings.shape[0]
    batch_size = min(batch_size, n)
    remaining = list(range(n))
    picked: list[int] = []
    cur_selected = selected_embeddings.copy()

    for _ in range(batch_size):
        remaining_emb = candidate_embeddings[remaining]
        remaining_unc = uncertainty[remaining]
        scores = active_learning_acquisition(remaining_unc, remaining_emb, cur_selected, diversity_weight)
        best_local = int(np.argmax(scores))
        best_global = remaining[best_local]
        picked.append(best_global)
        cur_selected = np.vstack([cur_selected, candidate_embeddings[best_global : best_global + 1]])
        remaining.pop(best_local)

    return picked


# ──────────────────────────────────────────────────────────────────────────
# curate: end-to-end keep/discard decisions with justifications
# ──────────────────────────────────────────────────────────────────────────
def curate(
    dataset: DemoDataset,
    budget: int,
    cosine_threshold: float = 0.99,
    seed: int = 0,
) -> list[CurationDecision]:
    """Turn a DemoDataset into `budget` keep/discard decisions.

    Two-stage policy, mirroring how a real pipeline would compose cheap and
    expensive signals:
      1. De-duplicate: within every near-duplicate group (cosine similarity
         >= cosine_threshold), keep only the lowest-index representative --
         this is "free" (no eval rollouts needed) and removes the cheapest,
         least ambiguous kind of waste.
      2. If the de-duplicated pool is still larger than `budget`, run
         k-center greedy over its embeddings to pick a maximally diverse
         `budget`-sized coreset -- this is the "spend a bit more compute for
         a global coverage guarantee" stage.

    Args:
        dataset: a DemoDataset (only embeddings and episode_ids are used;
            targets/ground-truth labels are not consulted, since a real
            curation policy usually runs before those are available).
        budget: number of episodes to keep. If budget >= dataset size,
            everything is kept (only de-dup removals ever discard here).
        cosine_threshold: near-duplicate detection threshold.
        seed: seed forwarded to k_center_greedy.
    Returns:
        List of CurationDecision, one per episode, in original dataset order.
    """
    n = dataset.embeddings.shape[0]
    groups = find_near_duplicates(dataset.embeddings, cosine_threshold)

    redundant_of: dict[int, int] = {}
    for g in groups:
        rep = g[0]
        for idx in g[1:]:
            redundant_of[idx] = rep

    candidate_pool = [i for i in range(n) if i not in redundant_of]
    decisions: dict[int, CurationDecision] = {}

    for idx, rep in redundant_of.items():
        decisions[idx] = CurationDecision(
            episode_id=dataset.episode_ids[idx],
            keep=False,
            justification=(
                f"near-duplicate of episode {dataset.episode_ids[rep]} "
                f"(cosine similarity >= {cosine_threshold}); keeping one exemplar per cluster."
            ),
        )

    if budget >= len(candidate_pool):
        for idx in candidate_pool:
            decisions[idx] = CurationDecision(
                episode_id=dataset.episode_ids[idx],
                keep=True,
                justification="unique episode within budget after de-duplication.",
            )
        return [decisions[i] for i in range(n)]

    pool_emb = dataset.embeddings[candidate_pool]
    selected_local = k_center_greedy(pool_emb, budget, seed=seed)
    selected_global = {candidate_pool[j] for j in selected_local}

    for idx in candidate_pool:
        if idx in selected_global:
            decisions[idx] = CurationDecision(
                episode_id=dataset.episode_ids[idx],
                keep=True,
                justification="selected by k-center greedy coreset to maximize embedding-space coverage within budget.",
            )
        else:
            selected_list = list(selected_global)
            dists = np.linalg.norm(
                dataset.embeddings[selected_list] - dataset.embeddings[idx], axis=1
            )
            nearest = selected_list[int(np.argmin(dists))]
            decisions[idx] = CurationDecision(
                episode_id=dataset.episode_ids[idx],
                keep=False,
                justification=(
                    "dropped to meet budget; embedding-space neighborhood already covered by "
                    f"kept episode {dataset.episode_ids[nearest]} (k-center greedy)."
                ),
            )

    return [decisions[i] for i in range(n)]
