"""Interview exercise: data valuation and curation toolkit on synthetic
demonstration-episode embeddings.

INTERVIEWER FRAMING
--------------------
"You've got a 50-episode robot demonstration dataset, described here by
per-episode feature embeddings (think: a pooled vision-language embedding
of the episode, or a trajectory-VAE latent, as in DemInf). It has some
near-duplicate teleop sessions in it, and somewhere in there are a few rare
episodes that cover something nothing else in the dataset covers. I want to
see you build the toolkit a data-curation stage would actually run: how
diverse is this dataset, how well does it cover a target distribution, which
episodes are redundant, which are irreplaceable, and given a fixed budget,
which do you keep? This is the same question CUPID/TracIn/k-center answer
for real VLA training data, just at a scale we can unit-test in seconds."

TIME BUDGET: 15-25 minutes. A strong candidate:
  - gets mean_pairwise_distance / vendi_score / coverage right quickly --
    these are "did you understand the formula" checks, not deep design
    decisions,
  - implements near-duplicate detection with union-find (not O(n^2) nested
    Python loops building a Python-level union of sets by hand) and reasons
    about *why* cosine similarity rather than raw distance is the right
    invariant for "near-duplicate" (scale-invariant, matches SemDeDup),
  - writes k-center greedy as an incremental min-distance update, not a
    naive recompute of all pairwise distances every iteration,
  - explains that ridge_fit's leave-one-out loop is doing exactly what
    influence functions approximate in closed form for a *linear* model --
    "if this were a diffusion policy I couldn't refit 50 times, so I'd
    switch to TracIn/EK-FAC" is the sentence you want to hear,
  - gets tracin_influence's per-example-gradient-dot-product right and
    connects it to the Koh & Liang influence formula without prompting,
  - closes curate() with a policy that composes the cheap signal
    (de-dup) before the expensive one (k-center over the survivors), and
    can articulate *why* that ordering is right (never pay for diversity
    search over redundant copies).

Fill in every function/class below with the same signature as solution.py.
Each TODO body currently raises NotImplementedError("TODO") -- replace it.
Do not change any signature, dataclass field, or docstring contract.

Dependencies allowed: python stdlib, numpy, torch. Nothing else.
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

    Hint 1: broadcast ``embeddings[:, None, :] - embeddings[None, :, :]`` to
        get every pairwise difference at once, then ``np.linalg.norm(...,
        axis=-1)`` for the (N, N) distance matrix.
    Hint 2: ``np.triu_indices(n, k=1)`` gives the upper-triangle indices
        (excluding the diagonal) so you average each unordered pair exactly
        once instead of double-counting (and never averaging in the
        always-zero diagonal).
    """
    raise NotImplementedError("TODO")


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

    Hint 1: L2-normalize each row (``np.linalg.norm(..., axis=1,
        keepdims=True)``, floor it away from 0), then ``kernel = x_norm @
        x_norm.T``.
    Hint 2: ``np.linalg.eigvalsh(kernel) / n`` -- use ``eigvalsh`` (not
        ``eigvals``) because the kernel is symmetric, which is faster and
        numerically cleaner and guarantees real eigenvalues.
    Hint 3: clip tiny negative numerical noise to 0, drop (or epsilon-guard)
        zero eigenvalues before ``-sum(lambda * log(lambda))`` since
        ``0 * log(0)`` should be treated as 0, then ``np.exp(entropy)``.
    """
    raise NotImplementedError("TODO")


def diversity_score(embeddings: np.ndarray) -> DiversityScore:
    """Bundle mean_pairwise_distance and vendi_score for one embedding set."""
    raise NotImplementedError("TODO")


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

    Hint 1: for every target point, the quantity you need is its distance to
        its *nearest* dataset point -- broadcast to an (M, N) distance
        matrix and take ``.min(axis=1)``.
    Hint 2: a target point is "covered" iff that minimum distance is
        ``<= radius``; the coverage score is the mean of that boolean array.
    Hint 3: if a target point is literally also a dataset point (distance
        0), it is always covered for any ``radius >= 0`` -- this is exactly
        what the "target subset of dataset -> coverage == 1.0" test checks.
    """
    raise NotImplementedError("TODO")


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

    Hint 1: compute the full (N, N) cosine-similarity matrix the same way as
        vendi_score's kernel (L2-normalize rows, then ``x_norm @ x_norm.T``).
    Hint 2: near-duplicate-ness is a graph connectivity problem, not just a
        pairwise threshold: if A~B and B~C but A is *not* directly above
        threshold with C, A/B/C should still end up in the same group.
        A small union-find (``parent`` array, ``find`` with path
        compression, ``union``) over every pair with ``sim[i, j] >=
        cosine_threshold`` gives you exactly that transitive closure in
        O(n^2 alpha(n)).
    Hint 3: after unioning every qualifying pair, bucket every index by its
        root (``find(i)``) into a dict, then keep only buckets with
        ``len(bucket) >= 2``, each sorted.
    """
    raise NotImplementedError("TODO")


def redundancy_fraction(embeddings: np.ndarray, cosine_threshold: float) -> float:
    """Fraction of episodes that are "extra" copies within a near-duplicate
    group (group size - 1 summed over groups, divided by N). 0 = no
    redundancy, close to 1 = almost everything is a duplicate of something.

    Hint: this is a two-line wrapper around find_near_duplicates -- sum
    ``len(g) - 1`` over every group (each group's *first* member is "the
    original", every other member in the group is "extra"), divide by N.
    """
    raise NotImplementedError("TODO")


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

    Hint 1: maintain a running ``min_dist`` array = for every point, its
        distance to the *nearest currently-selected* point (initialize it
        from the single random start point). Set the start's own entry to
        a sentinel like -1 so it can never be re-selected via argmax.
    Hint 2: each iteration, ``next_idx = argmax(min_dist)`` is the next pick
        (farthest-from-everything-selected-so-far point) -- this is the
        whole "greedy" step, no need to recompute all pairwise distances
        from scratch every round.
    Hint 3: after picking ``next_idx``, update
        ``min_dist = np.minimum(min_dist, distance_to(next_idx))`` (a point
        newly closer to the just-added center should shrink its min-dist),
        then set ``min_dist[next_idx] = -1`` so it isn't picked again.
    """
    raise NotImplementedError("TODO")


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

    Hint: augment X with a column of ones (``np.hstack([x, np.ones((n,
    1))])``) so the bias falls out of the same normal-equations solve, then
    ``np.linalg.solve(X_aug.T @ X_aug + ridge_lambda * I, X_aug.T @ y)`` --
    never ``np.linalg.inv``.
    """
    raise NotImplementedError("TODO")


def ridge_predict(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Apply ridge weights (with bias in w[-1]) to features x -> (N,) predictions.

    Hint: same augmentation as ridge_fit, then ``X_aug @ w``.
    """
    raise NotImplementedError("TODO")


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

    Hint 1: fit once on the full training set, compute ``loss_full`` on the
        probe set -- this is your baseline.
    Hint 2: loop ``i`` over every training point; use a boolean mask
        (flip ``mask[i] = False``, refit, flip it back) rather than
        rebuilding a new array each time -- cheaper and less error-prone.
    Hint 3: ``value[i] = loss_without_i - loss_full``. This is literally
        "closed-form ridge regression, refit n times" -- for a diffusion
        policy or a VLA you cannot afford n retrainings, which is exactly
        why TracIn/influence-function approximations exist (see
        tracin_influence below).
    """
    raise NotImplementedError("TODO")


# ──────────────────────────────────────────────────────────────────────────
# TracIn-style gradient-similarity influence for a small torch linear model
# ──────────────────────────────────────────────────────────────────────────
class LinearProbe(nn.Module):
    """A one-layer linear regressor: state_dim -> 1 scalar prediction."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        raise NotImplementedError("TODO")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, dim) -> (B,) predictions.
        Hint: ``self.linear(x)`` is (B, 1); ``.squeeze(-1)`` drops the
        trailing dim so downstream MSE code doesn't have to broadcast.
        """
        raise NotImplementedError("TODO")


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

    Hint 1: ``torch.manual_seed(seed)`` before constructing the model, for
        determinism.
    Hint 2: pick checkpoint epochs with
        ``np.linspace(0, epochs - 1, n_checkpoints, dtype=int)`` and check
        membership each epoch with a set; ``copy.deepcopy(model.state_dict())``
        *before* the optimizer step is what makes it "the state that
        produced this epoch's gradient", matching the TracIn formula.
    Hint 3: full-batch SGD is just: forward on the *whole* ``train_x``,
        ``loss = ((pred - y) ** 2).mean()``, ``zero_grad()`` ->
        ``backward()`` -> ``step()``, repeated for ``epochs`` iterations.
    """
    raise NotImplementedError("TODO")


def _per_example_grad(model: LinearProbe, x_row: torch.Tensor, y_val: torch.Tensor) -> torch.Tensor:
    """Flat gradient vector of the *per-example* squared error (x_row, y_val)
    w.r.t. every model parameter, at the model's current weights.

    Hint: ``model.zero_grad()``, forward on ``x_row.unsqueeze(0)``, squared
    error (not mean -- there's only one example), then
    ``torch.autograd.grad(loss, list(model.parameters()))`` gives you a
    tuple of per-parameter gradient tensors; ``torch.cat([g.reshape(-1) for
    g in grads])`` flattens them into one vector so two examples' gradients
    are directly comparable with a dot product.
    """
    raise NotImplementedError("TODO")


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

    Hint 1: for each checkpoint state_dict, ``model.load_state_dict(state)``
        to move the model to that point in training history.
    Hint 2: compute the *mean* probe gradient once per checkpoint (sum
        ``_per_example_grad`` over every probe point, divide by M) -- this
        is TracIn evaluated against the average probe loss rather than one
        specific test point, aggregating the same way CUPID aggregates
        per-rollout influence.
    Hint 3: for each training point, ``lr * dot(grad(train_point),
        mean_probe_grad)``, accumulated (``+=``) across checkpoints into a
        running ``values`` array.
    """
    raise NotImplementedError("TODO")


# ──────────────────────────────────────────────────────────────────────────
# Active-learning acquisition: uncertainty + diversity
# ──────────────────────────────────────────────────────────────────────────
def _min_dist_to_selected(candidate_embeddings: np.ndarray, selected_embeddings: np.ndarray) -> np.ndarray:
    """(N,) Euclidean distance from each candidate to its nearest selected
    point, or +inf for every candidate if nothing is selected yet.

    Hint: guard the ``selected_embeddings.shape[0] == 0`` case explicitly
    (return ``np.full(n, np.inf)``) before doing the broadcasted distance
    computation, which would otherwise operate over an empty axis.
    """
    raise NotImplementedError("TODO")


def _min_max_normalize(values: np.ndarray) -> np.ndarray:
    """Scale to [0, 1]; a constant array maps to all-zeros (no signal to rank by).

    Hint: treat +inf entries (from _min_dist_to_selected with nothing
    selected yet) as "maximally novel" -- map them to 1.0 rather than
    letting them blow up min/max over the finite entries.
    """
    raise NotImplementedError("TODO")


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

    Hint: this is a two-line composition of ``_min_dist_to_selected`` and
    ``_min_max_normalize`` on both terms -- normalizing *both* terms before
    combining is what makes diversity_weight actually mean what it says
    (otherwise whichever raw signal has bigger units would dominate
    regardless of the weight).
    """
    raise NotImplementedError("TODO")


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

    Hint 1: keep a python list ``remaining`` of not-yet-picked *original*
        indices, and a growing ``cur_selected`` embedding array (start it as
        a copy of ``selected_embeddings``).
    Hint 2: each round, score only ``candidate_embeddings[remaining]``
        against ``cur_selected``, pick the local argmax, map it back to a
        global index via ``remaining[best_local]``, then append that
        embedding row onto ``cur_selected`` (``np.vstack``) and remove it
        from ``remaining`` (``list.pop``) before the next round -- this is
        exactly what makes it *not* equivalent to a single top-k sort.
    """
    raise NotImplementedError("TODO")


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

    Hint 1: run find_near_duplicates once; within each group, keep index
        ``g[0]`` and mark every other index in the group as discarded with a
        justification naming its representative.
    Hint 2: the surviving "candidate pool" is every index *not* marked
        redundant. If ``budget >= len(candidate_pool)``, every survivor is
        kept -- return early with that.
    Hint 3: otherwise call ``k_center_greedy`` on the candidate pool's
        embeddings (careful: k_center_greedy returns indices *local* to the
        array you pass it -- map them back through ``candidate_pool[j]`` to
        get original dataset indices) to pick exactly ``budget`` to keep;
        every other candidate-pool member is discarded with a justification
        naming its nearest *kept* neighbor.
    """
    raise NotImplementedError("TODO")
