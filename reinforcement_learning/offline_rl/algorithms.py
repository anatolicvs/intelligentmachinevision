"""Q-iteration, fitted Q-iteration (FQI) and conservative Q-iteration (CQL) of the NeurIPS 2020 Offline RL Colab.

Notebook cells: 5 (networks), 6 (utilities), 8 (tabular Q-iteration), 9 (FQI), 10 (CQL), 15 (dataset weights),
16 (finite dataset), 20 (overestimation metrics). The update rules are the notebook's, line for line.

Ours (not in the notebook): explicit seeds; `weights=None` works in the CQL weighting mode; the CQL variant is a
parameter (the notebook switches it by editing a comment); `policy_return` evaluates a policy exactly with
V = (I - gamma P_pi)^-1 r_pi, so each run reports the true return, not only Q-value errors.
"""

from __future__ import annotations

import numpy as np
import torch

from .gridworld import GridEnv

DISCOUNT = 0.95  # notebook cells 14, 19, 23, 28, 32


# --- cell 5: networks ------------------------------------------------------------------------------------------------


def stack_observations(env: GridEnv) -> np.ndarray:
    return np.stack([env.observation(s) for s in range(env.num_states)])


class FCNetwork(torch.nn.Module):
    """MLP from the observation of a state to |A| Q-values. Input: integer states."""

    def __init__(self, env: GridEnv, layers=(20, 20)):
        super().__init__()
        self.all_observations = torch.tensor(stack_observations(env), dtype=torch.float32)
        mods, dim = [], env.dim_obs
        for size in layers:
            mods += [torch.nn.Linear(dim, size), torch.nn.ReLU()]
            dim = size
        mods.append(torch.nn.Linear(dim, env.num_actions))
        self.network = torch.nn.Sequential(*mods)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.network(torch.index_select(self.all_observations, 0, states))


class TabularNetwork(torch.nn.Module):
    """One free parameter per (state, action): no generalization between states."""

    def __init__(self, env: GridEnv):
        super().__init__()
        self.num_states = env.num_states
        self.network = torch.nn.Linear(self.num_states, env.num_actions)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.network(torch.nn.functional.one_hot(states, self.num_states).float())


# --- cell 6: utilities -----------------------------------------------------------------------------------------------


def compute_policy_deterministic(q_values: np.ndarray, eps_greedy: float = 0.0) -> np.ndarray:
    """|S| x |A| matrix: greedy action gets 1 - eps, every action gets eps / |A| more."""
    policy = np.zeros_like(q_values)
    policy[np.arange(policy.shape[0]), np.argmax(q_values, axis=1)] = 1.0 - eps_greedy
    return policy + eps_greedy / policy.shape[1]


def compute_visitation(env: GridEnv, policy: np.ndarray, discount: float = 1.0, T: int = 50) -> np.ndarray:
    """(Discounted) state-action visitation of `policy` over T steps of forward propagation. Sums to 1."""
    state_visitation = np.zeros((env.num_states, 1))
    for state, prob in env.initial_state_distribution().items():
        state_visitation[state] = prob
    t_matrix = env.transition_matrix()
    total = np.zeros((env.num_states, env.num_actions))
    norm = 0.0
    for i in range(T):
        sa_visit = state_visitation * policy
        total += (discount**i) * sa_visit
        norm += discount**i
        state_visitation = np.einsum("ij,ijk->k", sa_visit, t_matrix)[:, None]
    return total / norm


def get_tensors(dataset, indices):
    """Batch of (s, a, ns, r) arrays from a list of (s, a, r, ns) tuples. Note the order change (as in cell 6)."""
    s = np.array([dataset[i][0] for i in indices])
    a = np.array([dataset[i][1] for i in indices])
    r = np.array([dataset[i][2] for i in indices])
    ns = np.array([dataset[i][3] for i in indices])
    return s, a, ns, r


# --- cell 8: tabular Q-iteration -------------------------------------------------------------------------------------


def q_backup_sparse(env: GridEnv, q_values: np.ndarray, discount: float = DISCOUNT) -> np.ndarray:
    """Exact Bellman optimality backup: Q(s,a) = sum_s' P(s'|s,a) [r + gamma max_a' Q(s',a')]."""
    new_q = np.zeros_like(q_values)
    value = np.max(q_values, axis=1)
    for s in range(env.num_states):
        for a in range(env.num_actions):
            new_q[s, a] = sum(p * (env.reward(s, a, ns) + discount * value[ns]) for ns, p in env.transitions(s, a).items())
    return new_q


def q_backup_sparse_sampled(env: GridEnv, q_values: np.ndarray, s, a, ns, r, discount: float = DISCOUNT) -> np.ndarray:
    """Sampled backup: one next state per data point, target = r + gamma max_a' Q(s', a')."""
    return r + discount * np.max(q_values[ns, :], axis=-1)


def q_iteration(env: GridEnv, num_itrs: int = 100, discount: float = DISCOUNT) -> np.ndarray:
    q_values = np.zeros((env.num_states, env.num_actions))
    for _ in range(num_itrs):
        q_values = q_backup_sparse(env, q_values, discount=discount)
    return q_values


# --- cell 9: fitted Q-iteration --------------------------------------------------------------------------------------


def project_qvalues(q_values, network, optimizer, num_steps=50, weights=None):
    """Regress the network onto the target Q-table, weighted by the data distribution `weights` (S x A)."""
    target = torch.tensor(q_values, dtype=torch.float32)
    for _ in range(num_steps):
        pred = network(torch.arange(q_values.shape[0]))
        err = (pred - target) ** 2
        loss = torch.mean(err) if weights is None else torch.mean(weights * err)
        network.zero_grad()
        loss.backward()
        optimizer.step()
    return pred.detach().numpy()


def project_qvalues_sampled(env, s, a, target_values, network, optimizer):
    """One gradient step on a minibatch of (s, a) with sampled targets."""
    target = torch.tensor(target_values, dtype=torch.float32)
    s_t = torch.tensor(s, dtype=torch.int64)
    a_t = torch.tensor(a, dtype=torch.int64)
    pred = network(s_t).gather(1, a_t.reshape(-1, 1)).squeeze(1)
    loss = torch.mean((pred - target) ** 2)
    network.zero_grad()
    loss.backward()
    optimizer.step()
    return network(torch.arange(env.num_states)).detach().numpy()


def _minibatch(training_dataset, rng, size=128):
    return rng.choice(len(training_dataset), size=size)


def fitted_q_iteration(env, network, num_itrs=100, project_steps=50, weights=None, sampled=False,
                       training_dataset=None, discount=DISCOUNT, rng=None, history=None):
    """FQI. Weighting mode: exact backup, loss weighted by `weights`. Sampled mode: minibatches of the dataset."""
    rng = rng if rng is not None else np.random.default_rng()
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    w_t = None if weights is None else torch.tensor(weights, dtype=torch.float32)
    q_values = np.zeros((env.num_states, env.num_actions))
    for _ in range(num_itrs):
        if sampled:
            for _ in range(project_steps):
                s, a, ns, r = get_tensors(training_dataset, _minibatch(training_dataset, rng))
                target = q_backup_sparse_sampled(env, q_values, s, a, ns, r, discount=discount)
                inter = project_qvalues_sampled(env, s, a, target, network, optimizer)
            q_values = inter
        else:
            target = q_backup_sparse(env, q_values, discount=discount)
            q_values = project_qvalues(target, network, optimizer, num_steps=project_steps, weights=w_t)
        if history is not None:
            history.append(q_values.copy())
    return q_values


# --- cell 10: conservative Q-learning --------------------------------------------------------------------------------


def project_qvalues_cql(q_values, network, optimizer, num_steps=50, cql_alpha=0.1, weights=None, variant="v1"):
    """Weighted regression plus alpha * CQL term.

    v1 (notebook default): push down logsumexp_a Q(s, a) at data states: alpha * mean(w(s,a) * lse(s)).
    v2: also push up Q at data actions: alpha * (sum_s d(s) lse(s) - sum_{s,a} d(s,a) Q(s,a)) with d = w / sum(w).
    """
    target = torch.tensor(q_values, dtype=torch.float32)
    if weights is None:
        weights = torch.full_like(target, 1.0 / target.numel())
    for _ in range(num_steps):
        pred = network(torch.arange(q_values.shape[0]))
        loss = torch.mean(weights * (pred - target) ** 2)
        lse = torch.logsumexp(pred, dim=-1, keepdim=True)
        if variant == "v1":
            cql = torch.mean(weights * lse)
        elif variant == "v2":
            d = weights / weights.sum()
            cql = torch.sum(d.sum(dim=1, keepdim=True) * lse) - torch.sum(d * pred)
        else:
            raise ValueError("variant must be 'v1' or 'v2'")
        loss = loss + cql_alpha * cql
        network.zero_grad()
        loss.backward()
        optimizer.step()
    return pred.detach().numpy()


def project_qvalues_cql_sampled(env, s, a, target_values, network, optimizer, cql_alpha=0.1):
    """Minibatch CQL step (notebook cell 10): MSE + alpha * mean(logsumexp_a Q(s,.) - Q(s, a_data))."""
    target = torch.tensor(target_values, dtype=torch.float32)
    s_t = torch.tensor(s, dtype=torch.int64)
    a_t = torch.tensor(a, dtype=torch.int64)
    q_all = network(s_t)
    lse = torch.logsumexp(q_all, dim=-1)
    pred = q_all.gather(1, a_t.reshape(-1, 1)).squeeze(1)
    loss = torch.mean((pred - target) ** 2) + cql_alpha * torch.mean(lse - pred)
    network.zero_grad()
    loss.backward()
    optimizer.step()
    return network(torch.arange(env.num_states)).detach().numpy()


def conservative_q_iteration(env, network, num_itrs=100, project_steps=50, cql_alpha=0.1, weights=None,
                             sampled=False, training_dataset=None, discount=DISCOUNT, variant="v1", rng=None,
                             history=None):
    rng = rng if rng is not None else np.random.default_rng()
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    w_t = None if weights is None else torch.tensor(weights, dtype=torch.float32)
    q_values = np.zeros((env.num_states, env.num_actions))
    for _ in range(num_itrs):
        if sampled:
            for _ in range(project_steps):
                s, a, ns, r = get_tensors(training_dataset, _minibatch(training_dataset, rng))
                target = q_backup_sparse_sampled(env, q_values, s, a, ns, r, discount=discount)
                inter = project_qvalues_cql_sampled(env, s, a, target, network, optimizer, cql_alpha=cql_alpha)
            q_values = inter
        else:
            target = q_backup_sparse(env, q_values, discount=discount)
            q_values = project_qvalues_cql(target, network, optimizer, num_steps=project_steps, cql_alpha=cql_alpha,
                                           weights=w_t, variant=variant)
        if history is not None:
            history.append(q_values.copy())
    return q_values


# --- cells 15 and 16: data distributions and finite datasets ---------------------------------------------------------

COMPOSITIONS = ("optimal", "random", "random+optimal", "mixed", "uniform")


def dataset_weights(env: GridEnv, optimal_q: np.ndarray, composition: str, rng: np.random.Generator) -> np.ndarray:
    """Distribution over (s, a) that the offline data comes from. 'uniform' is ours (the hint of cell 18)."""
    sa_opt = compute_visitation(env, compute_policy_deterministic(optimal_q, eps_greedy=0.1))
    if composition == "optimal":
        w = sa_opt
    elif composition == "random":
        w = rng.uniform(size=(env.num_states, env.num_actions))
    elif composition == "random+optimal":
        rand = rng.uniform(size=(env.num_states, env.num_actions))
        w = rand / rand.sum() + sa_opt / sa_opt.sum()
    elif composition == "mixed":
        w = np.zeros_like(sa_opt)
        for _ in range(4):
            q_rand = rng.uniform(0.0, 10.0, size=(env.num_states, env.num_actions))
            w = w + compute_visitation(env, compute_policy_deterministic(q_rand, eps_greedy=0.1))
    elif composition == "uniform":
        w = np.ones((env.num_states, env.num_actions))
    else:
        raise ValueError(f"unknown composition {composition}")
    return w / np.sum(w)


def sample_dataset(env: GridEnv, weights: np.ndarray, size: int, rng: np.random.Generator):
    """`size` transitions (s, a, r, s') with (s, a) ~ weights and s' ~ P(.|s, a). Returns (dataset, counts)."""
    flat = weights.reshape(-1) / weights.sum()
    picks = rng.choice(env.num_states * env.num_actions, size=size, replace=True, p=flat)
    t = env.transition_matrix()
    data, counts = [], np.zeros_like(weights)
    for v in picks:
        s, a = int(v // env.num_actions), int(v % env.num_actions)
        ns = int(rng.choice(env.num_states, p=t[s, a]))
        data.append((s, a, env.reward(s, a, ns), ns))
        counts[s, a] += 1.0
    return data, counts


# --- cell 20 metrics, plus exact policy evaluation (ours) ------------------------------------------------------------


def policy_return(env: GridEnv, policy: np.ndarray, discount: float = DISCOUNT) -> float:
    """Expected discounted return from the start distribution: V = (I - gamma P_pi)^-1 r_pi (ours)."""
    t = env.transition_matrix()
    p_pi = np.einsum("sa,san->sn", policy, t)
    r = np.array([[sum(p * env.reward(s, a, ns) for ns, p in env.transitions(s, a).items())
                   for a in range(env.num_actions)] for s in range(env.num_states)])
    r_pi = np.sum(policy * r, axis=1)
    v = np.linalg.solve(np.eye(env.num_states) - discount * p_pi, r_pi)
    return float(sum(p * v[s] for s, p in env.initial_state_distribution().items()))


def overestimation_metrics(env: GridEnv, q_values: np.ndarray, optimal_q: np.ndarray, weights: np.ndarray,
                           discount: float = DISCOUNT) -> dict:
    """The four numbers of notebook cell 20, and the true return of the greedy policy (ours)."""
    err = q_values - optimal_q
    d_pi = compute_visitation(env, compute_policy_deterministic(q_values, eps_greedy=0.1))
    d_pi = d_pi / d_pi.sum()
    greedy = compute_policy_deterministic(q_values, eps_greedy=0.0)
    opt_ret = policy_return(env, compute_policy_deterministic(optimal_q), discount)
    return {
        "total_abs_error": float(np.sum(np.abs(err))),
        "overestimation_train_dist": float(np.sum(err * weights)),
        "overestimation_learned_policy": float(np.sum(err * d_pi)),
        "mean_overestimation": float(np.mean(err)),
        "greedy_return": policy_return(env, greedy, discount),
        "optimal_return": opt_ret,
        "normalized_return": policy_return(env, greedy, discount) / opt_ret if opt_ret > 0 else float("nan"),
    }
