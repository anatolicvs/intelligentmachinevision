"""Stage 1: the horizon problem as one linear system.

One step of a direct method asks a small question. The planner has a guess for the states and
the inputs of the horizon. Which change of the guess, dz, lowers the cost and keeps the model true?

    minimize    sum_k ( 1/2 dx_k' Q_k dx_k + q_k' dx_k )  +  sum_k ( 1/2 du_k' R_k du_k + r_k' du_k )
    subject to  dx_0 = -c_0
                dx_{k+1} = A_k dx_k + B_k du_k - c_{k+1}        for k = 0 ... N-1

c is the defect of the guess: c_0 = x_0 - x_measured and c_{k+1} = x_{k+1} - f(x_k, u_k).
The conditions for the best dz are one linear system, the KKT system (paper, equation 4):

    [ G  C' ] [ -dz    ]   [ g ]
    [ C  0  ] [ lambda ] = [ c ]

G holds the blocks Q_0, R_0, Q_1, R_1, ..., Q_N. C holds one block row for each constraint.
lambda holds one multiplier vector for each constraint.
Source: paper section III-A. Code of the paper: include/common/kkt.cuh builds G, C, g and c.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class LqProblem:
    """The numbers of one linear-quadratic horizon problem with N steps.

    n is the size of one state, m is the size of one input.
    """

    Q: np.ndarray  # (N+1, n, n) state cost of each knot, symmetric and positive definite
    R: np.ndarray  # (N, m, m) input cost of each step, symmetric and positive definite
    q: np.ndarray  # (N+1, n) gradient of the state cost at the guess
    r: np.ndarray  # (N, m) gradient of the input cost at the guess
    A: np.ndarray  # (N, n, n) how the next state changes with the state
    B: np.ndarray  # (N, n, m) how the next state changes with the input
    c: np.ndarray  # (N+1, n) defect of the guess: start state, then one for each step

    @property
    def steps(self):
        return self.A.shape[0]

    @property
    def n(self):
        return self.A.shape[1]

    @property
    def m(self):
        return self.B.shape[2]

    @property
    def primal_size(self):
        """Number of entries of dz: N+1 states and N inputs."""
        return (self.steps + 1) * self.n + self.steps * self.m

    @property
    def dual_size(self):
        """Number of entries of lambda: one state-size vector for each knot."""
        return (self.steps + 1) * self.n

    def offsets(self, k):
        """Start index of dx_k inside dz. du_k starts n entries later."""
        return k * (self.n + self.m)


def kkt_matrices(problem):
    """Dense G, C, g and c in the order of the paper: z = (x_0, u_0, x_1, u_1, ..., x_N)."""
    p, n, m, N = problem, problem.n, problem.m, problem.steps
    G = np.zeros((p.primal_size, p.primal_size))
    C = np.zeros((p.dual_size, p.primal_size))
    g = np.zeros(p.primal_size)
    for k in range(N + 1):
        i = p.offsets(k)
        G[i:i + n, i:i + n] = p.Q[k]
        g[i:i + n] = p.q[k]
        C[k * n:(k + 1) * n, i:i + n] = np.eye(n)
        if k < N:
            G[i + n:i + n + m, i + n:i + n + m] = p.R[k]
            g[i + n:i + n + m] = p.r[k]
            C[(k + 1) * n:(k + 2) * n, i:i + n] = -p.A[k]
            C[(k + 1) * n:(k + 2) * n, i + n:i + n + m] = -p.B[k]
    return G, C, g, p.c.reshape(-1).copy()


def kkt_dense(problem):
    """The full KKT matrix and its right side."""
    G, C, g, c = kkt_matrices(problem)
    size = G.shape[0] + C.shape[0]
    K = np.zeros((size, size))
    K[:G.shape[0], :G.shape[0]] = G
    K[:G.shape[0], G.shape[0]:] = C.T
    K[G.shape[0]:, :G.shape[0]] = C
    return K, np.concatenate((g, c))


def solve_kkt_dense(problem):
    """Direct solve of the KKT system. Returns (dz, lambda). The slow and sure reference."""
    K, rhs = kkt_dense(problem)
    solution = np.linalg.solve(K, rhs)
    return -solution[:problem.primal_size], solution[problem.primal_size:]


def unpack(problem, dz):
    """Splits dz into dx (N+1, n) and du (N, m)."""
    p, n, m, N = problem, problem.n, problem.m, problem.steps
    dx = np.stack([dz[p.offsets(k):p.offsets(k) + n] for k in range(N + 1)])
    du = np.stack([dz[p.offsets(k) + n:p.offsets(k) + n + m] for k in range(N)])
    return dx, du


def pack(problem, dx, du):
    """The opposite of `unpack`."""
    parts = []
    for k in range(problem.steps):
        parts += [dx[k], du[k]]
    return np.concatenate(parts + [dx[-1]])


def cost_change(problem, dz):
    """Value of the quadratic model: 1/2 dz' G dz + g' dz."""
    dx, du = unpack(problem, dz)
    value = 0.5 * np.einsum("ki,kij,kj->", dx, problem.Q, dx) + np.einsum("ki,ki->", problem.q, dx)
    return float(value + 0.5 * np.einsum("ki,kij,kj->", du, problem.R, du) + np.einsum("ki,ki->", problem.r, du))


def constraint_error(problem, dz):
    """Largest entry of C dz + c. Zero for a step that keeps the linear model true."""
    dx, du = unpack(problem, dz)
    first = dx[0] + problem.c[0]
    rest = dx[1:] - np.einsum("kij,kj->ki", problem.A, dx[:-1]) - np.einsum("kij,kj->ki", problem.B, du) + problem.c[1:]
    return float(max(np.abs(first).max(), np.abs(rest).max()))


def random_problem(steps, n, m, seed=0, defect=1.0):
    """A random problem with positive definite costs, for tests and for the first stages."""
    rng = np.random.default_rng(seed)

    def spd(count, size):
        factor = rng.normal(size=(count, size, size))
        return factor @ factor.transpose(0, 2, 1) / size + np.eye(size)

    return LqProblem(
        Q=spd(steps + 1, n), R=spd(steps, m),
        q=rng.normal(size=(steps + 1, n)), r=rng.normal(size=(steps, m)),
        A=np.eye(n) + 0.3 * rng.normal(size=(steps, n, n)), B=rng.normal(size=(steps, n, m)),
        c=defect * rng.normal(size=(steps + 1, n)),
    )
