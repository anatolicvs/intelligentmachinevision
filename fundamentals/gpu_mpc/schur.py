"""Stages 2 and 5: the Schur complement in the multipliers, and the way back to the step.

The KKT system has two unknowns, the step dz and the multipliers lambda. G is block diagonal,
so G^-1 is cheap. Solve the first block row for dz and put it into the second block row:

    (C G^-1 C') lambda = C G^-1 g - c            the Schur system, one unknown: lambda
    dz = -G^-1 (g - C' lambda)                   the way back

M = C G^-1 C' is symmetric, positive definite and block tridiagonal (paper, equations 5 to 7):

    diagonal block 0      Q_0^-1
    diagonal block k+1    theta_k = A_k Q_k^-1 A_k' + B_k R_k^-1 B_k' + Q_{k+1}^-1
    block (k+1, k)        phi_k   = -A_k Q_k^-1

Sign: the paper writes S = -C G^-1 C' and gamma = c - C G^-1 g. This file keeps the positive
matrix M = -S and the right side b = -gamma. Both forms have the same solution lambda.
Code of the paper: include/pcg/linsys_setup.cuh (S, gamma), include/common/dz.cuh (the way back).
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass
class BlockTridiagonal:
    """A symmetric block tridiagonal matrix with K block rows of size n.

    Only the diagonal blocks and the blocks below the diagonal are stored.
    The block above the diagonal is the transpose of the block below it.
    """

    diagonal: np.ndarray  # (K, n, n)
    lower: np.ndarray  # (K-1, n, n): block (k+1, k)

    @property
    def blocks(self):
        return self.diagonal.shape[0]

    @property
    def n(self):
        return self.diagonal.shape[1]

    @cached_property
    def strips(self):
        """(K, n, 3n): for each block row the three blocks [left | middle | right].

        The first row has no left block and the last row has no right block: zeros stand there.
        This is the storage of the paper. One block row then needs only its own strip.
        """
        K, n = self.blocks, self.n
        out = np.zeros((K, n, 3 * n), dtype=self.diagonal.dtype)
        out[1:, :, :n] = self.lower
        out[:, :, n:2 * n] = self.diagonal
        out[:-1, :, 2 * n:] = self.lower.transpose(0, 2, 1)
        return out

    def matvec(self, v):
        """Matrix times vector. v has the shape (K, n) or (K*n,).

        Each block row reads its own block of v and the two neighbor blocks. No block row
        needs a result of another block row, so all K rows can run at the same time.
        """
        flat = v.ndim == 1
        v = v.reshape(self.blocks, self.n)
        halo = np.zeros((self.blocks, 3 * self.n), dtype=v.dtype)
        halo[1:, :self.n] = v[:-1]
        halo[:, self.n:2 * self.n] = v
        halo[:-1, 2 * self.n:] = v[1:]
        out = np.einsum("kij,kj->ki", self.strips, halo)
        return out.reshape(-1) if flat else out

    def dense(self):
        """The full (K n, K n) matrix. For tests and for pictures only."""
        K, n = self.blocks, self.n
        out = np.zeros((K * n, K * n), dtype=self.diagonal.dtype)
        for k in range(K):
            out[k * n:(k + 1) * n, k * n:(k + 1) * n] = self.diagonal[k]
            if k < K - 1:
                out[(k + 1) * n:(k + 2) * n, k * n:(k + 1) * n] = self.lower[k]
                out[k * n:(k + 1) * n, (k + 1) * n:(k + 2) * n] = self.lower[k].T
        return out

    def astype(self, dtype):
        return BlockTridiagonal(self.diagonal.astype(dtype), self.lower.astype(dtype))


@dataclass
class SchurSystem:
    """M lambda = b, plus the inverse cost blocks that the way back needs."""

    matrix: BlockTridiagonal
    rhs: np.ndarray  # (N+1, n)
    Qinv: np.ndarray  # (N+1, n, n)
    Rinv: np.ndarray  # (N, m, m)


def inverse_costs(problem, rho=0.0):
    """Q_k^-1 and R_k^-1. rho adds rho * I to each block first (the regularization of the paper code)."""
    n, m = problem.n, problem.m
    return np.linalg.inv(problem.Q + rho * np.eye(n)), np.linalg.inv(problem.R + rho * np.eye(m))


def schur_system(problem, rho=0.0, inverses=None):
    """Builds M and b block by block. Block row k+1 needs only the numbers of the knots k and k+1.

    inverses  (Qinv, Rinv) when the caller has them already. Then Q, R and rho are not used.
    """
    p = problem
    Qinv, Rinv = inverses if inverses is not None else inverse_costs(p, rho)
    phi = -p.A @ Qinv[:-1]  # (N, n, n)
    BRinv = p.B @ Rinv
    theta = -phi @ p.A.transpose(0, 2, 1) + BRinv @ p.B.transpose(0, 2, 1) + Qinv[1:]
    theta = 0.5 * (theta + theta.transpose(0, 2, 1))  # remove the rounding asymmetry, as the paper code does
    diagonal = np.concatenate((Qinv[:1], theta))
    zeta = (np.einsum("kij,kj->ki", phi, p.q[:-1]) - np.einsum("kij,kj->ki", BRinv, p.r)
            + np.einsum("kij,kj->ki", Qinv[1:], p.q[1:]))
    rhs = np.concatenate((Qinv[:1] @ p.q[0][:, None], zeta[:, :, None]))[:, :, 0] - p.c
    return SchurSystem(BlockTridiagonal(diagonal, phi), rhs, Qinv, Rinv)


def schur_dense(problem, rho=0.0):
    """M and b from the dense definition C G^-1 C' and C G^-1 g - c. The reference for the tests."""
    from .lq import kkt_matrices

    G, C, g, c = kkt_matrices(problem)
    G = G + rho * np.eye(G.shape[0])
    Ginv = np.linalg.inv(G)
    return C @ Ginv @ C.T, C @ Ginv @ g - c


def recover_step(problem, system, lam):
    """dz = -G^-1 (g - C' lambda), knot by knot. Each knot needs lambda_k and lambda_{k+1} only."""
    from .lq import pack

    p = problem
    lam = lam.reshape(p.steps + 1, p.n)
    carried = np.einsum("kji,kj->ki", p.A, lam[1:])  # A_k' lambda_{k+1}
    grad_x = p.q - lam
    grad_x[:-1] += carried
    grad_u = p.r + np.einsum("kji,kj->ki", p.B, lam[1:])
    dx = -np.einsum("kij,kj->ki", system.Qinv, grad_x)
    du = -np.einsum("kij,kj->ki", system.Rinv, grad_u)
    return pack(p, dx, du)
