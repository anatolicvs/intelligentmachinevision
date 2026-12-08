"""Stages 3 and 4: conjugate gradient and its preconditioners.

Conjugate gradient (CG) solves M x = b for a symmetric positive definite M. It never needs the
entries of M. It needs only the product M times a vector, and two sums over all entries.
A preconditioner P is a cheap matrix near M^-1. CG then works on a system with a better shape.

    block Jacobi       P = D^-1                         D: the diagonal blocks of M
    symmetric stair    P = D^-1 - D^-1 O D^-1           O: the blocks of M off the diagonal

Both are block tridiagonal or simpler, so P times a vector has the same parallel form as M times
a vector. The paper uses the symmetric stair preconditioner (section IV-A, equation 8).
Source of the loop: paper, algorithm 1. Code of the paper: third_party/MPCGPU/GBD-PCG/include/pcg.cuh.
"""

from dataclasses import dataclass, field

import numpy as np

from .schur import BlockTridiagonal


@dataclass
class PcgResult:
    x: np.ndarray  # the solution, same shape as the right side
    iterations: int  # number of products with M inside the loop
    converged: bool  # False: the loop reached max_iter
    eta: list = field(default_factory=list)  # r' P r before the loop and after each iteration
    residual: list = field(default_factory=list)  # |b - M x| / |b| after each iteration, when tracked


def identity_preconditioner(matrix):
    """No preconditioner: plain CG."""
    return None


def block_jacobi(matrix):
    """P = D^-1: each diagonal block inverted by itself."""
    inverse = np.linalg.inv(matrix.diagonal)
    return BlockTridiagonal(inverse, np.zeros_like(matrix.lower))


def symmetric_stair(matrix):
    """P = D^-1 - D^-1 O D^-1 (paper, equation 8; Bu and Plancher, arXiv 2309.06427).

    Block (k+1, k) of P is -D_{k+1}^-1 M_{k+1,k} D_k^-1. Each block needs the inverse diagonal
    blocks of two neighbors only. So the GPU code needs one exchange between the block rows.
    """
    inverse = np.linalg.inv(matrix.diagonal)
    lower = -inverse[1:] @ matrix.lower @ inverse[:-1]
    return BlockTridiagonal(inverse, lower)


PRECONDITIONERS = {"none": identity_preconditioner, "jacobi": block_jacobi, "stair": symmetric_stair}


def pcg(matrix, rhs, preconditioner=None, x0=None, abs_tol=0.0, rel_tol=1e-8, max_iter=1000,
        stop="eta", track_residual=False, callback=None):
    """Preconditioned conjugate gradient for M x = b.

    matrix          an object with `matvec`, for example a `BlockTridiagonal`
    preconditioner  an object with `matvec`, or None
    x0              start value. A good start value saves iterations (warm start).
    stop            "eta": stop when eta = r' P r < abs_tol + rel_tol * eta_0. The rule of the paper code.
                    "residual": stop when |b - M x| < abs_tol + rel_tol * |b|. The rule of most textbooks.
    callback        a function of the present x. The loop calls it after each iteration.
    """
    shape = rhs.shape
    b = rhs.reshape(-1)
    x = np.zeros_like(b) if x0 is None else x0.reshape(-1).astype(b.dtype).copy()
    apply = (lambda v: v) if preconditioner is None else preconditioner.matvec

    r = b - matrix.matvec(x)
    r_tilde = apply(r)
    p = r_tilde.copy()
    eta = float(r @ r_tilde)
    b_norm = float(np.linalg.norm(b))
    result = PcgResult(x, 0, True, [eta])
    limit = abs_tol + rel_tol * (abs(eta) if stop == "eta" else b_norm)

    def done(eta_now, r_now):
        if stop == "eta":
            return abs(eta_now) < limit
        return float(np.linalg.norm(r_now)) < limit

    if eta == 0.0 or done(eta, r):  # the start value is already the solution
        result.x = x.reshape(shape)
        return result

    for iteration in range(1, max_iter + 1):
        upsilon = matrix.matvec(p)  # product 1: all block rows at the same time
        alpha = eta / float(p @ upsilon)  # sum 1 over all blocks
        x += alpha * p
        r -= alpha * upsilon
        r_tilde = apply(r)  # product 2
        eta_new = float(r @ r_tilde)  # sum 2
        result.iterations = iteration
        result.eta.append(eta_new)
        if track_residual:
            result.residual.append(float(np.linalg.norm(b - matrix.matvec(x)) / max(b_norm, 1e-300)))
        if callback is not None:
            callback(x)
        if eta_new == 0.0 or done(eta_new, r):
            break
        p = r_tilde + (eta_new / eta) * p
        eta = eta_new
    else:
        result.converged = False
    result.x = x.reshape(shape)
    return result


def preconditioned_spectrum(matrix, preconditioner=None):
    """Eigenvalues of P M, sorted. CG is fast when they lie close together. Dense: small systems only."""
    M = matrix.dense()
    if preconditioner is None:
        return np.sort(np.linalg.eigvalsh(M))
    P = preconditioner.dense()
    # P M has the same eigenvalues as the symmetric matrix M^1/2 P M^1/2.
    w, V = np.linalg.eigh(M)
    root = (V * np.sqrt(w)) @ V.T
    return np.sort(np.linalg.eigvalsh(root @ P @ root))


def jacobi_coupling(matrix):
    """Eigenvalues of D^-1/2 O D^-1/2: how strongly the neighbor blocks couple. All lie between -1 and 1."""
    M = matrix.dense()
    w, V = np.linalg.eigh(BlockTridiagonal(matrix.diagonal, np.zeros_like(matrix.lower)).dense())
    inv_root = (V / np.sqrt(w)) @ V.T
    return np.sort(np.linalg.eigvalsh(inv_root @ M @ inv_root - np.eye(M.shape[0])))
