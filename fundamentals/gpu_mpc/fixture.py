"""One real linear system of MPCGPU, saved from the GPU, as a test fixture.

third_party/MPCGPU can write the matrices of one solve to disk (build flag -DDUMP_KKT). The Slurm
script slurms/mpcgpu_demo.sh does that for the pick-and-place task of the paper: Kuka iiwa14 arm,
14 states, 7 inputs, 64 knots, linear solve number 3000 of the run. This module turns the raw
files into one small NumPy archive and reads it back.

    python -m fundamentals.gpu_mpc.fixture DUMP_DIR --gpu "GPU NAME" --job JOB_ID

Layout of the raw files (float32, each block column by column), found by test, not by a document:

    mpc_G.bin      for each knot: Q^-1 (n*n), then R^-1 (m*m). The last knot has Q^-1 only.
                   The file name says G, but the code inverts the blocks in place before the dump.
    mpc_C.bin      for each step: -A (n*n), then -B (n*m)
    mpc_S.bin      for each block row: left, middle, right block (3*n*n) of S = -M
    mpc_Pinv.bin   the same layout, the preconditioner with the same sign as S
    mpc_gamma.bin  gamma = -b,  mpc_lambda0.bin start value,  mpc_lambda1.bin result of the GPU,
    mpc_dz.bin     G^-1 (g - C' lambda): the step with the opposite sign
"""

import argparse
import re
from pathlib import Path

import numpy as np

from .lq import LqProblem
from .schur import BlockTridiagonal

DATA = Path(__file__).resolve().parent / "data" / "iiwa_schur_n64.npz"
N_STATE, N_INPUT, KNOTS = 14, 7, 64
PCG_ABS_TOL = 5e-5  # examples/icra_pick_place.cu: default tolerance for 64 knots
PCG_MAX_ITER = 167  # include/common/settings.cuh: PCG_MAX_ITER for 64 knots


def convert(dump_dir, gpu="", job="", commit="3a55f78"):
    """Reads the raw files of one dump and returns a dict of arrays in the sign convention of this lesson."""
    d, n, m, K = Path(dump_dir), N_STATE, N_INPUT, KNOTS

    def raw(name):
        return np.fromfile(d / f"mpc_{name}.bin", dtype=np.float32)

    G, C = raw("G"), raw("C")
    Qinv = np.zeros((K, n, n), np.float32)
    Rinv = np.zeros((K - 1, m, m), np.float32)
    A = np.zeros((K - 1, n, n), np.float32)
    B = np.zeros((K - 1, n, m), np.float32)
    for k in range(K):
        o = k * (n * n + m * m)
        Qinv[k] = G[o:o + n * n].reshape(n, n, order="F")
        if k < K - 1:
            Rinv[k] = G[o + n * n:o + n * n + m * m].reshape(m, m, order="F")
            o = k * (n * n + n * m)
            A[k] = -C[o:o + n * n].reshape(n, n, order="F")
            B[k] = -C[o + n * n:o + n * n + n * m].reshape(n, m, order="F")
    g = raw("g")
    q = np.stack([g[k * (n + m):k * (n + m) + n] for k in range(K)])
    r = np.stack([g[k * (n + m) + n:(k + 1) * (n + m)] for k in range(K - 1)])

    def strips(name):
        return -raw(name).reshape(K, 3, n, n).transpose(0, 1, 3, 2)

    S, P = strips("S"), strips("Pinv")
    out = dict(Qinv=Qinv, Rinv=Rinv, A=A, B=B, q=q, r=r, c=raw("c").reshape(K, n),
               gpu_M_diag=S[:, 1], gpu_M_lower=S[1:, 0], gpu_P_diag=P[:, 1], gpu_P_lower=P[1:, 0],
               gpu_b=-raw("gamma").reshape(K, n), lambda0=raw("lambda0").reshape(K, n),
               lambda1=raw("lambda1").reshape(K, n), gpu_dz=-raw("dz"))
    log = (d / "run.log").read_text(errors="replace") if (d / "run.log").exists() else ""
    rho = re.search(r"rho=([0-9.eE+-]+)\)", log)
    alpha = re.search(r"accepted alpha=([0-9.eE+-]+)\)", log)
    out.update(rho=np.float64(rho.group(1)) if rho else np.float64("nan"),
               accepted_alpha=np.float64(alpha.group(1)) if alpha else np.float64("nan"),
               gpu=np.array(gpu), job=np.array(str(job)), commit=np.array(commit), solve_index=np.int64(3000))
    return out


def load(path=DATA):
    """Returns a dict: the LQ problem, the inverse costs, the GPU matrices and the GPU results (float64)."""
    f = np.load(path)
    arrays = {k: (f[k].astype(np.float64) if f[k].dtype == np.float32 else f[k]) for k in f.files}
    Qinv, Rinv = arrays["Qinv"], arrays["Rinv"]
    Qinv = 0.5 * (Qinv + Qinv.transpose(0, 2, 1))
    problem = LqProblem(Q=np.linalg.inv(Qinv), R=np.linalg.inv(Rinv), q=arrays["q"], r=arrays["r"],
                        A=arrays["A"], B=arrays["B"], c=arrays["c"])
    return {
        "problem": problem, "inverses": (Qinv, Rinv),
        "gpu_matrix": BlockTridiagonal(arrays["gpu_M_diag"], arrays["gpu_M_lower"]),
        "gpu_preconditioner": BlockTridiagonal(arrays["gpu_P_diag"], arrays["gpu_P_lower"]),
        "gpu_rhs": arrays["gpu_b"], "lambda0": arrays["lambda0"], "lambda1": arrays["lambda1"],
        "gpu_dz": arrays["gpu_dz"], "rho": float(arrays["rho"]), "accepted_alpha": float(arrays["accepted_alpha"]),
        "gpu": str(arrays["gpu"]), "job": str(arrays["job"]), "commit": str(arrays["commit"]),
        "solve_index": int(arrays["solve_index"]),
    }


def available():
    return DATA.exists()


def gpu_style_preconditioner(matrix, rho):
    """The symmetric stair preconditioner as the GPU code builds it.

    The code adds rho to the position half of the diagonal of each theta block before the inverse
    (include/pcg/linsys_setup.cuh, lines 529 to 545). Block 0 stays as it is.
    """
    from .pcg import symmetric_stair

    shifted = matrix.diagonal.copy()
    half = np.arange(matrix.n // 2)
    shifted[1:, half, half] += rho
    return symmetric_stair(BlockTridiagonal(shifted, matrix.lower))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dump_dir")
    parser.add_argument("--gpu", default="")
    parser.add_argument("--job", default="")
    parser.add_argument("--out", default=str(DATA))
    args = parser.parse_args()
    arrays = convert(args.dump_dir, args.gpu, args.job)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    print(f"wrote {args.out}: {Path(args.out).stat().st_size / 1e3:.0f} kB, rho {float(arrays['rho']):g}")


if __name__ == "__main__":
    main()
