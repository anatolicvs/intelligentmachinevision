"""A two-minute tour of the lesson: one planning cycle of the car, solved the MPCGPU way.

    pixi run --frozen -e pora python -m fundamentals.gpu_mpc.demo

The demo prints each step: KKT system, Schur system, CG with three preconditioners, the way back.
With the fixture in data/, it also repeats one linear solve of the GPU and compares the result.
"""

import numpy as np

from . import car, fixture, lq, pcg, schur
from .experiments import first_cycle_problem


def main():
    problem, ref, (x_guess, u_guess) = first_cycle_problem()
    print(f"car problem: {problem.steps} steps, state size {problem.n}, input size {problem.m}")
    print(f"  step dz has {problem.primal_size} numbers, the multipliers have {problem.dual_size} numbers")

    dz, lam = lq.solve_kkt_dense(problem)
    print(f"1. KKT system, {problem.primal_size + problem.dual_size} unknowns, direct solve: "
          f"model error of the step {lq.constraint_error(problem, dz):.1e}")

    system = schur.schur_system(problem)
    print(f"2. Schur system, {problem.dual_size} unknowns, {system.matrix.blocks} block rows of size {system.matrix.n}")

    print("3. conjugate gradient to a relative residual of 1e-6, start value zero:")
    for name, make in pcg.PRECONDITIONERS.items():
        result = pcg.pcg(system.matrix, system.rhs, make(system.matrix), rel_tol=1e-6, stop="residual")
        step = schur.recover_step(problem, system, result.x)
        print(f"   {name:7s} {result.iterations:4d} iterations, largest difference to the direct step {np.abs(step - dz).max():.1e}")

    x, u = car.apply_step(problem, x_guess, u_guess, dz)
    print(f"4. way back: first input of the plan: acceleration {u[0, 0]:+.3f} m/s^2, steering {u[1, 0]:+.3f} rad")
    print("   The plan has no limits. The steering limit of the car is 0.38 rad.")

    if not fixture.available():
        print("5. no fixture in data/: skip the GPU comparison")
        return
    data = fixture.load()
    ours = schur.schur_system(data["problem"], inverses=data["inverses"])
    scale = np.abs(data["gpu_matrix"].diagonal).max()
    print(f"5. one system of the arm task from the GPU ({data['gpu']}): {data['problem'].dual_size} unknowns")
    print(f"   our Schur blocks against the GPU blocks: largest relative difference "
          f"{np.abs(ours.matrix.diagonal - data['gpu_matrix'].diagonal).max() / scale:.1e}")
    result = pcg.pcg(data["gpu_matrix"], data["gpu_rhs"], data["gpu_preconditioner"], x0=data["lambda0"],
                     abs_tol=fixture.PCG_ABS_TOL, rel_tol=0.0, max_iter=fixture.PCG_MAX_ITER, stop="eta")
    gap = np.linalg.norm(result.x - data["lambda1"]) / np.linalg.norm(data["lambda1"])
    print(f"   our CG with the start value and the stop rule of the GPU: {result.iterations} iterations, "
          f"relative difference to the GPU multipliers {gap:.1e}")


if __name__ == "__main__":
    main()
