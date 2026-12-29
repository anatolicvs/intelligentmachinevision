"""Tests of fundamentals/gpu_mpc. Each test compares our code with a second, independent computation."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse.linalg

from fundamentals.gpu_mpc import car, fixture, lq, pcg, schur, upstream_results

HERE = Path(__file__).resolve().parents[1]
needs_fixture = pytest.mark.skipif(not fixture.available(), reason="no iiwa fixture: run fundamentals.gpu_mpc.fixture")


@pytest.fixture(scope="module")
def problem():
    return lq.random_problem(steps=10, n=4, m=2, seed=3)


@pytest.fixture(scope="module")
def iiwa():
    data = fixture.load()
    data["system"] = schur.schur_system(data["problem"], inverses=data["inverses"])
    return data


# ---------------------------------------------------------------- stage 1: the KKT system

def test_kkt_step_equals_null_space_solution(problem):
    """Second method: write dz = d0 + Z y with C Z = 0 and minimize over y. No multipliers are used."""
    G, C, g, c = lq.kkt_matrices(problem)
    d0 = np.linalg.lstsq(C, -c, rcond=None)[0]
    Z = scipy.linalg.null_space(C)
    y = np.linalg.solve(Z.T @ G @ Z, -Z.T @ (G @ d0 + g))
    dz, _ = lq.solve_kkt_dense(problem)
    assert np.allclose(dz, d0 + Z @ y, atol=1e-9)
    assert lq.constraint_error(problem, dz) < 1e-10


def test_kkt_step_is_the_minimum_on_the_constraint(problem):
    G, C, g, _ = lq.kkt_matrices(problem)
    dz, _ = lq.solve_kkt_dense(problem)
    Z = scipy.linalg.null_space(C)
    rng = np.random.default_rng(0)
    for _ in range(20):
        other = dz + Z @ rng.normal(size=Z.shape[1])
        assert lq.cost_change(problem, other) > lq.cost_change(problem, dz)


def test_pack_and_unpack_are_inverse(problem):
    dz, _ = lq.solve_kkt_dense(problem)
    assert np.array_equal(lq.pack(problem, *lq.unpack(problem, dz)), dz)
    assert dz.size == problem.primal_size == 11 * 4 + 10 * 2


# ---------------------------------------------------------------- stage 2: the Schur complement

def test_schur_blocks_equal_dense_definition(problem):
    system = schur.schur_system(problem)
    M, b = schur.schur_dense(problem)
    assert np.allclose(system.matrix.dense(), M, atol=1e-12)
    assert np.allclose(system.rhs.reshape(-1), b, atol=1e-12)


def test_schur_matrix_is_positive_definite_and_block_tridiagonal(problem):
    M, _ = schur.schur_dense(problem)
    n = problem.n
    assert np.linalg.eigvalsh(M).min() > 0
    block = np.arange(M.shape[0]) // n
    far = np.abs(block[:, None] - block[None, :]) > 1
    assert np.abs(M[far]).max() == 0.0


def test_schur_solution_equals_kkt_multipliers(problem):
    _, lam = lq.solve_kkt_dense(problem)
    M, b = schur.schur_dense(problem)
    assert np.allclose(np.linalg.solve(M, b), lam, atol=1e-9)


def test_matvec_equals_dense_product(problem):
    matrix = schur.schur_system(problem).matrix
    v = np.random.default_rng(1).normal(size=(matrix.blocks, matrix.n))
    assert np.allclose(matrix.matvec(v).reshape(-1), matrix.dense() @ v.reshape(-1), atol=1e-12)
    assert matrix.strips.shape == (matrix.blocks, matrix.n, 3 * matrix.n)
    assert not matrix.strips[0, :, :matrix.n].any() and not matrix.strips[-1, :, 2 * matrix.n:].any()


def test_regularization_adds_rho_to_each_cost_block(problem):
    M, b = schur.schur_dense(problem, rho=0.3)
    system = schur.schur_system(problem, rho=0.3)
    assert np.allclose(system.matrix.dense(), M, atol=1e-12) and np.allclose(system.rhs.reshape(-1), b, atol=1e-12)


# ---------------------------------------------------------------- stage 3: conjugate gradient

def test_cg_equals_scipy_cg_and_direct_solve(problem):
    system = schur.schur_system(problem)
    M, b = system.matrix.dense(), system.rhs.reshape(-1)
    ours = pcg.pcg(system.matrix, system.rhs, None, rel_tol=1e-10, stop="residual")
    count = []
    theirs, info = scipy.sparse.linalg.cg(M, b, rtol=1e-10, atol=0.0, callback=lambda xk: count.append(1))
    assert info == 0 and ours.converged
    assert np.allclose(ours.x.reshape(-1), np.linalg.solve(M, b), atol=1e-8)
    assert np.allclose(ours.x.reshape(-1), theirs, atol=1e-8)
    assert abs(ours.iterations - len(count)) <= 1


def test_pcg_equals_scipy_pcg(problem):
    system = schur.schur_system(problem)
    M, b = system.matrix.dense(), system.rhs.reshape(-1)
    for make in (pcg.block_jacobi, pcg.symmetric_stair):
        P = make(system.matrix)
        ours = pcg.pcg(system.matrix, system.rhs, P, rel_tol=1e-10, stop="residual")
        count = []
        operator = scipy.sparse.linalg.LinearOperator(M.shape, matvec=P.matvec)
        theirs, info = scipy.sparse.linalg.cg(M, b, rtol=1e-10, atol=0.0, M=operator, callback=lambda xk: count.append(1))
        assert info == 0 and np.allclose(ours.x.reshape(-1), theirs, atol=1e-8)
        assert abs(ours.iterations - len(count)) <= 1


def test_cg_ends_after_at_most_one_iteration_for_each_unknown():
    small = lq.random_problem(steps=2, n=3, m=2, seed=5)
    system = schur.schur_system(small)
    result = pcg.pcg(system.matrix, system.rhs, None, rel_tol=1e-9, stop="residual")
    assert result.converged and result.iterations <= small.dual_size


def test_exact_preconditioner_needs_one_iteration_and_eta_is_the_energy_error(problem):
    system = schur.schur_system(problem)
    M = system.matrix.dense()

    class Exact:
        @staticmethod
        def matvec(v):
            return np.linalg.solve(M, v)

    result = pcg.pcg(system.matrix, system.rhs, Exact, rel_tol=1e-10, stop="residual")
    exact = np.linalg.solve(M, system.rhs.reshape(-1))
    assert result.iterations == 1
    assert np.isclose(result.eta[0], exact @ M @ exact)  # start value 0: the error is the solution itself


def test_start_at_the_solution_needs_no_iteration(problem):
    system = schur.schur_system(problem)
    exact = np.linalg.solve(system.matrix.dense(), system.rhs.reshape(-1))
    for stop in ("eta", "residual"):
        assert pcg.pcg(system.matrix, system.rhs, None, x0=exact, rel_tol=0.0, abs_tol=1e-8, stop=stop).iterations == 0


def test_cg_reports_when_it_reaches_the_limit(problem):
    system = schur.schur_system(problem)
    result = pcg.pcg(system.matrix, system.rhs, None, rel_tol=1e-12, max_iter=3, stop="residual")
    assert result.iterations == 3 and not result.converged and len(result.eta) == 4


# ---------------------------------------------------------------- stage 4: the preconditioners

def test_preconditioners_are_symmetric_and_positive_definite(problem):
    matrix = schur.schur_system(problem).matrix
    for make in (pcg.block_jacobi, pcg.symmetric_stair):
        P = make(matrix).dense()
        assert np.allclose(P, P.T) and np.linalg.eigvalsh(P).min() > 0


def test_stair_equals_its_definition(problem):
    matrix = schur.schur_system(problem).matrix
    M = matrix.dense()
    D = schur.BlockTridiagonal(matrix.diagonal, np.zeros_like(matrix.lower)).dense()
    Dinv = np.linalg.inv(D)
    assert np.allclose(pcg.symmetric_stair(matrix).dense(), Dinv - Dinv @ (M - D) @ Dinv, atol=1e-12)


def test_spectrum_jacobi_is_one_plus_mu_and_stair_is_one_minus_mu_squared(problem):
    """mu: eigenvalues of D^-1/2 O D^-1/2. They come in pairs +mu and -mu. The stair form folds each pair."""
    matrix = schur.schur_system(problem).matrix
    mu = pcg.jacobi_coupling(matrix)
    assert np.allclose(mu, -mu[::-1], atol=1e-10) and np.abs(mu).max() < 1
    jacobi = pcg.preconditioned_spectrum(matrix, pcg.block_jacobi(matrix))
    stair = pcg.preconditioned_spectrum(matrix, pcg.symmetric_stair(matrix))
    assert np.allclose(jacobi, np.sort(1 + mu), atol=1e-9)
    assert np.allclose(stair, np.sort(1 - mu**2), atol=1e-9)
    assert stair.min() > 0 and stair.max() <= 1 + 1e-12  # Bu and Plancher, theorem 4.3
    condition = lambda values: values[-1] / values[0]
    assert np.isclose(condition(jacobi) / condition(stair), (1 + np.abs(mu).max()) ** 2 / stair.max(), rtol=1e-6)


def test_stair_needs_about_half_the_iterations_of_block_jacobi():
    ratios = []
    for seed in range(5):
        system = schur.schur_system(lq.random_problem(steps=30, n=6, m=2, seed=seed))
        counts = {name: pcg.pcg(system.matrix, system.rhs, make(system.matrix), rel_tol=1e-8, stop="residual").iterations
                  for name, make in pcg.PRECONDITIONERS.items()}
        assert counts["stair"] < counts["jacobi"] < counts["none"]
        ratios.append(counts["stair"] / counts["jacobi"])
    assert 0.4 < np.mean(ratios) < 0.65


# ---------------------------------------------------------------- stage 5: the way back

def test_schur_path_equals_kkt_solution(problem):
    dz, lam = lq.solve_kkt_dense(problem)
    system = schur.schur_system(problem)
    for make in pcg.PRECONDITIONERS.values():
        result = pcg.pcg(system.matrix, system.rhs, make(system.matrix), rel_tol=1e-12, stop="residual")
        assert np.allclose(result.x.reshape(-1), lam, atol=1e-8)
        step = schur.recover_step(problem, system, result.x)
        assert np.allclose(step, dz, atol=1e-8) and lq.constraint_error(problem, step) < 1e-8


# ---------------------------------------------------------------- stage 6: the car of fundamentals/iterative_mpc

@pytest.fixture(scope="module")
def car_case():
    from fundamentals.iterative_mpc import scene
    from fundamentals.iterative_mpc.controller import MpcConfig
    from fundamentals.iterative_mpc.path import reference, spline_path

    track = spline_path(scene.WAYPOINTS_X, scene.WAYPOINTS_Y, scene.PATH_STEP)
    config = MpcConfig(track_half_width=0.0, slack="hard")
    x0 = np.array([0.0, 0.3, 0.5, 0.2])
    ref, _ = reference(track, x0, 1.0, config.horizon, config.dt)
    guess = (np.array(ref), 0.05 * np.ones((2, config.horizon)))
    u_last = np.array([0.1, -0.05])
    return dict(track=track, config=config, x0=x0, ref=ref, guess=guess, u_last=u_last, scene=scene)


def test_car_problem_has_the_shape_of_the_lesson(car_case):
    p = car.car_problem(car_case["x0"], car_case["ref"], *car_case["guess"], car_case["u_last"], car_case["config"], 0.2965)
    assert (p.steps, p.n, p.m) == (25, 6, 2)
    assert p.primal_size == 26 * 6 + 25 * 2 and p.dual_size == 156
    assert all(np.linalg.eigvalsh(Q).min() > 0 for Q in p.Q)


def test_car_step_equals_the_qp_of_iterative_mpc_without_limits(car_case):
    """Second method: CVXPY and Clarabel solve the QP of fundamentals/iterative_mpc with very wide limits."""
    pytest.importorskip("cvxpy")
    from fundamentals.iterative_mpc.controller import IterativeMpc, objective
    from fundamentals.iterative_mpc.model import Vehicle

    wide = Vehicle(max_speed=1e3, max_acc=1e3, max_d_acc=1e4, max_steer=1.4, max_d_steer=1e4)
    cfg, x0, ref, (xg, ug), u_last = (car_case[k] for k in ("config", "x0", "ref", "guess", "u_last"))
    reference_mpc = IterativeMpc(wide, cfg)
    reference_mpc._last_input = u_last.copy()  # the input of the last cycle, as the rate cost sees it
    plan = reference_mpc.solve(x0, ref, solver="CLARABEL", guess=(xg, ug), commit=False)
    used_last = reference_mpc.last_input()
    assert np.array_equal(used_last, u_last)
    p = car.car_problem(x0, ref, xg, ug, used_last, cfg, wide.wheelbase)
    system = schur.schur_system(p)
    result = pcg.pcg(system.matrix, system.rhs, pcg.symmetric_stair(system.matrix), rel_tol=1e-11, stop="residual")
    x, u = car.apply_step(p, xg, ug, schur.recover_step(p, system, result.x))
    assert plan.ok
    assert np.abs(x - plan.x).max() < 1e-6 and np.abs(u - plan.u).max() < 1e-6
    assert np.isclose(objective(cfg, x, u, ref, used_last), plan.cost, rtol=1e-7)


def test_car_quadratic_model_is_exact_for_the_cost(car_case):
    from fundamentals.iterative_mpc.controller import objective

    cfg, x0, ref, (xg, ug), u_last = (car_case[k] for k in ("config", "x0", "ref", "guess", "u_last"))
    p = car.car_problem(x0, ref, xg, ug, u_last, cfg, 0.2965)
    dz, _ = lq.solve_kkt_dense(p)
    x, u = car.apply_step(p, xg, ug, dz)
    ds, _ = lq.unpack(p, dz)
    first_knot = 0.5 * ds[0] @ p.Q[0] @ ds[0] + p.q[0] @ ds[0]  # knot 0 is not in the cost of the lesson
    change = objective(cfg, x, u, ref, u_last) - objective(cfg, xg, ug, ref, u_last)
    assert np.isclose(lq.cost_change(p, dz) - first_knot, change, rtol=1e-9)


def test_first_knot_weight_changes_the_multipliers_and_not_the_step(car_case):
    cfg, x0, ref, (xg, ug), u_last = (car_case[k] for k in ("config", "x0", "ref", "guess", "u_last"))
    one = car.car_problem(x0, ref, xg, ug, u_last, cfg, 0.2965, first_weight=1.0)
    two = car.car_problem(x0, ref, xg, ug, u_last, cfg, 0.2965, first_weight=50.0)
    (dz1, lam1), (dz2, lam2) = lq.solve_kkt_dense(one), lq.solve_kkt_dense(two)
    assert np.allclose(dz1, dz2, atol=1e-9) and not np.allclose(lam1[:6], lam2[:6], atol=1e-3)


def test_car_stair_halves_the_iterations(car_case):
    cfg, x0, ref, (xg, ug), u_last = (car_case[k] for k in ("config", "x0", "ref", "guess", "u_last"))
    counts = car.count_iterations(car.car_problem(x0, ref, xg, ug, u_last, cfg, 0.2965), None)
    assert counts["stair_cold"] < 0.6 * counts["jacobi_cold"] < 0.6 * counts["none_cold"]


def test_line_search_keeps_a_step_that_lowers_the_merit(car_case):
    cfg, x0, ref, (xg, ug), u_last = (car_case[k] for k in ("config", "x0", "ref", "guess", "u_last"))
    p = car.car_problem(x0, ref, xg, ug, u_last, cfg, 0.2965)
    dz, _ = lq.solve_kkt_dense(p)
    alpha, merits, base = car.line_search(cfg, x0, p, xg, ug, dz, ref, u_last, 0.2965)
    assert alpha in car.ALPHAS and merits.shape == (8,) and merits.min() < base
    assert np.isclose(car.merit(cfg, x0, *car.apply_step(p, xg, ug, dz, alpha), ref, u_last, 0.2965), merits.min())


def test_car_drives_the_lap_with_schur_and_cg(car_case):
    scene = car_case["scene"]
    from fundamentals.iterative_mpc.controller import MpcConfig

    run = car.run_lap(car.PcgMpc(config=MpcConfig()), car_case["track"], scene.START, scene.TARGET_SPEED)
    summary = car.lap_summary(run)
    assert summary["reached"] and summary["cte_rmse_m"] < 0.12 and summary["rejected_steps"] == 0
    assert run["residual"].max() < 1e-5


def test_warm_start_saves_iterations_inside_one_cycle(car_case):
    scene = car_case["scene"]
    from fundamentals.iterative_mpc.controller import MpcConfig

    mpc = car.PcgMpc(config=MpcConfig(), sqp_iterations=3)
    run = car.run_lap(mpc, car_case["track"], scene.START, scene.TARGET_SPEED, max_time=6.0, count=True)
    later = car.lap_summary(run)["later_systems_of_cycle"]
    assert later["stair_warm"]["mean"] < 0.7 * later["stair_cold"]["mean"]
    assert later["warm_start_residual_median"] < 0.1


# ---------------------------------------------------------------- one real system from the GPU

@needs_fixture
def test_fixture_our_schur_blocks_equal_the_gpu_blocks(iiwa):
    ours, gpu = iiwa["system"].matrix, iiwa["gpu_matrix"]
    scale = np.abs(gpu.diagonal).max()
    assert np.abs(ours.diagonal - gpu.diagonal).max() / scale < 1e-5
    assert np.abs(ours.lower - gpu.lower).max() / np.abs(gpu.lower).max() < 1e-5
    assert np.abs(iiwa["system"].rhs - iiwa["gpu_rhs"]).max() / np.abs(iiwa["gpu_rhs"]).max() < 1e-4


@needs_fixture
def test_fixture_our_stair_preconditioner_equals_the_gpu_preconditioner(iiwa):
    ours = fixture.gpu_style_preconditioner(iiwa["system"].matrix, iiwa["rho"])
    gpu = iiwa["gpu_preconditioner"]
    assert np.abs(ours.diagonal - gpu.diagonal).max() / np.abs(gpu.diagonal).max() < 1e-4
    assert np.abs(ours.lower - gpu.lower).max() / np.abs(gpu.lower).max() < 1e-4


@needs_fixture
def test_fixture_our_pcg_reaches_the_gpu_result(iiwa):
    """Same start value, same matrices, same stop rule as the GPU: eta < 5e-5, at most 167 iterations."""
    system = iiwa["system"]
    result = pcg.pcg(iiwa["gpu_matrix"], iiwa["gpu_rhs"], iiwa["gpu_preconditioner"], x0=iiwa["lambda0"],
                     abs_tol=fixture.PCG_ABS_TOL, rel_tol=0.0, max_iter=fixture.PCG_MAX_ITER, stop="eta")
    exact = np.linalg.solve(system.matrix.dense(), system.rhs.reshape(-1)).reshape(result.x.shape)
    assert result.converged and 1 <= result.iterations < 40
    assert np.linalg.norm(result.x - iiwa["lambda1"]) / np.linalg.norm(iiwa["lambda1"]) < 2e-3
    for lam in (result.x, iiwa["lambda1"]):  # both are much nearer to the solution than the start value
        assert np.linalg.norm(lam - exact) < 0.6 * np.linalg.norm(iiwa["lambda0"] - exact)


@needs_fixture
def test_fixture_cold_start_needs_many_more_iterations(iiwa):
    args = dict(abs_tol=fixture.PCG_ABS_TOL, rel_tol=0.0, max_iter=5000, stop="eta")
    warm = pcg.pcg(iiwa["gpu_matrix"], iiwa["gpu_rhs"], iiwa["gpu_preconditioner"], x0=iiwa["lambda0"], **args)
    cold = pcg.pcg(iiwa["gpu_matrix"], iiwa["gpu_rhs"], iiwa["gpu_preconditioner"], **args)
    assert cold.iterations > 5 * warm.iterations and cold.iterations > fixture.PCG_MAX_ITER - 20


@needs_fixture
def test_fixture_our_step_equals_the_gpu_step(iiwa):
    ours = schur.recover_step(iiwa["problem"], iiwa["system"], iiwa["lambda1"])
    assert np.abs(ours - iiwa["gpu_dz"]).max() / np.abs(iiwa["gpu_dz"]).max() < 1e-3


@needs_fixture
def test_fixture_stair_is_the_best_of_the_three(iiwa):
    matrix, rhs = iiwa["system"].matrix, iiwa["system"].rhs
    counts = {name: pcg.pcg(matrix, rhs, make(matrix), rel_tol=1e-6, max_iter=6000, stop="residual").iterations
              for name, make in pcg.PRECONDITIONERS.items()}
    assert counts["stair"] < 0.6 * counts["jacobi"] and counts["jacobi"] < 0.3 * counts["none"]


# ---------------------------------------------------------------- the collector of the upstream results

def test_collector_reads_a_run_directory(tmp_path):
    for profile, timing in (("correctness", None), ("timing", {"linsys": {"mean": 40.0, "median": 30.0, "p90": 80.0, "max": 900.0, "count": 10},
                                                                "sqp": {"mean": 400.0, "median": 390.0, "p90": 500.0, "max": 2100.0, "count": 5}})):
        for backend, iters in (("pcg", 6.5), ("qdldl", 0.0)):
            folder = tmp_path / "icra" / profile / f"{backend}-N64"
            folder.mkdir(parents=True)
            summary = {"config": {"knot_points": 64}, "trials": 2, "deterministic": True,
                       "l2_error_m": {"mean": 0.06, "max": 0.27, "final": 0.005},
                       "sqp": {"mean_iters": 19.0, "rho_max_exits": 400},
                       "linsys": {"solves": 1000, "mean_pcg_iters": iters, "max_pcg_iters": 167, "pcg_max_iter_exits": 3}}
            if timing:
                summary["timing_us"] = timing
            (folder / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "fig8").mkdir()
    (tmp_path / "fig8" / "pcg.log").write_text("STATE_HASH abc\nRESULT offsets=1202 mean=0.028 max=0.064 final=0.009\n")
    (tmp_path / "meta.json").write_text(json.dumps({"host": "secret-node-17.example.org", "gpu": "Test GPU", "job": "1"}))
    out = upstream_results.collect(tmp_path, host="node-test")
    assert out["meta"]["host"] == "node-test" and "secret-node-17" not in json.dumps(out)
    assert out["figure_eight"]["pcg"] == {"offsets": 1202, "mean_m": 0.028, "max_m": 0.064, "final_m": 0.009,
                                          "state_hash": "abc"}
    row = out["horizons"]["64"]
    assert row["timing"]["pcg"]["linsys_us"]["mean"] == 40.0 and row["correctness"]["pcg"]["mean_pcg_iters"] == 6.5
    assert row["speedup_mean"] == 1.0 and row["paper_speedup"] == 1.5


def test_upstream_results_file_is_consistent():
    path = HERE / "figures" / "mpcgpu_upstream_results.json"
    if not path.exists():
        pytest.skip("no upstream results: run slurms/mpcgpu_demo.sh and the collector")
    out = json.loads(path.read_text())
    assert "." not in out["meta"]["host"]  # a label, not a machine name
    for knots, row in out["horizons"].items():
        for backend, entry in row.get("correctness", {}).items():
            assert 0 < entry["l2_mean_m"] < 0.5, (knots, backend)
        if "pcg" in row.get("correctness", {}):
            assert 0 < row["correctness"]["pcg"]["mean_pcg_iters"] <= row["correctness"]["pcg"]["max_pcg_iters"]


# ---------------------------------------------------------------- GPU only

def test_upstream_figure_eight_demo_runs_on_this_gpu(tmp_path):
    """Runs the upstream PCG demo. Needs a built program: MPCGPU_EXE=third_party/MPCGPU/build/.../pcg-....exe"""
    exe = os.environ.get("MPCGPU_EXE")
    if not exe or not Path(exe).exists() or shutil.which("nvidia-smi") is None:
        pytest.skip("GPU test: set MPCGPU_EXE to the upstream pcg program and run on a machine with a GPU")
    clone = HERE.parents[1] / "third_party" / "MPCGPU"
    done = subprocess.run([exe, "examples/trajfiles/0_0", str(tmp_path / "out")], cwd=clone, capture_output=True,
                          text=True, timeout=600)
    result = upstream_results.parse_result_line(done.stdout)
    assert done.returncode == 0 and result["offsets"] == 1202
    assert 0.02 <= result["mean_m"] <= 0.05 and result["max_m"] < 0.08  # bounds of the upstream gate test_tracking
