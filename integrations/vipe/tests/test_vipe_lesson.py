"""Tests of the ViPE lesson. One test for each formula card of integrations/vipe/README.md, plus checks of the
results files that the README quotes.

    PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vipe
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from integrations.vipe import ba, camera, depth_align, lift, metrics, sparse
from integrations.vipe import scene as sc

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
UPSTREAM = REPO / "third_party" / "vipe" / "vipe"
RESULTS = HERE / "results" / "results.json"
UPSTREAM_RESULTS = HERE / "results" / "upstream_vipe.json"


@pytest.fixture(scope="module")
def scene0() -> sc.Scene:
    return sc.make_scene(sc.Config())


@pytest.fixture(scope="module")
def results() -> dict:
    if not RESULTS.exists():
        pytest.skip("run: python -m integrations.vipe.experiments")
    return json.loads(RESULTS.read_text())


# ------------------------------------------------------------------------- card 1: pinhole camera


def test_pinhole_projection_round_trip(scene0):
    P = camera.unproject(scene0.uv, scene0.disp[0], 140.0, scene0.cx, scene0.cy)
    assert np.allclose(camera.project(P, 140.0, scene0.cx, scene0.cy), scene0.uv, atol=1e-9)
    assert np.allclose(P[:, 2], 1.0 / scene0.disp[0])


def test_focal_from_field_of_view():
    f = camera.fov_to_focal(np.radians(60.0), 1088.0)
    assert f == pytest.approx(544.0 / np.tan(np.radians(30.0)))
    assert np.degrees(camera.focal_to_fov(f, 1088.0)) == pytest.approx(60.0)
    # processors.py:60-64 of upstream: fx = fy = H / (2 tan(vfov / 2))
    assert camera.fov_to_focal(np.radians(46.39718102729637), 120.0) == pytest.approx(140.0)


# ------------------------------------------------------------------------- card 2: unified camera model (Eq. 5)


def test_unified_model_alpha_zero_is_pinhole(scene0):
    P = camera.unproject(scene0.uv, scene0.disp[0], 140.0, scene0.cx, scene0.cy)
    assert np.allclose(camera.project_unified(P, 140.0, 0.0, scene0.cx, scene0.cy), camera.project(P, 140.0, scene0.cx, scene0.cy))


@pytest.mark.parametrize("alpha", [0.0, 0.3, 0.7, 1.0])
def test_unified_model_angle_form_equals_point_form(alpha):
    rng = np.random.default_rng(1)
    P = np.c_[rng.uniform(-1, 1, (50, 2)), rng.uniform(0.5, 3, 50)]
    a = camera.project_unified(P, 300.0, alpha, 10.0, 20.0)
    b = camera.project_unified_direct(P, 300.0, alpha, 10.0, 20.0)
    assert np.allclose(a, b)


# ------------------------------------------------------------------------- card 3: induced flow (Eq. 2)


def test_induced_flow_gives_noise_free_targets(scene0):
    for e, (i, j) in enumerate(scene0.edges):
        uv_j, ok = camera.induced_flow(scene0.uv, scene0.disp[i], scene0.R[i], scene0.t[i], scene0.R[j], scene0.t[j],
                                       140.0, scene0.cx, scene0.cy)
        use = ok & (scene0.weight[e] > 0) & ~scene0.dynamic[i]
        assert np.allclose(uv_j[use], scene0.true_target[e][use], atol=1e-8)


# ------------------------------------------------------------------------- card 4: Gauss-Newton and Jacobians


def test_jacobians_match_finite_differences(scene0):
    s = scene0
    st = ba.State(s.R.copy(), s.t.copy(), s.disp.copy() * 1.1, 150.0)
    pb = ba.Problem(s.uv, s.edges, s.target, s.weight, s.cx, s.cy)
    res = ba.residuals(pb, st)
    e, p, h = 3, 37, 1e-6
    i, j = s.edges[e]

    def r_of(state):
        return ba.residuals(pb, state)["r"][e, p]

    for k in range(6):
        for frame, J in ((i, res["Ji"]), (j, res["Jj"])):
            step = np.zeros(6)
            step[k] = h
            sp, sm = st.copy(), st.copy()
            sp.R[frame] = camera.so3_exp(step[3:]) @ st.R[frame]
            sp.t[frame] = st.t[frame] + step[:3]
            sm.R[frame] = camera.so3_exp(-step[3:]) @ st.R[frame]
            sm.t[frame] = st.t[frame] - step[:3]
            assert np.allclose((r_of(sp) - r_of(sm)) / (2 * h), J[e, p, :, k], atol=1e-4, rtol=1e-4)
    sp, sm = st.copy(), st.copy()
    sp.disp[i, p] += h
    sm.disp[i, p] -= h
    assert np.allclose((r_of(sp) - r_of(sm)) / (2 * h), res["Jd"][e, p], atol=1e-4, rtol=1e-4)
    sp, sm = st.copy(), st.copy()
    sp.f += h
    sm.f -= h
    assert np.allclose((r_of(sp) - r_of(sm)) / (2 * h), res["Jf"][e, p], atol=1e-4, rtol=1e-4)


# ------------------------------------------------------------------------- card 5: Schur complement


def test_schur_solve_equals_dense_solve():
    rng = np.random.default_rng(0)
    nc, nd = 7, 40
    J = rng.normal(size=(200, nc + nd))
    J[:, nc:] *= rng.random((200, nd)) < 0.1  # sparse coupling
    H = J.T @ J + np.eye(nc + nd)
    H[nc:, nc:] = np.diag(np.diag(H[nc:, nc:]))  # the disparity block of BA is diagonal
    g = rng.normal(size=nc + nd)
    dc, dd = ba.schur_solve(H[:nc, :nc], H[:nc, nc:], np.diag(H)[nc:], g[:nc], g[nc:])
    full = np.linalg.solve(H, -g)
    assert np.allclose(np.r_[dc, dd], full)


# ------------------------------------------------------------------------- card 6: depth prior (Eq. 4)


def test_depth_prior_term_in_cost(scene0):
    s = scene0
    st = ba.State(s.R.copy(), s.t.copy(), s.disp.copy(), 140.0)
    prior = s.disp * 1.05
    plain = ba.cost(ba.Problem(s.uv, s.edges, s.target, s.weight, s.cx, s.cy), st, ba.Options())
    with_prior = ba.cost(ba.Problem(s.uv, s.edges, s.target, s.weight, s.cx, s.cy, prior, 50.0), st, ba.Options())
    assert with_prior - plain == pytest.approx(0.5 * 50.0 * np.sum((s.disp - prior) ** 2))


def test_prior_scales_with_focal(scene0):
    """A metric network that gets a focal length k times too long gives depth k times too far."""
    assert np.allclose(scene0.prior_disp(1.2 * 140.0), scene0.prior_disp(140.0) / 1.2)


# ------------------------------------------------------------------------- card 7: constant-velocity guess


def test_constant_velocity_half_step_twice_gives_full_step():
    R_a, t_a = camera.look_rotation(0.1, 0.05), np.array([0.1, 0.2, 0.3])
    R_b, t_b = camera.look_rotation(0.3, -0.02), np.array([0.4, 0.1, 0.0])
    R_c, t_c = ba.constant_velocity(R_a, t_a, R_b, t_b)
    R_h, t_h = R_c @ R_b.T, t_c - R_c @ R_b.T @ t_b
    R_step, t_step = R_b @ R_a.T, t_b - R_b @ R_a.T @ t_a
    assert np.allclose(R_h @ R_h, R_step)
    assert np.allclose(R_h @ t_h + t_h, t_step)


# ------------------------------------------------------------------------- card 8: the small BA works


def test_ba_recovers_focal_and_poses(scene0):
    out = ba.run(scene0, focal_init=1.2 * 140.0)
    err = metrics.pose_errors(out.state.R, out.state.t, scene0.R, scene0.t)
    assert abs(out.state.f / 140.0 - 1.0) < 0.02
    assert err["ate_m"] < 0.03
    assert err["rot_err_deg_max"] < 0.5
    assert out.cost_history[-1] < 1e-3 * out.cost_history[0]


# ------------------------------------------------------------------------- card 9: mask (weight times mask)


def test_mask_sets_weight_of_moving_pixels_to_zero():
    s = sc.make_scene(sc.Config(object_fraction=0.3))
    assert s.dynamic.any()
    st = ba.State(s.R.copy(), s.t.copy(), s.disp.copy(), 140.0)
    weight = s.weight * ~s.dynamic[s.edges[:, 0]]
    pb = ba.Problem(s.uv, s.edges, s.target, weight, s.cx, s.cy)
    w = ba._weights(pb, ba.residuals(pb, st), None, None)
    assert np.all(w[s.dynamic[s.edges[:, 0]]] == 0)


# ------------------------------------------------------------------------- card 10: depth alignment (Eq. 6)


def test_affine_inverse_depth_fit_is_exact_without_noise():
    rng = np.random.default_rng(0)
    D = rng.uniform(1.0, 6.0, (30, 40))
    rel = (1.0 / D - 0.05) / 0.8
    alpha, beta = depth_align.fit_affine_inv(rel, D, quantile=False)
    assert (alpha, beta) == pytest.approx((0.8, 0.05))
    assert np.allclose(depth_align.apply_affine_inv(rel, alpha, beta), D)


def test_momentum_step_response():
    params = np.c_[np.r_[np.zeros(1), np.ones(400)], np.zeros(401)]
    out = depth_align.smooth(params, 0.99)[:, 0]
    k = np.arange(401)
    assert np.allclose(out, 1.0 - 0.99**k)
    assert depth_align.frames_to_follow(0.99) == 100
    assert out[100] >= 1 - np.exp(-1) > out[99]


def test_median_scale():
    D = np.linspace(1, 5, 100)
    assert depth_align.median_scale(D, 2.5 * D) == pytest.approx(2.5)


def _upstream_alignment():
    torch = pytest.importorskip("torch")
    path = UPSTREAM / "priors" / "depth" / "alignment.py"
    if not path.exists():
        pytest.skip("submodule third_party/vipe is not checked out")
    spec = importlib.util.spec_from_file_location("vipe_upstream_alignment", path)
    module = importlib.util.module_from_spec(spec)
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # leave the submodule clean
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = keep
    return torch, module


def test_code_form_matches_upstream_alignment():
    """The upstream function of the pinned commit, run as an oracle: its mask only sets the quantile bounds."""
    torch, up = _upstream_alignment()
    rng = np.random.default_rng(3)
    D = rng.uniform(1.0, 6.0, (60, 80))
    rel = (1.0 / D - 0.05) / 0.8 * np.exp(rng.normal(0, 0.02, D.shape))
    target = D.copy()
    mask = np.ones_like(D, dtype=bool)
    mask[20:40, 30:60] = False
    target[~mask] *= 2.0
    rel, target = rel.astype(np.float32), target.astype(np.float32)  # the pipeline works in float32
    _, scale, bias = up.align_inv_depth_to_depth(torch.tensor(rel), torch.tensor(target), torch.tensor(mask))
    code = depth_align.fit_affine_inv(rel, target, mask=mask, mask_in_fit=False)
    paper = depth_align.fit_affine_inv(rel, target, mask=mask, mask_in_fit=True)
    assert (float(scale), float(bias)) == pytest.approx(code, rel=1e-4, abs=1e-6)
    assert abs(paper[0] - 0.8) < abs(code[0] - 0.8)


# ------------------------------------------------------------------------- card 11: Sampson error (Eq. 7)


def test_sampson_zero_for_true_focal_and_grows_with_error(scene0):
    s = scene0
    e = 5
    i, j = s.edges[e]
    R_ji, t_ji = camera.relative(s.R[i], s.t[i], s.R[j], s.t[j])
    ok = s.weight[e] > 0
    errs = []
    for k in (1.0, 1.1, 1.2):
        F = metrics.fundamental(k * 140.0, s.cx, s.cy, R_ji, t_ji)
        errs.append(float(np.mean(metrics.sampson(s.uv[ok], s.true_target[e][ok], F))))
    assert errs[0] < 1e-8
    assert errs[0] < errs[1] < errs[2]


def test_sampson_equals_line_distance_when_one_side_is_exact():
    """With only the y side away from its epipolar line, the error is close to the point-line distance."""
    F = metrics.fundamental(200.0, 0.0, 0.0, np.eye(3), np.array([1.0, 0.0, 0.0]))  # pure sideways motion
    x = np.array([[10.0, 5.0]])
    y = np.array([[30.0, 5.0 + 0.5]])  # 0.5 px off the line v = 5
    assert metrics.sampson(x, y, F)[0] == pytest.approx(0.5 / np.sqrt(2.0), rel=1e-6)


# ------------------------------------------------------------------------- card 12: ATE with Umeyama


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(2)
    src = rng.normal(size=(20, 3))
    R = camera.so3_exp(np.array([0.3, -0.2, 0.5]))
    dst = 2.5 * src @ R.T + np.array([1.0, -2.0, 0.5])
    s, R_est, t_est = metrics.umeyama(src, dst)
    assert s == pytest.approx(2.5)
    assert np.allclose(R_est, R)
    assert metrics.ate(src, dst)[0] < 1e-9
    assert metrics.ate(src, dst, with_scale=False)[0] > 0.1


def test_shuttle_ate_ignores_scale_and_frame():
    rng = np.random.default_rng(4)
    path = np.cumsum(rng.normal(size=(30, 3)), axis=0)
    other = 0.3 * path @ camera.so3_exp(np.array([0.1, 0.2, 0.3])).T + 5.0
    assert metrics.shuttle_ate(path, other) < 1e-9
    assert metrics.shuttle_ate(path, path + rng.normal(0, 0.5, path.shape)) > 1e-3


def test_focal_error_in_degrees():
    assert metrics.focal_error_deg(140.0, 140.0, 120) == 0.0
    assert metrics.focal_error_deg(camera.fov_to_focal(np.radians(50), 120), 140.0, 120) == pytest.approx(
        50.0 - np.degrees(camera.focal_to_fov(140.0, 120)))


# ------------------------------------------------------------------------- card 13: lifting to the world


def test_lift_world_inverts_observation(scene0):
    hand = lift.hand_path(scene0.cfg.frames)
    R, t = metrics.relative_to_first(scene0.R, scene0.t)
    uv, z = lift.observe(hand, R, t, 140.0, scene0.cx, scene0.cy)
    assert np.allclose(lift.lift_world(uv, z, R, t, 140.0, scene0.cx, scene0.cy), hand)
    assert not np.allclose(lift.lift_camera(uv, z, 140.0, scene0.cx, scene0.cy), hand)


# ------------------------------------------------------------------------- card 14: splatting of sparse tracks


def test_splat_weights_partition_of_unity():
    rng = np.random.default_rng(5)
    uv = rng.uniform(1, 18, (50, 2))
    _, w = sparse.splat(np.ones((50, 1)), uv, 20, 20)
    assert w.sum() == pytest.approx(50.0)
    assert w.min() >= 0.0
    mean, _ = sparse.splat(np.array([[2.0]]), np.array([[3.25, 4.0]]), 10, 10)
    assert mean[4, 3, 0] == pytest.approx(2.0) and mean[4, 4, 0] == pytest.approx(2.0)


def _upstream_splat():
    torch = pytest.importorskip("torch")
    path = UPSTREAM / "utils" / "depth.py"
    if not path.exists():
        pytest.skip("submodule third_party/vipe is not checked out")
    tree = ast.parse(path.read_text())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "bilinear_splatting_inplace"]
    ns = {"torch": torch}
    exec(compile(ast.Module(body=fn, type_ignores=[]), str(path), "exec"), ns)
    return torch, ns["bilinear_splatting_inplace"]


@pytest.mark.parametrize("u,expect", [(2.3, {2: 0.7, 3: 0.3}), (2.7, {3: 1.3, 4: -0.3})])
def test_upstream_splat_weights(u, expect):
    """The upstream rule x0 = floor(u + 0.5), wx = u - x0 gives weights outside [0, 1] for a fractional part >= 0.5."""
    torch, splat = _upstream_splat()
    out, w = torch.zeros(4, 8, 1), torch.zeros(4, 8)
    splat(torch.tensor([[1.0]]), torch.tensor([[u, 1.0]]), out, w)
    row = w[1].numpy()
    for col, val in expect.items():
        assert row[col] == pytest.approx(val, abs=1e-6)
    assert row.sum() == pytest.approx(1.0)


# ------------------------------------------------------------------------- results files quoted by the README


def test_results_camera_and_sampson(results):
    assert results["camera"]["focal_for_vfov60_at_1088_px"] == pytest.approx(942.2356, abs=1e-3)
    clean = results["sampson"]["sampson_px_clean"]
    assert int(np.argmin(clean)) == results["sampson"]["focal_factor"].index(1.0)


def test_results_ba_claims(results):
    v = results["ba"]["variants"]
    assert v["vipe"]["focal_err_pct"]["max"] < 2.0 and v["vipe"]["focal_err_pct"]["min"] > -2.0
    assert abs(v["fixed_focal"]["focal_err_pct"]["mean"] - 20.0) < 1e-9
    assert v["fixed_focal"]["ate_m"]["mean"] > v["vipe"]["ate_m"]["mean"]
    assert abs(v["no_prior"]["scale_to_truth"]["mean"] - 1.0) > 0.1


def test_results_dynamic_mask_helps(results):
    d = results["dynamic"]
    k = d["object_fraction"].index(0.3)
    rot = {m: d["methods"][m]["rot_err_deg_mean"][k] for m in ("plain", "huber", "mask")}
    focal = {m: abs(d["methods"][m]["focal_err_pct"][k]) for m in ("plain", "huber", "mask")}
    assert rot["mask"] < 0.1 < 1.0 < rot["huber"] <= rot["plain"]
    assert focal["mask"] < 1.0 < 10.0 < focal["huber"] <= focal["plain"]


def test_results_depth_alignment(results):
    m = results["depth_align"]["moving_box"]
    assert m["paper_form"]["static_depth_median_rel_err"] < m["code_form"]["static_depth_median_rel_err"]
    q = results["depth_align"]["outliers_5pct_x5"]
    assert q["with_quantiles"]["static_depth_median_rel_err"] < q["without_quantiles"]["static_depth_median_rel_err"]


def test_results_lift(results):
    p = results["lift"]["paths"]
    assert p["vipe_like"]["mean_err_m"] < 0.05
    assert p["camera_frame"]["mean_err_m"] > 1.0 and p["no_metric_scale"]["mean_err_m"] > 1.0
    assert p["no_metric_scale"]["path_length_ratio"] < 0.1


def test_upstream_results_file():
    if not UPSTREAM_RESULTS.exists():
        pytest.skip("no upstream run yet: tools/submit.sh slurms/vipe_upstream.sh")
    up = json.loads(UPSTREAM_RESULTS.read_text())
    assert up["upstream_commit"] == "d48641590f1431963d7b5363b7acf7dcbea6ab4d"
    base = up["runs"]["base"]
    assert base["exit_code"] == 0 and base["frames"] == 121
    assert len(base["centers"]) == 121
    assert 20.0 < base["vfov_deg"] < 120.0
    c = up["comparisons"]
    # The README claim: with the robot masked, forward and reversed runs agree; without, they do not.
    assert c["shuttle_robotmask"]["s_ate"] < 0.1 * c["shuttle_base"]["s_ate"]
    assert c["shuttle_robotmask"]["s_focal_deg"] < 0.1 * c["shuttle_base"]["s_focal_deg"]
    runs = up["runs"]
    assert runs["dense"]["masks"]["object_fraction_max"] == 0.0
    assert "robot" in runs["dense_robotmask"]["masks"]["phrases"]
    assert runs["base"]["max_rotation_from_first_deg"] > 2 * runs["robotmask"]["max_rotation_from_first_deg"]
    assert all(r["exit_code"] == 0 for r in runs.values())
