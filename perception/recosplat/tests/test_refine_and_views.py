"""Pose refinement on a tiny differentiable renderer, and the geometry between the true world and the model world."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from integrations.anysplat import geometry as G  # noqa: E402
from perception.recosplat import pose_gap as P  # noqa: E402
from perception.recosplat import views as V  # noqa: E402
from perception.recosplat.refine import refine_poses, se3_matrix  # noqa: E402


def blobs(points: torch.Tensor, colors: torch.Tensor, f: float = 40.0, side: int = 48, width: float = 2.5):
    """A renderer of isotropic picture blobs: enough to give a gradient for the camera pose."""
    g = torch.stack(torch.meshgrid(*[torch.arange(side) + 0.5] * 2, indexing="xy"), -1).to(points)

    def render(T_wc):
        E = torch.linalg.inv(T_wc)
        x = torch.einsum("vij,nj->vni", E[:, :3, :3], points) + E[:, None, :3, 3]
        uv = f * x[..., :2] / x[..., 2:] + side / 2
        w = torch.exp(-((g[None, None] - uv[:, :, None, None]) ** 2).sum(-1) / (2 * width**2))
        return (torch.einsum("vnhw,nc->vchw", w, colors) / (1 + w.sum(1, keepdim=True)))

    return render


def test_se3_matrix_is_a_rigid_motion():
    M = se3_matrix(torch.tensor([[0.1, -0.2, 0.3, 0.0, 0.5, 0.0], [0.4, 0, 0, 0, 0, 0]], dtype=torch.float64)).numpy()
    np.testing.assert_allclose(M[0, :3, :3], P.rotation([0, 1, 0], np.degrees(0.5)), atol=1e-12)
    np.testing.assert_allclose(M[1], G.apply_sim3_to_pose(1.0, np.eye(3), np.array([0.4, 0, 0]), np.eye(4)))


def test_refinement_finds_the_pose():
    rng = np.random.default_rng(0)
    pts = torch.tensor(rng.uniform([-1, -1, 2], [1, 1, 4], (60, 3)))
    render = blobs(pts, torch.tensor(rng.random((60, 3))))
    true = np.stack([np.eye(4), P.perturb(np.eye(4), [0, 1, 0], 4.0, [0.1, 0, 0])])
    start = np.stack([P.perturb(T, [1, 1, 0.2], 1.5, [0.02, -0.02, 0.0]) for T in true])
    with torch.no_grad():
        target = render(torch.tensor(true))
    got = refine_poses(render, torch.tensor(start), target, steps=200).numpy()
    for a, b, c in zip(true, start, got):
        assert G.rot_err_deg(a[:3, :3], c[:3, :3]) < 0.1 * G.rot_err_deg(a[:3, :3], b[:3, :3])


def test_halve_is_the_block_mean():
    a = np.arange(2 * 4 * 6 * 3, dtype=float).reshape(2, 4, 6, 3)
    np.testing.assert_allclose(V.halve(a)[1, 1, 2], a[1, 2:4, 4:6].mean((0, 1)))
    assert V.halve(a[..., 0]).shape == (2, 2, 3)


def test_split_and_pick():
    pool, held = V.split(80)
    assert len(pool) == 64 and len(held) == 16 and not set(pool) & set(held)
    assert V.pick(pool, 8)[0] == pool[0] and V.pick(pool, 8)[-1] == pool[-1]
    assert len(set(V.pick(pool, 63))) == 63
    assert len(V.held_out_sample(V.split(320)[1])) == 16


def test_targets_follow_the_sim3():
    """Poses in a turned, moved and scaled world: the mapping finds the true targets and the scale."""
    rng = np.random.default_rng(1)
    T = np.stack([P.perturb(np.eye(4), rng.normal(size=3), rng.uniform(5, 40), rng.normal(size=3)) for _ in range(12)])
    s, R, t = 0.17, P.rotation([1, 2, 3], 70.0), np.array([3.0, -1.0, 0.5])
    moved = np.stack([G.apply_sim3_to_pose(s, R, t, x) for x in T])
    scale, got = V.map_targets(T[:8], moved[:8], T[8:])
    assert scale == pytest.approx(s)
    np.testing.assert_allclose(got, moved[8:], atol=1e-9)
    scores = V.pose_scores(T[:8], moved[:8])
    assert scores["rot_err_deg"] < 1e-5 and scores["ate_m"] < 1e-9 and scores["auc5"] == 1.0
