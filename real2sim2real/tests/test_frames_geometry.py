"""Frames and geometry against independent constructions."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from real2sim2real.core import frames as F
from real2sim2real.core import geometry as G


@pytest.mark.parametrize("src", F.WORLD_CONVENTIONS)
@pytest.mark.parametrize("dst", F.WORLD_CONVENTIONS)
def test_world_rotations_are_proper_and_compose(src, dst):
    R = F.world_rotation(src, dst)
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)
    for mid in F.WORLD_CONVENTIONS:
        assert np.allclose(F.world_rotation(mid, dst) @ F.world_rotation(src, mid), R)


def test_up_and_forward_axes_by_hand():
    # y_up (glTF, ARKit): up is +y, the viewer side is +z.
    assert np.allclose(F.convert_points([0, 1, 0], "y_up", "z_up"), [0, 0, 1])
    assert np.allclose(F.convert_points([0, 0, 1], "y_up", "z_up"), [0, -1, 0])
    # opencv_rdf: up is -y, forward is +z.
    assert np.allclose(F.convert_points([0, -1, 0], "opencv_rdf", "z_up"), [0, 0, 1])
    assert np.allclose(F.convert_points([0, 0, 1], "opencv_rdf", "z_up"), [0, 1, 0])
    # SpAItial documents the viewer frame (+Y up) as (x, -y, -z) of the .spz frame (OpenCV RDF).
    assert np.allclose(F.world_rotation("opencv_rdf", "y_up"), np.diag([1, -1, -1]))


def test_opengl_pose_to_opencv_sees_the_same_target():
    eye, target = np.array([1.0, -2.0, 1.5]), np.array([0.2, 0.3, 0.4])
    # OpenGL camera built by hand: it looks along its -z, its +y points up in the image.
    back = (eye - target) / np.linalg.norm(eye - target)
    right = np.cross([0, 0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    T_gl = F.homogeneous(np.stack([right, up, back], axis=1), eye)
    T_cv = F.convert_world_from_camera(T_gl, cam_src="opengl", cam_dst="opencv")
    assert np.allclose(T_cv, F.look_at_opencv(eye, target))
    K = F.intrinsics_matrix(500, 500, 320, 240)
    uv, z = F.project(K, F.invert_rigid(T_cv), np.array([target, target + 0.1 * up]))
    assert np.allclose(uv[0], [320, 240]) and z[0] > 0
    assert uv[1, 1] < 240  # a point above the target is higher in the image (smaller v)


def test_world_change_moves_centres_and_keeps_rays():
    rng = np.random.default_rng(0)
    T = F.homogeneous(Rotation.random(random_state=1).as_matrix(), rng.normal(size=3))
    P = rng.normal(size=(5, 3)) + T[:3, 3] + 3 * T[:3, 2]
    K = F.intrinsics_matrix(400, 410, 300, 200)
    uv_a, _ = F.project(K, F.invert_rigid(T), P)
    T2 = F.convert_world_from_camera(T, world_src="y_up", world_dst="z_up")
    uv_b, _ = F.project(K, F.invert_rigid(T2), F.convert_points(P, "y_up", "z_up"))
    assert np.allclose(uv_a, uv_b)


def test_scale_intrinsics_matches_resized_pixels():
    K = F.intrinsics_matrix(600, 580, 319.5, 239.5)
    T = F.look_at_opencv([0, -1, 0.5], [0, 0, 0.2])
    P = np.array([[0.1, 0.05, 0.25], [-0.2, 0.1, 0.1]])
    uv, _ = F.project(K, F.invert_rigid(T), P)
    uv2, _ = F.project(F.scale_intrinsics(K, 0.5, 0.25), F.invert_rigid(T), P)
    assert np.allclose(uv2, (uv + 0.5) * [0.5, 0.25] - 0.5)


def test_mujoco_camera_axis_projects_to_centre():
    import mujoco
    xml = """<mujoco><worldbody>
      <camera name="c" pos="0.5 -1 0.8" xyaxes="1 0.3 0 -0.2 0.4 1"/>
    </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    T = F.mujoco_camera_to_opencv(d.cam_xpos[0], d.cam_xmat[0])
    xmat = d.cam_xmat[0].reshape(3, 3)
    ahead = d.cam_xpos[0] - 2.0 * xmat[:, 2]  # MuJoCo cameras look along their -z
    above = ahead + 0.1 * xmat[:, 1]
    uv, z = F.project(F.intrinsics_matrix(100, 100, 50, 50), F.invert_rigid(T), np.array([ahead, above]))
    assert np.allclose(uv[0], [50, 50]) and np.isclose(z[0], 2.0) and uv[1, 1] < 50


def _random_sim3(seed):
    rng = np.random.default_rng(seed)
    return G.Sim3(float(rng.uniform(0.1, 10)), Rotation.random(random_state=seed).as_matrix(), rng.normal(size=3))


def test_umeyama_recovers_exact_similarity():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 3))
    S = _random_sim3(4)
    est = G.umeyama(X, S.apply(X))
    assert np.isclose(est.s, S.s) and np.allclose(est.R, S.R) and np.allclose(est.t, S.t)
    assert np.allclose(G.Sim3.from_matrix(S.matrix()).matrix(), S.matrix())
    assert np.allclose(S.inverse().apply(S.apply(X)), X)


def test_umeyama_rejects_collinear_points():
    X = np.outer(np.linspace(0, 1, 10), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        G.umeyama(X, X)


def test_trajectory_alignment_reports_metric_residuals():
    rng = np.random.default_rng(5)
    n = 40
    T_ref = np.stack([F.homogeneous(Rotation.random(random_state=i).as_matrix(), rng.normal(size=3)) for i in range(n)])
    S = _random_sim3(6)
    T_src = S.inverse().apply_to_poses(T_ref)
    noise_m = 0.01
    T_src[:, :3, 3] += S.inverse().s * rng.normal(scale=noise_m, size=(n, 3))
    al = G.align_trajectories(T_src, T_ref)
    assert abs(al.sim3.s - S.s) / S.s < 0.01
    assert 0.5 * noise_m * np.sqrt(3) < al.rmse_m < 1.5 * noise_m * np.sqrt(3)
    assert al.rotation_rmse_deg < 0.5


def test_gravity_alignment_maps_up_to_z():
    for up in ([0.1, 0.2, 0.97], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [0.3, -0.9, 0.1]):
        R = G.gravity_alignment(up)
        assert np.allclose(R @ (np.array(up) / np.linalg.norm(up)), [0, 0, 1])
        assert np.isclose(np.linalg.det(R), 1.0)


def test_ransac_plane_finds_tilted_floor_among_clutter():
    rng = np.random.default_rng(7)
    n_true = np.array([np.sin(np.radians(5)), 0.0, np.cos(np.radians(5))])
    a = np.cross(n_true, [0, 1, 0]); a /= np.linalg.norm(a)
    b = np.cross(n_true, a)
    floor = rng.uniform(-2, 2, size=(800, 1)) * a + rng.uniform(-2, 2, size=(800, 1)) * b - 0.3 * n_true
    floor += rng.normal(scale=0.003, size=floor.shape)
    clutter = rng.uniform([-2, -2, -0.2], [2, 2, 1.5], size=(600, 3))
    n, d, inl = G.ransac_plane(np.vstack([floor, clutter]), up=[0, 0, 1], thresh=0.01)
    assert np.degrees(np.arccos(n @ n_true)) < 0.5 and abs(d - 0.3) < 0.005
    assert inl[:800].mean() > 0.95 and inl[800:].mean() < 0.05
