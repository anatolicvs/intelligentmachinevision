"""core/gaussian_data.py: one splat form from a 3DGRUT checkpoint, a gsplat PLY and an npz; the viewer camera helpers."""
import math

import numpy as np
import pytest

from real2sim2real.core import gaussian_data as GD


def fake_checkpoint(n=50, deg=3, seed=0):
    """A dict with the keys and layouts of threedgrut/model/model.py:120-145 (features coefficient-major)."""
    torch = pytest.importorskip("torch")
    omegaconf = pytest.importorskip("omegaconf")
    rng = np.random.default_rng(seed)
    k = (deg + 1) ** 2 - 1
    t = lambda a: torch.nn.Parameter(torch.as_tensor(a, dtype=torch.float32))  # noqa: E731
    conf = omegaconf.OmegaConf.create({"render": {"method": "3dgut", "particle_kernel_degree": 2,
                                                  "particle_kernel_min_response": 0.0113, "min_transmittance": 1e-4},
                                       "model": {"density_activation": "sigmoid", "scale_activation": "exp"}})
    arrays = {"positions": rng.normal(size=(n, 3)), "rotation": rng.normal(size=(n, 4)),
              "scale": rng.uniform(-6, -2, (n, 3)), "density": rng.normal(size=(n, 1)),
              "features_albedo": rng.normal(size=(n, 3)), "features_specular": rng.normal(size=(n, 3 * k))}
    ck = {key: t(v) for key, v in arrays.items()}
    ck.update(n_active_features=deg, max_n_features=deg, global_step=7000, config=conf)
    return ck, arrays


def test_checkpoint_reader_keeps_raw_values_and_sh_order(tmp_path):
    torch = pytest.importorskip("torch")
    ck, a = fake_checkpoint()
    torch.save(ck, tmp_path / "ckpt_last.pt")
    g = GD.load(tmp_path / "ckpt_last.pt")
    n = len(a["positions"])
    assert g.sh_degree == 3 and g.kernel_degree == 2 and g.meta["method"] == "3dgut"
    assert np.allclose(g.means, a["positions"]) and np.allclose(g.quats_wxyz, a["rotation"])
    assert np.allclose(g.log_scales, a["scale"]) and np.allclose(g.opacity_logits, a["density"][:, 0])
    assert np.allclose(g.sh[:, 0], a["features_albedo"])
    # 3DGRUT stores the higher bands coefficient-major: [c1 r g b, c2 r g b, ...] (ply_exporter.py:73-75).
    assert np.allclose(g.sh[:, 1:].reshape(n, -1), a["features_specular"])
    # Through the INRIA PLY (channel-major on disk) and back.
    GD.write_ply(tmp_path / "s.ply", g)
    assert np.allclose(GD.read_ply(tmp_path / "s.ply").sh, g.sh)
    GD.save_npz(tmp_path / "s.npz", g)
    assert np.array_equal(GD.load(tmp_path / "s.npz").sh, g.sh)


def test_activations():
    g = GD.GaussianData(np.zeros((1, 3), np.float32), np.array([[2.0, 0, 0, 0]], np.float32),
                        np.log(np.array([[0.1, 0.2, 0.3]], np.float32)), np.zeros(1, np.float32),
                        np.zeros((1, 1, 3), np.float32), sh_degree=0)
    assert np.allclose(g.unit_quats(), [[1, 0, 0, 0]]) and np.allclose(g.scales(), [[0.1, 0.2, 0.3]])
    assert np.allclose(g.opacities(), [0.5]) and np.allclose(g.base_rgb(), [[0.5, 0.5, 0.5]])


def test_viewer_camera_helpers():
    pytest.importorskip("viser")
    from real2sim2real.plugins.export_isaac import quat_wxyz_from_matrix
    from real2sim2real.tools.view_splat import camera_to_world, intrinsics_from_fov
    rng = np.random.default_rng(1)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    T = camera_to_world(q, [1.0, 2.0, 3.0])
    assert np.allclose(quat_wxyz_from_matrix(T[:3, :3]) * np.sign(q[0]), q * np.sign(q[0]))
    K = intrinsics_from_fov(math.radians(60.0), 640, 480)
    # The top image edge (K coordinate 0 in the gsplat convention) lies half the vertical field of view off axis.
    assert np.isclose(math.atan(K[1, 2] / K[1, 1]), math.radians(30.0))
