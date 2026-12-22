"""Pieces of the SpAItial benchmark that run without network or GPU: EXIF times, the iPhone sensor
frame, upright turns for the depth network, raw SPZ arrays and the COLMAP binary readers."""
import datetime as dt
import struct

import numpy as np
import pytest
from PIL import Image

from real2sim2real.core import capture as C
from real2sim2real.experiments import spaitial_bench as B
from real2sim2real.plugins.metric_mono import upright_turns


def _proj(K, T, P):
    c = P @ T[:3, :3].T + T[:3, 3]
    return np.stack([K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]], 1)


def test_exif_capture_times_in_first_64_kib(tmp_path):
    t = [dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=0.25 * k) for k in range(3)]
    K = np.array([[300.0, 0, 150], [0, 300, 200], [0, 0, 1]])
    C.write(tmp_path / "b", [np.zeros((400, 300, 3), np.uint8)] * 3, K, timestamps=t, orientation=None)
    for k in range(3):
        p = tmp_path / "b" / "images" / f"Image_{k + 1:06d}.jpg"
        exif = Image.open(p).getexif()
        ifd = exif.get_ifd(0x8769)
        assert exif.get(0x0112) == 1
        assert ifd[0x9003] == "2024:01:01 00:00:00" and ifd[0x9291] == f"{250 * k:03d}" and ifd[0x9011] == "+00:00"
        assert b"2024:01:01 00:00:00" in p.read_bytes()[:65536]
    assert not (tmp_path / "b" / "cameras" / "orientation.json").exists()
    with pytest.raises(ValueError):
        C.write(tmp_path / "c", [np.zeros((40, 30, 3), np.uint8)] * 2, K, timestamps=[t[1], t[0]])


def test_sensor_frame_projects_like_the_upright_frame():
    rng = np.random.default_rng(0)
    w, h = 144, 192
    K = np.array([[130.0, 0, 71.3], [0, 131.0, 95.1], [0, 0, 1]])
    T = np.eye(4)
    T[:3, 3] = [0.1, -0.2, 0.3]
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    S, Ks, Ts = B.sensor_frame(img, K, T)
    assert S.shape == (w, h, 3)
    P = rng.uniform([-1, -1, 2], [1, 1, 4], (200, 3))
    pu, ps = _proj(K, T, P), _proj(Ks, Ts, P)
    assert np.abs(pu[:, 0] - (w - 1 - ps[:, 1])).max() < 1e-9 and np.abs(pu[:, 1] - ps[:, 0]).max() < 1e-9
    assert (S[12, 45] == img[45, w - 1 - 12]).all()
    assert np.isclose(np.linalg.det(Ts[:3, :3]), 1.0)
    # World +Y up (camera +y points down in the upright frame): the API hold vote says portrait.
    T_up = np.eye(4)
    T_up[:3, :3] = np.diag([1.0, -1.0, -1.0])
    M = B.sensor_frame(img, K, T_up)[2]
    assert abs(M[0, 1]) >= abs(M[1, 1])


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_upright_turns_undo_a_quarter_turn(k):
    up = np.array([0.0, 1.0, 0.0])
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])  # upright camera, looking along -Z
    Rq = np.eye(4)
    for _ in range(k):  # one counter-clockwise quarter turn of the image: x' = y, y' = -x
        Rq = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]) @ Rq
    turned = Rq @ T
    assert (upright_turns(turned[None], up)[0] + k) % 4 == 0


def test_spz_raw_arrays_keep_the_stored_axes(tmp_path):
    pytest.importorskip("spz")
    from real2sim2real.core import splat_io
    from real2sim2real.plugins.recon_gsplat import save_ply
    rng = np.random.default_rng(1)
    n = 200
    means = rng.uniform(-1, 1, (n, 3)).astype(np.float32)
    params = {"means": means, "quats": np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
              "scales": np.full((n, 3), -4.0, np.float32), "opacities": np.zeros(n, np.float32),
              "sh0": rng.uniform(-1, 1, (n, 1, 3)).astype(np.float32), "shN": np.zeros((n, 15, 3), np.float32)}
    save_ply(tmp_path / "s.ply", params)
    splat_io.ply_to_spz(tmp_path / "s.ply", tmp_path / "s.spz")  # packed from RFU: stored as RUB
    info = splat_io.spz_to_npz(tmp_path / "s.spz", tmp_path / "s.npz")
    a = np.load(tmp_path / "s.npz")
    assert info["points"] == n and a["shN"].shape == (n, 15, 3) and a["quats"].shape == (n, 4)
    rub = np.stack([means[:, 0], means[:, 2], -means[:, 1]], 1)  # RFU (x, y, z) -> RUB (x, z, -y)
    assert np.abs(a["means"] - rub).max() < 2.5e-4
    # An axis change C turns each Gaussian too (R' = C R): the identity becomes C. Quaternion w x y z.
    w, x, y, z = a["quats"][0]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    assert np.allclose(R, [[1, 0, 0], [0, 0, 1], [0, -1, 0]], atol=1e-2)


def test_colmap_binary_readers(tmp_path):
    cam = struct.pack("<Q", 1) + struct.pack("<iiQQ", 7, 1, 640, 480) + struct.pack("<4d", 500, 501, 320, 240)
    (tmp_path / "cameras.bin").write_bytes(cam)
    q = np.array([np.cos(0.2), 0, np.sin(0.2), 0])  # 0.4 rad about y
    img = (struct.pack("<Q", 1) + struct.pack("<i", 3) + struct.pack("<4d", *q) + struct.pack("<3d", 1, 2, 3)
           + struct.pack("<i", 7) + b"a_DSC0001.jpg\0" + struct.pack("<Q", 2) + b"\0" * 48)
    (tmp_path / "images.bin").write_bytes(img)
    assert B.read_colmap_cameras(tmp_path / "cameras.bin") == {7: (1, 640, 480, (500.0, 501.0, 320.0, 240.0))}
    T, cid = B.read_colmap_images(tmp_path / "images.bin")["a_DSC0001.jpg"]
    c, s = np.cos(0.4), np.sin(0.4)
    assert cid == 7 and np.allclose(T[:3, :3], [[c, 0, s], [0, 1, 0], [-s, 0, c]]) and np.allclose(T[:3, 3], [1, 2, 3])
