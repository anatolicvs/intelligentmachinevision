"""Pixel-centre rule: one known 3D point must land on the same pixel through every path of the chain.

The internal rule of the testbed is the OpenCV one (core/frames.py): the centre of pixel (0, 0) has the
coordinate (0, 0). COLMAP puts it at (0.5, 0.5) (https://colmap.github.io/cameras.html), and gsplat 1.5.3
samples pixel j at j + 0.5 (gsplat/cuda/csrc/RasterizeToPixels3DGSFwd.cu:62-63). The oracle is MuJoCo: the
fixture renders a small sphere at a known point, and the centroid of its segmentation mask is the pixel.

Paths: the ARKit capture bundle (capture -> poses.arkit cameras.json), a COLMAP model written from the oracle
(poses.colmap reads it), and a gsplat render of one Gaussian at the point (the K that recon.gsplat passes on).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

from real2sim2real.core import frames as F
from real2sim2real.plugins import colmap_bin as cb

REPO = Path(__file__).resolve().parents[2]
W, H, DEPTH, RADIUS = 640, 480, 0.3, 0.004
UV_TARGET = (201.27, 317.61)  # where the marker should land (OpenCV pixel coordinates); off-centre on purpose
TOL_PX = 0.1                  # the convention error is 0.5 px; the centroid of a 12 px disc is good to ~0.03 px


@pytest.fixture(scope="module")
def oracle():
    """MuJoCo render of a marker sphere; returns K, poses, the marker point and its mask centroid."""
    pytest.importorskip("mujoco")
    import mujoco
    from real2sim2real.fixtures import tabletop
    cap = tabletop.render(n_frames=1, width=W, height=H)
    K, T_wc = cap.K, cap.T_world_from_cam_zup[0]
    u, v = UV_TARGET
    Xc = np.array([(u - K[0, 2]) / K[0, 0] * DEPTH, (v - K[1, 2]) / K[1, 1] * DEPTH, DEPTH])
    X = T_wc[:3, :3] @ Xc + T_wc[:3, 3]
    xml = tabletop.scene_xml().replace(
        "</worldbody>", f'<geom name="marker" type="sphere" size="{RADIUS}" pos="{X[0]:.9f} {X[1]:.9f} {X[2]:.9f}" '
                        'contype="0" conaffinity="0" rgba="1 0 1 1"/></worldbody>')
    model = mujoco.MjModel.from_xml_string(xml)
    model.vis.quality.offsamples = 0  # no multisampling: each pixel is one sample at its centre
    data = mujoco.MjData(model)
    with mujoco.Renderer(model, H, W) as r:
        model.vis.global_.fovy = 54.4  # the fovy of tabletop.render
        seg = tabletop._render_at(r, model, data, T_wc, "seg")
    gid = model.geom("marker").id
    m = (seg[..., 0] == gid) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
    vv, uu = np.nonzero(m)
    assert m.sum() > 60, "marker not visible"
    return {"K": K, "T_wc": T_wc, "T_arkit_from_zup": cap.T_arkit_from_zup, "X": X, "image": cap.images[0],
            "centroid": np.array([uu.mean(), vv.mean()]), "pixels": int(m.sum())}


def test_fixture_K_follows_the_opencv_rule(oracle):
    uv, _ = F.project(oracle["K"], F.invert_rigid(oracle["T_wc"]), oracle["X"][None])
    assert np.abs(uv[0] - oracle["centroid"]).max() < TOL_PX


def test_arkit_bundle_path(oracle, tmp_path):
    from real2sim2real.core import capture as C
    from real2sim2real.plugins.poses import read_cameras, write_cameras
    T_aw = oracle["T_arkit_from_zup"] @ oracle["T_wc"]
    C.write(tmp_path / "capture", [oracle["image"]], oracle["K"], F.invert_rigid(T_aw)[None])
    cap = C.read(tmp_path / "capture")
    write_cameras(tmp_path / "cameras.json", cap, cap.camera_from_world, world="y_up", metric=True, source="arkit")
    cams = read_cameras(tmp_path / "cameras.json")
    X_arkit = oracle["T_arkit_from_zup"][:3, :3] @ oracle["X"] + oracle["T_arkit_from_zup"][:3, 3]
    uv, _ = F.project(cams["K"][0], cams["T_cw"][0], X_arkit[None])
    assert np.abs(uv[0] - oracle["centroid"]).max() < TOL_PX


def test_intrinsics_conversion_by_hand():
    K = F.intrinsics_matrix(500.0, 510.0, 319.5, 239.5)
    Kc = F.convert_intrinsics(K, "opencv", "colmap")
    assert np.allclose(Kc[:2, 2], [320.0, 240.0]) and np.allclose(Kc[[0, 1], [0, 1]], [500.0, 510.0])
    assert np.allclose(F.convert_intrinsics(Kc, "colmap", "opencv"), K)
    assert np.allclose(F.convert_intrinsics(np.stack([K, K]), "opencv", "gsplat")[:, :2, 2], [[320.0, 240.0]] * 2)
    with pytest.raises(ValueError):
        F.convert_intrinsics(K, "opencv", "nerf")


def write_oracle_model(oracle, folder: Path) -> None:
    """A COLMAP model of the oracle view, as COLMAP stores it: K with the pixel centre at 0.5."""
    K_colmap = oracle["K"].copy()
    K_colmap[:2, 2] += 0.5
    T_cw = F.invert_rigid(oracle["T_wc"])
    folder.mkdir(parents=True, exist_ok=True)
    cb.write_cameras(folder / "cameras.bin", [cb.Camera(1, "PINHOLE", W, H, K_colmap[[0, 1, 0, 1], [0, 1, 2, 2]])])
    cb.write_images(folder / "images.bin", [cb.Image(1, cb.rotmat_to_qvec(T_cw[:3, :3]), T_cw[:3, 3], 1, "Image_000001.jpg")])
    cb.write_points3d(folder / "points3D.bin", oracle["X"][None], np.array([[255, 0, 255]]))


def test_colmap_model_path_pure(oracle, tmp_path):
    """poses.colmap turns COLMAP intrinsics into the OpenCV rule of cameras.json."""
    from real2sim2real.plugins import poses_colmap as P
    write_oracle_model(oracle, tmp_path / "sparse")
    cam = cb.read_cameras(tmp_path / "sparse" / "cameras.bin")[1]
    img = cb.read_images(tmp_path / "sparse" / "images.bin")[0]
    fx, fy, cx, cy = cam.params
    T = np.hstack([cb.qvec_to_rotmat(img.qvec), np.asarray(img.tvec)[:, None]])
    index, T_cw, Ks = P.opencv_cameras([(img.name, T, cam.model, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]))],
                                       {"Image_000001.jpg": 0})
    uv, _ = F.project(Ks[0], T_cw[0], oracle["X"][None])
    assert index == [0]
    assert np.abs(uv[0] - oracle["centroid"]).max() < TOL_PX


def _env_python(name: str) -> str | None:
    from real2sim2real.core.registry import Registry
    py = Registry.load().envs[name].interpreter()
    return py if py and Path(py).exists() else None


def _run_in(name: str, code: str, args: dict) -> dict:
    py = _env_python(name)
    if py is None:
        pytest.skip(f"environment {name} is not installed")
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    p = subprocess.run([py, "-c", code, json.dumps(args)], capture_output=True, text=True, cwd=REPO, env=env, timeout=600)
    if p.returncode == 77:
        pytest.skip(p.stdout.strip() or "skipped in the subprocess")
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


PYCOLMAP_CODE = """
import json, sys
import numpy as np
import pycolmap
from real2sim2real.core import frames as F
from real2sim2real.plugins import poses_colmap as P
a = json.loads(sys.argv[1])
rec = pycolmap.Reconstruction(a["model"])
index, T_cw, Ks = P.cameras_from_reconstruction(rec, {"Image_000001.jpg": 0})
uv, _ = F.project(Ks[0], T_cw[0], np.array([a["X"]]))
print(json.dumps({"uv": uv[0].tolist(), "index": index}))
"""


def test_colmap_model_path_pycolmap(oracle, tmp_path):
    """The same model read by pycolmap, through the reader of the poses.colmap plugin."""
    write_oracle_model(oracle, tmp_path / "sparse")
    out = _run_in("gsplat", PYCOLMAP_CODE, {"model": str(tmp_path / "sparse"), "X": oracle["X"].tolist()})
    assert out["index"] == [0]
    assert np.abs(np.array(out["uv"]) - oracle["centroid"]).max() < TOL_PX


GSPLAT_CODE = """
import json, sys
import numpy as np
import torch
if not torch.cuda.is_available():
    print("no CUDA device"); sys.exit(77)
from gsplat import rasterization
from real2sim2real.plugins import recon_gsplat as R
a = json.loads(sys.argv[1])
dev = torch.device("cuda")
t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=dev)
K = R.gsplat_intrinsics(np.array(a["K"]))
_, alpha, _ = rasterization(t([a["X"]]), t([[1, 0, 0, 0]]), t([[a["sigma"]] * 3]), t([1.0]), t([[1.0, 1.0, 1.0]]),
                            t(np.array(a["T_cw"])[None]), t(K[None]), a["W"], a["H"], packed=False)
A = alpha[0, ..., 0].cpu().numpy().astype(np.float64)
v, u = np.mgrid[0:A.shape[0], 0:A.shape[1]]
print(json.dumps({"uv": [float((A * u).sum() / A.sum()), float((A * v).sum() / A.sum())], "mass": float(A.sum())}))
"""


def test_gsplat_render_path(oracle):
    """One Gaussian at the marker point, rendered with the K that recon.gsplat gives the rasterizer."""
    out = _run_in("gsplat", GSPLAT_CODE, {"X": oracle["X"].tolist(), "K": oracle["K"].tolist(), "sigma": 0.0015,
                                          "T_cw": F.invert_rigid(oracle["T_wc"]).tolist(), "W": W, "H": H})
    assert out["mass"] > 5
    assert np.abs(np.array(out["uv"]) - oracle["centroid"]).max() < TOL_PX


def test_colmap_thread_count_has_a_limit(monkeypatch):
    from real2sim2real.plugins import poses_colmap
    monkeypatch.setattr(poses_colmap.os, "sched_getaffinity", lambda _: set(range(256)))
    assert poses_colmap.thread_count({}) == poses_colmap.MAX_THREADS == 16
    monkeypatch.setattr(poses_colmap.os, "sched_getaffinity", lambda _: {0, 1})
    assert poses_colmap.thread_count({}) == 2
    assert poses_colmap.thread_count({"num_threads": 5}) == 5
