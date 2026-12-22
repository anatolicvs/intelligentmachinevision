"""The Polycam importer against a Polycam-layout folder written from the synthetic truth."""
import json
import os

import numpy as np
from PIL import Image

from real2sim2real.core import capture as C
from real2sim2real.core import dispatch
from real2sim2real.core import frames as F
from real2sim2real.core.bundle import SceneBundle

os.environ.setdefault("MUJOCO_GL", "egl")


def _write_polycam(root, cap):
    """Polycam raw layout: OpenGL camera axes, +Y-up world, t_rc = row r, column c of world_from_camera."""
    kf = root / "keyframes"
    for sub in ("corrected_images", "corrected_cameras", "depth"):
        (kf / sub).mkdir(parents=True)
    T_wc_cv = F.invert_rigid(cap.camera_from_world)
    for i in range(cap.n):
        stem = f"{1000 + 37 * i}"  # Polycam names frames by time stamp
        Image.open(cap.image_paths[i]).save(kf / "corrected_images" / f"{stem}.jpg")
        Image.open(cap.depth_paths[i]).save(kf / "depth" / f"{stem}.png")
        T_gl = T_wc_cv[i] @ np.diag([1.0, -1.0, -1.0, 1.0])  # independent: flip y and z of the camera
        cam = {"fx": cap.K[i, 0, 0], "fy": cap.K[i, 1, 1], "cx": cap.K[i, 0, 2], "cy": cap.K[i, 1, 2],
               "width": cap.width, "height": cap.height, "blur_score": 50.0 if i != 2 else 5.0}
        cam.update({f"t_{r}{c}": float(T_gl[r, c]) for r in range(3) for c in range(4)})
        (kf / "corrected_cameras" / f"{stem}.json").write_text(json.dumps(cam))


def test_polycam_import_reproduces_the_arkit_bundle(tmp_path):
    ref = SceneBundle(tmp_path / "ref").create()
    dispatch.run(ref, "capture.synthetic", {"n_frames": 6, "width": 160, "height": 120})
    cap = C.read(ref.capture_dir)
    _write_polycam(tmp_path / "poly", cap)
    b = SceneBundle(tmp_path / "imp").create()
    res = dispatch.run(b, "capture.polycam", {"path": str(tmp_path / "poly"), "min_blur_score": 10.0})
    assert res["frames"] == 5 and res["skipped_blur"] == 1 and res["depth"]
    imp = C.read(b.capture_dir)
    keep = [0, 1, 3, 4, 5]
    assert np.allclose(imp.camera_from_world, cap.camera_from_world[keep], atol=1e-6)
    assert np.allclose(imp.K, cap.K[keep])
    assert np.array_equal(np.asarray(Image.open(imp.depth_paths[0])), np.asarray(Image.open(cap.depth_paths[0])))
