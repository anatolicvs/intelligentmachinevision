"""AnySplat model checks on a GPU with bfloat16 (Ampere or newer). Needs the weights in HF_HOME.

* the own renderer of background.py gives the same image as the upstream decoder, except at a few pixels.
  Smoke job 26187646 found single pixels with a colour difference of 0.077 although the median difference was
  1e-7. The test measures how many pixels change when only K moves by one float32 step (1 ulp) in the upstream
  renderer: the alpha cut-off (1/255), the radius clip and the depth sort are thresholds, so such a step can
  switch one Gaussian on or off at a pixel. The own renderer must not differ at more pixels than that;
* the covariance from (scales, quaternions x y z w -> w x y z) equals the upstream covariance, so the
  post-optimisation start of gsplat_fit.py is the same scene;
* the predicted principal point is the image centre (upstream pose_enc.py:119-125);
* the first predicted camera is near the world origin. The camera head predicts it; no upstream line sets it
  to the identity (anysplat.py:413-431 and :566-575). Smoke job 26187646 measured 2.6 degrees on orbit_tex_s0.
  The values go to the junit XML (record_property).
"""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8):
    pytest.skip("needs a CUDA GPU with bfloat16 (compute capability 8 or newer)", allow_module_level=True)

from integrations.anysplat import background as B  # noqa: E402
from integrations.anysplat import gsplat_fit as GF  # noqa: E402
from integrations.anysplat import upstream as U  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    model, info = U.load_model("cuda")
    rng = np.random.default_rng(0)
    scene_npz = os.environ.get("ANYSPLAT_TEST_SCENE")
    if scene_npz:
        rgb = np.load(scene_npz)["rgb"][[0, 6, 12, 18]]
    else:  # smooth random images: enough to exercise the code
        import cv2
        rgb = np.stack([cv2.resize(rng.integers(0, 255, (12, 12, 3)).astype(np.uint8), (448, 448)) for _ in range(4)])
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div(255).cuda()
    return model, info, U.reconstruct(model, x), rgb


def test_weights_complete(setup):
    _, info, _, _ = setup
    assert info["missing_keys"] == 0 and info["unexpected_keys"] == 0


def _changed(a, b, tol=1e-3):
    d = np.abs(a - b)
    d = d.max(-1) if d.ndim == 4 else d
    return float((d > tol).mean()), float(d.max()), float(np.median(d))


def test_own_render_matches_upstream_decoder(setup, record_property):
    model, _, rec, rgb = setup
    g = rec.gaussians
    sc = B.AnySplatScene({"means": g.means[0].float(), "covars": g.covariances[0].float(),
                          "opacities": g.opacities[0].float(), "sh": g.harmonics[0].permute(0, 2, 1).float()},
                         rec.T_wc, rec.K, 448)
    col_u, dep_u, alp_u = U.render(model, g, rec.T_wc, rec.K, 448, 448)
    col_u = col_u.permute(0, 2, 3, 1).cpu().numpy()
    rgb, dep, alp = sc.render(rec.T_wc, rec.K, 448, 448)
    K1 = np.nextafter(rec.K.astype(np.float32), np.float32(np.inf)).astype(np.float64)  # fx, fy, cx, cy + 1 ulp
    K1[:, 2, 2] = 1.0
    col_1 = U.render(model, g, rec.T_wc, K1, 448, 448)[0].permute(0, 2, 3, 1).cpu().numpy()
    own, ulp = _changed(rgb, col_u), _changed(col_1, col_u)
    a_own = _changed(alp, alp_u.cpu().numpy())
    for name, v in (("own_vs_upstream", own), ("ulp_vs_upstream", ulp), ("alpha_own_vs_upstream", a_own)):
        record_property(name, {"share_over_1e-3": v[0], "max": v[1], "median": v[2]})
    assert own[2] < 1e-5  # the bulk of the pixels is equal
    assert own[0] <= max(2 * ulp[0], 1e-4)  # not more changed pixels than a 1-ulp camera step makes
    assert a_own[0] <= max(2 * ulp[0], 1e-4)


def test_covariance_from_scales_and_quaternions(setup):
    _, _, rec, _ = setup
    init = GF.init_from_anysplat(rec.gaussians, min_opacity=0.0)
    q = torch.as_tensor(init["quats"])  # w x y z
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)
    S = torch.diag_embed(torch.exp(torch.as_tensor(init["scales"])))
    C = R @ S @ S @ R.transpose(1, 2)
    ref = rec.gaussians.covariances[0].float().cpu()
    keep = rec.gaussians.opacities[0].float().cpu() >= 0.0
    assert torch.allclose(C, ref[keep], rtol=1e-3, atol=1e-9)


def test_principal_point_is_centre_and_first_camera_near_origin(setup, record_property):
    _, _, rec, _ = setup
    assert np.allclose(rec.K[:, 0, 2], 224.0, atol=1e-3) and np.allclose(rec.K[:, 1, 2], 224.0, atol=1e-3)
    R0, t0 = rec.T_wc[0, :3, :3], rec.T_wc[0, :3, 3]
    rot = float(np.degrees(np.arccos(np.clip((np.trace(R0) - 1) / 2, -1, 1))))
    spread = float(np.median(np.linalg.norm(rec.T_wc[1:, :3, 3] - t0, axis=1)))
    record_property("first_cam_rot_deg", rot)
    record_property("first_cam_trans_over_spread", float(np.linalg.norm(t0)) / max(spread, 1e-12))
    assert rot < 10.0 and np.linalg.norm(t0) < 0.25 * spread  # predicted gauge, not an exact identity
