# SPDX-License-Identifier: Apache-2.0
"""Ground-position error budget (ours): focal length, camera height, pitch, pixel row, box rule and ground slope.

    python -m integrations.policy_api.cv.focal budget    # writes results/focal_budget.json
    python -m integrations.policy_api.cv.budget          # same

Propagates calibration and self-calibration uncertainty into flat-ground coordinates (X, Y) through ../geometry.py,
checks linear Jacobian propagation against 20,000-sample Monte Carlo draws, audits the Colab prototype bugs, and
measures box-center vs bottom-center bias on the labeled loader test frames in ../reference/labels.json.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np

from integrations.policy_api import geometry as geo
from integrations.policy_api import pins
from integrations.policy_api.cv import camera as cam
from integrations.policy_api.cv import common
from integrations.policy_api.cv import focal

WIDTH, HEIGHT_PX = 1280, 720
PROTOTYPE_F_PX = 640.0


def sloped_ground_forward(c: geo.Camera, v: float, slope_deg: float) -> float:
    """Forward distance Y (m) where pixel (cx, v) meets a ground plane Z = Y tan(slope) below (0, 0, h).

    With slope = 0 this equals geometry.pixel_to_ground(c, cx, v)[1]. An uphill slope of +alpha degrees shifts
    the denominator from sin(theta) + yn cos(theta) to sin(theta + alpha) + yn cos(theta + alpha).
    """
    alpha = math.radians(slope_deg)
    yn = (v - c.cy) / c.f
    denom = math.sin(c.pitch + alpha) + yn * math.cos(c.pitch + alpha)
    if denom <= 1e-9:
        return float("nan")
    return float(c.height * math.cos(alpha) * (math.cos(c.pitch) - yn * math.sin(c.pitch)) / denom)


def load_measured_priors() -> dict:
    """Read measured focal-length values and uncertainties from results/{focal_video,calib_sweep,calib_images}.json."""
    out = {
        "f_video_median_px": None,
        "f_video_shot4_median_px": None,
        "sigma_f_video_px": None,
        "sigma_f_board_sweep_px": None,
        "sigma_f_board_images_px": None,
        "sources": {},
    }
    fv_path = common.RESULTS / "focal_video.json"
    if fv_path.exists():
        fv = json.loads(fv_path.read_text())
        f_all = fv.get("f_all_median")
        if f_all is not None:
            out["f_video_median_px"] = float(f_all)
        shots = fv.get("shots", {})
        shot4 = shots.get("4")
        if shot4 and shot4.get("f_median") is not None:
            out["f_video_shot4_median_px"] = float(shot4["f_median"])
        # Empirical spread of accepted pairs across shots (half of p10..p90 divided by 1.2816 -> Gaussian 1-sigma).
        accepted_f = [r["f_f"] for r in fv.get("runs", [])
                      if r.get("masked") and r.get("region") == "full" and focal.accepted(r)]
        if len(accepted_f) >= 4:
            p10, p90 = np.percentile(accepted_f, (10, 90))
            out["sigma_f_video_px"] = float((p90 - p10) / (2.0 * 1.28155))
        elif shot4 and shot4.get("f_p10_p90"):
            p10, p90 = shot4["f_p10_p90"]
            out["sigma_f_video_px"] = float((p90 - p10) / (2.0 * 1.28155))
        out["sources"]["focal_video"] = "results/focal_video.json"

    cs_path = common.RESULTS / "calib_sweep.json"
    if cs_path.exists():
        cs = json.loads(cs_path.read_text())
        for cell in cs.get("cells", []):
            if cell.get("views") == 10 and abs(float(cell.get("noise_px", -1)) - 0.5) < 1e-9:
                med = cell.get("fx_abs_err", {}).get("median")
                if med is not None:
                    # Median absolute deviation of a zero-mean Gaussian is 0.6745 sigma.
                    out["sigma_f_board_sweep_px"] = float(med / 0.67449)
                break
        out["sources"]["calib_sweep"] = "results/calib_sweep.json"

    ci_path = common.RESULTS / "calib_images.json"
    if ci_path.exists():
        ci = json.loads(ci_path.read_text())
        for cell in ci.get("cells", []):
            if cell.get("views") == 10:
                med = cell.get("fx_abs_err", {}).get("median")
                if med is not None:
                    out["sigma_f_board_images_px"] = float(med / 0.67449)
                break
        out["sources"]["calib_images"] = "results/calib_images.json"
    return out


def prototype_audit(f_video: float | None) -> dict:
    """Audit the Colab prototype: sign error, non-square resize, and assumed 90 deg HFOV focal length."""
    px, py = 1027.1100463867188, 201.9834976196289
    proto_xy = cam.prototype_cell(px, py)
    corr_fwd_left = cam.corrected_cell(px, py)
    native = cam.Intrinsics(1000.0, 1000.0, 639.5, 359.5)
    resized = native.resized(1460.0 / WIDTH, 659.0 / HEIGHT_PX)
    out = {
        "colab_cell16_pixel": [px, py],
        "colab_image_size": [1460, 659],
        "prototype_right_forward_m": [float(proto_xy[0]), float(proto_xy[1])],
        "corrected_forward_left_m": [float(corr_fwd_left[0]), float(corr_fwd_left[1])],
        "sign_flipped": bool(proto_xy[1] < 0 and corr_fwd_left[0] > 0),
        "resize_aspect_fx_over_fy": float(resized.fx / resized.fy),
        "prototype_assumed_f_px": PROTOTYPE_F_PX,
        "prototype_assumed_hfov_deg": 90.0,
    }
    if f_video is not None and f_video > 0:
        hfov_est = 2.0 * math.degrees(math.atan((WIDTH / 2.0) / f_video))
        rows = (400, 500, 600, 650)
        comp = []
        c_proto = geo.Camera(PROTOTYPE_F_PX, WIDTH / 2.0, HEIGHT_PX / 2.0, 2.0, math.radians(10.0))
        c_est = geo.Camera(f_video, WIDTH / 2.0, HEIGHT_PX / 2.0, 2.0, math.radians(10.0))
        for v in rows:
            yp = float(geo.pixel_to_ground(c_proto, WIDTH / 2.0, v)[1])
            ye = float(geo.pixel_to_ground(c_est, WIDTH / 2.0, v)[1])
            comp.append({"row": v, "Y_assumed_640_m": yp, "Y_video_f_m": ye,
                         "bias_m": yp - ye, "rel_bias": (yp - ye) / ye if ye > 0 else None})
        out.update(video_f_median_px=f_video, video_hfov_deg=hfov_est,
                   focal_ratio_video_over_assumed=f_video / PROTOTYPE_F_PX,
                   focal_bias_at_10deg_2m=comp)
    return out


def calibration_tiers(f_nom: float, sigma_f_board: float, sigma_f_video: float,
                      sigma_f_assumed: float, mc_samples: int = 20000) -> list[dict]:
    """Compare board calibration, video self-calibration, and assumed intrinsics across pitches and rows."""
    tiers = (
        ("board_calibrated", sigma_f_board, 0.02, 0.25, 2.0),
        ("video_self_calibrated", sigma_f_video, 0.05, 1.0, 5.0),
        ("assumed_uncalibrated", sigma_f_assumed, 0.20, 3.0, 10.0),
    )
    rows_out = []
    for tier, sf, sh, sp, sv in tiers:
        for pitch_deg in (5.0, 10.0, 20.0, 30.0):
            for v in (450, 550, 650):
                eb = focal.error_budget(f_nom, sf, 2.0, sh, pitch_deg, sp, (WIDTH / 2.0, float(v)),
                                        sigma_v_px=sv, width=WIDTH, height_px=HEIGHT_PX)
                mc = focal.monte_carlo(f_nom, sf, 2.0, sh, pitch_deg, sp, (WIDTH / 2.0, float(v)),
                                       n=mc_samples, seed=int(100 * pitch_deg + v),
                                       sigma_v_px=sv, width=WIDTH, height_px=HEIGHT_PX)
                rows_out.append({"tier": tier, "f_px": f_nom, "height_m": 2.0, "pitch_deg": pitch_deg,
                                 "sigma_f_px": sf, "sigma_h_m": sh, "sigma_pitch_deg": sp, "sigma_v_px": sv,
                                 "budget": eb, "monte_carlo": mc})
    return rows_out


def row_profile(f_nom: float, sigma_f: float, height: float = 2.0, sigma_h: float = 0.05,
                pitch_deg: float = 10.0, sigma_pitch_deg: float = 1.0, sigma_v_px: float = 5.0,
                rows=(320, 360, 400, 450, 500, 550, 600, 650, 700), mc_samples: int = 20000) -> list[dict]:
    """Vertical profile of uncertainty shares across image rows at center column u = 640."""
    out = []
    for v in rows:
        eb = focal.error_budget(f_nom, sigma_f, height, sigma_h, pitch_deg, sigma_pitch_deg,
                                (WIDTH / 2.0, float(v)), sigma_v_px=sigma_v_px, width=WIDTH, height_px=HEIGHT_PX)
        mc = focal.monte_carlo(f_nom, sigma_f, height, sigma_h, pitch_deg, sigma_pitch_deg,
                               (WIDTH / 2.0, float(v)), n=mc_samples, seed=v,
                               sigma_v_px=sigma_v_px, width=WIDTH, height_px=HEIGHT_PX)
        out.append({"row": v, "budget": eb, "monte_carlo": mc})
    return out


def labeled_box_study(f_nom: float, sigma_f: float, height: float = 2.0, pitch_deg: float = 10.0,
                      sigma_h: float = 0.05, sigma_pitch_deg: float = 1.0, sigma_v_px: float = 5.0) -> dict:
    """Measure box-center vs bottom-center ground bias on the labeled loader frames in ../reference/labels.json."""
    labels_path = pins.HERE / "reference" / "labels.json"
    if not labels_path.exists():
        return {"available": False}
    data = json.loads(labels_path.read_text())
    c = geo.Camera(f_nom, WIDTH / 2.0, HEIGHT_PX / 2.0, height, math.radians(pitch_deg))
    per_obj: dict[str, list[dict]] = {}
    for frame in data.get("frames", []):
        if frame.get("source") != "loader" or not frame.get("boxes"):
            continue
        for obj_name, box_norm in frame["boxes"].items():
            box_px = (box_norm[0] * WIDTH / 1000.0, box_norm[1] * HEIGHT_PX / 1000.0,
                      box_norm[2] * WIDTH / 1000.0, box_norm[3] * HEIGHT_PX / 1000.0)
            uc, vc = cam.box_ground_points(box_px, "center")
            ub, vb = cam.box_ground_points(box_px, "bottom_center")
            yc = float(geo.pixel_to_ground(c, uc, vc)[1])
            yb = float(geo.pixel_to_ground(c, ub, vb)[1])
            if not (math.isfinite(yc) and math.isfinite(yb) and yb > 0):
                continue
            eb = focal.error_budget(f_nom, sigma_f, height, sigma_h, pitch_deg, sigma_pitch_deg,
                                    (ub, vb), sigma_v_px=sigma_v_px, width=WIDTH, height_px=HEIGHT_PX)
            per_obj.setdefault(obj_name, []).append({
                "frame": frame["frame"], "phase": frame.get("phase"),
                "center_px": [uc, vc], "bottom_px": [ub, vb],
                "Y_center_m": yc, "Y_bottom_m": yb,
                "center_minus_bottom_m": yc - yb, "rel_overest": (yc - yb) / yb,
                "sigma_Y_bottom_m": eb.get("sigma_Y_m"), "dominant_Y": eb.get("dominant_Y"),
            })
    summary = {}
    for obj_name, rows in sorted(per_obj.items()):
        summary[obj_name] = {
            "count": len(rows),
            "Y_bottom_m": common.quantiles([r["Y_bottom_m"] for r in rows]),
            "Y_center_m": common.quantiles([r["Y_center_m"] for r in rows]),
            "center_minus_bottom_m": common.quantiles([r["center_minus_bottom_m"] for r in rows]),
            "rel_overest": common.quantiles([r["rel_overest"] for r in rows]),
            "sigma_Y_bottom_m": common.quantiles([r["sigma_Y_bottom_m"] for r in rows if r["sigma_Y_bottom_m"] is not None]),
        }
    return {"available": True, "camera": {"f_px": f_nom, "height_m": height, "pitch_deg": pitch_deg},
            "summary": summary, "examples": {k: v[:3] for k, v in sorted(per_obj.items())}}


def slope_study(f_nom: float, height: float = 2.0, pitch_deg: float = 10.0,
                rows=(400, 500, 600, 650), slopes_deg=(-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)) -> list[dict]:
    """Range error from unmodeled ground slope alpha vs flat-ground assumption."""
    c = geo.Camera(f_nom, WIDTH / 2.0, HEIGHT_PX / 2.0, height, math.radians(pitch_deg))
    out = []
    for v in rows:
        y_flat = float(geo.pixel_to_ground(c, WIDTH / 2.0, v)[1])
        entries = []
        for s in slopes_deg:
            ys = sloped_ground_forward(c, float(v), s)
            err = ys - y_flat if math.isfinite(ys) else None
            entries.append({"slope_deg": s, "Y_sloped_m": ys if math.isfinite(ys) else None,
                            "flat_minus_sloped_m": (y_flat - ys) if math.isfinite(ys) else None,
                            "rel_err": ((y_flat - ys) / ys) if (math.isfinite(ys) and ys > 0) else None})
        out.append({"row": v, "Y_flat_m": y_flat, "slopes": entries})
    return out


def run(mc_samples: int = 20000) -> dict:
    """Compute the full ground-position error budget and return a JSON-ready dictionary."""
    t0 = time.time()
    priors = load_measured_priors()
    f_nom = priors["f_video_median_px"] or 1000.0
    sigma_f_board = priors["sigma_f_board_images_px"] or priors["sigma_f_board_sweep_px"] or 5.0
    sigma_f_video = priors["sigma_f_video_px"] or (0.05 * f_nom)
    sigma_f_assumed = abs(f_nom - PROTOTYPE_F_PX) if abs(f_nom - PROTOTYPE_F_PX) > 50.0 else 200.0
    out = {
        "image": [WIDTH, HEIGHT_PX],
        "priors": priors,
        "nominal_f_px": f_nom,
        "tier_sigmas_f_px": {"board_calibrated": sigma_f_board, "video_self_calibrated": sigma_f_video,
                             "assumed_uncalibrated": sigma_f_assumed},
        "prototype_audit": prototype_audit(priors["f_video_median_px"]),
        "row_profile_10deg_2m": row_profile(f_nom, sigma_f_video, height=2.0, sigma_h=0.05,
                                            pitch_deg=10.0, sigma_pitch_deg=1.0, sigma_v_px=5.0,
                                            mc_samples=mc_samples),
        "tiers": calibration_tiers(f_nom, sigma_f_board, sigma_f_video, sigma_f_assumed, mc_samples=mc_samples),
        "labeled_boxes": labeled_box_study(f_nom, sigma_f_video),
        "slope_study_10deg_2m": slope_study(f_nom),
        "seconds": round(time.time() - t0, 2),
        **common.provenance(),
    }
    return out


def main() -> None:
    res = run()
    path = common.write_result("focal_budget.json", res)
    print(f"[budget] wrote {path} in {res['seconds']} s")


if __name__ == "__main__":
    main()
