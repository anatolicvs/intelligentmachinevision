"""All measured numbers of the ViPE lesson. Writes results/results.json. Own code.

    PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m integrations.vipe.experiments [--workers 8]

Experiments:
  camera       pinhole and unified camera model, focal length and field of view
  sampson      the Sampson error of Eq. 7 against a wrong focal length
  ba           the small bundle adjustment: focal length, poses, scale; variants of the ViPE design
  yaw          which camera motion reveals the focal length
  dynamic      a box that moves with the camera: no mask, a robust kernel, a mask
  depth_align  Eq. 6: scale and offset of a relative depth map, the mask, the momentum
  lift         a hand track to a 3D trajectory, with and without camera poses and metric depth
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from integrations.vipe import ba, camera, depth_align, lift, metrics  # noqa: E402
from integrations.vipe import scene as sc  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "results.json"
FOCAL_INIT_FACTOR = 1.2  # first guess 20 % too long, a typical single-image calibration error


# --------------------------------------------------------------------------------------------- camera


def exp_camera() -> dict:
    cfg = sc.Config()
    s = sc.make_scene(cfg)
    P = camera.unproject(s.uv, s.disp[0], cfg.focal, s.cx, s.cy)
    round_trip = float(np.max(np.abs(camera.project(P, cfg.focal, s.cx, s.cy) - s.uv)))
    pin = camera.project(P, cfg.focal, s.cx, s.cy)
    uni0 = camera.project_unified(P, cfg.focal, 0.0, s.cx, s.cy)
    angles = np.radians(np.linspace(0.0, 45.0, 10))
    rays = np.stack([np.sin(angles), np.zeros_like(angles), np.cos(angles)], 1)
    shift = camera.project(rays, cfg.focal, 0, 0)[:, 0] - camera.project_unified(rays, cfg.focal, 0.5, 0, 0)[:, 0]
    return {
        "image": [cfg.width, cfg.height],
        "focal_px": cfg.focal,
        "vfov_deg": float(np.degrees(camera.focal_to_fov(cfg.focal, cfg.height))),
        "hfov_deg": float(np.degrees(camera.focal_to_fov(cfg.focal, cfg.width))),
        "project_unproject_max_px": round_trip,
        "unified_alpha0_vs_pinhole_max_px": float(np.max(np.abs(pin - uni0))),
        "unified_alpha05_shift_px_at_deg": {f"{d:.0f}": float(v) for d, v in zip(np.degrees(angles)[[3, 6, 9]], shift[[3, 6, 9]])},
        "focal_for_vfov60_at_1088_px": camera.fov_to_focal(np.radians(60.0), 1088.0),
    }


# -------------------------------------------------------------------------------------------- sampson


def exp_sampson() -> dict:
    cfg = sc.Config()
    s = sc.make_scene(cfg)
    factors = np.round(np.linspace(0.7, 1.3, 13), 3)
    clean, noisy = [], []
    for k in factors:
        e_clean, e_noisy = [], []
        for e, (i, j) in enumerate(s.edges):
            R_ji, t_ji = camera.relative(s.R[i], s.t[i], s.R[j], s.t[j])
            F = metrics.fundamental(k * cfg.focal, s.cx, s.cy, R_ji, t_ji)
            ok = s.weight[e] > 0
            e_clean.append(metrics.sampson(s.uv[ok], s.true_target[e][ok], F))
            e_noisy.append(metrics.sampson(s.uv[ok], s.target[e][ok], F))
        clean.append(float(np.mean(np.concatenate(e_clean))))
        noisy.append(float(np.mean(np.concatenate(e_noisy))))
    return {"focal_factor": factors.tolist(), "sampson_px_clean": clean, "sampson_px_noisy": noisy, "flow_noise_px": cfg.flow_noise}


# ------------------------------------------------------------------------------------------------- BA


def _summary(s: sc.Scene, out: ba.RunResult, seconds: float) -> dict:
    cfg = s.cfg
    err = metrics.pose_errors(out.state.R, out.state.t, s.R, s.t)
    err.update(
        {
            "focal_init": out.focal_init,
            "focal_final": out.state.f,
            "focal_err_pct": 100.0 * (out.state.f / cfg.focal - 1.0),
            "focal_err_vfov_deg": metrics.focal_error_deg(out.state.f, cfg.focal, cfg.height),
            "cost_first": out.cost_history[0],
            "cost_last": out.cost_history[-1],
            "seconds": seconds,
        }
    )
    return err


def _job(args: tuple) -> dict:
    """One bundle adjustment; picklable for the worker pool."""
    cfg_kwargs, run_kwargs, keep_history = args
    s = sc.make_scene(sc.Config(**cfg_kwargs))
    t0 = time.time()
    out = ba.run(s, focal_init=FOCAL_INIT_FACTOR * s.cfg.focal * run_kwargs.pop("focal_factor", 1.0), **run_kwargs)
    res = _summary(s, out, time.time() - t0)
    if keep_history:
        res["history"] = {"focal": out.focal_history, "cost": out.cost_history}
    return res


VARIANTS = {
    "vipe": {},
    "no_prior_update": {"update_prior": False},
    "fixed_focal": {"optimize_focal": False},
    "no_prior": {"use_prior": False},
    "focal_guess_short": {"focal_factor": 0.8 / 1.2},
}


def _mean_table(rows: list[dict], keys: tuple[str, ...]) -> dict:
    return {k: {"mean": float(np.mean([r[k] for r in rows])), "min": float(np.min([r[k] for r in rows])),
                "max": float(np.max([r[k] for r in rows]))} for k in keys}


KEYS = ("focal_err_pct", "focal_err_vfov_deg", "ate_m", "ate_sim3_m", "scale_to_truth", "rot_err_deg_mean", "seconds")


def exp_ba(pool, seeds=(0, 1, 2)) -> dict:
    jobs, index = [], []
    for name, kw in VARIANTS.items():
        for seed in seeds:
            jobs.append(({"seed": seed}, dict(kw), name == "vipe" and seed == 0))
            index.append(name)
    rows = list(pool.map(_job, jobs))
    out = {"seeds": list(seeds), "focal_true": sc.Config().focal, "focal_init_factor": FOCAL_INIT_FACTOR, "variants": {}}
    for name in VARIANTS:
        sel = [r for r, n in zip(rows, index) if n == name]
        out["variants"][name] = {"settings": VARIANTS[name], **_mean_table(sel, KEYS), "per_seed": [
            {k: r[k] for k in KEYS + ("focal_final", "path_length_est", "path_length_true_m")} for r in sel]}
        if name == "vipe":
            out["history_seed0"] = sel[0]["history"]
    return out


def exp_yaw(pool, seeds=(0, 1, 2)) -> dict:
    spans = [0.0, 0.1, 0.2, 0.3, 0.5]
    jobs = [({"seed": seed, "yaw_span": span}, {}, False) for span in spans for seed in seeds]
    jobs += [({"seed": seed, "yaw_span": span}, {"use_prior": False}, False) for span in spans for seed in seeds]
    rows = list(pool.map(_job, jobs))
    n = len(spans) * len(seeds)
    out = {"yaw_span_rad": spans, "seeds": list(seeds)}
    for tag, part in (("with_prior", rows[:n]), ("without_prior", rows[n:])):
        out[tag] = {
            "focal_abs_err_pct_mean": [float(np.mean([abs(part[a * len(seeds) + b]["focal_err_pct"]) for b in range(len(seeds))])) for a in range(len(spans))],
            "focal_abs_err_pct_max": [float(np.max([abs(part[a * len(seeds) + b]["focal_err_pct"]) for b in range(len(seeds))])) for a in range(len(spans))],
            "ate_sim3_m_mean": [float(np.mean([part[a * len(seeds) + b]["ate_sim3_m"] for b in range(len(seeds))])) for a in range(len(spans))],
        }
    return out


def exp_dynamic(pool, seeds=(0, 1, 2)) -> dict:
    fractions = [0.0, 0.1, 0.2, 0.3, 0.4]
    methods = {"plain": {}, "huber": {"huber": 1.5}, "mask": {"mask_dynamic": True}}
    jobs, index = [], []
    for frac in fractions:
        for m, kw in methods.items():
            for seed in seeds:
                jobs.append(({"seed": seed, "object_fraction": frac}, dict(kw), False))
                index.append((frac, m))
    rows = list(pool.map(_job, jobs))
    out = {"object_fraction": fractions, "seeds": list(seeds), "huber_px": 1.5, "methods": {}}
    for m in methods:
        out["methods"][m] = {}
        for key in ("ate_m", "rot_err_deg_mean", "focal_err_pct", "scale_to_truth"):
            out["methods"][m][key] = [float(np.mean([r[key] for r, ix in zip(rows, index) if ix == (f, m)])) for f in fractions]
    cover = []
    for frac in fractions:
        s = sc.make_scene(sc.Config(object_fraction=frac))
        cover.append(float(s.dynamic.mean()))
    out["dynamic_pixel_fraction_all_frames"] = cover
    return out


# ------------------------------------------------------------------------------------------ depth align


def exp_depth_align(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    s = sc.make_scene(sc.Config(grid_x=80, grid_y=60, frames=2, object_fraction=0.25, seed=seed))
    D = 1.0 / s.disp[0]
    dyn = s.dynamic[0]
    alpha_true, beta_true = 0.8, 0.05
    rel = (1.0 / D - beta_true) / alpha_true  # the "video depth network": right shape, wrong scale and offset
    exact = depth_align.fit_affine_inv(rel, D, quantile=False)

    rel_noisy = rel * np.exp(rng.normal(0.0, 0.01, rel.shape))
    target = D * np.exp(rng.normal(0.0, 0.02, D.shape))  # "metric depth from the bundle adjustment"
    sparse = rng.random(D.shape) < 0.3
    target = np.where(sparse, target, 0.0)
    target_moving = target.copy()
    target_moving[dyn & sparse] *= 2.0  # map points on the moving box: twice too far (a worst case)
    static = ~dyn

    def depth_err(a, b):
        est = depth_align.apply_affine_inv(rel_noisy, a, b)
        return float(np.median(np.abs(est[static] / D[static] - 1.0)))

    paper = depth_align.fit_affine_inv(rel_noisy, target_moving, mask=static, mask_in_fit=True)
    code = depth_align.fit_affine_inv(rel_noisy, target_moving, mask=static, mask_in_fit=False)
    no_mask = depth_align.fit_affine_inv(rel_noisy, target_moving, mask=None)

    outliers = target.copy()
    bad = sparse & (rng.random(D.shape) < 0.05)
    outliers[bad] *= 5.0
    with_q = depth_align.fit_affine_inv(rel_noisy, outliers, quantile=True)
    without_q = depth_align.fit_affine_inv(rel_noisy, outliers, quantile=False)

    frames = 300
    alpha_seq = np.where(np.arange(frames) < 100, 1.0, 1.2) + rng.normal(0.0, 0.03, frames)
    params = np.stack([alpha_seq, np.zeros(frames)], 1)
    follow, jitter = {}, {}
    for m in (0.0, 0.9, 0.99):
        sm = depth_align.smooth(params, m)[:, 0]
        reached = np.where(sm[100:] >= 1.0 + 0.2 * (1 - np.exp(-1)))[0]
        follow[str(m)] = int(reached[0] + 1) if len(reached) else None
        jitter[str(m)] = float(np.std(sm[60:100]))
    return {
        "pixels": int(D.size),
        "dynamic_fraction": float(dyn.mean()),
        "sparse_target_fraction": float(sparse.mean()),
        "alpha_beta_true": [alpha_true, beta_true],
        "exact_fit": list(exact),
        "moving_box": {
            "paper_form": {"alpha_beta": list(paper), "static_depth_median_rel_err": depth_err(*paper)},
            "code_form": {"alpha_beta": list(code), "static_depth_median_rel_err": depth_err(*code)},
            "no_mask": {"alpha_beta": list(no_mask), "static_depth_median_rel_err": depth_err(*no_mask)},
        },
        "outliers_5pct_x5": {
            "with_quantiles": {"alpha_beta": list(with_q), "static_depth_median_rel_err": depth_err(*with_q)},
            "without_quantiles": {"alpha_beta": list(without_q), "static_depth_median_rel_err": depth_err(*without_q)},
        },
        "momentum": {
            "step": "alpha 1.0 -> 1.2 at frame 100, fit noise 0.03",
            "frames_to_63pct": follow,
            "jitter_std_before_step": jitter,
            "frames_to_63pct_formula_m099": depth_align.frames_to_follow(0.99),
            "seconds_at_24fps_m099": depth_align.frames_to_follow(0.99) / 24.0,
        },
    }


# ------------------------------------------------------------------------------------------------ lift


def exp_lift(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    s = sc.make_scene(sc.Config(seed=seed))
    cfg = s.cfg
    R_t, t_t = metrics.relative_to_first(s.R, s.t)
    hand = lift.hand_path(cfg.frames)
    uv, z = lift.observe(hand, R_t, t_t, cfg.focal, s.cx, s.cy)
    z_net = z * np.exp(rng.normal(0.0, 0.02, z.shape))

    full = ba.run(s, focal_init=FOCAL_INIT_FACTOR * cfg.focal)
    free = ba.run(s, focal_init=FOCAL_INIT_FACTOR * cfg.focal, use_prior=False)
    _, scale_free = metrics.ate(metrics.centers(*metrics.relative_to_first(free.state.R, free.state.t)),
                                metrics.centers(R_t, t_t), with_scale=True)

    paths = {
        "camera_frame": lift.lift_camera(uv, z_net, full.state.f, s.cx, s.cy),
        "vipe_like": lift.lift_world(uv, z_net, full.state.R, full.state.t, full.state.f, s.cx, s.cy),
        "no_metric_scale": lift.lift_world(uv, z_net / scale_free, free.state.R, free.state.t, free.state.f, s.cx, s.cy),
    }
    out = {"truth": np.round(hand, 4).tolist(), "frames": cfg.frames, "depth_noise": 0.02, "paths": {}}
    for name, p in paths.items():
        err = np.linalg.norm(p - hand, axis=1)
        out["paths"][name] = {
            "mean_err_m": float(err.mean()),
            "end_err_m": float(err[-1]),
            "path_length_ratio": metrics.path_length(p) / metrics.path_length(hand),
            "points": np.round(p, 4).tolist(),
        }
    out["scale_of_map_without_prior"] = float(1.0 / scale_free)
    out["true_path_length_m"] = metrics.path_length(hand)
    out["camera_path_length_m"] = metrics.path_length(metrics.centers(R_t, t_t))
    return out


# ------------------------------------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=RESULTS)
    a = parser.parse_args(argv)
    t0 = time.time()
    result = {"source": "integrations/vipe/experiments.py", "numpy": np.__version__}
    result["camera"] = exp_camera()
    result["sampson"] = exp_sampson()
    with ProcessPoolExecutor(a.workers) as pool:
        result["ba"] = exp_ba(pool)
        result["yaw"] = exp_yaw(pool)
        result["dynamic"] = exp_dynamic(pool)
    result["depth_align"] = exp_depth_align()
    result["lift"] = exp_lift()
    result["seconds_total"] = time.time() - t0
    result["workers"] = a.workers
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print(f"wrote {a.out} in {result['seconds_total']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
