"""AnySplat on MuJoCo scenes with exact ground truth: intrinsics, poses, depth and held-out views against N.

Input: the .npz files of scenes.py (40 or 80 views). Views with i % 5 == 2 are held out (8 of 40, 16 of 80).
For N in --n-views, the N context views are evenly spaced over the other views (32 or 64); N larger than
this pool is skipped.

Per scene and N it records:
* intrinsics: relative focal error and principal-point error (px) of every context view;
* poses: rotation error and ATE after one Sim(3) alignment (Umeyama on the centres, N >= 3; the rotation
  mean for N = 2); relative rotation and translation-direction errors of all pairs and the pose AUC;
* depth of the DPT depth head: AbsRel and delta1 with the Sim(3) scale, and with a median scale per image;
* held-out views, two ways: "gt-pose" maps the true target poses into the AnySplat world with the Sim(3) of
  the context cameras (the robot case: the pose is known); "upstream" uses the test-time pose alignment of
  upstream src/eval_nvs.py:69-88 (the aggregator also sees the target images). PSNR, SSIM, LPIPS;
* seconds of the forward pass, peak GPU memory, number of Gaussians.

Usage (AnySplat venv; one process per GPU in slurms/anysplat.sh):
    python -m integrations.anysplat.experiment --scenes DIR --out DIR --shard 0 --num-shards 4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from integrations.anysplat import geometry as G
from integrations.anysplat import metrics as M
from integrations.anysplat import upstream as U

N_VIEWS = (2, 4, 8, 16, 32)
SKY_DEPTH = 100.0  # MuJoCo depth above this is sky (far plane) and has no ground truth


def split_views(n_total: int = 40, every: int = 5, offset: int = 2) -> tuple[list[int], list[int]]:
    test = [i for i in range(n_total) if i % every == offset]
    pool = [i for i in range(n_total) if i % every != offset]
    return pool, test


def context_indices(pool: list[int], n: int) -> list[int]:
    idx = np.round(np.linspace(0, len(pool) - 1, n)).astype(int)
    return [pool[i] for i in idx]


def to_tensor(rgb: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous().to(device)


def nvs_scores(pred: torch.Tensor, gt: torch.Tensor, lp: M.Lpips) -> dict:
    p = pred.clamp(0, 1).float().cpu().numpy().transpose(0, 2, 3, 1)
    g = gt.float().cpu().numpy().transpose(0, 2, 3, 1)
    return {
        "psnr": [M.psnr(a, b) for a, b in zip(p, g)],
        "ssim": [M.ssim(a, b) for a, b in zip(p, g)],
        "lpips": lp(pred.clamp(0, 1).float(), gt.float()).tolist(),
    }


def run_scene(model, lp, f: Path, n_list, device, keep_images: Path | None) -> list[dict]:
    d = np.load(f)
    rgb, depth, T_true, K_true = d["rgb"], d["depth"], d["T_wc"], d["K"]
    h, w = rgb.shape[1:3]
    assert (h, w) == (U.IMAGE_SIZE, U.IMAGE_SIZE), "scenes.py renders 448 x 448; no resize here"
    pool, test = split_views(len(rgb))
    imgs = to_tensor(rgb, device)
    rows = []
    for n in n_list:
        if n > len(pool):
            continue
        ctx = context_indices(pool, n)
        rec = U.reconstruct(model, imgs[ctx])
        texture = str(d["texture"]) if "texture" in d.files else ("fine" if bool(d["textured"]) else "none")
        row = {"scene": f.stem, "path": str(d["path"]), "texture": texture, "seed": int(d["seed"]),
               "crop": json.loads(str(d["crop"])), "n_views": n, "seconds": rec.seconds,
               "peak_mem_gb": rec.peak_mem_gb, "n_gaussians": rec.n_gaussians, "n_pixels": rec.n_pixels}
        # 1. intrinsics
        ie = [G.intrinsics_errors(K_true, Kp) for Kp in rec.K]
        row["fx_rel_err"] = float(np.mean([e["fx_rel_err"] for e in ie]))
        row["fy_rel_err"] = float(np.mean([e["fy_rel_err"] for e in ie]))
        row["pp_err_px"] = float(np.mean([e["pp_err_px"] for e in ie]))
        row["f_true"] = float(K_true[0, 0])
        row["f_pred_mean"] = float(np.mean(rec.K[:, 0, 0]))
        # 2. poses
        Tt = T_true[ctx]
        pe = G.pose_errors_after_sim3(Tt, rec.T_wc)
        row.update({k: pe[k] for k in ("scale", "rot_err_mean_deg", "ate_rmse_m", "method")})
        # without Sim(3): express truth and prediction in the frame of their own first context camera (the gauge
        # that AnySplat is trained for; its first camera is predicted, not set to the identity) and compare the
        # centres directly (rotation and origin fixed, scale not), then with the best single scale
        T_rel = np.linalg.inv(Tt[0]) @ Tt
        P_rel = np.linalg.inv(rec.T_wc[0]) @ rec.T_wc
        c_true, c_pred = T_rel[:, :3, 3], P_rel[:, :3, 3]
        R0 = rec.T_wc[0, :3, :3]
        row["first_cam_rot_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(R0) - 1) / 2, -1, 1))))
        row["first_cam_trans"] = float(np.linalg.norm(rec.T_wc[0, :3, 3]))
        row["ate_firstcam_noscale_m"] = float(np.sqrt(np.mean(np.sum((c_pred - c_true) ** 2, 1))))
        k = float((c_pred * c_true).sum() / max((c_pred * c_pred).sum(), 1e-12))  # least-squares scale
        row["ate_firstcam_scaled_m"] = float(np.sqrt(np.mean(np.sum((k * c_pred - c_true) ** 2, 1))))
        rre, rta = G.relative_pose_errors(Tt, rec.T_wc)
        row["rre_mean_deg"] = float(rre.mean())
        row["rta_mean_deg"] = float(rta.mean())
        for k in (5, 10, 30):
            row[f"auc{k}"] = G.pose_auc(rre, rta, k)
        # Sim(3) true world -> AnySplat world, from the whole context poses (works for N = 2 too)
        s, R, t = G.align_sim3_poses(Tt, rec.T_wc) if n < 3 else G.umeyama_sim3(Tt[:, :3, 3], rec.T_wc[:, :3, 3])
        # 3. depth of the DPT head, in true metres via 1/s
        gt_d = depth[ctx]
        valid = gt_d < SKY_DEPTH
        dm = [G.depth_errors(gt_d[i], rec.depth[i], valid[i], scale=1.0 / s) for i in range(n)]
        dp = [G.depth_errors(gt_d[i], rec.depth[i], valid[i]) for i in range(n)]
        row["depth_absrel_sim3"] = float(np.mean([e["absrel"] for e in dm]))
        row["depth_delta1_sim3"] = float(np.mean([e["delta1"] for e in dm]))
        row["depth_absrel_median"] = float(np.mean([e["absrel"] for e in dp]))
        row["depth_delta1_median"] = float(np.mean([e["delta1"] for e in dp]))
        # 4. held-out views
        gt_imgs = imgs[test]
        T_tgt = np.stack([G.apply_sim3_to_pose(s, R, t, T) for T in T_true[test]])
        K_mean = rec.K.mean(0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        col, dep, alp = U.render(model, rec.gaussians, T_tgt, np.repeat(K_mean[None], len(test), 0), h, w)
        torch.cuda.synchronize()
        row["render_ms_per_view"] = 1000 * (time.perf_counter() - t0) / len(test)
        for k, v in nvs_scores(col, gt_imgs, lp).items():
            row[f"gtpose_{k}"] = float(np.mean(v))
        col_k, _, _ = U.render(model, rec.gaussians, T_tgt, np.repeat(K_true[None], len(test), 0), h, w)
        for k, v in nvs_scores(col_k, gt_imgs, lp).items():
            row[f"gtpose_trueK_{k}"] = float(np.mean(v))
        # rendered depth at held-out views: gsplat "RGB+D" gives sum(w_i z_i); divide by alpha = sum(w_i)
        # for the expected depth, where alpha > 0.5; then to metres with 1/s
        a_np = alp.float().cpu().numpy()
        rd = dep.float().cpu().numpy() / np.maximum(a_np, 1e-6) / s
        de = [G.depth_errors(depth[j], rd[i], (depth[j] < SKY_DEPTH) & (a_np[i] > 0.5), scale=1.0)
              for i, j in enumerate(test)]
        row["render_depth_absrel"] = float(np.nanmean([e["absrel"] for e in de]))
        row["render_depth_delta1"] = float(np.nanmean([e["delta1"] for e in de]))
        row["render_alpha_mean"] = float(a_np.mean())
        T_up, K_up, _ = U.predict_extra_poses(model, imgs[ctx], imgs[test], rec.T_wc)
        col_u, _, _ = U.render(model, rec.gaussians, T_up, K_up, h, w)
        for k, v in nvs_scores(col_u, gt_imgs, lp).items():
            row[f"upstream_{k}"] = float(np.mean(v))
        # context views re-rendered (fit to the input)
        col_c, _, _ = U.render(model, rec.gaussians, rec.T_wc, rec.K, h, w)
        row["context_psnr"] = float(np.mean([M.psnr(a, b) for a, b in zip(
            col_c.clamp(0, 1).cpu().numpy(), imgs[ctx].cpu().numpy())]))
        if keep_images is not None and n in (2, 8, 32):
            keep_images.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(keep_images / f"{f.stem}_n{n}.npz",
                                gt=(gt_imgs[:4].cpu().numpy() * 255).astype(np.uint8),
                                gtpose=(col[:4].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8),
                                upstream=(col_u[:4].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8),
                                depth_gt=depth[ctx[:2]], depth_pred=rec.depth[:2] / s)
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("scene", "n_views", "seconds", "fx_rel_err", "rot_err_mean_deg",
                                               "ate_rmse_m", "gtpose_psnr", "upstream_psnr")}), flush=True)
        del rec
        torch.cuda.empty_cache()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--n-views", type=int, nargs="+", default=list(N_VIEWS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    device = torch.device("cuda")
    files = sorted(Path(a.scenes).glob("*.npz"))[a.shard::a.num_shards]
    if a.limit:
        files = files[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, info = U.load_model(device)
    info["gpu"] = torch.cuda.get_device_name(device)
    (out / f"model_info_{a.shard}.json").write_text(json.dumps(info, indent=1))
    lp = M.Lpips(device)
    rows = []
    for f in files:
        rows += run_scene(model, lp, f, a.n_views, device, out / "images")
        (out / f"rows_{a.shard}.json").write_text(json.dumps(rows, indent=1))
    # the upstream files that the inference path imported (input of the license table in the README)
    import sys

    up = Path(U.ANYSPLAT_DIR).resolve()
    used = sorted(str(Path(m.__file__).resolve().relative_to(up)) for m in list(sys.modules.values())
                  if getattr(m, "__file__", None) and Path(m.__file__).resolve().is_relative_to(up))
    (out / f"upstream_modules_{a.shard}.json").write_text(json.dumps(used, indent=1))
    print(f"shard {a.shard}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
