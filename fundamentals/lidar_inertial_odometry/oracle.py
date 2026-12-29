"""Runs the upstream GenZ-LIO program on the sequences of this lesson.

The upstream program is GPL-2.0 and is not part of this repository. Install its wheel in an
environment of your own (`pip install genz-lio`), then run from the repository root:

    python -m fundamentals.lidar_inertial_odometry.oracle

Only numpy and genz_lio are needed. The results go to data/upstream_results.json.
"""

import numpy as np

from . import scene


def upstream_config(hybrid=True, adaptive=True, threads=2, max_range=100.0):
    import genz_lio

    cfg = genz_lio.Config()
    cfg.max_threads = threads
    cfg.hybrid_metric.enable = hybrid
    cfg.adaptive_voxelization.enable = adaptive
    cfg.preprocess.blind_max = max_range
    return cfg


def run_upstream(sequence, cfg, keep_clouds=False):
    """Feeds one recorded sequence to the upstream filter. Returns per-scan dicts like odometry.run."""
    import genz_lio

    lio = genz_lio.GenZLIO(cfg)
    outs, last = [], -1.0
    for i, (points, offsets) in enumerate(zip(sequence.scans, sequence.offsets)):
        t0, t1 = float(sequence.t_begin[i]), float(sequence.t_end[i])
        imu = scene.imu_between(sequence.imu, last, t1)
        last = t1
        r = lio.register_scan(np.ascontiguousarray(points), t0, t1, np.ascontiguousarray(imu),
                              timestamps=np.ascontiguousarray(offsets))
        out = {"scan": i, "t": t1, "valid": bool(r.valid)}
        if r.valid:
            pose = np.asarray(r.pose)
            out.update(R=pose[:3, :3].copy(), p=pose[:3, 3].copy(), leaf=float(r.leaf_size),
                       points=int(r.voxelized_points), map_points=int(r.mapping_points),
                       setpoint=float(r.setpoint), scale=float(r.scale_indicator), median=float(r.median_range),
                       plane_matches=int(r.plane_matches), point_matches=int(r.point_matches),
                       ms_total=float(r.processing_time_ms), rejected=bool(r.update_rejected))
            if keep_clouds:
                out["deskewed"] = np.asarray(r.deskewed).copy()
        outs.append(out)
    return outs


def _summary(outs, sequence):
    scans, error = scene.position_errors(outs, sequence)
    rows = [o for o in outs if o["valid"]]
    return {"ate_rmse": float(np.sqrt((error**2).sum(axis=1).mean())), "final_error": error[-1].tolist(),
            "along_error": error[:, 0].tolist()[::5], "scan_index": scans.tolist()[::5],
            "plane_matches": float(np.median([o["plane_matches"] for o in rows])),
            "point_matches": float(np.median([o["point_matches"] for o in rows])),
            "points_mean": float(np.mean([o["points"] for o in rows])),
            "points_p95": float(np.percentile([o["points"] for o in rows], 95)),
            "ms_total_mean": float(np.mean([o["ms_total"] for o in rows])),
            "ms_total_p95": float(np.percentile([o["ms_total"] for o in rows], 95)),
            "rejected_updates": int(sum(o["rejected"] for o in rows))}


def _aggregate(runs):
    out = {}
    for key in ("ate_rmse", "plane_matches", "point_matches", "points_mean", "points_p95", "ms_total_mean",
                "ms_total_p95"):
        values = [r[key] for r in runs]
        out[key] = {"mean": float(np.mean(values)), "std": float(np.std(values)),
                    "median": float(np.median(values)), "values": [float(v) for v in values]}
    out["final_along_error"] = [r["final_error"][0] for r in runs]
    out["along_error_seed0"] = runs[0]["along_error"]
    out["scan_index_seed0"] = runs[0]["scan_index"]
    return out


def controller_check(outs):
    """Our controller on the clouds that the upstream program deskewed: the leaf sizes must agree.

    The first valid upstream result seeds the map and has the leaf size 0. The check starts after it.
    """
    from . import voxelize

    rows = [o for o in outs if o["valid"] and o["leaf"] > 0]
    vox = voxelize.ScaleAwareVoxelizer()
    ours = [vox.step(o["deskewed"], 0.1) for o in rows]
    leaf = np.array([[s.leaf, o["leaf"]] for s, o in zip(ours, rows)])
    setp = np.array([[s.setpoint, o["setpoint"]] for s, o in zip(ours, rows)])
    scale = np.array([[s.scale, o["scale"]] for s, o in zip(ours, rows)])
    count = np.array([[len(s.estimation), o["points"]] for s, o in zip(ours, rows)])
    return {"scans": len(rows),
            "leaf_max_abs_diff_m": float(np.abs(leaf[:, 0] - leaf[:, 1]).max()),
            "leaf_mean_abs_diff_m": float(np.abs(leaf[:, 0] - leaf[:, 1]).mean()),
            "setpoint_max_abs_diff": float(np.abs(setp[:, 0] - setp[:, 1]).max()),
            "scale_max_abs_diff_m": float(np.abs(scale[:, 0] - scale[:, 1]).max()),
            "count_max_abs_diff": float(np.abs(count[:, 0] - count[:, 1]).max()),
            "leaf_range_m": [float(leaf[:, 1].min()), float(leaf[:, 1].max())]}


def main(argv=None):
    import argparse
    import json
    from pathlib import Path

    import genz_lio

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default="corridor,voxel,check")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "upstream_results.json"))
    args = parser.parse_args(argv)
    only = args.only.split(",")
    path = Path(args.out)
    result = json.loads(path.read_text()) if path.exists() else {}
    result["genz_lio_version"] = getattr(genz_lio, "__version__", "unknown")

    if "corridor" in only:
        result["corridor"] = {"seeds": args.seeds, "threads": args.threads, "worlds": {}}
        for world in scene.CORRIDOR_WORLDS:
            runs = {"plane_only": [], "hybrid": []}
            for seed in range(args.seeds):
                sequence = scene.corridor_sequence(world, seed)
                for name, hybrid in (("plane_only", False), ("hybrid", True)):
                    runs[name].append(_summary(run_upstream(sequence, upstream_config(hybrid, True, args.threads)), sequence))
            result["corridor"]["worlds"][world] = {name: _aggregate(r) for name, r in runs.items()}
            print(f"[oracle] corridor {world}: " + ", ".join(
                f"{n} ATE {result['corridor']['worlds'][world][n]['ate_rmse']['mean']:.2f} m" for n in runs), flush=True)

    if "voxel" in only:
        result["voxel"] = {"threads": args.threads, "variants": {}}
        runs = {"adaptive": [], "fixed_0.25": []}
        for seed in range(min(args.seeds, 3)):
            sequence = scene.narrow_wide_sequence(seed)
            for name, adaptive in (("adaptive", True), ("fixed_0.25", False)):
                outs = run_upstream(sequence, upstream_config(True, adaptive, args.threads))
                summary = _summary(outs, sequence)
                if seed == 0:
                    rows = [o for o in outs if o["valid"]]
                    summary["series"] = {k: [float(o[k]) for o in rows] for k in ("leaf", "points", "setpoint", "scale", "ms_total")}
                    summary["series"]["x"] = sequence.true_p[[o["scan"] for o in rows], 0].tolist()
                runs[name].append(summary)
        for name, r in runs.items():
            entry = _aggregate(r)
            entry["series_seed0"] = r[0]["series"]
            result["voxel"]["variants"][name] = entry
            print(f"[oracle] voxel {name}: ATE {entry['ate_rmse']['mean']:.2f} m, points {entry['points_mean']['mean']:.0f}, "
                  f"{entry['ms_total_mean']['mean']:.1f} ms", flush=True)

    if "check" in only:
        sequence = scene.narrow_wide_sequence(0)
        outs = run_upstream(sequence, upstream_config(True, True, args.threads), keep_clouds=True)
        result["controller_check"] = dict(controller_check(outs), threads=args.threads)
        print("[oracle] controller check:", result["controller_check"], flush=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print(f"[oracle] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
