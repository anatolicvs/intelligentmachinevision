"""The measurements of the lesson. Each experiment writes its part of data/results.json.

    pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.experiments
    ... experiments --only corridor,lambda --seeds 5 --workers 8
    ... experiments --quick          # a smoke test, about one minute; writes data/results_quick.json

corridor    plane-only against four weighting rules in five corridor worlds
lambda      the scale lambda_po of the point variance, and the variance without R_disc
voxel       fixed leaf sizes against the adaptive leaf size, from a small room into a large hall
controller  five gain rules of the leaf-size controller on the same scans, without the filter
plant       the point count against the leaf size for one scan in the room and one in the hall
search      four ways to search the nearest map point
"""

import argparse
import json
import time
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import odometry, scene, voxelize
from .voxel_map import ALL_27, FACES_7, LayeredMap
from .residuals import body_covariance

DATA = Path(__file__).resolve().parent / "data"

VARIANTS = {
    "plane_only": dict(metric="plane"),
    "hybrid_covariance": dict(metric="hybrid"),                       # GenZ-LIO
    "hybrid_no_disc": dict(metric="hybrid", use_disc=False),
    "hybrid_uniform": dict(metric="hybrid", weighting="uniform"),     # one fixed variance
    "hybrid_alpha": dict(metric="hybrid", weighting="alpha"),         # the GenZ-ICP weights
}
LAMBDAS = (0.01, 0.05, 0.1, 0.2, 0.5, 1.0)


def summarize(outs, sequence):
    scans, error = scene.position_errors(outs, sequence)
    rows = [o for o in outs if o["valid"] and not o.get("seeded")]

    def median(key):
        values = [o[key] for o in rows if key in o and np.isfinite(o[key])]
        return float(np.median(values)) if values else None

    def stat(key, fn):
        return float(fn([o[key] for o in rows]))

    return {
        "ate_rmse": float(np.sqrt((error**2).sum(axis=1).mean())),
        "final_error": error[-1].tolist(),
        "along_error": error[:, 0].tolist()[::5],
        "scan_index": scans.tolist()[::5],
        "cond_t": median("cond_t"), "cond_r": median("cond_r"),
        "plane_matches": median("plane_matches"), "point_matches": median("point_matches"),
        "points_mean": stat("points", np.mean), "points_p95": stat("points", lambda v: np.percentile(v, 95)),
        "ms_update_mean": stat("ms_update", np.mean),
        "ms_update_p95": stat("ms_update", lambda v: np.percentile(v, 95)),
        "ms_total_mean": float(np.mean([o["ms_voxelize"] + o["ms_update"] + o["ms_map"] for o in rows])),
    }


def _corridor_job(job):
    world, name, options, seed, distance = job
    sequence = scene.corridor_sequence(world, seed, distance)
    outs = odometry.run(sequence, odometry.Config(**options))
    return world, name, seed, summarize(outs, sequence)


def _voxel_job(job):
    name, voxel_options, seed, distance = job
    sequence = scene.narrow_wide_sequence(seed, distance=distance)
    cfg = odometry.Config(voxelizer=voxelize.VoxelizerConfig(**voxel_options))
    outs = odometry.run(sequence, cfg)
    result = summarize(outs, sequence)
    rows = [o for o in outs if o["valid"] and not o.get("seeded")]
    for key in ("leaf", "points", "setpoint", "scale", "ms_update"):
        result["series_" + key] = [float(o[key]) for o in rows]
    result["series_x"] = (sequence.true_p[[o["scan"] for o in rows], 0]).tolist()
    return name, seed, result


def _pool_map(function, jobs, workers):
    if workers <= 1:
        return [function(job) for job in jobs]
    with get_context("fork").Pool(workers) as pool:
        return list(pool.imap_unordered(function, jobs))


def aggregate(runs):
    """Mean, standard deviation and the single values of the main numbers over the seeds."""
    out = {}
    for key in ("ate_rmse", "cond_t", "cond_r", "plane_matches", "point_matches", "points_mean", "points_p95",
                "ms_update_mean", "ms_update_p95", "ms_total_mean"):
        values = [r[key] for r in runs if r.get(key) is not None]
        if values:
            out[key] = {"mean": float(np.mean(values)), "std": float(np.std(values)),
                        "median": float(np.median(values)), "values": [float(v) for v in values]}
    out["final_along_error"] = [r["final_error"][0] for r in runs]
    return out


def corridor(seeds, workers, distance):
    jobs = [(w, n, o, s, distance) for w in scene.CORRIDOR_WORLDS for n, o in VARIANTS.items() for s in range(seeds)]
    done = _pool_map(_corridor_job, jobs, workers)
    result = {"distance_m": distance, "seeds": seeds, "worlds": {}}
    for world in scene.CORRIDOR_WORLDS:
        result["worlds"][world] = {}
        for name in VARIANTS:
            runs = [r for w, n, s, r in sorted(done, key=lambda d: d[2]) if w == world and n == name]
            entry = aggregate(runs)
            entry["along_error_seed0"] = runs[0]["along_error"]
            entry["scan_index_seed0"] = runs[0]["scan_index"]
            result["worlds"][world][name] = entry
    return result


def lambda_sweep(seeds, workers, distance):
    worlds = ("piles", "foliage")
    jobs = [(w, f"{lam:g}", dict(metric="hybrid", lambda_po=lam), s, distance)
            for w in worlds for lam in LAMBDAS for s in range(seeds)]
    done = _pool_map(_corridor_job, jobs, workers)
    result = {"distance_m": distance, "seeds": seeds, "worlds": {}}
    for world in worlds:
        result["worlds"][world] = {f"{lam:g}": aggregate([r for w, n, s, r in done if w == world and n == f"{lam:g}"])
                                   for lam in LAMBDAS}
    return result


def voxel(seeds, workers, distance):
    variants = {"adaptive": dict(), "fixed_0.10": dict(adaptive=False, d_init=0.10),
                "fixed_0.25": dict(adaptive=False, d_init=0.25), "fixed_0.50": dict(adaptive=False, d_init=0.50)}
    jobs = [(n, o, s, distance) for n, o in variants.items() for s in range(seeds)]
    done = sorted(_pool_map(_voxel_job, jobs, workers), key=lambda d: d[1])
    result = {"distance_m": distance, "seeds": seeds, "variants": {}}
    for name in variants:
        runs = [r for n, s, r in done if n == name]
        entry = aggregate(runs)
        entry["series_seed0"] = {k[7:]: v for k, v in runs[0].items() if k.startswith("series_")}
        result["variants"][name] = entry
    return result


def controller(distance):
    """The five gain rules on the scans of one walk into the hall and back. No filter runs here."""
    sequence = scene.narrow_wide_sequence(0, back=True, distance=distance, speed=2.0)
    dt = sequence.lidar.period
    result = {"distance_m": distance, "scans": len(sequence.scans), "schedules": {}}
    for schedule in ("full", "no_scale", "no_error", "fixed_min", "fixed_max"):
        vox = voxelize.ScaleAwareVoxelizer(voxelize.VoxelizerConfig(schedule=schedule))
        steps = [vox.step(points, dt) for points in sequence.scans]
        counts = [len(s.estimation) for s in steps]
        setpoints = [s.setpoint for s in steps]
        entry = voxelize.tracking_metrics(counts, setpoints, dt)
        entry.update(counts=counts, setpoints=setpoints, leaf=[s.leaf for s in steps],
                     scale=[s.scale for s in steps], k_p=[s.k_p for s in steps])
        result["schedules"][schedule] = entry
    result["x"] = sequence.motion.position(sequence.t_end)[:, 0].tolist()
    return result


def search(repeats=15):
    """Nearest-point search in a map of the foliage corridor: cost and agreement of four rules."""
    sequence = scene.corridor_sequence("foliage", 0, distance=8.0)
    cfg = odometry.Config()
    world_map = LayeredMap(root=cfg.root, levels=1, max_points=cfg.max_points[:1])
    last = len(sequence.scans) - 1
    for i in range(0, last, 2):
        cloud = voxelize.voxel_downsample(sequence.scans[i], 0.125)
        R, p = sequence.true_R[i], sequence.true_p[i]
        cov = body_covariance(cloud, cfg.range_sigma, np.deg2rad(cfg.angle_sigma_deg))
        world_map.insert(cloud @ R.T + p, np.einsum("ij,njk,lk->nil", R, cov, R), p)
    base = world_map.levels[0]
    query = voxelize.voxel_downsample(sequence.scans[last], 0.25) @ sequence.true_R[last].T + sequence.true_p[last]
    rules = {
        "27 voxels": lambda: base.nearest(query, *base.fixed_candidates(query, ALL_27), cfg.tau_closest, prune=False),
        "7 voxels": lambda: base.nearest(query, *base.fixed_candidates(query, FACES_7), cfg.tau_closest, prune=False),
        "region candidates": lambda: base.nearest(query, *base.candidates(query), cfg.tau_closest, prune=False),
        "region candidates + pruning": lambda: base.nearest(query, *base.candidates(query), cfg.tau_closest, prune=True),
    }
    reference = rules["27 voxels"]()
    result = {"queries": len(query), "map_voxels": int(base.size), "map_points": int(base.count[: base.size].sum()),
              "rules": {}}
    for name, rule in rules.items():
        times = []
        for _ in range(repeats):
            clock = time.perf_counter()
            found, voxel, slot, dist2, accessed, evaluated = rule()
            times.append((time.perf_counter() - clock) * 1e3)
        both = found & reference[0]
        result["rules"][name] = {
            "ms_median": float(np.median(times)),
            "voxels_accessed_mean": float(accessed.mean()),
            "points_evaluated_mean": float(evaluated.mean()),
            "found_fraction": float(found.mean()),
            "same_as_27": float(np.mean((found == reference[0]) & (~both | (np.abs(dist2 - reference[3]) < 1e-12)))),
            "extra_distance_mm_mean": float(1e3 * np.mean(np.sqrt(dist2[both]) - np.sqrt(reference[3][both]))),
        }
    return result


def plant(distance):
    """The point count against the leaf size for one scan in the room and one in the hall.

    The controller acts on this curve. A smooth curve that falls with the leaf size is easy to
    control. The room is 4 m wide, so its walls lie on voxel faces when 2 m is a multiple of the leaf.
    """
    sequence = scene.narrow_wide_sequence(0, back=True, distance=distance, speed=2.0)
    x = sequence.motion.position(sequence.t_end)[:, 0]
    leaves = np.round(np.arange(0.200, 0.3001, 0.0025), 4)
    result = {"leaf": leaves.tolist(), "scans": {}}
    for name, index in (("room", 2), ("hall", int(np.argmax(x)))):
        points = sequence.scans[index]
        counts = [len(voxelize.voxel_downsample(voxelize.voxel_downsample(points, d / 2.0), d)) for d in leaves]
        rises = int(np.sum(np.diff(counts) > 0))
        result["scans"][name] = {"scan": index, "x_m": float(x[index]), "raw_points": len(points), "counts": counts,
                                 "rises": rises, "largest_rise": int(max(0, np.max(np.diff(counts))))}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default="corridor,lambda,voxel,controller,plant,search")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--quick", action="store_true", help="short paths and one seed; writes results_quick.json")
    parser.add_argument("--out", help="result file; default data/results.json")
    args = parser.parse_args(argv)
    only = args.only.split(",")
    seeds = 1 if args.quick else args.seeds
    scale = 0.2 if args.quick else 1.0
    path = Path(args.out) if args.out else DATA / ("results_quick.json" if args.quick else "results.json")
    results = json.loads(path.read_text()) if path.exists() else {}
    steps = {
        "corridor": lambda: corridor(seeds, args.workers, 20.0 * scale),
        "lambda": lambda: lambda_sweep(seeds, args.workers, 20.0 * scale),
        "voxel": lambda: voxel(min(seeds, 3), args.workers, 40.0 * (0.5 if args.quick else 1.0)),
        "controller": lambda: controller(40.0 * (0.5 if args.quick else 1.0)),
        "plant": lambda: plant(40.0 * (0.5 if args.quick else 1.0)),
        "search": lambda: search(3 if args.quick else 15),
    }
    for name in only:
        clock = time.time()
        results[name] = steps[name]()
        results[name]["wall_s"] = round(time.time() - clock, 1)
        print(f"[experiments] {name} done in {results[name]['wall_s']} s", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=1))
    print(f"[experiments] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
