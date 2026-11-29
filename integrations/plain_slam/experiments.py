"""All measurements of the lesson: base run, ablations over seeds, loop closure, localization.

Run from the repository root, inside the pixi environment `ros` (the Slurm script does this):

  pixi run --frozen -e ros python -m integrations.plain_slam.experiments \
      --out /data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/runs/local --workers 6 --domain-base 60

Steps:
  1. clean scans (cache), then one bag for each seed and each sensor setting;
  2. serial runs, alone on the machine: they give the timing rows and the repeat check;
  3. the pool: each ablation with each seed, `--workers` runs at the same time, one ROS domain for each;
  4. one mapping run, then the localization runs in its map;
  5. statistics over the seeds -> figures/plain_slam_results.json.
A run is one call of `replay.py` in its own process.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import pathlib
import queue
import shutil
import subprocess
import sys
import time

import numpy as np

from . import make_bag, metrics, replay

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]


@dataclasses.dataclass(frozen=True)
class Sensor:
    """One sensor setting = one bag for each seed."""

    imu_scale: float = 1.0
    range_sigma: float = make_bag.BASE_RANGE_SIGMA
    rings: int | None = None        # None = the rings of the rig configuration
    gravity: float | None = None

    def tag(self) -> str:
        parts = [f"imu{self.imu_scale:g}", f"rng{self.range_sigma * 1000:g}mm"]
        if self.rings is not None:
            parts.append(f"rings{self.rings}")
        if self.gravity is not None:
            parts.append(f"g{self.gravity:g}")
        return "_".join(parts)


@dataclasses.dataclass(frozen=True)
class Variant:
    group: str                      # the ablation that the variant belongs to
    label: str                      # value on the axis of the ablation
    sensor: Sensor = Sensor()
    lio_set: tuple = ()             # ((key, value), ...) of lio_3d_params.yaml
    slam: bool = False
    slam_set: tuple = ()            # ((key, value), ...) of slam_3d_params.yaml
    localize: bool = False
    note: str = ""


LOOP_OFF = (("loop_closure.loop_detection_distance_thresh", 0.0),)


def variants(quick: bool) -> dict:
    v = {
        "base": Variant("base", "upstream defaults", note="IMU errors x1, range noise 10 mm, tight coupling"),
        "imu_x0": Variant("imu_noise", "0", Sensor(imu_scale=0.0)),
        "imu_x5": Variant("imu_noise", "5", Sensor(imu_scale=5.0)),
        "imu_x25": Variant("imu_noise", "25", Sensor(imu_scale=25.0)),
        "range_0mm": Variant("range_noise", "0", Sensor(range_sigma=0.0)),
        "range_30mm": Variant("range_noise", "30", Sensor(range_sigma=0.03)),
        "range_100mm": Variant("range_noise", "100", Sensor(range_sigma=0.10)),
        "voxel_0.05": Variant("voxel", "0.05", lio_set=(("scan_cloud_preprocess.filter_size", 0.05),)),
        "voxel_0.2": Variant("voxel", "0.2", lio_set=(("scan_cloud_preprocess.filter_size", 0.2),)),
        "voxel_0.4": Variant("voxel", "0.4", lio_set=(("scan_cloud_preprocess.filter_size", 0.4),)),
        # The estimator stops after num_max_matching_points pairs (default 10000). These two variants lift the cap.
        "points_50000": Variant("point_cap", "voxel 0.1, cap 50000", lio_set=(("estimator.num_max_matching_points", 50000),)),
        "voxel_0.05_points_50000": Variant("point_cap", "voxel 0.05, cap 50000",
                                           lio_set=(("scan_cloud_preprocess.filter_size", 0.05),
                                                    ("estimator.num_max_matching_points", 50000))),
        "loose": Variant("coupling", "loose", lio_set=(("estimator.use_loose_coupling", True),)),
        "gravity_9.81": Variant("gravity", "9.81", Sensor(gravity=9.81), note="the node assumes 9.79"),
        "ring1": Variant("rings", "1", Sensor(rings=1), note="a 2D scanner, as on the TurtleBot3 Lime"),
        "slam_default": Variant("loop_closure", "upstream defaults", slam=True),
        "slam_noloop": Variant("loop_closure", "off", slam=True, slam_set=LOOP_OFF),
        "slam_err0.5": Variant("loop_closure", "error_average_th 0.5", slam=True, slam_set=(("loop_closure.error_average_th", 0.5),)),
        "slam_err0.3": Variant("loop_closure", "error_average_th 0.3", slam=True, slam_set=(("loop_closure.error_average_th", 0.3),)),
        "slam_err0.2": Variant("loop_closure", "error_average_th 0.2", slam=True, slam_set=(("loop_closure.error_average_th", 0.2),)),
        "slam_err0.1": Variant("loop_closure", "error_average_th 0.1", slam=True, slam_set=(("loop_closure.error_average_th", 0.1),)),
        "localize": Variant("localization", "map of seed 100", localize=True),
    }
    if quick:
        keep = ["base", "imu_x5", "voxel_0.2", "loose", "ring1", "slam_default", "slam_noloop", "localize"]
        v = {k: v[k] for k in keep}
    return v


MAP_SEED = 100
MAP_SLAM_SET = (("loop_closure.error_average_th", 0.2),)


class Runner:
    def __init__(self, out: pathlib.Path, cfg: make_bag.RigConfig, workers: int, domain_base: int, cache: pathlib.Path,
                 quick: bool = False):
        self.out, self.cfg, self.workers, self.cache, self.quick = out, cfg, workers, cache, quick
        self.domains = queue.Queue()
        for i in range(max(workers, 1)):
            self.domains.put(1 + (domain_base - 1 + i) % 101)
        self.bags = {}
        self.log_lines = []

    def log(self, text: str) -> None:
        print(text, flush=True)

    # ---- bags ----
    def bag_cfg(self, sensor: Sensor) -> make_bag.RigConfig:
        cfg = self.cfg
        if sensor.rings is not None:
            cfg = dataclasses.replace(cfg, lidar=dataclasses.replace(cfg.lidar, rings=sensor.rings))
        if sensor.gravity is not None:
            cfg = dataclasses.replace(cfg, gravity=sensor.gravity)
        return cfg

    def make_bags(self, wanted: list) -> None:
        """wanted: list of (Sensor, seed). One process for each bag."""
        todo = [(s, seed) for s, seed in dict.fromkeys(wanted) if (s, seed) not in self.bags]
        for rings in sorted({s.rings for s, _ in todo}, key=str):
            make_bag.clean_scans(self.bag_cfg(Sensor(rings=rings)), self.cache, self.workers, self.log)
        t0 = time.time()

        def one(item):
            sensor, seed = item
            path = self.out / "bags" / f"{sensor.tag()}_seed{seed}"
            if not (path / "rig_meta.json").is_file():
                cmd = [sys.executable, "-m", "integrations.plain_slam.make_bag", "--out", str(path), "--seed", str(seed),
                       "--imu-scale", str(sensor.imu_scale), "--range-sigma", str(sensor.range_sigma),
                       "--cache", str(self.cache), "--workers", "1"]
                if sensor.rings is not None:
                    cmd += ["--rings", str(sensor.rings)]
                if sensor.gravity is not None:
                    cmd += ["--gravity", str(sensor.gravity)]
                if self.quick:
                    cmd.append("--quick")
                done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
                if done.returncode != 0:
                    raise RuntimeError(f"make_bag failed for {path.name}: {done.stderr[-800:]}")
            return item, path

        with concurrent.futures.ThreadPoolExecutor(max(1, min(self.workers, 8))) as pool:
            for item, path in pool.map(one, todo):
                self.bags[item] = path
        size = sum(f.stat().st_size for p in self.bags.values() for f in p.glob("*.mcap"))
        self.log(f"[plain_slam_exp] {len(todo)} bags in {time.time() - t0:.0f} s, all bags {size / 1e9:.1f} GB")

    # ---- runs ----
    def run_one(self, name: str, sensor: Sensor, seed: int, lio_set=(), slam=False, slam_set=(), localizer_map=None,
                mode="locked", keep_clouds=False) -> dict:
        run_dir = self.out / "runs" / name
        domain = self.domains.get()
        try:
            for attempt in range(4):
                cmd = [sys.executable, "-m", "integrations.plain_slam.replay", "--bag", str(self.bags[(sensor, seed)]),
                       "--out", str(run_dir), "--domain", str(domain), "--mode", mode]
                for key, value in lio_set:
                    cmd += ["--set", f"{key}={json.dumps(value)}"]
                for key, value in slam_set:
                    cmd += ["--slam-set", f"{key}={json.dumps(value)}"]
                if slam:
                    cmd.append("--slam")
                if localizer_map is not None:
                    cmd += ["--localizer-map", str(localizer_map)]
                if keep_clouds:
                    cmd.append("--keep-clouds")
                t0 = time.time()
                run_dir.mkdir(parents=True, exist_ok=True)
                with open(run_dir / "replay.stdout", "w") as fh:
                    code = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT).returncode
                if code != 3:
                    break
                # Exit code 3: other nodes answer on this ROS domain. Try the next block of domains.
                self.log(f"[plain_slam_exp] domain {domain} is busy, run {name} tries {1 + (domain + 36) % 101}")
                domain = 1 + (domain + 36) % 101
        finally:
            self.domains.put(domain)
        path = run_dir / "run.json"
        if path.is_file():
            res = json.loads(path.read_text())
        else:
            res = {"failure": f"replay exit code {code}, no run.json", "evaluated": False}
        res.update({"name": name, "seed": seed, "exit_code": code, "wall_s": time.time() - t0})
        est = res.get("slam_online") or res.get("lio") or {}
        self.log(f"[plain_slam_exp] run {name}: exit {code}, ATE {est.get('ate_rmse', float('nan')):.4f} m, "
                 f"{res['wall_s']:.0f} s" + (f", FAILURE {res['failure']}" if res.get("failure") else ""))
        return res


def brief(res: dict) -> dict:
    """The numbers of one run that go to the results file."""
    out = {k: res.get(k) for k in ("name", "seed", "failure", "exit_code", "mode", "scans_sent", "scans_used_by_lio",
                                   "scans_lost", "events", "log_counts", "latency_ms", "slam_latency_ms", "cpu_ms_per_scan",
                                   "cpu_load_percent", "peak_rss_mb", "lio_map_points", "ate_rmse_by_time_offset",
                                   "graph", "slam_map_pcd", "wall_s", "host", "return_codes")}
    for key in ("lio", "slam_online", "lio_on_slam_scans"):
        if key in res:
            out[key] = {k: v for k, v in res[key].items() if not k.startswith("align_")}
    return out


def stat_block(runs: list, getter) -> dict:
    return metrics.summary([getter(r) for r in runs])


def get(path: str):
    keys = path.split(".")

    def fn(res):
        node = res
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return None
            node = node[key]
        return node

    return fn


def aggregate(runs: list, slam: bool) -> dict:
    """Statistics of one variant over its seeds."""
    est = "slam_online" if slam else "lio"
    out = {"seeds": [r["seed"] for r in runs],
           "failures": [f"seed {r['seed']}: {r['failure']}" for r in runs if r.get("failure")],
           "diverged": int(sum(bool((r.get(est) or {}).get("diverged", True)) for r in runs)),
           "ate_rmse": stat_block(runs, get(f"{est}.ate_rmse")),
           "ate_max": stat_block(runs, get(f"{est}.ate_max")),
           "rpe_trans_rmse": stat_block(runs, get(f"{est}.rpe_trans_rmse")),
           "rpe_rot_mean_deg": stat_block(runs, get(f"{est}.rpe_rot_mean_deg")),
           "rot_err_mean_deg": stat_block(runs, get(f"{est}.rot_err_mean_deg")),
           "end_error_percent": stat_block(runs, get(f"{est}.end_error_percent")),
           "end_error_m": stat_block(runs, get(f"{est}.end_error_start_aligned")),
           "latency_ms_mean": stat_block(runs, get("latency_ms.mean")),
           "latency_ms_p95": stat_block(runs, get("latency_ms.p95")),
           "cpu_ms_per_scan_lio": stat_block(runs, get("cpu_ms_per_scan.lio")),
           "cpu_load_percent_lio": stat_block(runs, get("cpu_load_percent.lio")),
           "peak_rss_mb_lio": stat_block(runs, get("peak_rss_mb.lio")),
           "lio_map_points_mean": stat_block(runs, get("lio_map_points.mean")),
           "lio_map_updates": stat_block(runs, get("lio_map_points.updates")),
           "not_converged": stat_block(runs, get("log_counts.not_converged")),
           "scans_used": stat_block(runs, get("scans_used_by_lio"))}
    if slam:
        # Paired difference: the SLAM pose and the LIO pose of the same run see the same sensor noise.
        diffs = [r["slam_online"]["ate_rmse"] - r["lio_on_slam_scans"]["ate_rmse"] for r in runs
                 if "slam_online" in r and "lio_on_slam_scans" in r]
        out["ate_rmse_slam_minus_lio"] = metrics.summary(diffs)
        out.update({"lio_ate_rmse_same_scans": stat_block(runs, get("lio_on_slam_scans.ate_rmse")),
                    "graph_ate_rmse": stat_block(runs, get("graph.ate_rmse")),
                    "keyframes": stat_block(runs, get("graph.keyframes")),
                    "loop_edges": stat_block(runs, get("graph.loop_edges")),
                    "slam_latency_ms_mean": stat_block(runs, get("slam_latency_ms.mean")),
                    "slam_latency_ms_max": stat_block(runs, get("slam_latency_ms.max")),
                    "cpu_ms_per_scan_slam": stat_block(runs, get("cpu_ms_per_scan.slam")),
                    "cpu_load_percent_slam": stat_block(runs, get("cpu_load_percent.slam")),
                    "peak_rss_mb_slam": stat_block(runs, get("peak_rss_mb.slam")),
                    "map_pcd_points": stat_block(runs, get("slam_map_pcd.points")),
                    "map_pcd_bytes": stat_block(runs, get("slam_map_pcd.bytes")),
                    "filtered_map_points": stat_block(runs, get("graph.filtered_map_points_last"))})
    return out


def absolute_map_error(run_dir: pathlib.Path, map_res: dict) -> dict:
    """Error of a localization run in the world, with the alignment of the mapping run (no new alignment)."""
    data = np.load(run_dir / "run.npz")
    rot = np.array(map_res["slam_online"]["align_rot"])
    trans = np.array(map_res["slam_online"]["align_trans"])
    err = np.linalg.norm(data["lio_p"] @ rot.T + trans - data["truth_p"], axis=1)
    return {"rmse": float(np.sqrt(np.mean(err**2))), "max": float(err.max()), "last": float(err[-1])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=pathlib.Path, required=True, help="directory of this study (bags, runs)")
    parser.add_argument("--results", type=pathlib.Path, default=HERE / "figures" / "plain_slam_results.json")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--domain-base", type=int, default=60, help="first ROS_DOMAIN_ID; one for each worker")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--only", nargs="+", default=None, help="names of the variants to run")
    parser.add_argument("--quick", action="store_true", help="13 s bag, small LiDAR, 2 seeds, 8 variants")
    parser.add_argument("--keep-bags", action="store_true")
    parser.add_argument("--cache", type=pathlib.Path, default=make_bag.WS / "data" / "clean")
    args = parser.parse_args()

    t_start = time.time()
    cfg = make_bag.quick_config() if args.quick else make_bag.RigConfig()
    seeds = args.seeds[:2] if args.quick else args.seeds
    todo = variants(args.quick)
    if args.only:
        todo = {k: v for k, v in todo.items() if k in args.only}
    args.out.mkdir(parents=True, exist_ok=True)
    runner = Runner(args.out, cfg, args.workers, args.domain_base, args.cache, args.quick)
    runner.log(f"[plain_slam_exp] {len(todo)} variants x seeds {seeds}, workers {args.workers}, "
               f"domains from {args.domain_base}, quick {args.quick}")

    # 1. bags
    base = Sensor()
    wanted = [(v.sensor, s) for v in todo.values() for s in seeds] + [(base, seeds[0]), (base, MAP_SEED)]
    runner.make_bags(wanted)

    # 2. serial runs: alone on the machine
    serial = {}
    serial["base_a"] = runner.run_one("serial_base_a", base, seeds[0])
    serial["base_b"] = runner.run_one("serial_base_b", base, seeds[0])
    serial["slam"] = runner.run_one("serial_slam_err0.2", base, seeds[0], slam=True, slam_set=MAP_SLAM_SET, keep_clouds=True)
    serial["slam_default"] = runner.run_one("serial_slam_default", base, seeds[0], slam=True)
    serial["realtime"] = runner.run_one("serial_realtime", base, seeds[0], mode="realtime")
    repeat = {"max_abs_position_diff_m": float("nan")}
    try:
        a = np.load(args.out / "runs" / "serial_base_a" / "run.npz")["lio_p"]
        b = np.load(args.out / "runs" / "serial_base_b" / "run.npz")["lio_p"]
        repeat = {"max_abs_position_diff_m": float(np.abs(a - b).max()) if a.shape == b.shape else float("nan"),
                  "poses": int(len(a))}
    except (OSError, KeyError) as exc:
        repeat["error"] = repr(exc)
    runner.log(f"[plain_slam_exp] repeat check of the base run: {repeat}")

    # 3. the pool
    jobs = []
    for name, var in todo.items():
        if var.localize:
            continue
        for seed in seeds:
            jobs.append((name, var, seed))
    results = {name: [] for name in todo}
    map_res = None
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(runner.run_one, f"{name}_seed{seed}", var.sensor, seed, var.lio_set, var.slam, var.slam_set): (name, seed)
                   for name, var, seed in jobs}
        map_future = None
        if any(v.localize for v in todo.values()):
            map_future = pool.submit(runner.run_one, f"map_seed{MAP_SEED}", base, MAP_SEED, (), True, MAP_SLAM_SET, None,
                                     "locked", True)
        for fut in concurrent.futures.as_completed(futures):
            results[futures[fut][0]].append(fut.result())
        if map_future is not None:
            map_res = map_future.result()

    # 4. localization in the map of the mapping run
    localization = {}
    if map_res is not None and map_res.get("evaluated") and "slam_online" in map_res:
        map_dir = args.out / "runs" / f"map_seed{MAP_SEED}" / "slam_data"
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            futs = [pool.submit(runner.run_one, f"localize_seed{seed}", base, seed, (), False, (), map_dir) for seed in seeds]
            for fut in futs:
                res = fut.result()
                if res.get("evaluated"):
                    res["absolute_map_error"] = absolute_map_error(args.out / "runs" / res["name"], map_res)
                results["localize"].append(res)
        localization = {"map_run": brief(map_res),
                        "absolute_error_rmse": stat_block(results["localize"], get("absolute_map_error.rmse")),
                        "absolute_error_max": stat_block(results["localize"], get("absolute_map_error.max")),
                        "absolute_error_last": stat_block(results["localize"], get("absolute_map_error.last"))}

    # 5. statistics
    summary = {}
    for name, var in todo.items():
        runs = sorted(results[name], key=lambda r: r["seed"])
        block = aggregate(runs, var.slam)
        block.update({"group": var.group, "label": var.label, "note": var.note, "sensor": dataclasses.asdict(var.sensor),
                      "lio_set": dict(var.lio_set), "slam_set": dict(var.slam_set), "slam": var.slam,
                      "runs": [brief(r) for r in runs]})
        summary[name] = block
    # Paired difference to the base run with the same seed (the same path, the same random streams).
    base_ate = {r["seed"]: (r.get("lio") or {}).get("ate_rmse") for r in results.get("base", [])}
    for name, var in todo.items():
        if var.slam or name == "base":
            continue
        diffs = [r["lio"]["ate_rmse"] - base_ate[r["seed"]] for r in results[name]
                 if "lio" in r and base_ate.get(r["seed"]) is not None]
        summary[name]["ate_rmse_minus_base"] = metrics.summary(diffs)
    meta0 = json.loads((runner.bags[(base, seeds[0])] / "rig_meta.json").read_text())
    doc = {
        "what": "plain_slam_ros2 on a simulated rig with ground truth. Lesson: integrations/plain_slam/README.md",
        "quick": args.quick, "seeds": seeds, "workers": args.workers, "out": str(args.out),
        "host": serial["base_a"].get("host"), "rmw": serial["base_a"].get("rmw"),
        "node_commit": subprocess.run(["git", "-C", str(REPO / "third_party" / "plain_slam_ros2"), "rev-parse", "HEAD"],
                                      capture_output=True, text=True).stdout.strip(),
        "rig": {"path": dataclasses.asdict(cfg.path), "lidar": dataclasses.asdict(cfg.lidar),
                "imu_noise_scale_1": dataclasses.asdict(cfg.imu_noise), "imu_rate_hz": cfg.imu_rate,
                "gravity": cfg.gravity, "base_range_sigma_m": make_bag.BASE_RANGE_SIGMA,
                "scans": meta0["scans"], "imu_samples": meta0["imu_samples"], "duration_s": meta0["duration_s"],
                "path_length_m": meta0["path_length_m"], "points_per_scan_mean": meta0["points_per_scan_mean"],
                "bag_bytes": meta0["bag_bytes"]},
        "diverged_rule": f"ATE RMSE above {replay.DIVERGED_ATE} m, or a value that is not finite",
        "interval": "ci95 = half width of the 95 % Student t interval of the mean over the seeds",
        "serial": {k: brief(v) for k, v in serial.items()},
        "repeat_check": repeat,
        "variants": summary,
        "localization": localization,
        "total_wall_s": time.time() - t_start,
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(doc, indent=1, default=float))
    runner.log(f"[plain_slam_exp] wrote {args.results} ({args.results.stat().st_size / 1e3:.0f} kB)")

    if not args.keep_bags:
        freed = 0
        for path in runner.bags.values():
            if path.parent == args.out / "bags" and path.is_dir():
                freed += sum(f.stat().st_size for f in path.glob("*"))
                shutil.rmtree(path)
        runner.log(f"[plain_slam_exp] removed the bags of this study ({freed / 1e9:.1f} GB). "
                   "make_bag.py writes each of them again from its seed.")
    failed = [f for block in summary.values() for f in block["failures"]]
    runner.log(f"[plain_slam_exp] done in {time.time() - t_start:.0f} s, {sum(len(v) for v in results.values())} pool runs, "
               f"{len(failed)} with a failure text")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
