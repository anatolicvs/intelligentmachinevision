"""poses.lingbot against poses.colmap on the 49 OmniWorld-Game sequences (ours, Apache-2.0).

The frames, the import and the path error are those of the COLMAP step of run.py: 100 frames, every second one of
the first 200. Two results come from one run of the plugin: the poses of the network alone, and its output after the
checked refinement.

  run       one JSON file for each sequence in OUT/lingbot; a finished sequence is skipped
  report    means, medians and 95 % bootstrap intervals, beside the COLMAP rows of results/omniworld_geometry.json

    python -m real2sim2real.benchmarks.omniworld.lingbot run --out OUT --workers 4 --gpus 4
    python -m real2sim2real.benchmarks.omniworld.lingbot report --out OUT
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import data as D
from . import metrics as M
from . import run as R

DEST = R.REPO / "real2sim2real/results/omniworld_lingbot.json"
COLMAP = R.REPO / "real2sim2real/results/omniworld_geometry.json"


def pose_errors(c2w: np.ndarray, gt: np.ndarray) -> dict:
    e = M.trajectory_errors(c2w, gt)
    e["ate_over_path"] = e["ate"] / max(R.path_length(gt), 1e-12)
    e["registered"] = len(c2w)
    return e


def one(seq_path: str, out: str) -> str:
    from real2sim2real.core import dispatch
    from real2sim2real.plugins.poses import read_cameras
    uid, split = Path(seq_path).name.split("_split-")
    seq = D.Sequence(Path(seq_path), uid, int(split))
    dest = Path(out) / "lingbot" / f"{seq.name}.json"
    if dest.exists():
        return f"{seq.name} done before"
    b = R.scene_of(Path(out), seq)
    frames = b.root.parent / f"{seq.name}_frames"
    frames.mkdir(parents=True, exist_ok=True)
    ids = R.sampled_frames()
    for k, i in enumerate(ids):
        link = frames / f"{k:06d}.png"
        if not link.is_symlink():
            link.symlink_to(seq.path / "image" / f"{i:06d}.png")
    dispatch.run(b, "capture.images", {"path": str(frames), "max_frames": R.PIPE_FRAMES})
    t0 = time.time()
    result = dispatch.run(b, "poses.lingbot", {}, timeout=R.STAGE_TIMEOUT_S)
    seconds = time.time() - t0
    folder = b.stage_dir("poses", "poses.lingbot")
    gt = seq.poses_c2w()[ids]
    cams = read_cameras(folder / "cameras.json")
    res = {"network": pose_errors(np.load(folder / "network.npz")["T_wc"], gt),
           "output": pose_errors(np.linalg.inv(cams["T_cw"]), gt[cams["index"]]), "stage_seconds": seconds, "plugin": result}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=1, default=float) + "\n")
    return f"{seq.name} network {res['network']['ate_over_path']:.4f} output {res['output']['ate_over_path']:.4f} " \
           f"refined {result['refined']} {seconds:.0f} s"


def run(out: Path, workers: int, gpus: int) -> None:
    ctx = multiprocessing.get_context("spawn")
    slots = ctx.Queue()
    for i, cores in enumerate(R.core_shares(sorted(os.sched_getaffinity(0)), workers)):
        slots.put((cores, i % max(gpus, 1)))
    failed = 0
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=R.start_worker, initargs=(slots,)) as pool:
        futures = {pool.submit(one, str(s.path), str(out)): s.name for s in D.sequences()}
        for f in as_completed(futures):
            try:
                print("[lingbot]", f.result(), flush=True)
            except Exception as e:
                failed += 1
                print(f"[lingbot] {futures[f]} ERROR {e!r}", flush=True)
    if failed:
        raise SystemExit(f"{failed} sequences failed; run the same line again")


def fallback(colmap: dict | None, output: dict, min_registered: int = 95) -> dict:
    """COLMAP first, poses.lingbot when COLMAP lost frames: a rule that needs no ground truth."""
    return colmap if colmap and colmap.get("registered", 0) >= min_registered else output


def report(out: Path, colmap: Path, dest: Path) -> dict:
    rows = {f.stem: json.loads(f.read_text()) for f in sorted((out / "lingbot").glob("*.json"))}
    main = json.loads(colmap.read_text())["pipeline_per_scene"]
    names = [n for n in rows if n in main]
    poses = {"colmap": {n: main[n] for n in names}, "lingbot_network": {n: rows[n]["network"] for n in names},
             "lingbot_output": {n: rows[n]["output"] for n in names}}
    poses["colmap_then_lingbot"] = {n: fallback(poses["colmap"][n], poses["lingbot_output"][n]) for n in names}
    summary = {}
    for m, d in poses.items():
        good = [n for n in names if R.good_poses(d[n])]
        summary[m] = {k: R.bootstrap([d[n].get(k) for n in names]) for k in ("registered", "ate_over_path", "rpe_rot_deg")}
        summary[m]["good_scenes"] = len(good)
        summary[m]["worst_ate_over_path"] = max(d[n].get("ate_over_path") or 0.0 for n in names)
    refined = [n for n in names if rows[n]["plugin"]["refined"]]
    better = [n for n in refined if rows[n]["output"]["ate"] < rows[n]["network"]["ate"]]
    res = {"scenes": len(names), "frames_per_scene": R.PIPE_FRAMES, "good_rule": R.GOOD_POSES, "summary": summary,
           "refinement": {"accepted": len(refined), "accepted_and_better_than_network": len(better)},
           "seconds": {"lingbot_stage": R.bootstrap([rows[n]["stage_seconds"] for n in names]),
                       "lingbot_network": R.bootstrap([rows[n]["plugin"]["network"]["seconds"] for n in names]),
                       "colmap_stage": R.bootstrap([main[n].get("colmap_seconds") for n in names]),
                       "note": "COLMAP ran on CPU nodes, poses.lingbot on a GPU node"},
           "gpu": sorted({rows[n]["plugin"]["network"]["gpu"] for n in names}),
           "peak_gpu_gib": max(rows[n]["plugin"]["network"]["peak_gpu_gib"] for n in names),
           "weights": sorted({rows[n]["plugin"]["weights"] for n in names}),
           "per_scene": {n: {m: {"registered": d[n].get("registered"), "ate_over_path": d[n].get("ate_over_path")}
                             for m, d in poses.items() if m != "colmap_then_lingbot"}
                         | {"refined": rows[n]["plugin"]["refined"], "reason": rows[n]["plugin"]["refinement"]["reason"],
                            "turn_jumps": rows[n]["plugin"]["turn_jumps"]} for n in names}}
    dest.write_text(json.dumps(res, indent=1, default=float) + "\n")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "report"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--colmap", type=Path, default=COLMAP, help="report: results file of run.py")
    ap.add_argument("--dest", type=Path, default=DEST)
    a = ap.parse_args()
    if a.step == "run":
        a.out.mkdir(parents=True, exist_ok=True)
        run(a.out, a.workers, a.gpus)
    else:
        r = report(a.out, a.colmap, a.dest)
        print(json.dumps({k: r[k] for k in ("scenes", "summary", "refinement", "seconds", "gpu", "peak_gpu_gib")}, indent=1))


if __name__ == "__main__":
    main()
