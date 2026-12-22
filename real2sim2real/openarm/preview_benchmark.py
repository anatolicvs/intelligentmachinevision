"""Does a preview in a second physics engine choose better OpenArm picks than the default plan?

    python -m real2sim2real.openarm.preview_benchmark run --root $R2S_ROOT/openarm_release --out $OUT --seeds 100 200
    python -m real2sim2real.openarm.preview_benchmark report --out $OUT

For each scene, seed and condition, every reachable approach is executed once in MuJoCo. All planners choose from
these outcomes, so they are compared on the same episodes:

  default         demos.openarm_pick: the first reachable approach of its short list (4 tilts, toward the arm)
  first           the same rule on the longer list of the preview: the effect of the list alone
  random          the mean over the reachable approaches (what a choice without information gives)
  preview_mmp     best success rate over 8 noisy copies in Metamorphysics (demos.openarm_preview), three noise seeds
  preview_mmp_success_only   the same, but ties go to the first approach and not to the one with quiet neighbours
  preview_mujoco  best success rate over 8 noisy copies in MuJoCo, the engine of the execution, ties to the first
                  approach: a reference, not a rival
  any             at least one approach works: the ceiling

Conditions: "nominal" gives the planner the true state. "perturbed" gives it a wrong target position and yaw
(5 mm and 0.05 rad standard deviation) and executes with target mass and finger friction changed by up to 30 %.
The seeds of the calibration (1000 and up) and of the older benchmark (0 to 49) are not used here.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

from ..policy.rollout import wilson

REPO = Path(__file__).resolve().parents[2]
JITTER_M, DRAWS, REPEATS = 0.03, 8, 3
SCENES, CONDITIONS = ("video", "truth"), ("nominal", "perturbed")


def _shift(m, d, body: int, xy, yaw: float) -> None:
    """Move a free body by xy and turn it about the vertical through its centre of mass."""
    import mujoco
    a = m.jnt_qposadr[m.body_jntadr[body]]
    com, pos = d.xipos[body].copy(), d.qpos[a:a + 3].copy()
    c, s = np.cos(yaw), np.sin(yaw)
    rel = pos - com
    d.qpos[a:a + 3] = com + [c * rel[0] - s * rel[1] + xy[0], s * rel[0] + c * rel[1] + xy[1], rel[2]]
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), d.qpos[a + 3:a + 7].copy())
    d.qpos[a + 3:a + 7] = q


def _job(args) -> dict:
    rdir, scene, seed, condition, friction = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    from ..core import mmp_preview as V
    from ..plugins import robot_openarm as P
    from ..plugins.robot_openarm_preview import previewed
    from ..robots import tidybot as T
    noise = V.Noise()
    rng = np.random.default_rng([seed, 7])
    err = (rng.normal(0, noise.xy_m, 2), float(rng.normal(0, noise.yaw_rad)))
    keep: dict = {}

    def scale(m, mass: float, fric: float, side: str, target: str) -> None:
        b = m.body(target).id
        m.body_mass[b] *= mass
        m.body_inertia[b] *= mass
        m.geom_friction[P.hand_geoms(m, side), 0] *= fric

    def prepare(m, prng) -> None:
        if condition == "perturbed":
            scale(m, prng.uniform(1 - noise.mass, 1 + noise.mass), prng.uniform(1 - noise.friction, 1 + noise.friction),
                  keep["task"]["arm"], keep["task"]["target"])

    def planner_for(k: int):
        def planner(m, d, task, ik, fp):
            if "cands" not in keep:
                b = m.body(task["target"]).id
                seen = mujoco.MjData(m)
                seen.qpos[:] = d.qpos
                if condition == "perturbed":
                    mujoco.mj_forward(m, seen)
                    _shift(m, seen, b, *err)
                mujoco.mj_forward(m, seen)
                model = mujoco.MjModel.from_xml_path(str(Path(rdir) / task["scene_xml"]))  # nominal mass, friction
                if friction is not None:
                    model.geom_friction[P.hand_geoms(model, task["arm"]), 0] = friction
                t = time.time()
                cands, res = previewed(model, seen, task, ik, T.footprint(model, seen, b), DRAWS * REPEATS, seed)
                keep.update(cands=cands, res=res, mmp_seconds=time.time() - t)
            return (keep["cands"][k].tilt_deg, keep["cands"][k].qs) if k < len(keep["cands"]) else None
        return planner

    keep["task"] = json.loads((Path(rdir) / "task.json").read_text())
    row = {"scene": scene, "seed": seed, "condition": condition, "finger_friction": friction}
    outcomes, k = [], 0
    while True:
        x = P.run_episode(rdir, seed, JITTER_M, friction, planner=planner_for(k), prepare=prepare)
        if not keep["cands"]:
            return {**row, "candidates": []}
        outcomes.append({"approach": keep["cands"][k].key(), "success": x["success"], "mode": x["failure_mode"],
                         "lift_m": round(x["lift_m"], 4)})
        k += 1
        if k == len(keep["cands"]):
            break
    res = keep["res"]
    row.update(candidates=outcomes, mmp_success=res["success"].astype(int).tolist(),
               mmp_neighbour_m=res["neighbour_moved_m"].round(4).tolist(), mmp_seconds=round(keep["mmp_seconds"], 2),
               mmp_hinge_gap_m=res["hinge_gap_m"])
    if friction is None:
        row["mujoco_success"], row["mujoco_seconds"] = _mujoco_preview(rdir, seed, keep, err, condition, scale)
    return row


def _mujoco_preview(rdir, seed, keep, err, condition, scale) -> tuple[list, float]:
    """The same preview in the engine of the execution: 8 noisy copies of the state that the planner believes in.
    Its noise stream differs from the preview in Metamorphysics and never holds the copy without noise."""
    from ..core import mmp_preview as V
    from ..plugins import robot_openarm as P
    nz, t, table = V.draw_noise(DRAWS + 1, V.Noise(), 10_000 + seed), time.time(), []
    task = keep["task"]
    for c in keep["cands"]:
        wins = []
        for j in range(1, DRAWS + 1):
            def planner(m, d, task_, ik, fp, c=c):
                return c.tilt_deg, c.qs

            def prepare(m, prng, j=j):
                scale(m, nz["mass"][j], nz["friction"][j], task["arm"], task["target"])

            def layout(m, d, j=j):
                b = m.body(task["target"]).id
                import mujoco
                mujoco.mj_forward(m, d)
                if condition == "perturbed":
                    _shift(m, d, b, *err)
                    mujoco.mj_forward(m, d)
                _shift(m, d, b, nz["xy"][j], nz["yaw"][j])
            wins.append(int(P.run_episode(rdir, seed, JITTER_M, planner=planner, prepare=prepare, layout=layout)["success"]))
        table.append(wins)
    return table, round(time.time() - t, 2)


# ---------------------------------------------------------------- report

def pick(success: np.ndarray, moved: np.ndarray | None = None) -> int:
    from ..core import mmp_preview as V
    success = np.asarray(success, float)
    return V.choose({"success": success, "neighbour_moved_m": np.zeros_like(success) if moved is None else np.asarray(moved)})


def scores(row: dict, draws: int = DRAWS) -> dict[str, float]:
    """Success of each planner on one episode (0 or 1; a mean over noise seeds or approaches for two of them)."""
    ok = np.array([c["success"] for c in row["candidates"]], float)
    if not len(ok):
        return {k: 0.0 for k in ("default", "first", "random", "preview_mmp", "preview_mmp_success_only", "preview_mujoco", "any")}
    s, mv = np.array(row["mmp_success"]), np.array(row["mmp_neighbour_m"])
    n = s.shape[1] // draws
    part = [slice(i * draws, (i + 1) * draws) for i in range(n)]
    out = {"default": ok[0] if row["candidates"][0]["approach"][0] is None else 0.0, "first": ok[0], "random": ok.mean(),
           "preview_mmp": float(np.mean([ok[pick(s[:, p], mv[:, p])] for p in part])),
           "preview_mmp_success_only": float(np.mean([ok[pick(s[:, p])] for p in part])), "any": ok.max()}
    if "mujoco_success" in row:
        out["preview_mujoco"] = ok[pick(row["mujoco_success"])]
    return out


def bootstrap(x: np.ndarray, seeds: list[int], n: int = 10_000) -> list[float]:
    """95 % interval of the mean. It resamples seeds, because the episodes of one seed share the target layout."""
    keys = sorted(set(seeds))
    per = np.array([np.mean([v for v, s in zip(x, seeds) if s == k]) for k in keys])
    idx = np.random.default_rng(0).integers(0, len(per), (n, len(per)))
    return [float(v) for v in np.percentile(per[idx].mean(1), [2.5, 97.5])]


def summarise(rows: list[dict]) -> dict:
    s = [scores(r) for r in rows]
    n, seeds = len(rows), [r["seed"] for r in rows]
    out = {"episodes": n, "seeds": len(set(seeds)), "unreachable": sum(not r["candidates"] for r in rows),
           "unreachable_default": sum(not r["candidates"] or r["candidates"][0]["approach"][0] is not None for r in rows),
           "planners": {}}
    value = {k: np.array([x[k] for x in s]) for k in s[0]}
    for name, v in value.items():
        entry = {"successes": round(float(v.sum()), 2), "success_rate": float(v.mean()), "bootstrap95": bootstrap(v, seeds)}
        if n == len(set(seeds)) and np.all(v % 1 == 0):
            entry["wilson95"] = list(wilson(int(v.sum()), n))
        for other in ("default", "first", "preview_mujoco"):
            if name.startswith("preview_mmp") or (other != name and other != "preview_mujoco" and name in ("first", "preview_mujoco")):
                entry[f"minus_{other}"] = float((v - value[other]).mean())
                entry[f"minus_{other}_bootstrap95"] = bootstrap(v - value[other], seeds)
        out["planners"][name] = entry
    have = [r for r in rows if r["candidates"]]
    if have:
        ok = np.concatenate([[c["success"] for c in r["candidates"]] for r in have]).astype(bool)
        pred = np.concatenate([np.array(r["mmp_success"]).mean(1) >= 0.5 for r in have])
        out["prediction_mmp"] = {"approaches": len(ok), "true_success": int((ok & pred).sum()),
                                 "false_success": int((~ok & pred).sum()), "missed_success": int((ok & ~pred).sum()),
                                 "true_failure": int((~ok & ~pred).sum())}
        out["by_draws"] = {str(k): float(np.mean([scores(r, k)["preview_mmp"] for r in rows])) for k in (1, 2, 4, 8, 24)}
        out["mmp_core_seconds_per_pick_8_draws"] = float(np.median([r["mmp_seconds"] for r in have]) / REPEATS)
        out["hinge_gap_mm_max"] = float(max(r["mmp_hinge_gap_m"] for r in have) * 1000)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("run", "report"))
    ap.add_argument("--root", type=Path, help="folder with <scene>/robot.openarm")
    ap.add_argument("--out", type=Path, required=True, help="folder for the episode rows")
    ap.add_argument("--seeds", type=int, nargs=2, default=(100, 200))
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th episode")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--result", type=Path, default=REPO / "real2sim2real/results/openarm_preview_benchmark.json")
    a = ap.parse_args(argv)
    if a.mode == "run":
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"
        i, n = map(int, a.shard.split("/"))
        jobs = [(str(a.root / s / "robot.openarm"), s, seed, c, None)
                for seed in range(*a.seeds) for s in SCENES for c in CONDITIONS]
        jobs += [(str(a.root / s / "robot.openarm"), s, seed, "nominal", 0.02)  # control: a slippery hand
                 for seed in range(a.seeds[0], a.seeds[0] + 20) for s in SCENES]
        a.out.mkdir(parents=True, exist_ok=True)
        with mp.get_context("spawn").Pool(a.workers) as pool, open(a.out / f"rows_{i}.jsonl", "w") as f:
            for r in pool.imap_unordered(_job, jobs[i::n]):
                f.write(json.dumps(r) + "\n")
                f.flush()
        return 0
    rows = [json.loads(line) for p in sorted(a.out.glob("rows_*.jsonl")) for line in p.read_text().splitlines()]
    for r in rows:
        if r["candidates"]:
            r["mmp_neighbour_m"] = [[round(x, 4) for x in c] for c in r["mmp_neighbour_m"]]  # float32 tails
    rows.sort(key=lambda r: (r["scene"], r["condition"], str(r["finger_friction"]), r["seed"]))
    from ..core import mmp_preview as V
    main_rows = [r for r in rows if r["finger_friction"] is None]
    table = {f"{s}/{c}": summarise([r for r in main_rows if (r["scene"], r["condition"]) == (s, c)])
             for s in SCENES for c in CONDITIONS}
    table["all"] = summarise(main_rows)
    slip = [r for r in rows if r["finger_friction"] is not None]
    report = {"experiment": __doc__.splitlines()[0], "paper": "arXiv 2612.29337, section III-C (preview before execution)",
              "engine_preview": "metamorphysics 0.1.27 (PyPI, Zlib), CPU", "engine_execution": "MuJoCo 4.0.1",
              "seeds": [min(r["seed"] for r in rows), max(r["seed"] for r in rows)], "jitter_m": JITTER_M,
              "draws": DRAWS, "noise_seeds": REPEATS, "noise": vars(V.Noise()),
              "settings": {"dt_s": V.DT, "substeps": V.SUBSTEPS, "joint_hz": V.JOINT_HZ, "hull_points": V.MAX_HULL_POINTS,
                           "finger_torque_nm": V.TORQUE_NM},
              "table": table,
              "control_friction_0.02": {"approaches_executed": sum(len(r["candidates"]) for r in slip),
                                        "executed_successes": sum(c["success"] for r in slip for c in r["candidates"]),
                                        "preview_success_rate": float(np.mean(np.concatenate(
                                            [np.ravel(r["mmp_success"]) for r in slip if r["candidates"]]))) if slip else None},
              "control_note": "The one executed success is a wedge: palm and both fingers hold the tin by shape, also at friction 0.0001.",
              "rows": rows}
    a.result.write_text(json.dumps(report) + "\n")
    for k, v in table.items():
        print(k, v["episodes"], "unreachable", v["unreachable"], {n: p["successes"] for n, p in v["planners"].items()},
              
              *(f"\n   mmp-{o}: {v['planners']['preview_mmp']['minus_' + o]:+.3f} "
                f"{np.round(v['planners']['preview_mmp']['minus_' + o + '_bootstrap95'], 3).tolist()}"
                for o in ("default", "first", "preview_mujoco")))
    print(report["control_friction_0.02"], a.result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
