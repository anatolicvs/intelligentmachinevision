"""Sim2sim evaluation of the G1 walking policy in CPU MuJoCo, and the results file.

  python -m real2sim2real.robots.g1_loco.evaluate run --onnx RUN/policy.onnx --out RUN/eval.json
  python -m real2sim2real.robots.g1_loco.evaluate report --runs RUN1 RUN2 ... --out real2sim2real/results/g1_loco.json

"run" plays EPISODES episodes of SECONDS s for each condition: no payload, and a point mass of
PAYLOAD kg at one palm (side drawn per episode; a real mass in the model, while training used a
force). Commands: a new random command every 3 to 8 s (arms.sample_command, 20 % stand still).
Arms and fingers: random smooth targets (arms.TargetSequence). Episode seeds are fixed, so all
policies see the same commands, arm motions and payload sides.

Metrics. A step counts for tracking when the command has been constant for at least SETTLE_S.
- step error: |v - command| per axis on the counted steps (v from the pelvis velocimeter and gyro).
- segment error: |mean v - command| over the counted part of each walking segment of at least 1 s;
  this removes the in-step sway of the gait.
- stand drift: mean planar speed and |yaw rate| on counted steps of stand-still segments.
- fall: pelvis below 0.4 m or torso tilt above 72 degrees; the episode stops there.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from . import arms as A  # noqa: E402
from . import layout as L  # noqa: E402

SETTLE_S = 1.0
CMD_HOLD_S = (3.0, 8.0)


def run_episode(args) -> dict:
    onnx_path, ep, seed, seconds, payload_kg = args
    from .player import G1LocoPlayer
    rng = np.random.default_rng([seed, ep])
    side = ("left", "right")[int(rng.integers(2))]
    player = G1LocoPlayer(onnx_path, payload=(side, payload_kg) if payload_kg > 0 else None)
    ix = player.ix
    arm = A.TargetSequence(ix.default_arm, ix.arm_range, rng)
    hand = A.TargetSequence(ix.default_hand, ix.hand_range, rng)
    cmd = A.sample_command(rng)
    hold = rng.uniform(*CMD_HOLD_S)
    player.reset(yaw=float(rng.uniform(-np.pi, np.pi)), command=cmd, arm_pose=arm.current())
    n = int(round(seconds / L.CTRL_DT))
    since = 0.0
    seg_id = 0
    rows = []   # seg_id, settled, cmd(3), v(3)
    fell_at = None
    for t in range(n):
        player.step(cmd, arm.current(), hand.current())
        arm.advance(L.CTRL_DT)
        hand.advance(L.CTRL_DT)
        since += L.CTRL_DT
        if player.fallen():
            fell_at = (t + 1) * L.CTRL_DT
            break
        rows.append([seg_id, since >= SETTLE_S, *cmd, *player.base_velocity()])
        if since >= hold:
            cmd, hold, since, seg_id = A.sample_command(rng), rng.uniform(*CMD_HOLD_S), 0.0, seg_id + 1
    return {"ep": ep, "side": side, "fell_at": fell_at, "rows": np.asarray(rows, dtype=np.float64)}


def _wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def summarize(eps: list[dict]) -> dict:
    falls = [e for e in eps if e["fell_at"] is not None]
    rows = np.concatenate([e["rows"] for e in eps if len(e["rows"])], axis=0)
    settled = rows[:, 1] > 0
    walk = np.linalg.norm(rows[:, 2:5], axis=1) >= L.STAND_EPS
    w = settled & walk
    s = settled & ~walk
    err = np.abs(rows[:, 5:8] - rows[:, 2:5])
    seg_xy, seg_yaw = [], []
    for e in eps:
        r = e["rows"]
        if not len(r):
            continue
        for sid in np.unique(r[:, 0]):
            m = (r[:, 0] == sid) & (r[:, 1] > 0)
            if m.sum() * L.CTRL_DT < 1.0 or np.linalg.norm(r[m][0, 2:5]) < L.STAND_EPS:
                continue
            mv = r[m, 5:8].mean(axis=0)
            c = r[m][0, 2:5]
            seg_xy.append(float(np.linalg.norm(mv[:2] - c[:2])))
            seg_yaw.append(float(abs(mv[2] - c[2])))
    r4 = lambda x: round(float(x), 4)  # noqa: E731
    return {
        "episodes": len(eps), "falls": len(falls), "fall_rate": r4(len(falls) / len(eps)),
        "fall_rate_ci95": _wilson(len(falls), len(eps)),
        "mean_fall_time_s": r4(np.mean([e["fell_at"] for e in falls])) if falls else None,
        "walk_steps": int(w.sum()), "stand_steps": int(s.sum()),
        "step_abs_err_vx": r4(err[w, 0].mean()), "step_abs_err_vy": r4(err[w, 1].mean()),
        "step_abs_err_yaw": r4(err[w, 2].mean()),
        "step_err_xy_l2": r4(np.linalg.norm(rows[w, 5:7] - rows[w, 2:4], axis=1).mean()),
        "walk_segments": len(seg_xy),
        "segment_err_xy_l2_mean": r4(np.mean(seg_xy)) if seg_xy else None,
        "segment_err_xy_l2_p90": r4(np.percentile(seg_xy, 90)) if seg_xy else None,
        "segment_err_yaw_mean": r4(np.mean(seg_yaw)) if seg_yaw else None,
        "stand_drift_speed_mean": r4(np.linalg.norm(rows[s, 5:7], axis=1).mean()) if s.any() else None,
        "stand_drift_yaw_mean": r4(np.abs(rows[s, 7]).mean()) if s.any() else None,
        "fall_sides": {k: sum(1 for e in falls if e["side"] == k) for k in ("left", "right")},
    }


def evaluate(onnx_path: str, episodes: int, seconds: float, payloads: list[float], seed: int, workers: int) -> dict:
    out = {"onnx": str(onnx_path), "episodes": episodes, "seconds": seconds, "seed": seed, "settle_s": SETTLE_S,
           "cmd_hold_s": list(CMD_HOLD_S), "conditions": {}}
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        for kg in payloads:
            t0 = time.time()
            eps = pool.map(run_episode, [(str(onnx_path), i, seed, seconds, kg) for i in range(episodes)])
            name = "no_payload" if kg == 0 else f"payload_{kg:g}kg_one_hand"
            out["conditions"][name] = {"payload_kg": kg, **summarize(eps), "wall_s": round(time.time() - t0, 1)}
            print(f"[eval] {name}: {json.dumps(out['conditions'][name])}", flush=True)
    return out


def _curve(run: Path) -> dict:
    recs = [json.loads(x) for x in (run / "progress.jsonl").read_text().splitlines() if x.strip()]
    ev = [r for r in recs if "eval/episode_reward" in r]
    pick = lambda r: {"step": r["step"], "wall_s": r["wall_s"],  # noqa: E731
                      "eval_reward": round(r["eval/episode_reward"], 2),
                      "eval_episode_length": round(r.get("eval/avg_episode_length", float("nan")), 1)}
    keys = ("eval/episode_reward/tracking_lin_vel", "eval/episode_reward/tracking_ang_vel",
            "eval/episode_reward/termination")
    return {"n_evals": len(ev), "first": pick(ev[0]) if ev else None, "last": pick(ev[-1]) if ev else None,
            "best_eval_reward": round(max(r["eval/episode_reward"] for r in ev), 2) if ev else None,
            "last_terms": {k.split("/")[-1]: round(ev[-1][k], 3) for k in keys if ev and k in ev[-1]},
            "eval_reward_by_step": [[r["step"], round(r["eval/episode_reward"], 2)] for r in ev]}


def _public(p: Path) -> str:
    """A path under the data folder, written as $IMV_DATA/..., so results files hold no machine paths."""
    s = str(Path(p).resolve())
    for root in (os.environ.get("IMV_DATA"), str(Path.home() / "imv_data")):
        if root:
            r = str(Path(root).resolve())
            if s.startswith(r + os.sep):
                return "$IMV_DATA" + s[len(r):]
    return Path(p).name


def _score(ev: dict) -> tuple[float, float]:
    """Rank: falls over both conditions first, then the walking-segment error."""
    c = ev["conditions"].values()
    seg = [x["segment_err_xy_l2_mean"] for x in c if x["segment_err_xy_l2_mean"] is not None]
    return (sum(x["fall_rate"] for x in c), float(np.mean(seg)) if seg else float("inf"))


def select_best(runs: list[Path], dest: Path) -> Path | None:
    """Copy the best evaluated run (policy, meta, layout samples, eval) to dest; return the run folder."""
    import shutil
    scored = [(_score(json.loads((r / "eval.json").read_text())), r) for r in runs if (r / "eval.json").exists()]
    if not scored:
        return None
    best = min(scored, key=lambda x: x[0])[1]
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("policy.onnx", "policy_meta.json", "obs_crosscheck.npz", "eval.json", "params.pkl"):
        if (best / name).exists():
            shutil.copy2(best / name, dest / name)
    (dest / "SELECTED_RUN").write_text(str(best) + "\n")
    return best


def report(runs: list[Path], out: Path, select_dir: Path | None = None, bench: list[Path] = ()) -> dict:
    selected = select_best(runs, select_dir) if select_dir is not None else None
    res = {"task": "G1 with hands: walking policy (legs and waist) under random arm motion and payload",
           "report_job_id": os.environ.get("SLURM_JOB_ID"), "runs": []}
    if bench:
        rows = [json.loads(Path(b).read_text()) for b in bench]
        res["bench_env_steps_per_s"] = {"job_id": rows[0].get("slurm_job_id"),
                                        "results": [r for x in rows for r in x["results"]]}
    for run in runs:
        cfg = json.loads((run / "config.json").read_text())
        item = {"run": run.name, "dir": _public(run), "train_job_id": cfg.get("slurm_job_id"), "seed": cfg["seed"],
                "num_timesteps": cfg["ppo"]["num_timesteps"], "num_envs": cfg["ppo"]["num_envs"],
                "domain_randomization": cfg["domain_randomization"], "devices": cfg["devices"],
                "curve": _curve(run)}
        for name in ("train_summary.json", "policy_meta.json", "eval.json"):
            if (run / name).exists():
                d = json.loads((run / name).read_text())
                if name == "policy_meta.json":
                    d = {k: d[k] for k in ("check_onnx_vs_jax_max_abs", "check_obs_layout_max_abs", "versions",
                                           "slurm_job_id", "params")}
                if name == "eval.json":
                    d["onnx"] = _public(Path(d["onnx"]))
                item[name.removesuffix(".json")] = d
        res["runs"].append(item)
    if selected is not None:
        res["selected_policy"] = {"run": selected.name, "copied_to": _public(select_dir / "policy.onnx"),
                                  "rule": "fewest falls over both conditions, then lowest walking-segment error"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--onnx", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--episodes", type=int, default=100)
    r.add_argument("--seconds", type=float, default=20.0)
    r.add_argument("--payloads", type=float, nargs="+", default=[0.0, 0.3])
    r.add_argument("--seed", type=int, default=2026)
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p = sub.add_parser("report")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--select-best", default=None, help="copy the best run to this folder")
    p.add_argument("--bench", nargs="*", default=[], help="bench.py result files to include")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        res = evaluate(a.onnx, a.episodes, a.seconds, a.payloads, a.seed, a.workers)
        res["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
        Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    else:
        report([Path(x) for x in a.runs], Path(a.out), a.select_best and Path(a.select_best),
               [Path(b) for b in a.bench])


if __name__ == "__main__":
    main()
