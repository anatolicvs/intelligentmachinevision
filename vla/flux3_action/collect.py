# SPDX-License-Identifier: Apache-2.0
"""Collect scripted-expert demonstrations of the Franka bowl task as a LeRobot v3 dataset.

    python -m vla.flux3_action.collect --out DIR --repo-id local/NAME --task both --seeds 0:20 --workers 8
    python -m vla.flux3_action.collect --out DIR --repo-id local/NAME --task both --seeds 0:0 \
        --extra-seeds-file failures.txt

--seeds A:B runs seeds A..B-1 for each task of --task. --extra-seeds-file adds lines "task seed" (for
example "red 20017"); a (task, seed) pair is collected once. Each job runs the expert twice from the same
seed: first without cameras to find out whether it succeeds, then, for a success only, again with the
recorded actions and the three cameras, frame by frame into the dataset. The simulation is deterministic,
so the second run repeats the first; the writer checks this. Failed jobs are skipped and listed with the
reason in DIR/collect_report.json.

With --workers N > 1, each worker process writes its own part dataset (DIR.parts/part-XXX); the parts are
then merged into DIR in job order and removed. With MUJOCO_GL=egl, each EGL device id 0..n_gpus-1 is first
tested in a fresh process; ids that fail or render in software are left out, and the workers take turns on
the others. A worker that dies is reported with its exit reason and retried once on the default device.

Features (the DROID contract of the FLUX 3 Action package): three 360 x 640 RGB videos
(wrist_image_left, exterior_image_1_left, exterior_image_2_left), observation.state float32 (8,),
action float32 (8,), the instruction as the task string, 15 fps.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from vla.flux3_action import pins

ROBOT_TYPE = "franka"
STATE_NAMES = [f"joint_{i}" for i in range(7)] + ["gripper"]
# sim camera -> dataset key
CAMERA_KEYS = {"wrist": pins.CAMERA_KEYS[0], "left": pins.CAMERA_KEYS[1], "right": pins.CAMERA_KEYS[2]}


def features() -> dict:
    """LeRobot feature spec: videos as (H, W, C) uint8, state and action as float32 (8,)."""
    h, w = pins.CAMERA_HW
    out = {key: {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
           for key in CAMERA_KEYS.values()}
    out["observation.state"] = {"dtype": "float32", "shape": (8,), "names": list(STATE_NAMES)}
    out["action"] = {"dtype": "float32", "shape": (8,), "names": list(STATE_NAMES)}
    return out


def frame(obs: dict, action, instruction: str) -> dict:
    """One dataset frame from an env observation and the action taken in it."""
    out = {key: obs[cam] for cam, key in CAMERA_KEYS.items()}
    out["observation.state"] = np.asarray(obs["state"], dtype=np.float32)
    out["action"] = np.asarray(action, dtype=np.float32)
    out["task"] = instruction
    return out


def parse_jobs(tasks: list[str], seeds: str | None, extra_file: str | None) -> list[tuple[str, int]]:
    """(task, seed) jobs: the --seeds range for each task, then the extra file; duplicates dropped."""
    from vla.flux3_action.sim import TASKS

    jobs: list[tuple[str, int]] = []
    if seeds:
        m = re.fullmatch(r"\s*(-?\d+)\s*:\s*(-?\d+)\s*", seeds)
        if not m:
            raise SystemExit(f"--seeds must be A:B, got {seeds!r}")
        a, b = int(m.group(1)), int(m.group(2))
        jobs += [(t, s) for s in range(a, b) for t in tasks]
    if extra_file:
        for n, line in enumerate(Path(extra_file).read_text().splitlines(), 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2 or parts[0] not in TASKS or not re.fullmatch(r"-?\d+", parts[1]):
                raise SystemExit(f"{extra_file}:{n}: expected 'task seed' with task in {sorted(TASKS)}, got {line!r}")
            jobs.append((parts[0], int(parts[1])))
    seen, unique = set(), []
    for job in jobs:
        if job not in seen:
            seen.add(job)
            unique.append(job)
    return unique


def _gpu_count() -> int:
    """Visible GPUs: CUDA_VISIBLE_DEVICES if set, else the NVIDIA device files."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        return len([d for d in cvd.split(",") if d.strip() and d.strip() != "-1"])
    return len([p for p in Path("/dev").glob("nvidia*") if re.fullmatch(r"nvidia\d+", p.name)])


_PROBE = ("import mujoco\n"
          "from OpenGL import GL\n"
          "m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=\"0.1\"/></worldbody></mujoco>')\n"
          "r = mujoco.Renderer(m, 16, 16)\n"
          "r.update_scene(mujoco.MjData(m))\n"
          "assert r.render().shape == (16, 16, 3)\n"
          "print(GL.glGetString(GL.GL_VENDOR).decode(), '|', GL.glGetString(GL.GL_RENDERER).decode())\n")
SOFTWARE_GL = ("llvmpipe", "softpipe", "swrast", "software")


def egl_devices(n: int) -> list[int]:
    """Values of MUJOCO_EGL_DEVICE_ID in 0..n-1 that render on a GPU, each tried in a fresh process.

    An id whose context does not open, does not render, or renders in software is left out.
    """
    procs = {k: subprocess.Popen([sys.executable, "-c", _PROBE], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 env=dict(os.environ, MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=str(k)))
             for k in range(n)}
    good = []
    for k, p in procs.items():
        try:
            out, err = p.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            p.kill()
            out, err = b"", b"timeout"
        gl = out.decode(errors="replace").strip().splitlines()[-1:] or [""]
        if p.returncode == 0 and not any(w in gl[0].lower() for w in SOFTWARE_GL):
            good.append(k)
            print(f"[collect] EGL device {k}: {gl[0]}", flush=True)
        else:
            last = err.decode(errors="replace").strip().splitlines()[-1:] or [gl[0]]
            print(f"[collect] EGL device {k} left out (exit {p.returncode}): {last[0]}", flush=True)
    return good


def _exit_reason(code: int | None) -> str:
    if code is None:
        return "no exit code"
    if code < 0:
        try:
            return f"killed by {signal.Signals(-code).name}"
        except ValueError:
            return f"killed by signal {-code}"
    return f"exit code {code}"


def video_frame_mismatches(root: str | Path, decode: bool) -> list[dict]:
    """Episodes and cameras whose number of video frames differs from the number of rows.

    The frames of an episode are those whose time falls in the episode's [from_timestamp, to_timestamp)
    window of its video file; a frame outside every window is reported as well. decode=True decodes each
    frame, decode=False counts the packets of the stream.
    """
    import av
    import pandas as pd

    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    half = 0.5 / info["fps"]
    records = pd.concat([pd.read_parquet(p) for p in sorted((root / "meta" / "episodes").rglob("*.parquet"))]
                        ).to_dict("records")
    times: dict[Path, np.ndarray] = {}
    counted: dict[Path, int] = {}
    bad = []
    for key in CAMERA_KEYS.values():
        for r in records:
            path = root / info["video_path"].format(video_key=key, chunk_index=int(r[f"videos/{key}/chunk_index"]),
                                                    file_index=int(r[f"videos/{key}/file_index"]))
            if path not in times:
                with av.open(str(path)) as container:
                    stream = container.streams.video[0]
                    items = container.decode(stream) if decode else container.demux(stream)
                    times[path] = np.array([float(x.pts * x.time_base) for x in items if x.pts is not None])
                counted[path] = 0
            t = times[path]
            n = int(((t >= r[f"videos/{key}/from_timestamp"] - half) & (t < r[f"videos/{key}/to_timestamp"] - half)).sum())
            counted[path] += n
            if n != int(r["length"]):
                bad.append({"episode_index": int(r["episode_index"]), "camera": key, "rows": int(r["length"]),
                            "frames": n})
    for path, n in counted.items():
        if n != len(times[path]):
            bad.append({"file": str(path.relative_to(root)), "frames_outside_episodes": len(times[path]) - n})
    return bad


def collect_part(jobs: list[tuple[str, int]], root: str, repo_id: str, noise: float, max_steps: int,
                 encoder_threads: int | None) -> dict:
    """Run the jobs in this process and write the successes to a dataset at root (created on the first one)."""
    from vla.flux3_action import sim

    ds = None
    episodes, skipped = [], []
    t_sim = t_write = t_setup = 0.0
    for task, seed in jobs:
        t0 = time.perf_counter()
        env = sim.FrankaBowlEnv(task, seed, max_steps=max_steps, render=False)
        actions, _, ok = sim.run_expert(env, noise=noise, seed=seed)
        t_sim += time.perf_counter() - t0
        if not ok:
            skipped.append({"task": task, "seed": seed, "reason": f"expert did not succeed in {max_steps} steps"})
            continue
        if ds is None:
            t0 = time.perf_counter()
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            # the encoder queue holds a whole episode, so add_frame never drops a frame
            ds = LeRobotDataset.create(repo_id=repo_id, fps=sim.FPS, features=features(), root=root,
                                       robot_type=ROBOT_TYPE, use_videos=True, streaming_encoding=True,
                                       encoder_queue_maxsize=max_steps + 1, encoder_threads=encoder_threads)
            t_setup += time.perf_counter() - t0
        t0 = time.perf_counter()
        env.render = True
        try:
            obs = env.reset()
        except Exception:  # the EGL device of this worker does not open: use the default device
            if "MUJOCO_EGL_DEVICE_ID" not in os.environ:
                raise
            os.environ.pop("MUJOCO_EGL_DEVICE_ID")
            sim._RENDERERS.clear()
            obs = env.reset()
        for a in actions:
            ds.add_frame(frame(obs, a, env.instruction))
            obs, _ = env.step(a)
        if not env.success() or env.t != len(actions):
            ds.clear_episode_buffer()
            skipped.append({"task": task, "seed": seed, "reason": "replay with cameras differs from the first run"})
        else:
            ds.save_episode(parallel_encoding=False)
            episodes.append({"task": task, "seed": seed, "frames": len(actions)})
        env.render = False
        t_write += time.perf_counter() - t0
    t_check = 0.0
    if ds is not None:
        t0 = time.perf_counter()
        ds.finalize()
        t_setup += time.perf_counter() - t0
        t0 = time.perf_counter()
        bad = video_frame_mismatches(root, decode=True)
        t_check = time.perf_counter() - t0
        if bad:
            raise RuntimeError(f"video frames differ from rows in {root}: {bad[:6]}")
    return {"root": root if ds is not None else None, "episodes": episodes, "skipped": skipped, "jobs": len(jobs),
            "seconds_sim": t_sim, "seconds_render_write": t_write, "seconds_setup": t_setup, "seconds_check": t_check}


def _worker(args: tuple) -> None:
    """Entry of a worker process: run collect_part and write its result next to the part dataset."""
    import faulthandler
    import traceback

    jobs, root, repo_id, noise, max_steps, encoder_threads, result_path = args
    faulthandler.enable()  # a native crash (EGL, codec) prints the Python stack to stderr
    tag = f"[collect worker {Path(root).name} EGL={os.environ.get('MUJOCO_EGL_DEVICE_ID', 'default')}]"
    try:
        import torch

        torch.set_num_threads(1)
        res = collect_part(jobs, root, repo_id, noise, max_steps, encoder_threads)
    except BaseException:
        print(f"{tag} failed on jobs {jobs}:\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        raise
    Path(result_path).write_text(json.dumps(res))


def save_reset_frames(jobs: list[tuple[str, int]], out_dir: Path) -> list[str]:
    """PNG of each camera at reset for the given jobs."""
    from PIL import Image

    from vla.flux3_action import sim

    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for task, seed in jobs:
        obs = sim.FrankaBowlEnv(task, seed).reset()
        for cam in sim.CAMERAS:
            name = f"{task}_seed{seed}_{cam}.png"
            Image.fromarray(obs[cam]).save(out_dir / name)
            names.append(name)
    return names


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="dataset root; must not exist")
    ap.add_argument("--repo-id", required=True, help="dataset name, for example local/franka_bowl")
    ap.add_argument("--task", choices=("red", "green", "both"), default="both")
    ap.add_argument("--seeds", help="A:B, seeds A..B-1 for each task")
    ap.add_argument("--extra-seeds-file", help="text file with lines 'task seed'")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--noise", type=float, default=0.0, help="expert waypoint and timing noise scale in [0, 1]")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--encoder-threads", type=int, default=2, help="codec threads per camera stream")
    ap.add_argument("--frames", type=int, default=0, help="save reset PNGs of the first K jobs to DIR/frames")
    args = ap.parse_args(argv)
    os.environ.setdefault("SVT_LOG", "1")  # SVT-AV1 prints errors only

    out = Path(args.out).expanduser().resolve()
    if out.exists():
        print(f"[collect] {out} exists; choose a new --out", file=sys.stderr)
        return 2
    tasks = ["red", "green"] if args.task == "both" else [args.task]
    jobs = parse_jobs(tasks, args.seeds, args.extra_seeds_file)
    if not jobs:
        print("[collect] no jobs: give --seeds A:B with A < B or --extra-seeds-file", file=sys.stderr)
        return 2
    workers = max(1, min(args.workers, len(jobs)))
    print(f"[collect] {len(jobs)} jobs, {workers} workers -> {out}", flush=True)
    t0 = time.time()

    if workers == 1:
        results = [collect_part(jobs, str(out), args.repo_id, args.noise, args.max_steps, args.encoder_threads)]
    else:
        import importlib
        import multiprocessing as mp
        import threading

        # the merge code (torch, LeRobot) loads while the workers run
        loader = threading.Thread(target=importlib.import_module, args=("lerobot.datasets.aggregate",), daemon=True)
        loader.start()
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[var] = "1"
        devices = egl_devices(_gpu_count()) if os.environ.get("MUJOCO_GL") == "egl" else []
        if devices:
            print(f"[collect] EGL devices in use: {devices}", flush=True)
        parts = Path(f"{out}.parts")
        if parts.exists():
            shutil.rmtree(parts)
        parts.mkdir(parents=True)
        # contiguous blocks keep the merged dataset in job order
        bounds = [round(i * len(jobs) / workers) for i in range(workers + 1)]
        blocks = [jobs[bounds[i]:bounds[i + 1]] for i in range(workers)]
        result_paths = [parts / f"part-{i:03d}.json" for i in range(workers)]
        ctx = mp.get_context("spawn")

        def run(indices: list[int], use_devices: bool) -> list[int]:
            """Start one process per block index, wait, return the indices that failed."""
            procs = {}
            for n, i in enumerate(indices):
                shutil.rmtree(parts / f"part-{i:03d}", ignore_errors=True)
                if use_devices and devices:
                    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(devices[n % len(devices)])  # read at child start
                else:
                    os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
                procs[i] = ctx.Process(target=_worker, args=((blocks[i], str(parts / f"part-{i:03d}"),
                                                              f"{args.repo_id}_part{i:03d}", args.noise,
                                                              args.max_steps, args.encoder_threads,
                                                              str(result_paths[i])),))
                procs[i].start()
            os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
            bad = []
            for i, p in procs.items():
                p.join()
                if p.exitcode != 0 or not result_paths[i].exists():
                    print(f"[collect] worker {i} ({len(blocks[i])} jobs) failed: {_exit_reason(p.exitcode)}",
                          file=sys.stderr, flush=True)
                    bad.append(i)
            return bad

        failed = run(list(range(workers)), use_devices=True)
        if failed:
            print(f"[collect] retrying workers {failed} once on the default EGL device", file=sys.stderr, flush=True)
            failed = run(failed, use_devices=False)
        if failed:
            print(f"[collect] workers {failed} failed twice; parts kept in {parts}", file=sys.stderr)
            return 1
        results = [json.loads(rp.read_text()) for rp in result_paths]
        roots = [r["root"] for r in results if r["root"]]
        loader.join()
        if roots:
            from lerobot.datasets.aggregate import aggregate_datasets

            aggregate_datasets(repo_ids=[f"{args.repo_id}_{Path(r).name.replace('-', '')}" for r in roots],
                               aggr_repo_id=args.repo_id, roots=[Path(r) for r in roots], aggr_root=out)
        shutil.rmtree(parts)

    episodes = [e for r in results for e in r["episodes"]]
    skipped = [s for r in results for s in r["skipped"]]
    if not episodes:
        print("[collect] no successful episode; no dataset written", file=sys.stderr)
        return 1
    # every camera keeps every frame: video frame count == rows, per episode (packets of the merged files)
    bad = video_frame_mismatches(out, decode=False)
    if bad:
        rejected = Path(f"{out}.rejected")
        shutil.rmtree(rejected, ignore_errors=True)
        shutil.move(str(out), str(rejected))
        (rejected / "frame_check.json").write_text(json.dumps(bad, indent=1))
        print(f"[collect] video frames differ from rows ({len(bad)} cases, first {bad[0]}); dataset moved to "
              f"{rejected}", file=sys.stderr)
        return 1
    for i, e in enumerate(episodes):
        e["episode_index"] = i
    wall = time.time() - t0
    per_task = {t: {"jobs": sum(1 for j in jobs if j[0] == t), "successes": sum(1 for e in episodes if e["task"] == t)}
                for t in tasks + sorted({j[0] for j in jobs} - set(tasks))}
    lengths = [e["frames"] for e in episodes]
    report = {
        "args": {k: v for k, v in vars(args).items() if k != "out"},
        "jobs": len(jobs),
        "episodes": len(episodes),
        "frames": int(sum(lengths)),
        "per_task": per_task,
        "episode_frames": {"mean": sum(lengths) / len(lengths), "min": min(lengths), "max": max(lengths)},
        "workers": workers,
        "wall_seconds": round(wall, 1),
        "worker_seconds_setup": [round(r["seconds_setup"], 1) for r in results],
        "worker_seconds_per_job": round(sum(r["seconds_sim"] + r["seconds_render_write"] for r in results)
                                        / len(jobs), 3),
        "worker_seconds_sim_per_job": round(sum(r["seconds_sim"] for r in results) / len(jobs), 3),
        "worker_seconds_render_write_per_episode": round(sum(r["seconds_render_write"] for r in results)
                                                         / len(episodes), 3),
        "worker_seconds_frame_check": [round(r["seconds_check"], 1) for r in results],
        "frame_check": "video frames equal rows for every episode and camera",
        "episode_list": episodes,
        "skipped": skipped,
    }
    if args.frames > 0:
        report["reset_frames"] = save_reset_frames(jobs[:args.frames], out / "frames")
    (out / "collect_report.json").write_text(json.dumps(report, indent=1))
    print(f"[collect] {len(episodes)}/{len(jobs)} episodes, {report['frames']} frames, {wall:.0f} s -> {out}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
