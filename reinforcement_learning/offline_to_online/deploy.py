"""Deploy a trained checkpoint in the OGBench MuJoCo environment: fresh episodes, videos, latency, live view.

    PY=$IMV_DATA/offline_to_online/venv/bin/python
    MUJOCO_GL=egl $PY deploy.py --run_dir RUN_DIR [RUN_DIR ...] --episodes 100 --seed 100000 --out OUT_DIR
    MUJOCO_GL=egl $PY deploy.py --run_dir RUNS/s3_compare/*/ --episodes 50 --jobs_per_gpu 8 --video_seed 2 --out OUT
    $PY deploy.py --summarize OUT --results results/deploy.json --media media   # table rows and GIF copies
    $PY deploy.py --run_dir RUN_DIR --live          # MuJoCo viewer window (needs a display)

RUN_DIR is one run folder of train_offline_online.py (flags.json and agent.pt). The script rebuilds the agent from
flags.json, loads agent.pt and plays new episodes whose start states come from seeds that training never used
(training seeds 0 to 9 and, for its environments, seed + 10000, + 20000 and + 30000). It writes
OUT_DIR/deploy_all.json (one summary per run) and, for each run, into OUT_DIR/<run folder name>/:

    deploy.json      success rate with a Wilson 95 % interval, episode lengths, control rate, policy latency
    episode_*.mp4    rendered episodes (--video_episodes, default 2), 20 or 10 frames per second like the control
    episode_0.gif    a small copy of the first video (at most 48 frames, 160 x 120 pixels, 32 colors)
"""
import argparse
import glob
import json
import math
import os
import platform
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

import ogbench  # noqa: E402

from agents import agents  # noqa: E402
from configs import configs  # noqa: E402
from infrastructure import pytorch_util as ptu  # noqa: E402

CONFIG_KEYS = ("hidden_size", "num_layers", "chunk_length", "num_critics")


def wilson(k, n, z=1.96):
    """Wilson score interval of a success rate k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load_agent(run_dir, env):
    """Rebuild the agent of a run from flags.json (the config without its functions) and load agent.pt."""
    with open(os.path.join(run_dir, "flags.json")) as f:
        flags = json.load(f)
    name = flags["agent"]
    cfg = configs[name](flags["env_name"], **{k: flags[k] for k in CONFIG_KEYS if k in flags})
    kwargs = dict(cfg["agent_kwargs"])
    for k, v in flags["agent_kwargs"].items():  # the stored values (alpha, expectile, noise_scale, ...) win
        if not callable(kwargs.get(k)):
            kwargs[k] = v
    agent = agents[name](env.observation_space.shape, env.action_space.shape[-1], **kwargs)
    state = torch.load(os.path.join(run_dir, "agent.pt"), map_location=ptu.device)
    agent.load_state_dict(state)
    agent.eval()
    return agent, flags


def public_path(path):
    """$IMV_DATA/... instead of the absolute path of this machine."""
    path = os.path.abspath(path)
    root = os.path.abspath(os.environ.get("IMV_DATA", os.path.expanduser("~/imv_data")))
    if path.startswith(root + os.sep):
        return "$IMV_DATA/" + os.path.relpath(path, root)
    return os.path.basename(path)


def control_period(env):
    u = env.unwrapped
    if hasattr(u, "_control_timestep"):
        return float(u._control_timestep)
    return float(u.dt)


def mujoco_handles(env):
    u = env.unwrapped
    model = getattr(u, "_model", None) or getattr(u, "model", None)
    data = getattr(u, "_data", None) or getattr(u, "data", None)
    return model, data


def write_mp4(frames, path, fps):
    import cv2
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in frames:
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()


def write_gif(frames, path, fps, size=(160, 120), max_frames=48, colors=32):
    """A small copy for the README (about 200 to 300 kB): 160 x 120 pixels, at most 48 frames, 32 colors."""
    from PIL import Image
    every = max(1, math.ceil(len(frames) / max_frames))
    imgs = [Image.fromarray(fr).resize(size, Image.BILINEAR).convert("P", palette=Image.ADAPTIVE, colors=colors,
                                                                    dither=Image.Dither.NONE)
            for fr in frames[::every]]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 * every / fps), loop=0, optimize=True)


def timed_action(agent, ob, latencies, inference):
    """One control step. `inference` collects the time of the calls that run the networks."""
    plans = not getattr(agent, "_queue", None)  # chunked agent: the networks run only when the chunk is used up
    t0 = time.perf_counter()
    a = agent.get_action(ob)  # returns a NumPy array: the GPU result is already copied back
    dt = time.perf_counter() - t0
    latencies.append(dt)
    if plans:
        inference.append(dt)
    return a


def run_episodes(agent, env, episodes, seed, video_episodes, out):
    period = control_period(env)
    latencies, inference, results = [], [], []
    ob, _ = env.reset(seed=seed - 1)  # warm-up call (CUDA context, kernels): not timed, not counted
    agent.get_action(ob)
    for i in range(episodes):
        ob, _ = env.reset(seed=seed + i)
        if hasattr(agent, "reset"):
            agent.reset()
        frames = [env.render()] if i < video_episodes else None
        done, steps, info = False, 0, {}
        while not done:
            a = timed_action(agent, ob, latencies, inference)
            ob, r, term, trunc, info = env.step(a)
            steps += 1
            done = term or trunc
            if frames is not None:
                frames.append(env.render())
        results.append({"seed": seed + i, "success": float(info.get("success", 0.0)), "length": steps})
        if frames is not None:
            write_mp4(frames, os.path.join(out, f"episode_{i}.mp4"), fps=round(1 / period))
            if i == 0:
                write_gif(frames, os.path.join(out, "episode_0.gif"), fps=round(1 / period))
    return results, latencies, inference


def live(agent, env, seed):
    """Play episodes in the MuJoCo viewer at the control rate of the task, until the window closes."""
    import mujoco.viewer
    period = control_period(env)
    ob, _ = env.reset(seed=seed)
    model, data = mujoco_handles(env)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        episode = 0
        while viewer.is_running():
            t0 = time.perf_counter()
            ob, r, term, trunc, info = env.step(agent.get_action(ob))
            viewer.sync()
            if term or trunc:
                print(f"episode {episode}: success {info.get('success', 0.0)}")
                episode += 1
                ob, _ = env.reset(seed=seed + episode)
                if hasattr(agent, "reset"):
                    agent.reset()
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))


def cpu_name():
    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=100_000)
    ap.add_argument("--video_episodes", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="> 0: CPU threads of PyTorch (default: PyTorch's choice)")
    ap.add_argument("--jobs_per_gpu", type=int, default=0,
                    help="> 0: one process for each run, at most this many on each GPU at the same time")
    ap.add_argument("--video_seed", type=int, default=None,
                    help="record videos only for the runs of this training seed (folder name ..._sd<seed>_...)")
    ap.add_argument("--summarize", default=None, help="OUT folder of earlier calls: write the table rows")
    ap.add_argument("--latency", nargs="*", default=[],
                    help="with --summarize: OUT folders of latency calls (one run per method, nothing else on the device)")
    ap.add_argument("--results", default=None, help="with --summarize: path of the rows (JSON)")
    ap.add_argument("--media", default=None, help="with --summarize: folder for the GIF of the --media_methods")
    ap.add_argument("--media_methods", nargs="*", default=["yours"],
                    help="with --summarize: method name prefixes whose GIF goes to --media (all GIFs: OUT/gifs)")
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize, args.latency, args.results, args.media, args.media_methods)
        return
    if not args.run_dir:
        ap.error("give --run_dir (or --summarize)")
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.jobs_per_gpu > 0 and len(args.run_dir) > 1:
        parallel(args)
        return

    ptu.init_gpu(use_gpu=args.device.startswith("cuda"), gpu_id=0)
    if args.live:
        run_dir = args.run_dir[0]
        with open(os.path.join(run_dir, "flags.json")) as f:
            env_name = json.load(f)["env_name"]
        env = ogbench.make_env_and_datasets(env_name, env_only=True, render_mode=None)
        live(load_agent(run_dir, env)[0], env, args.seed)
        return
    root = args.out or "deploy"
    summaries = [deploy_one(run_dir, os.path.join(root, os.path.basename(os.path.normpath(run_dir))), args)
                 for run_dir in args.run_dir]
    with open(os.path.join(root, "deploy_all.json"), "w") as f:
        json.dump(summaries, f, indent=1)


def run_seed(run_dir):
    """Training seed of a run from its folder name ENV_NAME_sd<seed>_<time>..."""
    tail = os.path.basename(os.path.normpath(run_dir)).split("_sd")[-1]
    return int(tail.split("_")[0])


def parallel(args):
    """One child process for each run, spread over the GPUs; at most --jobs_per_gpu children on a GPU."""
    import subprocess
    gpus = list(range(torch.cuda.device_count())) or [None]
    root = args.out or "deploy"
    os.makedirs(root, exist_ok=True)
    queue, active, load, failed = list(args.run_dir), {}, {g: 0 for g in gpus}, 0
    while queue or active:
        while queue and min(load.values()) < args.jobs_per_gpu:
            gpu = min(gpus, key=lambda g: load[g])
            run_dir = queue.pop(0)
            name = os.path.basename(os.path.normpath(run_dir))
            videos = args.video_episodes if args.video_seed is None or run_seed(run_dir) == args.video_seed else 0
            cmd = [sys.executable, os.path.abspath(__file__), "--run_dir", run_dir, "--out", os.path.join(root, "children", name),
                   "--episodes", str(args.episodes), "--seed", str(args.seed), "--video_episodes", str(videos),
                   "--device", args.device, "--width", str(args.width), "--height", str(args.height)]
            env = dict(os.environ) if gpu is None else dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            log = open(os.path.join(root, f"{name}.log"), "w")
            p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            active[p.pid] = (p, gpu, name, log)
            load[gpu] += 1
        time.sleep(1)
        for pid in list(active):
            p, gpu, name, log = active[pid]
            if p.poll() is not None:
                log.close()
                load[gpu] -= 1
                failed += p.returncode != 0
                del active[pid]
                print(f"[deploy] {name} exit {p.returncode}", flush=True)
    summaries = []
    for d in sorted(glob.glob(os.path.join(root, "children", "*", "*", "deploy.json"))):
        with open(d) as f:
            summaries.append({k: v for k, v in json.load(f).items() if k != "episodes_detail"})
        os.replace(os.path.dirname(d), os.path.join(root, os.path.basename(os.path.dirname(d))))
    import shutil
    shutil.rmtree(os.path.join(root, "children"), ignore_errors=True)
    with open(os.path.join(root, "deploy_all.json"), "w") as f:
        json.dump(summaries, f, indent=1)
    print(f"[deploy] {len(summaries)} runs, {failed} failed", flush=True)
    sys.exit(1 if failed else 0)


def method_of(run_dir):
    """('cube-double', 'fql_a300') from a folder name cube-double_fql_a300_sd2_..."""
    env, _, method = os.path.basename(os.path.normpath(run_dir)).split("_sd")[0].partition("_")
    return env, method


def summarize(root, latency_roots, results, media, media_methods=("yours",)):
    """One row for each task and method: success over all runs (seeds) and episodes, latency from --latency folders."""
    groups = {}
    for path in sorted(glob.glob(os.path.join(root, "*", "deploy.json"))):
        with open(path) as f:
            d = json.load(f)
        groups.setdefault(method_of(os.path.dirname(path)), []).append((os.path.dirname(path), d))
    latency = {}
    for lroot in latency_roots:
        for path in glob.glob(os.path.join(lroot, "*", "deploy.json")):
            with open(path) as f:
                d = json.load(f)
            key = "cpu" if d["device"] == "cpu" else "gpu"
            latency.setdefault(method_of(os.path.dirname(path)), {})[key] = d
    rows = []
    for (env, method), items in sorted(groups.items()):
        k = sum(d["successes"] for _, d in items)
        n = sum(d["episodes"] for _, d in items)
        lo, hi = wilson(k, n)
        per_seed = [d["success_rate"] for _, d in items]
        lat = latency.get((env, method), {})
        row = {
            "env_name": env, "agent": method, "base_agent": items[0][1].get("agent", method),
            "runs": len(items), "episodes": n, "successes": k,
            "success_rate": k / n, "success_wilson95": [round(lo, 4), round(hi, 4)],
            "success_per_run": per_seed, "success_std_over_runs": float(np.std(per_seed)),
            "seeds": items[0][1]["seeds"], "control_rate_hz": items[0][1]["control_rate_hz"],
            "mean_length": float(np.mean([d["mean_length"] for _, d in items])),
        }
        for key in ("gpu", "cpu"):
            if key in lat:
                row[f"latency_{key}"] = {"device_name": lat[key]["device_name"], "torch_threads": lat[key].get("torch_threads"),
                                         "per_step_ms": lat[key]["latency_per_step_ms"],
                                         "per_inference_ms": lat[key]["latency_per_inference_ms"]}
        rows.append(row)
        gifs = [os.path.join(d, "episode_0.gif") for d, _ in items if os.path.exists(os.path.join(d, "episode_0.gif"))]
        if gifs:
            import shutil
            targets = [os.path.join(root, "gifs")]
            if media and method.startswith(tuple(media_methods)):
                targets.append(media)
            for t in targets:
                os.makedirs(t, exist_ok=True)
                shutil.copy(gifs[0], os.path.join(t, f"{env}_{method}.gif"))
    if results:
        os.makedirs(os.path.dirname(os.path.abspath(results)), exist_ok=True)
        with open(results, "w") as f:
            json.dump(rows, f, indent=1)
    for r in rows:
        lo, hi = r["success_wilson95"]
        print(f"{r['env_name']:12s} {r['agent']:28s} {r['runs']} runs {r['episodes']:4d} episodes "
              f"success {100 * r['success_rate']:5.1f} % ({100 * lo:.1f} to {100 * hi:.1f})")
    return rows


def deploy_one(run_dir, out, args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    with open(os.path.join(run_dir, "flags.json")) as f:
        env_name = json.load(f)["env_name"]
    env = ogbench.make_env_and_datasets(env_name, env_only=True, render_mode="rgb_array", width=args.width,
                                        height=args.height)
    agent, flags = load_agent(run_dir, env)
    os.makedirs(out, exist_ok=True)
    with torch.no_grad():
        results, lat, inf = run_episodes(agent, env, args.episodes, args.seed, args.video_episodes, out)
    k = int(sum(r["success"] for r in results))
    lo, hi = wilson(k, len(results))
    period = control_period(env)
    ms = lambda xs, q: round(1000 * float(np.percentile(xs, q)), 3)
    summary = {
        "run_dir": public_path(run_dir),
        "env_name": env_name,
        "agent": flags["agent"],
        "episodes": len(results),
        "seeds": [args.seed, args.seed + args.episodes - 1],
        "successes": k,
        "success_rate": k / len(results),
        "success_wilson95": [round(lo, 4), round(hi, 4)],
        "mean_length": float(np.mean([r["length"] for r in results])),
        "control_period_s": period,
        "control_rate_hz": round(1.0 / period, 3),
        "device": args.device,
        "device_name": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else cpu_name(),
        "torch_threads": torch.get_num_threads(),
        "latency_per_step_ms": {"p50": ms(lat, 50), "p95": ms(lat, 95), "max": ms(lat, 100), "n": len(lat)},
        "latency_per_inference_ms": {"p50": ms(inf, 50), "p95": ms(inf, 95), "max": ms(inf, 100), "n": len(inf)},
        "inference_share_of_control_period_p95": round(float(np.percentile(inf, 95)) / period, 4),
        "episodes_detail": results,
    }
    with open(os.path.join(out, "deploy.json"), "w") as f:
        json.dump(summary, f, indent=1)
    short = {k: v for k, v in summary.items() if k != "episodes_detail"}
    print(json.dumps(short, indent=1), flush=True)
    env.close()
    return short


if __name__ == "__main__":
    main()
