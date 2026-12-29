"""Collect the measured files behind the comparison tables of real2sim2real/docs/comparisons.md.

    python -m real2sim2real.experiments.tutorial_results --race RACE/race.json --rays RAYS --speed SPEED --bench BENCH/results.json \\
        --sight --shapes SHAPES --render ISAACLAB --things THINGS SCENE/truth/truth.json

It writes results/{splat_race,rays,policy_speed,industry,rl_bench,student_sight,contact_shapes,renderers,newton_table,table_things}.json. Each row of industry.json names its source file.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "real2sim2real/results"
NAMES = {"3dgut": ("3DGUT", "cameras, minutes"), "artifixer3d": ("3DGUT + ArtiFixer3D", "cameras, more minutes"),
         "gsplat": ("gsplat, our own loop", "cameras, a minute"), "splatfacto": ("Splatfacto (nerfstudio)", "cameras, minutes"),
         "splatfacto_poses": ("Splatfacto, cameras may move", "cameras, minutes"), "anysplat": ("AnySplat", "photos only"),
         "recosplat": ("ReCoSplat", "cameras"), "recosplat_own_poses": ("ReCoSplat, finds the cameras itself", "photos, focal length"),
         "rememsplat": ("ReMemSplat", "cameras, rough depth"), "tokengs": ("TokenGS, tuned on this scene", "cameras, rough depth"),
         "tokengs_raw": ("TokenGS", "cameras, rough depth")}


def write(name: str, data: dict) -> None:
    (OUT / name).write_text(json.dumps(data, indent=1) + "\n")
    print(name, len(data["rows"]), "rows")


def race(file: Path) -> None:
    d = json.loads(file.read_text())
    rows = []
    for r in d["rows"]:
        name, needs = NAMES[r["method"]]
        time = "not measured here" if r["seconds"] is None else f"{r['seconds']:.0f}" + (" with program start" if r.get("seconds_include_start") else "")
        rows.append({"name": name, "needs": needs, "time": time, "gaussians": r.get("gaussians"), **{k: round(r[k], 3) for k in ("psnr", "ssim", "lpips")}, "psnr_of_each_photo": r["psnr_of_each_photo"]})
    write("splat_race.json", {"what": "one iPhone video, 96 photos to learn from (AnySplat: 64), the same hidden photos for all, "
                              f"{d['side']} x {d['side']} pixels, NVIDIA L40S (TokenGS: NVIDIA RTX A6000)", "hidden_photos": d["hidden_photos"], "rows": rows})


def rays(folder: Path) -> None:
    rows = []
    for mode, how, kernel in (("3dgut", "3DGUT rasterizes", "render"), ("3dgrt", "3DGRT traces rays", "optixLaunch")):
        log = (folder / f"{mode}.log").read_text()
        tests = [float(x) for x in re.findall(r"^│ +([\d.]+) +│ [\d.]+ +│ [\d.]+ +│ [\d.]+ +│", log, re.M)]   # after training, then render.py
        ms = float(re.findall(r"([\d.]+) ms/frame", log)[-1])
        train = int(re.findall(r"train seconds (\d+)", log)[-1])
        look = json.loads((folder / mode / "nsight.json").read_text())
        gpu = next(k["seconds"] for k in look["kernels"] if k["name"] == kernel)
        pictures = len(re.findall(r"Frame \d+, PSNR", log.split("train seconds")[1]))
        each = [round(float(x), 2) for x in re.findall(r"Frame \d+, PSNR: ([\d.]+)", log)]                                  # the same two tests, photo by photo
        rows.append({"how": how, "PSNR on hidden photos": round(tests[0], 1), "psnr_of_each_photo": each[:len(each) // 2], "one picture": f"{ms:.0f} ms",
                     "of that on the GPU (Nsight)": f"{1000 * gpu / pictures:.0f} ms", "training": f"{train / 60:.0f} min", "psnr_render_program": tests[1]})
    again = {r["how"]: r.pop("psnr_render_program") for r in rows}
    write("rays.json", {"same_checkpoint_drawn_by_render_program": again, "what": "the phone video, 10,000 steps, 480 x 640 pixels, NVIDIA RTX A6000. PSNR: test at the end of training. "
                                "The other entry: the same checkpoint, drawn again by render.py of 3DGRUT", "rows": rows})


def speed(folder: Path) -> list[dict]:
    rows = []
    for file in sorted(folder.glob("*.json")):
        if file.name.endswith((".nsight.json", ".profiled.json")):
            continue
        r = json.loads(file.read_text())
        look = file.with_name(file.stem + ".nsight.json")
        rows.append({k: r[k] for k in ("gpu", "cpu", "p50_ms", "p95_ms", "answers_per_second", "start_to_first_answer_s", "answers")}
                    | ({"nsight": json.loads(look.read_text())} if look.exists() else {}))
    rows.sort(key=lambda r: r["p50_ms"])
    write("policy_speed.json", {"what": "pi0.5 with LoRA, one robot asks, 10 actions per answer, one GPU", "rows": rows})
    return rows


def pick(file: str, path: str):
    """One number out of a result file: pick("a/b.json", "scale[2].throughput_rps")."""
    x = json.loads((REPO / file).read_text())
    for key in re.findall(r"[^.\[\]]+", path):
        x = x[int(key)] if isinstance(x, list) else x[key]
    return x


def industry(speeds: list[dict]) -> None:
    serving, k8s, edge = "integrations/serving_reliability/results/", "integrations/pipeline_k8s/results/", "integrations/policy_api/edge/results/latency.json"
    fast, slow = speeds[0], speeds[-1]
    seen = {r["gpu"]: r["nsight"]["waiting"] for r in speeds if "nsight" in r}
    lazy, eager = max(seen, key=seen.get), min(seen, key=seen.get)
    rps = [pick(serving + "vla_gpu.json", f"scale[{i}].throughput_rps") for i in (0, 2)]
    batch = [pick(serving + "policy_gpu.json", f"sweep[{i}].throughput_rps") for i in (7, 15)]
    gap = [pick(serving + "policy_gpu.json", f"{k}.injections[0].no_answer_gap_ms_max") for k in ("fault", "failover")]
    wall = [pick(k8s + "scale.json", f"summary[{i}].wall_s_mean") for i in (0, 3)]
    chip = [pick(edge, f"variants.{v}.batch1_profile0.p50_ms") for v in ("torch_fp32", "trt_fp16")]
    here = "real2sim2real/results/policy_speed.json"
    write("industry.json", {"rows": [
        {"topic": "Across GPUs", "question": "How long does pi0.5 think about 10 motions?",
         "measured": f"{fast['p50_ms']:.0f} ms on {fast['gpu']}, {slow['p50_ms']:.0f} ms on {slow['gpu']}", "file": here},
        {"topic": "Serving latency", "question": "Does the GPU work all that time? (Nsight Systems)",
         "measured": f"no: {eager} waits {100 * seen[eager]:.0f} % of an answer, {lazy} {100 * seen[lazy]:.0f} %", "file": here},
        {"topic": "Serving latency", "question": "What does TensorRT bring for an image encoder?", "measured": f"{chip[0]:.1f} ms become {chip[1]:.1f} ms", "file": edge},
        {"topic": "Throughput", "question": "Four GPUs instead of one for pi0.5?", "measured": f"{rps[0]:.0f} become {rps[1]:.0f} answers per second", "file": serving + "vla_gpu.json"},
        {"topic": "Throughput", "question": "128 robots ask one small policy: answer in groups?",
         "measured": f"{batch[0]:,.0f} become {batch[1]:,.0f} answers per second", "file": serving + "policy_gpu.json"},
        {"topic": "Recovery", "question": "The server dies. How long is the robot without answers?",
         "measured": f"{gap[0] / 1000:.1f} s with one server, {gap[1] / 1000:.1f} s with a second one ready", "file": serving + "policy_gpu.json"},
        {"topic": "Deployment", "question": "64 Kubernetes pods instead of one for a robot test?",
         "measured": f"{wall[0]:,.0f} s become {wall[1]:,.0f} s", "file": k8s + "scale.json"}]})


LEARNERS = {"ppo": "PPO", "ppo_kl_stop": "PPO that stops early", "td3": "TD3", "sac": "SAC"}


def learners(file: Path) -> None:
    """rl_bench/evaluate.py: four robots per learner, 200 new places of the tin for each robot."""
    d = json.loads(file.read_text())
    lifted = {(t["algo"], t["finger_friction"]): t for t in d["table"]}
    rows, training = [], {}
    for algo, name in LEARNERS.items():
        runs = [t for t in d["training"] if t["algo"] == algo]
        good = [s["successes"] >= s["episodes"] / 2 for s in lifted[algo, 1.0]["seeds"]]
        cell = {f: f"{lifted[algo, f]['successes']} of {lifted[algo, f]['episodes']}" for f in (1.0, 0.05)}
        rows.append({"learner": name, "robots that can do it at the end": f"{sum(good)} of {len(good)}", "tins lifted": cell[1.0], "with slippery fingers": cell[0.05],
                     "practice in one hour": f"{sum(t['steps'] for t in runs) / len(runs) / 1e6:.0f} million steps"})
        training[name] = [{"seed": t["seed"], "minutes": t["minutes"], "gpu": t["gpu"], "worlds": t["num_envs"], "steps": t["steps"],
                           "best_success_in_training": round(max(p["episode_success"] for p in t["curve"]), 2),
                           "last_success_in_training": round(t["curve"][-1]["episode_success"], 2)} for t in runs]
    script = {str(f): f"{lifted['script', f]['successes']} of {lifted['script', f]['episodes']}" for f in (1.0, 0.05)}
    write("rl_bench.json", {"what": "lift a tin in the kitchen scene, 4 seeds per learner, the same time and GPU type, tested in MuJoCo C on 200 new places per seed. "
                                    "Slippery: finger friction 0.05 instead of 1.0", "scripted_pick": script, "rows": rows, "training": training})


def sight() -> None:
    """pi0.5 on the phone table: the same lessons, seen by different cameras. Four seeds, 100 new layouts each (policy/rollout.py)."""
    rows = []
    for tag, camera in (("bottle", "normal"), ("near", "normal, zoomed in"), ("eye", "eye")):
        for lessons in (200, 1000):
            runs = [json.loads(f.read_text()) for f in sorted(OUT.glob(f"pi05_tidybot_phone_{tag}_{lessons}_seed*.json"))]
            if runs:
                each = [r["successes"] for r in runs]
                down = sum(e["tilt_deg"] > 45 for r in runs for e in r["episodes_detail"])
                rows.append({"camera": camera, "teacher runs": lessons, "successes": sum(each), "episodes": sum(r["episodes"] for r in runs), "each seed": each, "bottle fell": down})
    write("student_sight.json", {"what": "pi0.5 with LoRA, 224 x 224 pixels, four seeds, 100 new layouts each", "rows": rows})


SHAPES = {"scanned": "convex parts, all touch", "hand": "convex parts, only the hand touches", "boxes": "boxes, cylinders and capsules"}


def shapes(folder: Path) -> None:
    """contact_shapes.py: speed of three versions of the kitchen, and PPO trained in a simple version, tested in the detailed one."""
    d = json.loads((folder / "transfer.json").read_text())
    lifted = {(t["algo"], t["finger_friction"]): t for t in d["table"]}
    own = {}                                                                # lifted at the end of training, in the world it trained in
    for key in ("hand", "boxes"):
        last = [json.loads(f.read_text())[-1]["episode_success"] for f in sorted((folder / "runs").glob(f"{key}_seed*/curve.json"))]
        own[key] = [round(100 * x) for x in last]
    rows, speeds = [], {}
    for key, name in SHAPES.items():
        s = [x for x in json.loads((folder / f"speed_{key}.json").read_text())["rows"] if "world_steps_per_second" in x]
        best = max(s, key=lambda x: x["world_steps_per_second"])
        rows.append({"contact shapes": name, "steps per second": best["world_steps_per_second"], "with worlds": best["worlds"],
                     "GB for 65,536 worlds": next((x["gigabytes"] for x in s if x["worlds"] == 65536), None),
                     **({"tins lifted where it trained, each seed": ", ".join(f"{x} %" for x in own[key]),
                         "tins lifted in the detailed world": f"{lifted[key, 1.0]['successes']} of {lifted[key, 1.0]['episodes']}",
                         "with slippery fingers": f"{lifted[key, 0.05]['successes']} of {lifted[key, 0.05]['episodes']}"} if (key, 1.0) in lifted else
                        {"tins lifted where it trained, each seed": "not trained here", "tins lifted in the detailed world": "not trained here", "with slippery fingers": "not trained here"})})
        speeds[key] = s
    write("contact_shapes.json", {"what": "the scanned kitchen with the OpenArm, one H200. PPO, four seeds, one hour each, tested in MuJoCo C on 200 new places per seed",
                                  "rows": rows, "speeds": speeds, "each_seed": {k: [s["successes"] for s in lifted[k, 1.0]["seeds"]] for k in ("hand", "boxes")}})


RENDERERS = {"newton_lbvh_lbvh": "Newton Warp", "ovrtx_constant_diffuse_newpipe": "OVRTX, one colour per thing",
             "ovrtx_diffuse_mdl_newpipe": "OVRTX, simple materials", "ovrtx_full_mdl_newpipe": "OVRTX, full materials"}


def renderers(folder: Path) -> None:
    """real2sim2real/slurms/r2s_isaaclab.sh: Isaac Lab's own renderer benchmark. A batch is one picture for each world."""
    rows = []
    for file in folder.glob("render_*.json"):
        worlds, side = map(int, file.stem.split("_")[1:])
        text = file.read_text()
        found = json.loads(text[text.index("{"):]) if "{" in text else {}
        for r in found.get("profiles", []):
            ok = r["status"] == "ok"
            rows.append({"renderer": RENDERERS[r["name"]], "worlds": worlds, "pixels": f"{side} x {side}",
                         "pictures per second": round(1000 * worlds / r["median_ms"]) if ok else None, "one batch in ms": round(r["median_ms"], 1) if ok else None})
    rows.sort(key=lambda r: (r["pixels"], r["worlds"], r["renderer"]))
    write("renderers.json", {"what": "Isaac Lab 3.1, scripts/benchmarks/benchmark_renderer.py, a Franka arm in front of a cabinet, 60 batches, median, "
                                     "time of drawing only, one NVIDIA RTX A6000 (it has ray tracing cores). None: the run failed", "rows": rows})
    if (folder / "newton.json").exists():
        d = json.loads((folder / "newton.json").read_text())
        write("newton_table.json", {"what": f"the phone table in Newton {d['newton']}, {d['seconds']:g} s, nobody touches it"} | {"rows": d["rows"]})


def things(folder: Path, truth: Path) -> None:
    """What scan_assets.py found in the splat of the test room, beside the exact objects. The scan has its own directions, so a turn and a shift come first."""
    from itertools import permutations
    import numpy as np
    from scipy.spatial.transform import Rotation
    scan, movable = np.load(folder / "things.npz"), [r for r in json.loads((folder / "assets.json").read_text()) if r["role"] == "movable"]
    points = {r["id"]: scan["X"][scan["own"] == r["id"]] for r in movable}
    real = [o for o in json.loads(truth.read_text())["objects"] if "mass_kg" in o]
    there = np.array([[*o["position"][:2], 0] for o in real])

    def fit(found):
        here = np.array([[*points[r["id"]][:, :2].mean(0), 0] for r in found])
        turn, _ = Rotation.align_vectors(np.r_[there - there.mean(0), [[0, 0, 1]]], np.r_[here - here.mean(0), [[0, 0, 1]]])
        return np.linalg.norm(turn.apply(here - here.mean(0)) + there.mean(0) - there, axis=1), turn

    found = min(permutations(movable, len(real)), key=lambda f: fit(f)[0].sum())
    (off, turn), rows = fit(found), []
    for o, r, d in zip(real, found, off):
        x = points[r["id"]]
        x = turn.apply(x[x[:, 2] > x[:, 2].max() - r["size_m"][2]])
        half = o["size"] if o["shape"] == "box" else [o["size"][0], *o["size"]]
        rows.append({"object": o["name"], "found_as": r["name"], "place_off_mm": round(1000 * d, 1), "true_size_mm": [round(2000 * v) for v in half],
                     "found_size_mm": [*(round(1000 * v) for v in np.ptp(np.percentile(x[:, :2], [1, 99], axis=0), axis=0)), round(1000 * r["size_m"][2])],
                     "true_kg": o["mass_kg"], "guessed_kg": r["mass_kg"], "drift_mm": r["drift_mm"]})
    write("table_things.json", {"what": "scan_assets.py on the public splat anatolicvs/r2s-synthetic-tabletop-splat, 15,000 steps", "movable": [r["name"] for r in movable],
                                **json.loads((folder / "result.json").read_text()), "rows": rows})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--race", type=Path)
    ap.add_argument("--rays", type=Path)
    ap.add_argument("--speed", type=Path)
    ap.add_argument("--bench", type=Path)
    ap.add_argument("--shapes", type=Path)
    ap.add_argument("--render", type=Path)
    ap.add_argument("--sight", action="store_true")
    ap.add_argument("--things", type=Path, nargs=2)
    a = ap.parse_args()
    for value, run in ((a.shapes, shapes), (a.render, renderers), (a.sight, lambda _: sight()), (a.race, race), (a.rays, rays), (a.bench, learners), (a.speed, lambda f: industry(speed(f))), (a.things, lambda two: things(*two))):
        if value:
            run(value)
