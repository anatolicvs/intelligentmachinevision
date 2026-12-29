"""Collect measured results of the repository in evidence.json and EVIDENCE.md (ours).

Usage, from any folder:

  python interactive_math/evidence/collect.py            # write both files
  python interactive_math/evidence/collect.py --check    # exit status 1 when a file is out of date

No number is typed here. Each row names a result file and a path in it, such as `summary[3].wall_s_mean`, and the
value comes from there. A row with several paths states how it combines them: `mean` or `median`.
A text gets its ratios from the rows. Standard library only.

The web page draws a group as bars. Rows with `x` make a curve instead: `x` is the place on the horizontal axis,
`series` names the line, and the group gives `x_name`, `log` ("x" or "xy") and a `limit` to compare with.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMBINE = {"value": lambda v: v[0], "mean": statistics.fmean, "median": statistics.median}

POLICY = "integrations/policy_api/results/gpu_runs/nvidia_{}_nvl.json"
SPLAT = "integrations/drone_mujoco/splat/results/"
MUJOFIL = "integrations/mujofil/results/"
K8S = "integrations/pipeline_k8s/results/"
EDGE = "integrations/policy_api/edge/results/latency.json"
GROOT = "vla/gr00t_n1/results/latency.json"
ROOFLINE = "integrations/mlsysbook/results/roofline.json"
BOOK = "interactive_math/"


def load(file: str):
    return json.loads((ROOT / file).read_text(encoding="utf-8"))


def lookup(data, path: str):
    """The value at a path such as `rows[3].fps` or `kernels/ray_triangle/unit`. Keys with a dot use `/`."""
    for key, index in re.findall(r"([^/.\[\]]+)|\[(\d+)\]", path) if "/" not in path else \
            [(k, "") if not k.isdigit() else ("", k) for k in path.split("/")]:
        data = data[int(index)] if index else data[key]
    return data


def where(file: str, key: str, **want) -> str:
    """Path of the one entry of the list `key` whose fields are equal to `want`."""
    hits = [i for i, r in enumerate(lookup(load(file), key)) if all(r.get(k) == v for k, v in want.items())]
    if len(hits) != 1:
        raise SystemExit(f"{file}: {len(hits)} entries of {key} match {want}")
    return f"{key}[{hits[0]}]"


def row(label: str, gpu: str | None, file: str, *paths: str, combine: str = "value", n: int | None = None,
        files: list[str] | None = None, x: float | None = None, series: str | None = None) -> dict:
    """One measured value. Several `files` with one path, or one file with several paths, combine to one value."""
    refs = [[f, p] for f in (files or [file]) for p in paths]
    value = COMBINE[combine]([lookup(load(f), p) for f, p in refs])
    out = {"label": label, "gpu": gpu, "value": value, "text": number(value)}
    out |= {k: v for k, v in (("n", n), ("x", x), ("series", series)) if v is not None}
    return out | {"from": refs, "combine": combine}


def full_share(rows: list[dict], better: str, meaning: str) -> dict:
    """The line of perfect scaling through the first row: twice the units give twice the work, or half the time."""
    x0, v0 = rows[0]["x"], rows[0]["value"]
    return {"name": "ideal", "meaning": meaning,
            "points": [[r["x"], v0 * r["x"] / x0 if better == "higher" else v0 * x0 / r["x"]] for r in rows]}


def times(a: float, b: float) -> str:
    """The ratio a / b for a text, such as 4.5."""
    r = a / b
    return f"{r:.0f}" if r >= 10 else f"{r:.1f}"


# ------------------------------------------------------------------------------------------- groups


def grounding():
    h100, h200 = POLICY.format("h100"), POLICY.format("h200")
    names = [("Image encoder", "image encoder"), ("One object", "1 object, greedy"), ("Four objects", "4 objects, greedy")]
    rows = [row(label, load(f)["gpu"], f, f"latency_ms/{key}") for label, key in names for f in (h100, h200)]
    enc100, enc200, one100, one200 = (r["value"] for r in rows[:4])
    cpu100, cpu200 = (load(f)["latency_ms"]["image processor (CPU)"] for f in (h100, h200))
    a, b = load(h100), load(h200)
    assert all(a[k] == b[k] for k in ("torch", "transformers"))
    return dict(
        id="grounding-latency", kind="gpu_scale", command="sbatch slurms/policy_api_notebook.sh",
        title=f"Finding one object takes {times(one100, one200)} times as long on the H100 node as on the H200 node",
        question="Does the GPU type change the time to find an object by name?",
        reasons=[(f"Both GPUs finish the image encoder in almost the same time ({enc100:.1f} and {enc200:.1f} ms).", "latency_ms/image encoder"),
                 (f"The image processor runs on the host processor: {cpu100:.1f} ms on the H100 node and {cpu200:.1f} ms on the H200 node.",
                  "latency_ms/image processor (CPU)"),
                 ("The two nodes have different host processors. Their share in the rest of the gap is not measured.", "cpu")],
        conditions=[("The model is Florence-2-large.", "integrations/policy_api/pins.py"),
                    (f"Greedy decoding. PyTorch {a['torch']} and Transformers {a['transformers']} on both nodes.", "latency_ms, torch, transformers"),
                    (f"Host processors: {a['cpu']} with the H100, {b['cpu']} with the H200.", "cpu")],
        unit="ms", better="lower", rows=rows, lesson="integrations/policy_api",
        chapters=["learning/05_attention.py", "real2sim2real/23_florence2_grounding.py", "mlsys/06_edge_budget.py"])


def lora():
    files = [POLICY.format("h100"), POLICY.format("h200")]
    rows = [row("LoRA fine-tuning", load(f)["gpu"], f, "training/examples_per_s") for f in files]
    t = load(files[0])["training"]
    enc, secs = ([load(f)[a][b] for f in files] for a, b in (("latency_ms", "image encoder"), ("training", "seconds")))
    a, b = (load(f) for f in files)
    assert all(a[k] == b[k] for k in ("torch", "transformers")) and all(a["training"][k] == b["training"][k] for k in ("examples", "epochs", "batch"))
    return dict(
        id="lora-training", kind="gpu_scale", command="sbatch slurms/policy_api_notebook.sh",
        title=f"The same LoRA fine-tuning runs {times(rows[1]['value'], rows[0]['value'])} times as fast on the H200 node",
        question="How long does a LoRA fine-tuning take?",
        reasons=[(f"The whole fine-tuning takes {secs[0]:.0f} s on the H100 node and {secs[1]:.0f} s on the H200 node.", "training/seconds"),
                 (f"The image encoder alone takes almost the same time on both GPUs ({enc[0]:.1f} and {enc[1]:.1f} ms).", "latency_ms/image encoder"),
                 ("The two nodes differ in the host processor and in the GPU memory too. The share of each is not measured.", "cpu, gpu_memory_gib")],
        conditions=[("The model is Florence-2-large.", "integrations/policy_api/pins.py"),
                    (f"{t['examples']} training examples, {t['epochs']} epochs, batch size {t['batch']}.", "training/examples, training/epochs, training/batch"),
                    (f"PyTorch {a['torch']} and Transformers {a['transformers']} on both nodes.", "torch, transformers")],
        unit="examples/s", better="higher", rows=rows, lesson="integrations/policy_api",
        chapters=["post_training/02_lora.py", "mlsys/02_training_memory.py"])


def raster():
    path = lambda f: where(f, "rows", variant="course", res=128) + ".fps"  # noqa: E731
    rows = []
    for g, n in (("l40s", 4), ("v100", 1), ("h200", 4)):
        files = [f"{MUJOFIL}render_cost_{g}{s}.json" for s in ("", "_gpu1", "_gpu2", "_gpu3")[:n]]
        paths = {path(f) for f in files}
        assert len(paths) == 1
        rows.append(row("Camera image with shadows", load(files[0])["gpu"], "", paths.pop(), files=files, n=n,
                        combine="median" if n > 1 else "value"))
    def shadows(g):      # one frame on the first GPU of a node: shadow maps of 4096 pixels, of 1024 pixels, no shadows
        f = f"{MUJOFIL}render_cost_{g}.json"
        keys = [where(f, "rows", variant=v, res=128) + ".ms_per_frame" for v in ("course", "shadowsize_1024", "no_shadows")]
        assert lookup(load(f), keys[0].replace("ms_per_frame", "shadowsize")) == 4096
        return [lookup(load(f), k) for k in keys], f"{f.rsplit('/', 1)[1]}: {', '.join(keys)}"
    (h, h_keys), (l, l_keys) = shadows("h200"), shadows("l40s")
    d = load(f"{MUJOFIL}render_cost_h200.json")
    assert all((load(f)["what"], load(f)["mujoco"]) == (d["what"], d["mujoco"]) for r in rows for f, _ in r["from"])
    return dict(
        id="raster-render", kind="gpu_scale", command="sbatch slurms/mujofil_render_cost.sh",
        title=f"For classic camera rendering, the L40S is {times(rows[0]['value'], rows[2]['value'])} times as fast as the H200",
        question="Which GPU type renders a camera image fastest?",
        reasons=[(f"On the first H200 of the node, one image takes {h[0]:.2f} ms with shadow maps of 4096 pixels, {h[1]:.2f} ms with maps of "
                  f"1024 pixels and {h[2]:.2f} ms without shadows.", h_keys),
                 (f"On the first L40S, the same three cases take {l[0]:.2f}, {l[1]:.2f} and {l[2]:.2f} ms.", l_keys)],
        conditions=[(f"{d['what']}, MuJoCo {d['mujoco']}, 128 x 128 pixels.", "what, mujoco, rows[0].res"),
                    ("The value is the median over the GPUs of one node (n).", "egl_device, job")],
        unit="frames/s", better="higher", rows=rows, lesson="integrations/mujofil",
        chapters=["perception/03_visibility_z_buffer.py", "perception/01_pinhole_camera.py", "mlsys/01_iron_law_roofline.py"])


def splats():
    """3D Gaussian training on four GPU types, three runs each, watched by Nsight Systems."""
    f = "real2sim2real/results/gpu_profile.json"
    d, gpus = load(f), ("NVIDIA H200 NVL", "NVIDIA H100 NVL", "NVIDIA L40S", "NVIDIA A100-PCIE-40GB")
    at = {(g, m): where(f, "rows", workload="splat", gpu=g, metric=m) for g in gpus for m in ("fit_seconds", "gpu_busy_percent", "psnr_db", "top_kernel_percent")}
    rows = [row("3D Gaussian training", g, f, at[g, "fit_seconds"] + ".mean", n=3) for g in gpus]
    of = lambda m: [lookup(d, at[g, m]) for g in gpus]  # noqa: E731
    keys = lambda m, k="mean": ", ".join(f"{at[g, m]}.{k}" for g in gpus)  # noqa: E731
    busy, kernel, quality = ([r["mean"] for r in of(m)] for m in ("gpu_busy_percent", "top_kernel_percent", "psnr_db"))
    spread, c = [r["max"] - r["min"] for r in of("fit_seconds")], d["splat_conditions"]
    assert {r["kernel"] for r in of("top_kernel_percent")} == {"rasterize_to_pixels_3dgs_bwd_kernel"} and max(spread) == spread[2]
    l40s = at["NVIDIA L40S", "fit_seconds"]
    return dict(
        id="splat-training", kind="gpu_scale", command="sbatch real2sim2real/slurms/r2s_gpu_profile.sh",
        title=f"The same 3D Gaussian training takes {times(rows[3]['value'], rows[0]['value'])} times as long on the A100 as on the H200",
        question="How long does the training of 3D Gaussians take on each GPU type?",
        reasons=[(f"The GPU computed for {busy[0]:.0f} % of the time on the H200 and {busy[3]:.0f} % on the A100, but only for {busy[1]:.0f} % on the H100 "
                  f"and {busy[2]:.0f} % on the L40S. In the rest it waited.", keys("gpu_busy_percent")),
                 (f"On every GPU, the backward pass of the rasterizer takes the largest share of the computing time: {min(kernel):.0f} to {max(kernel):.0f} %.",
                  keys("top_kernel_percent")),
                 (f"The three runs on the L40S differ most: {lookup(d, l40s)['min']:.0f} to {lookup(d, l40s)['max']:.0f} s.", f"{l40s}.min, {l40s}.max")],
        conditions=[(f"{c['scene'].capitalize()}, {c['frames']} pictures of {c['image'][0]} x {c['image'][1]} pixels, {c['steps']:,} training steps.",
                     "splat_conditions.scene, splat_conditions.frames, splat_conditions.image, splat_conditions.steps"),
                    (f"The value is the mean of three runs (n). PyTorch {c['torch']} and gsplat {c['gsplat']} on every node.", "splat_conditions.torch, splat_conditions.gsplat"),
                    (f"The image quality on hidden views differs by at most {max(quality) - min(quality):.2f} dB between the GPUs.", keys("psnr_db"))],
        unit="s", better="lower", rows=rows, lesson="real2sim2real",
        chapters=["real2sim2real/30_gaussian_splatting.py", "mlsys/01_iron_law_roofline.py"])


def learner():
    rows = []
    for label, enc in (("Small image network", "nature_cnn"), ("Deep residual network", "impala_cnn")):
        for g in ("h200", "l40s"):
            f = f"{SPLAT}rl_learner_{g}.json"
            at = where(f, "rows", encoder=enc, res=128, n_worlds=4096, minibatch=16384)
            rows.append(row(label, load(f)["gpu"], f, at + ".update_samples_per_s"))
    a, b, c, d = (r["value"] for r in rows)
    keys = [(rows[0]["from"][0][1].rsplit(".", 1)[0], k) for k in ("res", "n_worlds", "minibatch", "encoder")] + [(rows[2]["from"][0][1].rsplit(".", 1)[0], "encoder")]
    torch = {load(f)["torch"] for r in rows for f, _ in r["from"]}
    assert len(torch) == 1
    return dict(
        id="rl-learner", kind="throughput", command="sbatch slurms/drone_splat_bench.sh",
        title=f"A PPO update on images runs {times(c, d)} to {times(a, b)} times as fast on the H200 as on the L40S",
        question="How many images can a PPO update digest in one second?",
        reasons=[],
        conditions=[("The program measures a PPO update on random images.", "integrations/drone_mujoco/splat/rl_budget.py"),
                    ("Images of 128 x 128 pixels, 4,096 worlds, minibatches of 16,384 samples. The small image network is `nature_cnn`, "
                     "and the deep residual network is `impala_cnn`.", ", ".join(f"{at}.{k}" for at, k in keys)),
                    (f"PyTorch {torch.pop()} on both GPU types.", "torch")],
        unit="samples/s", better="higher", rows=rows, lesson="integrations/drone_mujoco/splat",
        chapters=["rl/08_ppo_clip.py", "mlsys/01_iron_law_roofline.py"])


PERCEPTION = {
    "ray_triangle": dict(
        id="perception-ray-triangle", noun="ray-triangle tests", label="Ray-triangle test", unit="ray-triangle tests/s",
        question="How many times in one second can a GPU ask whether a ray hits a triangle?",
        chapters=["perception/04_ray_triangle_bvh.py", "perception/02_rays_and_depth.py", "perception/01_pinhole_camera.py"]),
    "volume_render": dict(
        id="perception-volume-render", noun="volume-rendering samples", label="Volume rendering along a ray", unit="samples/s",
        question="How fast can a GPU add up color and depth along camera rays?",
        chapters=["perception/08_volume_rendering.py", "perception/07_sampling_interpolation.py",
                  "real2sim2real/31_3dgrt_ray_tracing.py"]),
}


def perception_files() -> list[str]:
    files = [f"{BOOK}evidence/results/{p.name}" for p in (HERE / "results").glob("*.json")]
    return sorted(files, key=lambda f: (lookup(load(f), "kernels.memory_copy.per_second_median_gpu"), f))


def perception(kernel: str):
    files, spec = perception_files(), PERCEPTION[kernel]
    data = [load(f) for f in files]
    if len({(d["torch"], d["seed"], d["dtype"], d["kernels"][kernel]["repeats"], d["kernels"][kernel]["work_per_call"]) for d in data}) != 1:
        raise SystemExit("the perception results come from different software versions or sizes")
    rows = [row(spec["label"], d["gpu"], f, f"kernels.{kernel}.per_second_median_gpu", n=d["gpus_measured"])
            for f, d in zip(files, data)]
    copy = [d["kernels"]["memory_copy"]["per_second_median_gpu"] for d in data]
    speed = [r["value"] for r in rows]
    best, worst = max(rows, key=lambda r: r["value"]), min(rows, key=lambda r: r["value"])
    # The files are in the order of the copy test. A pair is swapped when this kernel ranks it the other way.
    swapped = [(a["gpu"], b["gpu"]) for i, a in enumerate(rows) for b in rows[i + 1:] if a["value"] > b["value"]]
    order = "This kernel ranks the GPUs in the same order as the copy test." if not swapped else \
        " ".join(f"This kernel ranks the {a} above the {b}; the copy test ranks it below." for a, b in swapped) + " The cause is not measured."
    return dict(
        id=spec["id"], kind="gpu_scale", command="sbatch slurms/perception_bench.sh",
        title=f"The fastest of {len(rows)} GPU types runs {times(best['value'], worst['value'])} times as many "
              f"{spec['noun']} as the slowest",
        question=spec["question"],
        reasons=[(f"In a plain copy test, the fastest of these memories is {times(max(copy), min(copy))} times as fast as the slowest.",
                  "kernels.memory_copy.per_second_median_gpu"),
                 (order, f"kernels.{kernel}.per_second_median_gpu, kernels.memory_copy.per_second_median_gpu")],
        conditions=[(f"The program bench_perception.py with PyTorch {data[0]['torch']} on each GPU type: seed {data[0]['seed']}, "
                     f"{data[0]['kernels'][kernel]['repeats']} repeats, {data[0]['dtype']}.", f"benchmark, torch, seed, kernels.{kernel}.repeats, dtype"),
                    ("The value is the median over the GPUs of one node (n).", f"kernels.{kernel}.per_second_median_gpu, gpus_measured"),
                    (f"The result differs from a NumPy reference by at most {max(d['max_abs_difference_to_numpy'][kernel] for d in data):.2g}.",
                     f"max_abs_difference_to_numpy.{kernel}")],
        unit=spec["unit"], better="higher", rows=rows, lesson="interactive_math/evidence", chapters=spec["chapters"])


def kernels() -> dict:
    """Every kernel of bench_perception.py on every GPU type, for the table of the page."""
    files = perception_files()
    data = [load(f) for f in files]
    path = "kernels.{}.per_second_median_gpu"
    rows = [{"kernel": k, "unit": spec["unit"], "values": [lookup(d, path.format(k)) for d in data],
             "from": [[f, path.format(k)] for f in files]} for k, spec in data[0]["kernels"].items()]
    gpus = [d["gpu"] for d in data]
    others = rows[1:]      # the first row is the copy; the files are in the order of its speed
    wins = sum(max(r["values"]) == r["values"][-1] for r in others)
    plain, matmul = (lambda d, k=k: lookup(d, path.format(k)) for k in ("pixel_to_ray", "pixel_to_ray_matmul"))
    apart = max(d["max_abs_difference_to_numpy"][k] for d in data for k in ("pixel_to_ray", "pixel_to_ray_matmul"))
    reasons = [(f"Both `pixel_to_ray` rows compute the same rays: each differs from the NumPy reference by at most {apart:.2g}.",
                "max_abs_difference_to_numpy.pixel_to_ray, max_abs_difference_to_numpy.pixel_to_ray_matmul")]
    for d in (d for d in data if plain(d) > 1.2 * matmul(d)):
        elsewhere = " On the other GPU types it is the faster one." if all(matmul(o) > plain(o) for o in data if o is not d) else ""
        reasons.append((f"On the {d['gpu']}, `pixel_to_ray_matmul` reaches {matmul(d) / plain(d):.2f} times the speed of `pixel_to_ray`.{elsewhere} "
                        "The cause is not measured.", path.format("pixel_to_ray") + ", " + path.format("pixel_to_ray_matmul")))
    return dict(
        id="perception-kernels", command="sbatch slurms/perception_bench.sh",
        title=f"The GPU with the fastest memory is also the fastest in {wins} of {len(others)} perception kernels",
        question="Does one GPU type win every kernel?",
        reasons=reasons,
        conditions=[(f"The program bench_perception.py with PyTorch {data[0]['torch']}: seed {data[0]['seed']}, "
                     f"{data[0]['kernels']['memory_copy']['repeats']} repeats, {data[0]['dtype']}.", "benchmark, torch, seed, kernels.memory_copy.repeats, dtype"),
                    ("Each value is the work in one second, as the median over the GPUs of one node.", "kernels.memory_copy.per_second_median_gpu, gpus_measured")],
        gpus=gpus, gpus_measured=[d["gpus_measured"] for d in data], rows=rows, sources=files, lesson="interactive_math/evidence",
        chapters=[BOOK + "perception/04_ray_triangle_bvh.py", BOOK + "perception/08_volume_rendering.py"])


def k8s_scale():
    f = K8S + "scale.json"
    d = load(f)
    shards = d["runs"][0]["succeeded"]
    assert all(r["against_reference"]["same_outcome"] == r["against_reference"]["episodes"] for r in d["runs"])
    rows = [row(f"{s['parallelism']} pod{'s' if s['parallelism'] > 1 else ''} at a time", None, f, f"summary[{i}].wall_s_mean", n=s["runs"],
                x=s["parallelism"]) for i, s in enumerate(d["summary"])]
    one, full = d["runs"][0], next(i for i, r in enumerate(d["runs"]) if r["parallelism"] == 64)
    assert one["parallelism"] == 1
    return dict(
        id="kubernetes-scale", kind="deployment", command="sbatch slurms/pipeline_k8s.sh",
        title=f"Kubernetes with 64 pods finishes the robot benchmark {times(rows[0]['value'], rows[-1]['value'])} times as fast as with one",
        question="How much time does a cluster save on a robot benchmark?",
        reasons=[(f"With one pod at a time, the {shards} shards work for {one['work_seconds']:.0f} s and the run takes {one['wall_s']:.0f} s: "
                  f"about {(one['wall_s'] - one['work_seconds']) / shards:.1f} s for each pod outside its work.", "runs[0].work_seconds, runs[0].wall_s"),
                 (f"With 64 pods allowed, Kubernetes creates {d['runs'][full]['pods_created']} pods: one for each shard.", f"runs[{full}].pods_created")],
        conditions=[("Each shard is a part of the OpenArm friction benchmark.", "integrations/pipeline_k8s/worker.py"),
                    (f"{shards} shards with {d['runs'][0]['against_reference']['episodes']} episodes. All runs give the same episode outcomes as the reference.",
                     "runs[0].succeeded, runs[0].against_reference.episodes, runs[0].against_reference.same_outcome"),
                    (f"Kubernetes {d['kubernetes']} with {d['nodes']} worker nodes of {d['cpus_per_node']} processor cores on one machine. Mean over n runs.",
                     "kubernetes, nodes, cpus_per_node, machine.cpu_model, summary[1].runs")],
        unit="s", better="lower", rows=rows, x_name="Pods at a time", log="xy",
        limit=full_share(rows, "lower", "twice the pods need half the time"), lesson="integrations/pipeline_k8s",
        chapters=["real2sim2real/13_evaluation.py", "learning/04_success_rate_intervals.py"])


def k8s_recovery():
    f, g = K8S + "faults.json", K8S + "node_loss.json"
    def mean(label, file, key):
        n = len(lookup(load(file), key))
        return row(label, None, file, *[f"{key}[{i}].first_new_pod_after_s" for i in range(n)], combine="mean", n=n)
    rows = [mean("Program killed", f, "runs.end_container"), mean("Pod deleted", f, "runs.delete_pod"),
            mean("Whole node lost", g, "runs")]
    runs = [r for k in ("end_container", "delete_pod") for r in load(f)["runs"][k]] + load(g)["runs"]
    done = {r["succeeded"] for r in runs}
    assert len(done) == 1
    par, taint = {r["parallelism"] for r in runs}, [r["event"]["complete_after_taint_s"] for r in load(g)["runs"]]
    assert len(par) == 1 and all(r["event"]["open_20_s_after_last_shard"] for r in load(g)["runs"])
    return dict(
        id="kubernetes-recovery", kind="recovery", command="sbatch slurms/pipeline_k8s.sh && sbatch slurms/pipeline_k8s.sh node node node",
        title="After a killed program, a deleted pod or a lost node, Kubernetes starts the lost work again",
        question="What happens to the work when a part of the cluster dies?",
        reasons=[("The Job controller of Kubernetes makes a failed pod again after a back-off delay that starts at 10 s.",
                  "https://kubernetes.io/docs/concepts/workloads/controllers/job/#pod-backoff-failure-policy")],
        conditions=[(f"{par.pop()} pods at a time, one fault in each run, mean over n runs. The value is the time from the fault to the first new pod. "
                     f"Each run ends with all {done.pop()} shards.", "faults.json: " + ", ".join(f"runs.end_container[0].{k}" for k in ("parallelism", "event", "first_new_pod_after_s", "succeeded"))),
                    (f"After a node loss, the job is still open 20 s after the last shard. It is complete {min(taint):.1f} to {max(taint):.1f} s after the "
                     "out-of-service taint on the node.", "node_loss.json: runs[0].event.open_20_s_after_last_shard, runs[0].event.complete_after_taint_s")],
        unit="s", better="lower", rows=rows, lesson="integrations/pipeline_k8s",
        chapters=["real2sim2real/13_evaluation.py", "mlsys/05_serving_queues.py"])


def roofline():
    d = load(ROOFLINE)
    copy, peak = d["measured"]["copy_bandwidth_gb_s"] / 1000, d["measured"]["peak_tflops"]["fp16"]
    rows, limit = [], []
    for i, r in enumerate(d["rows"]):
        if r["op"] == "gemm" and r["dtype"] == "fp16":
            work = r["intensity_flop_per_byte"]
            rows.append(row(f"{work:,.0f} operation{'s' if round(work) > 1 else ''} for each byte", d["meta"]["gpu"], ROOFLINE, f"rows[{i}].tflops", x=work))
            limit.append([work, r["roofline_model_tflops"]])
            assert abs(limit[-1][1] - min(copy * work, peak)) < 1e-6 * peak      # the limit of the file is this formula
    best = max(r["value"] for r in rows)
    (i0, r0), *_, (_, r1) = [(i, r) for i, r in enumerate(d["rows"]) if r["op"] == "gemm" and r["dtype"] == "fp16"]
    return dict(
        id="roofline", kind="throughput", command="sbatch integrations/mlsysbook/slurm_gpu.sh",
        title=f"The same GPU reaches {times(best, rows[0]['value'])} times the speed when each byte gets more work",
        question="How does the speed of a GPU change with the work for each byte?",
        reasons=[(f"At 1 operation for each byte, the GPU reaches {rows[0]['value']:.1f} TFLOP/s. The copy speed of its memory, "
                  f"{copy * 1000:,.0f} GB/s, allows {copy * rows[0]['x']:.1f} TFLOP/s there.", f"{rows[0]['from'][0][1]}, measured.copy_bandwidth_gb_s"),
                 (f"From {d['measured']['ridge_flop_per_byte']['fp16']:.0f} operations for each byte on, the limit is the measured peak of {peak:.0f} TFLOP/s.",
                  "measured.ridge_flop_per_byte.fp16, measured.peak_tflops.fp16")],
        conditions=[(f"Matrix products in FP16 with a batch that grows from {r0['m']} to {r1['m']:,}, median of {r0['reps']} runs, on one {d['meta']['gpu']}.",
                     ", ".join(f"rows[{i0}].{k}" for k in ("op", "dtype", "m", "reps", "median_ms")) + ", meta.gpu"),
                    ("The peak is the measured one.", "measured.peak_tflops.fp16")],
        unit="TFLOP/s", better="higher", rows=rows, x_name="Operations for each byte", log="xy",
        limit={"name": "limit", "meaning": "the copy speed of the memory times the work for each byte, up to the measured peak", "points": limit},
        lesson="integrations/mlsysbook", chapters=["mlsys/01_iron_law_roofline.py"])


def tensorrt():
    gpu = load(EDGE)["gpu"]["gpu"]
    rows = [row(label, gpu, EDGE, f"variants.{v}.batch1_profile0.p50_ms", n=lookup(load(EDGE), f"variants.{v}.batch1_profile0.n"))
            for label, v in (("PyTorch, FP32", "torch_fp32"), ("PyTorch, FP16", "torch_fp16"),
                             ("TensorRT, FP32", "trt_fp32"), ("TensorRT, FP16", "trt_fp16"))]
    v = [r["value"] for r in rows]
    e = load(EDGE)
    assert all(r["n"] == e["iters"] for r in rows)
    return dict(
        id="tensorrt-encoder", kind="serving_latency", command="bash integrations/policy_api/edge/run.sh bench latency",
        title=f"FP16 and TensorRT make the image encoder {times(v[0], v[3])} times as fast as plain PyTorch",
        question="How much speed comes from the number format and the compiler?",
        reasons=[(f"Half precision gives most of the gain: {times(v[0], v[1])} times in PyTorch.",
                  "variants.torch_fp32.batch1_profile0.p50_ms, variants.torch_fp16.batch1_profile0.p50_ms"),
                 (f"With the same number format, TensorRT adds {times(v[1], v[3])} times.",
                  "variants.torch_fp16.batch1_profile0.p50_ms, variants.trt_fp16.batch1_profile0.p50_ms")],
        conditions=[("The model is Florence-2-large.", "integrations/policy_api/pins.py"),
                    ("The program times its vision encoder, with the input already on the GPU.", "integrations/policy_api/edge/bench.py"),
                    (f"Batch size 1, median over {e['iters']} calls after {e['warmup']} warm-up calls, GPU {e['gpu']['visible_devices']} of the node.",
                     "iters, warmup, variants.torch_fp32.batch1_profile0.n, gpu.visible_devices"),
                    (f"PyTorch {e['versions']['torch']}, TensorRT {e['versions']['tensorrt']}.", "versions.torch, versions.tensorrt")],
        unit="ms", better="lower", rows=rows, lesson="integrations/policy_api/edge",
        chapters=["mlsys/03_quantization.py", "mlsys/06_edge_budget.py"])


def groot():
    gpu = load(GROOT)["env"]["gpu"]
    rows = [row(f"{k} denoising step{'s' if k > 1 else ''}", gpu, GROOT, f"batch_1.policy_{k}.median_ms",
                n=lookup(load(GROOT), f"batch_1.policy_{k}.n"), x=k) for k in (1, 2, 4, 8, 16)]
    v = [r["value"] for r in rows]
    part = {k: lookup(load(GROOT), f"batch_1.{k}.median_ms") for k in ("transforms", "backbone", "head_1", "head_16")}
    g = load(GROOT)
    assert all(r["n"] == g["repeats"] for r in rows)
    return dict(
        id="groot-latency", kind="serving_latency", command="sbatch slurms/gr00t_n1.sh",
        title=f"GR00T N1 plans its next actions in {v[2]:.0f} ms with four denoising steps",
        question="How long does a robot foundation model need for its next actions?",
        reasons=[(f"Of one call, the transforms take {part['transforms']:.1f} ms and the backbone takes {part['backbone']:.1f} ms.",
                  "batch_1.transforms.median_ms, batch_1.backbone.median_ms"),
                 (f"The action head takes {part['head_1']:.1f} ms for 1 step and {part['head_16']:.1f} ms for 16 steps: "
                  f"about {(part['head_16'] - part['head_1']) / 15:.1f} ms for each more step.", "batch_1.head_1.median_ms, batch_1.head_16.median_ms")],
        conditions=[("The program times the whole policy call of GR00T-N1-2B on one recorded observation. No robot moved.", "vla/gr00t_n1/latency.py"),
                    (f"Batch size 1, median over {g['repeats']} calls after {g['warmup']} warm-up calls, PyTorch {g['env']['torch']}.",
                     "repeats, warmup, batch_1.policy_1.n, env.torch")],
        unit="ms", better="lower", rows=rows, x_name="Denoising steps", lesson="vla/gr00t_n1",
        chapters=["learning/03_diffusion_flow.py", "real2sim2real/62_flow_matching_chunk.py"])


def groups() -> list[dict]:
    made = [raster(), *([perception(k) for k in PERCEPTION] if perception_files() else []), learner(), grounding(), lora(),
            splats(), groot(), tensorrt(), k8s_scale(), k8s_recovery(), roofline()]
    for g in made:
        g["chapters"] = [BOOK + c for c in g["chapters"]]
        g["sources"] = sorted({f for r in g["rows"] for f, _ in r["from"]})
        # A result needs the command that makes its raw files again: its script must be in the repository.
        for path in (*g["chapters"], g["lesson"], *(w for w in g["command"].split() if w.endswith((".sh", ".py")))):
            if not (ROOT / path).exists():
                raise SystemExit(f"{g['id']}: {path} does not exist")
    return made


# ------------------------------------------------------------------------------------------- output


def number(v: float) -> str:
    for size, name in ((1e12, " trillion"), (1e9, " billion"), (1e6, " million")):
        if abs(v) >= size:
            return f"{v / size:.2f}{name}"
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.1f}"


KINDS = {"gpu_scale": "One task on different GPUs", "serving_latency": "Time for one answer", "throughput": "Work in one second",
         "recovery": "Recovery after a failure", "deployment": "Deployment"}


def markdown(made: list[dict], table: dict | None) -> str:
    up = lambda p: "../../" + p  # noqa: E731
    out = ["# Measured results", "",
           "Each number on this page comes from a result file of the repository. `collect.py` reads the files and writes this page.",
           "The robots and the scenes are simulated where the text says so. The column n gives the number of runs, calls or GPUs behind a value.", "",
           "| Finding | Group |", "|---|---|"]
    out += [f"| [{g['title']}](#{g['id']}) | {KINDS[g['kind']]} |" for g in made]
    for kind, name in KINDS.items():
        out += ["", f"## {name}"]
        for g in (g for g in made if g["kind"] == kind):
            out += ["", f'<a id="{g["id"]}"></a>', "", f"### {g['title']}", "", g["question"], "",
                    f"| Case | GPU | {g['unit']} | n |", "|---|---|---|---|"]
            out += [f"| {r['label']} | {r['gpu'] or 'none'} | {number(r['value'])} | {r.get('n', '')} |" for r in g["rows"]]
            best = "A higher value is better." if g["better"] == "higher" else "A lower value is better."
            out += ["", " ".join([best, *(f"{text} ({proof if proof.startswith('https://') else f'`{proof}`'})" for text, proof in g["reasons"])]), "",
                    " ".join(f"{text} (`{proof}`)" for text, proof in g["conditions"]), "", f"Make it again, from the repository root: `{g['command']}`.", "",
                    "Lesson: [{0}]({1}). Chapters: {2}. Data: {3}.".format(
                        g["lesson"], up(g["lesson"]), ", ".join(f"[{c.split('/', 1)[1]}]({up(c)})" for c in g["chapters"]),
                        ", ".join(f"[{s.split('/')[-1]}]({up(s)})" for s in g["sources"]))]
    if table:
        out += ["", "## All perception kernels", "", f'<a id="{table["id"]}"></a>', "", f"### {table['title']}", "",
                "[`bench_perception.py`](bench_perception.py) runs the same kernels on each GPU type. " + " ".join(f"{text} (`{proof}`)" for text, proof in table["conditions"]), "",
                "| Kernel, work in one second | " + " | ".join(table["gpus"]) + " |", "|---|" + "---|" * len(table["gpus"])]
        out += [f"| `{r['kernel']}`, {r['unit']} | " + " | ".join(number(v) for v in r["values"]) + " |" for r in table["rows"]]
        out += ["| GPUs measured | " + " | ".join(str(n) for n in table["gpus_measured"]) + " |", "", " ".join(f"{text} ({proof})" for text, proof in table["reasons"]), "",
                "To measure one more GPU type, submit the job with its name, from the repository root:", "",
                "```bash", "sbatch --constraint=L40S slurms/perception_bench.sh", "python interactive_math/evidence/collect.py", "```"]
    return "\n".join(out) + "\n"


def render() -> dict[pathlib.Path, str]:
    made, table = groups(), kernels() if perception_files() else None
    data = {"generated_from": sorted({s for g in made for s in g["sources"]}), "groups": made, "kernels": table}
    return {HERE / "evidence.json": json.dumps(data, indent=1, ensure_ascii=False) + "\n", HERE / "EVIDENCE.md": markdown(made, table)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="write nothing; exit status 1 when a file is out of date")
    args = parser.parse_args()
    stale = [p for p, text in render().items() if not p.is_file() or p.read_text(encoding="utf-8") != text]
    if args.check:
        for p in stale:
            print(f"out of date: {p.name}")
        return 1 if stale else 0
    for p, text in render().items():
        p.write_text(text, encoding="utf-8")
        print(p.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
