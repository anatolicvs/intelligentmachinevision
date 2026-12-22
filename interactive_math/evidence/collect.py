"""Collect measured results of the repository in evidence.json and EVIDENCE.md (ours).

Usage, from any folder:

  python interactive_math/evidence/collect.py            # write both files
  python interactive_math/evidence/collect.py --check    # exit status 1 when a file is out of date

No number is typed here. Each row names a result file and a path in it, such as `summary[3].wall_s_mean`, and the
value comes from there. A row with several paths states how it combines them: `mean` or `median`.
A text gets its ratios from the rows. Standard library only.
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
SERVING = "integrations/serving_reliability/results/"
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
        files: list[str] | None = None) -> dict:
    """One measured value. Several `files` with one path, or one file with several paths, combine to one value."""
    refs = [[f, p] for f in (files or [file]) for p in paths]
    value = COMBINE[combine]([lookup(load(f), p) for f, p in refs])
    out = {"label": label, "gpu": gpu, "value": value, "text": number(value)}
    if n is not None:
        out["n"] = n
    return out | {"from": refs, "combine": combine}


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
    return dict(
        id="grounding-latency", kind="gpu_scale",
        title=f"Finding one object takes {times(one100, one200)} times as long on the H100 node as on the H200 node",
        question="Does a newer GPU make a model that finds objects by name faster?",
        intuition=f"The image encoder is one large block of work. Both GPUs finish it in almost the same time ({enc100:.1f} and {enc200:.1f} ms). The model then writes the box as words, one word after the other. "
                  "Each word is a small job that the host processor must start, and the two nodes have different processors. "
                  "We did not measure the share of the processor and the share of the GPU memory separately.",
        conditions="Florence-2-large with greedy decoding, batch size 1, one run on each node, the same PyTorch and "
                   f"Transformers versions. Host processors: {load(h100)['cpu']} with the H100, {load(h200)['cpu']} with the H200.",
        unit="ms", better="lower", rows=rows, lesson="integrations/policy_api",
        chapters=["learning/05_attention.py", "real2sim2real/23_florence2_grounding.py", "mlsys/06_edge_budget.py"])


def lora():
    files = [POLICY.format("h100"), POLICY.format("h200")]
    rows = [row("LoRA fine-tuning", load(f)["gpu"], f, "training/examples_per_s") for f in files]
    t = load(files[0])["training"]
    return dict(
        id="lora-training", kind="gpu_scale",
        title=f"The same LoRA fine-tuning runs {times(rows[1]['value'], rows[0]['value'])} times as fast on the H200 node",
        question="How long does a small fine-tuning take?",
        intuition="LoRA trains two thin matrices beside each large frozen matrix, so one GPU and a few minutes are enough. "
                  "Both GPUs run the image encoder at the same speed, so the chip alone does not explain the gap. The nodes also differ in the host processor and in the GPU memory; "
                  "we did not measure the shares separately.",
        conditions=f"Florence-2-large, {t['examples']} training examples, {t['epochs']} epochs, batch size {t['batch']}, one GPU, "
                   "one run on each node, the same software versions.",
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
    return dict(
        id="raster-render", kind="gpu_scale",
        title=f"For classic camera rendering, the L40S is {times(rows[0]['value'], rows[2]['value'])} times as fast as the H200",
        question="Is the most expensive GPU always the fastest one?",
        intuition="A classic renderer draws triangles with the graphics units of the chip. Data-center chips of the H100 and "
                  "H200 family keep only two processor clusters that can do this work. The L40S is a graphics chip, "
                  "and all its clusters draw. In this scene, two large shadow maps take most of the time on the H200.",
        conditions="Simulated drone course in MuJoCo 3.9.0, one camera, 128 x 128 pixels, render time only. The value is the median "
                   "over the GPUs of one node (n). The host processors differ.",
        unit="frames/s", better="higher", rows=rows, lesson="integrations/mujofil",
        chapters=["perception/03_visibility_z_buffer.py", "perception/01_pinhole_camera.py", "mlsys/01_iron_law_roofline.py"])


def splat():
    rows = []
    for g in ("h200", "l40s"):
        for label, scene in (("Room, 2.4 million Gaussians", "_room"), ("Garden, 7.9 million Gaussians", "")):
            f = f"{SPLAT}composite_fps{scene}_{g}.json"
            at = where(f, "rows", mode="hybrid", res=256, n=256)
            millions = lookup(load(f), at)["n_gaussians"] / 1e6
            assert f"{millions:.1f} million" in label, (label, millions)
            rows.append(row(label, load(f)["gpu"], f, at + ".fps"))
    a, b, c, d = (r["value"] for r in rows)
    return dict(
        id="splat-render", kind="gpu_scale",
        title=f"For Gaussian splats the order turns: the H200 is {times(a, c)} to {times(b, d)} times as fast as the L40S",
        question="Which GPU renders a photo-real splat background faster?",
        intuition="A splat renderer is a compute program. It uses all processors of the chip and reads millions of "
                  "Gaussians from memory for each image. So it does not need the graphics units. A fast memory can help too; we did not measure its share. More Gaussians cost more time on both GPUs.",
        conditions="Simulated drone view with a splat background behind a ray-cast foreground, 256 x 256 pixels, 256 worlds. One run of 10 steps for each value, the same software versions.",
        unit="frames/s", better="higher", rows=rows, lesson="integrations/drone_mujoco/splat",
        chapters=["perception/08_volume_rendering.py", "real2sim2real/30_gaussian_splatting.py",
                  "real2sim2real/31_3dgrt_ray_tracing.py"])


def learner():
    rows = []
    for label, enc in (("Small image network", "nature_cnn"), ("Deep residual network", "impala_cnn")):
        for g in ("h200", "l40s"):
            f = f"{SPLAT}rl_learner_{g}.json"
            at = where(f, "rows", encoder=enc, res=128, n_worlds=4096, minibatch=16384)
            rows.append(row(label, load(f)["gpu"], f, at + ".update_samples_per_s"))
    a, b, c, d = (r["value"] for r in rows)
    return dict(
        id="rl-learner", kind="throughput",
        title=f"A PPO update from camera images runs {times(c, d)} to {times(a, b)} times as fast on the H200 as on the L40S",
        question="How many camera images can reinforcement learning digest in one second?",
        intuition="The learner reads each image, runs the network forward and backward, and changes the weights. "
                  "The small network does little arithmetic for each byte that it reads. So the memory speed counts more, and the gap is larger. The deep network does more arithmetic for each byte, and the gap shrinks. "
                  "This reading fits the numbers; we did not measure the memory traffic itself.",
        conditions="PPO update on random images of 128 x 128 pixels with minibatches of 16,384 samples. One GPU, one run, the same software versions. The images are synthetic, so this is the speed of the learner alone.",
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
    if len({(d["torch"], d["seed"], d["kernels"][kernel]["work_per_call"]) for d in data}) != 1:
        raise SystemExit("the perception results come from different software versions or sizes")
    rows = [row(spec["label"], d["gpu"], f, f"kernels.{kernel}.per_second_median_gpu", n=d["gpus_measured"])
            for f, d in zip(files, data)]
    copy = [d["kernels"]["memory_copy"]["per_second_median_gpu"] for d in data]
    speed = [r["value"] for r in rows]
    best, worst = max(rows, key=lambda r: r["value"]), min(rows, key=lambda r: r["value"])
    same = [r["value"] for r in rows] == sorted(speed)
    order = "The kernel ranks the GPUs in the same order as the copy test." if same else \
        "The order of the GPUs is close to the order of the copy test, but not the same. We did not measure the cause."
    return dict(
        id=spec["id"], kind="gpu_scale",
        title=f"The fastest of {len(rows)} GPU types runs {times(best['value'], worst['value'])} times as many "
              f"{spec['noun']} as the slowest",
        question=spec["question"],
        intuition="PyTorch runs this kernel as a chain of small operations, and each one reads and writes large arrays. "
                  f"So the memory speed sets much of the time. In a plain copy test, the fastest of these memories is {times(max(copy), min(copy))} times as fast as the slowest. {order}",
        conditions=f"Our benchmark bench_perception.py with PyTorch {data[0]['torch']} on each GPU: the same code, the same seed, "
                   f"{data[0]['kernels'][kernel]['repeats']} repeats, float32. The value is the median over the GPUs of one node "
                   "(n). The inputs are synthetic, and the results agree with a NumPy reference.",
        unit=spec["unit"], better="higher", rows=rows, lesson="interactive_math/evidence", chapters=spec["chapters"])


def batching():
    f = SERVING + "policy_gpu.json"
    gpu = load(f)["model"]["gpu"]
    rows = [row(f"{c} client{'s' if c > 1 else ''}, {name}", gpu, f,
                where(f, "sweep", clients=c, mode=mode) + ".throughput_rps")
            for c in (1, 8, 128) for name, mode in (("one by one", "no_batching"), ("batched", "dynamic_batching"))]
    return dict(
        id="policy-batching", kind="throughput",
        title=f"With 128 clients, batching answers {times(rows[5]['value'], rows[4]['value'])} times as many requests on the same GPU",
        question="What does a server gain when it answers waiting robots together?",
        intuition="One forward pass for many observations costs little more than one pass for a single observation. "
                  "The server takes all requests that wait and answers them in one pass. With one client nobody waits, so "
                  "batching changes nothing. It also does not cost anything there.",
        conditions=f"A small grasp policy ({load(f)['model']['parameters']:,} parameters) behind an HTTP server, one replica, closed-loop "
                   "clients on the same node, one run. The robot is simulated.",
        unit="requests/s", better="higher", rows=rows, lesson="integrations/serving_reliability",
        chapters=["mlsys/05_serving_queues.py"])


def vla_scale():
    f = SERVING + "vla_gpu.json"
    s = load(f)
    rows = [row(f"{len(r['served_by_replica'])} GPU{'s' if len(r['served_by_replica']) > 1 else ''}", s["meta"]["gpus"][0]["name"],
                f, f"scale[{i}].throughput_rps") for i, r in enumerate(s["scale"])]
    return dict(
        id="vla-replicas", kind="gpu_scale",
        title=f"Four copies of a robot foundation model answer {times(rows[-1]['value'], rows[0]['value'])} times as many requests as one",
        question="How much speed does each additional GPU add?",
        intuition="Each copy of the model has its own GPU and shares nothing with the others. "
                  "The GPU does almost all the work of a request. So each new GPU adds one more full share of answers.",
        conditions="pi0.5 with the public LIBERO weights. A request has two camera images, and an answer has 10 actions. Two clients for each copy, one run. The requests are synthetic.",
        unit="requests/s", better="higher", rows=rows, lesson="integrations/serving_reliability",
        chapters=["vla/01_pi0_flow_policy.py", "vla/03_pi05_knowledge_insulation.py", "mlsys/05_serving_queues.py"])


def failover():
    p, v = SERVING + "policy_gpu.json", SERVING + "vla_gpu.json"
    gpu = load(p)["model"]["gpu"]
    rows = [row("Small policy, one copy", gpu, p, "fault.injections[0].no_answer_gap_ms_max"),
            row("Small policy, second copy ready", gpu, p, "failover.injections[0].no_answer_gap_ms_max"),
            row("pi0.5, second copy ready", load(v)["meta"]["gpus"][0]["name"], v, "failover.injections[0].no_answer_gap_ms_max")]
    lost = [lookup(load(f), k)["failed_requests"] for f, k in
            ((p, "fault.injections[0]"), (p, "failover.injections[0]"), (v, "failover.injections[0]"))]
    restart = lookup(load(v), "failover.injections[0].start_to_ready_ms") / 1000
    return dict(
        id="server-failover", kind="recovery",
        title=f"With a second copy, the pause after a killed server is {times(rows[0]['value'], rows[1]['value'])} times shorter, and no request fails",
        question="How long does a robot wait when its policy server dies?",
        intuition="With one copy, every client waits until a new server has started. With a second copy, the client sends the "
                  f"request again to the copy that still runs. The large model shows why this matters. Its restart takes {restart:.0f} s, but the clients wait less than one second.",
        conditions="We stop one server process with SIGKILL under steady load, one time for each case. The value is the longest time in which one "
                   f"client got no answer. Failed requests: {lost[0]}, {lost[1]} and {lost[2]}, in the order of the rows. "
                   "The clients are simulated.",
        unit="ms", better="lower", rows=rows, lesson="integrations/serving_reliability",
        chapters=["mlsys/05_serving_queues.py", "real2sim2real/64_closed_loop_rollout.py"])


def k8s_scale():
    f = K8S + "scale.json"
    d = load(f)
    shards = d["runs"][0]["succeeded"]
    assert all(r["against_reference"]["same_outcome"] == r["against_reference"]["episodes"] for r in d["runs"])
    rows = [row(f"{s['parallelism']} pod{'s' if s['parallelism'] > 1 else ''} at a time", None, f, f"summary[{i}].wall_s_mean", n=s["runs"])
            for i, s in enumerate(d["summary"])]
    return dict(
        id="kubernetes-scale", kind="deployment",
        title=f"Kubernetes with 64 pods finishes the robot benchmark {times(rows[0]['value'], rows[-1]['value'])} times as fast as with one",
        question="How much time does a cluster save on a large robot evaluation?",
        intuition="The benchmark consists of independent episodes, so the pods never wait for each other. "
                  f"The gain stays below the number of pods for two reasons. Each pod needs time to start, and {shards} shards cannot fill 64 pods.",
        conditions=f"{shards} shards with {d['runs'][0]['against_reference']['episodes']} simulated grasp episodes on the CPU. A real Kubernetes {d['kubernetes']} control plane with {d['nodes']} worker nodes on one machine. Mean over n runs. "
                   "All runs give the same episode outcomes as the reference.",
        unit="s", better="lower", rows=rows, lesson="integrations/pipeline_k8s",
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
    return dict(
        id="kubernetes-recovery", kind="recovery",
        title="After a killed program, a deleted pod or a lost node, Kubernetes starts the lost work again",
        question="What happens to the work when a part of the cluster dies?",
        intuition="Kubernetes soon sees that a program or a pod is gone, and then waits before the next try. "
                  "A lost node only stops talking. The control plane must wait before it believes that the node is dead, so "
                  "this repair takes longest.",
        conditions=f"The simulated grasp benchmark with 16 pods at a time. One fault in each run, mean over n runs. The value is the "
                   f"time from the fault to the first new pod. Each run ends with all {done.pop()} shards. After a node loss, an "
                   "operator must mark the node as off before Kubernetes calls the job complete.",
        unit="s", better="lower", rows=rows, lesson="integrations/pipeline_k8s",
        chapters=["real2sim2real/13_evaluation.py", "mlsys/05_serving_queues.py"])


def i_round(r: dict) -> int:
    return round(r["intensity_flop_per_byte"])


def roofline():
    d = load(ROOFLINE)
    rows = []
    for i, r in enumerate(d["rows"]):
        if r["op"] == "gemm" and r["dtype"] == "fp16" and i_round(r) in (1, 8, 63, 455, 1365):
            rows.append(row(f"{r['intensity_flop_per_byte']:,.0f} operation{'s' if i_round(r) > 1 else ''} for each byte", d["meta"]["gpu"], ROOFLINE, f"rows[{i}].tflops"))
    assert len(rows) == 5
    return dict(
        id="roofline", kind="throughput",
        title=f"The same GPU reaches {times(rows[-1]['value'], rows[0]['value'])} times the speed when each byte gets more work",
        question="Why does a GPU rarely reach the speed on its data sheet?",
        intuition="A GPU must first fetch the numbers and then calculate with them. With little work for each byte, "
                  "the processors wait for the memory. With much work for each byte, the arithmetic is the limit, and the curve is flat.",
        conditions="Matrix products in FP16 with a growing batch, one GPU, median of repeated runs. The peak is the measured one, "
                   "not the value of the data sheet.",
        unit="TFLOP/s", better="higher", rows=rows, lesson="integrations/mlsysbook",
        chapters=["mlsys/01_iron_law_roofline.py"])


def tensorrt():
    gpu = load(EDGE)["gpu"]["gpu"]
    rows = [row(label, gpu, EDGE, f"variants.{v}.batch1_profile0.p50_ms", n=lookup(load(EDGE), f"variants.{v}.batch1_profile0.n"))
            for label, v in (("PyTorch, FP32", "torch_fp32"), ("PyTorch, FP16", "torch_fp16"),
                             ("TensorRT, FP32", "trt_fp32"), ("TensorRT, FP16", "trt_fp16"))]
    v = [r["value"] for r in rows]
    return dict(
        id="tensorrt-encoder", kind="serving_latency",
        title=f"FP16 and TensorRT make the image encoder {times(v[0], v[3])} times as fast as plain PyTorch",
        question="How much speed comes from the number format and the compiler?",
        intuition=f"Half precision gives most of the gain: {times(v[0], v[1])} times in PyTorch, because the GPU has special units for short "
                  f"numbers. TensorRT joins layers and adds {times(v[1], v[3])} times. The FP32 engine of TensorRT is also fast: it uses the TF32 units, and the PyTorch FP32 run does not.",
        conditions="Image encoder of Florence-2-large, one image of 768 x 768 pixels, median over n calls, one GPU. With the FP16 engine, "
                   "the final boxes on the test frames are almost identical to the reference. INT8 is not in this list: it changed the boxes too much.",
        unit="ms", better="lower", rows=rows, lesson="integrations/policy_api/edge",
        chapters=["mlsys/03_quantization.py", "mlsys/06_edge_budget.py"])


def groot():
    gpu = load(GROOT)["env"]["gpu"]
    rows = [row(f"{k} denoising step{'s' if k > 1 else ''}", gpu, GROOT, f"batch_1.policy_{k}.median_ms",
                n=lookup(load(GROOT), f"batch_1.policy_{k}.n")) for k in (1, 2, 4, 8, 16)]
    v = [r["value"] for r in rows]
    return dict(
        id="groot-latency", kind="serving_latency",
        title=f"GR00T N1 plans its next actions in {v[2]:.0f} ms with four denoising steps",
        question="Can a robot foundation model answer fast enough for a control loop?",
        intuition="The model looks at the image and reads the task one time. After that it cleans a noisy action plan in small steps. "
                  f"So the time is a fixed part plus about {(v[4] - v[0]) / 15:.1f} ms for each step. Fewer steps give a faster answer.",
        conditions="GR00T N1 policy call with preprocessing, batch size 1, median over n calls on one GPU. Input: a recorded robot "
                   "observation. No robot moved.",
        unit="ms", better="lower", rows=rows, lesson="vla/gr00t_n1",
        chapters=["learning/03_diffusion_flow.py", "real2sim2real/62_flow_matching_chunk.py"])


def groups() -> list[dict]:
    made = [raster(), splat(), *([perception(k) for k in PERCEPTION] if perception_files() else []), learner(), grounding(), lora(), vla_scale(),
            groot(), tensorrt(), batching(), failover(), k8s_scale(), k8s_recovery(), roofline()]
    for g in made:
        g["chapters"] = [BOOK + c for c in g["chapters"]]
        g["sources"] = sorted({f for r in g["rows"] for f, _ in r["from"]})
        for path in (*g["chapters"], g["lesson"]):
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


def markdown(made: list[dict]) -> str:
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
            out += ["", f"{best} {g['intuition']}", "", g["conditions"], "",
                    "Lesson: [{0}]({1}). Chapters: {2}. Data: {3}.".format(
                        g["lesson"], up(g["lesson"]), ", ".join(f"[{c.split('/', 1)[1]}]({up(c)})" for c in g["chapters"]),
                        ", ".join(f"[{s.split('/')[-1]}]({up(s)})" for s in g["sources"]))]
    files = perception_files()
    if files:
        data = [load(f) for f in files]
        names = list(data[0]["kernels"])
        out += ["", "## All perception kernels", "",
                f"[`bench_perception.py`](bench_perception.py) runs the same kernels on each GPU type with PyTorch {data[0]['torch']}.",
                "The first row is a copy inside the GPU memory: it shows the memory speed.", "",
                "| Kernel, work in one second | " + " | ".join(d["gpu"] for d in data) + " |", "|---|" + "---|" * len(data)]
        out += [f"| `{k}`, {data[0]['kernels'][k]['unit']} | " + " | ".join(number(d["kernels"][k]["per_second_median_gpu"]) for d in data) + " |"
                for k in names]
        out += ["| GPUs measured | " + " | ".join(str(d["gpus_measured"]) for d in data) + " |", ""]
        slow = [d["gpu"] for d in data if d["kernels"]["pixel_to_ray"]["per_second_median_gpu"] >
                1.2 * d["kernels"]["pixel_to_ray_matmul"]["per_second_median_gpu"]]
        text = ("Both `pixel_to_ray` rows compute the same rays. The first one writes the rotation as three products. "
                "The second one calls the matrix library.")
        if slow:
            text += (f" On the {' and the '.join(slow)}, the library call is the slower way; the cause is not measured. "
                     "So measure a kernel on the GPU that will run it.")
        out += [text, "", "To measure one more GPU type, submit the job with its name, from the repository root:", "",
                "```bash", "tools/submit.sh --constraint=L40S slurms/perception_bench.sh", "python interactive_math/evidence/collect.py", "```"]
    return "\n".join(out) + "\n"


def render() -> dict[pathlib.Path, str]:
    made = groups()
    data = {"generated_from": sorted({s for g in made for s in g["sources"]}), "groups": made}
    return {HERE / "evidence.json": json.dumps(data, indent=1, ensure_ascii=False) + "\n", HERE / "EVIDENCE.md": markdown(made)}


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
