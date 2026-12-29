# SPDX-License-Identifier: Apache-2.0
"""Build the presentation of the policy API from the executed notebook and the result files.

    python integrations/policy_api/presentation/build.py
    python integrations/policy_api/presentation/build.py --run-dir RUN_FOLDER
    python integrations/policy_api/presentation/build.py --image-notebook NOTEBOOK_WITH_FRAMES
    python integrations/policy_api/presentation/build.py --bulldozer-run RUN_FOLDER --bulldozer-frames FRAME_FOLDER
    python integrations/policy_api/presentation/build.py --employer NAME

The build has four steps:

1. Copy the output images of the notebook and the serving figures to `assets/`. With `--image-notebook` the
   images come from a second executed copy of the notebook, for example the copy whose figures show the frames.
2. Read every number of the deck into `assets/metrics.json`: from the notebook outputs, from `results/*.json`
   and, with `--run-dir`, from the run folder of the notebook job (answers and GPU samples of the live stage).
3. Draw nine figures, each with a PNG copy: `architecture`, `purpose`, `pipeline`, `finetune`, `action`,
   `optimize`, `optimize_bars`, `lora_bars` and `nextstage`.
4. With `--video-file`, cut one frame of the site video for the title slide and one for the video poster.
5. Fill the placeholders of `deck.md.in` and write `presentation.md`.

A picture with a video frame comes from `--image-notebook`. A plot comes from the notebook that gives the numbers,
so a curve on a slide and the number beside it belong to the same run.

A placeholder without a value stops the build, so no measured number of the deck is typed by hand.
Settings such as the frame size or the health check period come from the code of this folder.
Without `--run-dir` the build keeps the `telemetry.*` values of an existing `assets/metrics.json`, when they
belong to the same Slurm job as the notebook.
"""

from __future__ import annotations

import argparse
import ast
import base64
import datetime
import json
import pathlib
import pickle
import re
import shutil
import statistics
import subprocess
import sys
from xml.sax.saxutils import escape

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
REPO = PROJECT.parents[1]

# Code cells of the notebook, each found by a text that only this cell holds.
CELLS = {
    "machine": "MACHINE = {",
    "data": "AUTO = json.loads(",
    "split_plot": "SPLIT_COLORS = {",
    "florence": "MODEL_ID, REVISION =",
    "camera": "def camera(height=",
    "geometry": "CAM = camera()",
    "planner": "def plan_target(",
    "detections": "show_frames(SAMPLE, truth=AUTO_BOXES)",
    "top_view": "top = cv2.remap(",
    "flux": "flux = Client(",
    "examples": "train, val = examples(",
    "training": "EPOCHS, BATCH, LEARNING_RATE =",
    "curves": "left.plot(epochs[1:]",
    "evaluation": "RESULTS = {(m, t): evaluate",
    "checks": "show_frames(check, net=model_ft, truth=REFERENCE)",
    "latency": "def latency_ms(",
    "gpu_runs": "GPU_RUNS = sorted(",
    "deploy": "REPLICAS = torch.cuda.device_count()",
    "served": "def ask(frame_id)",
    "live": 'STREAMS = SERVING["scale"]',
    "flux_gpus": "PUBLISHED_H200_MS =",
}

# Output images of the notebook: cell -> file names in output order.
IMAGES = {
    "split_plot": ("split_timeline", "sample_frames"),
    "detections": ("detections_zero_shot",),
    "top_view": ("mask_top_view",),
    "flux": ("flux_action_chunk",),
    "curves": ("lora_curves",),
    "checks": ("precision_recall", "detections_lora_reference"),
    "latency": ("latency_stages",),
    "gpu_runs": ("quality_latency_gpus",),
    "served": ("served_policy_answers",),
    "live": ("live_latency_hist",),
    "flux_gpus": ("flux_gpus",),
}

# Pictures that show video frames. Only these come from --image-notebook; plots come from the numbers notebook.
WITH_FRAMES = {"sample_frames", "detections_zero_shot", "mask_top_view", "flux_action_chunk",
               "detections_lora_reference", "served_policy_answers"}

FIGURES = ("serving_scale.png", "serving_kill.png", "serving_netem.png", "serving_overload.png",
           "system.png", "geometry.png")


class Notebook:
    """The code cells of an executed notebook and their outputs."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        self.cells = [c for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]

    def cell(self, key: str) -> dict:
        hits = [c for c in self.cells if CELLS[key] in "".join(c["source"])]
        if len(hits) != 1:
            raise SystemExit(f"{self.path}: {len(hits)} code cells hold {CELLS[key]!r}, expected 1")
        return hits[0]

    def text(self, key: str) -> str:
        return "".join("".join(o["text"]) for o in self.cell(key)["outputs"] if o["output_type"] == "stream")

    def tables(self, key: str) -> list[list[dict]]:
        out = []
        for o in self.cell(key)["outputs"]:
            if o["output_type"] in ("display_data", "execute_result") and "text/markdown" in o["data"]:
                lines = [ln for ln in "".join(o["data"]["text/markdown"]).splitlines() if ln.startswith("|")]
                head = [h.strip() for h in lines[0].strip("|").split("|")]
                out.append([dict(zip(head, (v.strip() for v in ln.strip("|").split("|")))) for ln in lines[2:]])
        return out

    def images(self, key: str) -> list[tuple[str, bytes]]:
        out = []
        for o in self.cell(key)["outputs"]:
            for kind, data in o.get("data", {}).items():
                if kind.startswith("image/"):
                    out.append((kind.split("/")[1], base64.b64decode("".join(data))))
        return out


def grab(pattern: str, text: str, where: str) -> tuple[str, ...]:
    m = re.search(pattern, text)
    if not m:
        raise SystemExit(f"{where}: no match for {pattern!r}")
    return m.groups()


def pct(values: list[float], p: float) -> float:
    """Percentile with linear interpolation, as numpy.percentile does."""
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def span(values: list[float], digits: int = 0) -> str:
    lo, hi = round(min(values), digits), round(max(values), digits)
    if digits == 0:
        lo, hi = int(lo), int(hi)
    return f"{lo}" if lo == hi else f"{lo} to {hi}"


def notebook_metrics(nb: Notebook) -> dict:
    m: dict = {}
    run = nb.tables("machine")[0][0]
    for key in ("gpu", "gpu_memory_gib", "gpus", "driver", "cpu", "cpu_cores", "slurm_job", "torch", "date"):
        m[f"run.{key}"] = run[key]
    m["run.day"] = run["date"].split()[0]

    split = {row["split"]: row for row in nb.tables("data")[0]}
    for name, row in split.items():
        m[f"data.{name}"] = sum(int(v) for k, v in row.items() if k != "split")
    m["data.frames"] = sum(m[f"data.{name}"] for name in split)
    m["data.reference_frames"] = int(grab(r"reference frames with boxes: (\d+)", nb.text("data"), "data")[0])

    m["florence.params_m"] = int(grab(r"(\d+) M parameters", nb.text("florence"), "florence")[0])

    m["geo.horizon_row"] = grab(r"horizon row: (-?[\d.]+)", nb.text("geometry"), "geometry")[0]
    height, pitch = grab(r"def camera\(height=([\d.]+), pitch_deg=([\d.]+)\)", "".join(nb.cell("camera")["source"]), "camera code")
    m["geo.cam_height_m"], m["geo.cam_pitch_deg"] = f"{float(height):g}", f"{float(pitch):g}"
    shift = {row["change of the camera"]: abs(float(row["shift of Y (%)"])) for row in nb.tables("geometry")[0]}
    m["geo.pitch_shift_pct"], m["geo.height_shift_pct"] = shift["pitch + 1 degree"], shift["height + 10 cm"]
    target = nb.tables("planner")[0][0]
    x, y = (float(c) for c in grab(r"\((-?[\d.]+), (-?[\d.]+)\)", target["ground (m)"], "planner"))
    m["geo.target_right_m"], m["geo.target_ahead_m"] = f"{abs(x):.1f}", f"{y:.1f}"
    m["geo.target_side"] = "right" if x >= 0 else "left"
    m["geo.range_m"], m["geo.bearing_deg"] = target["range (m)"], target["bearing (deg)"]

    flux = nb.text("flux")
    m["flux.actions"], m["flux.values"], _, m["flux.horizon_s"] = grab(
        r"chunk \((\d+), (\d+)\): (\d+) actions for ([\d.]+) s", flux, "flux")
    m["flux.round_trip_ms"], m["flux.policy_ms"], m["flux.rtf"] = grab(
        r"median of 10 calls: (\d+) ms round trip, (\d+) ms in the policy, real-time factor ([\d.]+)", flux, "flux")
    m["flux.rate_hz"] = round(int(m["flux.actions"]) / float(m["flux.horizon_s"]))

    m["lora.train_examples"], m["lora.val_examples"] = grab(
        r"(\d+) training examples, (\d+) validation examples", nb.text("examples"), "examples")
    train = nb.text("training")
    trainable, total, share = grab(r"trainable params: ([\d,]+) \|\| all params: ([\d,]+) \|\| trainable%: ([\d.]+)",
                                   train, "training")
    m["lora.trainable_m"] = round(int(trainable.replace(",", "")) / 1e6, 2)
    m["lora.total_m"] = round(int(total.replace(",", "")) / 1e6)
    m["lora.trainable_pct"] = round(float(share), 2)
    m["lora.best_epoch"], m["lora.best_val_loss"] = grab(
        r"kept the adapter of epoch (\d+): lowest val loss ([\d.]+)", train, "training")
    code = "".join(nb.cell("training")["source"])
    m["lora.rank"], m["lora.alpha"] = grab(r"LoraConfig\(r=(\d+), lora_alpha=(\d+)", code, "training code")
    m["lora.lr"] = grab(r"LEARNING_RATE = \d+, \d+, ([\de.-]+)", code, "training code")[0]
    m["lora.targets"] = ", ".join(re.findall(r'"(\w+_proj)"', code))
    stats = ast.literal_eval(grab(r"(\{'examples'.+\})", train, "training")[0])
    m["lora.epochs"], m["lora.batch"] = stats["epochs"], stats["batch"]
    m["lora.seconds"] = round(stats["seconds"])
    m["lora.examples_per_s"], m["lora.peak_gib"] = stats["examples_per_s"], stats["peak_memory_gib"]

    summary, by_object = nb.tables("evaluation")
    for row in summary:
        if row["labels"].startswith("automatic"):
            key = "zero" if row["model"] == "zero-shot" else "lora"
            m[f"eval.auto.{key}.iou"], m[f"eval.auto.{key}.iou_ci"] = row["mean IoU"].split()[0], row["mean IoU"]
            m["eval.auto.objects"] = row["objects"]
        if row["labels"] == "reference":
            key = "zero" if row["model"] == "zero-shot" else "lora"
            m[f"eval.{key}.iou"] = row["mean IoU"].split()[0]
            m[f"eval.{key}.iou_ci"] = row["mean IoU"]
            m[f"eval.{key}.hit"] = row["IoU >= 0.5"]
            m[f"eval.{key}.ap"] = row["AP at 0.5"]
            m["eval.objects"] = row["objects"]
    for row in by_object:
        m[f"eval.object.{row['object']}"] = f"{row['zero-shot']} to {row['LoRA']}"
        m[f"eval.{row['object']}.zero"], m[f"eval.{row['object']}.lora"] = row["zero-shot"], row["LoRA"]
        m[f"eval.{row['object']}.objects"] = row["objects"]

    names = {"image processor (CPU)": "processor", "image encoder": "encoder", "1 object, greedy": "one_greedy",
             "4 objects, greedy": "four_greedy", "4 objects, 3 beams": "four_beams"}
    latency = nb.tables("latency")[0]
    m["lat.budget_ms"] = max(int(n) for key in latency[0] for n in re.findall(r"share of (\d+) ms", key))
    for row in latency:
        if row["call"] in names:
            m[f"lat.{names[row['call']]}_ms"] = float(row["median (ms)"])
    m["lat.iou_greedy"], m["lat.iou_beams"] = grab(
        r"mean IoU ([\d.]+) with greedy decoding, ([\d.]+) with 3 beams", nb.text("latency"), "latency")
    m["derived.beam_cost_ms"] = round(m["lat.four_beams_ms"] - m["lat.four_greedy_ms"], 1)
    m["derived.frame_budget_ms"] = 33.3

    m["deploy.replicas"], m["deploy.ready_s"] = grab(r"(\d+) replicas ready after (\d+) s", nb.text("deploy"), "deploy")
    share = grab(r'"--gpu-memory-utilization", ([\d.]+)', "".join(nb.cell("deploy")["source"]), "deploy")[0]
    m["deploy.gpu_mem_pct"] = round(100 * float(share))

    served = nb.tables("served")[0]
    m["served.count"] = len(served)
    m["served.replica_ms"] = span([float(r["in the replica (ms)"]) for r in served])
    m["served.phases"] = ", ".join(dict.fromkeys(f"`{r['phase']}`" for r in served))

    live = nb.tables("live")[0][0]
    m["live.replicas"], m["live.streams"] = live["replicas"], live["streams"]
    m["live.due"], m["live.answered"] = live["clips due"], live["answered"]
    m["live.answers_per_s"] = live["answers/s"]
    m["live.p50_ms"], m["live.p95_ms"] = int(live["latency p50 (ms)"]), int(live["latency p95 (ms)"])
    m["live.realtime"] = live["real time"]
    return m


def result_metrics(project: pathlib.Path) -> dict:
    m: dict = {}
    d = json.loads((project / "results" / "serving.json").read_text())
    jobs = {stage: run["job"] for run in d["runs"] for stage in run["stages"]}
    m["serving.job_scale"], m["serving.job_stress"] = jobs["scale"], jobs["kill"]
    m["serving.rate"] = d["settings"]["rate"]
    deadline = 1e3 * d["settings"]["deadline_s"]
    m["serving.deadline_ms"] = round(deadline)
    m["serving.gpu_mem_pct"] = round(100 * d["settings"]["gpu_mem"])

    one = d["latency"]["summary"]
    m["single.p50_ms"], m["single.p95_ms"] = round(one["latency_ms"]["p50_ms"]), round(one["latency_ms"]["p95_ms"])
    m["single.cold_start_s"] = round(d["latency"]["cold_start_s"], 1)

    kv = []
    for n, scale in d["scale"].items():
        levels = {lv["streams"]: lv for lv in scale["levels"]}
        best = levels[scale["max_realtime_streams"]]["summary"]
        m[f"scale.{n}.streams"] = scale["max_realtime_streams"]
        m[f"scale.{n}.p95_ms"] = round(best["latency_ms"]["p95_ms"])
        m[f"scale.{n}.answers_per_s"] = round(best["answers_per_s"], 1)
        m[f"scale.{n}.cold_start_s"] = round(scale["ready_s"], 1)
        m[f"scale.{n}.per_gpu_16"] = round(levels[16 * int(n)]["summary"]["answers_per_s"] / int(n), 1)
        over = min(s for s in levels if s > scale["max_realtime_streams"])
        m[f"scale.{n}.over_streams"] = over
        m[f"scale.{n}.over_p95_ms"] = round(levels[over]["summary"]["latency_ms"]["p95_ms"])
        kv += [lv["gpu"]["vllm"]["ray_vllm_kv_cache_usage_perc"]["max_replica"] for lv in scale["levels"]]
    top = str(max(int(n) for n in d["scale"]))
    m["scale.top"] = top
    m["derived.over_by_ms"] = m[f"scale.{top}.over_p95_ms"] - m["serving.deadline_ms"]
    m["derived.scale_keep_pct"] = round(100 * m[f"scale.{top}.per_gpu_16"] / m["scale.1.per_gpu_16"])
    m["scale.kv_cache_max_pct"] = round(100 * max(kv), 1)

    kill = d["kill"]
    m["kill.replicas"], m["kill.streams"] = kill["replicas"], kill["streams"]
    m["kill.in_flight_failed"] = kill["summary"]["status_counts"].get("http_500", 0)
    m["kill.failed_after"] = kill["failed_requests_after_kill"]
    m["kill.detected_s"], m["kill.back_s"] = round(kill["detected_s"], 1), round(kill["replica_back_s"], 1)

    worst = max(d["netem"]["rows"], key=lambda row: row["rtt_ms"])
    m["netem.rtt_ms"], m["netem.streams"] = round(worst["rtt_ms"]), worst["streams"]
    m["netem.remote_age_ms"] = round(worst["age_remote_only"]["age_ms"]["p95_ms"])
    m["netem.fallback_age_ms"] = round(worst["age_with_fallback"]["age_ms"]["p95_ms"])
    m["netem.local_size"] = " x ".join(str(v) for v in d["netem"]["local_size"])

    for policy, run in d["overload"].items():
        s = run["summary"]
        m["overload.streams"] = run["streams"]
        m[f"overload.{policy}.answered_pct"] = round(100 * s["answered_share"])
        m[f"overload.{policy}.p95_ms"] = round(s["latency_ms"]["p95_ms"])
        m[f"overload.{policy}.max_ms"] = round(s["latency_ms"]["max_ms"])
        m[f"overload.{policy}.answers_per_s"] = round(s["answers_per_s"])
        m[f"overload.{policy}.age_ms"] = round(run["age"]["age_ms"]["p95_ms"])
    m["derived.fresh_dropped_pct"] = 100 - m["overload.fresh.answered_pct"]
    m["derived.fresh_cut_pct"] = round(100 * (1 - m["overload.fresh.p95_ms"] / m["overload.queue.p95_ms"]))
    m["derived.queue_p95_s"] = round(m["overload.queue.p95_ms"] / 1e3, 1)
    m["derived.fresh_p95_s"] = round(m["overload.fresh.p95_ms"] / 1e3, 1)

    q = json.loads((project / "results" / "quality.json").read_text())
    m["quality.answer_tokens"] = round(q["training"]["seed0"]["answer_tokens_mean"])
    m["quality.parse_errors"] = sum(model["timing"].get("parse_errors", 0) for model in q["models"].values() if "timing" in model)
    ref = {name: model["vs_reference"] for name, model in q["models"].items() if "vs_reference" in model}
    seeds = [ref[name] for name in sorted(ref) if re.fullmatch(r"student_lora\d", name)]
    m["quality.seeds"] = len(seeds)
    m["quality.student_phase"] = span([s["phase"]["rate"] for s in seeds], 2)
    m["quality.student_iou"] = span([s["mean_iou_all_objects"]["mean"] for s in seeds], 2)
    m["quality.teacher_phase"] = f'{ref["teacher"]["phase"]["rate"]:.2f}'
    m["quality.teacher_iou"] = f'{ref["teacher"]["mean_iou_all_objects"]["mean"]:.2f}'
    m["quality.base_phase"] = f'{ref["student_base"]["phase"]["rate"]:.2f}'
    m["quality.base_iou"] = f'{ref["student_base"]["mean_iou_all_objects"]["mean"]:.2f}'
    m["quality.student_phase_pct"] = span([100 * s["phase"]["rate"] for s in seeds])
    m["quality.teacher_phase_pct"] = round(100 * ref["teacher"]["phase"]["rate"])
    m["quality.base_phase_pct"] = round(100 * ref["student_base"]["phase"]["rate"])
    m["quality.student_iou_mid"] = statistics.mean(s["mean_iou_all_objects"]["mean"] for s in seeds)
    m["quality.student_phase_mid"] = statistics.mean(100 * s["phase"]["rate"] for s in seeds)
    m["quality.box_share_pct"] = round(100 * m["quality.student_iou_mid"] / ref["teacher"]["mean_iou_all_objects"]["mean"])
    m["quality.cases"] = ref["teacher"]["phase"]["n"]
    timing = {name: model["timing"] for name, model in q["models"].items() if "timing" in model}
    lora_runs = [timing[name]["clips_per_s"] for name in sorted(timing) if re.fullmatch(r"student_lora\d", name)]
    m["quality.student_speed"] = round(statistics.mean(lora_runs))
    m["quality.base_speed"] = round(timing["student_base"]["clips_per_s"])
    m["quality.teacher_speed"], m["quality.teacher_gpus"] = round(timing["teacher"]["clips_per_s"]), timing["teacher"]["tensor_parallel"]
    m["quality.teacher_b"] = int(grab(r"-(\d+)B", timing["teacher"]["model"], "teacher model name")[0])
    lora = q["training"]["seed0"]
    m["quality.student_b"] = round(lora["all_params"] / 1e9)
    m["quality.lora_pct"] = round(100 * lora["trainable_params"] / lora["all_params"], 1)
    m["quality.lora_rank"], m["quality.lora_alpha"] = lora["rank"], lora["alpha"]
    m["quality.lora_examples"], m["quality.lora_best_epoch"] = lora["examples"], lora["best_epoch"]

    site = json.loads((project / "results" / "bulldozer_site.json").read_text())
    seeds = [m["vs_teacher"] for name, m in sorted(site["models"].items()) if re.fullmatch(r"student_lora\d", name)]
    m["bulldozer.clips"] = site["test_clips"]
    m["bulldozer.student_iou"] = span([s["mean_iou_all_objects"]["mean"] for s in seeds], 2)

    bench = json.loads((project / "edge" / "results" / "latency.json").read_text())
    edge = bench["variants"]
    fp16, fp32 = edge["trt_fp16"]["batch1_profile0"]["p50_ms"], edge["torch_fp32"]["batch1_profile0"]["p50_ms"]
    m["edge.trt_fp16_ms"], m["edge.speedup"] = round(fp16, 2), round(fp32 / fp16, 1)
    # The same encoder in four forms: the time for one picture and the agreement of the boxes with the original.
    same = json.loads((project / "edge" / "results" / "e2e.json").read_text())["variants"]
    forms = {"fp32": "torch_fp32", "fp16": "torch_fp16", "engine": "trt_fp16", "int8": "trt_int8_max"}
    for key, name in forms.items():
        m[f"edge.{key}_ms"] = round(edge[name]["batch1_profile0"]["p50_ms"], 1)
        m[f"edge.{key}_iou"] = f'{same[name]["iou_mean"]:.2f}'
    m["edge.pairs"], m["edge.runs"] = same["trt_fp16"]["pairs"], bench["iters"]
    m["edge.int8_iou_span"] = span([run["iou_mean"] for name, run in same.items() if name.startswith("trt_int8")], 2)
    m["edge.fp16_speedup"] = round(fp32 / edge["torch_fp16"]["batch1_profile0"]["p50_ms"], 1)
    qos = json.loads((project / "ros2" / "results" / "qos.json").read_text())["cases"]
    m["ros2.stale_reliable_pct"] = round(100 * qos["reliable_depth50"]["stale_stop_rate"], 1)
    m["ros2.stale_best_effort_pct"] = round(100 * qos["best_effort_depth1"]["stale_stop_rate"], 1)
    return m


def loop_metrics(repo: pathlib.Path) -> dict:
    """The pilot run of the simulation loop in vla/flux3_action: collect, fine-tune with LoRA, serve, evaluate."""
    results = repo / "vla" / "flux3_action" / "results"
    train = json.loads((results / "training.json").read_text())["round1"]
    test = json.loads((results / "sim.json").read_text())["round1"]["round1"]["all"]
    held_out = train["log_means"]["eval_loss"]
    return {"loop.demos": train["data"]["episodes"], "loop.steps": train["steps"], "loop.gpus": train["gpus"],
            "loop.eval_first": f"{held_out[0][1]:.2f}", "loop.eval_last": f"{held_out[-1][1]:.2f}",
            "loop.success": f'{test["success"]} of {test["n"]}'}


def telemetry_metrics(run_dir: pathlib.Path, warm_s: float = 2.0) -> dict:
    """The live stage of the notebook job: the answers of the client and the 1 Hz GPU samples of that window."""
    m: dict = {}
    records = [json.loads(line) for path in sorted((run_dir / "live").glob("answers_*.jsonl"))
               for line in path.read_text().splitlines() if line.strip()]
    ok = [r for r in records if r["status"] == "ok"]
    t0, t1 = min(r["capture_ts"] for r in records), max(r["recv_ts"] for r in ok)
    latency = [1e3 * (r["recv_ts"] - r["capture_ts"]) for r in ok]
    late = [1e3 * (r["recv_ts"] - r["capture_ts"]) for r in ok if r["capture_ts"] - t0 >= warm_s]
    m["telemetry.answers"], m["telemetry.ok"] = len(records), len(ok)
    m["telemetry.p50_ms"], m["telemetry.p95_ms"] = round(pct(latency, 50)), round(pct(latency, 95))
    m["telemetry.warm_s"], m["telemetry.p95_after_warm_ms"] = round(warm_s), round(pct(late, 95))
    m["telemetry.engine_p50_ms"] = round(pct([r["engine_ms"] for r in ok], 50))
    m["telemetry.decode_p50_ms"] = round(pct([r["server_ms"] - r["engine_ms"] for r in ok], 50), 1)
    m["telemetry.transport_p50_ms"] = round(pct([1e3 * (r["recv_ts"] - r["send_ts"]) - r["server_ms"] for r in ok], 50), 1)
    m["derived.engine_share_pct"] = round(100 * m["telemetry.engine_p50_ms"] / m["telemetry.p50_ms"])
    per_replica: dict = {}
    for r in ok:
        per_replica[r["pid"]] = per_replica.get(r["pid"], 0) + 1
    m["telemetry.per_replica"] = span(list(per_replica.values()))

    use: dict = {}
    for line in (run_dir / "gpu.csv").read_text().splitlines():
        part = [p.strip() for p in line.split(",")]
        try:        # the time of a sample is local time, as the times of the answers are
            ts = datetime.datetime.strptime(part[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
        except ValueError:
            continue
        if t0 <= ts <= t1:
            use.setdefault(int(part[1]), []).append((float(part[2]), float(part[3])))
    if not use:
        raise SystemExit(f"{run_dir}/gpu.csv: no sample in the live window (another time zone?)")
    m["telemetry.gpu_util_pct"] = span([statistics.mean(u for u, _ in rows) for rows in use.values()])
    m["telemetry.gpu_mem_gib"] = span([max(mem for _, mem in rows) / 1024 for rows in use.values()])

    cache = pickle.loads((run_dir / "frames.pkl").read_bytes())      # the JPEG cache of the client, written by the job
    sizes = [len(jpeg) for source in cache.values() for jpeg in source["jpgs"]]
    m["telemetry.payload_kb"] = round(2 * statistics.mean(sizes) / 1e3)
    m["derived.raw_pair_mb"] = round(2 * 1280 * 720 * 3 / 1e6, 1)
    m["derived.payload_ratio"] = round(1e3 * m["derived.raw_pair_mb"] / m["telemetry.payload_kb"])
    return m


SOURCES = {
    "run": "demo.ipynb, table of the first code cell",
    "data": "demo.ipynb, section Data",
    "florence": "demo.ipynb, section 1",
    "geo": "demo.ipynb, sections 4 and 5: assumed camera, sensitivity table, planner target",
    "flux": "demo.ipynb, section 5",
    "lora": "demo.ipynb, section 2",
    "eval": "demo.ipynb, section 3, reference labels",
    "lat": "demo.ipynb, section 3, latency table",
    "deploy": "demo.ipynb, section 6",
    "served": "demo.ipynb, section 6, table of the four answers",
    "live": "demo.ipynb, section 6, table of the live run",
    "serving": "results/serving.json, settings and runs",
    "single": "results/serving.json, stage latency",
    "scale": "results/serving.json, stage scale",
    "kill": "results/serving.json, stage kill",
    "netem": "results/serving.json, stage netem",
    "overload": "results/serving.json, stage overload",
    "quality": "results/quality.json, models (reference labels) and training.seed0",
    "edge": "edge/results/latency.json and edge/results/e2e.json",
    "ros2": "ros2/results/qos.json",
    "loop": "vla/flux3_action/results/training.json and sim.json, round 1 of the pilot run",
    "telemetry": "run folder of the notebook job: live/answers_*.jsonl, gpu.csv, frames.pkl",
    "derived": "computed in build.py from the values above",
    "profile": "options --employer and --profile-title of build.py",
    "bulldozer": "results/bulldozer_site.json, student against the teacher",
    "visual": "options --bulldozer-run and --bulldozer-frames of build.py",
    "video": "pins.py, VIDEOS: public address of the loader video; stills from --video-file",
}


# The architecture figure, in the tile style of shared/flow_figure.py.

def icon_socket(bg: str) -> str:
    """Two arrows in opposite directions: a request and its answer."""
    del bg
    return ('<g fill="none" stroke="#fff" stroke-width="6" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M16 36 H82 M66 20 L84 36 L66 52"/><path d="M84 66 H18 M34 50 L16 66 L34 82"/></g>')


def icon_robot(bg: str) -> str:
    """A robot arm with a gripper, after the line art of shared/flow_figure.py."""
    return ('<g transform="translate(2 4) scale(0.69)" fill="none" stroke="#fff" stroke-width="7" '
            'stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M28 128 H112"/><path d="M44 128 V112 H96 V128"/><path d="M70 112 V98"/>'
            '<path d="M70 92 L44 46"/><path d="M44 46 L106 24"/><path d="M106 24 L112 22"/>'
            '<path d="M123 7 L108 12 L116 34 L131 29"/>'
            f'<circle cx="70" cy="92" r="9" fill="{bg}"/><circle cx="44" cy="46" r="9" fill="{bg}"/>'
            f'<circle cx="106" cy="24" r="7" fill="{bg}"/></g>')


def optimize_bars_svg(v: dict) -> str:
    """Bar chart: the time of the picture encoder for one picture in four forms, and if the boxes stay right."""
    sys.path.insert(0, str(REPO))
    from shared.flow_figure import COLORS, FONT, INK, MUTED

    red, gray, blue = "#d43d2a", "#9a9a9a", "#3b7dd8"
    rows = [("PyTorch, 32-bit numbers", v["edge.fp32_ms"], gray, "", "the original", "each row compares with it", INK),
            ("PyTorch, 16-bit numbers", v["edge.fp16_ms"], blue, f"{v['edge.fp16_speedup']} times faster", "same boxes",
             f"box overlap with the original: {v['edge.fp16_iou']}", INK),
            ("TensorRT engine, 16-bit", v["edge.engine_ms"], COLORS["data"], f"{v['edge.speedup']} times faster", "same boxes",
             f"box overlap with the original: {v['edge.engine_iou']}", INK),
            ("TensorRT engine, 8-bit", v["edge.int8_ms"], red, "not faster", "wrong boxes",
             f"box overlap with the original: {v['edge.int8_iou']}", red)]
    width, left, bar_max, right, top, pitch, bar = 1240, 392, 330, 880, 62, 80, 46
    height = top + pitch * len(rows) + 4
    scale = bar_max / max(r[1] for r in rows)

    def text(x, y, line, size, color=INK, weight="400", anchor="start"):
        return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
                f'fill="{color}" text-anchor="{anchor}">{escape(line)}</text>')

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
             'role="img" aria-labelledby="opt-title opt-desc">',
             '<title id="opt-title">Time of the picture encoder for one picture</title>',
             '<desc id="opt-desc">Four forms of the same picture encoder: PyTorch with 32-bit numbers, PyTorch with '
             '16-bit numbers, a TensorRT engine with 16-bit numbers and a TensorRT engine with 8-bit numbers. Each bar '
             'is the time for one picture. The last column says if the boxes stay the same.</desc>',
             '<rect width="100%" height="100%" fill="#ffffff"/>',
             text(left - 20, 30, "How the picture encoder runs", 22, MUTED, "700", "end"),
             text(left, 30, "Time for one camera picture", 22, MUTED, "700"),
             text(right, 30, "Are the boxes still right?", 22, MUTED, "700"),
             f'<line x1="20" y1="44" x2="{width - 20}" y2="44" stroke="#d4d4d4" stroke-width="2"/>']
    for k, (name, ms, color, gain, verdict, detail, tone) in enumerate(rows):
        y = top + pitch * k
        mid = y + bar / 2
        wide = ms * scale
        parts.append(text(left - 20, mid + 9, name, 26, INK, "700" if color == COLORS["data"] else "400", "end"))
        parts.append(f'<rect x="{left}" y="{y}" width="{wide:.1f}" height="{bar}" fill="{color}"/>')
        parts.append(text(left + wide + 14, mid + 9, f"{ms} ms", 26, INK, "700"))
        if gain:
            parts.append(text(left + wide + 14 + 13.5 * len(f"{ms} ms") + 30, mid + 8, gain, 22, tone if tone == red else MUTED))
        parts.append(text(right, mid - 2, verdict, 25, tone, "700"))
        parts.append(text(right, mid + 24, detail, 19, MUTED))
    parts.append("</svg>")
    return "".join(parts)


def lora_bars_svg(v: dict) -> str:
    """Bar chart: box overlap, share of right work phases and speed of three vision-language models."""
    sys.path.insert(0, str(REPO))
    from shared.flow_figure import COLORS, FONT, INK, MUTED

    gray, blue, green = "#9a9a9a", "#3b7dd8", COLORS["data"]
    rows = [("Small model, as downloaded", f"Qwen3-VL-2B: {v['quality.student_b']} billion weights", gray,
             float(v["quality.base_iou"]), v["quality.base_iou"], float(v["quality.base_phase_pct"]), f"{v['quality.base_phase_pct']} %",
             f"{v['quality.base_speed']} on 1 GPU"),
            ("Small model + LoRA", f"{v['quality.lora_pct']} % of its weights trained, {v['quality.lora_examples']} examples", green,
             v["quality.student_iou_mid"], v["quality.student_iou"], v["quality.student_phase_mid"], f"{v['quality.student_phase_pct']} %",
             f"{v['quality.student_speed']} on 1 GPU"),
            ("Large model, the teacher", f"Qwen3.5-397B: {v['quality.teacher_b']} billion weights", blue,
             float(v["quality.teacher_iou"]), v["quality.teacher_iou"], float(v["quality.teacher_phase_pct"]), f"{v['quality.teacher_phase_pct']} %",
             f"{v['quality.teacher_speed']} on {v['quality.teacher_gpus']} GPUs")]
    width, label, a0, a_max, b0, b_max, c0, top, pitch, bar = 1240, 405, 427, 200, 765, 190, 1020, 66, 98, 46
    height = top + pitch * len(rows)

    def text(x, y, line, size, color=INK, weight="400", anchor="start"):
        return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
                f'fill="{color}" text-anchor="{anchor}">{escape(line)}</text>')

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
             'role="img" aria-labelledby="lora-title lora-desc">',
             '<title id="lora-title">The small model before and after LoRA, and the large model</title>',
             '<desc id="lora-desc">Three vision-language models on the same test cases: the small model as downloaded, '
             'the small model with LoRA and the large model that made the training labels. The bars show the box '
             'overlap with the reference and the share of right work phases. The last column gives the speed.</desc>',
             '<rect width="100%" height="100%" fill="#ffffff"/>',
             text(label, 30, "Model", 22, MUTED, "700", "end"),
             text(a0, 30, "Box overlap (IoU)", 22, MUTED, "700"),
             text(b0, 30, "Work phase right", 22, MUTED, "700"),
             text(c0, 30, "Answers a second", 22, MUTED, "700"),
             f'<line x1="20" y1="44" x2="{width - 20}" y2="44" stroke="#d4d4d4" stroke-width="2"/>']
    for k, (name, detail, color, iou, iou_text, phase, phase_text, speed) in enumerate(rows):
        y = top + pitch * k
        mid = y + bar / 2
        strong = "700" if color == green else "400"
        parts.append(text(label, mid - 2, name, 26, INK, strong, "end"))
        parts.append(text(label, mid + 24, detail, 19, MUTED, "400", "end"))
        for x0, scale, value, shown in ((a0, a_max, iou, iou_text), (b0, b_max / 100, phase, phase_text)):
            wide = max(value * scale, 3)
            parts.append(f'<rect x="{x0}" y="{y}" width="{wide:.1f}" height="{bar}" fill="{color}"/>')
            parts.append(text(x0 + wide + 12, mid + 9, shown, 25, INK, "700"))
        parts.append(text(c0, mid + 9, speed, 24, INK, strong))
    parts.append("</svg>")
    return "".join(parts)


def architecture_svg(v: dict) -> str:
    sys.path.insert(0, str(REPO))
    from shared.flow_figure import COLORS, FONT, ICONS, INK, MUTED, _gpu_badge

    width, height, row, low, tile = 1680, 752, 236, 588, 110
    camera, api, serve, replica, planner, decision, chunk = 130, 390, 650, 850, 1350, 1570, 910
    gpus = [row - 114 + 76 * k for k in range(4)]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="img" aria-labelledby="arch-title arch-desc">',
        '<title id="arch-title">Serving architecture of the policy API</title>',
        '<desc id="arch-desc">Cameras send their newest frames to the policy API. Ray Serve routes each request to '
        'one of four model copies, one on each GPU. A planner turns the answer into the next target. The action '
        'model runs as its own service.</desc>',
        '<defs><marker id="arch-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" '
        f'markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="{INK}"/></marker></defs>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    def text(x, y, line, size=25, color=INK, weight="400", anchor="middle", style=""):
        extra = f' font-style="{style}"' if style else ""
        return (f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{color}" '
                f'text-anchor="{anchor}"{extra}>{escape(line)}</text>')

    def icon_api(bg):
        del bg
        return ('<g fill="none" stroke="#fff" stroke-width="6" stroke-linecap="round" stroke-linejoin="round">'
                '<path d="M36 18 C24 18 28 44 14 50 C28 56 24 82 36 82"/>'
                '<path d="M64 18 C76 18 72 44 86 50 C72 56 76 82 64 82"/></g>'
                '<g fill="#fff"><circle cx="40" cy="50" r="4.5"/><circle cx="50" cy="50" r="4.5"/>'
                '<circle cx="60" cy="50" r="4.5"/></g>')

    def icon_router(bg):
        del bg
        return ('<g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round">'
                '<path d="M22 50 H44 M44 50 C58 50 56 22 76 22 M44 50 H76 M44 50 C58 50 56 78 76 78"/></g>'
                '<g fill="#fff"><circle cx="18" cy="50" r="9"/><circle cx="80" cy="22" r="8"/>'
                '<circle cx="80" cy="50" r="8"/><circle cx="80" cy="78" r="8"/></g>')

    def icon_actions(bg):
        del bg
        bars = "".join(f'<rect x="{12 + 16 * k}" y="{70 - h}" width="10" height="{h}" rx="2"/>'
                       for k, h in enumerate((22, 34, 48, 40, 30)))
        return f'<g fill="#fff">{bars}</g><path d="M10 80 H92" stroke="#fff" stroke-width="5" stroke-linecap="round"/>'

    icons = {**ICONS, "api": icon_api, "router": icon_router, "socket": icon_socket, "actions": icon_actions}

    def stage(cx, cy, kind, icon, label, sub, size=tile, gpu=False):
        bg = COLORS[kind]
        x, y = cx - size / 2, cy - size / 2
        out = [f'<rect x="{x}" y="{y}" width="{size}" height="{size}" fill="{bg}"/>',
               f'<g transform="translate({x + size * 0.14:.1f} {y + size * 0.14:.1f}) scale({size * 0.72 / 100:.4f})">'
               f'{icons[icon](bg)}</g>']
        if gpu:
            out.append(_gpu_badge(x + size - 26, y + size - 26, 40 if size >= 100 else 30))
        if label:
            out.append(text(cx, cy + size / 2 + 38, label, 27))
            out += [text(cx, cy + size / 2 + 68 + 26 * k, line, 20, MUTED) for k, line in enumerate(sub)]
        return "".join(out)

    def arrow(x0, y0, x1, y1):
        return (f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="{INK}" stroke-width="3" '
                'marker-end="url(#arch-head)"/>')

    # Lane 1: the policy. The return arrow and the node box come first, under the tiles.
    ret = (f"M{decision} {row - 50 - 8} V42 Q{decision} 30 {decision - 12} 30 H{camera + 12} "
           f"Q{camera} 30 {camera} 42 V{row - tile / 2 - 6}")
    parts.append(f'<path d="{ret}" fill="none" stroke="{INK}" stroke-width="3" stroke-dasharray="10 7" '
                 'marker-end="url(#arch-head)"/>')
    note = "the newest answer wins: a late answer never replaces a newer answer"
    parts.append(f'<rect x="{500 - len(note) * 5.7:.0f}" y="12" width="{len(note) * 11.4:.0f}" height="36" fill="#ffffff"/>')
    parts.append(text(500, 37, note, 19, INK, style="italic"))
    parts.append(f'<rect x="790" y="66" width="424" height="376" rx="16" fill="none" stroke="{INK}" stroke-width="2.5" '
                 'stroke-dasharray="9 7"/>')
    parts.append(text(1002, 427, "1 server, 4 GPUs, 4 model copies", 20, INK, "700"))

    parts.append(arrow(camera + tile / 2, row, api - tile / 2 - 4, row))
    parts.append(arrow(api + tile / 2, row, serve - tile / 2 - 4, row))
    for y in gpus:
        parts.append(f'<path d="M{serve + tile / 2} {row} C{serve + 125} {row} {replica - 115} {y} {replica - 38} {y}" '
                     f'fill="none" stroke="{INK}" stroke-width="3" marker-end="url(#arch-head)"/>')
        parts.append(f'<path d="M1188 {y} C1250 {y} 1238 {row} {planner - tile / 2 - 16} {row}" fill="none" '
                     f'stroke="{INK}" stroke-width="3"/>')
    parts.append(arrow(planner - tile / 2 - 18, row, planner - tile / 2 - 4, row))
    parts.append(arrow(planner + tile / 2, row, decision - 50 - 4, row))

    parts.append(stage(camera, row, "input", "stereo", "Cameras",
                       (f"{v['serving.rate']:g} requests a second,", "the 2 newest frames")))
    parts.append(stage(api, row, "step", "api", "Policy API", ("one web address", "for all cameras")))
    parts.append(stage(serve, row, "step", "router", "Ray Serve", ("router: picks a GPU,", "restarts a dead copy")))
    for k, y in enumerate(gpus):
        parts.append(stage(replica, y, "step", "network", "", (), size=64, gpu=True))
        parts.append(text(replica + 50, y - 3, f"GPU {k}: one model copy", 21, INK, "700", "start"))
        parts.append(text(replica + 50, y + 21, "vLLM runs Qwen3-VL-2B, batched", 18, MUTED, anchor="start"))
    parts.append(stage(planner, row, "step", "cube_check", "Planner", ("checks the answer,", "picks the target")))
    parts.append(stage(decision, row, "data", "database", "Answer", ("work phase, 4 boxes,", "next target"), size=100))

    # Lane 2: the action model behind its own API.
    parts.append(f'<line x1="40" y1="472" x2="{width - 40}" y2="472" stroke="#d0d0d0" stroke-width="2"/>')
    parts.append(text(40, 508, "The action model runs as its own service, on its own GPU", 22, INK, "700", "start"))
    parts.append(arrow(camera + tile / 2, low, api - tile / 2 - 4, low))
    parts.append(arrow(api + tile / 2, low, serve - tile / 2 - 4, low))
    parts.append(arrow(serve + tile / 2, low, chunk - 50 - 4, low))
    parts.append(stage(camera, low, "input", "stereo", "Observation", ("3 camera pictures,", "robot pose, task text")))
    parts.append(stage(api, low, "step", "socket", "Action API", ("pictures in, moves out",)))
    parts.append(stage(serve, low, "step", "network", "FLUX 3 Action", ("world action model,", "7 billion weights"),
                       gpu=True))
    parts.append(stage(chunk, low, "data", "actions", "Motion plan",
                       (f"{v['flux.actions']} moves for", f"the next {v['flux.horizon_s']} s"), size=100))

    parts.append(text(1100, 556, "On the GPU cluster", 22, INK, "700", "start"))
    for k, line in enumerate((f"One cluster job (Slurm) reserves one server with {v['run.gpus']} GPUs.",
                              "The job starts its own Ray cluster.",
                              "Ray Serve and vLLM report their load (Prometheus).",
                              "A camera client loads no model.")):
        parts.append(text(1100, 590 + 31 * k, line, 20, MUTED, anchor="start"))
    parts.append("</svg>")
    return "".join(parts)


def flow_chart(slug: str, title: str, desc: str, rows: list[dict], *, width: int = 1240, tile: int = 150,
               label: int = 30, sub: int = 21, gutter: int = 64, link: str = "", feedback: tuple | None = None,
               strong_last: bool = False) -> str:
    """A flow chart of large tiles in the style of shared/flow_figure.py, in one row or in two rows.

    rows: [{"title": text or "", "stages": [(kind, icon, name, (sub line, ...), gpu), ...]}, ...].
    link: text on the line from the last tile of row 1 to the first tile of row 2.
    feedback: (from index, to index, text): a dashed return arrow under the last row.
    strong_last: the last sub line of each tile is a name, in bold.
    """
    sys.path.insert(0, str(REPO))
    from shared.flow_figure import COLORS, FONT, INK, MUTED, _gpu_badge
    from shared.flow_figure import ICONS as BASE_ICONS
    ICONS = {**BASE_ICONS, "socket": icon_socket, "robot": icon_robot}

    count = max(len(r["stages"]) for r in rows)
    margin = gutter + tile / 2
    pitch = (width - 2 * margin) / (count - 1)
    xs = [margin + k * pitch for k in range(count)]
    lines = max(len(st[3]) for r in rows for st in r["stages"])
    below = label * 1.2 + lines * sub * 1.38 + 14          # the name and the sub lines under a tile
    head = 44                                               # room for the title of a row
    gap = 58 if len(rows) > 1 else 0                        # room for the line between two rows
    tops, y = [], 6
    for r in rows:
        y += head if r.get("title") else 10
        tops.append(y)
        y += tile + below + gap
    height = y - gap + (66 if feedback else 8)

    def text(x, yy, line, size, color=INK, weight="400", anchor="middle", style=""):
        extra = f' font-style="{style}"' if style else ""
        return (f'<text x="{x:.1f}" y="{yy:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
                f'fill="{color}" text-anchor="{anchor}"{extra}>{escape(line)}</text>')

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height:.0f}" width="{width}" '
        f'height="{height:.0f}" role="img" aria-labelledby="{slug}-title {slug}-desc">',
        f'<title id="{slug}-title">{escape(title)}</title><desc id="{slug}-desc">{escape(desc)}</desc>',
        f'<defs><marker id="{slug}-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="13" markerHeight="13" '
        f'markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="{INK}"/></marker></defs>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    head_ref = f'marker-end="url(#{slug}-head)"'
    for r, top in zip(rows, tops):
        mid = top + tile / 2
        if r.get("title"):
            parts.append(text(xs[0] - tile / 2, top - 16, r["title"], round(label * 0.8), INK, "700", "start"))
        for k in range(len(r["stages"]) - 1):
            parts.append(f'<line x1="{xs[k] + tile / 2}" y1="{mid}" x2="{xs[k + 1] - tile / 2 - 5}" y2="{mid}" '
                         f'stroke="{INK}" stroke-width="4" {head_ref}/>')
        for k, (kind, icon, name, subs, gpu) in enumerate(r["stages"]):
            x0, color = xs[k] - tile / 2, COLORS[kind]
            pad = tile * 0.15
            parts.append(f'<rect x="{x0}" y="{top}" width="{tile}" height="{tile}" fill="{color}"/>')
            parts.append(f'<g transform="translate({x0 + pad:.1f} {top + pad:.1f}) scale({(tile - 2 * pad) / 100:.4f})">'
                         f'{ICONS[icon](color)}</g>')
            if gpu:
                parts.append(_gpu_badge(x0 + tile - 30, top + tile - 46, 56))
            parts.append(text(xs[k], top + tile + label * 1.2, name, label, INK, "700"))
            for j, line in enumerate(subs):
                name_line = strong_last and j == len(subs) - 1
                parts.append(text(xs[k], top + tile + label * 1.2 + (j + 1) * sub * 1.38 + (6 if name_line else 0), line,
                                  sub, INK if name_line else MUTED, "700" if name_line else "400"))

    if len(rows) > 1:     # from the last tile of row 1 around to the first tile of row 2
        m0, m1 = tops[0] + tile / 2, tops[1] + tile / 2
        last = xs[len(rows[0]["stages"]) - 1] + tile / 2
        yg = tops[0] + tile + below + gap / 2 - 6
        path = f"M{last} {m0} H{width - 22} V{yg} H22 V{m1} H{xs[0] - tile / 2 - 5}"
        parts.append(f'<path d="{path}" fill="none" stroke="{INK}" stroke-width="4" stroke-linejoin="round" {head_ref}/>')
        if link:
            wide = len(link) * sub * 0.62 + 30
            parts.append(f'<rect x="{width / 2 - wide / 2:.1f}" y="{yg - sub}" width="{wide:.1f}" height="{2 * sub}" fill="#ffffff"/>')
            parts.append(text(width / 2, yg + sub * 0.36, link, sub, INK, style="italic"))

    if feedback:          # a dashed return arrow under the last row
        a, b, note = feedback
        top = tops[-1]
        y0, y1 = top + tile + below - 6, top + tile + below + 34
        sign = -1 if xs[b] < xs[a] else 1
        path = (f"M{xs[a]} {y0} V{y1 - 10} Q{xs[a]} {y1} {xs[a] + sign * 10} {y1} H{xs[b] - sign * 10} "
                f"Q{xs[b]} {y1} {xs[b]} {y1 - 10} V{y0}")
        parts.append(f'<path d="{path}" fill="none" stroke="{INK}" stroke-width="3.5" stroke-dasharray="11 8" {head_ref}/>')
        wide = len(note) * sub * 0.62 + 30
        cx = (xs[a] + xs[b]) / 2
        parts.append(f'<rect x="{cx - wide / 2:.1f}" y="{y1 - sub}" width="{wide:.1f}" height="{2 * sub}" fill="#ffffff"/>')
        parts.append(text(cx, y1 + sub * 0.36, note, sub, INK, style="italic"))
    parts.append("</svg>")
    return "".join(parts)


def flow_figures(v: dict) -> dict:
    """Six flow charts: the purpose, the system, the fine-tuning, the action model, the optimization, the next stage."""
    purpose = flow_chart(
        "purpose", "From the camera picture to the action that guides the robot",
        "Object detection sees the site. A vision-language-action model decides the next step. A world action model "
        "plans the motion. A robot follows these actions and drives the machine. The robot is not a part of this work.",
        [{"title": "From the camera picture to the action that guides the robot",
          "stages": [("input", "stereo", "See", ("Where are the machine, the", "pile, the unloading place?", "object detection"), False),
                     ("step", "cube_check", "Decide", ("What does the machine do", "now? Where to go next?", "vision-language-action model"), False),
                     ("step", "chart", "Act", ("How must the robot move", "to get there?", "world action model"), False),
                     ("data", "robot", "Robot", ("It follows these actions", "and drives the machine", "not in this work"), False)]}],
        tile=140, label=32, sub=20, gutter=96, strong_last=True)
    optimize = flow_chart(
        "optimize", "How the PyTorch model gets fast",
        "Measure the time of each part of the detector. Convert the picture encoder from PyTorch to an ONNX file "
        "and to a TensorRT engine. Check that the boxes stay the same. Keep only a change that passes the check.",
        [{"title": "",
          "stages": [("input", "chart", "1. Measure", ("the time of each", "part of the detector,", "on one GPU"), True),
                     ("step", "network", "2. Convert", ("PyTorch model to an", "ONNX file, then to a", "TensorRT engine"), True),
                     ("step", "cube_check", "3. Check", ("the same boxes as", "the PyTorch model?", f"{v['edge.pairs']} test cases"), True),
                     ("data", "track", "4. Keep", ("what is faster and", "still right: 16-bit", "numbers, not 8-bit"), False)]}],
        tile=128, label=28, sub=20, gutter=110, feedback=(3, 1, "8-bit failed the check: 16-bit stays"))
    pipeline = flow_chart(
        "pipeline", "From site video to an action",
        "A large model labels frames of the site video. Small models learn from these labels. Ray Serve and vLLM "
        "serve a small model on each GPU. Each answer gives the work phase, four boxes and the next target. An "
        "action model turns a target into a motion plan.",
        [{"title": "One time, before the service starts: teach the small models",
          "stages": [("input", "stereo", "Site video", ("one camera,", f"{v['data.frames']} frames, no labels"), False),
                     ("step", "exercise", "Label", ("a large, slow model", "marks the objects"), True),
                     ("step", "network", "Fine-tune", ("small, fast models learn", "from these labels (LoRA)"), True)]},
         {"title": "Live, for each camera: an answer within half a second",
          "stages": [("step", "track", "Serve", ("one model copy", f"on each of {v['run.gpus']} GPUs"), True),
                     ("step", "cube_check", "Decide", ("work phase, 4 boxes,", "where to go next"), False),
                     ("data", "chart", "Act", ("an action model plans", f"{v['flux.horizon_s']} s of motion"), True)]}],
        tile=150, label=34, sub=23, gutter=150, link="a fine-tuned model goes into the service")
    finetune = flow_chart(
        "finetune", "The fine-tuning recipe",
        "Split the frames by time and camera shot. A large model labels the training frames. LoRA trains a small "
        "add-on. The epoch with the lowest error on the check frames stays. The test uses frames that the "
        "training did not see.",
        [{"title": "",
          "stages": [("input", "track", "1. Split", (f"{v['data.train']} train, {v['data.val']} check,", f"{v['data.test']} test frames, from", "other parts of the video"), False),
                     ("step", "exercise", "2. Label", ("a large model marks", "the four objects in", "the training frames"), True),
                     ("step", "network", "3. Train", ("a small add-on learns", f"(LoRA): {v['lora.trainable_m']} M of", f"{v['lora.total_m']} M weights"), True),
                     ("step", "chart", "4. Select", (f"keep epoch {v['lora.best_epoch']} of {v['lora.epochs']}:", "lowest error on", "the check frames"), False),
                     ("data", "cube_check", "5. Test", ("on frames that the", "training never saw: box", f"overlap {v['eval.zero.iou']} to {v['eval.lora.iou']}"), False)]}],
        tile=128, label=28, sub=19, gutter=58, feedback=(4, 1, "next: more frames, and labels that a person checks"))
    action = flow_chart(
        "action", "The action model behind its own API",
        "The caller sends three camera pictures, the robot pose and a task text to the action API. FLUX 3 Action "
        "returns a motion plan. The robot does a part of the plan, then it looks again.",
        [{"title": "",
          "stages": [("input", "stereo", "Observation", ("3 camera pictures,", "the robot pose,", "the task as text"), False),
                     ("step", "socket", "Action API", ("its own service:", "the caller sends pictures", "and loads no model"), False),
                     ("step", "network", "FLUX 3 Action", ("world action model", "of Black Forest Labs,", "7 billion weights"), True),
                     ("data", "chart", "Motion plan", (f"{v['flux.actions']} moves for", f"the next {v['flux.horizon_s']} s", "(an action chunk)"), False)]}],
        tile=128, label=28, sub=20, gutter=110, feedback=(3, 0, "the robot does a part of the plan, then it looks again"))
    nextstage = flow_chart(
        "nextstage", "Next stage: a simulation closes the loop",
        "Simulate a loader, a pile and a truck. A scripted driver shows the load cycle. LoRA teaches FLUX 3 Action "
        "the controls of a loader. The service and the action model drive the simulated loader. The measure is how "
        "often the load reaches the truck. Failed runs decide which demonstrations to collect next.",
        [{"title": "",
          "stages": [("input", "cube_check", "1. Simulate", ("a loader, a pile and", "a truck in a physics", "simulation"), False),
                     ("step", "exercise", "2. Collect", ("a scripted driver", "shows the load cycle:", "pictures and actions"), False),
                     ("step", "network", "3. Fine-tune", ("LoRA teaches FLUX 3", "Action the controls", "of a loader"), True),
                     ("step", "socket", "4. Deploy", ("my service and the", "action model drive", "the simulated loader"), True),
                     ("data", "chart", "5. Measure", ("how often the load", "reaches the truck,", "with the real delay"), False)]}],
        tile=128, label=28, sub=19, gutter=58, feedback=(4, 1, "failed runs decide which demonstrations to collect next"))
    return {"purpose": purpose, "pipeline": pipeline, "finetune": finetune, "action": action, "optimize": optimize,
            "nextstage": nextstage}


def video_stills(video: pathlib.Path, assets: pathlib.Path, second: float) -> list[str]:
    """One frame of the site video for the title slide and one for the poster of the video slide (ffmpeg)."""
    tool = shutil.which("ffmpeg")
    if not tool:
        raise SystemExit("ffmpeg not found: --video-file needs it (for example the pixi environment `media`)")
    made = []
    for name, at in (("title_frame.jpg", second), ("video_poster.jpg", 1.0)):
        subprocess.run([tool, "-v", "error", "-y", "-ss", f"{at}", "-i", str(video), "-frames:v", "1", "-q:v", "2",
                        str(assets / name)], check=True)
        made.append(name)
    return made


BOX_COLORS = {"pile": "#e4572e", "dump": "#3b7dd8", "bucket": "#f2b200", "machine": "#5ba829"}     # as in the notebook


def bulldozer_svg(run_dir: pathlib.Path, frames_dir: pathlib.Path, count: int = 2) -> tuple[str, list[dict]]:
    """Stored answers of the served student on test frames of the bulldozer video, drawn on the frames.

    Returns the SVG text and the answers that the picture shows."""
    sys.path.insert(0, str(REPO))
    from integrations.policy_api import schema
    from shared.flow_figure import FONT, INK

    image_of = {}
    for line in (frames_dir / "frames.jsonl").read_text().splitlines():
        row = json.loads(line)
        image_of[row["id"]] = frames_dir / row["image"]
    rows = [json.loads(line) for line in (run_dir / "pred_student_lora0.jsonl").read_text().splitlines() if line.strip()]
    rows = sorted((r for r in rows if r.get("answer") and all(r["answer"].get(n) for n in ("pile", "bucket", "machine"))),
                  key=lambda r: r["id"])
    picks = [rows[int((k + 0.5) * len(rows) / count)] for k in range(count)]
    w, h, gap, top = 640, 360, 14, 26
    width, height = count * w + (count - 1) * gap, top + h
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
             f'viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
             '<rect width="100%" height="100%" fill="#ffffff"/>']
    for k, row in enumerate(picks):
        x0, answer = k * (w + gap), row["answer"]
        target = schema.plan(answer, "bulldozer")
        data = base64.b64encode(image_of[row["id"]].read_bytes()).decode()
        seen = "" if target["point"] else " (not in view)"
        parts.append(f'<text x="{x0 + w / 2}" y="17" font-family="{FONT}" font-size="14" fill="{INK}" text-anchor="middle">'
                     f'{escape(row["id"])}: phase {escape(answer["phase"])}, next target {escape(target["object"])}{seen}</text>')
        parts.append(f'<image x="{x0}" y="{top}" width="{w}" height="{h}" preserveAspectRatio="none" '
                     f'xlink:href="data:image/jpeg;base64,{data}"/>')
        for name, color in BOX_COLORS.items():
            box = schema.normalize_box(answer.get(name))
            if box is None:
                continue
            x1, y1, x2, y2 = (x0 + box[0] * w / 1000, top + box[1] * h / 1000, x0 + box[2] * w / 1000, top + box[3] * h / 1000)
            parts.append(f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{x2 - x1:.1f}" height="{y2 - y1:.1f}" fill="none" '
                         f'stroke="{color}" stroke-width="2.5"/>')
            parts.append(f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{len(name) * 6.8 + 8:.1f}" height="16" fill="{color}"/>')
            parts.append(f'<text x="{x1 + 4:.1f}" y="{y1 + 12:.1f}" font-family="{FONT}" font-size="11" fill="#ffffff">'
                         f'{name}</text>')
        if target["point"]:
            u, v = x0 + target["point"][0] * w / 1000, top + target["point"][1] * h / 1000
            parts.append(f'<path d="M{u - 7:.1f} {v - 7:.1f} L{u + 7:.1f} {v + 7:.1f} M{u - 7:.1f} {v + 7:.1f} '
                         f'L{u + 7:.1f} {v - 7:.1f}" stroke="#ffffff" stroke-width="3.5" stroke-linecap="round"/>')
    parts.append("</svg>")
    return "".join(parts), [row["answer"] for row in picks]


def deck_files(variant: str) -> tuple[str, str]:
    """Template and output file of a deck variant: deck.md.in for the default, deck_NAME.md.in for NAME."""
    if not variant:
        return "deck.md.in", "presentation.md"
    if not re.fullmatch(r"[a-z0-9_]+", variant):
        raise SystemExit(f"--deck {variant!r}: use lower-case letters, digits and _")
    return f"deck_{variant}.md.in", f"presentation_{variant}.md"

def fill(template: str, values: dict) -> str:
    missing = sorted({key for key in re.findall(r"\{\{([a-z0-9_.]+)\}\}", template) if key not in values})
    if missing:
        raise SystemExit("the deck template asks for values that the build does not have: " + ", ".join(missing))
    return re.sub(r"\{\{([a-z0-9_.]+)\}\}", lambda m: str(values[m.group(1)]), template)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--notebook", type=pathlib.Path, default=PROJECT / "demo.ipynb", help="executed notebook")
    ap.add_argument("--run-dir", type=pathlib.Path, help="run folder of the notebook job (live/, gpu.csv, frames.pkl)")
    ap.add_argument("--out", type=pathlib.Path, default=HERE, help="folder for presentation.md and assets/")
    ap.add_argument("--image-notebook", type=pathlib.Path, help="executed copy of the notebook that gives the images")
    ap.add_argument("--bulldozer-run", type=pathlib.Path, help="run folder with pred_student_lora0.jsonl of the bulldozer video")
    ap.add_argument("--bulldozer-frames", type=pathlib.Path, help="frame folder of the bulldozer video (frames.jsonl)")
    ap.add_argument("--employer", default="Current research role", help="name of the current employer on the last slide")
    ap.add_argument("--profile-title", default="About the author", help="title of the last slide")
    ap.add_argument("--video-file", type=pathlib.Path, help="local copy of the loader video: gives the title frame and the poster")
    ap.add_argument("--title-second", type=float, default=67.4, help="time of the title frame in the video, in seconds")
    ap.add_argument("--deck", default="", help="variant NAME: fill deck_NAME.md.in into presentation_NAME.md")
    ap.add_argument("--from-metrics", action="store_true",
                    help="fill the deck from assets/metrics.json of --out, without building the assets again")
    args = ap.parse_args()
    template, target = deck_files(args.deck)

    if args.from_metrics:
        values = json.loads((args.out / "assets" / "metrics.json").read_text())["values"]
        (args.out / target).write_text(fill((HERE / template).read_text(encoding="utf-8"), values), encoding="utf-8")
        print(f"{len(values)} values from metrics.json, {args.out / target}")
        return

    assets = args.out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    nb = Notebook(args.notebook)
    pictures = Notebook(args.image_notebook) if args.image_notebook else nb

    made = []
    for key, names in IMAGES.items():
        plots, frames = nb.images(key), pictures.images(key)
        for source, found in ((nb, plots), (pictures, frames)):
            if len(found) != len(names):
                raise SystemExit(f"{source.path}: cell {key!r} has {len(found)} images, expected {len(names)}")
        for k, name in enumerate(names):
            suffix, data = (frames if name in WITH_FRAMES else plots)[k]
            (assets / f"{name}.{suffix}").write_bytes(data)
            made.append(f"{name}.{suffix}")
    for name in FIGURES:
        shutil.copyfile(PROJECT / "figures" / name, assets / name)
        made.append(name)

    values = {**notebook_metrics(nb), **result_metrics(PROJECT), **loop_metrics(REPO)}
    metrics_file = assets / "metrics.json"
    if args.run_dir:
        values.update(telemetry_metrics(args.run_dir))
        values["telemetry.job"] = values["run.slurm_job"]
    elif metrics_file.exists():
        old = json.loads(metrics_file.read_text())["values"]
        if old.get("telemetry.job") == values["run.slurm_job"]:
            keep = ("telemetry.", "derived.engine_share_pct", "derived.raw_pair_mb", "derived.payload_ratio")
            values.update({k: v for k, v in old.items() if k.startswith(keep)})
    if "telemetry.job" not in values:
        raise SystemExit(f"no telemetry of job {values['run.slurm_job']}: give --run-dir")
    if (values["telemetry.p95_ms"], int(values["live.answered"])) != (values["live.p95_ms"], values["telemetry.ok"]):
        raise SystemExit("the run folder and the notebook disagree on the live run")

    over = values["live.p95_ms"] - values["serving.deadline_ms"]
    values["live.verdict"] = f"{over} ms over the time limit" if over > 0 else f"{-over} ms inside the time limit"
    values["profile.employer"] = args.employer
    values["profile.title"] = args.profile_title
    values["serving.rate_text"] = f"{values['serving.rate']:g}"
    for name in ("encoder", "four_greedy", "four_beams"):      # whole milliseconds read better on a slide
        values[f"lat.{name}_text"] = f"{values[f'lat.{name}_ms']:.0f}"
    values["derived.flux_rtf_pct"] = round(100 * float(values["flux.rtf"]), 1)

    svg = assets / "architecture.svg"
    svg.write_text(architecture_svg(values), encoding="utf-8")
    made.append(svg.name)
    tool = shutil.which("rsvg-convert")
    if tool:
        subprocess.run([tool, "-z", "2", "-o", str(svg.with_suffix(".png")), str(svg)], check=True)
        made.append("architecture.png")

    for name, text in {**flow_figures(values), "optimize_bars": optimize_bars_svg(values),
                       "lora_bars": lora_bars_svg(values)}.items():
        svg = assets / f"{name}.svg"
        svg.write_text(text, encoding="utf-8")
        made.append(svg.name)
        if tool:
            subprocess.run([tool, "-z", "2", "-o", str(svg.with_suffix(".png")), str(svg)], check=True)
            made.append(f"{name}.png")

    # The site video plays from its public address. A local copy gives the two still frames.
    sys.path.insert(0, str(REPO))
    from integrations.policy_api import pins
    values["video.url"] = pins.VIDEOS["loader"]["url"]
    values["video.title_frame"] = values["video.poster"] = ""
    if args.video_file:
        made += video_stills(args.video_file, assets, args.title_second)
        values["video.title_frame"], values["video.poster"] = "assets/title_frame.jpg", "assets/video_poster.jpg"

    # The slide after the served answers: the bulldozer answers when their frames are at hand.
    values["visual.bottom_image"] = "assets/mask_top_view.jpeg"
    values["visual.machines"] = "Excavator and wheel loader (top), pile mask and ground view (bottom)."
    values["visual.third_title"] = "Pile mask and view from above"
    values["visual.third_caption"] = "The pile mask of the detector and the ground seen from above."
    if args.bulldozer_run and args.bulldozer_frames:
        if not tool:
            raise SystemExit("rsvg-convert not found: the bulldozer picture needs it")
        svg = assets / "bulldozer_policy_answers.svg"
        picture, shown = bulldozer_svg(args.bulldozer_run, args.bulldozer_frames)
        svg.write_text(picture, encoding="utf-8")
        subprocess.run([tool, "-z", "1.5", "-o", str(svg.with_suffix(".png")), str(svg)], check=True)
        svg.unlink()
        made.append("bulldozer_policy_answers.png")
        values["visual.bottom_image"] = "assets/bulldozer_policy_answers.png"
        values["visual.machines"] = "Excavator and wheel loader (top), bulldozer (bottom)."
        values["visual.third_title"] = "A third machine, the bulldozer: same LoRA recipe, new frames"
        # The first line describes the answers in the picture, so it comes from these answers.
        phases = sorted({answer["phase"] for answer in shown})
        first = "The title of each picture is the answer of the model: the work phase and the next target."
        if phases == ["push"]:
            first = "The model says: the bulldozer pushes the pile (phase push)."
            if not any(answer.get("dump") for answer in shown):
                first += " It sees no unloading place here."
        values["visual.third_caption"] = (
            f"{first}\nIts boxes overlap the boxes of the large model by {values['bulldozer.student_iou']} "
            "(IoU: 1.0 is a perfect match).")

    metrics_file.write_text(json.dumps({"sources": SOURCES, "values": dict(sorted(values.items()))}, indent=1) + "\n")
    deck = fill((HERE / template).read_text(encoding="utf-8"), values)
    (args.out / target).write_text(deck, encoding="utf-8")
    print(f"{len(made)} assets, {len(values)} values, {args.out / target}")


if __name__ == "__main__":
    main()
