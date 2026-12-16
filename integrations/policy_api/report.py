# SPDX-License-Identifier: Apache-2.0
"""Results files and figures of the project: geometry (no GPU), quality and serving (from the job results).

    python -m integrations.policy_api.report geometry      # results/geometry.json, figures/geometry.png
    python -m integrations.policy_api.report figures       # every figure whose results file exists
    python -m integrations.policy_api.report system        # figures/system.{svg,png}, tile figure

The figures are plots of numbers only; no figure shows a video frame.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import subprocess

import numpy as np

from integrations.policy_api import geometry as geo
from integrations.policy_api import pins

W, H = pins.TEACHER_SIZE
ROWS = [320, 340, 360, 400, 450, 500, 550, 600, 650, 700]


def _column(cam: geo.Camera, rows) -> list[dict]:
    out = []
    for v in rows:
        _, y = geo.pixel_to_ground(cam, W / 2, v)
        if not np.isfinite(y):
            out.append({"row": v, "forward_m": None})
            continue
        j = geo.ground_jacobian(cam, W / 2, v)
        out.append({"row": v, "forward_m": float(y),
                    "dY_pitch_plus_1deg_m": float(j["dY_dpitch"]) * math.radians(1.0),
                    "dY_height_plus_10cm_m": float(j["dY_dh"]) * 0.10,
                    "dY_focal_plus_5pct_m": float(j["dY_df"]) * 0.05 * cam.f})
    return out


def geometry_results() -> dict:
    """The assumed camera of the prototype, a camera that sees the horizon, the sensitivity of the ground point
    to height, pitch and focal length, and the sign error of the prototype."""
    proto = geo.Camera.assumed(W, H)
    low = geo.Camera.assumed(W, H, pitch_deg=5.0)
    out = {"image": [W, H],
           "max_pitch_deg_for_horizon_in_image": math.degrees(math.atan(proto.cy / proto.f)),
           "cameras": {}}
    for name, cam, deg in (("prototype_30deg", proto, 30.0), ("horizon_in_view_5deg", low, 5.0)):
        out["cameras"][name] = {"f_px": cam.f, "height_m": cam.height, "pitch_deg": deg, "hfov_deg": 90.0,
                                "horizon_row": geo.horizon_row(cam), "center_column": _column(cam, ROWS)}
    u, v = 960.0, 600.0
    x, y = geo.pixel_to_ground(proto, u, v)
    xp, yp = geo.prototype_pixel_to_world(u, v, proto.f, proto.cx, proto.cy, proto.height, proto.pitch)
    out["sign_error"] = {"pixel": [u, v], "corrected_m": [float(x), float(y)], "prototype_m": [xp, yp]}
    out["grid"] = geo.sensitivity_grid(W, H, ROWS, pitches_deg=(5, 10, 20, 30, 40))
    return out


def plot_geometry(res: dict, path: pathlib.Path) -> None:
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    base = {"height": 2.0, "pitch_deg": 30, "hfov_deg": 90}
    for ax, (key, label, unit) in zip(axs, [("pitch_deg", "pitch", "deg"), ("height", "camera height", "m"),
                                            ("hfov_deg", "horizontal field of view", "deg")]):
        for g in res["grid"]:
            if any(g[k] != v for k, v in base.items() if k != key):
                continue
            ys = [np.nan if v is None else v for v in g["forward_m"]]
            ax.plot(ROWS, ys, marker="o", label=f"{g[key]} {unit}")
        ax.set_title(f"vary the {label}")
        ax.set_xlabel("image row v (px, 1280 x 720)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axs[0].set_ylabel("forward distance Y (m)")
    axs[0].set_yscale("log")
    fig.suptitle("Ground distance of the center column under the assumed flat-ground camera", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_quality(q: dict, path: pathlib.Path) -> None:
    import matplotlib.pyplot as plt

    names = [n for n in q["models"] if "vs_reference" in q["models"][n]]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, (metric, title) in zip(axs, [("phase", "phase accuracy"), ("iou", "mean box IoU")]):
        vals, lo, hi, labels = [], [], [], []
        for n in names:
            r = q["models"][n]["vs_reference"]
            if metric == "phase":
                p = r.get("phase")
                if not p or p["rate"] is None:
                    continue
                v, (a, b) = p["rate"], p["ci95"]
            else:
                m = r["mean_iou_all_objects"]
                if m["mean"] is None:
                    continue
                v, (a, b) = m["mean"], m["ci95"]
            vals.append(v)
            lo.append(v - a)
            hi.append(b - v)
            labels.append(n)
        y = np.arange(len(vals))
        ax.barh(y, vals, xerr=[lo, hi], color="#f2b200", ecolor="#1b1b1b", capsize=3)
        ax.set_yticks(y, labels, fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_title(f"{title} against the reference (95 % interval)")
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_serving(s: dict, figdir: pathlib.Path) -> list[pathlib.Path]:
    import matplotlib.pyplot as plt

    made = []
    if "scale" in s:
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
        for reps, d in sorted(s["scale"].items(), key=lambda kv: int(kv[0])):
            n = [lv["streams"] for lv in d["levels"]]
            p95 = [lv["summary"]["latency_ms"].get("p95_ms", np.nan) for lv in d["levels"]]
            aps = [lv["summary"]["answers_per_s"] for lv in d["levels"]]
            axs[0].plot(n, p95, marker="o", label=f"{reps} replica(s)")
            axs[1].plot(n, aps, marker="o", label=f"{reps} replica(s)")
        dl = s["settings"]["deadline_s"] * 1e3
        axs[0].axhline(dl, color="#db6a2a", ls="--", lw=1, label=f"deadline {dl:.0f} ms")
        axs[0].set_yscale("log")
        axs[0].set_ylabel("p95 latency, capture to answer (ms)")
        axs[1].set_ylabel("answers per second")
        for ax in axs:
            ax.set_xlabel(f"camera streams ({s['settings']['rate']:g} clips/s each)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        p = figdir / "serving_scale.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p)
    if "kill" in s:
        k = s["kill"]
        tl = k["timeline"]
        t = np.arange(len(tl["ok"])) * tl["bin_s"]
        fig, ax = plt.subplots(figsize=(12, 3.4))
        ax.bar(t, tl["ok"], width=tl["bin_s"], color="#5ba829", label="answers")
        ax.bar(t, tl["failed"], width=tl["bin_s"], bottom=tl["ok"], color="#db6a2a", label="failed requests")
        ax.axvline(k["kill_at_s"], color="#1b1b1b", ls="--", lw=1, label="SIGKILL to one replica")
        if k.get("replica_back_s") is not None:
            ax.axvline(k["kill_at_s"] + k["replica_back_s"], color="#5b5b5b", ls=":", lw=1.5,
                       label="replacement replica running")
        ax.set_xlabel("time since the first clip (s)")
        ax.set_ylabel("requests per second")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = figdir / "serving_kill.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p)
    if "netem" in s:
        rows = s["netem"]["rows"]
        rtt = [r["rtt_ms"] for r in rows]
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for key, label in (("age_remote_only", "remote only"), ("age_with_fallback", "remote + local fallback")):
            ax.plot(rtt, [r[key]["age_ms"].get("p95_ms", np.nan) for r in rows], marker="o", label=f"{label}, p95")
            ax.plot(rtt, [r[key]["age_ms"].get("p50_ms", np.nan) for r in rows], marker=".", ls=":",
                    label=f"{label}, p50")
        ax.set_xlabel("emulated round-trip time to the remote replicas (ms)")
        ax.set_ylabel("age of the decision in use (ms)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = figdir / "serving_netem.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p)
    if "overload" in s:
        fig, ax = plt.subplots(figsize=(12, 3.4))
        for pol, color in (("queue", "#db6a2a"), ("fresh", "#5ba829")):
            if pol not in s["overload"]:
                continue
            tl = s["overload"][pol]["timeline"]
            t = np.arange(len(tl["max_latency_ms"])) * tl["bin_s"]
            ax.plot(t, np.array(tl["max_latency_ms"]) / 1e3, color=color, label=f"{pol}: largest latency in the second")
        ax.set_xlabel("time since the first clip (s)")
        ax.set_ylabel("latency (s)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = figdir / "serving_overload.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p)
    return made


def system_figure(out: pathlib.Path) -> list[pathlib.Path]:
    import sys

    sys.path.insert(0, str(pins.HERE.parents[1]))
    from tools.flow_figure import Figure, Stage, render

    fig = Figure(
        slug="policy-api-system",
        title="A local robot-model API for construction machines",
        desc=("Two public site videos replay at camera pace. A large teacher model labels clips; a small student "
              "learns the labels with LoRA. Ray Serve puts one vLLM engine on each GPU, and camera streams measure "
              "latency, crashes, network delay and overload."),
        stages=(
            Stage("videos", ("Site videos",), "input", "database", "sha256 checked"),
            Stage("frames", ("Camera pace",), "step", "track", "PyAV, 30 fps, clips"),
            Stage("teacher", ("Teacher labels",), "step", "network", "Qwen3.5-397B FP8", gpu=True),
            Stage("student", ("LoRA student",), "step", "network", "Qwen3-VL-2B", gpu=True),
            Stage("serve", ("Ray Serve + vLLM",), "step", "network", "1 replica per GPU", gpu=True),
            Stage("streams", ("Camera streams",), "step", "chart", "latency, crash, delay"),
            Stage("results", ("Results",), "data", "database", "JSON, figures"),
        ),
        group=("teacher", "serve", "Fine-tuning loop"),
        feedback=("results", "teacher", "new clips, new labels, new adapter"),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    svg = out.with_suffix(".svg")
    svg.write_text(render(fig), encoding="utf-8")
    made = [svg]
    tool = shutil.which("rsvg-convert")
    if tool:
        png = out.with_suffix(".png")
        subprocess.run([tool, "-z", "2", "-o", str(png), str(svg)], check=True)
        made.append(png)
    return made


def _ci(m: dict | None, pct: bool = True, nd: int = 2) -> str:
    """'0.81 [0.72, 0.88] (n 90)' from a stats.proportion or stats.bootstrap_mean dict."""
    if not m:
        return "n/a"
    v = m.get("rate", m.get("mean"))
    n = m.get("n", m.get("count"))
    if v is None:
        return f"n/a (n {n})"
    a, b = m["ci95"]
    return f"{v:.{nd}f} [{a:.{nd}f}, {b:.{nd}f}] (n {n})"


def quality_tables(q: dict) -> str:
    """Markdown tables of results/quality.json: every model against the reference and against the teacher."""
    lines = [f"Source: `results/quality.json`, Slurm job {q.get('job')}.", "",
             "| Model | Phase accuracy | Mean box IoU | Target object | Target point error (0..1000, median) | "
             "Clips/s |", "|---|---|---|---|---|---|"]
    for name, e in q["models"].items():
        r = e.get("vs_reference", {})
        t = e.get("timing", {})
        med = (r.get("target_point_error") or {}).get("median")
        cps = t.get("clips_per_s")
        lines.append(f"| {name} | {_ci(r.get('phase'))} | {_ci(r.get('mean_iou_all_objects'))} | "
                     f"{_ci(r.get('target_object'))} | {'n/a' if med is None else f'{med:.0f}'} | "
                     f"{'n/a' if cps is None else f'{cps:.1f}'} |")
    lines += ["", "| Model | Phase agreement with the teacher | Mean box IoU against the teacher |", "|---|---|---|"]
    for name, e in q["models"].items():
        if "vs_teacher" in e:
            r = e["vs_teacher"]
            lines.append(f"| {name} | {_ci(r.get('phase'))} | {_ci(r.get('mean_iou_all_objects'))} |")
    return "\n".join(lines)


def dl_tables(d: dict) -> str:
    """Markdown tables of results/dl.json: student sweeps and Florence-2 target-encoding study."""
    lines = [f"Source: `results/dl.json`, Slurm job {d.get('job')}.", "",
             "| Run | Group | Examples | Rank | LR | Best ep | Best val loss | Val phase | Val IoU | Last val loss | Peak GiB |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in d.get("student", {}).items():
        b, last = v["best"], v["last"]
        lines.append(
            f"| {name} | {v['group']} | {v['examples']} | {v['rank']} | {v['lr']:g} | {b['epoch']} | "
            f"{b['held_out_loss']:.3f} | {b['held_out_phase']:.2f} | {b['held_out_iou']:.2f} | "
            f"{last['held_out_loss']:.3f} | {v['peak_mem_gib']:.1f} |"
        )
    if d.get("florence"):
        lines += ["", "| Encoding | Mean IoU vs ref | Mean IoU vs teacher | Coords > 999 | Loss first -> last | Peak GiB |",
                  "|---|---|---|---|---|---|"]
        for enc, v in d["florence"].items():
            lf, ll = v.get("loss_first"), v.get("loss_last")
            loss_s = "n/a" if lf is None else f"{lf:.2f} -> {ll:.2f}"
            over = "n/a" if v.get("coordinates_over_999") is None else f"{v['coordinates_over_999']} / {v['coordinates']}"
            pm = "n/a" if v.get("peak_mem_gib") is None else f"{v['peak_mem_gib']:.1f}"
            lines.append(f"| {enc} | {_ci(v['vs_reference']['mean_iou'])} | {_ci(v['vs_teacher']['mean_iou'])} | "
                         f"{over} | {loss_s} | {pm} |")
    return "\n".join(lines)


def bulldozer_tables(b: dict) -> str:
    """Markdown table of results/bulldozer_site.json (owner YouTube video Qxo5OFgVT4M)."""
    lines = [f"Source: `results/bulldozer_site.json`, Slurm job {b.get('job')}.", "",
             "| Model | Phase agreement with the teacher | Mean box IoU against the teacher | Clips/s |",
             "|---|---|---|---|"]
    for name, e in b.get("models", {}).items():
        t = e.get("timing", {})
        cps = t.get("clips_per_s")
        if "vs_teacher" not in e:
            lines.append(f"| {name} | teacher reference | teacher reference | {'n/a' if cps is None else f'{cps:.1f}'} |")
            continue
        r = e["vs_teacher"]
        lines.append(f"| {name} | {_ci(r.get('phase'))} | {_ci(r.get('mean_iou_all_objects'))} | "
                     f"{'n/a' if cps is None else f'{cps:.1f}'} |")
    return "\n".join(lines)


def serving_tables(s: dict) -> str:
    """Markdown tables of results/serving.json."""
    out = [f"Source: `results/serving.json`, Slurm job {s.get('job')}."]
    if "scale" in s:
        out += ["", "| Replicas | Ready (s) | Max real-time streams | Peak answers/s | Peak answers/s per GPU |",
                "|---|---|---|---|---|"]
        for reps, d in sorted(s["scale"].items(), key=lambda kv: int(kv[0])):
            out.append(f"| {reps} | {d['ready_s']:.0f} | {d['max_realtime_streams']} | {d['peak_answers_per_s']:.1f} | "
                       f"{d['peak_answers_per_s_per_gpu']:.1f} |")
        out += ["", "| Replicas | Streams | Answered share | p50 / p95 / p99 latency (ms) | Answers/s | "
                "GPU util mean (%) | GPU memory max (%) | KV cache max (%) | Running max | Waiting max |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for reps, d in sorted(s["scale"].items(), key=lambda kv: int(kv[0])):
            for lv in d["levels"]:
                sm, g = lv["summary"], lv.get("gpu") or {}
                lat = sm["latency_ms"]
                smi = [x for x in (g.get("nvidia_smi") or {}).values() if x["mem_frac_max"] > 0.3]
                util = sum(x["util_mean"] for x in smi) / len(smi) if smi else float("nan")
                mem = max(x["mem_frac_max"] for x in smi) * 100 if smi else float("nan")
                vm = g.get("vllm") or {}

                def gauge(key, scale=1.0):
                    hit = [v["max_replica"] for k, v in vm.items() if key in k]
                    return f"{max(hit) * scale:.0f}" if hit else "n/a"
                lt = "n/a" if not lat.get("count") else f"{lat['p50_ms']:.0f} / {lat['p95_ms']:.0f} / {lat['p99_ms']:.0f}"
                out.append(f"| {reps} | {lv['streams']} | {sm['answered_share']:.3f} | {lt} | {sm['answers_per_s']:.1f} | "
                           f"{util:.0f} | {mem:.0f} | {gauge('kv_cache_usage', 100)} | {gauge('num_requests_running')} | "
                           f"{gauge('num_requests_waiting')} |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("geometry", "figures", "system", "tables"))
    ap.add_argument("--quality", type=pathlib.Path, default=pins.RESULTS / "quality.json")
    ap.add_argument("--dl", type=pathlib.Path, default=pins.RESULTS / "dl.json")
    ap.add_argument("--bulldozer", type=pathlib.Path, default=pins.RESULTS / "bulldozer_site.json")
    ap.add_argument("--serving", type=pathlib.Path, default=pins.RESULTS / "serving.json")
    args = ap.parse_args()
    pins.FIGURES.mkdir(parents=True, exist_ok=True)
    pins.RESULTS.mkdir(parents=True, exist_ok=True)
    if args.what == "geometry":
        res = geometry_results()
        (pins.RESULTS / "geometry.json").write_text(json.dumps(res, indent=1))
        plot_geometry(res, pins.FIGURES / "geometry.png")
        print(json.dumps({k: res[k] for k in ("max_pitch_deg_for_horizon_in_image", "sign_error")}, indent=1))
        for name, c in res["cameras"].items():
            print(name, "horizon row", round(c["horizon_row"], 1))
            for r in c["center_column"]:
                print("  ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    elif args.what == "tables":
        if args.quality.exists():
            print(quality_tables(json.loads(args.quality.read_text())))
        if args.dl.exists():
            print("\n" + dl_tables(json.loads(args.dl.read_text())))
        if args.bulldozer.exists():
            print("\n" + bulldozer_tables(json.loads(args.bulldozer.read_text())))
        if args.serving.exists():
            print("\n" + serving_tables(json.loads(args.serving.read_text())))
    elif args.what == "system":
        for p in system_figure(pins.FIGURES / "system"):
            print(p)
    else:
        q = pins.RESULTS / "quality.json"
        if q.exists():
            plot_quality(json.loads(q.read_text()), pins.FIGURES / "quality.png")
            print(pins.FIGURES / "quality.png")
        s = pins.RESULTS / "serving.json"
        if s.exists():
            for p in plot_serving(json.loads(s.read_text()), pins.FIGURES):
                print(p)
        g = pins.RESULTS / "geometry.json"
        if g.exists():
            plot_geometry(json.loads(g.read_text()), pins.FIGURES / "geometry.png")


if __name__ == "__main__":
    main()
