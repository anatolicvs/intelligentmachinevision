# SPDX-License-Identifier: Apache-2.0
"""Draw tile pipeline figure and matplotlib result plots for integrations/policy_api/ros2."""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"


def draw_all(results_dir: pathlib.Path = RESULTS, figures_dir: pathlib.Path = FIGURES) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from shared import flow_figure

    figures_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # 1. Tile architecture figure using shared/flow_figure.py (matches policy_api style, no Mermaid).
    fig_spec = flow_figure.Figure(
        slug="policy-api-ros2",
        title="Four-node ROS 2 perception and control pipeline",
        desc=("Camera replays video at 30 Hz and stamps capture time. Perception detects the target pixel "
              "on CPU stub or GPU Florence-2 with TensorRT. Geometry projects the pixel onto the ground plane. "
              "Decision enforces freshness and publishes TwistStamped commands at 20 Hz."),
        stages=(
            flow_figure.Stage("camera", ("Camera node",), "input", "stereo", "/camera/image_raw, info"),
            flow_figure.Stage("perception", ("Perception",), "step", "network", "/perception/pile_pixel", gpu=True),
            flow_figure.Stage("geometry", ("Geometry",), "step", "track", "/geometry/pile_ground"),
            flow_figure.Stage("decision", ("Decision",), "step", "cube_check", "/decision/cmd (20 Hz)"),
            flow_figure.Stage("logs", ("JSONL logs",), "data", "database", "latency, decision age"),
        ),
        group=("camera", "decision", "Four OS processes over DDS (LOCALHOST)"),
        feedback=("logs", "perception", "QoS best_effort d=1 bounds decision age"),
    )
    svg_path = figures_dir / "ros2_pipeline.svg"
    svg_path.write_text(flow_figure.render(fig_spec), encoding="utf-8")
    written.append(str(svg_path))
    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        png_path = figures_dir / "ros2_pipeline.png"
        subprocess.run([rsvg, "-z", "2.0", "-o", str(png_path), str(svg_path)], check=True)
        written.append(str(png_path))

    # 2. Combined 3-panel plot of QoS freshness, Executor/GIL, and Transport resolution experiments.
    qos_f = results_dir / "qos.json"
    exec_f = results_dir / "executor.json"
    trans_f = results_dir / "transport.json"
    if qos_f.exists() and exec_f.exists() and trans_f.exists():
        qos_d = json.loads(qos_f.read_text())["cases"]
        ex_d = json.loads(exec_f.read_text())["cases"]
        tr_d = json.loads(trans_f.read_text())["cases"]

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.2))

        # Panel 1: QoS best_effort d=1 vs reliable d=50
        q_labels = list(qos_d.keys())
        e2e_p50 = [qos_d[k]["e2e_capture_to_ground"]["p50_ms"] for k in q_labels]
        age_p95 = [qos_d[k]["decision_age_live"]["p95_ms"] for k in q_labels]
        x1 = np.arange(len(q_labels))
        ax1.bar(x1 - 0.18, e2e_p50, 0.35, label="e2e ground p50 (ms)")
        ax1.bar(x1 + 0.18, age_p95, 0.35, label="decision age p95 (ms)")
        ax1.axhline(500.0, color="r", linestyle="--", linewidth=1, label="max_age_s (500 ms)")
        ax1.set_xticks(x1)
        ax1.set_xticklabels(q_labels, rotation=15, ha="right", fontsize=8)
        ax1.set_ylabel("milliseconds")
        ax1.set_title("QoS under 3x overload (30 Hz cam, 100 ms perc)")
        ax1.grid(axis="y", alpha=0.3)
        ax1.legend(fontsize=7)

        # Panel 2: Single vs MultiThreadedExecutor x sleep vs spin
        e_labels = list(ex_d.keys())
        e_hz = [ex_d[k]["perception_hz"] for k in e_labels]
        colors = ["#4c78a8", "#2ca02c", "#f58518", "#d62728"]
        ax2.bar(np.arange(len(e_labels)), e_hz, color=colors[:len(e_labels)])
        ax2.set_xticks(np.arange(len(e_labels)))
        ax2.set_xticklabels(e_labels, rotation=15, ha="right", fontsize=8)
        ax2.set_ylabel("achieved perception rate (Hz)")
        svc_ms = next(iter(ex_d.values())).get("params", {}).get("perception", {}).get("sleep_ms") or \
            next(iter(ex_d.values())).get("params", {}).get("perception", {}).get("spin_ms") or 80.0
        ax2.set_title(f"Executor x GIL ({svc_ms:.0f} ms service, 30 Hz cam)")
        ax2.axhline(30.0, color="k", linestyle="--", linewidth=1, label="camera rate (30 Hz)")
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(fontsize=8)

        # Panel 3: Transport latency vs frame size
        t_labels = list(tr_d.keys())
        mbs = [tr_d[k]["frame_bytes"] / 1e6 for k in t_labels]
        t_p50 = [tr_d[k]["cam_to_perc_transport"]["p50_ms"] for k in t_labels]
        t_p95 = [tr_d[k]["cam_to_perc_transport"]["p95_ms"] for k in t_labels]
        ax3.plot(mbs, t_p50, marker="o", label="cam->perc p50 (ms)")
        ax3.plot(mbs, t_p95, marker="s", label="cam->perc p95 (ms)")
        for mb, y, lbl in zip(mbs, t_p50, t_labels):
            ax3.annotate(lbl, (mb, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
        ax3.set_xlabel("raw RGB8 frame size (MB)")
        ax3.set_ylabel("DDS transport latency (ms)")
        ax3.set_title("Inter-process DDS image copy vs resolution")
        ax3.grid(alpha=0.3)
        ax3.legend(fontsize=8)

        fig.tight_layout()
        p = figures_dir / "ros2_experiments.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        written.append(str(p))

    return written


def main() -> None:
    print(json.dumps({"figures": draw_all()}, indent=1))


if __name__ == "__main__":
    main()
