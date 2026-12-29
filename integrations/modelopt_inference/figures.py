"""Draw the figures of the README from the results files. Needs only matplotlib and the JSON files.

    python -m integrations.modelopt_inference.figures

Outputs in figures/: latency_gpu.png, latency_cpu.png, calibration.png, size.png.
In the latency and size figures blue is FP32 and orange is INT8. The calibration figure has its own legend.
"""

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RUNTIMES = (("pytorch", "PyTorch"), ("onnxruntime", "ONNX Runtime"), ("tensorrt", "TensorRT"))
TITLES = {"rp1_flat": "RP1 walking policy (MLP)", "so101_vision": "SO-101 pick policy (CNN and MLP)"}


def _style(plt):
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": AXIS,
                         "xtick.color": INK_2, "ytick.color": INK, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "axes.axisbelow": True,
                         "ytick.left": False, "legend.frameon": False, "figure.dpi": 120})


def _pairs(ax, labels, fp32, int8, unit, digits, whiskers=None):
    """Horizontal bars in pairs: one row for each runtime, FP32 above INT8."""
    height, top = 0.36, max(v for v in fp32 + int8 if v is not None)
    for i, _ in enumerate(labels):
        for offset, value, color, k in ((-height / 2 - 0.02, fp32[i], BLUE, 0), (height / 2 + 0.02, int8[i], ORANGE, 1)):
            if value is None:
                continue
            ax.barh(i + offset, value, height=height, color=color, label=("FP32", "INT8")[k] if i == 0 else None)
            end = value
            if whiskers is not None and whiskers[k][i] is not None:
                end = whiskers[k][i]
                ax.plot([value, end], [i + offset] * 2, color=INK_2, lw=1.0)
                ax.plot([end, end], [i + offset - 0.09, i + offset + 0.09], color=INK_2, lw=1.0)
            ax.text(end + 0.015 * top, i + offset, f"{value:.{digits}f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, top * 1.22)
    ax.set_xlabel(unit)


def latency_figure(plt, path, out):
    data = json.loads(path.read_text())
    device = data["hardware"]["device"]
    runtimes = [r for r in RUNTIMES if device == "cuda" or r[0] != "tensorrt"]
    fig, axes = plt.subplots(len(data["models"]), 2, figsize=(9.6, 1.25 + 1.45 * len(data["models"]) * len(runtimes) / 3),
                             squeeze=False)
    for row, (name, model) in enumerate(data["models"].items()):
        def column(precision, pick):
            keys = [f"{key}_{'fake_int8' if key == 'pytorch' and precision == 'int8' else precision}" for key, _ in runtimes]
            return [pick(model["rows"][k]) if "latency" in model["rows"].get(k, {}) else None for k in keys]

        labels = [label for _, label in runtimes]
        _pairs(axes[row][0], labels, column("fp32", lambda r: r["latency"][0]["p50_ms"]),
               column("int8", lambda r: r["latency"][0]["p50_ms"]), "latency of one observation, ms (bar: p50, line: p99)", 3,
               whiskers=(column("fp32", lambda r: r["latency"][0]["p99_ms"]),
                         column("int8", lambda r: r["latency"][0]["p99_ms"])))
        batch = model["rows"]["pytorch_fp32"]["latency"][1]["batch"]
        _pairs(axes[row][1], labels, column("fp32", lambda r: r["latency"][1]["throughput_obs_per_s"] / 1e6),
               column("int8", lambda r: r["latency"][1]["throughput_obs_per_s"] / 1e6),
               f"throughput at batch {batch}, million observations per second", 2)
        axes[row][0].set_title(TITLES.get(name, name), loc="left")
        axes[row][1].tick_params(labelleft=False)
    axes[0][1].legend(loc="lower right", ncols=2, fontsize=8, bbox_to_anchor=(1.0, 1.0))
    where = data["hardware"].get("gpu", data["hardware"]["cpu"] + ", one thread")
    fig.suptitle(f"{where}; Slurm job {data['slurm_job']}; PyTorch INT8 is the ModelOpt simulation",
                 x=0.01, ha="left", fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out)
    plt.close(fig)


def calibration_figure(plt, path, out):
    data = json.loads(path.read_text())
    fig, axes = plt.subplots(1, len(data["models"]), figsize=(9.6, 2.9), squeeze=False)
    for ax, (name, model) in zip(axes[0], data["models"].items()):
        study = model["calibration_study"]
        sizes = sorted({row["samples"] for row in study})
        height, top = 0.36, max(row["rmse"] for row in study)
        for i, size in enumerate(sizes):
            rows = {row["selection"]: row["rmse"] for row in study if row["samples"] == size}
            order = (("all", 0.0, GRAY),) if "all" in rows else (("first", -height / 2 - 0.02, BLUE),
                                                                   ("spread", height / 2 + 0.02, ORANGE))
            for key, offset, color in order:
                ax.barh(i + offset, rows[key], height=height, color=color)
                ax.text(rows[key] + 0.015 * top, i + offset, f"{rows[key]:.3f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(sizes)), [f"{size:,} steps" for size in sizes])
        ax.invert_yaxis()
        ax.set_xlim(0, top * 1.2)
        ax.set_xlabel("INT8 action error against FP32 (RMSE, held-out observations)")
        ax.set_title(TITLES.get(name, name), loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, GRAY)]
    fig.legend(handles, ["the first steps of the recording", "steps spread over 20 episodes", "all steps"],
               loc="upper right", ncols=3, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)


def size_figure(plt, build_path, gpu_path, out):
    build = json.loads(build_path.read_text())
    gpu = json.loads(gpu_path.read_text()) if gpu_path.exists() else {"models": {}}
    fig, axes = plt.subplots(1, len(build["models"]), figsize=(9.6, 2.9), squeeze=False)
    for ax, (name, model) in zip(axes[0], build["models"].items()):
        rows = [("training checkpoint (actor, critic, optimizer)", model["training_checkpoint_bytes"], BLUE),
                ("ModelOpt save: state and FP32 weights", model["files"]["policy.modelopt.pth"]["bytes"], BLUE),
                ("ONNX, FP32", model["files"]["policy_fp32.onnx"]["bytes"], BLUE),
                ("ONNX, INT8 weights and Q/DQ", model["files"]["policy_int8.onnx"]["bytes"], ORANGE)]
        engines = gpu["models"].get(name, {}).get("engines", {})
        for precision, label, color in (("fp32", "TensorRT engine, FP32", BLUE), ("int8", "TensorRT engine, INT8", ORANGE)):
            if "bytes" in engines.get(precision, {}):
                rows.append((label, engines[precision]["bytes"], color))
        top = max(size for _, size, _ in rows) / 1e6
        for i, (_, size, color) in enumerate(rows):
            ax.barh(i, size / 1e6, height=0.6, color=color)
            ax.text(size / 1e6 + 0.015 * top, i, f"{size / 1e6:.2f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(rows)), [label for label, _, _ in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, top * 1.15)
        ax.set_xlabel("file size, MB")
        ax.set_title(TITLES.get(name, name), loc="left")
    axes[0][-1].tick_params(labelleft=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)]
    fig.legend(handles, ["FP32 weights", "INT8 weights"], loc="upper right", ncols=2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    FIGURES.mkdir(exist_ok=True)
    made = []
    for device in ("gpu", "cpu"):
        if (RESULTS / f"latency_{device}.json").exists():
            latency_figure(plt, RESULTS / f"latency_{device}.json", FIGURES / f"latency_{device}.png")
            made.append(f"latency_{device}.png")
    calibration_figure(plt, RESULTS / "build.json", FIGURES / "calibration.png")
    size_figure(plt, RESULTS / "build.json", RESULTS / "latency_gpu.json", FIGURES / "size.png")
    print("saved", ", ".join(made + ["calibration.png", "size.png"]), "in", FIGURES.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
