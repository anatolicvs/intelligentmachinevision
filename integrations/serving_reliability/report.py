"""Builds the figures, the summary tables and the portfolio page from the results files.

Each number on the page and in `results/summary.md` comes from a results file; this script holds none.
It stops when a results file breaks the schema.

  pixi run --frozen -e pora python -m integrations.serving_reliability.report
"""

import base64
import html
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

from . import schema  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#666666"
GPU_COLORS = (BLUE, ORANGE, GREEN, PURPLE)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "figure.dpi": 130, "savefig.bbox": "tight", "legend.frameon": False})


def load(name):
    path = RESULTS / f"{name}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if "schema" in data:
        problems = schema.validate(data)
        if problems:
            raise SystemExit(f"{path.name} breaks the schema: {problems[:5]}")
    return data


def rows(run, mode):
    return [r for r in run.get("sweep", []) if r["mode"] == mode]


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)
    return name


def marks(ax, stage, t_offset=0.0, labels=True):
    """Vertical lines for each fault: the signal (black), the detection (orange), ready again (green)."""
    for row in stage["injections"]:
        t = row["t_inject_s"] + t_offset
        ax.axvline(t, color="k", lw=1.3)
        if "detect_ms" in row:
            ax.axvline(t + row["detect_ms"] / 1e3, color=ORANGE, lw=1.0, ls="--")
        if "inject_to_ready_ms" in row:
            ax.axvline(t + row["inject_to_ready_ms"] / 1e3, color=GREEN, lw=1.2)
        if labels:
            ax.annotate(row["signal"], (t, 1.0), xycoords=("data", "axes fraction"), xytext=(2, 2),
                        textcoords="offset points", color="k", fontsize=8)


def fig_capacity(gpu, cpu):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.5))
    for run, style, tag in ((gpu, "-", "GPU"), (cpu, "--", "CPU")):
        if not run:
            continue
        for mode, color in (("no_batching", GREY), ("dynamic_batching", BLUE)):
            data = rows(run, mode)
            x = [r["clients"] for r in data]
            label = f"{tag}, {mode.replace('_', ' ')}"
            a.plot(x, [r["throughput_rps"] for r in data], style, marker="o", ms=3.5, color=color, label=label)
            b.plot(x, [r["p50_ms"] for r in data], style, marker="o", ms=3.5, color=color, label=label + ", p50")
            if tag == "GPU":
                b.plot(x, [r["p99_ms"] for r in data], ":", marker="^", ms=3.5, color=color, label=label + ", p99")
    for ax, title, unit in ((a, "Throughput of one replica", "requests per second"),
                            (b, "Latency of one replica", "latency, ms")):
        ax.set_xscale("log", base=2)
        ax.set_xticks([r["clients"] for r in rows(gpu, "no_batching")])
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_yscale("log")
        ax.set_xlabel("clients (closed loop)")
        ax.set_ylabel(unit)
        ax.set_title(title, loc="left")
        ax.legend(fontsize=6.5, loc="upper left", labelspacing=0.25)
    b.set_ylim(top=b.get_ylim()[1] * 12)
    return save(fig, "01_throughput_latency.png")


def fig_distribution(gpu):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    percent = np.linspace(0, 100, 101)
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, 8))
    for ax, mode in zip(axes, ("no_batching", "dynamic_batching")):
        for color, row in zip(colors, rows(gpu, mode)):
            ax.plot(row["quantiles_ms"], percent, color=color, label=f"{row['clients']} clients")
        ax.set_xscale("log")
        ax.set_xlabel("latency, ms")
        ax.set_title(mode.replace("_", " ") + ", GPU", loc="left")
    axes[0].set_ylabel("percent of requests at or below")
    axes[1].legend(fontsize=7, ncol=2)
    return save(fig, "02_latency_distribution.png")


def fig_recovery(run, name, title):
    stage = run["fault"]
    line = stage["timeline"]
    t = np.arange(len(line["ok"])) * line["bin_s"]
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(9.2, 5.6), sharex=True, height_ratios=(2, 1.4, 0.9))
    a.step(t, line["ok"], where="post", color=BLUE, label="answered")
    a.step(t, line["failed"], where="post", color=RED, label="failed (no answer before the deadline)")
    a.set_ylabel(f"requests per {line['bin_s']:g} s")
    a.set_title(title, loc="left")
    a.legend(fontsize=7, loc="center right")
    marks(a, stage)
    worst = np.array(line["max_latency_ms"])
    b.semilogy(t[worst > 0], worst[worst > 0], ".", ms=3, color=PURPLE)
    b.set_ylabel("slowest answer, ms")
    marks(b, stage, labels=False)
    process = run["monitor"]["process"]["0"]
    scrape = run["monitor"]["scrape"]["0"]
    offset = stage["t_start_s"]
    code = {"R": 2, "S": 2, "D": 2, "T": 1, "-": 0, "Z": 0}
    c.step(np.array(process["t_s"]) - offset, [code.get(s, 0) for s in process["state"]], where="post", color=GREY,
           label="process: 2 runs, 1 stopped, 0 none")
    c.step(np.array(scrape["t_s"]) - offset, np.array(scrape["ready"]) * 2.0 + 0.08, where="post", color=GREEN,
           label="/metrics scrape: 2 ready, 0 no answer")
    c.set_yticks([0, 1, 2])
    c.set_ylim(-0.3, 2.6)
    c.set_xlim(0, stage["duration_s"])
    c.set_xlabel("time in the stage, s   (black: signal, orange dashes: detected, green: ready again)")
    c.legend(fontsize=7, loc="center", ncol=2)
    marks(c, stage, labels=False)
    return save(fig, name)


def fig_gpu_series(run, name, title, stage_names=("fault", "failover")):
    gpu = run["monitor"]["gpu"]
    signals = (("utilization_pct", "utilization, %"), ("memory_mib", "memory, MiB"), ("power_w", "power, W"),
               ("temperature_c", "temperature, deg C"))
    fig, axes = plt.subplots(len(signals), 1, figsize=(9.2, 6.6), sharex=True)
    for ax, (key, label) in zip(axes, signals):
        for (index, series), color in zip(sorted(gpu.items()), GPU_COLORS):
            ax.plot(series["t_s"], series[key], color=color, lw=0.9, label=f"GPU {index}")
        ax.set_ylabel(label)
        for name_ in stage_names:
            stage = run.get(name_)
            if stage:
                marks(ax, stage, t_offset=stage["t_start_s"], labels=False)
    top = axes[0].get_ylim()[1]
    stage_marks = run["monitor"]["marks"]
    for i, mark in enumerate(stage_marks):
        for ax in axes:
            ax.axvline(mark["t_s"], color=GREY, lw=0.5, alpha=0.5, ls=":")
        crowded = i + 1 < len(stage_marks) and stage_marks[i + 1]["t_s"] - mark["t_s"] < 8.0
        if not crowded:  # startup and parity take a few seconds; their labels would cover the next one
            axes[0].text(mark["t_s"], top, " " + mark["label"], fontsize=7, va="bottom")
    axes[0].set_title(title, loc="left", pad=16)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, fontsize=7, ncol=4, loc="upper right", bbox_to_anchor=(0.9, 0.93))
    axes[-1].set_xlabel("time in the job, s   (black: signal to the server process, green: ready again)")
    return save(fig, name)


def fig_scaling(gpu, cpu, vla):
    panels = [(gpu, "SO-101 policy, GPU"), (cpu, "SO-101 policy, CPU"), (vla, "pi05_libero, GPU")]
    panels = [(run, label) for run, label in panels if run and run.get("scale")]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.3), squeeze=False, layout="constrained")
    for ax, (run, label) in zip(axes[0], panels):
        x = [r["replicas"] for r in run["scale"]]
        y = [r["throughput_rps"] for r in run["scale"]]
        ax.plot(x, [y[0] * n / x[0] for n in x], "--", color=GREY, label="linear from 1 replica")
        ax.plot(x, y, marker="o", color=BLUE, label="measured")
        for xi, yi in zip(x, y):
            ax.annotate(f"{yi:,.0f}" if yi >= 100 else f"{yi:.1f}", (xi, yi), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_ylim(0, max(y) * 1.2)
        ax.set_xlabel("replicas")
        ax.set_title(label, loc="left")
        ax.legend(fontsize=7, loc="upper left")
    axes[0][0].set_ylabel("requests per second")
    return save(fig, "05_replica_scaling.png")


def fig_failover(run, name, title, bin_s):
    stage = run["failover"]
    raw = json.loads((RESULTS / f"{run['run']}_failover_requests.json").read_text())
    t = np.array(raw["t_ms"]) / 1e3
    ok, endpoint = np.array(raw["ok"]) > 0, np.array(raw["endpoint"])
    latency = np.array(raw["latency_us"]) / 1e3
    edges = np.arange(0.0, stage["duration_s"] + bin_s, bin_s)
    fig, (a, b) = plt.subplots(2, 1, figsize=(9.2, 4.4), sharex=True, height_ratios=(1.6, 1))
    for index in range(stage["replicas"]):
        counts, _ = np.histogram(t[ok & (endpoint == index)], edges)
        a.step(edges[:-1], counts, where="post", color=GPU_COLORS[index], label=f"answered by replica {index}")
    counts, _ = np.histogram(t[~ok], edges)
    a.step(edges[:-1], counts, where="post", color=RED, label="failed")
    a.set_ylabel(f"requests per {bin_s:g} s")
    a.set_title(title, loc="left")
    a.legend(fontsize=7, loc="lower right", ncol=3)
    marks(a, stage)
    b.semilogy(t[ok], latency[ok], ".", ms=1.5, color=PURPLE, alpha=0.5)
    b.set_ylabel("latency, ms")
    b.set_xlabel("time in the stage, s   (black: SIGKILL to replica 0, green: replica 0 ready again)")
    b.set_xlim(0, stage["duration_s"])
    marks(b, stage, labels=False)
    return save(fig, name)


def fig_vla_latency(vla):
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    percent = np.linspace(0, 100, 101)
    for row, color in zip(rows(vla, "no_batching"), (BLUE, ORANGE, GREEN)):
        ax.plot(row["quantiles_ms"], percent, color=color, label=f"{row['clients']} clients")
    ax.set_xlabel("latency of one action chunk, ms")
    ax.set_ylabel("percent of requests at or below")
    ax.set_title("pi05_libero on one GPU, one replica", loc="left")
    ax.legend(fontsize=7)
    return save(fig, "07_vla_latency.png")


# ---- tables ----

def f(value, digits=2):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def table(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in body])


def gpu_names(run):
    names = [g["name"] for g in run["meta"]["gpus"]]
    return f"{len(names)} x {names[0]}" if names else "none"


def sweep_table(run):
    body = []
    for r in run["sweep"]:
        util = r["gpu_mean"].get("0", {}).get("utilization_pct")
        cpu = r.get("server_cpu_pct", {}).get("0")
        body.append([r["mode"].replace("_", " "), r["clients"], f(r["throughput_rps"], 0), f(r["p50_ms"], 3),
                     f(r["p95_ms"], 3), f(r["p99_ms"], 3), f(r["mean_ms"], 3), r["failed"], f(r["batch_mean"], 1),
                     f(r["server_infer_ms_mean"], 3), f(util, 1), f(cpu, 0)])
    return table(["Mode", "Clients", "Requests/s", "p50 ms", "p95 ms", "p99 ms", "Mean ms", "Failed",
                  "Mean batch", "Forward pass ms", "GPU %", "Server CPU %"], body)


def fault_table(runs):
    body = []
    for label, run, name in runs:
        stage = run.get(name) if run else None
        if not stage:
            continue
        for r in stage["injections"]:
            body.append([label, f"{r['signal']} ({'failover' if stage['failover'] else 'one replica'})",
                         f(r.get("detect_ms"), 0), f(r.get("respawn_ms"), 0), f(r.get("start_to_ready_ms"), 0),
                         f(r.get("inject_to_ready_ms"), 0), r["failed_requests"], r["failed_attempts"],
                         f(r.get("no_answer_gap_ms_max"), 0), f"{r['clients_recovered']} of {r['clients']}"])
    return table(["Run", "Fault", "Detected ms", "Wait ms", "Start to ready ms", "Signal to ready ms",
                  "Failed requests", "Failed attempts", "Longest gap ms", "Clients back"], body)


def scale_table(runs):
    body = []
    for label, run in runs:
        if not run or not run.get("scale"):
            continue
        base = run["scale"][0]["throughput_rps"]
        for r in run["scale"]:
            util = [v["utilization_pct"] for _, v in sorted(r["gpu_mean"].items())][:r["replicas"]]
            watts = [v["power_w"] for _, v in sorted(r["gpu_mean"].items())][:r["replicas"]]
            body.append([label, r["replicas"], r["clients"], f(r["throughput_rps"], 1 if base < 100 else 0),
                         f(r["throughput_rps"] / base, 2), f(r["p50_ms"], 2), f(r["p99_ms"], 2), r["failed"],
                         f(float(np.mean(util)), 1) if util else "-", f(float(np.mean(watts)), 0) if watts else "-"])
    return table(["Run", "Replicas", "Clients", "Requests/s", "Speedup", "p50 ms", "p99 ms", "Failed",
                  "GPU % (mean of used GPUs)", "Power W (mean of used GPUs)"], body)


def scope_table(runs):
    body = []
    for label, run in runs:
        if not run:
            continue
        m = run["meta"]
        body.append([label, m["slurm_job"], m["host"], gpu_names(run), m["cpu"], m["cpus_allocated"],
                     f"{run['model']['backend']} on {m['device']}", f(m["wall_seconds"], 0)])
    return table(["Run", "Slurm job", "Node", "GPUs", "CPU", "CPU cores", "Backend", "Wall s"], body)


def repeat_table(gpu, first):
    """The key numbers of the two GPU runs side by side: how much one run differs from the next."""
    def peak(run):
        return max(rows(run, "dynamic_batching"), key=lambda r: r["throughput_rps"])

    def pick(run):
        crash, hang = run["fault"]["injections"][:2]
        return [f(rows(run, "dynamic_batching")[0]["p50_ms"], 3), f(peak(run)["throughput_rps"], 0),
                f(run["scale"][0]["throughput_rps"], 0), f(run["scale"][-1]["throughput_rps"], 0),
                f(run["scale"][-1]["throughput_rps"] / run["scale"][0]["throughput_rps"], 2),
                f(crash["detect_ms"], 0), f(crash["inject_to_ready_ms"], 0), f(hang["detect_ms"], 0),
                f(hang["inject_to_ready_ms"], 0), run["fault"]["requests_failed"],
                run["failover"]["requests_failed"]]

    names = ["p50 ms, 1 client", "Peak requests/s, 1 replica", "Requests/s, 1 replica (scale stage)",
             f"Requests/s, {gpu['scale'][-1]['replicas']} replicas", "Speedup", "Crash detected ms",
             "Crash to ready ms", "Hang detected ms", "Hang to ready ms", "Failed requests, fault stage",
             "Failed requests, failover stage"]
    a, b = pick(first), pick(gpu)
    return table(["Number", f"Slurm {first['meta']['slurm_job']}", f"Slurm {gpu['meta']['slurm_job']}"],
                 [[n, x, y] for n, x, y in zip(names, a, b)])


def summary(gpu, cpu, vla, first=None):
    runs = [("policy_gpu", gpu), ("policy_cpu", cpu), ("vla_gpu", vla)]
    parts = ["# Measured results\n\nMade by `report.py` from the results files. Do not edit.\n",
             "## Runs\n\n" + scope_table(runs)]
    for label, run in runs:
        if not run:
            continue
        parts.append(f"## {label}: start and correctness\n\n```json\n"
                     + json.dumps({"startup": {k: v for k, v in run.get("startup", {}).items() if k != "gpu_after_load"},
                                   "parity": run.get("parity"), "model": run["model"], "not_run": run["not_run"]},
                                  indent=1) + "\n```")
        if run.get("sweep"):
            parts.append(f"## {label}: load sweep, one replica\n\n" + sweep_table(run))
    parts.append("## Faults\n\n" + fault_table([(label, run, name) for label, run in runs
                                                for name in ("fault", "failover")]))
    paced = []
    for label, run in runs:
        for name in ("fault", "failover"):
            stage = run.get(name) if run else None
            if stage:
                paced.append([label, name, stage["clients"], f(stage["hz"], 0), f(stage["duration_s"], 0),
                              stage["requests"], stage["requests_failed"], stage["skipped_ticks"],
                              stage["failed_attempts"], f(stage["latency_ok"]["p50_ms"], 3),
                              f(stage["latency_ok"]["p99_ms"], 3), stage["served_by_replica"]])
    parts.append("## Paced stages, totals\n\n" + table(
        ["Run", "Stage", "Clients", "Hz", "Seconds", "Requests", "Failed", "Skipped ticks", "Failed attempts",
         "p50 ms", "p99 ms", "Answered by replica"], paced))
    parts.append("## Replica scale\n\n" + scale_table(runs))
    if first:
        parts.append("## Two GPU runs of the same script\n\n" + repeat_table(gpu, first))
    (RESULTS / "summary.md").write_text("\n\n".join(parts) + "\n")


# ---- page ----

CSS = """
:root{--bg:#fbfbf9;--fg:#1c1c1a;--muted:#5d5d58;--card:#ffffff;--line:#d9d9d2;--accent:#0b62a4;--good:#0a7d55;--bad:#b3421a}
@media (prefers-color-scheme:dark){:root{--bg:#141516;--fg:#e9e9e4;--muted:#a6a69f;--card:#1e2022;--line:#3a3d40;--accent:#6db3e8;--good:#5fd0a3;--bad:#f0926a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1040px;margin:0 auto;padding:28px 20px 60px}h1{font-size:1.9rem;line-height:1.2;margin:0 0 8px}
h2{font-size:1.25rem;margin:38px 0 10px;padding-top:14px;border-top:1px solid var(--line)}p{margin:8px 0}
.lead{font-size:1.08rem;color:var(--muted);max-width:60em}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:12px;margin:18px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}.tile b{display:block;font-size:1.65rem;line-height:1.15;font-variant-numeric:tabular-nums}
.tile span{color:var(--muted);font-size:.86rem}.tile small{display:block;color:var(--muted);font-size:.74rem;margin-top:6px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.86rem;font-variant-numeric:tabular-nums;margin:10px 0}
th,td{text-align:left;padding:6px 9px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted);font-weight:600}
figure{margin:16px 0;background:#fff;border:1px solid var(--line);border-radius:10px;padding:10px}figure img{display:block;width:100%;height:auto}
figcaption{color:#444;font-size:.84rem;padding:8px 4px 2px}code{font:0.86em ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--card);border:1px solid var(--line);border-radius:4px;padding:1px 4px}
pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;overflow-x:auto;font:.82rem/1.45 ui-monospace,Menlo,monospace}
ul{padding-left:1.2em}li{margin:4px 0}.good{color:var(--good)}.bad{color:var(--bad)}.note{color:var(--muted);font-size:.86rem}
"""


def md_table_to_html(text):
    lines = [line for line in text.splitlines() if line.startswith("|")]
    cells = lambda line: [html.escape(c.strip()) for c in line.strip("|").split("|")]  # noqa: E731
    head = "".join(f"<th>{c}</th>" for c in cells(lines[0]))
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in cells(line)) + "</tr>" for line in lines[2:])
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def figure(name, caption):
    data = base64.b64encode((FIGURES / name).read_bytes()).decode()
    return (f'<figure><img alt="{html.escape(caption)}" src="data:image/png;base64,{data}">'
            f"<figcaption>{html.escape(caption)}</figcaption></figure>")


def tile(value, label, source):
    return f'<div class="tile"><b>{value}</b><span>{html.escape(label)}</span><small>{html.escape(source)}</small></div>'


def uneven(run):
    """One sentence when one replica of the largest scale level answered far more requests than the others."""
    served = sorted(run["scale"][-1]["served_by_replica"])
    if len(served) < 3 or served[-1] < 1.3 * served[(len(served) - 1) // 2]:
        return ""
    return (f"In run {run['meta']['slurm_job']} one replica answered {served[-1]:,} requests and each other replica "
            f"about {served[(len(served) - 1) // 2]:,}; the cause is not tested. ")


def page(gpu, cpu, vla, figs, first=None):
    one = rows(gpu, "dynamic_batching")[0]
    peak = max(rows(gpu, "dynamic_batching"), key=lambda r: r["throughput_rps"])
    flat = max(rows(gpu, "no_batching"), key=lambda r: r["throughput_rps"])
    crash, hang = gpu["fault"]["injections"][:2]
    over = gpu["failover"]["injections"][0]
    top = gpu["scale"][-1]
    job = gpu["meta"]["slurm_job"]
    src = f"policy_gpu.json, Slurm {job}"
    # The headline must not hide the spread: the other run of the same script gave a different number.
    other = f"; the other run gave {first['scale'][-1]['throughput_rps']:,.0f}/s" if first else ""
    tiles = [
        tile(f"{one['p50_ms']:.2f} ms", f"median latency, 1 client (p99 {one['p99_ms']:.2f} ms)", src),
        tile(f"{peak['throughput_rps']:,.0f}/s", f"one replica, {peak['clients']} clients, p99 {peak['p99_ms']:.2f} ms", src),
        tile(f"{top['throughput_rps']:,.0f}/s", f"{top['replicas']} replicas on {top['replicas']} GPUs, {top['failed']} failed{other}", src),
        tile(f"{crash['inject_to_ready_ms'] / 1e3:.2f} s", f"crash (SIGKILL) to ready again; {crash['failed_requests']} requests failed", src),
        tile(f"{hang['inject_to_ready_ms'] / 1e3:.2f} s", f"hang (SIGSTOP) to ready again; {hang['failed_requests']} requests failed", src),
        tile(f"{over['failed_requests']}", f"failed requests when 1 of {gpu['failover']['replicas']} replicas is killed ({gpu['failover']['requests']:,} sent)", src),
    ]
    runs = [("policy_gpu", gpu), ("policy_cpu", cpu), ("vla_gpu", vla)]
    parts = [f"""<h1>Policy serving on a GPU cluster: latency, monitoring, recovery</h1>
<p class="lead">A trained robot policy runs behind an HTTP server with a health and a readiness endpoint.
A load generator, a GPU monitor and a supervisor with fault injection measure it inside Slurm jobs.
Each number on this page comes from a results file that a named Slurm job wrote.</p>
<div class="tiles">{''.join(tiles)}</div>
<p class="note">This is a research cluster run on one node, not a production service. Section "Limits" says what was not tested.</p>

<h2>1. Scope of the deployment</h2>
<ul>
<li><b>Model 1:</b> the actor of the SO-101 pick-and-place vision policy ({gpu['model']['parameters']:,} weights), trained in this repository with PPO.
One request holds {gpu['model']['request_bytes']:,} bytes (33 state values and a 16 x 16 camera image). The answer holds 6 joint commands.</li>
<li><b>Model 2:</b> {('the openpi checkpoint <code>pi05_libero</code>, a vision-language-action model that this repository evaluated on LIBERO. One request holds ' + format(vla['model']['request_bytes'], ',') + ' bytes (two 224 x 224 images, state, prompt).') if vla else 'not run.'}</li>
<li><b>Server:</b> one event loop for the sockets, one worker thread that owns the model, dynamic batching, endpoints
<code>/healthz</code>, <code>/readyz</code>, <code>/metrics</code>, <code>/act</code>. It listens on the loopback interface only.</li>
<li><b>Supervisor:</b> one for each replica. It sees a crash (the process ends) and a hang (the process lives, three probes fail), and starts the replica again with a back-off.</li>
<li><b>Monitor:</b> GPU utilization, memory, power and temperature, the process state, and a scrape of <code>/metrics</code>, as time series.</li>
<li><b>Replicas:</b> one server process for each GPU, pinned with <code>CUDA_VISIBLE_DEVICES</code>. The clients do the load balancing and the failover.</li>
</ul>
{md_table_to_html(scope_table(runs))}

<h2>2. Latency and throughput</h2>
<p>Closed-loop load: each client sends its next request when the last answer is there. Without batching one replica
stops at {flat['throughput_rps']:,.0f} requests per second and the latency grows with the queue. With dynamic batching
the same replica reaches {peak['throughput_rps']:,.0f} requests per second at {peak['clients']} clients.
The batch adds no wait: it holds only the requests that came while the last forward pass ran.</p>
{figure(figs['capacity'], 'Throughput and latency of one replica against the number of clients. Solid: one H200 GPU. Dashed: CPU node. Grey: one request for each forward pass. Blue: dynamic batching.')}
{figure(figs['distribution'], 'Latency distribution on the GPU for each client count. A steep line means a narrow distribution.')}
{md_table_to_html(sweep_table(gpu))}
<p class="note">The GPU is not the limit for this small model: its utilization stays below
{max(r['gpu_mean'].get('0', {}).get('utilization_pct', 0) for r in gpu['sweep']):.0f} %.
The probable limit is the Python code of the server: one event loop thread and one worker thread{('. The server process uses ' + format(peak.get('server_cpu_pct', {}).get('0', 0), '.0f') + ' % of one CPU core at the highest load') if peak.get('server_cpu_pct') else ''}.</p>

<h2>3. The failure test</h2>
<p>{gpu['fault']['clients']} clients send at {gpu['fault']['hz']:.0f} Hz, the rate of a robot control loop. The job sends two signals to its own server process.
<b>SIGKILL</b> is a crash. <b>SIGSTOP</b> is a hang: the process stays alive and does not answer, so only the readiness probe can find it.
A request fails when it has no answer after {gpu['fault']['deadline_ms']:.0f} ms. No client is started again: each one retries by itself.</p>
{figure(figs['recovery'], 'One replica, GPU run. Top: answered and failed requests for each 0.1 s. Middle: slowest answer. Bottom: process state and the scrape of /metrics. The hang shows as a live process that does not answer.')}
{md_table_to_html(fault_table([(label, run, name) for label, run in runs for name in ('fault', 'failover')]))}
<p>With two replicas and failover in the client, the same crash costs {over['failed_attempts']} failed attempts and
<b class="good">{over['failed_requests']} failed requests</b>. The slowest answer in that window took {over['max_latency_ms_in_window']:.0f} ms.
The killed replica is ready again after {over['inject_to_ready_ms'] / 1e3:.2f} s and takes its clients back.</p>
{figure(figs['failover'], 'Two replicas on two GPUs. The clients of replica 0 move to replica 1 at the crash and return when replica 0 is ready again.')}

<h2>4. GPU monitoring</h2>
{figure(figs['gpu'], 'GPU time series of the whole policy job, four H200 GPUs. Thin grey lines: start of each stage. Black: signals to the server process. Green: ready again. The scale stage loads one more GPU with each replica.')}

<h2>5. Scale: one replica for each GPU</h2>
{figure(figs['scaling'], 'Throughput against the number of replicas. Dashed: linear growth from the one-replica number.')}
{md_table_to_html(scale_table(runs))}
{('<p>The same script ran two times on the same node. The numbers of the two runs:</p>' + md_table_to_html(repeat_table(gpu, first)) + '<p class="note">The throughput of several replicas differs between the two runs. ' + uneven(gpu) + 'Read the speedup as "near linear", not as an exact factor.</p>') if first else ''}
"""]
    if vla:
        v1 = rows(vla, "no_batching")[0]
        vf = vla.get("failover")
        text = f"""<h2>6. The large model: pi05_libero</h2>
<p>The same server, supervisor, monitor and load generator serve the openpi policy. Here the GPU is the limit.
One replica answers one client with a median of {v1['p50_ms']:.0f} ms (p99 {v1['p99_ms']:.0f} ms) for one action chunk.
The first start took {vla['startup']['cold_start_to_ready_s']:.0f} s from process start to ready, so only a second replica can hide a crash from the clients.</p>
{figure(figs['vla_latency'], 'Latency of pi05_libero on one H200 GPU, one replica, for 1, 2 and 4 clients. The requests wait in a queue, so the latency grows with the number of clients.')}
{md_table_to_html(sweep_table(vla))}"""
        if vf and vf["injections"]:
            vi = vf["injections"][0]
            text += f"""
<p>Failover with {vf['replicas']} replicas: {vf['clients']} clients at {vf['hz']:.0f} Hz, SIGKILL to replica 0.
<b class="{'good' if vi['failed_requests'] == 0 else 'bad'}">{vi['failed_requests']} of {vf['requests']:,} requests failed</b>, {vi['failed_attempts']} attempts failed.
The killed replica needed {vi.get('inject_to_ready_ms', 0) / 1e3:.1f} s to be ready again.</p>
{figure(figs['vla_failover'], 'pi05_libero, two replicas on two GPUs. One replica carries all clients while the other one loads the model again.')}"""
        text += figure(figs["vla_gpu"], "GPU time series of the pi05_libero job. Memory shows each model load. Black: SIGKILL to replica 0. Green: ready again.")
        parts.append(text)
    parts.append(f"""<h2>{7 if vla else 6}. Limits</h2>
<ul>
<li>One node for each run. No test with several nodes, no network between client and server: all traffic is on the loopback interface.</li>
<li>No rolling update, no autoscaling, no load balancer process: the clients hold the list of replicas.</li>
<li>Synthetic requests. No real user traffic, and no real robot. The pi05_libero requests hold random images, so the run measures time, not task success.</li>
<li>Closed-loop load hides queue time that an open arrival process would show. Read the latency numbers as "at this number of clients".</li>
<li>Each number is one run of some seconds on a shared research cluster. The GPU script ran two times; there are no more repeats and no confidence intervals.</li>
<li>The faults are a process crash and a process hang. Not tested: GPU errors, a full disk, a lost node, a slow network, bad weights.</li>
<li>No TLS and no authentication. The server is safe only on the loopback interface.</li>
</ul>

<h2>{8 if vla else 7}. Reproduce</h2>
<pre>tools/submit.sh slurms/serving_reliability.sh        # policy on the GPUs of one node
tools/submit.sh slurms/serving_reliability_cpu.sh    # the same pipeline on a CPU node
tools/submit.sh slurms/serving_reliability_vla.sh    # pi05_libero, one replica for each GPU
pixi run --frozen -e pora python -m integrations.serving_reliability.report   # figures, tables, this page</pre>
<p class="note">Code, tests and the results files: <code>integrations/serving_reliability/</code>. Page built from
{', '.join(f"{label}.json (Slurm {run['meta']['slurm_job']}, {run['meta']['date'][:10]})" for label, run in runs if run)}.</p>""")
    document = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
                f'content="width=device-width,initial-scale=1"><title>Policy serving: latency, monitoring, recovery</title>'
                f"<style>{CSS}</style></head><body><main>{''.join(parts)}</main></body></html>")
    (HERE / "portfolio.html").write_text(document)


def main():
    gpu, cpu, vla, first = load("policy_gpu"), load("policy_cpu"), load("vla_gpu"), load("policy_gpu_run1")
    if not gpu:
        raise SystemExit("results/policy_gpu.json is missing")
    figs = {"capacity": fig_capacity(gpu, cpu), "distribution": fig_distribution(gpu),
            "recovery": fig_recovery(gpu, "03_recovery_timeline.png", "Crash and hang of the only replica, GPU run"),
            "gpu": fig_gpu_series(gpu, "04_gpu_timeseries.png", "GPUs during the policy job"),
            "scaling": fig_scaling(gpu, cpu, vla),
            "failover": fig_failover(gpu, "06_failover.png", "Crash of one of two replicas, clients with failover", 0.1)}
    if vla:
        figs["vla_latency"] = fig_vla_latency(vla)
        figs["vla_gpu"] = fig_gpu_series(vla, "08_vla_gpu_timeseries.png", "GPUs during the pi05_libero job",
                                         stage_names=("failover",))
        if vla.get("failover"):
            figs["vla_failover"] = fig_failover(vla, "09_vla_failover.png",
                                                "pi05_libero: crash of one of two replicas", 1.0)
    summary(gpu, cpu, vla, first)
    page(gpu, cpu, vla, figs, first)
    print(f"[report] {len(figs)} figures, results/summary.md, portfolio.html "
          f"({(HERE / 'portfolio.html').stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
