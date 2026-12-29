"""Collect one run of the SageVLA-A2 lesson into results/summary.json, tables and figures (ours).

    python -m vla.sagevla_a2.report --run $SVLA/runs/main --out vla/sagevla_a2/results

Reads: demos/demos.json and heldout/demos.json (collection), the LeRobot meta/conversion.json, logs/train.log
(the log lines of upstream lerobot_train.py), openloop/*/metrics.json (upstream tests/openloop_sagevla_a2.py),
eval/shard_*.json (closed loop), gpu_util_*.csv (nvidia-smi every 30 s). The success rule, the outcome buckets
and the Wilson interval come from vla/nemotron_vla (read only); its results/summary.json gives the comparison rows.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import re
import sys

import numpy as np

from vla.nemotron_vla import data
from vla.nemotron_vla import pins as nv
from vla.nemotron_vla.report import BLUE, GRID, GRID_DARK, INK, INK2, ORANGE, outcomes

from . import pins

REPO = pins.REPO
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def load(path: pathlib.Path):
    return json.loads(path.read_text()) if path.is_file() else None


def per_goal(records: list[dict]) -> dict:
    """Success for each goal and in total, with the 95 % Wilson interval (vla/nemotron_vla so101_sim.summarize)."""
    out = {}
    for g in [*nv.SO101_GOALS, "all"]:
        rs = records if g == "all" else [r for r in records if r["goal"] == g]
        k = sum(bool(r["success"]) for r in rs)
        out[g] = {"episodes": len(rs), "success": k, "rate": k / max(1, len(rs)), "wilson95": data.wilson(k, len(rs)),
                  "nearest_is_goal": sum(r["nearest"] == r["goal"] for r in rs)}
    return out


def train_log(path: pathlib.Path, log_freq: int) -> dict | None:
    """Loss terms of each log line of lerobot_train.py. The step of line n is n * log_freq (the log rounds it)."""
    if not path.is_file():
        return None
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        line = ANSI.sub("", line)
        if "iters/s" not in line or "step:" not in line:
            continue
        row = {"step": (len(rows) + 1) * log_freq}
        m = re.search(r"([0-9.]+) iters/s", line)
        row["iters_per_s"] = float(m.group(1)) if m else None
        for key, value in re.findall(r"\b(loss[a-z_]*|grad_norm|grdn|lr|update_s|updt_s|dataloading_s|data_s):([-0-9.e+]+)",
                                     line):
            row[key] = float(value)
        rows.append(row)
    if not rows:
        return None
    last = rows[-max(1, len(rows) // 10):]
    return {"log_freq": log_freq, "lines": len(rows), "rows": rows,
            "first": rows[0], "last_10pct_mean": {k: float(np.mean([r[k] for r in last if r.get(k) is not None]))
                                                  for k in rows[0] if k != "step" and rows[0].get(k) is not None}}


def gpu_util(run: pathlib.Path) -> dict:
    """Mean utilization and peak memory of each GPU, for each job (file gpu_util_JOB.csv)."""
    out = {}
    for path in sorted(run.glob("gpu_util_*.csv")):
        util: dict[str, list[float]] = {}
        mem: dict[str, list[float]] = {}
        for row in csv.reader(path.read_text().splitlines()):
            if len(row) < 4:
                continue
            try:
                gpu, u, m = row[1].strip(), float(row[2].split()[0]), float(row[3].split()[0])
            except (ValueError, IndexError):
                continue
            util.setdefault(gpu, []).append(u)
            mem.setdefault(gpu, []).append(m)
        out[path.stem.removeprefix("gpu_util_")] = {
            g: {"samples": len(v), "mean_util_pct": round(float(np.mean(v)), 1), "max_mem_gib": round(max(mem[g]) / 1024, 1)}
            for g, v in util.items()}
    return out


def latency(records: list[dict]) -> dict:
    s = np.asarray([x for r in records for x in r.get("chunk_seconds", [])], np.float64)
    if not s.size:
        return {}
    return {"chunks": int(s.size), "mean_ms": round(1000 * float(s.mean()), 1),
            "median_ms": round(1000 * float(np.median(s)), 1), "p90_ms": round(1000 * float(np.percentile(s, 90)), 1),
            "max_ms": round(1000 * float(s.max()), 1)}


def evaluation(folder: pathlib.Path) -> tuple[dict, dict, dict, dict]:
    shards = [load(p) for p in sorted(folder.glob("shard_*.json"))]
    records = [r for s in shards if s for r in s["episodes"]]
    server = shards[0]["server"] if shards and shards[0] else {}
    ev, out, lat = {}, {}, {}
    for mode in sorted({r["reasoning"] for r in records}):
        for set_name in ("train", "paraphrase"):
            rs = [r for r in records if r["reasoning"] == mode and r["set"] == set_name]
            if not rs:
                continue
            ev.setdefault(mode, {})[set_name] = per_goal(rs)
            out.setdefault(mode, {})[set_name] = outcomes(rs)
            lat.setdefault(mode, {})[set_name] = latency(rs)
    return ev, out, lat, {"episodes": len(records), "server": server,
                          "texts": {m: sorted({t for r in records if r["reasoning"] == m for t in r.get("texts_distinct", [])})[:12]
                                    for m in {r["reasoning"] for r in records}}}


def figures(s: dict, fig_dir: pathlib.Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []

    def style(ax, title, xlabel):
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.set_xlabel(xlabel, fontsize=9, color=INK2)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8, colors=INK2)

    rows = [(f"SageVLA-A2 fine-tuned, reasoning {m}, {k}", o) for m, sets in s.get("outcomes", {}).items() for k, o in sets.items()]
    rows += [(f"SageVLA-A2 base zero-shot, {k}", o)
             for m, sets in s.get("base_zero_shot", {}).get("outcomes", {}).items() for k, o in sets.items()]
    rows += [(f"Nemotron-VLA {v.removeprefix('so101_').replace('_', ' ')}, {k}", o)
             for v, sets in s.get("nemotron_vla", {}).get("so101_outcomes", {}).items() for k, o in sets.items()]
    if rows:
        fig, ax = plt.subplots(figsize=(8.0, 1.0 + 0.42 * len(rows)), dpi=150)
        parts = (("named_goal", "at the named goal", BLUE), ("other_goal", "at the other goal", ORANGE),
                 ("elsewhere", "elsewhere (not lifted, or far from both goals)", GRID_DARK))
        for y, (_, o) in enumerate(rows):
            left = 0.0
            for key, _, color in parts:
                w = o[key] / max(1, o["episodes"])
                if w > 0:
                    ax.barh(y, w, left=left, height=0.7, color=color, edgecolor="white", linewidth=2)
                    if w >= 0.08:
                        ax.text(left + w / 2, y, str(o[key]), ha="center", va="center", fontsize=8,
                                color="white" if color != GRID_DARK else INK)
                left += w
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        n_eps = sorted({o["episodes"] for _, o in rows})
        style(ax, f"SO-101 in CPU MuJoCo: where the cube ends after 6 s\n"
                  f"({'/'.join(map(str, n_eps))} episodes a row; at a goal = within 5 cm)\n"
                  "Only the instruction names the goal", "share of episodes")
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts]
        fig.legend(handles, [n for _, n, _ in parts], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
                   frameon=False, fontsize=7.5)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(fig_dir / "so101_outcomes.png")
        plt.close(fig)
        made.append("figures/so101_outcomes.png")
    t = s.get("train")
    if t and t.get("rows"):
        keys = [k for k in ("loss_action", "loss_fast", "loss_text", "loss_future", "loss") if k in t["rows"][0]]
        fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=150)
        for key, color in zip(keys, (BLUE, ORANGE, "#00b894", "#f2a600", INK2)):
            steps = [r["step"] for r in t["rows"] if r.get(key) is not None]
            vals = [r[key] for r in t["rows"] if r.get(key) is not None]
            if vals and max(vals) > 0:
                ax.plot(steps, vals, color=color, linewidth=1.6, label=key)
        ax.set_yscale("log")
        ax.legend(fontsize=7, frameon=False)
        style(ax, "Fine-tuning losses of SageVLA-A2 on the SO-101 demonstrations (mean over each log window)",
              "training step")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        fig.tight_layout()
        fig.savefig(fig_dir / "train_loss.png")
        plt.close(fig)
        made.append("figures/train_loss.png")
    return made


def table(s: dict) -> str:
    lines = ["| model | reasoning | instructions | left | right | all | 95 % Wilson | nearest is goal | other goal | "
             "median ms per chunk (shared GPU) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for mode, sets in s.get("eval_so101", {}).items():
        for set_name, g in sets.items():
            o = s["outcomes"][mode][set_name]
            lat = s["latency"][mode][set_name].get("median_ms", "")
            lines.append(f"| SageVLA-A2 fine-tuned | {mode} | {set_name} | {g['left']['success']}/{g['left']['episodes']} | "
                         f"{g['right']['success']}/{g['right']['episodes']} | {g['all']['success']}/{g['all']['episodes']} | "
                         f"{g['all']['wilson95'][0]:.2f} to {g['all']['wilson95'][1]:.2f} | {g['all']['nearest_is_goal']} | "
                         f"{o['other_goal']} | {lat} |")
    b = s.get("base_zero_shot", {})
    for mode, sets in b.get("eval_so101", {}).items():
        for set_name, g in sets.items():
            o = b["outcomes"][mode][set_name]
            lat = b["latency"][mode][set_name].get("median_ms", "")
            lines.append(f"| SageVLA-A2 base, zero-shot | {mode} | {set_name} | {g['left']['success']}/{g['left']['episodes']} | "
                         f"{g['right']['success']}/{g['right']['episodes']} | {g['all']['success']}/{g['all']['episodes']} | "
                         f"{g['all']['wilson95'][0]:.2f} to {g['all']['wilson95'][1]:.2f} | {g['all']['nearest_is_goal']} | "
                         f"{o['other_goal']} | {lat} |")
    nemo = s.get("nemotron_vla", {})
    for variant, sets in nemo.get("eval_so101", {}).items():
        for set_name, g in sets.items():
            o = nemo["so101_outcomes"][variant][set_name]
            lines.append(f"| Nemotron-VLA {variant.removeprefix('so101_')} | - | {set_name} | {g['left']['success']}/20 | "
                         f"{g['right']['success']}/20 | {g['all']['success']}/{g['all']['episodes']} | "
                         f"{g['all']['wilson95'][0]:.2f} to {g['all']['wilson95'][1]:.2f} | {g['all']['nearest_is_goal']} | "
                         f"{o['other_goal']} | - |")
    return "\n".join(lines) + "\n"


def bench(run: pathlib.Path) -> dict:
    """bench.py results: one model alone on one GPU (latency), and the float16 - bfloat16 action difference."""
    out = {}
    for p in sorted((run / "bench").glob("*.json")):
        d = load(p)
        if not d:
            continue
        if p.stem == "fp16_vs_bf16":
            out[p.stem] = d
        else:
            out[p.stem] = {k: d.get(k) for k in ("dtype", "info", "load_seconds", "gpu_max_memory_gb", "host_peak_rss_gb")}
            out[p.stem]["modes"] = {m: {k: v for k, v in r.items() if k != "texts"} for m, r in d["modes"].items()}
    return out


def bench_table(b: dict) -> str:
    lines = ["| run | float type | reasoning | first chunk (ms) | median (ms) | p90 (ms) | GPU memory (GB) |",
             "|---|---|---|---|---|---|---|"]
    for name, r in b.items():
        if name == "fp16_vs_bf16":
            continue
        for mode, m in r["modes"].items():
            lines.append(f"| {name} | {r['dtype']} | {mode} | {m['first_chunk_ms']} | {m['median_ms']} | {m['p90_ms']} | "
                         f"{r['gpu_max_memory_gb']} |")
    for mode, d in b.get("fp16_vs_bf16", {}).get("modes", {}).items():
        lines.append(f"\nfloat16 against bfloat16, mode {mode}: max |difference| {d['max_abs_rad']} rad, mean "
                     f"{d['mean_abs_rad']} rad over {d['chunks']} chunks; latency ratio {d['latency_ratio_b_over_a']}")
    return "\n".join(lines) + "\n"


def throughput(train: dict | None, plan: dict | None) -> dict | None:
    """Samples per second of the fine-tune: global batch / (update time + data time), median over the log lines
    after the first 10 % (each log line averages log_freq steps)."""
    if not train or not plan:
        return None
    rows = train["rows"][max(1, len(train["rows"]) // 10):] or train["rows"]
    step_s = [r["updt_s"] + r.get("data_s", 0.0) for r in rows if r.get("updt_s") is not None]
    if not step_s:
        return None
    med = float(np.median(step_s))
    return {"global_batch": plan["global_batch"], "step_s_median": round(med, 3),
            "samples_per_s": round(plan["global_batch"] / med, 2), "log_lines": len(step_s)}


def probe_table(probe: dict | None, train: dict | None) -> str:
    """GPU memory and throughput of each batch size of the probe stage, and of the fine-tune itself."""
    if not probe:
        return ""
    lines = ["| batch per GPU | global batch | s per step | samples/s | peak GPU memory (GiB) | share of the GPU memory | "
             "ended well |", "|---|---|---|---|---|---|---|"]
    for r in probe["runs"]:
        share = f"{100 * r['peak_fraction']:.0f} %" if r["peak_fraction"] is not None else "-"
        lines.append(f"| {r['batch_per_gpu']} | {r['global_batch']} | {r['step_s_median']} | {r['samples_per_s']} | "
                     f"{r['peak_gib']} of {r['total_gib']} | {share} | {'yes' if r['ok'] else 'no'} |")
    lines.append(f"\nChoice: batch {probe['choice']['batch_per_gpu']} per GPU ({probe['choice']['reason']}).")
    if train:
        lines.append(f"Fine-tune: {train['samples_per_s']} samples/s ({train['step_s_median']} s per step of "
                     f"{train['global_batch']} samples, median of {train['log_lines']} log lines).")
    return "\n".join(lines) + "\n"


def videos(run: pathlib.Path, out: pathlib.Path) -> list[str]:
    """One mp4 (side camera, 50 fps) for each recorded episode: evaluate.py records the first 2 of each shard."""
    import imageio.v2 as imageio

    vid_dir = out / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for folder, model in (("eval", "ft"), ("eval_base", "base")):
        for f in sorted((run / folder).glob("shard_*.frames.npz")):
            shard = load(f.with_name(f.name.replace(".frames.npz", ".json"))) or {"episodes": []}
            result = {f"{e['reasoning']}_{e['set']}_{e['goal']}_{e['episode']}": e for e in shard["episodes"]}
            with np.load(f) as z:
                for k in z.files:
                    e = result.get(k.removesuffix("_side"))
                    tag = "success" if e and e["success"] else "fail"
                    name = f"{model}_{k}_{tag}.mp4"
                    imageio.mimwrite(vid_dir / name, list(z[k]), fps=50, macro_block_size=8)
                    made.append(f"videos/{name}")
    return made


def public(obj, prefixes: list[tuple[str, str]] | None = None):
    """The same structure with local path prefixes replaced: $IMV_DATA for the data folder, ~ for the home folder.
    summary.json goes into the public repository and onto Hugging Face."""
    if prefixes is None:
        root = {str(pins.ROOT), str(pins.ROOT.resolve())}      # $SAGEVLA_A2_ROOT can be outside $IMV_DATA
        data = {str(pathlib.Path.home() / "imv_data")}
        if os.environ.get("IMV_DATA"):
            data |= {os.environ["IMV_DATA"].rstrip("/"), str(pathlib.Path(os.environ["IMV_DATA"]).resolve())}
        home = {str(pathlib.Path.home()), str(pathlib.Path.home().resolve())}
        prefixes = sorted([(r, "$IMV_DATA/sagevla_a2") for r in root] + [(d, "$IMV_DATA") for d in data]
                          + [(str(REPO), "."), (str(REPO.resolve()), ".")]
                          + [(h, "~") for h in home], key=lambda x: -len(x[0]))
    if isinstance(obj, dict):
        return {k: public(v, prefixes) for k, v in obj.items()}
    if isinstance(obj, list):
        return [public(v, prefixes) for v in obj]
    if isinstance(obj, str):
        for old, new in prefixes:
            obj = obj.replace(old, new)
    return obj


def joint_errors(folder: pathlib.Path) -> dict:
    """Root mean squared error of each joint target (rad) over the saved chunks of the open-loop test, and the
    standard deviation of the expert targets. A joint whose error is near the spread of its targets is not predicted."""
    files = sorted(folder.glob("actions_ep*.npz"))
    if not files:
        return {}
    gt = np.concatenate([np.load(f)["ground_truth"] for f in files])
    pred = np.concatenate([np.load(f)["prediction"] for f in files])
    return {"rms_rad_per_joint": [round(float(x), 3) for x in np.sqrt(((gt - pred) ** 2).mean(0))],
            "target_std_rad_per_joint": [round(float(x), 3) for x in gt.std(0)]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    run, out = args.run, args.out
    out.mkdir(parents=True, exist_ok=True)

    s: dict = {"pins": {"upstream": pins.UPSTREAM_URL, "commit": pins.UPSTREAM_COMMIT,
                        "hf": {k: {"repo": v["repo"], "revision": v["revision"], "license": v["license"]}
                               for k, v in pins.HF.items()},
                        "train": pins.TRAIN, "execute_steps": pins.EXECUTE_STEPS, "action_mode": pins.ACTION_MODE}}
    for name in ("demos", "heldout"):
        d = load(run / name / "demos.json")
        if d:
            s[f"collect_{name}"] = {k: d.get(k) for k in ("per_goal", "first", "workers", "seconds", "success", "steps",
                                                         "compare")}
            s[f"collect_{name}"]["episodes"] = len(d["episodes"])
    for p in sorted(pins.LEROBOT_HOME.glob("v30/*/meta/conversion.json")):
        if (run.name == "smoke") != ("smoke" in p.parent.parent.name):   # the data sets of this run only
            continue
        s.setdefault("convert", {})[p.parent.parent.name] = {k: v for k, v in load(p).items() if k != "episodes_map"}
    s["train_plan"] = load(run / "train_plan.json")
    s["probe"] = load(run / "probe" / "probe.json")
    log_freq = (s["train_plan"] or {}).get("log_freq") or (1 if run.name == "smoke" else pins.TRAIN["log_freq"])
    s["train"] = train_log(run / "logs" / "train.log", log_freq)
    s["train_throughput"] = throughput(s["train"], s["train_plan"])
    s["openloop"] = {p.parent.name: {k: v for k, v in load(p).items() if k in ("num_chunks", "Average_MSE", "MSE",
                                                                              "seconds_per_chunk")}
                     for p in sorted((run / "openloop").glob("*/metrics.json"))}
    for name, ol in s["openloop"].items():
        ol.update(joint_errors(run / "openloop" / name))
    s["eval_so101"], s["outcomes"], s["latency"], s["eval_meta"] = evaluation(run / "eval")
    base = evaluation(run / "eval_base")
    s["base_zero_shot"] = {"eval_so101": base[0], "outcomes": base[1], "latency": base[2], "eval_meta": base[3]}
    s["gpu_util"] = gpu_util(run)
    s["bench"] = bench(run)
    nemo = load(REPO / "vla" / "nemotron_vla" / "results" / "summary.json") or {}
    s["nemotron_vla"] = {k: nemo.get(k) for k in ("eval_so101", "so101_outcomes") if nemo.get(k)}
    s["figures"] = figures(s, out / "figures")
    s["videos"] = videos(run, out)
    s = public(s)
    (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    text = table(s) + "\n" + bench_table(s["bench"]) + "\n" + probe_table(s["probe"], s["train_throughput"])
    (out / "table.md").write_text(text)
    print(text)
    for name, ol in s["openloop"].items():
        print(f"[report] open loop {name}: MSE {ol.get('Average_MSE')}, {1000 * ol.get('seconds_per_chunk', 0):.0f} ms per chunk")
    for job, gpus in s["gpu_util"].items():
        print(f"[report] job {job} GPU use: " + ", ".join(f"{g}: {v['mean_util_pct']} % ({v['max_mem_gib']} GiB)"
                                                       for g, v in gpus.items()))
    print(f"[report] wrote {out / 'summary.json'}, {out / 'table.md'}, {s['figures']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
