# SPDX-License-Identifier: Apache-2.0
"""Profile a few steps of a PyTorch training loop, on any accelerator that torch.profiler supports.

In a training loop:

    from shared.torch_profile import StepProfiler

    prof = StepProfiler(out_dir / "profile", enabled=args.profile)
    for batch in loader:
        with prof.region("forward"):
            loss = model(batch)
        ...
        prof.step()                      # at the end of each step
    prof.close()

The profiler skips `wait` steps, warms up for `warmup` steps and records `active` steps. Then it writes three files
and turns itself off, so the rest of the run has no profiler cost:

    trace_rank0.json.gz    the timeline; open it in https://ui.perfetto.dev
    ops_rank0.txt          the operators with the most device time
    summary_rank0.json     device busy share, time of each region, device idle time inside each region

Keep evaluation out of the window: choose wait + warmup + active smaller than the steps before the first evaluation.
With enabled=False every method does nothing. Summary of a trace that exists (standard library only):

    python shared/torch_profile.py RUN/profile/trace_rank0.json.gz

The loop code is the same for each device. Only the activity differs: CUDA for NVIDIA and AMD, XPU for Intel,
PrivateUse1 for a backend outside the PyTorch tree, such as IBM Spyre. Source of the PrivateUse1 path:
https://pytorch.org/blog/pytorch-profiler-integration-with-spyre/
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import os
import pathlib
import time

DEVICE_CATS = {"kernel": "kernel", "gpu_memcpy": "copy", "gpu_memset": "copy"}
STEP = "ProfilerStep#"


# ------------------------------------------------------------------------------------------------ trace arithmetic

def union(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sorted, disjoint intervals that cover the same time as `spans`."""
    out: list[tuple[float, float]] = []
    for a, b in sorted(s for s in spans if s[1] > s[0]):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def total(spans: list[tuple[float, float]]) -> float:
    return sum(b - a for a, b in spans)


def overlap(x: list[tuple[float, float]], y: list[tuple[float, float]]) -> float:
    """Common time of two lists of disjoint, sorted intervals."""
    i = j = 0
    t = 0.0
    while i < len(x) and j < len(y):
        t += max(0.0, min(x[i][1], y[j][1]) - max(x[i][0], y[j][0]))
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return t


def summarize(trace: dict) -> dict:
    """Busy share of each device and time of each region inside the recorded steps of a Chrome trace.

    The window runs from the start of the first recorded step to the end of the last one, on the CPU clock.
    `idle_ms` of a region is the time in which the CPU is inside the region and the device has no work.
    Nested regions count their common time in each of them.
    """
    ev = [e for e in trace["traceEvents"] if e.get("ph") == "X" and "dur" in e]
    notes = [e for e in ev if e.get("cat") == "user_annotation"]
    steps = [e for e in notes if e["name"].startswith(STEP)]
    if not steps:
        raise ValueError("the trace holds no profiler step: call step() at the end of each training step")
    t0 = min(e["ts"] for e in steps)
    t1 = max(e["ts"] + e["dur"] for e in steps)

    def span(e: dict) -> tuple[float, float]:
        return max(t0, e["ts"]), min(t1, e["ts"] + e["dur"])

    work: dict[str, dict[str, list]] = {}
    for e in ev:
        kind = DEVICE_CATS.get(e.get("cat", ""))
        if kind:
            dev = str(e.get("args", {}).get("device", e.get("pid")))
            work.setdefault(dev, {"kernel": [], "copy": []})[kind].append(span(e))
    window = t1 - t0
    devices, busy_all = {}, []
    for dev, w in sorted(work.items()):
        busy = union(w["kernel"] + w["copy"])
        busy_all += busy
        devices[dev] = {"busy": total(busy) / window, "kernel": total(union(w["kernel"])) / window,
                        "copy": total(union(w["copy"])) / window}
    busy_all = union(busy_all)
    regions: dict[str, list] = {}
    for e in notes:
        if not e["name"].startswith(STEP):
            regions.setdefault(e["name"], []).append(span(e))
    n = len(steps)
    out_regions = {}
    for name, spans in regions.items():
        u = union(spans)
        if u:
            out_regions[name] = {"ms_per_step": total(u) / n / 1e3,
                                 "idle_ms_per_step": (total(u) - overlap(u, busy_all)) / n / 1e3 if devices else None}
    return {"steps": n, "step_ms": window / n / 1e3, "devices": devices,
            "regions": dict(sorted(out_regions.items(), key=lambda kv: -kv[1]["ms_per_step"]))}


def load_trace(path: pathlib.Path) -> dict:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        return json.load(f)


def to_text(s: dict) -> str:
    lines = [f"{s['steps']} steps, {s['step_ms']:.2f} ms per step"]
    if s.get("peak_memory_gib") is not None:
        lines[0] += f", peak memory {s['peak_memory_gib']:.2f} GiB"
    for dev, d in s["devices"].items():
        lines.append(f"device {dev}: busy {d['busy']:.1%} (kernels {d['kernel']:.1%}, copies {d['copy']:.1%})")
    if not s["devices"]:
        lines.append("no device events: a CPU run, or the driver did not let the profiler read the device")
    if s["regions"]:
        lines.append(f"{'region':<28}{'ms/step':>10}{'device idle ms/step':>22}")
        for name, r in s["regions"].items():
            idle = "-" if r["idle_ms_per_step"] is None else f"{r['idle_ms_per_step']:.2f}"
            lines.append(f"{name[:27]:<28}{r['ms_per_step']:>10.2f}{idle:>22}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------- the profiler

def activities() -> list:
    """CPU plus the activity of each accelerator that is present."""
    import torch
    from torch.profiler import ProfilerActivity, supported_activities

    found = supported_activities()
    acts = [ProfilerActivity.CPU]
    if ProfilerActivity.CUDA in found and torch.cuda.is_available():
        acts.append(ProfilerActivity.CUDA)
    if ProfilerActivity.XPU in found and torch.xpu.is_available():
        acts.append(ProfilerActivity.XPU)
    if ProfilerActivity.PrivateUse1 in found:          # present only when such a backend is registered
        acts.append(ProfilerActivity.PrivateUse1)
    return acts


class StepProfiler:
    """torch.profiler with a step window, named regions and a summary. See the text at the top of this file."""

    def __init__(self, out: pathlib.Path | str, enabled: bool = True, wait: int = 5, warmup: int = 2,
                 active: int = 6, record_shapes: bool = False, with_stack: bool = False, row_limit: int = 25):
        self.out, self.row_limit = pathlib.Path(out), row_limit
        self.summary: dict | None = None
        self.need = wait + warmup + active
        self._steps = 0
        self._prof = None
        self._closed = not enabled
        if enabled:
            from torch.profiler import profile, schedule

            self.rank = int(os.environ.get("RANK", 0))
            self._prof = profile(activities=activities(), record_shapes=record_shapes, with_stack=with_stack,
                                 schedule=schedule(wait=wait, warmup=warmup, active=active, repeat=1),
                                 on_trace_ready=self._save)
            self._prof.start()

    def region(self, name: str):
        """A named block on the timeline. It costs nothing after the window and with enabled=False."""
        if self._prof is None:
            return contextlib.nullcontext()
        from torch.profiler import record_function

        return record_function(name)

    def step(self) -> None:
        if self._prof is None:
            return
        self._prof.step()
        self._steps += 1
        if self._steps >= self.need:
            self._stop()

    def _stop(self) -> None:
        prof, self._prof = self._prof, None
        prof.stop()

    def close(self) -> None:
        """End the profiler. A run that is shorter than the window gets a message, not a partial result."""
        if self._closed:
            return
        self._closed = True
        if self._prof is not None:
            self._prof.on_trace_ready = None
            self._stop()
        if self.summary is None:
            print(f"[profile] no result: the run had {self._steps} steps, the window needs {self.need}", flush=True)

    def __enter__(self) -> "StepProfiler":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _save(self, prof) -> None:
        import torch

        t0 = time.time()
        self.out.mkdir(parents=True, exist_ok=True)
        trace = self.out / f"trace_rank{self.rank}.json.gz"
        prof.export_chrome_trace(str(trace))
        key = "self_device_time_total" if len(prof.activities) > 1 else "self_cpu_time_total"
        (self.out / f"ops_rank{self.rank}.txt").write_text(
            prof.key_averages().table(sort_by=key, row_limit=self.row_limit) + "\n")
        s = summarize(load_trace(trace))
        s["activities"] = [a.name for a in prof.activities]
        s["torch"] = torch.__version__
        s["peak_memory_gib"] = None                    # peak since the start of the run or the last reset
        if torch.cuda.is_available():
            s["device_name"] = torch.cuda.get_device_name()
            s["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
        s["save_s"] = round(time.time() - t0, 1)          # the loop waits for this once
        self.summary = s
        (self.out / f"summary_rank{self.rank}.json").write_text(json.dumps(s, indent=1) + "\n")
        print(f"[profile] {self.out} (saved in {s['save_s']} s)\n{to_text(s)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Summary of a PyTorch profiler trace")
    ap.add_argument("trace", type=pathlib.Path, help="trace file, .json or .json.gz")
    ap.add_argument("--json", action="store_true", help="print JSON")
    args = ap.parse_args()
    s = summarize(load_trace(args.trace))
    print(json.dumps(s, indent=1) if args.json else to_text(s))


if __name__ == "__main__":
    main()
