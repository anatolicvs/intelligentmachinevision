"""Stage timer, log parser and GPU-log reader of the AnyFlow reproduction. Standard library only.

A generation run prints one line for each timed stage:

    ANYFLOW_TIME run=student_p08_s1_r1 stage=sampling_step index=0 seconds=4.2113

`parse_timing_log` reads these lines back from a job log, so a crash still leaves the stages that finished.
`summarize_run` turns the events of one run into stage totals. `parse_nvidia_smi_csv` reads the CSV of
`nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 5`.
`parse_host_csv` reads the host log of the job script: epoch seconds, 1-minute load, used and total RAM (GiB), CPUs of the job.
"""

from __future__ import annotations

import csv
import io
import re
import statistics
import time
from contextlib import contextmanager
from typing import Callable, Iterable, Iterator

TIME_TAG = "ANYFLOW_TIME"
_LINE = re.compile(rf"{TIME_TAG} run=(?P<run>\S+) stage=(?P<stage>\S+) index=(?P<index>-?\d+) seconds=(?P<seconds>[0-9.eE+-]+)")

# Stages that make up the generation of one video. "sampling_step" is one network evaluation (NFE).
STAGES = ("text_encoding", "sampling_step", "vae_decode", "postprocess", "video_write")


class StageTimer:
    """Collects (stage, index, seconds) events of one run. `sync` waits for the GPU before each clock read."""

    def __init__(self, run: str, sync: Callable[[], None] | None = None, emit: Callable[[str], None] | None = print):
        self.run = run
        self.sync = sync or (lambda: None)
        self.emit = emit
        self.events: list[tuple[str, int, float]] = []

    def add(self, stage: str, seconds: float, index: int = 0) -> None:
        self.events.append((stage, index, seconds))
        if self.emit is not None:
            self.emit(format_line(self.run, stage, index, seconds))

    @contextmanager
    def stage(self, stage: str, index: int = 0) -> Iterator[None]:
        self.sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            self.sync()
            self.add(stage, time.perf_counter() - start, index)

    def count(self, stage: str) -> int:
        return sum(1 for s, _, _ in self.events if s == stage)


def format_line(run: str, stage: str, index: int, seconds: float) -> str:
    if any(c.isspace() for c in run + stage):
        raise ValueError("run and stage names must not hold white space")
    return f"{TIME_TAG} run={run} stage={stage} index={index} seconds={seconds:.4f}"


def parse_timing_log(text: str) -> dict[str, list[tuple[str, int, float]]]:
    """Return {run: [(stage, index, seconds), ...]} in log order. Other lines are ignored."""
    runs: dict[str, list[tuple[str, int, float]]] = {}
    for line in text.splitlines():
        match = _LINE.search(line)
        if match:
            runs.setdefault(match["run"], []).append((match["stage"], int(match["index"]), float(match["seconds"])))
    return runs


def summarize_run(events: Iterable[tuple[str, int, float]]) -> dict:
    """Stage totals of one run: seconds for each stage, the list of NFE times, the sum of the generation stages."""
    totals: dict[str, float] = {}
    steps: list[float] = []
    for stage, _index, seconds in events:
        totals[stage] = totals.get(stage, 0.0) + seconds
        if stage == "sampling_step":
            steps.append(seconds)
    generation = sum(totals.get(s, 0.0) for s in ("text_encoding", "sampling_step", "vae_decode"))
    return {
        "stage_seconds": totals,
        "nfe": len(steps),
        "nfe_seconds": steps,
        "seconds_per_nfe": statistics.fmean(steps) if steps else None,
        "generation_seconds": generation,
    }


def speedup(teacher: dict, student: dict, key: str = "generation_seconds") -> float:
    """Teacher time divided by student time for one key of `summarize_run`."""
    if key == "sampling":
        return teacher["stage_seconds"]["sampling_step"] / student["stage_seconds"]["sampling_step"]
    return teacher[key] / student[key]


def parse_nvidia_smi_csv(text: str) -> dict[int, dict]:
    """Per GPU index: samples, mean and peak utilization (%), peak and mean memory used (MiB), memory total (MiB).

    `util_mean_loaded_pct` is the mean utilization over the samples whose memory use is at least half of the peak:
    the time when the models are on the GPU, without the load before and the exit after.
    """
    rows: dict[int, list[tuple[float, float, float]]] = {}
    for record in csv.reader(io.StringIO(text)):
        if len(record) < 5:
            continue
        try:
            index = int(record[1])
            util, used, total = (float(v) for v in record[2:5])
        except ValueError:
            continue  # a header line or a "[N/A]" value
        rows.setdefault(index, []).append((util, used, total))
    out = {}
    for index, samples in sorted(rows.items()):
        utils = [s[0] for s in samples]
        used = [s[1] for s in samples]
        out[index] = {
            "samples": len(samples),
            "util_mean_pct": statistics.fmean(utils),
            "util_mean_loaded_pct": statistics.fmean(s[0] for s in samples if s[1] >= 0.5 * max(used)),
            "util_max_pct": max(utils),
            "mem_used_max_mib": max(used),
            "mem_used_mean_mib": statistics.fmean(used),
            "mem_total_mib": samples[0][2],
            "mem_used_max_pct": 100.0 * max(used) / samples[0][2],
        }
    return out


def parse_host_csv(text: str) -> dict:
    """Samples, mean and peak 1-minute load, peak used RAM (GiB), total RAM (GiB), CPU column (nproc) of the host log."""
    samples = []
    for record in csv.reader(io.StringIO(text)):
        if len(record) < 5:
            continue
        try:
            load, used, total = (float(v) for v in record[1:4])
            cpus = int(record[4])
        except ValueError:
            continue
        samples.append((load, used, total, cpus))
    if not samples:
        return {"samples": 0}
    loads = [s[0] for s in samples]
    return {
        "samples": len(samples),
        "load1_mean": statistics.fmean(loads),
        "load1_max": max(loads),
        "nproc": samples[0][3],
        "ram_used_max_gib": max(s[1] for s in samples),
        "ram_total_gib": samples[0][2],
    }
