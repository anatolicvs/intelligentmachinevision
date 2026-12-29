"""The monitor: samples the GPUs, the server processes and the server counters as time series.

Three sources, each with its own time stamps (seconds after `t0`):
  gpu      nvidia-smi: utilization (%), memory in use (MiB), power (W), temperature (deg C) of each GPU
  process  /proc/PID/stat of each server: state letter (R runs, S sleeps, T stopped, - no process),
           CPU use (% of one core), resident memory (MiB), threads
  scrape   GET /metrics of each server: up (answered or not), ready, requests served

The scrape is what a Prometheus server does. `up == 0` with a live process is the sign of a hang.
"""

import os
import shutil
import socket
import subprocess
import threading
import time

GPU_FIELDS = ("index", "utilization.gpu", "memory.used", "power.draw", "temperature.gpu")
PAGE_MIB = os.sysconf("SC_PAGE_SIZE") / 2**20
TICKS = os.sysconf("SC_CLK_TCK")


def gpu_inventory():
    """[{index, name, memory_mib}] from nvidia-smi, or [] without a GPU."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = [[cell.strip() for cell in line.split(",")] for line in text.strip().splitlines() if line.strip()]
    return [{"index": int(r[0]), "name": r[1], "memory_mib": int(float(r[2]))} for r in rows]


def parse_gpu_line(line):
    """One CSV line of nvidia-smi -> (index, utilization, memory, power, temperature). None for a bad line."""
    cells = [cell.strip() for cell in line.split(",")]
    if len(cells) != len(GPU_FIELDS):
        return None
    try:
        return (int(cells[0]),) + tuple(float(c) if c not in ("[N/A]", "N/A", "") else float("nan") for c in cells[1:])
    except ValueError:
        return None


def read_process(pid):
    """(state letter, CPU seconds, resident MiB, threads) of a process, or None when it does not exist."""
    try:
        with open(f"/proc/{pid}/stat") as handle:
            fields = handle.read().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    # After the name: field 0 is the state, 11 and 12 are user and system ticks, 17 threads, 21 resident pages.
    return fields[0], (int(fields[11]) + int(fields[12])) / TICKS, int(fields[21]) * PAGE_MIB, int(fields[17])


def parse_metrics(text):
    """Prometheus text -> {name: value}. Labels are dropped."""
    values = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, value = line.rpartition(" ")
        try:
            values[name.split("{")[0]] = float(value)
        except ValueError:
            continue
    return values


def scrape(port, timeout_s=0.2, host="127.0.0.1"):
    """GET /metrics. Returns the parsed counters, or None when the server does not answer in time."""
    try:
        with socket.create_connection((host, port), timeout=timeout_s) as sock:
            sock.settimeout(timeout_s)
            sock.sendall(b"GET /metrics HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
            chunks = []
            while True:
                chunk = sock.recv(8192)
                if not chunk:
                    break
                chunks.append(chunk)
    except OSError:
        return None
    head, _, body = b"".join(chunks).partition(b"\r\n\r\n")
    if not head.startswith(b"HTTP/1.1 200"):
        return None
    return parse_metrics(body.decode("latin1"))


class Monitor:
    """start() begins the sampling, stop() ends it, series() returns the data as plain lists."""

    def __init__(self, replicas=lambda: [], interval_s=0.5, gpu_interval_ms=250):
        self.replicas = replicas  # callable -> list of objects with .index, .pid, .port
        self.interval_s, self.gpu_interval_ms = interval_s, gpu_interval_ms
        self.t0 = time.time()
        self.gpu, self.process, self.scrapes, self.marks = [], [], [], []
        self._halt = threading.Event()
        self._threads, self._smi = [], None

    def mark(self, label):
        """A named point in time, for example the start of a stage."""
        self.marks.append({"t": time.time() - self.t0, "label": label})

    def _gpu_loop(self):
        command = ["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits",
                   "-lms", str(self.gpu_interval_ms)]
        self._smi = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        for line in self._smi.stdout:
            if self._halt.is_set():
                break
            row = parse_gpu_line(line)
            if row is not None:
                self.gpu.append((time.time() - self.t0,) + row)

    def _host_loop(self):
        last = {}
        while not self._halt.is_set():
            for replica in self.replicas():
                now, pid = time.time(), replica.pid
                info = read_process(pid) if pid else None
                if info is None:
                    self.process.append((now - self.t0, replica.index, 0, "-", 0.0, 0.0, 0))
                    last.pop(replica.index, None)
                else:
                    state, cpu_s, rss, threads = info
                    before = last.get(replica.index)
                    percent = 0.0
                    if before and before[0] == pid and now > before[1]:
                        percent = 100.0 * (cpu_s - before[2]) / (now - before[1])
                    last[replica.index] = (pid, now, cpu_s)
                    self.process.append((now - self.t0, replica.index, pid, state, percent, rss, threads))
                counters = scrape(replica.port) if pid else None
                t = time.time() - self.t0
                if counters is None:
                    self.scrapes.append((t, replica.index, 0, 0, -1, -1))
                else:
                    self.scrapes.append((t, replica.index, 1, int(counters.get("sr_ready", 0)),
                                         int(counters.get("sr_requests_total", -1)),
                                         int(counters.get("sr_in_flight", -1))))
            self._halt.wait(self.interval_s)

    def start(self):
        self.t0 = time.time()
        targets = [self._host_loop] + ([self._gpu_loop] if shutil.which("nvidia-smi") else [])
        self._threads = [threading.Thread(target=target, daemon=True) for target in targets]
        for thread in self._threads:
            thread.start()
        return self

    def stop(self):
        self._halt.set()
        if self._smi is not None:
            self._smi.terminate()
        for thread in self._threads:
            thread.join(timeout=5.0)

    def series(self):
        gpus = sorted({row[1] for row in self.gpu})
        gpu = {}
        for index in gpus:
            rows = [row for row in self.gpu if row[1] == index]
            gpu[str(index)] = {"t_s": [round(r[0], 3) for r in rows], "utilization_pct": [r[2] for r in rows],
                               "memory_mib": [r[3] for r in rows], "power_w": [r[4] for r in rows],
                               "temperature_c": [r[5] for r in rows]}
        process, scrapes = {}, {}
        for index in sorted({row[1] for row in self.process}):
            rows = [row for row in self.process if row[1] == index]
            process[str(index)] = {"t_s": [round(r[0], 3) for r in rows], "pid_alive": [int(r[2] > 0) for r in rows],
                                   "state": "".join(r[3] for r in rows), "cpu_pct": [round(r[4], 1) for r in rows],
                                   "rss_mib": [round(r[5], 1) for r in rows], "threads": [r[6] for r in rows]}
            rows = [row for row in self.scrapes if row[1] == index]
            scrapes[str(index)] = {"t_s": [round(r[0], 3) for r in rows], "up": [r[2] for r in rows],
                                   "ready": [r[3] for r in rows], "requests_total": [r[4] for r in rows],
                                   "in_flight": [r[5] for r in rows]}
        return {"t0_unix": round(self.t0, 3), "interval_s": self.interval_s, "gpu_interval_ms": self.gpu_interval_ms,
                "marks": [{"t_s": round(m["t"], 3), "label": m["label"]} for m in self.marks],
                "gpu": gpu, "process": process, "scrape": scrapes}

    def gpu_mean(self, t_from, t_to):
        """Mean of each GPU signal between two wall-clock times: {gpu index: {signal: mean}}."""
        out = {}
        for row in self.gpu:
            if t_from - self.t0 <= row[0] <= t_to - self.t0:
                out.setdefault(row[1], []).append(row[2:])
        names = ("utilization_pct", "memory_mib", "power_w", "temperature_c")
        return {str(index): {name: round(sum(r[i] for r in rows) / len(rows), 2) for i, name in enumerate(names)}
                | {"samples": len(rows)} for index, rows in sorted(out.items())}

    def cpu_mean(self, t_from, t_to):
        """Mean CPU use of each server process between two wall-clock times, in % of one core."""
        out = {}
        for row in self.process:
            if t_from - self.t0 <= row[0] <= t_to - self.t0 and row[2] > 0:
                out.setdefault(row[1], []).append(row[4])
        return {str(index): round(sum(values) / len(values), 1) for index, values in sorted(out.items())}
