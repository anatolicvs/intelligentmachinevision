"""The supervisor: starts a server process, watches it, and starts it again after a failure.

Two parts:
  SupervisorCore  a state machine without clocks, processes or sockets. Tests drive it with numbers.
  Replica         a thread that feeds the core with real observations and executes its actions.

States of the core:
  STOPPED    no process, and none wanted yet
  STARTING   the process runs, the model loads; /readyz does not answer 200 yet
  READY      /readyz answers 200
  BACKOFF    the process is gone (it ended, or the supervisor killed it); wait, then start again
  FAILED     too many restarts in a short time; the supervisor gives up and a person must look

Two failures are told apart:
  a crash  the process ends. The core sees `alive == False` on the next tick.
  a hang   the process lives but does not answer. Only the probe sees it: after
           `fail_threshold` failed probes in a row the core orders a kill.
"""

import dataclasses
import os
import signal
import socket
import subprocess
import threading
import time

STOPPED, STARTING, READY, BACKOFF, FAILED = "STOPPED", "STARTING", "READY", "BACKOFF", "FAILED"


@dataclasses.dataclass(frozen=True)
class Rules:
    fail_threshold: int = 3  # failed probes in a row that mean "hung"
    start_timeout_s: float = 60.0  # a start that takes longer counts as a failure
    backoff_base_s: float = 0.5  # wait before the second restart in the window; doubles each time
    backoff_max_s: float = 8.0
    max_restarts: int = 5  # more restarts than this inside the window -> FAILED
    restart_window_s: float = 60.0


class SupervisorCore:
    """step(now, alive, probe) -> list of actions ("spawn", "kill"). Events go to `self.events`."""

    def __init__(self, rules=Rules()):
        self.rules = rules
        self.state = STOPPED
        self.events = []  # (time, kind)
        self.failed_probes = 0
        self.restarts = []  # times of the restarts that count for the window
        self.t_spawn = None
        self.t_retry = None

    def _emit(self, now, kind):
        self.events.append((now, kind))

    def backoff_delay(self, restarts_in_window):
        """0 for the first restart, then base, 2 base, 4 base ... up to the maximum."""
        if restarts_in_window <= 0:
            return 0.0
        return min(self.rules.backoff_base_s * 2 ** (restarts_in_window - 1), self.rules.backoff_max_s)

    def _lost(self, now, kind):
        self._emit(now, kind)
        self.restarts = [t for t in self.restarts if now - t < self.rules.restart_window_s]
        if len(self.restarts) >= self.rules.max_restarts:
            self.state = FAILED
            self._emit(now, "gave_up")
            return
        self.t_retry = now + self.backoff_delay(len(self.restarts))
        self.restarts.append(now)
        self.state = BACKOFF

    def step(self, now, alive, probe):
        """alive: the process exists. probe: "ok", "not_ready", "fail" or None (no probe on this tick)."""
        actions = []
        if self.state == STOPPED:
            actions.append("spawn")
            self.t_spawn, self.state, self.failed_probes = now, STARTING, 0
            self._emit(now, "spawn")
        elif self.state == STARTING:
            if not alive:
                self._lost(now, "exit_during_start")
            elif probe == "ok":
                self.state, self.failed_probes = READY, 0
                self._emit(now, "ready")
            elif now - self.t_spawn > self.rules.start_timeout_s:
                actions.append("kill")
                self._lost(now, "start_timeout")
        elif self.state == READY:
            if not alive:
                self._lost(now, "exit_detected")
            elif probe == "ok":
                self.failed_probes = 0
            elif probe in ("fail", "not_ready"):
                self.failed_probes += 1
                if self.failed_probes >= self.rules.fail_threshold:
                    actions.append("kill")
                    self._lost(now, "hang_detected")
        elif self.state == BACKOFF:
            if now >= self.t_retry:
                actions.append("spawn")
                self.t_spawn, self.state, self.failed_probes = now, STARTING, 0
                self._emit(now, "spawn")
        return actions


def probe_ready(port, timeout_s, host="127.0.0.1"):
    """GET /readyz. Returns "ok" (200), "not_ready" (another status) or "fail" (no answer in time)."""
    try:
        with socket.create_connection((host, port), timeout=timeout_s) as sock:
            sock.settimeout(timeout_s)
            sock.sendall(b"GET /readyz HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
            head = sock.recv(64)
    except OSError:
        return "fail"
    if head.startswith(b"HTTP/1.1 200"):
        return "ok"
    return "not_ready" if head.startswith(b"HTTP/1.1") else "fail"


def free_port(host="127.0.0.1"):
    with socket.socket() as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


class Replica(threading.Thread):
    """One supervised server process on one port. `events` is a list shared by all replicas."""

    def __init__(self, index, command, port, events, env=None, log_path=None, rules=Rules(),
                 tick_s=0.02, probe_interval_s=0.1, probe_timeout_s=0.25, cwd=None):
        super().__init__(name=f"replica-{index}", daemon=True)
        self.index, self.command, self.port, self.events = index, list(command), port, events
        self.env, self.log_path, self.cwd = env, log_path, cwd
        self.core = SupervisorCore(rules)
        self.tick_s, self.probe_interval_s, self.probe_timeout_s = tick_s, probe_interval_s, probe_timeout_s
        self.process = None
        self._halt = threading.Event()
        self._seen = 0

    @property
    def pid(self):
        process = self.process
        return process.pid if process is not None and process.poll() is None else None

    @property
    def state(self):
        return self.core.state

    def _spawn(self):
        log = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL
        self.process = subprocess.Popen(self.command, env=self.env, cwd=self.cwd, stdout=log, stderr=subprocess.STDOUT)
        if self.log_path:
            log.close()

    def _kill(self):
        if self.process is not None and self.process.poll() is None:
            self.process.kill()  # SIGKILL also ends a stopped process
            self.process.wait()

    def inject(self, sig):
        """Fault injection: sends a signal to our own server process. Returns the time of the signal."""
        pid = self.pid
        if pid is None:
            raise RuntimeError(f"replica {self.index} has no process")
        now = time.time()
        os.kill(pid, sig)
        self.events.append({"t": now, "replica": self.index, "kind": "inject_" + signal.Signals(sig).name, "pid": pid})
        return now

    def run(self):
        next_probe = 0.0
        while not self._halt.is_set():
            now = time.time()
            alive = self.process is not None and self.process.poll() is None
            probe = None
            if alive and now >= next_probe:
                probe = probe_ready(self.port, self.probe_timeout_s)
                next_probe = now + self.probe_interval_s
                now = time.time()
                alive = self.process.poll() is None
            for action in self.core.step(now, alive, probe):
                if action == "spawn":
                    self._spawn()
                    next_probe = 0.0
                elif action == "kill":
                    self._kill()
            for t, kind in self.core.events[self._seen:]:
                self.events.append({"t": t, "replica": self.index, "kind": kind, "pid": self.pid})
            self._seen = len(self.core.events)
            if self.core.state == FAILED:
                return
            self._halt.wait(self.tick_s)

    def wait_ready(self, timeout_s):
        end = time.time() + timeout_s
        while time.time() < end:
            if self.core.state == READY:
                return True
            if self.core.state == FAILED:
                return False
            time.sleep(0.02)
        return False

    def stop(self, grace_s=10.0):
        """Ends the supervision, then the server: SIGTERM (drain), and SIGKILL if it does not end."""
        self._halt.set()
        self.join(timeout=5.0)
        process = self.process
        if process is None or process.poll() is not None:
            return
        try:
            os.kill(process.pid, signal.SIGCONT)
            process.terminate()
            process.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        self.events.append({"t": time.time(), "replica": self.index, "kind": "stopped", "pid": None})
