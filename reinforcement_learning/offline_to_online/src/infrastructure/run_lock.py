"""One writer for one run folder.

A training process takes the file `run.lock` in its run folder and refreshes the file time every BEAT_S seconds.
A second process that finds a fresh lock stops before it opens a log file (exit code EXIT_LOCKED).
A lock whose file time is older than STALE_S seconds belongs to a process that ended: the next process takes it.

Two processes that write the same train.csv and eval.csv leave holes and mixed lines in both files.
This happens when two stage runners work on one output folder and both start the same run.
"""
import json
import os
import socket
import threading
import time

LOCK_NAME = "run.lock"
BEAT_S = 30.0      # seconds between two refreshes of the file time
STALE_S = 600.0    # a lock that is this old has no owner (20 missed refreshes)
EXIT_LOCKED = 75   # exit code of a process that found a fresh lock (EX_TEMPFAIL of sysexits.h)


class RunLocked(RuntimeError):
    """Another process writes this run folder now."""


def lock_path(run_dir):
    return os.path.join(run_dir, LOCK_NAME)


def age(run_dir):
    """Seconds since the last refresh of the lock, or None when the folder has no lock."""
    try:
        return time.time() - os.path.getmtime(lock_path(run_dir))
    except OSError:
        return None


def is_live(run_dir, stale_s=STALE_S):
    a = age(run_dir)
    return a is not None and a < stale_s


def owner(run_dir):
    """The owner record of the lock ({"host", "pid", "job", "start"}), {} when it is not readable, None without a lock."""
    try:
        with open(lock_path(run_dir)) as f:
            text = f.read()
    except OSError:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return {}


class RunLock:
    def __init__(self, run_dir, stale_s=STALE_S, beat_s=BEAT_S):
        self.run_dir, self.path = run_dir, lock_path(run_dir)
        self.stale_s, self.beat_s = stale_s, beat_s
        self._stop = threading.Event()
        self._thread = None

    def _create(self):
        # O_EXCL: the file system lets exactly one process create the file.
        fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w") as f:
            json.dump({"host": socket.gethostname(), "pid": os.getpid(),
                       "job": os.environ.get("SLURM_JOB_ID", "local"),
                       "start": time.strftime("%Y-%m-%dT%H:%M:%S")}, f)

    def acquire(self):
        try:
            self._create()
        except FileExistsError:
            if is_live(self.run_dir, self.stale_s):
                raise RunLocked(f"{self.run_dir}: locked by {owner(self.run_dir)}, "
                                f"last refresh {age(self.run_dir):.0f} s ago") from None
            try:  # the owner ended without a release: take the lock over
                os.remove(self.path)
            except FileNotFoundError:
                pass
            try:
                self._create()
            except FileExistsError:  # a third process took it between the two calls
                raise RunLocked(f"{self.run_dir}: locked by {owner(self.run_dir)}") from None
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()
        return self

    def _beat(self):
        while not self._stop.wait(self.beat_s):
            try:
                os.utime(self.path)
            except OSError:
                pass

    def release(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2 * self.beat_s)
        try:
            os.remove(self.path)
        except OSError:
            pass
