# SPDX-License-Identifier: Apache-2.0
"""The robot application inside the lab: load the manifests, change them for an experiment, and read the streams."""
from __future__ import annotations

import bisect
import copy
import json
import subprocess
import time

import yaml

from .cluster import HERE, Lab


def manifests() -> dict[str, dict]:
    """The objects that `kubectl apply -k .` creates, by 'Kind/name'."""
    from .cluster import binaries

    out = subprocess.run([binaries() / "kubectl", "kustomize", str(HERE)], capture_output=True, text=True, check=True)
    return {f"{d['kind']}/{d['metadata']['name']}": d for d in yaml.safe_load_all(out.stdout) if d}


def pod_spec(obj: dict) -> dict:
    return obj["spec"]["template"]["spec"]


def set_env(obj: dict, **values) -> None:
    """Add or replace environment values in the first container of a workload."""
    env = pod_spec(obj)["containers"][0].setdefault("env", [])
    for k, v in values.items():
        env[:] = [e for e in env if e["name"] != k] + [{"name": k, "value": str(v)}]


class Robot:
    """The four workloads in one lab."""

    def __init__(self, lab: Lab):
        self.lab, self.base, self.objects = lab, manifests(), {}

    def deploy(self, *edits, wait: bool = True) -> None:
        """Apply the manifests after the `edits`: functions that change the dictionary of objects."""
        objects = copy.deepcopy(self.base)
        for edit in edits:
            edit(objects)
        gone = [o for k, o in self.objects.items() if k not in objects]
        if gone:
            self.lab.delete(*gone)
        self.lab.apply(*objects.values())
        self.objects = objects
        if wait:
            self.settle()

    def remove(self) -> None:
        self.lab.delete(*self.objects.values())
        self.lab.wait(lambda: not self.lab.pods(), 60, "empty namespace")
        self.objects = {}

    def settle(self, timeout: float = 90) -> None:
        """Wait until each workload has its wanted revision and the stream runs."""
        def done():
            for o in self.objects.values():
                if o["kind"] not in ("Deployment", "DaemonSet", "StatefulSet"):
                    continue
                live = self.lab.api.get(self.lab.api.path_of(o))
                s = live["status"]
                if s.get("observedGeneration", 0) < live["metadata"]["generation"]:
                    return False
                if o["kind"] == "StatefulSet":
                    if not s.get("updatedReplicas", 0) == s.get("readyReplicas", 0) == live["spec"]["replicas"]:
                        return False
                elif o["kind"] == "Deployment":
                    n = live["spec"]["replicas"]
                    if not s.get("updatedReplicas", 0) == s.get("replicas", 0) == s.get("readyReplicas", 0) == n:
                        return False
                elif not s.get("updatedNumberScheduled", 0) == s.get("numberReady") == s["desiredNumberScheduled"] > 0:
                    return False
            return not any(p["metadata"].get("deletionTimestamp") for p in self.lab.pods())
        self.lab.wait(done, timeout, "settled robot application")

    def pod(self, app: str) -> dict:
        pods = [p for p in self.lab.pods(f"app={app}") if not p["metadata"].get("deletionTimestamp")]
        if not pods:
            raise RuntimeError(f"no pod for {app}")
        return max(pods, key=lambda p: p["metadata"]["creationTimestamp"])

    def new_pod(self, app: str, timeout: float = 90.0) -> float:
        """Replace a pod, so that the next experiment starts without a back-off. Returns the time of the request."""
        pod = self.pod(app)
        t = time.time()
        self.lab.api.delete(f"/api/v1/namespaces/default/pods/{pod['metadata']['name']}")
        self.lab.wait(lambda: not self.lab.exists(f"/api/v1/namespaces/default/pods/{pod['metadata']['name']}"),
                      60, "deletion")
        self.lab.wait_ready(f"app={app}", timeout=timeout)
        return t

    def rows(self, role: str, since: float = 0.0) -> list[dict]:
        """All log rows of one node role, from all pods and all cluster nodes, in time order."""
        out = []
        for name in self.lab.nodes:
            for file in self.lab.node_dir(name).glob(f"root/var/log/robot/{role}-*.jsonl"):
                if file.stat().st_mtime < since:
                    continue
                for line in file.read_text().splitlines():
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue            # the last line of a process that a signal ended
                    if row["t"] >= since:
                        out.append(row)
        return sorted(out, key=lambda r: r["t"])

    def report(self, t0: float, t1: float) -> dict:
        return stream_report(self.rows("camera", t0 - 5), self.rows("decision", t0 - 5), t0, t1)


def stream_report(camera: list[dict], decision: list[dict], t0: float, t1: float) -> dict:
    """What the decision node saw of the frames with a capture time in [t0, t1].

    gap_s        the longest time between two fresh targets. It can start before t0 and end after t1.
    open         True when no target came after the gap: then gap_s counts up to t1 only
    lost         frames that gave no target; frames of the last 0.5 s before t1 do not count
    duplicates   targets for a frame that already had one
    stopped_s    time in which the robot held zero speed because the newest target was too old
    """
    targets = [r for r in decision if r.get("event") == "target"]
    fresh = [r["t"] for r in targets if r["fresh"]]
    got = {r["stamp"] for r in targets}
    frames = [r["stamp"] for r in camera if r.get("event") == "frame" and t0 <= r["stamp"] / 1e9 <= t1 - 0.5]
    lo = max(0, bisect.bisect_right(fresh, t0) - 1)
    hi = bisect.bisect_left(fresh, t1)
    marks = fresh[lo:hi + 1]
    is_open = hi >= len(fresh)
    if is_open:
        marks = marks + [t1]
    if not marks or marks[0] > t0:
        marks = [t0] + marks
    steps = [(b - a, a) for a, b in zip(marks, marks[1:])]
    gap, start = max(steps) if steps else (t1 - t0, t0)
    last_is_gap = bool(steps) and is_open and start == marks[-2]
    stopped, since = 0.0, None
    for r in decision:
        if r.get("event") == "stopped":
            since = r["t"]
        elif r.get("event") == "moving" and since is not None:
            stopped += max(0.0, min(r["t"], t1) - max(since, t0))
            since = None
    if since is not None:
        stopped += max(0.0, t1 - max(since, t0))
    return {"gap_s": gap, "gap_start": start, "open": last_is_gap, "frames": len(frames),
            "lost": sum(s not in got for s in frames), "stopped_s": stopped,
            "duplicates": sum(1 for r in targets if not r["fresh"] and t0 <= r["t"] <= t1)}
