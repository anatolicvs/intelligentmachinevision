# SPDX-License-Identifier: Apache-2.0
"""The measurements of the tutorial. Each experiment starts its own cluster and writes results/NAME.json.

    bash integrations/ros_k8s/lab.sh run list
    bash integrations/ros_k8s/lab.sh run reconcile placement
    bash integrations/ros_k8s/lab.sh run rollout --reps 2 --out /tmp/try     # a short trial somewhere else

Several experiments can run at the same time: each one has its own namespaces, so nothing collides.
"""
from __future__ import annotations

import concurrent.futures
import copy
import datetime
import json
import math
import os
import pathlib
import re
import signal
import subprocess
import sys
import time

from k8slab import logic, net
from k8slab.cluster import HERE, VERSION, Lab, load
from k8slab.robot import Robot, pod_spec, set_env

RESULTS = HERE / "results"
REGISTRY: dict[str, tuple] = {}
UNREACHABLE, NOT_READY = "node.kubernetes.io/unreachable", "node.kubernetes.io/not-ready"


def experiment(reps: int):
    def wrap(f):
        REGISTRY[f.__name__] = (f, reps)
        return f
    return wrap


def summary(values: list[float]) -> dict:
    """Mean with its 95 % Student t interval, and the range."""
    mean, half = logic.t_interval(values)
    out = {"n": len(values), "mean": mean, "min": min(values), "max": max(values), "values": values}
    if not math.isnan(half):
        out["ci95"] = [mean - half, mean + half]
    return out


def collect(rows: list[dict]) -> dict:
    """Summaries of all number fields that each repetition has."""
    keys = [k for k in rows[0] if all(isinstance(r.get(k), (int, float)) and not isinstance(r[k], bool) for r in rows)]
    return {k: summary([float(r[k]) for r in rows]) for k in keys if k not in ("gap_start",)}


def tolerations(seconds: int | None) -> list[dict]:
    return [{"key": k, "operator": "Exists", "effect": "NoExecute", **({} if seconds is None else
             {"tolerationSeconds": seconds})} for k in (UNREACHABLE, NOT_READY)]


def busybox(name: str, command: list[str] | None = None, container: dict | None = None, **spec) -> dict:
    c = {"name": "main", "image": "busybox:1.37", "command": command or ["sleep", "3600"], **(container or {})}
    return {"apiVersion": "v1", "kind": "Pod", "metadata": {"name": name, "labels": {"app": name}},
            "spec": {"terminationGracePeriodSeconds": 1, "containers": [c], **spec}}


def get_pod(lab: Lab, name: str) -> dict:
    return lab.api.get(f"/api/v1/namespaces/default/pods/{name}")


def decision_of_scheduler(lab: Lab, name: str) -> dict:
    """Where the scheduler put a pod, or the reason why it did not."""
    def test():
        pod = get_pod(lab, name)
        c = next((c for c in pod["status"].get("conditions", []) if c["type"] == "PodScheduled"), None)
        return (pod, c) if pod["spec"].get("nodeName") or c else None
    pod, c = lab.wait(test, 15, f"scheduler decision for {name}")
    return {"node": pod["spec"].get("nodeName"), "qos_class": pod["status"].get("qosClass"),
            "message": None if pod["spec"].get("nodeName") else c.get("message")}


# 1. Desired state.

@experiment(reps=10)
def reconcile(reps: int) -> dict:
    """Delete the perception pod again and again: who notices, and how long does each step take?"""
    rows = []
    with Lab() as lab:
        robot = Robot(lab)
        robot.deploy()
        time.sleep(2)
        for _ in range(reps):
            old = robot.pod("perception")
            t0 = time.time()
            lab.api.delete(f"/api/v1/namespaces/default/pods/{old['metadata']['name']}")
            new = lab.wait(lambda: next((p for p in lab.pods("app=perception") if lab.is_ready(p)
                                         and p["metadata"]["uid"] != old["metadata"]["uid"]), None), 60, "new pod")
            time.sleep(1.5)
            trace = {}
            for r in lab.trace(since=t0, pod=new["metadata"]["name"]):
                trace.setdefault(r["event"], r["t"] - t0)
            rows.append({"bound_s": trace["Bound"], "sandbox_s": trace["Sandbox"], "started_s": trace["Started"],
                         "startup_probe_s": trace["startupProbe"], "ready_s": trace["readinessProbe"],
                         **robot.report(t0, time.time())})
        # A pod without an owner does not come back.
        lab.apply(busybox("orphan"))
        lab.wait(lambda: lab.is_ready(get_pod(lab, "orphan")), 30, "orphan")
        lab.api.delete("/api/v1/namespaces/default/pods/orphan")
        time.sleep(10)
        orphan_back = lab.exists("/api/v1/namespaces/default/pods/orphan")
    return {"rows": rows, "summary": collect(rows), "bare_pod_exists_after_10_s": orphan_back}


# 2. Placement, requests and limits.

@experiment(reps=5)
def placement(reps: int) -> dict:
    """What the scheduler accepts, what it refuses and what it says. Then the memory limit and the CPU limit."""
    out: dict = {"scheduler": {}, "nodes": {}}
    with Lab(dns=False) as lab:
        for n in lab.api.items("/api/v1/nodes"):
            out["nodes"][n["metadata"]["name"]] = {
                "capacity": n["status"]["capacity"], "allocatable": n["status"]["allocatable"],
                "labels": {k: v for k, v in n["metadata"]["labels"].items() if k == "nodetype"},
                "taints": n["spec"].get("taints", [])}
        gpu = {"resources": {"limits": {"nvidia.com/gpu": 1}}}
        cases = {
            "robot-label": busybox("robot-label", nodeSelector={"nodetype": "robot"}),
            "gpu-first": busybox("gpu-first", container=gpu),
            "gpu-second": busybox("gpu-second", container=gpu),
            "gpu-third": busybox("gpu-third", container=gpu),
            "gpu-on-robot": busybox("gpu-on-robot", container=gpu, nodeSelector={"nodetype": "robot"}),
            "cloud-no-toleration": busybox("cloud-no-toleration", nodeSelector={"nodetype": "cloud"}),
            "cloud-toleration": busybox("cloud-toleration", nodeSelector={"nodetype": "cloud"}, tolerations=[
                {"key": "node-role.kubernetes.io/control-plane", "operator": "Exists", "effect": "NoSchedule"}]),
            "memory-64Gi": busybox("memory-64gi", container={"resources": {"requests": {"memory": "64Gi"}}}),
            "unknown-label": busybox("unknown-label", nodeSelector={"nodetype": "drone"}),
        }
        for i in range(4):      # the robot offers 3 CPUs: 4 minus 1 for its own system services
            cases[f"robot-cpu-{i + 1}"] = busybox(f"robot-cpu-{i + 1}", nodeSelector={"nodetype": "robot"},
                                                  container={"resources": {"requests": {"cpu": "1"}}})
        cases["robot-no-request"] = busybox("robot-no-request", nodeSelector={"nodetype": "robot"})
        cases["guaranteed"] = busybox("guaranteed", container={
            "resources": {"limits": {"cpu": "100m", "memory": "64Mi"}}})
        for name, pod in cases.items():
            lab.apply(pod)
            out["scheduler"][name] = decision_of_scheduler(lab, pod["metadata"]["name"])
        limits_only = get_pod(lab, "guaranteed")["spec"]["containers"][0]["resources"]
        out["limits_become_requests"] = limits_only
        lab.delete(*cases.values(), grace=0)

        # A container that needs 200 MiB under a limit of 64 MiB.
        hog = ["/usr/bin/python3", "-c", "import time; time.sleep(1); x = bytearray(200 * 2**20); time.sleep(60)"]
        rows = []
        for i in range(reps):
            name = f"hog-{i}"
            lab.apply(busybox(name, hog, {"resources": {"limits": {"memory": "64Mi"}}}, restartPolicy="Never"))
            pod = lab.wait(lambda: (p := get_pod(lab, name))["status"]["phase"] in ("Failed", "Succeeded") and p, 60,
                           "end of the hog")
            end = pod["status"]["containerStatuses"][0]["state"]["terminated"]
            rows.append({"reason": end["reason"], "exit_code": end["exitCode"], "phase": pod["status"]["phase"]})
        out["memory_limit"] = {"limit": "64Mi", "wanted_mib": 200, "enforced_by_kernel": bool(
            os.environ.get("K8SLAB_CGROUP")), "rows": rows}

        # A busy loop under a limit of 0.2 CPU. The lab has no CPU controller, so nothing slows the loop down.
        lab.apply(busybox("spin", ["/usr/bin/python3", "-c", "while True: pass"],
                          {"resources": {"limits": {"cpu": "200m"}}}))
        lab.wait(lambda: lab.is_ready(get_pod(lab, "spin")), 30, "spin")
        pid = lab.container_pid(get_pod(lab, "spin"))
        used = []
        for _ in range(reps):
            a, t = cpu_seconds(pid), time.time()
            time.sleep(1.0)
            used.append((cpu_seconds(pid) - a) / (time.time() - t))
        out["cpu_limit"] = {"limit_cpus": 0.2, "used_cpus": summary(used), "enforced": max(used) < 0.3}
    return out


def cpu_seconds(pid: int) -> float:
    f = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


# 3. Discovery between pods.

DISCOVERY = {       # what both ROS 2 containers get in their environment; {peer} is the Service name of the camera
    "multicast": {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"},
    "localhost": {"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"},
    "static_peer": {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET", "ROS_STATIC_PEERS": "{peer}"},
    "discovery_server": {"ROS_DISCOVERY_SERVER": "discovery-0:11811;discovery-1:11812"},
    "wrong_domain": {"ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"},
}


def pair(tag: str, method: str, same_node: bool, domain: int, host_network: bool = False,
         host_ipc: bool = False) -> list[dict]:
    """A camera pod and a perception pod, with a headless Service for the address of the camera."""
    env = {k: v.format(peer=f"cam-{tag}") for k, v in DISCOVERY[method].items()}
    out = [{"apiVersion": "v1", "kind": "Service", "metadata": {"name": f"cam-{tag}"},
            "spec": {"clusterIP": "None", "selector": {"app": f"cam-{tag}"}, "ports": [{"port": 7410, "protocol": "UDP"}],
                     "publishNotReadyAddresses": True}}]
    for role, short, node in (("camera", "cam", "robot-1"), ("perception", "per", "robot-1" if same_node else "gpu-1")):
        d = domain + (1 if method == "wrong_domain" and role == "perception" else 0)
        envs = {**env, "ROS_DOMAIN_ID": str(d), "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp", "POD_NAME": f"{short}-{tag}",
                "ROBOT_LOG_DIR": f"/var/log/robot/{tag}"}
        pod = {"apiVersion": "v1", "kind": "Pod", "metadata": {"name": f"{short}-{tag}", "labels": {"app": f"{short}-{tag}"}},
               "spec": {"nodeSelector": {"kubernetes.io/hostname": node}, "terminationGracePeriodSeconds": 1,
                        "hostNetwork": host_network, "hostIPC": host_ipc, "dnsPolicy": "ClusterFirstWithHostNet" if host_network else "ClusterFirst",
                        "containers": [{
                            "name": role, "image": "ros:jazzy", "command": ["/bin/bash", "/app/start.sh", f"{role}_node.py"],
                            "env": [{"name": k, "value": v} for k, v in envs.items()],
                            "volumeMounts": [{"name": "app", "mountPath": "/app"},
                                             {"name": "log", "mountPath": f"/var/log/robot/{tag}"}]}],
                        "volumes": [{"name": "app", "configMap": {"name": "ros2-nodes"}},
                                    {"name": "log", "hostPath": {"path": f"/var/log/robot/{tag}"}}]}}
        out.append(pod)
    return out


def node_code() -> dict:
    return {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "ros2-nodes"},
            "data": {f.name: f.read_text() for f in sorted((HERE / "nodes").iterdir()) if f.is_file()}}


def first_message(lab: Lab, tag: str, node: str, wait_s: float) -> dict:
    """The time from the end of the node construction to the first camera image in the perception node."""
    end = time.time() + wait_s + 15
    up = None
    while time.time() < end:
        rows = []
        for f in lab.node_dir(node).glob(f"root/var/log/robot/{tag}/perception-*.jsonl"):
            rows += [json.loads(line) for line in f.read_text().splitlines() if line.endswith("}")]
        up = next((r["t"] for r in rows if r.get("event") == "up"), None)
        first = next((r["t"] for r in rows if r.get("event") == "target"), None)
        if first:
            return {"received": True, "first_message_s": first - up}
        if up and time.time() - up > wait_s:
            break
        time.sleep(0.05)
    return {"received": False, "waited_s": wait_s if up else None}


@experiment(reps=5)
def discovery(reps: int) -> dict:
    """Which discovery setting connects two pods: on one node and on two nodes, in both pod networks?"""
    cells = []
    for mode in net.MODES:
        with Lab(mode=mode) as lab:
            lab.apply(node_code(), *load(HERE / "manifests/20-discovery.yaml"))
            lab.wait_ready("app=discovery", count=2)
            for rep in range(reps):
                jobs = []
                for i, (method, same) in enumerate([(m, s) for m in DISCOVERY for s in (True, False)]):
                    jobs.append((method, same, "pods", f"{i}-{rep}", pair(f"{i}-{rep}", method, same, 10 + 2 * i)))
                if mode == "routed":        # two pods on the host network of one node, with two kinds of /dev/shm
                    for i, ipc in enumerate((False, True)):
                        objects = pair(f"h{i}-{rep}", "multicast", True, 60 + i, True, ipc)
                        for k, o in enumerate(objects[1:]):      # they also share the ports of the node
                            o["spec"]["containers"][0]["env"].append({"name": "HEALTH_PORT", "value": str(18080 + 2 * i + k)})
                        jobs.append(("multicast", True, "host_network" + ("_host_ipc" if ipc else ""), f"h{i}-{rep}",
                                     objects))
                for batch in [jobs[i:i + 4] for i in range(0, len(jobs), 4)]:
                    for *_, objects in batch:
                        lab.apply(*objects)
                    with concurrent.futures.ThreadPoolExecutor(8) as pool:
                        answers = list(pool.map(lambda j: first_message(
                            lab, j[3], "robot-1" if j[1] else "gpu-1", 15.0), batch))
                    for (method, same, kind, tag, objects), a in zip(batch, answers):
                        cells.append({"network": mode, "pods": kind, "same_node": same, "method": method, "rep": rep, **a})
                        lab.delete(*objects, wait=False, grace=1)
                    lab.wait(lambda: len(lab.pods()) == 2, 60, "cleanup")
    table = []
    for key in sorted({(c["network"], c["pods"], c["method"], c["same_node"]) for c in cells}):
        rows = [c for c in cells if (c["network"], c["pods"], c["method"], c["same_node"]) == key]
        times = [c["first_message_s"] for c in rows if c["received"]]
        table.append({"network": key[0], "pods": key[1], "method": key[2], "same_node": key[3], "runs": len(rows),
                      "received": len(times), **({"first_message_s": summary(times)} if times else {})})
    return {"wait_s": 15.0, "cells": cells, "table": table}


# 4. The discovery server goes away and comes back.

def one_server(o: dict) -> None:
    o["StatefulSet/discovery"]["spec"]["replicas"] = 1
    del o["Service/discovery-1"]
    o["ConfigMap/ros2-network"]["data"]["ROS_DISCOVERY_SERVER"] = "discovery-0:11811"


def pod_network(o: dict) -> None:
    """The server in the pod network: a new pod has a new address."""
    del pod_spec(o["StatefulSet/discovery"])["hostNetwork"]


def headless(o: dict) -> None:
    """The Service without a cluster IP: the name gives the address of the pod."""
    s = o.pop("Service/discovery-0")
    s["metadata"]["name"], s["spec"]["clusterIP"] = "discovery-direct", "None"
    o["Service/discovery-direct"] = s
    o["ConfigMap/ros2-network"]["data"]["ROS_DISCOVERY_SERVER"] = "discovery-direct:11811"


def static_peers(o: dict) -> None:
    """No server: each node sends its announcement to the three names."""
    for k in ("StatefulSet/discovery", "Service/discovery-0", "Service/discovery-1"):
        del o[k]
    data = o["ConfigMap/ros2-network"]["data"]
    del data["ROS_DISCOVERY_SERVER"]
    data.update(ROS_AUTOMATIC_DISCOVERY_RANGE="SUBNET", ROS_STATIC_PEERS="camera;perception;decision")
    for app in ("camera", "perception", "decision"):
        o[f"Service/{app}"] = {
            "apiVersion": "v1", "kind": "Service", "metadata": {"name": app}, "spec": {
                "clusterIP": "None", "publishNotReadyAddresses": True, "selector": {"app": app},
                "ports": [{"port": 7400, "protocol": "UDP"}]}}


DESIGNS = {"one_server_pod_network": [one_server, pod_network], "one_server_headless": [one_server, pod_network, headless],
           "one_server_host_network": [one_server], "two_servers": [], "static_peers": [static_peers]}
CONNECT_S = 30.0


@experiment(reps=5)
def discovery_restart(reps: int) -> dict:
    """Five discovery designs. Replace the server, then a client. Replace server and clients at the same time."""
    out = {}
    with Lab() as lab:
        def connected(robot: Robot) -> float | None:
            t = time.time()
            try:
                robot.settle(CONNECT_S)
                lab.wait(lambda: robot.report(time.time() - 1.0, time.time())["gap_s"] < 0.3, 10, "stream")
                return time.time() - t
            except TimeoutError:
                return None

        def drop(robot: Robot, *apps: str) -> None:
            for a in apps:
                lab.api.delete(f"/api/v1/namespaces/default/pods/{robot.pod(a)['metadata']['name']}")
            time.sleep(1)

        for name, edits in DESIGNS.items():
            rows = []
            server = ["discovery"] if name != "static_peers" else ["camera"]
            for _ in range(reps):
                row: dict = {}
                robot = Robot(lab)
                robot.deploy(*edits, wait=False)
                row["first_start_s"] = connected(robot)
                if row["first_start_s"] is not None:
                    time.sleep(2)
                    t0 = time.time()
                    if name != "static_peers":          # only the server; the three nodes go on
                        drop(robot, "discovery")
                        time.sleep(9)
                        running = robot.report(t0, time.time())
                        row.update(lost_while_server_away=running["lost"], gap_while_server_away_s=running["gap_s"])
                    drop(robot, "perception")           # the new node must find the two old ones
                    row["new_client_s"] = connected(robot)
                robot.remove()
                robot.deploy(*edits, wait=False)
                if connected(robot) is not None:
                    time.sleep(2)
                    drop(robot, *server, "perception", "decision")
                    row["all_at_once_s"] = connected(robot)
                robot.remove()
                rows.append(row)
            out[name] = {"rows": rows}
            for k in ("first_start_s", "new_client_s", "all_at_once_s"):
                tried = [r[k] for r in rows if k in r]
                good = [v for v in tried if v is not None]
                out[name][k.removesuffix("_s")] = {"tried": len(tried), "connected": len(good),
                                                   **({"seconds": summary(good)} if good else {})}
            lost = [r["lost_while_server_away"] for r in rows if "lost_while_server_away" in r]
            if lost:
                out[name]["lost_while_server_away"] = summary([float(x) for x in lost])
    return {"wait_s": CONNECT_S, "designs": out}


# 5. Probes and QoS.

def probe_edit(liveness: str | None, readiness: str | None = "/readyz"):
    """Change the probes of the perception node. None removes a probe."""
    def edit(o):
        c = pod_spec(o["Deployment/perception"])["containers"][0]
        if liveness is None:
            del c["livenessProbe"]
        else:
            c["livenessProbe"]["httpGet"]["path"] = liveness
        if readiness is None:
            del c["readinessProbe"]
        else:
            c["readinessProbe"]["httpGet"]["path"] = readiness
    return edit


def restarts(pod: dict) -> int:
    return pod["status"]["containerStatuses"][0]["restartCount"]


@experiment(reps=5)
def probes(reps: int) -> dict:
    """A hang and a lost camera against two liveness probes. Then a pod that is never Ready, and a QoS mismatch."""
    out: dict = {"hang": {}, "camera_off": {}}
    with Lab() as lab:
        robot = Robot(lab)
        for name, live in (("no_liveness", None), ("liveness_on_executor", "/livez")):
            rows = []
            for _ in range(reps if live else 1):
                robot.deploy(probe_edit(live))
                robot.new_pod("perception")
                time.sleep(3)
                pod, t0 = robot.pod("perception"), time.time()
                os.kill(lab.container_pid(pod), signal.SIGUSR1)
                if live:
                    lab.wait(lambda: restarts(robot.pod("perception")) == 1 and lab.is_ready(robot.pod("perception")),
                             60, "restart")
                    time.sleep(1)
                else:
                    time.sleep(30)
                tr = lab.trace(since=t0, pod=pod["metadata"]["name"])
                r = robot.report(t0, time.time())
                first = {e: next((x["t"] - t0 for x in tr if x["event"] == e), None)
                         for e in ("livenessProbe", "SIGTERM", "SIGKILL", "Started")}
                rows.append({**r, "restarts": restarts(robot.pod("perception")), "detected_s": first["livenessProbe"],
                             "sigkill_s": first["SIGKILL"], "restarted_s": first["Started"]})
            out["hang"][name] = {"rows": rows, "summary": collect(rows)}

        off_s = 60.0
        for name, live in (("liveness_on_executor", "/livez"), ("liveness_on_input", "/inputz")):
            rows = []
            for _ in range(reps):
                robot.deploy(probe_edit(live))
                robot.new_pod("perception")
                time.sleep(3)
                camera = robot.objects["DaemonSet/camera"]
                t0 = time.time()
                lab.delete(camera)                  # the cable of the camera is out
                time.sleep(max(0.0, off_s - (time.time() - t0)))
                t1 = time.time()
                lab.apply(camera)
                lab.wait_ready("app=camera")
                end = time.time() + 120
                back = None
                while back is None and time.time() < end:
                    time.sleep(0.1)
                    back = next((r["t"] for r in robot.rows("decision", t1) if r.get("event") == "target"), None)
                cam = next(r["t"] for r in robot.rows("camera", t1))
                rows.append({"restarts": restarts(robot.pod("perception")), "camera_back_to_stream_s":
                             back - cam if back else None, "recovered": back is not None})
            out["camera_off"][name] = {"off_s": off_s, "rows": rows, "summary": collect(rows)}

        # Readiness does not gate DDS: a pod that is never Ready still feeds the decision node.
        robot.remove()
        robot.deploy(probe_edit("/livez", "/never"), wait=False)
        lab.wait(lambda: robot.rows("decision", time.time() - 1), 60, "stream")
        time.sleep(3)
        t0 = time.time()
        time.sleep(10)
        pod = robot.pod("perception")
        out["unready_pod_still_publishes"] = {
            "window_s": 10, "ready": lab.is_ready(pod), "messages_at_decision": sum(
                r.get("event") == "target" and pod["metadata"]["name"] in r["source"]
                for r in robot.rows("decision", t0) if r["t"] <= t0 + 10)}
        robot.remove()

        # A reliable reader refuses a best-effort writer. Kubernetes is happy unless the probe asks for the result.
        out["qos_mismatch"] = {}
        for name, ready in (("no_readiness_probe", None), ("readiness_on_output", "/readyz")):
            def mismatch(o):
                set_env(o["Deployment/perception"], IMAGE_QOS="reliable")
            robot = Robot(lab)
            robot.deploy(probe_edit("/livez", ready), mismatch, wait=False)
            lab.wait(lambda: (p := lab.pods("app=perception")) and p[0]["status"]["phase"] == "Running", 60, "pod")
            time.sleep(12)
            t0 = time.time()
            time.sleep(5)
            pod = robot.pod("perception")
            out["qos_mismatch"][name] = {
                "phase": pod["status"]["phase"], "ready": lab.is_ready(pod),
                "frames_sent": len([r for r in robot.rows("camera", t0) if r["t"] <= t0 + 5]),
                "frames_received": len([r for r in robot.rows("perception", t0) if r.get("event") == "target"]),
                "warning_in_log": [line for line in lab.logs(pod).splitlines() if "incompatible" in line.lower()][:1]}
            robot.remove()
    return out


# 6. Rolling update.

@experiment(reps=5)
def rollout(reps: int) -> dict:
    """Update the perception node with four strategies, and count what the decision node misses."""
    warmup = 3.0

    def strategy(kind: str):
        def edit(o):
            d = o["Deployment/perception"]
            set_env(d, WARMUP_S=warmup)
            c = pod_spec(d)["containers"][0]
            if kind == "recreate":
                d["spec"]["strategy"] = {"type": "Recreate"}
            if kind in ("surge_no_probe", "no_surge"):
                pass
            if kind == "surge_no_probe":
                for p in ("startupProbe", "livenessProbe", "readinessProbe"):
                    del c[p]
            if kind == "no_surge":
                d["spec"]["strategy"]["rollingUpdate"] = {"maxSurge": 0, "maxUnavailable": 1}
        return edit

    out = {}
    with Lab() as lab:
        robot = Robot(lab)
        for kind in ("recreate", "no_surge", "surge_no_probe", "surge_with_probe"):
            robot.deploy(strategy(kind))
            rows = []
            for i in range(reps):
                lab.wait(lambda: robot.report(time.time() - 1.5, time.time())["gap_s"] < 0.3, 60, "steady stream")
                time.sleep(2)

                def version(o, i=i):
                    set_env(o["Deployment/perception"], VERSION=f"{kind}-{i}")
                t0 = time.time()
                robot.deploy(strategy(kind), version)
                done = time.time()
                lab.wait(lambda: any(f"{kind}-{i}" in r.get("source", "") for r in robot.rows("decision", t0)), 60,
                         "the new version in the stream")
                time.sleep(1.5)
                rows.append({**robot.report(t0, time.time()), "rollout_s": done - t0})
                if i == 0:              # one run in detail for the figure: time and version of each target
                    example = [[round(r["t"] - t0, 3), int(f"{kind}-{i}/" in r["source"])] for r in robot.rows(
                        "decision", t0 - 1) if r.get("event") == "target" and r["t"] < t0 + 8]
            out[kind] = {"rows": rows, "summary": collect(rows), "example": example}

        # One GPU only: the second GPU node takes no pods, and the surge pod has no place.
        busy = next(n for n in ("gpu-1", "gpu-2") if n != robot.pod("perception")["spec"]["nodeName"])
        lab.api.patch(f"/api/v1/nodes/{busy}", {"spec": {"unschedulable": True}})
        t0 = time.time()

        def version(o):
            set_env(o["Deployment/perception"], VERSION="stuck")
        robot.deploy(strategy("surge_with_probe"), version, wait=False)
        time.sleep(30)
        pending = [p for p in lab.pods("app=perception") if p["status"]["phase"] == "Pending"]
        out["surge_without_free_gpu"] = {
            "window_s": 30, "pods_pending": len(pending), **robot.report(t0, time.time()),
            "message": next(c["message"] for c in pending[0]["status"]["conditions"] if c["type"] == "PodScheduled")}
    return {"warmup_s": warmup, "strategies": out}


# 7. A process dies, a node dies.

@experiment(reps=10)
def crash(reps: int) -> dict:
    """SIGKILL to the perception process, and the back-off of a container that always fails."""
    rows = []
    with Lab() as lab:
        robot = Robot(lab)
        robot.deploy()
        for i in range(reps):
            robot.new_pod("perception")         # a new pod has no back-off yet
            time.sleep(2.0 + i / reps)          # different phases of the 1 s relist
            pod, t0 = robot.pod("perception"), time.time()
            os.kill(lab.container_pid(pod), signal.SIGKILL)
            lab.wait(lambda: restarts(robot.pod("perception")) == 1 and lab.is_ready(robot.pod("perception")), 60, "restart")
            time.sleep(1)
            tr = lab.trace(since=t0, pod=pod["metadata"]["name"])
            rows.append({**robot.report(t0, time.time()),
                         "detected_s": next(r["t"] for r in tr if r["event"] == "ExitSeen") - t0,
                         "started_s": next(r["t"] for r in tr if r["event"] == "Started") - t0,
                         "same_node": robot.pod("perception")["spec"]["nodeName"] == pod["spec"]["nodeName"],
                         "same_pod": robot.pod("perception")["metadata"]["uid"] == pod["metadata"]["uid"]})
        names = [f"fails-{i}" for i in range(3)]
        for n in names:
            lab.apply(busybox(n, ["sh", "-c", "exit 1"]))
        time.sleep(170)
        loops = []
        for n in names:
            starts = [r["t"] for r in lab.trace(pod=n) if r["event"] == "Started"]
            loops.append([round(b - a, 3) for a, b in zip(starts, starts[1:])])
        state = get_pod(lab, names[0])["status"]["containerStatuses"][0]["state"]
    return {"rows": rows, "summary": collect(rows), "crash_loop": {"time_between_starts_s": loops, "state": state}}


def node_loss(variant: str, reps: int, toleration: int, replicas: int, after_s: float) -> dict:
    """Pull the network cable of the node that runs perception, and watch the cluster."""
    rows = []

    def edit(o):
        d = o["Deployment/perception"]
        pod_spec(d)["tolerations"] = tolerations(toleration)
        d["spec"]["replicas"] = replicas
        if replicas > 1:
            pod_spec(d)["topologySpreadConstraints"] = [{
                "maxSkew": 1, "topologyKey": "kubernetes.io/hostname", "whenUnsatisfiable": "ScheduleAnyway",
                "labelSelector": {"matchLabels": {"app": "perception"}}}]

    with Lab() as lab:
        robot = Robot(lab)
        robot.deploy(edit)
        for i in range(reps):
            lab.wait(lambda: len(lab.ready_nodes()) == len(lab.nodes), 120, "all nodes ready")
            robot.settle()
            time.sleep(5 + 10 * i / reps)       # different phases of the 10 s heartbeat
            victim = robot.pod("perception")
            node, t0 = victim["spec"]["nodeName"], time.time()
            net.set_link(node, up=False)
            lab.wait(lambda: node not in lab.ready_nodes(), 120, "NotReady")
            not_ready = time.time() - t0
            replacement = None
            if replicas == 1:
                name = victim["metadata"]["name"]
                lab.wait(lambda: get_pod(lab, name)["metadata"].get("deletionTimestamp"), toleration + 60, "eviction")
                evicted = time.time() - t0
                new = lab.wait_ready("app=perception", count=1, timeout=90)[0]
                replacement = {"evicted_s": evicted, "replacement_ready_s": time.time() - t0,
                               "other_node": new["spec"]["nodeName"] != node}
            time.sleep(after_s)
            t1 = time.time()
            report = robot.report(t0, t1)
            net.set_link(node, up=True)
            healed = time.time()
            removed = None
            if replicas == 1:
                lab.wait(lambda: lab.trace(since=healed, event="Removed", pod=victim["metadata"]["name"]), 90,
                         "end of the old pod")
                removed = lab.trace(since=healed, event="Removed", pod=victim["metadata"]["name"])[0]["t"] - healed
            rows.append({**report, "not_ready_s": not_ready, **(replacement or {}),
                         **({"old_pod_removed_after_reconnect_s": removed} if removed is not None else {})})
    return {"variant": variant, "toleration_s": toleration, "replicas": replicas, "rows": rows, "summary": collect(rows)}


@experiment(reps=5)
def node_loss_tolerate_5s(reps: int) -> dict:
    """Lost GPU node, the pod tolerates it for 5 s, the other GPU node is free."""
    return node_loss("tolerate_5s", reps, 5, 1, 3)


@experiment(reps=3)
def node_loss_default(reps: int) -> dict:
    """Lost GPU node with the default toleration of 300 s that the API server adds to each pod."""
    return node_loss("default_300s", reps, 300, 1, 3)


@experiment(reps=5)
def node_loss_two_replicas(reps: int) -> dict:
    """Lost GPU node with a second perception pod that already runs on the other GPU node."""
    return node_loss("two_replicas", reps, 5, 2, 5)


# 8. The edge without the cloud.

def on_robot(o: dict) -> None:
    """Move perception to the robot: the whole loop runs on the edge node."""
    spec = pod_spec(o["Deployment/perception"])
    spec["nodeSelector"] = {"nodetype": "robot"}
    spec["tolerations"] = tolerations(None)
    del spec["containers"][0]["resources"]["limits"]["nvidia.com/gpu"]


# name, copy of the pods on the disk of the agent, agent restart during the outage
API_DOWN_VARIANTS = (("agent_runs", False, False), ("agent_restarts_plain", False, True),
                     ("agent_restarts_edge", True, True))


@experiment(reps=5)
def edge_api_down(reps: int) -> dict:
    """Stop the API server for 60 s. Does the robot go on, and who repairs a crash in this time?"""
    out = {}
    for name, edge, restart_agent in API_DOWN_VARIANTS:
        rows = []
        with Lab(edge=("robot-1",) if edge else ()) as lab:
            robot = Robot(lab)
            robot.deploy(on_robot)
            for _ in range(reps):
                # After the last outage, the controller manager and the scheduler list and watch again after a
                # back-off of their own. The first new pod can then wait more than a minute.
                robot.new_pod("perception", timeout=300)
                time.sleep(3)
                pod = robot.pod("perception")
                t0 = time.time()
                lab.kill("kube-apiserver")
                time.sleep(15)
                if restart_agent:
                    lab.kill("agent-robot-1")
                    time.sleep(1)
                    lab.respawn("agent-robot-1")
                    time.sleep(4)
                t1 = time.time()
                quiet = robot.report(t0, t1)
                os.kill(lab.container_pid(pod), signal.SIGKILL)
                time.sleep(max(0.0, 60 - (time.time() - t0)))
                t2 = time.time()
                outage = robot.report(t1, t2)
                lab.respawn("kube-apiserver")
                lab.wait(lab.api_ready, 60, "API server")
                api_back = time.time()
                lab.wait(lambda: robot.report(time.time() - 1.5, time.time())["gap_s"] < 0.3, 120, "stream")
                whole = robot.report(t1, time.time())
                lab.wait(lambda: len(lab.ready_nodes()) == len(lab.nodes), 90, "nodes")
                rows.append({"lost_before_crash": quiet["lost"], "gap_before_crash_s": quiet["gap_s"],
                             "repaired_without_api": not outage["open"], "gap_after_crash_s": whole["gap_s"],
                             "lost_after_crash": whole["lost"], "api_away_s": api_back - t0})
        out[name] = {"rows": rows, "repaired_without_api": sum(r["repaired_without_api"] for r in rows), "runs": len(rows),
                     "summary": collect(rows)}
    return {"outage_s": 60, "crash_at_s": "15 (plus 5 when the agent restarts)", "variants": out}


def dns_on_each_node(lab: Lab) -> None:
    """CoreDNS on each node, and the DNS Service answers from the node of the caller only.

    CoreDNS uses the network of the node, as NodeLocal DNSCache does. A DNS pod on the pod bridge would not work
    here: its answer goes straight over the bridge, and the node cannot translate the address back. A real node
    loads the kernel module br_netfilter for this; the lab cannot load a module.
    """
    objects = load(HERE / "manifests/lab/coredns.yaml")
    d = next(o for o in objects if o["kind"] == "Deployment")
    s = next(o for o in objects if o["kind"] == "Service")
    d["kind"] = "DaemonSet"
    del d["spec"]["replicas"], pod_spec(d)["nodeSelector"]
    pod_spec(d)["hostNetwork"] = True
    # A node of the lab has no default route, so the cluster address of the API server is not reachable from
    # the network of the node. Give CoreDNS the real address, as kubeadm gives it to kube-proxy.
    set_env(d, KUBERNETES_SERVICE_HOST=lab.server.split("//")[1].split(":")[0], KUBERNETES_SERVICE_PORT="6443")
    lab.delete({"apiVersion": "apps/v1", "kind": "Deployment", "metadata": {"name": "coredns", "namespace": "kube-system"}})
    s["spec"]["internalTrafficPolicy"] = "Local"
    lab.apply(d, s)
    lab.wait_ready("k8s-app=kube-dns", count=len(lab.nodes), namespace="kube-system")


# name, toleration in s (None: for ever), crash while the cable is out, name check in start.sh, DNS on each node
CUT_VARIANTS = (("tolerate_5s", 5, False, True, False), ("tolerate_forever", None, False, True, False),
                ("crash_no_name_check", None, True, False, False), ("crash_name_check", None, True, True, False),
                ("crash_dns_on_robot", None, True, True, True))


@experiment(reps=5)
def edge_cut(reps: int) -> dict:
    """Cut the robot from the cluster for 90 s: evictions, and a crash while the cable is out."""
    out = {}
    cut_s, recover_s = 90.0, 90.0
    for name, seconds, crash_it, check_names, local_dns in CUT_VARIANTS:
        def edit(o, seconds=seconds, check_names=check_names):
            on_robot(o)
            for d in ("Deployment/perception", "Deployment/decision"):
                pod_spec(o[d])["tolerations"] = tolerations(seconds)
            if not check_names:
                set_env(o["Deployment/perception"], SKIP_NAME_CHECK=1)
        rows = []
        with Lab() as lab:
            if local_dns:
                dns_on_each_node(lab)
            robot = Robot(lab)
            robot.deploy(edit)
            for i in range(reps):
                if crash_it:
                    robot.new_pod("perception")         # a new pod has no back-off yet
                robot.settle(timeout=150)
                lab.wait(lambda: robot.report(time.time() - 1.5, time.time())["gap_s"] < 0.3, 90, "stream")
                time.sleep(3 + 10 * i / reps)
                before = {p["metadata"]["uid"] for p in lab.pods()}
                t0 = time.time()
                net.set_link("robot-1", up=False)
                if crash_it:
                    time.sleep(30)
                    os.kill(lab.container_pid(robot.pod("perception")), signal.SIGKILL)
                time.sleep(max(0.0, t0 + cut_s - time.time()))
                t1 = time.time()
                cut = robot.report(t0, t1)
                net.set_link("robot-1", up=True)
                lab.wait(lambda: "robot-1" in lab.ready_nodes(), 120, "robot back")
                ready = time.time() - t1
                time.sleep(5)
                try:
                    lab.wait(lambda: robot.report(time.time() - 1.5, time.time())["gap_s"] < 0.3, recover_s, "stream")
                    recovered = True
                except TimeoutError:
                    recovered = False
                time.sleep(5)
                back = robot.report(t1, time.time())
                after = {p["metadata"]["uid"] for p in lab.pods()}
                rows.append({"lost_in_cut": cut["lost"], "gap_in_cut_s": cut["gap_s"], "node_ready_after_s": ready,
                             "stream_at_reconnect": not cut["open"], "stream_after_reconnect": recovered,
                             "gap_after_reconnect_s": back["gap_s"], "lost_after_reconnect": back["lost"],
                             "stopped_after_reconnect_s": back["stopped_s"], "pods_replaced": len(before - after)})
        out[name] = {"rows": rows, "stream_at_reconnect": sum(r["stream_at_reconnect"] for r in rows),
                     "stream_after_reconnect": sum(r["stream_after_reconnect"] for r in rows), "runs": len(rows),
                     "summary": collect(rows)}
    return {"cut_s": cut_s, "crash_at_s": 30, "recover_wait_s": recover_s, "variants": out}


# 9. A bad radio link.

def packets_out(node: str) -> int:
    """IP packets that left the node through its cable."""
    text = net.sh("tc", "-s", "qdisc", "show", "dev", "eth0", ns=f"node-{node}")
    return int(re.search(r"Sent \d+ bytes (\d+) pkt \(dropped (\d+)", text).group(1))


FRAGMENT_TUNING = {"net.ipv4.ipfrag_time": "3", "net.ipv4.ipfrag_high_thresh": str(128 * 2**20)}


@experiment(reps=5)
def radio(reps: int) -> dict:
    """Packet loss on the link of the robot: three QoS settings, with and without a kernel setting."""
    out, seconds, settle_s = [], 15.0, 35.0
    with Lab() as lab:
        robot = Robot(lab)
        default = {k: net.sysctl("node-gpu-1", k) for k in FRAGMENT_TUNING}
        for mode, depth, tuned in (("best_effort", 1, False), ("reliable", 1, False), ("reliable", 20, False),
                                   ("best_effort", 1, True), ("reliable", 20, True)):
            def edit(o, mode=mode, depth=depth, tuned=tuned):
                o["ConfigMap/robot-settings"]["data"].update(IMAGE_QOS=mode, IMAGE_DEPTH=str(depth))
                if tuned:
                    pod_spec(o["Deployment/perception"])["securityContext"] = {
                        "sysctls": [{"name": k, "value": v} for k, v in FRAGMENT_TUNING.items()]}
            for node in ("gpu-1", "gpu-2"):
                for k, v in (FRAGMENT_TUNING if tuned else default).items():
                    net.sysctl(f"node-{node}", k, v)
            robot.deploy(edit)
            receiver = f"node-{robot.pod('perception')['spec']['nodeName']}"
            for loss in (0, 1, 3):
                rows = []
                net.shape("robot-1", f"delay 5ms loss {loss}%" if loss else "delay 5ms")
                time.sleep(settle_s)        # an incomplete image stays in the kernel for up to 30 s: wait for that
                for _ in range(reps):
                    t0, p0 = time.time(), packets_out("robot-1")
                    memory = []
                    while time.time() < t0 + seconds:
                        memory.append(net.fragment_memory(receiver))
                        time.sleep(0.5)
                    t1, p1 = time.time(), packets_out("robot-1")
                    time.sleep(4)
                    sent = [r["stamp"] for r in robot.rows("camera", t0 - 1) if t0 <= r["stamp"] / 1e9 <= t1]
                    got = {r["stamp"]: r["t"] - r["stamp"] / 1e9 for r in robot.rows("perception", t0 - 1)
                           if r.get("event") == "target"}
                    delays = sorted(got[s] * 1000 for s in sent if s in got)
                    rows.append({"sent": len(sent), "delivered": len(delays) / len(sent),
                                 "packets_per_image": (p1 - p0) / len(sent),
                                 "fragment_memory_mib": max(memory) / 2**20,
                                 **({"delay_p50_ms": delays[len(delays) // 2],
                                     "delay_p95_ms": delays[int(0.95 * (len(delays) - 1))]} if delays else {})})
                net.shape("robot-1", None)
                out.append({"qos": mode, "depth": depth, "tuned": tuned, "loss_percent": loss, "rows": rows,
                            "summary": collect(rows)})
            robot.remove()
    # One image is one UDP datagram, and the IP layer cuts it into packets. One lost packet loses the image.
    fragments = math.ceil((160 * 120 + 8 + 100) / 1480)
    for case in out:
        case["expected_single_try"] = (1 - case["loss_percent"] / 100) ** fragments
    return {"seconds": seconds, "packets_by_calculation": fragments, "kernel_default": default,
            "kernel_tuned": FRAGMENT_TUNING, "cases": out}


# The command line.

def meta(name: str, reps: int) -> dict:
    p = subprocess.run([sys.executable, str(HERE.parents[1] / "tools/public_export.py"), "pseudonym", os.environ.get(
        "K8SLAB_HOST", "")], capture_output=True, text=True)
    host = p.stdout.split()[-1] if p.returncode == 0 and p.stdout.split() else "not recorded"
    return {"experiment": name, "reps": reps, "date": datetime.date.today().isoformat(), "kubernetes": VERSION,
            "ros_distro": os.environ.get("ROS_DISTRO"), "rmw": "rmw_fastrtps_cpp", "kernel": os.uname().release.split("-")[0],
            "host": host, "camera_hz": 20}


def main(args: list[str]) -> int:
    if args[:1] == ["list"]:
        for name, (f, reps) in REGISTRY.items():
            print(f"{name:24s} reps {reps:2d}   {f.__doc__.splitlines()[0]}")
        return 0
    out = RESULTS
    reps = None
    names = []
    it = iter(args)
    for a in it:
        if a == "--reps":
            reps = int(next(it))
        elif a == "--out":
            out = pathlib.Path(next(it))
        else:
            names.append(a)
    if names == ["all"]:
        names = list(REGISTRY)
    for n in names:
        if n not in REGISTRY:
            raise SystemExit(f"unknown experiment {n}; see `run list`")
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        f, default = REGISTRY[n]
        k, t0 = reps or default, time.time()
        print(f"[run] {n}: {f.__doc__.splitlines()[0]}", flush=True)
        result = f(k)
        record = {"meta": {**meta(n, k), "wall_s": round(time.time() - t0, 1)}, **result}
        (out / f"{n}.json").write_text(json.dumps(record, indent=1) + "\n")
        print(f"[run] {n}: {time.time() - t0:.0f} s, wrote {out / (n + '.json')}", flush=True)
    return 0
