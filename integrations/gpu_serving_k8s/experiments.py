# SPDX-License-Identifier: Apache-2.0
"""The commands of serve.sh. Each one starts the cluster, does its work, stops the cluster and writes results/NAME.json."""
import copy
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

from gpu_cluster import HERE, POLICY, GpuCluster, data
from cluster import KUBELET_VERSION, load
from games import SHARDS

RUN = data() / "runs" / os.environ.get("RUN", time.strftime("%Y%m%d_%H%M%S"))
RESULTS = pathlib.Path(os.environ.get("RESULTS", RUN))
IN_A_POD = 32                     # one process can move about 35 robots
OLD, NEW = "v1", "v2"             # two versions of the policy, tags on Hugging Face
IN_TIME_S = 0.8                   # a robot makes 8 moves in this time, then it needs the next answer


# ---------------------------------------------------------------------------------------- what the robots saw

def rows(files: list[pathlib.Path], kind: str) -> list[dict]:
    found = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    return sorted((r for r in found if r["kind"] == kind), key=lambda r: r["t"])


def requests(files: list[pathlib.Path], start: float, end: float) -> dict:
    """Numbers about the requests that ended between two times."""
    sent = [r for r in rows(files, "request") if start <= r["t"] + r["s"] < end]
    seconds = sorted(r["s"] for r in sent if r["ok"])
    share = lambda q: round(seconds[min(len(seconds) - 1, int(q * len(seconds)))], 3)  # noqa: E731
    return {"requests": len(sent), "failed": sum(not r["ok"] for r in sent),
            "answers_per_s": round(len(seconds) / (end - start), 1), "median_s": share(.5), "p95_s": share(.95),
            "slowest_s": round(seconds[-1], 3), "servers": len({r["server"] for r in sent if r["ok"]})}


def games(files: list[pathlib.Path]) -> dict:
    """Games that one version played from the first to the last move."""
    out = {}
    for g in rows(files, "game"):
        if len(g["versions"]) == 1:
            n = out.setdefault(g["versions"][0], {"games": 0, "won": 0})
            n["games"] += 1
            n["won"] += g["won"]
    return out


# ---------------------------------------------------------------------------------------- what the cluster does

def deploy(c: GpuCluster, version: str, servers: int, **settings: str) -> float:
    """The servers of one version. `settings` changes values of the manifest, for example PASSES="100".
    Returns the seconds until every server is ready."""
    start = time.time()
    service, deployment = copy.deepcopy(load(HERE / "manifests" / "policy.yaml"))
    deployment["spec"]["replicas"] = servers
    for variable in deployment["spec"]["template"]["spec"]["containers"][0]["env"]:
        variable["value"] = {"MODEL_VERSION": version, **settings}.get(variable["name"], variable["value"])
    c.apply(service, deployment)
    c.kubectl("rollout", "status", "deployment/policy", "--timeout=300s")   # until no server of the old settings is left
    return round(time.time() - start, 1)


def build_engine(c: GpuCluster, version: str) -> bool:
    """One pod builds the TensorRT engine before several servers read it. False: this GPU is too old for TensorRT."""
    ask = ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
    if float(subprocess.run(ask, capture_output=True, text=True).stdout.split()[0]) < 7.5:
        return False
    c.apply({"apiVersion": "v1", "kind": "Pod", "metadata": {"name": f"engine-{version}"}, "spec": {"restartPolicy": "Never",
        "containers": [{"name": "build", "image": POLICY, "imagePullPolicy": "Never", "resources": {"limits": {"nvidia.com/gpu": 1}},
                        "command": ["python", "bench.py", f"/models/{version}", "--engine", "tensorrt", "--robots", "1", "--repeats", "1"],
                        "volumeMounts": [{"name": "models", "mountPath": "/models"}]}],
        "volumes": [{"name": "models", "hostPath": {"path": "/var/lib/r2s/models", "type": "Directory"}}]}})
    c.kubectl("wait", "--for=jsonpath={.status.phase}=Succeeded", f"pod/engine-{version}", "--timeout=600s")
    return True


def robots(c: GpuCluster, name: str, count: int, seconds: float) -> list[pathlib.Path]:
    """Start simulated robots in pods of their own. Each pod writes one file."""
    url = "http://" + c.api.get("/api/v1/namespaces/default/services/policy")["spec"]["clusterIP"]
    files = []
    for first in range(0, count, IN_A_POD):
        pod = f"{name}-{first}"
        c.apply({"apiVersion": "v1", "kind": "Pod", "metadata": {"name": pod, "labels": {"app": "robots", "group": name}}, "spec": {
            "restartPolicy": "Never",
            "containers": [{"name": "robots", "image": POLICY, "imagePullPolicy": "Never",
                            "command": ["python", "player.py", "--url", url, "--robots", str(min(IN_A_POD, count - first)),
                                        "--first", str(first), "--seconds", str(seconds), "--out", f"/runs/{pod}.jsonl"],
                            "volumeMounts": [{"name": "runs", "mountPath": "/runs"}]}],
            "volumes": [{"name": "runs", "hostPath": {"path": "/var/lib/r2s/runs", "type": "Directory"}}]}})
        files.append(RUN / f"{pod}.jsonl")
    c.wait(lambda: all(f.exists() and f.stat().st_size for f in files), 60, "first request of every robot pod")
    return files


def wait_for_robots(c: GpuCluster, name: str, seconds: float) -> None:
    def ended() -> bool:
        phases = [p["status"]["phase"] for p in c.pods(f"group={name}")]
        if "Failed" in phases:
            raise RuntimeError(c.kubectl("logs", "-l", f"group={name}", check=False)[-1500:])
        return all(p == "Succeeded" for p in phases)
    c.wait(ended, seconds, f"end of {name}", period=0.5)


# ---------------------------------------------------------------------------------------- the commands

def smoke(c: GpuCluster) -> dict:
    """One server for each GPU, four robots for each server, 20 seconds."""
    ready = deploy(c, OLD, c.gpus())
    print(c.kubectl("get", "pods", "-o", "wide"))
    files, start = robots(c, "smoke", 4 * c.gpus(), 20), time.time()
    wait_for_robots(c, "smoke", 60)
    return {"ready_s": ready, **requests(files, start, start + 15)}


def passes(c: GpuCluster) -> dict:
    """Does the policy win as often when its network runs fewer times for one answer? 500 games for each setting."""
    settings = (100, 20, 10, 5)
    c.apply({"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": "passes"}, "spec": {
        "completionMode": "Indexed", "completions": len(settings) * SHARDS, "parallelism": c.gpus(), "backoffLimitPerIndex": 1,
        "maxFailedIndexes": 0, "template": {"metadata": {"labels": {"app": "games"}}, "spec": {"restartPolicy": "Never", "containers": [{
            "name": "games", "image": POLICY, "imagePullPolicy": "Never", "resources": {"limits": {"nvidia.com/gpu": 1}},
            "command": ["python", "games.py", f"/models/{NEW}", "/runs", *map(str, settings)],
            "volumeMounts": [{"name": n, "mountPath": f"/{n}"} for n in ("models", "runs")]}],
            "volumes": [{"name": n, "hostPath": {"path": f"/var/lib/r2s/{n}", "type": "Directory"}} for n in ("models", "runs")]}}}})
    start = time.time()
    c.kubectl("wait", "--for=condition=complete", "job/passes", "--timeout=3600s")
    found = [json.loads(f.read_text()) for f in RUN.glob("games-*.json")]
    rows = [{"passes": n, "games": sum(len(r["won"]) for r in found if r["passes"] == n),
             "won": sum(sum(r["won"]) for r in found if r["passes"] == n)} for n in settings]
    return {"model": NEW, "seconds": round(time.time() - start), "settings": rows}


def gather(c: GpuCluster) -> dict:
    """32 robots ask one server. Does it help to wait 20 ms for more robots before each pass?"""
    rows = []
    for n in ("100", "10"):
        for wait in ("0", "20"):
            deploy(c, OLD, 1, PASSES=n, GATHER_MS=wait)
            files, start = robots(c, f"gather-{n}-{wait}", 32, 30), time.time() + 5
            wait_for_robots(c, f"gather-{n}-{wait}", 90)
            rows.append({"passes": int(n), "gather_ms": int(wait), **requests(files, start, start + 22)})
            print(rows[-1], flush=True)
    return {"rows": rows}


def scale(c: GpuCluster) -> dict:
    """The number of robots grows until the answers come too late. Once for each form of the network and number of GPUs."""
    out, most = [], IN_A_POD * (len(os.sched_getaffinity(0)) // 2)      # half of the CPU cores move robots
    forms = [("100", "pytorch"), ("100", "tensorrt"), ("10", "pytorch")]
    if not build_engine(c, OLD):
        forms.pop(1)
    for n, engine in forms:
        for servers in [k for k in (1, 2, 4, 8) if k <= c.gpus()]:
            deploy(c, OLD, servers, PASSES=n, ENGINE=engine)
            for count in [servers * each for each in (32, 64, 128, 192, 256, 384, 512, 768, 1024) if servers * each <= most]:
                name = f"scale-{engine}-{n}-{servers}-{count}"
                files, start = robots(c, name, count, 25), time.time() + 3
                wait_for_robots(c, name, 90)
                out.append({"passes": int(n), "engine": engine, "servers": servers, "robots": count, **requests(files, start, start + 20)})
                print(out[-1], flush=True)
                if out[-1]["p95_s"] > IN_TIME_S:
                    break
    return {"in_time_s": IN_TIME_S, "levels": out}


def update(c: GpuCluster) -> dict:
    """The robots play without a break. Version v1 serves first, then v2, then v1 again."""
    phase_s, count, marks = 150, 16 * c.gpus(), []

    def mark(event: str) -> None:
        marks.append({"t": time.time(), "event": event})
        print(event, flush=True)

    def change(event: str, *command: str) -> None:
        mark(f"{event}: start")
        c.kubectl(*command)
        c.kubectl("rollout", "status", "deployment/policy", "--timeout=300s")
        mark(f"{event}: end")

    deploy(c, OLD, c.gpus())
    files = robots(c, "update", count, 3 * phase_s + 120)
    mark("robots play")
    time.sleep(phase_s)
    change("update to v2", "set", "env", "deployment/policy", f"MODEL_VERSION={NEW}")
    time.sleep(phase_s)
    change("back to v1", "rollout", "undo", "deployment/policy")
    time.sleep(phase_s / 2)
    end = time.time()
    wait_for_robots(c, "update", 200)
    return {"robots": count, "marks": marks, "games": games(files), **requests(files, marks[0]["t"], end)}


def fault(c: GpuCluster) -> dict:
    """One server process dies while the robots play."""
    deploy(c, OLD, c.gpus())
    files, start = robots(c, "fault", 16 * c.gpus(), 90), time.time()
    time.sleep(20)
    victim = c.pods("app=policy")[0]
    os.kill(c.container_process(victim), signal.SIGKILL)
    killed = time.time()
    c.wait(lambda: not c.is_ready(c.api.get(f"/api/v1/namespaces/default/pods/{victim['metadata']['name']}")), 30, "loss of the server")
    noticed = time.time()
    c.wait_ready("app=policy", count=c.gpus(), timeout=120)
    ready = time.time()
    wait_for_robots(c, "fault", 120)
    return {"noticed_s": round(noticed - killed, 2), "ready_again_s": round(ready - killed, 1),
            "before": requests(files, start, killed), "after": requests(files, killed, ready)}


def machine() -> dict:
    ask = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    gpus = subprocess.run(ask, capture_output=True, text=True).stdout.splitlines()
    return {"gpus": len(gpus), "gpu": gpus[0].split(", ")[0], "driver": gpus[0].split(", ")[1], "cpus": len(os.sched_getaffinity(0)),
            "kubernetes": KUBELET_VERSION, "date": time.strftime("%Y-%m-%d"), "slurm_job": os.environ.get("SLURM_JOB_ID")}


def main() -> None:
    commands = {f.__name__: f for f in (smoke, passes, gather, scale, update, fault)}
    names = sys.argv[1:]
    if not names or set(names) - set(commands):
        sys.exit("\n".join(["use one or more of:", *(f"  {n:8}{f.__doc__}" for n, f in commands.items())]))
    RUN.mkdir(parents=True, exist_ok=True)
    with GpuCluster({"models": data() / "models", "runs": RUN}, cpus=len(os.sched_getaffinity(0))) as c:
        for name in names:
            try:
                result = {"machine": machine(), "cluster_start_s": round(c.started_s["gpus"], 1), **commands[name](c)}
            except Exception:
                for text in (c.kubectl("get", "pods", "-A", "-o", "wide", check=False), c.kubectl("describe", "pods", check=False)[-3000:],
                             c.kubectl("logs", "-l", "app=policy", "--tail=30", check=False)):
                    print(text, file=sys.stderr)
                raise
            file = RESULTS / f"{name}.json"
            file.write_text(json.dumps(result, indent=1) + "\n")
            print(json.dumps(result), f"-> {file}", sep="\n")


if __name__ == "__main__":
    main()
