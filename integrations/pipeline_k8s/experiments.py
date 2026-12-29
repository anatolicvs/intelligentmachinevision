# SPDX-License-Identifier: Apache-2.0
"""The experiments of this lesson. demo.sh starts this file inside the private namespaces.

    doctor    what this machine allows
    smoke     start the cluster, run the first 2 of 50 shards, print nodes, pods and one log
    scale     the whole benchmark with 1, 4, 16 and 64 pods at a time   -> results/scale.json
    faults    end a container or delete a pod during a run              -> results/faults.json
    node      lose one of the four nodes during a run                   -> results/node_loss.json
    sif       the same shards from the SIF, started by xargs, no Kubernetes -> results/sif.json
    all       scale, faults, sif and one node loss
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import os
import pathlib
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from cluster import HERE, KUBELET_VERSION, REPO, Cluster, home, load
from worker import compare, merge_rows

REFERENCE = REPO / "real2sim2real" / "results" / "openarm_benchmark_openarm_truth.json"
SHARDS = EPISODES = 50


def scene() -> pathlib.Path:
    folder = pathlib.Path(os.environ["SCENE_DIR"])
    if not (folder / "task.json").exists():
        raise SystemExit(f"no scene in {folder}: README.md, section Prerequisites, has the download command")
    return folder


def stamp(text: str | None) -> float | None:
    return dt.datetime.fromisoformat(text).timestamp() if text else None


def machine() -> dict:
    model = next((x.split(":", 1)[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")), "")
    p = subprocess.run(["lscpu", "-p=CORE,SOCKET"], capture_output=True, text=True).stdout
    cores = len({x for x in p.splitlines() if not x.startswith("#")})
    return {"cpu_model": model, "hardware_threads": os.cpu_count(), "physical_cores": cores,
            "kernel": os.uname().release, "slurm_job": os.environ.get("SLURM_JOB_ID")}


def bench_job(name: str, parallelism: int, completions: int = SHARDS) -> dict:
    job = copy.deepcopy(load(HERE / "manifests" / "benchmark.yaml")[0])
    job["metadata"]["name"] = name
    job["spec"]["parallelism"], job["spec"]["completions"] = parallelism, completions
    job["spec"]["maxFailedIndexes"] = min(job["spec"]["maxFailedIndexes"], completions)
    return job


def job_state(c: Cluster, name: str) -> dict:
    return c.api.get(f"/apis/batch/v1/namespaces/default/jobs/{name}")


def finished(job: dict) -> str | None:
    return next((x["type"] for x in job["status"].get("conditions", [])
                 if x["type"] in ("Complete", "Failed") and x["status"] == "True"), None)


def shards_done(job: dict) -> bool:
    """All shards succeeded. The condition Complete can come later: it waits for the end of every pod."""
    return any(x["type"] in ("SuccessCriteriaMet", "Complete", "Failed") and x["status"] == "True"
               for x in job["status"].get("conditions", []))


def job_pods(c: Cluster, name: str) -> list[dict]:
    return c.pods(f"batch.kubernetes.io/job-name={name}")


def index_of(pod: dict) -> int:
    return int(pod["metadata"]["annotations"]["batch.kubernetes.io/job-completion-index"])


def running(pod: dict) -> bool:
    return pod["status"].get("phase") == "Running" and not pod["metadata"].get("deletionTimestamp")


def why(pod: dict) -> dict:
    """The reason that the kubelet gives for a failed pod."""
    s = (pod["status"].get("containerStatuses") or [{}])[0].get("state", {}).get("terminated") or {}
    return {"index": index_of(pod), "node": pod["spec"].get("nodeName"), "exit": s.get("exitCode"),
            "reason": s.get("reason") or pod["status"].get("reason"),
            "message": (s.get("message") or pod["status"].get("message") or "")[:300]}


def run_job(c: Cluster, name: str, parallelism: int, fault=None, timeout: float = 3600) -> dict:
    """Create the Job, wait for its end, merge its shards with the second Job, and compare with the file in git."""
    results = c.shared["results"]
    shutil.rmtree(results / name, ignore_errors=True)
    t0 = time.time()
    c.apply(bench_job(name, parallelism))
    event = fault(c, name) if fault else None
    c.wait(lambda: shards_done(job_state(c, name)), timeout, f"last shard of the Job {name}", period=0.1)
    done = time.time() - t0
    if event and "node" in event:
        event |= repair_node(c, name, event["node"])
    end = c.wait(lambda: finished(job_state(c, name)), timeout, f"end of the Job {name}", period=0.1)
    wall = time.time() - t0
    pods = job_pods(c, name)
    row = {"parallelism": parallelism, "end": end, "shards_done_s": done, "wall_s": wall,
           "succeeded": job_state(c, name)["status"].get("succeeded", 0),
           "pods_created": len(pods), "nodes_used": sorted({p["spec"].get("nodeName") for p in pods if p["spec"].get("nodeName")})}
    row["failed_pods"] = [why(p) for p in pods if p["status"].get("phase") == "Failed"]
    if event:
        row["event"] = event
        again = [p for p in pods if index_of(p) in event["indexes"] and p["metadata"]["uid"] not in event["uids"]]
        starts = [stamp(p["status"].get("startTime")) for p in again if p["status"].get("startTime")]
        row["retried_indexes"] = sorted({index_of(p) for p in again})
        row["first_new_pod_after_s"] = min(starts) - event["t"] if starts else None
        row["end_after_event_s"] = t0 + wall - event["t"]
    merge = load(HERE / "manifests" / "merge.yaml")[0]
    merge["metadata"]["name"] = f"{name}-merge"
    args = merge["spec"]["template"]["spec"]["containers"][0]["args"]
    args[args.index("--out=/results/bench")] = f"--out=/results/{name}"
    t1 = time.time()
    c.apply(merge)
    row["merge_end"] = c.wait(lambda: finished(job_state(c, merge["metadata"]["name"])), 120, "end of the merge")
    row["merge_wall_s"] = time.time() - t1
    merged = json.loads((results / name / "merged.json").read_text())
    row |= {k: merged[k] for k in ("table", "work_seconds", "against_reference")}
    c.delete(bench_job(name, parallelism), merge, wait=False, grace=0)
    print(json.dumps({k: v for k, v in row.items() if k != "table"}), flush=True)
    return row


def reference_map() -> dict:
    return {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "reference"},
            "data": {"reference.json": REFERENCE.read_text()}}


def write(name: str, value: dict) -> None:
    value = {"date": dt.date.today().isoformat(), "kubernetes": KUBELET_VERSION, "machine": machine(), **value}
    path = pathlib.Path(os.environ.get("RESULTS_DIR", HERE / "results")) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n")
    print(f"[demo] wrote {path.name}", flush=True)


def scale(c: Cluster) -> None:
    total = len(c.workers) * c.cpus
    rows = []
    for p, repeats in ((1, 1), (4, 3), (16, 3), (64, 3)):
        if p <= total:
            rows += [run_job(c, f"scale-{p}-{i}", p) for i in range(repeats)]
    base = rows[0]["wall_s"]
    summary = []
    for p in sorted({r["parallelism"] for r in rows}):
        w = [r["wall_s"] for r in rows if r["parallelism"] == p]
        summary.append({"parallelism": p, "runs": len(w), "wall_s_mean": statistics.mean(w), "wall_s_min": min(w),
                        "wall_s_max": max(w), "speed_up": base / statistics.mean(w)})
    write("scale", {"nodes": len(c.workers), "cpus_per_node": c.cpus, "start_s": c.started_s, "summary": summary,
                    "runs": rows})


def _pick(c: Cluster, name: str) -> dict:
    """Wait until 10 shards are done, then take a pod that has run for 2 s or more."""
    c.wait(lambda: job_state(c, name)["status"].get("succeeded", 0) >= 10, 300, "10 finished shards")

    def old_enough():
        now = time.time()
        for p in job_pods(c, name):
            s = (p["status"].get("containerStatuses") or [{}])[0].get("state", {}).get("running")
            if running(p) and s and 2 <= now - stamp(s["startedAt"]) <= 5:
                return p
        return None
    return c.wait(old_enough, 60, "a running pod")


def end_container(c: Cluster, name: str) -> dict:
    pod = _pick(c, name)
    t = time.time()
    os.kill(c.container_process(pod), 9)
    return {"what": "SIGKILL to the program of one pod", "t": t, "indexes": [index_of(pod)], "uids": [pod["metadata"]["uid"]]}


def delete_pod(c: Cluster, name: str) -> dict:
    pod = _pick(c, name)
    t = time.time()
    c.kubectl("delete", "pod", pod["metadata"]["name"], "--wait=false", "--grace-period=1")
    return {"what": "kubectl delete pod", "t": t, "indexes": [index_of(pod)], "uids": [pod["metadata"]["uid"]]}


def lose_node(c: Cluster, name: str) -> dict:
    node = _pick(c, name)["spec"]["nodeName"]
    pods = [p for p in job_pods(c, name) if running(p) and p["spec"].get("nodeName") == node]
    t = time.time()
    c.lose_node(node)
    return {"what": "one node lost with all its containers", "t": t, "node": node,
            "indexes": sorted(index_of(p) for p in pods), "uids": [p["metadata"]["uid"] for p in pods]}


def repair_node(c: Cluster, name: str, node: str) -> dict:
    """The step of an operator. The pods of a dead node stay in Terminating, because no kubelet reports their end,
    and the Job stays open. The taint out-of-service says "this machine is off": Kubernetes then removes the pods."""
    time.sleep(20)
    job = job_state(c, name)
    t = time.time()
    c.kubectl("taint", "node", node, "node.kubernetes.io/out-of-service=nodeshutdown:NoExecute")
    c.wait(lambda: finished(job_state(c, name)), 120, "end of the Job after the taint", period=0.1)
    return {"open_20_s_after_last_shard": finished(job) is None, "terminating": job["status"].get("terminating", 0),
            "complete_after_taint_s": time.time() - t}


def node_loss(c: Cluster) -> None:
    """One run for each cluster, because the node does not come back. Runs of one Slurm job share the file."""
    row = run_job(c, "node", 16, lose_node)
    path = pathlib.Path(os.environ.get("RESULTS_DIR", HERE / "results")) / "node_loss.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    same = old and old["machine"] == machine() and machine().get("slurm_job")
    write("node_loss", {"nodes": len(c.workers), "cpus_per_node": c.cpus, "runs": [*(old["runs"] if same else []), row]})


def faults(c: Cluster) -> None:
    rows = {"none": [run_job(c, f"none-{i}", 16) for i in range(3)],
            "end_container": [run_job(c, f"end-{i}", 16, end_container) for i in range(3)],
            "delete_pod": [run_job(c, f"delete-{i}", 16, delete_pod) for i in range(3)]}
    write("faults", {"nodes": len(c.workers), "cpus_per_node": c.cpus, "runs": rows})


def sif(folder: pathlib.Path, parallelisms=(16, 64)) -> None:
    """The same image and the same shards without Kubernetes: Apptainer or Singularity, started by xargs."""
    tool = shutil.which("apptainer") or shutil.which("singularity")
    rows = []
    cores = sorted(os.sched_getaffinity(0))
    for p in (x for x in parallelisms if x <= len(cores)):
        for i in range(3):
            out = folder / f"sif-{p}-{i}"
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir(parents=True)
            cmd = (f"seq 0 {SHARDS - 1} | taskset --cpu-list {','.join(map(str, cores[:p]))} xargs -P {p} -I@ env JOB_COMPLETION_INDEX=@ "
                   f"{tool} -q run --userns --bind {scene()}:/scene:ro --bind {out}:/results {home()}/r2s-bench.sif run "
                   f"--shards {SHARDS} --episodes {EPISODES}")
            t0 = time.time()
            subprocess.run(["bash", "-c", cmd], check=True, stdout=subprocess.DEVNULL)
            wall = time.time() - t0
            parts = [json.loads(f.read_text()) for f in sorted(out.glob("shard_*.json"))]
            merged = merge_rows(parts, SHARDS, EPISODES)
            row = {"parallelism": p, "wall_s": wall, "work_seconds": sum(x["seconds"] for x in parts),
                   "against_reference": compare(merged, json.loads(REFERENCE.read_text())["rows"])}
            print(json.dumps(row), flush=True)
            rows.append(row)
    write("sif", {"tool": subprocess.run([tool, "--version"], capture_output=True, text=True).stdout.strip(), "runs": rows})


def smoke(c: Cluster) -> int:
    print(c.kubectl("get", "nodes", "-o", "wide"))
    c.apply(bench_job("smoke", 2, completions=2))
    end = c.wait(lambda: finished(job_state(c, "smoke")), 180, "end of the Job smoke")
    print(c.kubectl("get", "pods", "-o", "wide"))
    print(c.kubectl("logs", job_pods(c, "smoke")[0]["metadata"]["name"]))
    print(f"[demo] the Job ended: {end}")
    return 0 if end == "Complete" else 1


def doctor() -> int:
    b = home() / "bin"
    rows = [(f"file {p.name}", p.exists()) for p in
            (b / "kubelet", b / "containerd", b / "crun", b / "cni" / "bridge", home() / "r2s-bench.tar", home() / "pause.tar",
             home() / "r2s-bench.sif", pathlib.Path(os.environ["SCENE_DIR"]) / "task.json")]
    with tempfile.TemporaryDirectory(dir="/run") as d:
        for s in ("low", "up", "work", "all"):
            os.mkdir(f"{d}/{s}")
        p = subprocess.run(["unshare", "--mount", "mount", "-t", "overlay", "overlay", "-o",
                            f"lowerdir={d}/low,upperdir={d}/up,workdir={d}/work", f"{d}/all"], capture_output=True)
    rows.append(("overlay mount without root", p.returncode == 0))
    for what, ok in rows:
        print(f"{'ok  ' if ok else 'MISS'}  {what}")
    return 0 if all(ok for _, ok in rows) else 1


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "help"
    if cmd == "doctor":
        return doctor()
    if cmd not in ("smoke", "scale", "faults", "node", "sif", "all"):
        print(__doc__)
        return 2
    workers, cpus = int(os.environ.get("WORKERS", 4)), int(os.environ.get("CPUS_PER_NODE", 16))
    if cmd == "smoke":
        workers, cpus = 2, 2
    results = pathlib.Path(os.environ.get("RUN_DIR") or home() / "runs" / (os.environ.get("SLURM_JOB_ID") or f"local-{cmd}"))
    results.mkdir(parents=True, exist_ok=True)
    if cmd != "sif":
        with Cluster({"scene": scene(), "results": results}, workers=workers, cpus=cpus, verbose=True) as c:
            c.apply(reference_map())
            if cmd == "smoke":
                return smoke(c)
            if cmd in ("scale", "all"):
                scale(c)
            if cmd in ("faults", "all"):
                faults(c)
            if cmd in ("node", "all"):         # last: the node does not come back
                node_loss(c)
    if cmd in ("sif", "all"):
        sif(results)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
