# SPDX-License-Identifier: Apache-2.0
"""Build the figures and the tables of README.md from results/*.json.

    pixi run --frozen -e ros python integrations/ros_k8s/report.py            # figures, and the tables in README.md
    pixi run --frozen -e ros python integrations/ros_k8s/report.py --check    # exit 1 when README.md is out of date
    pixi run --frozen -e ros python integrations/ros_k8s/report.py --tests FILE.xml   # first: counts of `lab.sh test`

Each table stands in README.md between `<!-- table:NAME -->` and `<!-- /table -->`. Do not edit it by hand.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
RESULTS, FIGURES, README = HERE / "results", HERE / "figures", HERE / "README.md"
# Slots 1 to 3 and 8 of a palette that is checked for color blindness; text always stays dark.
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def num(x: float, digits: int = 2) -> str:
    return f"{x:,.{digits}f}"


def ci(s: dict, digits: int = 2) -> str:
    """Mean and 95 % interval, or the range when all runs agree or only one run exists."""
    if s["n"] > 1 and s["max"] - s["min"] > 10 ** -digits / 2:
        return f"{num(s['mean'], digits)} ± {num(s['ci95'][1] - s['mean'], digits)}"
    return num(s["mean"], digits)


def table(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def cases() -> list[tuple[str, str, dict]]:
    """Each fault or change: (text, file, summary of one variant)."""
    roll = load("rollout")["strategies"]
    edge = load("edge_api_down")["variants"]
    return [
        ("Update, new pod first, readiness probe", "rollout", roll["surge_with_probe"]["summary"]),
        ("Lost GPU node, second pod on another node", "node_loss_two_replicas", load("node_loss_two_replicas")["summary"]),
        ("Deleted perception pod", "reconcile", load("reconcile")["summary"]),
        ("Killed process, API server away", "edge_api_down", {
            "gap_s": edge["agent_runs"]["summary"]["gap_after_crash_s"],
            "lost": edge["agent_runs"]["summary"]["lost_after_crash"]}),
        ("Killed process (SIGKILL)", "crash", load("crash")["summary"]),
        ("Update, new pod first, no probe", "rollout", roll["surge_no_probe"]["summary"]),
        ("Update, old pod first (`Recreate`)", "rollout", roll["recreate"]["summary"]),
        ("Hung executor, liveness probe on the executor", "probes",
         load("probes")["hang"]["liveness_on_executor"]["summary"]),
        ("Lost GPU node, toleration 5 s", "node_loss_tolerate_5s", load("node_loss_tolerate_5s")["summary"]),
        ("Lost GPU node, default toleration 300 s", "node_loss_default", load("node_loss_default")["summary"]),
    ]


# Tables.

def t_overview() -> str:
    return table(["Fault or change", "Runs", "Longest time without a target (s)", "Lost frames", "Results file"], [
        [text, s["gap_s"]["n"], ci(s["gap_s"]), ci(s["lost"], 0), f"`{file}.json`"] for text, file, s in cases()])


def t_reconcile() -> str:
    s = load("reconcile")["summary"]
    steps = (("bound_s", "The scheduler bound the new pod to a node"), ("sandbox_s", "The pod has a network and an address"),
             ("started_s", "The process started"), ("startup_probe_s", "The startup probe passed: ROS 2 runs"),
             ("ready_s", "The readiness probe passed: a target went out"))
    return table(["Event", "Time after the deletion (s)"], [[text, ci(s[k], 3)] for k, text in steps])


def t_placement() -> str:
    d = load("placement")["scheduler"]
    rows = []
    for key, wish in (("robot-label", "label `nodetype=robot`"), ("gpu-first", "1 GPU"), ("gpu-second", "1 GPU"),
                      ("gpu-third", "1 GPU"), ("gpu-on-robot", "1 GPU and `nodetype=robot`"),
                      ("cloud-no-toleration", "`nodetype=cloud`"), ("cloud-toleration", "`nodetype=cloud` and a toleration"),
                      ("memory-64Gi", "64 GiB of memory"), ("robot-cpu-1", "1 CPU on the robot"),
                      ("robot-cpu-2", "1 CPU on the robot"), ("robot-cpu-3", "1 CPU on the robot"),
                      ("robot-cpu-4", "1 CPU on the robot"), ("robot-no-request", "the robot, no request")):
        r = d[key]
        message = "-" if r["node"] else "`" + r["message"].split(" preemption:")[0] + "`"
        rows.append([f"`{key}`", wish, r["node"] or "stays `Pending`", message])
    return table(["Pod", "It asks for", "Node", "Answer of the scheduler"], rows)


def t_discovery() -> str:
    d = load("discovery")["table"]
    names = {"multicast": "Multicast (default)", "static_peer": "`ROS_STATIC_PEERS`", "discovery_server":
             "`ROS_DISCOVERY_SERVER`", "localhost": "`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`",
             "wrong_domain": "Multicast, different `ROS_DOMAIN_ID`"}

    def cell(network, method, same):
        r = next(x for x in d if (x["network"], x["pods"], x["method"], x["same_node"]) == (network, "pods", method, same))
        return f"{r['received']} of {r['runs']}" + (f", {num(r['first_message_s']['mean'])} s" if r["received"] else "")
    return table(["Discovery", "Routed, same node", "Routed, two nodes", "Flat, same node", "Flat, two nodes"], [
        [names[m], *(cell(n, m, s) for n in ("routed", "flat") for s in (True, False))] for m in names])


def t_host_network() -> str:
    d = load("discovery")["table"]
    rows = []
    for kind, text in (("host_network", "`hostNetwork: true`"), ("host_network_host_ipc",
                                                                 "`hostNetwork: true` and `hostIPC: true`")):
        r = next(x for x in d if x["pods"] == kind)
        rows.append([text, f"{r['received']} of {r['runs']}"])
    return table(["Two pods on one node", "Runs with a message"], rows)


DESIGN_NAMES = {"one_server_headless": "One server, headless Service", "one_server_pod_network":
                "One server, Service with cluster IP", "one_server_host_network": "One server, host network",
                "static_peers": "No server, static peers", "two_servers": "Two servers, host network (our manifest)"}


def t_discovery_restart() -> str:
    d = load("discovery_restart")["designs"]

    def cell(x):
        if not x["tried"]:
            return "not reached"
        return frac(x) + (f", {num(x['seconds']['mean'], 1)} s" if x["connected"] else "")

    def lost(k):
        return ci(d[k]["lost_while_server_away"], 0) if "lost_while_server_away" in d[k] else "no server"
    return table(["Design", "First start", "Lost frames while the server is away", "Server replaced, then a client",
                  "Server and two clients replaced at once"], [
        [DESIGN_NAMES[k], cell(d[k]["first_start"]), lost(k), "no server" if k == "static_peers" else
         cell(d[k]["new_client"]), cell(d[k]["all_at_once"])] for k in DESIGN_NAMES])


def t_hang() -> str:
    d = load("probes")["hang"]
    a, b = d["no_liveness"]["rows"][0], d["liveness_on_executor"]["summary"]
    return table(["Probe design", "Detected (s)", "SIGKILL (s)", "New process (s)", "Longest time without a target (s)"], [
        ["No liveness probe", "never", "never", "never", f"more than {num(a['gap_s'], 0)} (end of the test)"],
        ["Liveness probe on the executor", *(ci(b[k]) for k in ("detected_s", "sigkill_s", "restarted_s", "gap_s"))]])


def t_camera_off() -> str:
    d = load("probes")["camera_off"]
    return table(["Liveness probe asks", "Restarts of perception", "Camera back to first target (s)"], [
        [text, ci(d[k]["summary"]["restarts"], 0), ci(d[k]["summary"]["camera_back_to_stream_s"])]
        for k, text in (("liveness_on_executor", "Does my executor run? (`/livez`)"),
                        ("liveness_on_input", "Is my input fresh? (`/inputz`)"))])


def t_rollout() -> str:
    d = load("rollout")["strategies"]
    names = {"recreate": "`Recreate`", "no_surge": "`maxSurge: 0`, `maxUnavailable: 1`", "surge_no_probe":
             "`maxSurge: 1`, no probe", "surge_with_probe": "`maxSurge: 1`, readiness probe (our manifest)"}
    return table(["Strategy", "Kubernetes reports the end after (s)", "Longest time without a target (s)", "Lost frames",
                  "Frames with two answers"], [
        [names[k], ci(d[k]["summary"]["rollout_s"]), ci(d[k]["summary"]["gap_s"]), ci(d[k]["summary"]["lost"], 0),
         ci(d[k]["summary"]["duplicates"], 0)] for k in names])


def t_node_loss() -> str:
    rows = []
    for name, text in (("node_loss_default", "1 pod, toleration 300 s (default)"),
                       ("node_loss_tolerate_5s", "1 pod, toleration 5 s"),
                       ("node_loss_two_replicas", "2 pods on 2 nodes")):
        s = load(name)["summary"]
        rows.append([text, s["gap_s"]["n"], ci(s["not_ready_s"], 1), ci(s["evicted_s"], 1) if "evicted_s" in s else "-",
                     ci(s["replacement_ready_s"], 1) if "replacement_ready_s" in s else "-", ci(s["gap_s"], 1 if
                     s["gap_s"]["mean"] > 1 else 2), ci(s["lost"], 0)])
    return table(["Setup", "Runs", "Node `NotReady` (s)", "Pod evicted (s)", "New pod Ready (s)",
                  "Longest time without a target (s)", "Lost frames"], rows)


def t_api_down() -> str:
    d = load("edge_api_down")["variants"]
    names = {"agent_runs": "The agent keeps running", "agent_restarts_plain": "The agent restarts too",
             "agent_restarts_edge": "The agent restarts, with a copy on its disk"}
    return table(["In the 60 s without an API server", "Lost frames before the crash", "Crash repaired without the API server",
                  "Time without a target after the crash (s)"], [
        [names[k], ci(d[k]["summary"]["lost_before_crash"], 0), f"{d[k]['repaired_without_api']} of {d[k]['runs']}",
         ci(d[k]["summary"]["gap_after_crash_s"])] for k in names])


def t_edge_cut() -> str:
    d = load("edge_cut")["variants"]
    names = {"tolerate_5s": "Toleration 5 s, no crash", "tolerate_forever": "Toleration without a limit, no crash",
             "crash_no_name_check": "Crash, no name check at the start", "crash_name_check":
             "Crash, name check at the start", "crash_dns_on_robot": "Crash, name check, DNS also on the robot"}
    return table(["Variant", "Stream runs at the end of the cut", "Stream runs 90 s after the cut",
                  "Pods replaced after the cut", "Longest time without a target in the cut (s)",
                  "Longest time without a target after the cut (s)"], [
        [names[k], f"{d[k]['stream_at_reconnect']} of {d[k]['runs']}", f"{d[k]['stream_after_reconnect']} of {d[k]['runs']}",
         ci(d[k]["summary"]["pods_replaced"], 0), ci(d[k]["summary"]["gap_in_cut_s"]),
         ci(d[k]["summary"]["gap_after_reconnect_s"])] for k in names])


def radio_name(c: dict) -> str:
    qos = "best effort" if c["qos"] == "best_effort" else f"reliable, queue {c['depth']}"
    return qos + (", kernel tuned" if c["tuned"] else "")


def t_radio() -> str:
    d = load("radio")
    groups: dict[str, dict] = {}
    for c in d["cases"]:
        groups.setdefault(radio_name(c), {})[c["loss_percent"]] = c["summary"]
    expect = {c["loss_percent"]: c["expected_single_try"] for c in d["cases"]}
    rows = [["calculation for one try", *(num(100 * expect[p], 0) for p in (0, 1, 3)), "", "", ""]]
    for name, g in groups.items():
        rows.append([name, *(num(100 * g[p]["delivered"]["mean"], 0) for p in (0, 1, 3)),
                     *(num(g[p]["delay_p95_ms"]["mean"], 0) if "delay_p95_ms" in g[p] else "-" for p in (1, 3)),
                     num(g[3]["fragment_memory_mib"]["max"], 1)])
    return table(["Images", "Delivered at 0 % loss (%)", "at 1 % (%)", "at 3 % (%)", "Delay p95 at 1 % (ms)",
                  "Delay p95 at 3 % (ms)", "Incomplete packets in the kernel at 3 % (MiB)"], rows)


def t_upstream() -> str:
    d = load("upstream_manifests")["table"]
    why = {"kind-multiple-node.yaml": "It is the input of the `kind` program, not an object of the Kubernetes API.",
           "ros2-kruise-cloneset.yaml": "The kind `CloneSet` exists only after the installation of OpenKruise.",
           "ros2-kruise-daemonset.yaml": "This `DaemonSet` belongs to `apps.kruise.io`, so it also needs OpenKruise."}
    return table(["File", "Objects", "Server-side dry run", "Reason"], [
        [f"`{r['file']}`", r["objects"], "not an API object" if r["file"].startswith("kind-") else r["verdict"],
         why.get(r["file"], "-")] for r in d])


UPSTREAM = "https://github.com/fujitatomoya/ros_k8s/blob/ce1f4c7762a407c6200a6b53a541825f4974823b/"


def frac(x: dict) -> str:
    return f"{x['connected']} of {x['tried']}"


def t_nodes() -> str:
    addresses = {"cloud": "172.30.0.10", "robot-1": "172.30.0.11", "gpu-1": "172.30.0.12", "gpu-2": "172.30.0.13"}
    rows = []
    for name, n in load("placement")["nodes"].items():
        cap, alloc = n["capacity"], n["allocatable"]
        taints = ", ".join(f"taint `{t['key']}:{t['effect']}`" for t in n["taints"])
        labels = ", ".join(f"`{k}={v}`" for k, v in n["labels"].items())
        mem = f"{int(cap['memory'].removesuffix('Gi'))} GiB ({int(alloc['memory'].removesuffix('Gi'))} GiB)"
        rows.append([f"`{name}`", addresses[name], f"{cap['cpu']} ({alloc['cpu']})", mem,
                     labels + (", " + taints if taints else ""), cap.get("nvidia.com/gpu", "none")])
    return table(["Node", "Address", "CPU (allocatable)", "Memory (allocatable)", "Labels and taints", "`nvidia.com/gpu`"],
                 rows)


def t_claims() -> str:
    rec, roll = load("reconcile")["summary"], load("rollout")["strategies"]
    pl, disc = load("placement"), {(r["network"], r["pods"], r["method"], r["same_node"]): r for r in load("discovery")["table"]}
    dr, pr = load("discovery_restart")["designs"], load("probes")
    n5, n2, nd = (load(f"node_loss_{k}")["summary"] for k in ("tolerate_5s", "two_replicas", "default"))
    api, cut = load("edge_api_down")["variants"], load("edge_cut")["variants"]
    up = load("upstream_manifests")["table"]
    radio = {(c["qos"], c["depth"], c["tuned"], c["loss_percent"]): c["summary"]["delivered"]["mean"]
             for c in load("radio")["cases"]}

    def runs(r):
        return f"{r['received']} of {r['runs']}"
    rows = [
        ["Kubernetes replaces a deleted perception pod without help.",
         f"New pod Ready after {ci(rec['ready_s'])} s; {ci(rec['gap_s'])} s without a target; {rec['ready_s']['n']} runs.",
         "`reconcile.json`"],
        ["The scheduler keeps one GPU for one pod and says why a pod waits.",
         "Third pod with `nvidia.com/gpu: 1`: `" + pl["scheduler"]["gpu-third"]["message"].split(". preemption")[0] + "`.",
         "`placement.json`"],
        ["Multicast discovery stops at the node in a routed pod network.",
         f"Two nodes: {runs(disc[('routed', 'pods', 'multicast', False)])} runs with an image, against "
         f"{runs(disc[('flat', 'pods', 'multicast', False)])} in the flat network.", "`discovery.json`"],
        ["Two discovery servers on the host network survive a restart of everything.",
         f"Server and two nodes replaced at once: {frac(dr['two_servers']['all_at_once'])} connected; one server in the "
         f"pod network: {frac(dr['one_server_pod_network']['all_at_once'])}.", "`discovery_restart.json`"],
        ["A readiness probe and `maxSurge: 1` update perception without a gap.",
         f"Longest time without a target {ci(roll['surge_with_probe']['summary']['gap_s'])} s, "
         f"{ci(roll['surge_with_probe']['summary']['lost'], 0)} lost frames; `Recreate`: "
         f"{ci(roll['recreate']['summary']['gap_s'])} s.", "`rollout.json`"],
        ["A liveness probe on the executor repairs a hang; a probe on the input does harm.",
         f"Hang found after {ci(pr['hang']['liveness_on_executor']['summary']['detected_s'])} s. Camera off for 60 s: "
         f"{ci(pr['camera_off']['liveness_on_input']['summary']['restarts'], 0)} needless restarts.", "`probes.json`"],
        ["A second perception pod hides a lost GPU node.",
         f"Two pods: {ci(n2['gap_s'])} s without a target. One pod: {ci(n5['gap_s'], 1)} s with a 5 s toleration, "
         f"{ci(nd['gap_s'], 0)} s with the default 300 s.", "`node_loss_*.json`"],
        ["The robot works on without the API server.",
         f"60 s outage: {ci(api['agent_runs']['summary']['lost_before_crash'], 0)} lost frames; a crash in the outage "
         f"repaired {api['agent_runs']['repaired_without_api']} of {api['agent_runs']['runs']} times.",
         "`edge_api_down.json`"],
        ["A short toleration on an edge node breaks a working loop after a network cut.",
         f"90 s cut, toleration 5 s: {ci(cut['tolerate_5s']['summary']['pods_replaced'], 0)} pods replaced after the "
         f"cut; without a limit: {ci(cut['tolerate_forever']['summary']['pods_replaced'], 0)}.", "`edge_cut.json`"],
        ["On a lossy link, reliable images need kernel settings for IP fragments.",
         f"3 % loss, reliable with a queue of 20: {num(100 * radio[('reliable', 20, False, 3)], 0)} % of the images "
         f"arrive; with the tuned kernel: {num(100 * radio[('reliable', 20, True, 3)], 0)} %.", "`radio.json`"],
        ["The upstream manifests are valid Kubernetes objects.",
         f"{sum(r['verdict'] == 'passes' for r in up)} of {len(up)} files pass a server-side dry run; "
         f"{sum(r['verdict'] == 'passes with the CRD' for r in up)} need the OpenKruise definitions.",
         "`upstream_manifests.json`"],
    ]
    return table(["Claim", "Evidence", "Results file"], rows)


def t_experiments() -> str:
    sys.path.insert(0, str(HERE))
    from experiments import REGISTRY

    rows = []
    for name, (f, reps) in REGISTRY.items():
        path = RESULTS / f"{name}.json"
        wall = "-"
        if path.exists():
            meta = json.loads(path.read_text())["meta"]
            wall = f"{meta['wall_s'] / 60:.1f}"
            if meta.get("variants_in_parallel_processes"):
                wall += f", {meta['variants_in_parallel_processes']} variants at the same time"
        rows.append([f"`{name}`", reps, f.__doc__.splitlines()[0], wall])
    return table(["Name", "Repetitions", "What it measures", "Minutes for the run of this page"], rows)


def t_limits() -> str:
    d = load("placement")
    mem, cpu = d["memory_limit"], d["cpu_limit"]
    oom = sum(r["reason"] == "OOMKilled" for r in mem["rows"])
    lr = d["limits_become_requests"]
    return table(["Container", "Limit", "Result"], [
        ["Needs 200 MiB", mem["limit"] + " memory", f"`OOMKilled`, exit code 137, in {oom} of {len(mem['rows'])} runs"],
        ["Busy loop", f"{cpu['limit_cpus']} CPU", f"uses {ci(cpu['used_cpus'])} CPU in {cpu['used_cpus']['n']} samples of 1 s"],
        ["Only limits: `cpu: 100m`, `memory: 64Mi`", "-",
         f"requests become `cpu: {lr['requests']['cpu']}`, `memory: {lr['requests']['memory']}`; class "
         f"`{d['scheduler']['guaranteed']['qos_class']}`"]])


def t_crash() -> str:
    s = load("crash")["summary"]
    return table(["Step after SIGKILL", "Time (s)"], [
        ["The agent sees that the process ended", ci(s["detected_s"])],
        ["The new process starts", ci(s["started_s"])],
        ["Longest time without a target", ci(s["gap_s"])],
        ["Lost frames", ci(s["lost"], 0)]])


def t_crash_loop() -> str:
    d = load("crash")["crash_loop"]
    loops = d["time_between_starts_s"]
    rows = [[f"{i + 1} to {i + 2}", num(sum(x[i] for x in loops) / len(loops), 1)] for i in range(min(map(len, loops)))]
    rows.append(["state after 170 s", "`" + d["state"]["waiting"]["message"] + "`"])
    return table(["Starts", "Time between them (s)"], rows)


def t_upstream_run() -> str:
    d = load("upstream_run")

    def counts(r: dict, pairs: bool = False) -> str:
        out = []
        for key, n in sorted(r["messages"].items()):
            pod, node = key.split(" on ")
            name = pod.split("/")[-1]
            if pairs:
                talker = next(v for k, v in r["talkers"].items() if k.startswith(name.replace("listener", "talker")))
                name += " (same node)" if talker == node else " (other node)"
            out.append(f"{name}: {n}")
        return "; ".join(out)
    names = {"ros2-sample": "`ros2-sample.yaml`: 3 talkers, 3 listeners, multicast",
             "ros2-localhost": "`ros2-localhost.yaml`: `LOCALHOST` in each pod",
             "ros2-domain-configmap": "`ros2-domain-configmap.yaml`: domains 5 and 10 from a ConfigMap",
             "ros2-fastdds-discovery-server": "`ros2-fastdds-discovery-server*.yaml`: two servers, headless Services",
             "ros2-data-sharing": "`ros2-data-sharing.yaml`: zero copy in one pod",
             "ros2-security": "`ros2-security-*.yaml`: SROS 2 enclaves"}
    rows = []
    for k, text in names.items():
        cells = []
        for mode in ("routed", "flat"):
            r = d[mode].get(k)
            if r is None:
                cells.append("not run")
            elif k == "ros2-security":
                cells.append(f"restarts {r['restarts']}, exit code {r['exit_code']}: `{r['error'].split(':', 1)[1].strip()}`")
            elif k in ("ros2-localhost", "ros2-data-sharing"):
                v = list(r["messages"].values())
                cells.append(f"{len(v)} listeners, " + (f"{min(v)} to {max(v)}" if min(v) < max(v) else str(min(v)))
                             + " messages each")
            else:
                cells.append(counts(r, pairs=k == "ros2-sample"))
        rows.append([text, *cells])
    gpu = d["routed"]["ros2-nvidia-gpu"]
    rows.append(["`ros2-nvidia-gpu.yaml`: 1 GPU", f"scheduled on `{gpu['node']}`", "not run"])
    return table(["Sample", "Messages, routed network", "Messages, flat network"], rows)


def t_fact_check() -> str:
    disc = {(r["network"], r["pods"], r["method"], r["same_node"]): r for r in load("discovery")["table"]}
    run = load("upstream_run")["routed"]
    ds = run["ros2-fastdds-discovery-server"]
    pl = load("placement")["scheduler"]
    host = {r["pods"]: r for r in load("discovery")["table"] if r["pods"].startswith("host")}

    def at(path, line):
        return f"[`{path.split('/')[-1]}` line {line}]({UPSTREAM}{path}#L{line})"

    def runs(r):
        return f"{r['received']} of {r['runs']}"
    rows = [
        [at("docs/ROS2_Deployment_Demonstration.md", 10), "Most CNI plugins carry no multicast, so DDS discovery fails across nodes.",
         f"Routed network, two nodes: {runs(disc[('routed', 'pods', 'multicast', False)])} runs with an image; "
         f"one node: {runs(disc[('routed', 'pods', 'multicast', True)])}.", "Agrees."],
        [at("docs/ROS2_Deployment_Intermediate.md", 134), "The discovery server sample needs no multicast.",
         "Routed network: " + ", ".join(str(v) for v in ds["messages"].values()) + " messages for the three listeners.",
         "Agrees."],
        [at("docs/ROS2_Deployment_Intermediate.md", 152), "`-i` is mandatory with Fast DDS 2.x.",
         f"Without `-i`: `{ds['without_server_id'][0]}`, then `{ds['without_server_id'][-1]}`.", "Agrees."],
        [at("docs/ROS2_Deployment_Intermediate.md", 222), "Without `ROS_SUPER_CLIENT=true`, `ros2 topic list` shows two topics.",
         f"Without: {len(ds['topic_list'])} topics; with: {len(ds['topic_list_super_client'])} topics.", "Agrees."],
        [at("docs/ROS2_Deployment_Intermediate.md", 117), "Fast DDS puts its shared memory files on the tmpfs of the pod.",
         "`ls /dev/shm` in a listener container: " + ", ".join(f"`{x}`" for x in run["ros2-data-sharing"]["dev_shm"][:2])
         + ", and more.", "Agrees."],
        [at("docs/ROS2_Deployment_Intermediate.md", 600), "A pod that asks for more GPUs than the cluster has stays `Pending`.",
         "`" + pl["gpu-third"]["message"].split(". preemption")[0] + "`", "Agrees."],
        [at("docs/Robotics_System_General.md", 111), "\"`Allocatable` CPU is now set to 2 and memory is 4GB as specified.\"",
         "The printed 3482965601 bytes are 7995408Ki minus 4 GiB minus 5 %: 3.24 GiB. "
         "`test_allocatable_gives_the_number_of_the_upstream_example` computes the same number.",
         "The printed value is right. The text could say that 4 GiB is the reservation, and the rest is allocatable."],
        [at("docs/ROS2_Deployment_Demonstration.md", 177), "Enable `hostNetwork: true` when the containers need the host interface.",
         f"Two host-network pods on one node: {runs(host['host_network'])} runs with an image; with `hostIPC: true`: "
         f"{runs(host['host_network_host_ipc'])}.", "A note on `hostIPC` would help: Fast DDS then uses shared memory."],
    ]
    return table(["Upstream text", "Statement", "Test in the lab", "Result"], rows)


def t_tests() -> str:
    d = load("tests")
    return table(["File", "Tests", "Passed", "Failed", "Seconds"], [
        [f"`{k}`", v["tests"], v["passed"], v["failed"], num(v["seconds"], 0)] for k, v in d["files"].items()])


def t_image_check() -> str:
    d = load("image_check")
    rows = [["Image", f"`{d['image']}`: {d['os']}"], *[[k, v] for k, v in d["packages"].items()]]
    rows += [[f"`/readyz` of {k}", f"{v['status']}: `{v['body']}`"] for k, v in d["readyz"].items()]
    rows.append(["Targets at the decision node", str(d["targets"])])
    return table(["Item", "Value"], rows)


TABLES = {k[2:]: f for k, f in list(globals().items()) if k.startswith("t_")}


def fill(text: str) -> str:
    """README.md with all tables made new."""
    def one(m: re.Match) -> str:
        return f"<!-- table:{m.group(1)} -->\n{TABLES[m.group(1)]()}\n<!-- /table -->"
    return re.sub(r"<!-- table:(\w+) -->\n.*?<!-- /table -->", one, text, flags=re.S)


# Figures.

def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
                         "figure.dpi": 100, "savefig.dpi": 170, "savefig.bbox": "tight", "svg.hashsalt": "ros_k8s"})
    return plt


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png", metadata={"Software": None})


def fig_blind(plt) -> None:
    """One dot for each run: how long the decision node gets no target."""
    rows = cases()[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    for y, (text, _, s) in enumerate(rows):
        v = s["gap_s"]["values"]
        ax.plot([min(v), max(v)], [y, y], color=BLUE, lw=2, alpha=0.35, solid_capstyle="round")
        ax.plot(v, [y] * len(v), "o", color=BLUE, ms=6.5, mec="white", mew=0.8)
        ax.annotate(f"{num(s['gap_s']['mean'], 2 if s['gap_s']['mean'] < 10 else 0)} s", (max(v), y), (9, 0),
                    textcoords="offset points", va="center")
    ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.annotate("the robot stops", (0.5, len(rows) - 0.45), (4, 0), textcoords="offset points", color=MUTED, va="bottom")
    ax.set(xscale="log", xlim=(0.03, 900), ylim=(-0.6, len(rows) + 0.1), yticks=range(len(rows)),
           yticklabels=[r[0].replace("`", "") for r in rows], xlabel="longest time without a target (s, log scale)")
    ax.set_xticks([0.05, 0.5, 5, 50, 500], ["0.05", "0.5", "5", "50", "500"])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    save(fig, "time_without_target")
    plt.close(fig)


def fig_rollout(plt) -> None:
    """Each target of one update: which version made it, and when it arrived."""
    d = load("rollout")["strategies"]
    names = [("surge_with_probe", "new pod first,\nreadiness probe"), ("surge_no_probe", "new pod first,\nno probe"),
             ("no_surge", "old pod first"), ("recreate", "Recreate")]
    fig, ax = plt.subplots(figsize=(8.6, 2.9))
    for y, (key, _) in enumerate(names[::-1]):
        for new, color, dy in ((0, BLUE, 0.13), (1, ORANGE, -0.13)):
            ts = [t for t, v in d[key]["example"] if v == new]
            ax.plot(ts, [y + dy] * len(ts), "|", color=color, ms=10, mew=1.6)
    ax.axvline(0, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.annotate("the update starts", (0, 3.45), (4, 0), textcoords="offset points", color=MUTED)
    ax.plot([], [], "|", color=BLUE, ms=10, mew=1.6, label="target from the old version")
    ax.plot([], [], "|", color=ORANGE, ms=10, mew=1.6, label="target from the new version")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    ax.set(xlim=(-1, 8), ylim=(-0.5, 3.75), yticks=range(4), yticklabels=[n for _, n in names[::-1]],
           xlabel="time (s)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    save(fig, "rollout")
    plt.close(fig)


def fig_radio(plt) -> None:
    """Delivered images against packet loss. Two panels: the default kernel settings and the tuned ones."""
    d = load("radio")
    n = d["packets_by_calculation"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    colors = {("best_effort", 1): BLUE, ("reliable", 20): ORANGE, ("reliable", 1): AQUA}
    labels = {("best_effort", 1): "best effort", ("reliable", 20): "reliable, queue 20", ("reliable", 1): "reliable, queue 1"}
    grid = [i / 50 for i in range(0, 176)]
    for ax, tuned in zip(axes, (False, True)):
        ax.plot(grid, [100 * (1 - p / 100) ** n for p in grid], color=MUTED, lw=1.2, ls=(0, (4, 3)))
        for key, color in colors.items():
            rows = [c for c in d["cases"] if (c["qos"], c["depth"]) == key and c["tuned"] == tuned]
            if not rows:
                continue
            for c in rows:
                v = [100 * x for x in c["summary"]["delivered"]["values"]]
                ax.plot([c["loss_percent"]] * len(v), v, "o", color=color, ms=4.5, alpha=0.45, mew=0)
            ax.plot([c["loss_percent"] for c in rows], [100 * c["summary"]["delivered"]["mean"] for c in rows], "-o",
                    color=color, lw=2, ms=7, mec="white", mew=1, label=labels[key])
        ax.set(xlabel="lost packets (%)", xlim=(-0.15, 3.5), ylim=(-4, 106), xticks=[0, 1, 2, 3])
        ax.set_title("kernel settings: " + ("30 s and 4 MiB (default)" if not tuned else "3 s and 128 MiB"), fontsize=9.5,
                     loc="left")
    axes[0].set_ylabel("delivered images (%)")
    axes[1].annotate(f"one try with {n} packets,\ncalculated", (2.0, 100 * 0.98 ** n), (1.0, 30), textcoords="data",
                     color=MUTED, ha="center", arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    save(fig, "radio")
    plt.close(fig)


def fig_pipeline() -> None:
    """The robot application as a row of tiles, in the style of the other figures of this repository."""
    import shutil
    import subprocess

    sys.path.insert(0, str(HERE.parents[1] / "shared"))
    import flow_figure as ff

    fig = ff.Figure(
        slug="ros-k8s-pipeline", title="The robot application of the Kubernetes tutorial",
        desc=("A camera pod on the robot node sends images to a perception pod on a GPU node. The decision pod on the "
              "robot node turns the target into a speed command. Kubernetes starts, checks and replaces the pods."),
        stages=(ff.Stage("camera", ("Camera pod",), "input", "stereo", "node robot-1"),
                ff.Stage("perception", ("Perception pod",), "step", "network", "node gpu-1 or gpu-2", gpu=True),
                ff.Stage("decision", ("Decision pod",), "step", "track", "node robot-1"),
                ff.Stage("robot", ("Robot",), "target", sub="speed command")),
        group=("camera", "decision", "Kubernetes"), gpu_legend="asks for a GPU")
    svg = FIGURES / "pipeline.svg"
    svg.write_text(ff.render(fig))
    if shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-z", "1.5", "-o", str(svg.with_suffix(".png")), str(svg)], check=True)


def junit_to_json(path: str) -> None:
    """Keep only the counts of a pytest JUnit file: results/tests.json. The file names no host and no path."""
    import xml.etree.ElementTree as ET

    files: dict = {}
    for case in ET.parse(path).iter("testcase"):
        f = files.setdefault(case.get("classname").split(".")[-1] + ".py", {"tests": 0, "passed": 0, "failed": 0, "seconds": 0.0})
        bad = any(c.tag in ("failure", "error") for c in case)
        skipped = any(c.tag == "skipped" for c in case)
        f["tests"] += 1
        f["failed"] += bad
        f["passed"] += not bad and not skipped
        f["seconds"] += float(case.get("time", 0))
    (RESULTS / "tests.json").write_text(json.dumps({"files": dict(sorted(files.items()))}, indent=1) + "\n")


def main() -> int:
    if "--tests" in sys.argv:
        junit_to_json(sys.argv[sys.argv.index("--tests") + 1])
    text = README.read_text()
    new = fill(text)
    if "--check" in sys.argv:
        if new != text:
            print("README.md is out of date: run report.py")
            return 1
        return 0
    README.write_text(new)
    FIGURES.mkdir(exist_ok=True)
    plt = style()
    for draw in (fig_blind, fig_rollout, fig_radio):
        draw(plt)
    fig_pipeline()
    print(f"wrote {len(TABLES)} tables and the figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
