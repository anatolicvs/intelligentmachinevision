# SPDX-License-Identifier: Apache-2.0
"""Check the tutorials of fujitatomoya/ros_k8s against a real API server, and run them in the lab.

    bash integrations/ros_k8s/lab.sh validate            # each manifest: server-side dry run
    bash integrations/ros_k8s/lab.sh validate --run      # also start the ROS 2 tutorials and read their output

The manifests come from the submodule third_party/ros_k8s (CC BY 4.0) and are not changed. Step 1 sends each object
of each file with `kubectl apply --dry-run=server`. Step 2 loads the two OpenKruise definitions and repeats the
objects that failed. The result file is results/upstream_manifests.json, or results/upstream_run.json.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import time

import yaml

from k8slab import net
from k8slab.cluster import HERE, WORK, Lab, load

UPSTREAM = HERE.parents[1] / "third_party" / "ros_k8s"


def kubectl(lab: Lab, *args: str, stdin: str | None = None) -> tuple[int, str]:
    p = subprocess.run([lab.bin / "kubectl", f"--kubeconfig={WORK}/pki/admin.kubeconfig", *args], input=stdin,
                       capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def dry_run(lab: Lab, obj: dict) -> dict:
    code, text = kubectl(lab, "apply", "--dry-run=server", "--validate=strict", "-f", "-", stdin=yaml.safe_dump(obj))
    name = f"{obj.get('kind')}/{obj.get('metadata', {}).get('name')}"
    return {"object": name, "api_version": obj.get("apiVersion"), "ok": code == 0, "answer": text.replace(
        "\n", " ")[:400]}


def check_all(lab: Lab) -> dict:
    files = {}
    for path in sorted((UPSTREAM / "yaml").glob("*.yaml")):
        files[path.name] = [dry_run(lab, d) for d in load(path)]
    crds = [load(p)[0] for p in sorted((lab.bin / "crds").glob("*.yaml"))]
    lab.apply(*crds)
    time.sleep(3)
    for path in sorted((UPSTREAM / "yaml").glob("*.yaml")):
        for doc, row in zip(load(path), files[path.name]):
            if not row["ok"]:
                again = dry_run(lab, doc)
                row["ok_with_crds"], row["answer_with_crds"] = again["ok"], again["answer"]
    table = []
    for name, rows in files.items():
        first = next((r for r in rows if not r["ok"]), None)
        verdict = "passes" if not first else "passes with the CRD" if all(
            r["ok"] or r.get("ok_with_crds") for r in rows) else "fails"
        table.append({"file": name, "objects": len(rows), "verdict": verdict, "reason": first and first["answer"]})
    return {"table": table, "files": files, "crds": [c["metadata"]["name"] for c in crds]}


# Running the tutorials. The image tomoyafujita/ros:* is the local ROS 2 Jazzy environment in this lab.

def wait_running(lab: Lab, count: int) -> list[dict]:
    return lab.wait(lambda: (p := lab.pods()) and len(p) >= count and all(
        x["status"]["phase"] == "Running" for x in p) and p, 60, "running pods")


def data_lines(lab: Lab, pod: dict, container: str | None = None) -> list[str]:
    return [x for x in lab.logs(pod, container).splitlines() if x.startswith("data:") or "I heard" in x]


def listener_counts(lab: Lab, wait_s: float) -> dict[str, int]:
    """How many messages each listener container printed within `wait_s`."""
    time.sleep(wait_s)
    out = {}
    for pod in lab.pods():
        for c in pod["spec"]["containers"]:
            if "listener" in c["name"]:
                out[f"{pod['metadata']['name']}/{c['name']} on {pod['spec']['nodeName']}"] = len(
                    data_lines(lab, pod, c["name"]))
    return out


def remove(lab: Lab, *files: str) -> float:
    """Delete with the grace period of the manifest. Returns the time until no pod is left."""
    t0 = time.time()
    for f in files:
        kubectl(lab, "delete", "--wait=false", "-f", str(UPSTREAM / "yaml" / f))
    lab.wait(lambda: not lab.pods(), 90, "deletion")
    return time.time() - t0


def run_tutorials() -> dict:
    out: dict = {}
    for mode in net.MODES:
        with Lab(mode=mode) as lab:
            lab.api.patch("/api/v1/nodes/cloud", {"metadata": {"labels": {"nodetype": "edgeserver"}}})
            lab.api.patch("/api/v1/nodes/robot-1", {"metadata": {"labels": {"nodetype": "edgedevice"}}})
            r: dict = {}

            lab.apply_file(UPSTREAM / "yaml/ros2-sample.yaml")
            wait_running(lab, 6)
            r["ros2-sample"] = {"messages": listener_counts(lab, 20), "talkers": {
                p["metadata"]["name"]: p["spec"]["nodeName"] for p in lab.pods() if "talker" in p["metadata"]["name"]}}
            r["ros2-sample"]["deletion_s"] = remove(lab, "ros2-sample.yaml")

            lab.apply_file(UPSTREAM / "yaml/ros2-localhost.yaml")
            wait_running(lab, 8)
            r["ros2-localhost"] = {"messages": listener_counts(lab, 15)}
            remove(lab, "ros2-localhost.yaml")

            lab.apply_file(UPSTREAM / "yaml/ros2-config.yaml")
            lab.apply_file(UPSTREAM / "yaml/ros2-domain-configmap.yaml")
            wait_running(lab, 4)
            counts = listener_counts(lab, 20)
            rooms = {p["metadata"]["name"]: sorted({x for x in data_lines(lab, p)}) for p in lab.pods()
                     if "listener" in p["metadata"]["name"]}
            r["ros2-domain-configmap"] = {"messages": counts, "texts": rooms}
            remove(lab, "ros2-domain-configmap.yaml", "ros2-config.yaml")

            lab.apply_file(UPSTREAM / "yaml/ros2-fastdds-discovery-server.yaml")
            wait_running(lab, 2)
            lab.apply_file(UPSTREAM / "yaml/ros2-fastdds-discovery-server-apps.yaml")
            wait_running(lab, 8)
            d = {"messages": listener_counts(lab, 25)}
            pod = next(p for p in lab.pods() if "listener-1" in p["metadata"]["name"])
            ros = "source /opt/ros/jazzy/setup.bash; "
            for key, env in (("topic_list", ""), ("topic_list_super_client", "ROS_SUPER_CLIENT=true ")):
                text = lab.exec(pod, "bash", "-c", f"{ros}{env}ros2 topic list --no-daemon --spin-time 5", timeout=60)
                d[key] = [x for x in text.splitlines() if x.startswith("/")]
            d["without_server_id"] = lab.exec(pod, "bash", "-c", f"{ros}timeout 5 fast-discovery-server -p 11900; echo exit $?",
                                              timeout=30).strip().splitlines()[-3:]
            d["nslookup"] = lab.exec(pod, "nslookup", "primary-discovery-server").strip().splitlines()
            r["ros2-fastdds-discovery-server"] = d
            remove(lab, "ros2-fastdds-discovery-server-apps.yaml", "ros2-fastdds-discovery-server.yaml")

            if mode == "routed":
                lab.apply_file(UPSTREAM / "yaml/ros2-data-sharing.yaml")
                wait_running(lab, 4)
                counts = listener_counts(lab, 12)
                pod = lab.pods()[0]
                r["ros2-data-sharing"] = {"messages": counts, "dev_shm": sorted(
                    x for x in lab.exec(pod, "ls", "/dev/shm", container="ros2-listener-1").split())[:6]}
                remove(lab, "ros2-data-sharing.yaml")
                r["ros2-security"] = security(lab)
                lab.apply_file(UPSTREAM / "yaml/ros2-nvidia-gpu.yaml")
                time.sleep(4)
                pod = lab.pods()[0]
                r["ros2-nvidia-gpu"] = {"node": pod["spec"].get("nodeName"), "node_has_the_resource":
                                        pod["spec"].get("nodeName", "").startswith("gpu")}
                remove(lab, "ros2-nvidia-gpu.yaml")
            out[mode] = r
    return out


def security(lab: Lab) -> dict:
    """The SROS 2 tutorial: keystore, two enclaves as ConfigMaps, a talker and a listener with Enforce."""
    work = WORK / "sros2"
    work.mkdir()
    # sros2 0.13 passes a curve class to `cryptography`; release 50 wants an instance. Hence the small wrapper.
    (work / "ros2.py").write_text(
        "import sys\nimport cryptography.hazmat.primitives.asymmetric.ec as ec\nreal = ec.generate_private_key\n"
        "ec.generate_private_key = lambda c, b=None: real(c() if isinstance(c, type) else c)\n"
        "from ros2cli.cli import main\nsys.exit(main())\n")
    script = ("r='python ros2.py'; $r security create_keystore demo_keystore && "
              "$r security create_enclave demo_keystore /talker_listener/talker && "
              "$r security create_enclave demo_keystore /talker_listener/listener && "
              "for n in talker listener; do mkdir ${n}_enclaves && "
              "cp -L demo_keystore/enclaves/talker_listener/$n/* ${n}_enclaves/; done")
    p = subprocess.run(["bash", "-c", script], cwd=work, capture_output=True, text=True)
    if p.returncode:
        return {"error": p.stderr[-500:]}
    for n in ("talker", "listener"):
        kubectl(lab, "create", "configmap", f"{n}-enclaves", f"--from-file={work}/{n}_enclaves")
    lab.apply_file(UPSTREAM / "yaml/ros2-security-config.yaml")
    lab.apply_file(UPSTREAM / "yaml/ros2-security-sample.yaml")
    pods = wait_running(lab, 2)
    counts = listener_counts(lab, 20)
    pod = next(p for p in pods if "listener" in p["metadata"]["name"])
    ros = "source /opt/ros/jazzy/setup.bash; "
    log = lab.logs(pod).splitlines()
    status = lab.api.get(f"/api/v1/namespaces/default/pods/{pod['metadata']['name']}")["status"]["containerStatuses"][0]
    out = {"messages": counts, "found_enclave": any("Found security directory" in x for x in log),
           "restarts": status["restartCount"],
           "exit_code": status.get("lastState", {}).get("terminated", {}).get("exitCode"),
           "error": next((x.strip()[:160] for x in log if "what():" in x), None)}
    if status["restartCount"]:
        # The middleware stops at the start when its build has no DDS Security plugins: no process to ask.
        remove(lab, "ros2-security-sample.yaml", "ros2-security-config.yaml")
        return out
    for key, env in (("node_list_no_enclave", ""), ("node_list_security_off", "ROS_SECURITY_ENABLE=false "),
                     ("node_list_with_enclave", "ROS_SECURITY_ENCLAVE_OVERRIDE=/talker_listener/listener "),
                     ("node_list_domain_1", "ROS_DOMAIN_ID=1 ROS_SECURITY_ENCLAVE_OVERRIDE=/talker_listener/listener ")):
        text = lab.exec(pod, "bash", "-c", f"{ros}{env}ros2 node list --no-daemon --spin-time 4", timeout=60)
        out[key] = [x.split("]: ")[-1][:160] for x in text.splitlines() if x.strip()][-3:]
    remove(lab, "ros2-security-sample.yaml", "ros2-security-config.yaml")
    return out


def scrub(obj):
    """No path of this machine in a results file."""
    text = json.dumps(obj)
    text = re.sub(r"/[^\s\"']*/\.pixi/envs/ros", "$ROS", text)
    return json.loads(text)


def main(args: list[str]) -> int:
    from experiments import meta

    if not (UPSTREAM / "yaml").is_dir():
        raise SystemExit("The submodule is empty. Run: git submodule update --init third_party/ros_k8s")
    out = pathlib.Path(args[args.index("--out") + 1]) if "--out" in args else HERE / "results"
    commit = (UPSTREAM / ".git")
    commit = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(UPSTREAM), "rev-parse", "--short=7", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    if "--run" in args:
        record = {"meta": {**meta("upstream_run", 1), "upstream_commit": commit}, **scrub(run_tutorials())}
        (out / "upstream_run.json").write_text(json.dumps(record, indent=1) + "\n")
        print(json.dumps({k: v for k, v in record.items()}, indent=1))
        return 0
    with Lab(dns=False) as lab:
        result = check_all(lab)
    record = {"meta": {**meta("upstream_manifests", 1), "upstream_commit": commit}, **result}
    (out / "upstream_manifests.json").write_text(json.dumps(record, indent=1) + "\n")
    for row in result["table"]:
        print(f"{row['file']:42s} {row['objects']:2d}  {row['verdict']:20s} {(row['reason'] or '')[:110]}")
    return 0
