# SPDX-License-Identifier: Apache-2.0
"""The node agent against a real control plane. Run with `bash integrations/ros_k8s/lab.sh test`."""
import json
import os
import pathlib
import subprocess
import time

import pytest
from k8slab.api import ApiError
from k8slab.robot import Robot

PODS = "/api/v1/namespaces/default/pods"


def pod(name, *command, container=None, **spec):
    return {"apiVersion": "v1", "kind": "Pod", "metadata": {"name": name, "labels": {"app": name}},
            "spec": {"terminationGracePeriodSeconds": 1, **spec, "containers": [
                {"name": "main", "image": "busybox:1.37", "command": list(command) or ["sleep", "600"],
                 **(container or {})}]}}


def start(lab, obj, ready=True):
    lab.apply(obj)
    name = obj["metadata"]["name"]
    if ready:
        lab.wait_ready(f"app={name}")
    return lab.api.get(f"{PODS}/{name}")


@pytest.fixture
def clean(lab):
    """Remove the pods of one test."""
    yield lab
    for p in lab.pods():
        if not p["metadata"].get("ownerReferences"):
            lab.api.delete(f"{PODS}/{p['metadata']['name']}", gracePeriodSeconds=0)
    lab.wait(lambda: not lab.pods(), 60, "cleanup")


def kubectl(lab, *args):
    env = {**os.environ, "KUBECONFIG": "/run/lab/pki/admin.kubeconfig"}
    return subprocess.run([lab.bin / "kubectl", *args], capture_output=True, text=True, env=env)


def test_lab_has_its_own_network(lab):
    assert os.readlink("/proc/self/ns/net") != os.environ["K8SLAB_OUTER_NET"]
    names = json.loads(subprocess.run(["ip", "-j", "link"], capture_output=True, text=True).stdout)
    assert {i["ifname"] for i in names} == {"lo", "br-nodes", *(f"u-{n}" for n in lab.nodes)}


def test_private_keys_are_private(lab):
    for f in pathlib.Path("/run/lab/pki").iterdir():
        assert f.stat().st_mode & 0o077 == 0, f


def test_nodes(lab):
    assert sorted(lab.ready_nodes()) == sorted(lab.nodes)
    robot = lab.api.get("/api/v1/nodes/robot-1")
    assert robot["status"]["allocatable"]["cpu"] == "3" and robot["status"]["capacity"]["cpu"] == "4"


def test_a_node_may_not_read_other_nodes(lab):
    from k8slab.api import Client

    own = Client("/run/lab/pki/node-robot-1.kubeconfig")
    assert own.get("/api/v1/nodes/robot-1")["metadata"]["name"] == "robot-1"
    with pytest.raises(ApiError) as e:
        own.get("/api/v1/nodes/gpu-1")
    assert e.value.status == 403


def test_container_isolation(clean):
    p = start(clean, pod("box", nodeSelector={"nodetype": "robot"}))
    out = clean.exec(p, "sh", "-c", "hostname; ip -o -4 addr show eth0; ls /proc | grep -c '^[0-9]'; ls /; "
                     "touch /usr/x; grep CapBnd /proc/self/status; mount -t tmpfs t /tmp; ls /run")
    assert out.splitlines()[0] == "box"
    assert p["status"]["podIP"] in out and p["status"]["podIP"].startswith("10.244.")
    assert "Read-only file system" in out
    assert "00000000a80425fb" in out                         # the 14 default capabilities of containerd
    assert "must be superuser" in out or "permission denied" in out
    assert "lab" not in out.split("CapBnd")[1].splitlines()[-1]         # the private folder of the lab is not visible
    assert int(next(x for x in out.splitlines() if x.isdigit())) < 10     # own PID namespace


def test_dns_and_service_address(clean):
    """Pod -> DNS Service -> kube-proxy -> CoreDNS -> API server, and then a Service with a cluster address."""
    start(clean, pod("web", "/usr/bin/python3", "-m", "http.server", "8000", nodeSelector={"nodetype": "robot"},
                     container={"readinessProbe": {"tcpSocket": {"port": 8000}, "periodSeconds": 1}}))
    clean.apply({"apiVersion": "v1", "kind": "Service", "metadata": {"name": "web"},
                 "spec": {"selector": {"app": "web"}, "ports": [{"port": 80, "targetPort": 8000}]}})
    p = start(clean, pod("client", nodeSelector={"nodetype": "gpu"}))
    clean.wait(lambda: "200 OK" in clean.exec(p, "bash", "-c", "exec 3<>/dev/tcp/web/80; "
               "printf 'HEAD / HTTP/1.0\r\n\r\n' >&3; head -1 <&3"), 20, "answer of the Service", period=0.5)
    clean.delete({"apiVersion": "v1", "kind": "Service", "metadata": {"name": "web"}})


def test_configmap_env_is_frozen_and_volume_follows(clean):
    cm = {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "conf"}, "data": {"MODE": "one"}}
    clean.apply(cm)
    p = start(clean, pod("conf", container={"envFrom": [{"configMapRef": {"name": "conf"}}], "volumeMounts": [
        {"name": "c", "mountPath": "/conf"}]}, volumes=[{"name": "c", "configMap": {"name": "conf"}}]))
    show = ("sh", "-c", "tr '\\0' '\\n' < /proc/1/environ | grep MODE; cat /conf/MODE")
    assert clean.exec(p, *show).split() == ["MODE=one", "one"]
    clean.apply({**cm, "data": {"MODE": "two"}})
    clean.wait(lambda: clean.exec(p, *show).split() == ["MODE=one", "two"], 15, "new file", period=0.3)


def test_missing_configmap_waits(clean):
    start(clean, pod("later", container={"envFrom": [{"configMapRef": {"name": "late"}}]}), ready=False)

    def reason():
        s = clean.api.get(f"{PODS}/later")["status"].get("containerStatuses", [{}])[0].get("state", {})
        return s.get("waiting", {}).get("reason")
    clean.wait(lambda: reason() == "CreateContainerConfigError", 15, "waiting state")
    clean.apply({"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "late"}, "data": {"A": "1"}})
    clean.wait_ready("app=later", timeout=15)


def test_secret_token_and_downward_api(clean):
    clean.apply({"apiVersion": "v1", "kind": "Secret", "metadata": {"name": "key"}, "stringData": {"k": "hidden"}})
    p = start(clean, pod("sec", container={"env": [
        {"name": "K", "valueFrom": {"secretKeyRef": {"name": "key", "key": "k"}}},
        {"name": "NODE", "valueFrom": {"fieldRef": {"fieldPath": "spec.nodeName"}}}]}))
    env = clean.exec(p, "sh", "-c", "tr '\\0' '\\n' < /proc/1/environ; ls /var/run/secrets/kubernetes.io/serviceaccount")
    assert "K=hidden" in env and f"NODE={p['spec']['nodeName']}" in env and "token" in env and "ca.crt" in env


def test_init_container_runs_first(clean):
    shared = [{"name": "d", "mountPath": "/data"}]
    obj = pod("init", "sh", "-c", "cat /data/x; sleep 600", volumes=[{"name": "d", "emptyDir": {}}],
              container={"volumeMounts": shared})
    obj["spec"]["initContainers"] = [{"name": "first", "image": "busybox:1.37", "volumeMounts": shared,
                                      "command": ["sh", "-c", "sleep 1; echo ready > /data/x"]}]
    p = start(clean, obj)
    assert clean.logs(p).strip() == "ready"
    assert p["status"]["initContainerStatuses"][0]["state"]["terminated"]["exitCode"] == 0


def test_containers_of_a_pod_share_dev_shm(clean):
    obj = pod("shm")
    obj["spec"]["containers"].append({"name": "two", "image": "busybox:1.37", "command": ["sleep", "600"]})
    p = start(clean, obj)
    clean.exec(p, "sh", "-c", "echo hi > /dev/shm/x")
    assert clean.exec(p, "cat", "/dev/shm/x", container="two").strip() == "hi"
    other = start(clean, pod("shm2", nodeName=p["spec"]["nodeName"]))
    assert "No such file" in clean.exec(other, "cat", "/dev/shm/x")


def test_job_retries_until_success(clean):
    """The Job controller and restartPolicy OnFailure: the container fails two times, then it succeeds."""
    script = "n=$(cat /keep/n 2>/dev/null || echo 0); echo $((n+1)) > /keep/n; test $n -ge 1"
    clean.apply({"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": "calib"}, "spec": {"template": {"spec": {
        "restartPolicy": "OnFailure", "volumes": [{"name": "k", "emptyDir": {}}], "containers": [
            {"name": "c", "image": "busybox:1.37", "command": ["sh", "-c", script],
             "volumeMounts": [{"name": "k", "mountPath": "/keep"}]}]}}}})
    job = "/apis/batch/v1/namespaces/default/jobs/calib"
    clean.wait(lambda: clean.api.get(job)["status"].get("succeeded") == 1, 40, "finished job")
    clean.delete({"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": "calib"}})


def test_exec_probe_and_restart(clean):
    p = start(clean, pod("live", "sh", "-c", "touch /tmp/ok; sleep 600", container={"livenessProbe": {
        "exec": {"command": ["test", "-e", "/tmp/ok"]}, "periodSeconds": 1, "failureThreshold": 2,
        "initialDelaySeconds": 1}}))
    clean.exec(p, "rm", "/tmp/ok")
    clean.wait(lambda: clean.api.get(f"{PODS}/live")["status"]["containerStatuses"][0]["restartCount"] == 1, 20,
               "restart")
    clean.wait_ready("app=live", timeout=10)


@pytest.mark.parametrize("trap, fast", [("trap 'exit 0' TERM", True), ("trap '' TERM", False)])
def test_grace_period(clean, trap, fast):
    """A container that handles SIGTERM ends at once. One that ignores it lives until the grace period is over."""
    name = "stop" + ("fast" if fast else "slow")
    p = start(clean, pod(name, "sh", "-c", f"{trap}; while :; do sleep 0.1; done", terminationGracePeriodSeconds=3))
    t0 = time.time()
    clean.api.delete(f"{PODS}/{p['metadata']['name']}")
    clean.wait(lambda: not clean.exists(f"{PODS}/{name}"), 20, "deletion")
    took = time.time() - t0
    assert took < 2 if fast else 3 <= took < 6


def test_kubectl_logs_and_previous(clean):
    start(clean, pod("talk", "sh", "-c", "echo hello; echo world; sleep 2; exit 3"), ready=False)
    clean.wait(lambda: clean.api.get(f"{PODS}/talk")["status"].get("containerStatuses", [{}])[0].get("restartCount"), 20,
               "restart")
    assert kubectl(clean, "logs", "talk", "--previous").stdout == "hello\nworld\n"
    assert kubectl(clean, "logs", "talk", "--previous", "--tail=1").stdout == "world\n"
    last = clean.api.get(f"{PODS}/talk")["status"]["containerStatuses"][0]["lastState"]["terminated"]
    assert last["exitCode"] == 3


def test_memory_limit(clean):
    if not os.environ.get("K8SLAB_CGROUP"):
        pytest.skip("no delegated memory controller")
    start(clean, pod("hog", "/usr/bin/python3", "-c", "x = bytearray(200 * 2**20)", restartPolicy="Never",
                     container={"resources": {"limits": {"memory": "64Mi"}}}), ready=False)
    p = clean.wait(lambda: (q := clean.api.get(f"{PODS}/hog"))["status"]["phase"] == "Failed" and q, 20, "OOM kill")
    assert p["status"]["containerStatuses"][0]["state"]["terminated"]["reason"] == "OOMKilled"


def test_bad_command_reports_start_error(clean):
    start(clean, pod("bad", "/no/such/program", restartPolicy="Never"), ready=False)
    p = clean.wait(lambda: (q := clean.api.get(f"{PODS}/bad"))["status"]["phase"] == "Failed" and q, 20, "failure")
    end = p["status"]["containerStatuses"][0]["state"]["terminated"]
    assert end["reason"] == "StartError" and end["exitCode"] == 128


def test_containers_survive_a_restart_of_the_agent(clean):
    p = start(clean, pod("keep", nodeSelector={"nodetype": "robot"}))
    before = clean.container_pid(p)
    clean.kill("agent-robot-1")
    clean.respawn("agent-robot-1")
    time.sleep(3)
    clean.wait_ready("app=keep")
    p = clean.api.get(f"{PODS}/keep")
    assert clean.container_pid(p) == before and p["status"]["containerStatuses"][0]["restartCount"] == 0


def test_robot_application(clean):
    """The four workloads: the position that perception finds is the position that the camera drew."""
    robot = Robot(clean)
    robot.deploy()
    nodes = {a: robot.pod(a)["spec"]["nodeName"] for a in ("camera", "decision", "perception")}
    assert nodes["camera"] == nodes["decision"] == "robot-1" and nodes["perception"].startswith("gpu")
    t0 = time.time()
    time.sleep(3)
    truth = {r["stamp"]: r["x"] for r in robot.rows("camera", t0) if r["event"] == "frame"}
    seen = {r["stamp"]: r["x"] for r in robot.rows("decision", t0) if r["event"] == "target"}
    both = truth.keys() & seen.keys()
    assert len(both) > 40
    assert all(truth[s] == seen[s] for s in both)
    r = robot.report(t0, time.time() - 0.2)
    assert r["lost"] == 0 and r["gap_s"] < 0.5
    robot.remove()
