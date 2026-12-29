# SPDX-License-Identifier: Apache-2.0
"""Start and stop the lab cluster: official control plane binaries, one agent and one kube-proxy for each node.

    with Lab(mode="routed") as lab:
        lab.apply_file("manifests/10-config.yaml")
        lab.wait_ready("app=camera")

Use it only inside the private namespaces that `lab.sh` makes (see __main__.py).
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time

import yaml

from . import logic, net
from .api import ApiError, Client, Unreachable
from .pki import PKI

HERE = pathlib.Path(__file__).resolve().parents[1]
MANIFESTS = HERE / "manifests"
WORK = pathlib.Path("/run/lab")
VERSION = "v1.37.4"
API_IP, DNS_IP = "10.96.0.1", "10.96.0.10"
GI = 2**30

# The machines of the story. The capacity is a declared number: the scheduler counts with it, no hardware stands
# behind it. The robot keeps 1 CPU and 1 GiB for its own system services (Node Allocatable).
NODES = {
    "cloud": {"ip": "172.30.0.10", "cpu": 4, "memory": 8 * GI, "reserved": (0.5, GI), "labels": {"nodetype": "cloud"}},
    "robot-1": {"ip": "172.30.0.11", "cpu": 4, "memory": 8 * GI, "reserved": (1, GI), "labels": {"nodetype": "robot"}},
    "gpu-1": {"ip": "172.30.0.12", "cpu": 8, "memory": 32 * GI, "reserved": (0.5, GI), "gpu": 1,
              "labels": {"nodetype": "gpu"}},
    "gpu-2": {"ip": "172.30.0.13", "cpu": 8, "memory": 32 * GI, "reserved": (0.5, GI), "gpu": 1,
              "labels": {"nodetype": "gpu"}},
}
CONTROL_PLANE = "cloud"


def binaries() -> pathlib.Path:
    home = os.environ.get("ROS_K8S_HOME") or os.path.join(os.environ.get("IMV_DATA", os.path.expanduser("~/imv_data")),
                                                          "ros_k8s")
    folder = pathlib.Path(home) / "bin"
    if not (folder / "kube-apiserver").exists():
        raise SystemExit(f"No Kubernetes binaries in {folder}. Run: bash integrations/ros_k8s/install.sh")
    return folder


def ros_image() -> dict:
    """What stands for the image `ros:jazzy`: the active pixi environment, mounted read-only, and a setup.bash."""
    prefix = os.environ["CONDA_PREFIX"]
    env = {}
    for k, v in os.environ.items():
        if k.startswith(("AMENT_", "ROS_")) or k in ("CONDA_PREFIX", "LD_LIBRARY_PATH", "PYTHONPATH", "PATH"):
            parts = [p for p in v.split(":") if p.startswith(prefix)] if ":" in v or "/" in v else [v]
            if parts:
                env[k] = ":".join(parts)
    env.pop("ROS_DISTRO", None)
    for k in ("ROS_DOMAIN_ID", "ROS_AUTOMATIC_DISCOVERY_RANGE", "ROS_LOG_DIR", "ROS_LOCALHOST_ONLY"):
        env.pop(k, None)             # the pod decides these, not the shell that starts the lab
    env["PATH"] = f"{prefix}/bin:$PATH"
    folder = WORK / "images" / "ros"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "setup.bash").write_text("".join(f'export {k}="{v}"\n' for k, v in sorted(env.items())))
    return {"env": {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "ROS_DISTRO": "jazzy",
                    "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "HOME": "/root"},
            "mounts": [{"src": prefix, "dst": prefix, "ro": True},
                       {"src": str(folder / "setup.bash"), "dst": "/opt/ros/jazzy/setup.bash", "ro": True}]}


def image_table(bin_dir: pathlib.Path) -> list[dict]:
    ros = ros_image()
    tool = {"env": {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "HOME": "/root"}}
    return [
        {"image": "ros:jazzy", **ros},
        {"image": "tomoyafujita/ros:*", **ros},          # the images of upstream: their tags do not select a version
        {"image": "busybox:*", "mounts": [], **tool},
        {"image": "registry.k8s.io/coredns/coredns:v1.14.6", "entrypoint": ["/coredns"], **tool,
         "mounts": [{"src": str(bin_dir / "coredns"), "dst": "/coredns", "ro": True}]},
    ]


class Lab:
    def __init__(self, mode: str = "routed", nodes: dict | None = None, edge: tuple[str, ...] = (),
                 controller_flags: tuple[str, ...] = (), dns: bool = True, verbose: bool = False,
                 sync_s: float = logic.SYNC_S):
        if mode not in net.MODES:
            raise ValueError(f"mode must be one of {net.MODES}")
        self.mode, self.nodes = mode, nodes or NODES
        self.edge, self.controller_flags, self.dns, self.verbose = edge, controller_flags, dns, verbose
        self.sync_s = sync_s            # how often an agent reads the mounted ConfigMaps again
        self.bin = binaries()
        self.procs: dict[str, subprocess.Popen] = {}
        self.commands: dict[str, tuple[list[str], str]] = {}
        self.api: Client | None = None
        self.started_s: dict[str, float] = {}

    # Life of the cluster.

    def __enter__(self) -> "Lab":
        try:
            self.start()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def say(self, text: str) -> None:
        if self.verbose:
            print(f"[lab] {text}", flush=True)

    def start(self) -> None:
        t0 = time.time()
        if os.environ.get("K8SLAB_INNER") != "1":
            raise RuntimeError("the lab runs only in its own namespaces: use `bash integrations/ros_k8s/lab.sh`")
        if WORK.exists():
            shutil.rmtree(WORK)
        (WORK / "log").mkdir(parents=True, mode=0o700)
        net.machine_room()
        for name, n in self.nodes.items():
            net.add_node(name, n["ip"])
        self.server = f"https://{self.nodes[CONTROL_PLANE]['ip']}:6443"
        self.make_certificates()
        self.start_control_plane()
        self.started_s["control_plane"] = time.time() - t0
        self.say(f"control plane answers after {self.started_s['control_plane']:.1f} s")
        table = image_table(self.bin)
        rbac = "rbac.authorization.k8s.io"
        self.apply({"apiVersion": f"{rbac}/v1", "kind": "ClusterRole", "metadata": {"name": "lab-cni"},
                    "rules": [{"apiGroups": [""], "resources": ["nodes"], "verbs": ["get", "list"]}]},
                   {"apiVersion": f"{rbac}/v1", "kind": "ClusterRoleBinding", "metadata": {"name": "lab-cni"},
                    "roleRef": {"apiGroup": rbac, "kind": "ClusterRole", "name": "lab-cni"},
                    "subjects": [{"apiGroup": rbac, "kind": "User", "name": "lab-cni"}]})
        for name in self.nodes:
            self.start_proxy(name)
            self.configure_agent(name, table)
            self.start_agent(name)
        self.wait(lambda: len(self.ready_nodes()) == len(self.nodes), 60, "all nodes Ready")
        self.api.patch(f"/api/v1/nodes/{CONTROL_PLANE}",
                       {"metadata": {"labels": {"node-role.kubernetes.io/control-plane": ""}}})
        self.started_s["nodes"] = time.time() - t0
        self.say(f"{len(self.nodes)} nodes are Ready after {self.started_s['nodes']:.1f} s")
        self.wait(lambda: self.exists("/api/v1/namespaces/default/serviceaccounts/default"), 30, "service account")
        if self.dns:
            self.apply_file(MANIFESTS / "lab" / "coredns.yaml")
            self.wait_ready("k8s-app=kube-dns", namespace="kube-system")
            self.started_s["dns"] = time.time() - t0
            self.say(f"cluster DNS is Ready after {self.started_s['dns']:.1f} s")

    def stop(self) -> None:
        for name in list(self.procs)[::-1]:
            self.kill(name)
        for pid in [int(p) for p in os.listdir("/proc") if p.isdigit()]:
            if pid not in (1, os.getpid(), os.getppid()) and b"sleep\0infinity" in self._cmdline(pid):
                os.kill(pid, signal.SIGKILL)
        for shim in WORK.glob("nodes/*/pods/*/containers/*/*/state.json"):
            s = json.loads(shim.read_text())
            if "exit_code" not in s:
                try:
                    os.kill(s["pid"], signal.SIGKILL)
                except (ProcessLookupError, KeyError):
                    pass
        for line in reversed(pathlib.Path("/proc/self/mounts").read_text().splitlines()):
            if line.split()[1].startswith(f"{WORK}/nodes/"):
                net.sh("umount", "-l", line.split()[1], check=False)
        for name in self.nodes:          # the kernel removes a namespace later: free the names of the cables now
            net.ip(f"link del u-{name}", check=False)
        for ns in os.listdir("/run/netns") if os.path.isdir("/run/netns") else []:
            net.ip(f"netns del {ns}", check=False)
        net.ip("link del br-nodes", check=False)

    @staticmethod
    def _cmdline(pid: int) -> bytes:
        try:
            return pathlib.Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            return b""

    def make_certificates(self) -> None:
        self.pki = pki = PKI(WORK / "pki")
        ip = self.nodes[CONTROL_PLANE]["ip"]
        pki.issue("apiserver", "kube-apiserver", hosts=(
            ip, API_IP, "127.0.0.1", "kubernetes", "kubernetes.default", "kubernetes.default.svc",
            "kubernetes.default.svc.cluster.local"))
        pki.issue("admin", "lab-admin", ("system:masters",))
        pki.issue("apiserver-kubelet", "kube-apiserver-kubelet-client", ("system:masters",))
        pki.issue("controller-manager", "system:kube-controller-manager")
        pki.issue("scheduler", "system:kube-scheduler")
        pki.issue("proxy", "system:kube-proxy")
        pki.issue("cni", "lab-cni")
        for name, n in self.nodes.items():
            pki.issue(f"node-{name}", f"system:node:{name}", ("system:nodes",), hosts=(name, n["ip"]))
        for user in ("admin", "controller-manager", "scheduler", "proxy", "cni", *(f"node-{n}" for n in self.nodes)):
            pki.kubeconfig(user, self.server)

    def spawn(self, name: str, argv: list[str], node: str) -> None:
        self.commands[name] = (argv, node)
        log = open(WORK / "log" / f"{name}.log", "ab")
        self.procs[name] = subprocess.Popen(["nsenter", f"--net=/run/netns/node-{node}", *argv], stdout=log,
                                            stderr=log, stdin=subprocess.DEVNULL, start_new_session=True, cwd=HERE)
        log.close()

    def respawn(self, name: str) -> None:
        self.spawn(name, *self.commands[name])

    def kill(self, name: str, sig: int = signal.SIGKILL) -> None:
        p = self.procs.pop(name, None)
        if p:
            p.send_signal(sig)
            p.wait()

    def start_control_plane(self) -> None:
        pki, b = self.pki.dir, self.bin
        self.spawn("etcd", [str(b / "etcd"), "--name=lab", f"--data-dir={WORK}/etcd",
                            "--listen-client-urls=http://127.0.0.1:2379", "--advertise-client-urls=http://127.0.0.1:2379",
                            "--listen-peer-urls=http://127.0.0.1:2380", "--log-level=warn",
                            "--initial-advertise-peer-urls=http://127.0.0.1:2380",
                            "--initial-cluster=lab=http://127.0.0.1:2380"], CONTROL_PLANE)
        ip = self.nodes[CONTROL_PLANE]["ip"]
        self.spawn("kube-apiserver", [
            str(b / "kube-apiserver"), "--etcd-servers=http://127.0.0.1:2379", f"--advertise-address={ip}",
            f"--bind-address={ip}", "--secure-port=6443", f"--service-cluster-ip-range={net.SERVICE_NET}",
            f"--client-ca-file={pki}/ca.crt", f"--tls-cert-file={pki}/apiserver.crt",
            f"--tls-private-key-file={pki}/apiserver.key", f"--service-account-key-file={pki}/sa.pub",
            f"--service-account-signing-key-file={pki}/sa.key",
            "--service-account-issuer=https://kubernetes.default.svc.cluster.local",
            "--authorization-mode=Node,RBAC", "--enable-admission-plugins=NodeRestriction", "--allow-privileged=true",
            f"--kubelet-certificate-authority={pki}/ca.crt", "--kubelet-preferred-address-types=InternalIP",
            f"--kubelet-client-certificate={pki}/apiserver-kubelet.crt",
            f"--kubelet-client-key={pki}/apiserver-kubelet.key"], CONTROL_PLANE)
        # The admin client lives in the first namespace of the lab: give that namespace a foot in the machine room.
        net.ip("addr add 172.30.0.1/24 dev br-nodes")
        self.api = Client(str(pki / "admin.kubeconfig"))
        self.wait(self.api_ready, 60, "the API server")
        self.spawn("kube-controller-manager", [
            str(b / "kube-controller-manager"), f"--kubeconfig={pki}/controller-manager.kubeconfig",
            f"--service-account-private-key-file={pki}/sa.key", f"--root-ca-file={pki}/ca.crt",
            "--use-service-account-credentials=true", "--allocate-node-cidrs=true", f"--cluster-cidr={net.POD_NET}",
            f"--service-cluster-ip-range={net.SERVICE_NET}", "--leader-elect=false", "--bind-address=127.0.0.1",
            *self.controller_flags], CONTROL_PLANE)
        self.spawn("kube-scheduler", [str(b / "kube-scheduler"), f"--kubeconfig={pki}/scheduler.kubeconfig",
                                      "--leader-elect=false", "--bind-address=127.0.0.1"], CONTROL_PLANE)

    def api_ready(self) -> bool:
        try:
            return self.api.request("GET", "/readyz", raw=True) == "ok"
        except (Unreachable, ApiError):
            return False

    def start_proxy(self, node: str, one_segment: bool = False) -> None:
        cfg = {"apiVersion": "kubeproxy.config.k8s.io/v1alpha1", "kind": "KubeProxyConfiguration", "mode": "nftables",
               "clientConnection": {"kubeconfig": str(self.pki.dir / "proxy.kubeconfig")}, "hostnameOverride": node,
               "clusterCIDR": str(net.POD_NET), "healthzBindAddress": "127.0.0.1:10256",
               "metricsBindAddress": "127.0.0.1:10249",
               # A pod on the same segment as the client would answer it directly, past the address translation of the
               # node. So the node also replaces the source address.
               "nftables": {"masqueradeAll": one_segment or self.mode == "flat"},
               "conntrack": {"maxPerCore": 0, "min": 0, "tcpEstablishedTimeout": "0s", "tcpCloseWaitTimeout": "0s",
                             "udpTimeout": "0s", "udpStreamTimeout": "0s"}}
        path = WORK / f"proxy-{node}.json"
        path.write_text(json.dumps(cfg))
        self.spawn(f"kube-proxy-{node}", [str(self.bin / "kube-proxy"), f"--config={path}"], node)

    def configure_agent(self, name: str, table: list[dict]) -> None:
        n = self.nodes[name]
        cpu, memory = logic.allocatable(n["cpu"], n["memory"], *n["reserved"], eviction_fraction=0.0)
        extra = {"nvidia.com/gpu": str(n["gpu"])} if n.get("gpu") else {}
        folder = WORK / "nodes" / name
        folder.mkdir(parents=True, exist_ok=True)
        cfg = {"name": name, "ip": n["ip"], "mode": self.mode, "dns": DNS_IP, "service_host": API_IP, "version": VERSION, "sync_s": self.sync_s,
               "dir": str(folder), "kubeconfig": str(self.pki.dir / f"node-{name}.kubeconfig"), "images": table,
               "cni_kubeconfig": str(self.pki.dir / "cni.kubeconfig"),
               "labels": n.get("labels", {}), "edge": name in self.edge, "cgroup": os.environ.get("K8SLAB_CGROUP"),
               "taints": [{"key": "node-role.kubernetes.io/control-plane", "effect": "NoSchedule"}]
               if name == CONTROL_PLANE else [],
               "capacity": {"cpu": str(n["cpu"]), "memory": f"{n['memory'] // 1024}Ki", "pods": "110", **extra},
               "allocatable": {"cpu": f"{int(cpu * 1000)}m", "memory": f"{int(memory) // 1024}Ki", "pods": "110",
                               **extra},
               "ca": str(self.pki.dir / "ca.crt"), "cert": str(self.pki.dir / f"node-{name}.crt"),
               "key": str(self.pki.dir / f"node-{name}.key")}
        (WORK / f"agent-{name}.json").write_text(json.dumps(cfg))

    def start_agent(self, name: str) -> None:
        self.spawn(f"agent-{name}", [sys.executable, "-m", "k8slab.agent", str(WORK / f"agent-{name}.json")], name)

    # Objects.

    def exists(self, path: str) -> bool:
        try:
            self.api.get(path)
            return True
        except ApiError as e:
            if e.status == 404:
                return False
            raise

    def ready_nodes(self) -> list[str]:
        return [n["metadata"]["name"] for n in self.api.items("/api/v1/nodes")
                if any(c["type"] == "Ready" and c["status"] == "True" for c in n["status"].get("conditions", []))]

    def apply(self, *objects: dict) -> None:
        for o in objects:
            self.api.apply(o)

    def apply_file(self, path: str | pathlib.Path) -> None:
        self.apply(*load(path))

    def delete(self, *objects: dict, wait: bool = True, grace: int | None = None) -> None:
        paths = [self.api.path_of(o) for o in objects]
        for path in paths:
            try:
                body = {"kind": "DeleteOptions", "apiVersion": "v1", "propagationPolicy": "Foreground"}
                if grace is not None:
                    body["gracePeriodSeconds"] = grace
                self.api.delete(path, body)
            except ApiError as e:
                if e.status != 404:
                    raise
        if wait:
            self.wait(lambda: not any(self.exists(p) for p in paths), 120, "deletion")

    def pods(self, selector: str = "", namespace: str = "default") -> list[dict]:
        query = {"labelSelector": selector} if selector else {}
        return self.api.items(f"/api/v1/namespaces/{namespace}/pods", **query)

    @staticmethod
    def is_ready(pod: dict) -> bool:
        return not pod["metadata"].get("deletionTimestamp") and any(
            c["type"] == "Ready" and c["status"] == "True" for c in pod["status"].get("conditions", []))

    def wait(self, test, timeout: float, what: str, period: float = 0.05):
        end = time.time() + timeout
        while True:
            value = test()
            if value:
                return value
            for name, p in self.procs.items():
                if p.poll() is not None:
                    raise RuntimeError(f"{name} ended with {p.returncode}: {self.log_tail(name)}")
            if time.time() > end:
                raise TimeoutError(f"no {what} after {timeout} s")
            time.sleep(period)

    def wait_ready(self, selector: str, count: int | None = None, namespace: str = "default",
                   timeout: float = 90) -> list[dict]:
        def test():
            pods = [p for p in self.pods(selector, namespace) if not p["metadata"].get("deletionTimestamp")]
            good = [p for p in pods if self.is_ready(p)]
            return good if pods and len(good) == len(pods) and (count is None or len(good) == count) else None
        return self.wait(test, timeout, f"ready pods for {selector}")

    def log_tail(self, name: str, n: int = 5) -> str:
        try:
            return "\n".join((WORK / "log" / f"{name}.log").read_text(errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    # Views into the nodes for the measurements.

    def node_dir(self, node: str) -> pathlib.Path:
        return WORK / "nodes" / node

    def trace(self, since: float = 0.0, **match) -> list[dict]:
        rows = []
        for name in self.nodes:
            path = self.node_dir(name) / "trace.jsonl"
            if path.exists():
                rows += [json.loads(line) for line in path.read_text().splitlines() if line.endswith("}")]
        return sorted((r for r in rows if r["t"] >= since and all(r.get(k) == v for k, v in match.items())),
                      key=lambda r: r["t"])

    def container_dir(self, pod: dict, name: str | None = None) -> pathlib.Path:
        name = name or pod["spec"]["containers"][0]["name"]
        folder = self.node_dir(pod["spec"]["nodeName"]) / "pods" / pod["metadata"]["uid"] / "containers" / name
        return max((p for p in folder.iterdir() if p.is_dir()), key=lambda p: int(p.name))

    def container_pid(self, pod: dict, name: str | None = None) -> int:
        return json.loads((self.container_dir(pod, name) / "state.json").read_text())["pid"]

    def exec(self, pod: dict, *argv: str, container: str | None = None, timeout: float = 30) -> str:
        shim = pathlib.Path(__file__).with_name("shim.py")
        p = subprocess.run([sys.executable, "-I", "-S", str(shim), "exec",
                            str(self.container_dir(pod, container) / "state.json"), "--", *argv],
                           capture_output=True, text=True, timeout=timeout)
        return p.stdout + p.stderr

    def logs(self, pod: dict, container: str | None = None) -> str:
        return (self.container_dir(pod, container) / "log").read_text(errors="replace")


def load(path: str | pathlib.Path) -> list[dict]:
    with open(path) as f:
        return [d for d in yaml.safe_load_all(f) if d]


def exec_by_name(pod_name: str, container: str, argv: list[str]) -> None:
    """Run a command in a container of the running lab, found by the name of its pod (the part before `lab.sh exec --`)."""
    for file in WORK.glob("nodes/*/pods/*/pod.json"):
        pod = json.loads(file.read_text())
        if pod["metadata"]["name"] == pod_name or pod["metadata"]["name"].startswith(pod_name + "-"):
            name = container or pod["spec"]["containers"][0]["name"]
            folder = max((p for p in (file.parent / "containers" / name).iterdir() if p.is_dir()),
                         key=lambda p: int(p.name))
            shim = str(pathlib.Path(__file__).with_name("shim.py"))
            os.execv(sys.executable, [sys.executable, "-I", "-S", shim, "exec", str(folder / "state.json"), "--", *argv])
    sys.exit(f"no pod {pod_name} on the nodes of the lab")
