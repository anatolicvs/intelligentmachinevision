# SPDX-License-Identifier: Apache-2.0
"""A real Kubernetes cluster without root: the control plane of integrations/ros_k8s, and real kubelets as nodes.

    with Cluster(workers=2, cpus=16, mounts={...}) as c:
        c.apply_file("manifests/benchmark.yaml")

integrations/ros_k8s starts the official API server, etcd, controller manager and scheduler in private Linux
namespaces. Its nodes run a small Python agent. Here each node runs the official kubelet with containerd and crun.

One user ID is enough. The user namespace maps only root to the account that starts the cluster, so an image may
hold files of root only (build_image.sh squashes the owners away). No node has a cgroup of its own: Kubernetes
schedules with CPU and memory requests, and nothing enforces a limit. `taskset` keeps a node on its CPU cores.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "integrations" / "ros_k8s"))

from k8slab import net  # noqa: E402
from k8slab.api import ApiError  # noqa: E402
from k8slab.cluster import CONTROL_PLANE, WORK, Lab, load  # noqa: E402, F401

IMAGE, PAUSE = "localhost/r2s-bench:1", "localhost/pause:root"
KUBELET_VERSION = "v1.37.4"


def home() -> pathlib.Path:
    data = os.environ.get("IMV_DATA", os.path.expanduser("~/imv_data"))
    return pathlib.Path(os.environ.get("PIPELINE_K8S_HOME") or os.path.join(data, "k8s_demo"))


def containerd_config(folder: pathlib.Path, bin_dir: pathlib.Path, runtime: str = "") -> str:
    """containerd for a user namespace: no cgroups, no change of the OOM score, crun through a wrapper.
    `runtime` names another program that starts the containers, for example the one of NVIDIA."""
    return f'''version = 3
root = "{folder}/containerd"
state = "{folder}/containerd-state"
[grpc]
  address = "{folder}/containerd.sock"
[plugins."io.containerd.nri.v1.nri"]
  disable = true
[plugins."io.containerd.cri.v1.images"]
  snapshotter = "overlayfs"
  [plugins."io.containerd.cri.v1.images".pinned_images]
    sandbox = "{PAUSE}"
[plugins."io.containerd.cri.v1.runtime"]
  disable_cgroup = true
  disable_apparmor = true
  restrict_oom_score_adj = true
  disable_hugetlb_controller = true
  [plugins."io.containerd.cri.v1.runtime".cni]
    bin_dirs = ["{bin_dir}/cni"]
    conf_dir = "{folder}/cni"
  [plugins."io.containerd.cri.v1.runtime".containerd]
    default_runtime_name = "crun"
    [plugins."io.containerd.cri.v1.runtime".containerd.runtimes.crun]
      runtime_type = "io.containerd.runc.v2"
      [plugins."io.containerd.cri.v1.runtime".containerd.runtimes.crun.options]
        BinaryName = "{runtime or folder / 'crun'}"
        SystemdCgroup = false
'''


def crun_wrapper(crun: pathlib.Path) -> str:
    """crun for one user ID.

    containerd asks for terminals of group 5 (tty); this namespace has group 0 only.
    crun gives each container a kernel keyring, and the kernel limits the keys of one user. After many fast
    starts a container then fails with "join keyctl: Disk quota exceeded". All containers here share one keyring.
    """
    return f'''#!/bin/sh
bundle= previous= first=1
for a in "$@"; do
  [ $first = 1 ] && set -- && first=0
  [ "$previous" = --bundle ] && bundle=$a
  previous=$a
  set -- "$@" "$a"
  [ "$a" = create ] && set -- "$@" --no-new-keyring
done
[ -n "$bundle" ] && sed -i 's/,"gid=5"//' "$bundle/config.json"
exec "{crun}" --cgroup-manager=disabled "$@"
'''


def kubelet_config(folder: pathlib.Path, pki: pathlib.Path, ip: str, name: str, cpus: int, machine_cpus: int) -> dict:
    """The kubelet for a user namespace. The reserved CPUs leave `cpus` for the pods of this node."""
    return {
        "apiVersion": "kubelet.config.k8s.io/v1beta1", "kind": "KubeletConfiguration",
        "featureGates": {"KubeletInUserNamespace": True},
        "address": ip, "healthzBindAddress": "127.0.0.1",
        "authentication": {"anonymous": {"enabled": False}, "webhook": {"enabled": True},
                           "x509": {"clientCAFile": f"{pki}/ca.crt"}},
        "authorization": {"mode": "Webhook"},
        "tlsCertFile": f"{pki}/node-{name}.crt", "tlsPrivateKeyFile": f"{pki}/node-{name}.key",
        "containerRuntimeEndpoint": f"unix://{folder}/containerd.sock",
        "cgroupDriver": "cgroupfs", "cgroupsPerQOS": False, "enforceNodeAllocatable": [],
        "failSwapOn": False, "localStorageCapacityIsolation": False,
        "evictionHard": {"memory.available": "1Gi"},
        "systemReserved": {"cpu": str(max(0, machine_cpus - cpus))},
        "resolvConf": "/etc/resolv.conf", "clusterDomain": "cluster.local", "maxPods": 110,
        "volumePluginDir": f"{folder}/kubelet/volume-plugins",
        # Report the end of a container soon, and post the status often: short shards should not wait for the node.
        "syncFrequency": "10s", "nodeStatusUpdateFrequency": "4s",
    }


class Cluster(Lab):
    """Lab with real kubelets. The machine `cloud` holds the control plane only and is no node of the cluster."""

    images = (("pause.tar", PAUSE), ("r2s-bench.tar", IMAGE))      # archives in `home`, and the image in each

    def __init__(self, shared: dict[str, pathlib.Path], workers: int = 2, cpus: int = 16, verbose: bool = False,
                 first_cpu: int = 0):
        nodes = {CONTROL_PLANE: {"ip": "172.30.0.10"}}
        nodes |= {f"worker-{i}": {"ip": f"172.30.0.{10 + i}"} for i in range(1, workers + 1)}
        super().__init__(nodes=nodes, dns=False, verbose=verbose)
        self.workers, self.cpus = [n for n in nodes if n != CONTROL_PLANE], cpus
        self.home = home()
        self.shared = {name: pathlib.Path(folder).resolve() for name, folder in shared.items()}
        self.cores = sorted(os.sched_getaffinity(0))[first_cpu:]
        if len(self.cores) < workers * cpus:
            raise SystemExit(f"{workers} nodes with {cpus} CPUs need {workers * cpus} cores, {len(self.cores)} are free")

    def start(self) -> None:
        if os.environ.get("K8SLAB_INNER") != "1":
            raise RuntimeError("use `bash integrations/pipeline_k8s/demo.sh`: it makes the private namespaces")
        t0 = time.time()
        shutil.rmtree(WORK, ignore_errors=True)
        WORK.mkdir(parents=True, mode=0o700)
        net.sh("mount", "-t", "tmpfs", "tmpfs", str(WORK))  # a disk of its own: the kubelet looks up its size
        (WORK / "log").mkdir()
        net.machine_room()
        for name, n in self.nodes.items():
            net.add_node(name, n["ip"])
        self.server = f"https://{self.nodes[CONTROL_PLANE]['ip']}:6443"
        self.make_certificates()
        self.start_control_plane()
        self.apply(*kubelet_client_rights())
        self.started_s["control_plane"] = time.time() - t0
        self.say(f"control plane answers after {self.started_s['control_plane']:.1f} s")
        for name in self.workers:
            self.start_containerd(name)
        for name in self.workers:
            self.import_images(name)
            self.start_kubelet(name)
        for name in self.workers:
            cidr = self.wait(lambda: self.pod_cidr(name), 60, f"pod network of {name}")
            self.write_cni(name, cidr)
        self.wait(lambda: len(self.ready_nodes()) == len(self.workers), 90, "all nodes Ready")
        self.wait(lambda: self.exists("/api/v1/namespaces/default/serviceaccounts/default"), 30, "service account")
        self.started_s["nodes"] = time.time() - t0
        self.say(f"{len(self.workers)} real kubelets are Ready after {self.started_s['nodes']:.1f} s")

    def stop(self) -> None:
        for name in self.workers:          # the containers first: they outlive their containerd
            for pid in self.containers(name):
                try:
                    os.kill(pid, 9)
                except ProcessLookupError:
                    pass
        super().stop()

    def start_containerd(self, name: str) -> None:
        folder = self.node_dir(name)
        for sub in ("cni", "kubelet"):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        (folder / "crun").write_text(crun_wrapper(self.home / "bin" / "crun"))
        (folder / "crun").chmod(0o755)
        (folder / "containerd.toml").write_text(containerd_config(folder, self.home / "bin", self.runtime(name)))
        # Each node has its own mount namespace: the kubelet writes to fixed paths in /var/lib and /var/log.
        # The folder /var/lib/r2s is the shared storage: the same folders appear on every node.
        script = ("for d in /var/lib /var/log; do mount -t tmpfs tmpfs $d; done; "
                  'while [ "$1" != -- ]; do mkdir -p "/var/lib/r2s/$1"; mount --bind "$2" "/var/lib/r2s/$1"; shift 2; done; '
                  'shift; exec "$@"')
        mounts = [x for key, path in self.shared.items() for x in (key, str(path))]
        own = ["unshare", "--mount", "sh", "-ec", script, "sh", *mounts, "--"]
        self.spawn(f"containerd-{name}", [*self.pin(name), *own, "env", f"PATH={self.home}/bin:{os.environ['PATH']}",
                                          str(self.home / "bin" / "containerd"), "--config", str(folder / "containerd.toml")], name)

    def runtime(self, name: str) -> str:
        """The program that starts the containers of a node. Empty: crun."""
        return ""

    def pin(self, name: str) -> list[str]:
        """Keep a node on its own cores. Its containers inherit the set from the runtime."""
        i = self.workers.index(name) * self.cpus
        return ["taskset", "--cpu-list", ",".join(map(str, self.cores[i:i + self.cpus]))]

    def ctr(self, name: str, *argv: str, check: bool = True) -> str:
        p = subprocess.run([str(self.home / "bin" / "ctr"), "--address", str(self.node_dir(name) / "containerd.sock"),
                            "--namespace", "k8s.io", *argv], capture_output=True, text=True)
        if check and p.returncode:
            raise RuntimeError(f"ctr {' '.join(argv)}: exit {p.returncode} {p.stderr.strip()} {p.stdout[-300:]}\n"
                               f"{self.log_tail(f'containerd-{name}')}")
        return p.stdout

    def archive(self, file: str) -> pathlib.Path:
        return self.home / file

    def import_images(self, name: str) -> None:
        """Load the archives of build_image.sh. A cluster with a registry pulls them instead."""
        self.wait(lambda: "Server:" in self.ctr(name, "version", check=False), 30, f"containerd on {name}")
        for file, ref in self.images:
            for attempt in (1, 2, 3):           # seen one time: ctr ended without a message
                try:
                    self.ctr(name, "images", "import", str(self.archive(file)))
                    break
                except RuntimeError as e:
                    if attempt == 3:
                        raise
                    self.say(f"import of {file} again after: {e}")
            if ref not in self.ctr(name, "images", "list", "--quiet").split():
                raise RuntimeError(f"{file} does not hold the image {ref}")

    def start_kubelet(self, name: str) -> None:
        folder, ip = self.node_dir(name), self.nodes[name]["ip"]
        cfg = kubelet_config(folder, self.pki.dir, ip, name, self.cpus, os.cpu_count())
        (folder / "kubelet.json").write_text(json.dumps(cfg, indent=1))
        self.spawn(f"kubelet-{name}", [
            "nsenter", f"--mount=/proc/{self.procs[f'containerd-{name}'].pid}/ns/mnt", *self.pin(name),
            str(self.home / "bin" / "kubelet"), f"--config={folder}/kubelet.json", f"--root-dir={folder}/kubelet",
            f"--kubeconfig={self.pki.dir}/node-{name}.kubeconfig", f"--hostname-override={name}", f"--node-ip={ip}",
            f"--cert-dir={folder}/kubelet/pki"], name)

    def pod_cidr(self, name: str) -> str | None:
        try:
            return self.api.get(f"/api/v1/nodes/{name}")["spec"].get("podCIDR")
        except ApiError:
            return None

    def write_cni(self, name: str, cidr: str) -> None:
        conf = {"cniVersion": "1.0.0", "name": "lab", "plugins": [
            {"type": "bridge", "bridge": "cni0", "isGateway": True,
             "ipam": {"type": "host-local", "ranges": [[{"subnet": cidr}]], "routes": [{"dst": "0.0.0.0/0"}],
                      "dataDir": str(self.node_dir(name) / "ipam")}}]}
        (self.node_dir(name) / "cni" / "10-lab.conflist").write_text(json.dumps(conf))

    def containers(self, name: str) -> list[int]:
        """The first process of each container on a node (the pause containers too)."""
        out = []
        for f in (self.node_dir(name) / "containerd-state").glob("io.containerd.runtime.v2.task/k8s.io/*/init.pid"):
            try:
                out.append(int(f.read_text()))
            except (OSError, ValueError):
                pass
        return out

    def container_process(self, pod: dict) -> int:
        """The process of the first container of a pod, found through its container ID."""
        cid = pod["status"]["containerStatuses"][0]["containerID"].removeprefix("containerd://")
        state = self.node_dir(pod["spec"]["nodeName"]) / "containerd-state"
        return int((state / "io.containerd.runtime.v2.task" / "k8s.io" / cid / "init.pid").read_text())

    def lose_node(self, name: str) -> None:
        """The machine dies: kubelet, runtime and every container of the node end at once, and the cable is out."""
        net.set_link(name, False)
        self.kill(f"kubelet-{name}")
        self.kill(f"containerd-{name}")
        for pid in self.containers(name):
            try:
                os.kill(pid, 9)
            except ProcessLookupError:
                pass

    def kubectl(self, *argv: str, check: bool = True) -> str:
        p = subprocess.run([str(self.bin / "kubectl"), f"--kubeconfig={self.pki.dir}/admin.kubeconfig", *argv],
                           capture_output=True, text=True)
        if check and p.returncode:
            raise RuntimeError(f"kubectl {' '.join(argv)}: {p.stderr.strip()}")
        return p.stdout + ("" if check else p.stderr)


def kubelet_client_rights() -> list[dict]:
    """The API server calls the kubelet for logs and exec; its certificate is in system:masters, so nothing to add.
    The kubelet itself asks the API server who may call it (webhook): the role system:auth-delegator allows that."""
    rbac = "rbac.authorization.k8s.io"
    return [{"apiVersion": f"{rbac}/v1", "kind": "ClusterRoleBinding", "metadata": {"name": "kubelet-auth"},
             "roleRef": {"apiGroup": rbac, "kind": "ClusterRole", "name": "system:auth-delegator"},
             "subjects": [{"apiGroup": rbac, "kind": "Group", "name": "system:nodes"}]}]
