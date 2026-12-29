# SPDX-License-Identifier: Apache-2.0
"""A teaching kubelet: registers one node, runs the pods that the scheduler binds to it, and reports their status.

    python -m k8slab.agent CONFIG.json

What it does as a real kubelet does: node object, lease and heartbeat; watch on its own pods; pod sandbox with its
own network; init containers; ConfigMap, Secret, projected, emptyDir and hostPath volumes; environment from
ConfigMaps and the downward API; startup, liveness and readiness probes (exec, httpGet, tcpSocket); restart with
back-off; memory limits; graceful deletion with preStop, SIGTERM and SIGKILL; `kubectl logs`.

What it does not do: pull images, enforce CPU limits, `kubectl exec` and port-forward, gRPC probes, native sidecar
containers, eviction under node pressure, device plugins (an extended resource is only a number in the node status).

With "edge": true the agent keeps each pod and each ConfigMap on its disk and starts from that copy when the API
server does not answer. This is the idea of the MetaManager of KubeEdge.
"""
from __future__ import annotations

import base64
import http.client
import http.server
import json
import os
import pathlib
import queue
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse

from . import logic, net
from .api import MERGE, ApiError, Client, Unreachable

SHIM = str(pathlib.Path(__file__).with_name("shim.py"))
PYTHON = [sys.executable, "-I", "-S", SHIM]


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, obj) -> None:
    tmp = f"{path}.{threading.get_ident()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def alive(pid: int | None) -> bool:
    return bool(pid) and os.path.exists(f"/proc/{pid}")


def grace_of(pod: dict) -> float:
    meta = pod["metadata"].get("deletionGracePeriodSeconds")
    return float(pod["spec"].get("terminationGracePeriodSeconds", logic.DEFAULT_GRACE_S) if meta is None else meta)


class Container:
    """One container of one pod. Each start makes a new folder: 0, 1, 2 ... (the attempt)."""

    def __init__(self, pod: "Pod", spec: dict, init: bool = False):
        self.pod, self.spec, self.init = pod, spec, init
        self.name = spec["name"]
        self.dir = pod.dir / "containers" / self.name
        self.dir.mkdir(parents=True, exist_ok=True)
        saved = read_json(self.dir / "memory.json", {})
        self.attempt = saved.get("attempt", -1)
        self.backoff = logic.Backoff()
        self.backoff.delay = saved.get("delay", 0.0)
        self.next_start = saved.get("next_start", 0.0)
        self.handled_exit = saved.get("handled_exit", -1)
        self.ready = saved.get("ready", False)
        self.started = saved.get("started", False)
        self.waiting: tuple[str, str] | None = None
        self.probers: list[Prober] = []
        self.last_exit: dict | None = saved.get("last_exit")
        self.seen: dict = {}
        if self.attempt >= 0:
            self.relist()

    def save(self) -> None:
        write_json(self.dir / "memory.json", {
            "attempt": self.attempt, "delay": self.backoff.delay, "next_start": self.next_start, "ready": self.ready,
            "started": self.started, "handled_exit": self.handled_exit, "last_exit": self.last_exit})

    @property
    def now_dir(self) -> pathlib.Path:
        return self.dir / str(self.attempt)

    def relist(self) -> dict:
        """Read the state file of the shim. The agent acts on this copy only, one time each RELIST_S."""
        s = read_json(self.now_dir / "state.json", {}) if self.attempt >= 0 else {}
        if s and "exit_code" not in s and not alive(s.get("shim")):
            s = {**s, "finished": time.time(), "exit_code": 137}      # the shim itself was killed
            write_json(self.now_dir / "state.json", s)
        self.seen = s
        return s

    @property
    def running(self) -> bool:
        return bool(self.seen) and "exit_code" not in self.seen

    @property
    def finished_ok(self) -> bool:
        return self.seen.get("exit_code") == 0

    def start(self) -> None:
        pod, agent = self.pod, self.pod.agent
        image = agent.images.find(self.spec["image"])
        if image is None:
            self.waiting = ("ErrImagePull", f"the image table of the lab has no entry for {self.spec['image']}")
            return
        try:
            env = logic.container_env(self.spec, pod.obj, {**image["env"], **agent.service_env,
                                                           "HOSTNAME": pod.obj["metadata"]["name"]}, pod.read_data)
            mounts = [*image["mounts"], *pod.mounts_of(self.spec)]
        except logic.MissingRef as e:
            self.waiting = ("CreateContainerConfigError", str(e))
            return
        except Unreachable as e:
            self.waiting = ("ContainerCreating", str(e))
            return
        argv = [logic.expand(a, env) for a in (self.spec.get("command") or image.get("entrypoint") or [])]
        argv += [logic.expand(a, env) for a in (self.spec.get("args") or
                                                ([] if self.spec.get("command") else image.get("cmd", [])))]
        self.attempt += 1
        self.now_dir.mkdir(exist_ok=True)
        limit = self.spec.get("resources", {}).get("limits", {}).get("memory")
        spec = {"argv": argv, "env": env, "cwd": self.spec.get("workingDir") or image.get("cwd") or "/",
                "tty": self.spec.get("tty", False), "mounts": mounts, "sandbox_pid": pod.sandbox["pid"],
                "privileged": self.spec.get("securityContext", {}).get("privileged", False),
                "cgroup": agent.make_cgroup(f"{pod.id}-{self.name}-{self.attempt}",
                                            int(logic.quantity(limit)) if limit else None),
                "root": str(self.now_dir / "root"), "log": str(self.now_dir / "log"),
                "state": str(self.now_dir / "state.json")}
        write_json(self.now_dir / "spec.json", spec)
        subprocess.run([*PYTHON, "run", str(self.now_dir / "spec.json")], check=True)
        deadline = time.time() + 10
        while time.time() < deadline:
            s = self.relist()
            if s and not (s.get("error") and "exit_code" not in s):     # a failed start ends at once: wait for that
                break
            time.sleep(0.005)
        self.waiting = None
        self.started = "startupProbe" not in self.spec
        self.ready = self.started and "readinessProbe" not in self.spec
        if s.get("error"):
            agent.event(pod, "Failed", f"Error: {s['error']}", self.name, warning=True)
        else:
            agent.event(pod, "Started", f"Container {self.name} started", self.name, attempt=self.attempt)
        self.save()
        self.start_probes()

    def start_probes(self) -> None:
        self.stop_probes()
        for kind in ("startupProbe", "livenessProbe", "readinessProbe"):
            if kind in self.spec and self.running:
                p = Prober(self, kind, self.spec[kind])
                self.probers.append(p)
                p.start()

    def stop_probes(self) -> None:
        for p in self.probers:
            p.stop.set()
        self.probers = []

    def signal(self, sig: int) -> None:
        if alive(self.seen.get("pid")):
            try:
                os.kill(self.seen["pid"], sig)
            except ProcessLookupError:
                pass

    def stop(self, grace: float, reason: str) -> None:
        """preStop, SIGTERM, wait, SIGKILL. The grace period covers the preStop hook too."""
        self.stop_probes()
        self.relist()
        if not self.running:
            return
        agent = self.pod.agent
        agent.event(self.pod, "Killing", f"Stopping container {self.name}: {reason}", self.name)
        end = time.time() + grace
        hook = self.spec.get("lifecycle", {}).get("preStop")
        if hook and grace > 0:
            if "exec" in hook:
                self.exec(hook["exec"]["command"], timeout=max(0.1, end - time.time()))
            elif "sleep" in hook:
                time.sleep(min(hook["sleep"]["seconds"], max(0.0, end - time.time())))
        self.signal(signal.SIGTERM)
        agent.trace(self.pod, "SIGTERM", container=self.name)
        while time.time() < end and self.relist() and self.running:
            time.sleep(0.02)
        if self.running:
            agent.trace(self.pod, "SIGKILL", container=self.name)
            self.signal(signal.SIGKILL)
            for _ in range(500):
                if not (self.relist() and self.running):
                    break
                time.sleep(0.01)

    def exec(self, argv: list[str], timeout: float) -> bool:
        try:
            p = subprocess.run([*PYTHON, "exec", str(self.now_dir / "state.json"), "--", *argv], timeout=timeout,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return p.returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def status(self) -> dict:
        """The entry of this container in `status.containerStatuses`."""
        s = self.seen
        out = {"name": self.name, "image": self.spec["image"], "imageID": "", "restartCount": max(0, self.attempt),
               "ready": self.running and self.ready if not self.init else self.finished_ok,
               "started": self.running and self.started}
        if self.attempt >= 0:
            out["containerID"] = f"lab://{self.pod.id}-{self.name}-{self.attempt}"
        if self.running:
            out["state"] = {"running": {"startedAt": logic.now_iso(s["started"])}}
        elif s and self.waiting is None:
            out["state"] = {"terminated": self.terminated()}
        else:
            reason, message = self.waiting or ("PodInitializing" if self.pod.init else "ContainerCreating", "")
            out["state"] = {"waiting": {"reason": reason, **({"message": message} if message else {})}}
        if self.last_exit and (self.running or self.waiting):
            out["lastState"] = {"terminated": self.last_exit}
        return out

    def terminated(self) -> dict:
        s = self.seen
        reason = "OOMKilled" if s.get("oom_kills") else "Completed" if s["exit_code"] == 0 else \
            "StartError" if s.get("error") else "Error"
        out = {"exitCode": s["exit_code"], "reason": reason, "startedAt": logic.now_iso(s["started"]),
               "finishedAt": logic.now_iso(s["finished"])}
        if s.get("error"):
            out["message"] = s["error"]
        return out


class Prober(threading.Thread):
    """Asks one probe each period. A failed liveness or startup probe kills the container."""

    def __init__(self, container: Container, kind: str, spec: dict):
        super().__init__(daemon=True)
        self.c, self.kind, self.spec = container, kind, spec
        self.attempt = container.attempt
        self.stop = threading.Event()
        self.state = logic.ProbeState(spec.get("successThreshold", 1), spec.get("failureThreshold", 3),
                                      container.ready if kind == "readinessProbe" and container.ready else None)

    def ask(self) -> tuple[bool, str]:
        timeout = self.spec.get("timeoutSeconds", 1)
        pod_ip = self.c.pod.sandbox["ip"]
        try:
            if "exec" in self.spec:
                return self.c.exec(self.spec["exec"]["command"], timeout), "command failed or timed out"
            if "tcpSocket" in self.spec:
                socket.create_connection((pod_ip, self.port(self.spec["tcpSocket"]["port"])), timeout).close()
                return True, ""
            if "httpGet" in self.spec:
                g = self.spec["httpGet"]
                conn = http.client.HTTPConnection(g.get("host") or pod_ip, self.port(g["port"]), timeout=timeout)
                try:
                    conn.request("GET", g.get("path", "/"), headers={"User-Agent": "kube-probe/lab"})
                    r = conn.getresponse()
                    return 200 <= r.status < 400, f"HTTP probe failed with statuscode: {r.status}"
                finally:
                    conn.close()
        except (OSError, http.client.HTTPException) as e:
            return False, f"{type(e).__name__}: {e}"
        return False, f"probe {sorted(self.spec)} is not supported"

    def port(self, port) -> int:
        if isinstance(port, int) or str(port).isdigit():
            return int(port)
        return next(p["containerPort"] for p in self.c.spec.get("ports", []) if p.get("name") == port)

    def run(self) -> None:
        c, agent = self.c, self.c.pod.agent
        if self.stop.wait(self.spec.get("initialDelaySeconds", 0)):
            return
        period = self.spec.get("periodSeconds", 10)
        while not self.stop.is_set():
            begin = time.time()
            if self.kind == "startupProbe" or c.started:       # the startup probe holds the other two back
                ok, message = self.ask()
                if self.stop.is_set() or c.attempt != self.attempt:
                    return
                changed = self.state.answer(ok)
                if not ok:
                    agent.event(c.pod, "Unhealthy", f"{self.kind[:-5].capitalize()} probe failed: {message}", c.name,
                                warning=True)
                if changed:
                    agent.trace(c.pod, self.kind, container=c.name, ok=ok)
                    if self.kind == "readinessProbe":
                        c.ready = ok
                        c.save()
                    elif self.kind == "startupProbe" and ok:
                        c.started = True
                        c.ready = "readinessProbe" not in c.spec
                        c.save()
                        c.pod.wake.set()
                        return
                    elif not ok:
                        c.pod.kill_container(c, f"{self.kind} failed")
                        return
                    c.pod.wake.set()
            self.stop.wait(max(0.0, period - (time.time() - begin)))


class Pod(threading.Thread):
    """The worker of one pod: it compares the wanted pod with the processes and acts on the difference."""

    def __init__(self, agent: "Agent", obj: dict):
        super().__init__(daemon=True)
        self.agent, self.obj = agent, obj
        self.uid = obj["metadata"]["uid"]
        self.id = self.uid.replace("-", "")[:12]
        self.ns, self.key = obj["metadata"]["namespace"], f"{obj['metadata']['namespace']}/{obj['metadata']['name']}"
        self.dir = agent.dir / "pods" / self.uid
        self.dir.mkdir(parents=True, exist_ok=True)
        write_json(self.dir / "pod.json", obj)
        self.sandbox: dict = read_json(self.dir / "sandbox.json", {})
        self.init = [Container(self, c, init=True) for c in obj["spec"].get("initContainers", [])]
        self.containers = [Container(self, c) for c in obj["spec"]["containers"]]
        self.wake = threading.Event()
        self.gone = False               # the object left the API server: stop without a grace period
        self.kills: queue.Queue = queue.Queue()
        self.posted: str = ""
        self.last_sync = time.time()
        for c in self.containers:       # containers that outlived a restart of the agent
            if c.running:
                c.start_probes()

    def update(self, obj: dict) -> None:
        self.obj = obj
        try:
            write_json(self.dir / "pod.json", obj)
        except FileNotFoundError:
            pass                        # the worker removed the folder a moment ago
        self.wake.set()

    def kill_container(self, c: Container, reason: str) -> None:
        """A probe failed. `reason` starts with the name of the probe; the probe can set its own grace period."""
        grace = c.spec[reason.split()[0]].get("terminationGracePeriodSeconds", grace_of(self.obj))
        self.kills.put((c, float(grace), reason))
        self.wake.set()

    def run(self) -> None:
        while True:
            try:
                if self.gone or self.obj["metadata"].get("deletionTimestamp"):
                    self.terminate()
                    return
                self.sync()
            except Exception as e:  # noqa: BLE001 - one broken pod must not stop the agent
                self.agent.event(self, "FailedSync", f"{type(e).__name__}: {e}", warning=True)
                time.sleep(1.0)
            self.wake.wait(logic.RELIST_S)
            self.wake.clear()

    # Wanted state.

    def sync(self) -> None:
        if not self.sandbox:
            self.make_sandbox()
            self.post_status()
        while not self.kills.empty():
            c, grace, reason = self.kills.get()
            c.stop(grace, reason)
        policy = self.obj["spec"].get("restartPolicy", "Always")
        for c in self.init:
            if c.attempt < 0 or (c.relist() and not c.running and not c.finished_ok):
                self.step(c, "OnFailure" if policy == "Always" else policy)
            if not c.finished_ok:
                break
        else:
            for c in self.containers:
                c.relist()
                self.step(c, policy)
            if time.time() - self.last_sync > self.agent.cfg.get("sync_s", logic.SYNC_S):
                self.last_sync = time.time()
                self.refresh_volumes()
        self.post_status()

    def step(self, c: Container, policy: str) -> None:
        """Start a container that never ran, or start it again after its back-off."""
        if c.attempt < 0:
            c.start()
            return
        if c.running:
            return
        if c.handled_exit != c.attempt:              # the agent sees this exit for the first time
            c.handled_exit = c.attempt
            c.stop_probes()
            c.ready = c.started = False
            s = c.seen
            c.last_exit = c.terminated()
            wait = c.backoff.after_exit(s["finished"] - s["started"])
            c.next_start = s["finished"] + wait
            c.save()
            self.agent.trace(self, "ExitSeen", container=c.name, exit_code=s["exit_code"], finished=s["finished"],
                             wait_s=wait, oom=bool(s.get("oom_kills")))
            if logic.should_restart(policy, s["exit_code"]) and wait > 0:
                self.agent.event(self, "BackOff", f"Back-off {wait:.0f}s restarting failed container {c.name}", c.name,
                                 warning=True)
        if logic.should_restart(policy, c.seen["exit_code"]):
            if time.time() >= c.next_start:
                c.start()
            else:
                c.waiting = ("CrashLoopBackOff", f"back-off {c.next_start - c.seen['finished']:.0f}s restarting "
                                                 f"failed container={c.name}")

    # Sandbox, volumes and files.

    def make_sandbox(self) -> None:
        meta, spec, agent = self.obj["metadata"], self.obj["spec"], self.agent
        host_net = spec.get("hostNetwork", False)
        argv = []
        if host_net:
            address, pod_ns = agent.ip, None
        else:
            agent.network_ready.wait()
            address, pod_ns = agent.take_address(self.uid), f"pod-{self.id}"
            net.del_pod(pod_ns)
            net.add_pod(agent.ns, pod_ns, address, agent.gateway, agent.pod_cidr, agent.mode)
            for s in spec.get("securityContext", {}).get("sysctls", []):     # a real kubelet wants a permission here
                net.sysctl(pod_ns, s["name"], s["value"])
            argv = ["nsenter", f"--net=/run/netns/{pod_ns}"]
        hostname = agent.name if host_net else spec.get("hostname") or meta["name"][:63]
        pause = subprocess.Popen([*argv, "unshare", "--ipc", "--uts", "sh", "-c",
                                  'hostname "$0" && echo ok && exec sleep infinity', hostname],
                                 stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, start_new_session=True)
        if pause.stdout.readline() != b"ok\n":
            raise RuntimeError("the sandbox process did not start")
        etc = self.dir / "etc"
        etc.mkdir(exist_ok=True)
        (etc / "hostname").write_text(hostname + "\n")
        (etc / "hosts").write_text(f"127.0.0.1\tlocalhost\n{address}\t{hostname}\n")
        # As in containerd: all containers of a pod share one /dev/shm of 64 MiB; with hostIPC it is the one of the node.
        shm = agent.dir / "shm" if spec.get("hostIPC") else self.dir / "shm"
        if not os.path.ismount(shm):
            shm.mkdir(exist_ok=True)
            net.sh("mount", "-t", "tmpfs", "-o", "mode=1777,nosuid,nodev,size=" + ("1g" if spec.get("hostIPC") else "64m"),
                   "tmpfs", str(shm))
        policy = spec.get("dnsPolicy", "ClusterFirst")
        cluster_dns = policy == "ClusterFirstWithHostNet" or (policy == "ClusterFirst" and not host_net)
        (etc / "resolv.conf").write_text(
            f"search {self.ns}.svc.cluster.local svc.cluster.local cluster.local\nnameserver {agent.dns}\n"
            "options ndots:5\n" if cluster_dns else "# DNS of the node: none in this lab\n")
        self.sandbox = {"pid": pause.pid, "ip": address, "netns": pod_ns, "since": time.time(),
                        "shm": str(shm)}
        write_json(self.dir / "sandbox.json", self.sandbox)
        self.obj["status"].update(podIP=address, hostIP=agent.ip)
        agent.trace(self, "Sandbox", ip=address)

    def read_data(self, kind: str, name: str) -> dict[str, str]:
        return self.agent.read_data(kind, self.ns, name)

    def mounts_of(self, container: dict) -> list[dict]:
        volumes = {v["name"]: v for v in self.obj["spec"].get("volumes", [])}
        etc = self.dir / "etc"
        out = [{"src": str(etc / n), "dst": f"/etc/{n}"} for n in ("hosts", "hostname", "resolv.conf")]
        if not any(m["mountPath"].rstrip("/") == "/dev/shm" for m in container.get("volumeMounts", [])):
            out.append({"src": self.sandbox["shm"], "dst": "/dev/shm"})
        for m in container.get("volumeMounts", []):
            src = self.volume(volumes[m["name"]])
            if m.get("subPath"):
                src = f"{src}/{m['subPath']}"
            out.append({"src": src, "dst": m["mountPath"].rstrip("/"), "ro": m.get("readOnly", False)})
        return sorted(out, key=lambda m: m["dst"].count("/"))

    def volume(self, v: dict) -> str:
        """Make one volume (one time for each pod) and return its folder."""
        if "hostPath" in v:             # each node of the lab has its own root folder
            path = self.agent.dir / "root" / v["hostPath"]["path"].lstrip("/")
            path.mkdir(parents=True, exist_ok=True)
            return str(path)
        folder = self.dir / "volumes" / v["name"]
        if folder.exists():
            return str(folder)
        if "emptyDir" in v:
            folder.mkdir(parents=True)
            if v["emptyDir"].get("medium") == "Memory":
                size = v["emptyDir"].get("sizeLimit")
                opts = ["-o", f"size={int(logic.quantity(size))}"] if size else []
                net.sh("mount", "-t", "tmpfs", *opts, "tmpfs", str(folder))
            return str(folder)
        files = self.volume_files(v)    # read before the folder exists: a missing ConfigMap leaves no empty volume
        folder.mkdir(parents=True)
        self.write_files(folder, files)
        return str(folder)

    def volume_files(self, v: dict) -> dict[str, str]:
        sources = v["projected"]["sources"] if "projected" in v else [v]
        files: dict[str, str] = {}
        for s in sources:
            if "configMap" in s or "secret" in s:
                kind, ref = ("ConfigMap", s["configMap"]) if "configMap" in s else ("Secret", s["secret"])
                try:
                    data = self.read_data(kind, ref.get("name") or ref.get("secretName"))
                except logic.MissingRef:
                    if ref.get("optional"):
                        continue
                    raise
                names = {i["key"]: i["path"] for i in ref.get("items", [])} or {k: k for k in data}
                files.update({path: data[key] for key, path in names.items()})
            elif "downwardAPI" in s:
                files.update({i["path"]: logic.field_value(self.obj, i["fieldRef"]["fieldPath"])
                              for i in s["downwardAPI"]["items"]})
            elif "serviceAccountToken" in s:
                t = s["serviceAccountToken"]
                files[t["path"]] = self.agent.token(self.obj, t.get("expirationSeconds", 3600), t.get("audience"))
            else:
                raise logic.MissingRef(f"volume source {sorted(s)} is not supported")
        return files

    @staticmethod
    def write_files(folder: pathlib.Path, files: dict[str, str]) -> bool:
        """Change all files of a volume in one step, as the kubelet does: a new folder, then one renamed link."""
        data = folder / "..data"
        if data.exists() and {str(p.relative_to(data)): p.read_text() for p in data.rglob("*") if p.is_file()} == files:
            return False
        fresh = folder / f"..{time.time_ns()}"
        for name, text in files.items():
            (fresh / name).parent.mkdir(parents=True, exist_ok=True)
            (fresh / name).write_text(text)
        fresh.mkdir(exist_ok=True)
        old = data.resolve() if data.exists() else None
        tmp = folder / "..data_tmp"
        tmp.symlink_to(fresh.name)
        os.replace(tmp, data)
        for name in {n.split("/")[0] for n in files}:
            if not (folder / name).is_symlink():
                (folder / name).symlink_to(f"..data/{name}")
        if old:
            shutil.rmtree(old, ignore_errors=True)
        return True

    def refresh_volumes(self) -> None:
        for v in self.obj["spec"].get("volumes", []):
            folder = self.dir / "volumes" / v["name"]
            if ("configMap" in v or "secret" in v) and folder.exists():
                try:
                    if self.write_files(folder, self.volume_files(v)):
                        self.agent.trace(self, "VolumeUpdated", volume=v["name"])
                except (logic.MissingRef, Unreachable, ApiError):
                    pass            # keep the old files

    # Status and deletion.

    def status(self) -> dict:
        now, old = logic.now_iso(), self.obj["status"].get("conditions", [])
        init_done = all(c.finished_ok for c in self.init)
        ready = init_done and all(c.running and c.ready for c in self.containers)
        policy = self.obj["spec"].get("restartPolicy", "Always")
        phase = logic.pod_phase(policy, [{"running": c.running, "exit_code": c.seen.get("exit_code")}
                                         for c in self.containers], init_done)
        lazy = ", ".join(c.name for c in self.containers if not (c.running and c.ready))
        why = {} if ready else {"reason": "ContainersNotReady", "message": f"containers with unready status: [{lazy}]"}
        cond = [logic.condition("Initialized", init_done, old, now), logic.condition("Ready", ready, old, now, **why),
                logic.condition("ContainersReady", ready, old, now, **why)]
        cond += [c for c in old if c["type"] not in ("Initialized", "Ready", "ContainersReady")]
        out = {"phase": phase, "conditions": cond, "hostIP": self.agent.ip,
               "startTime": logic.now_iso(self.sandbox.get("since")),
               "containerStatuses": [c.status() for c in self.containers]}
        if self.init:
            out["initContainerStatuses"] = [c.status() for c in self.init]
        if self.sandbox:
            out.update(podIP=self.sandbox["ip"], podIPs=[{"ip": self.sandbox["ip"]}])
        return out

    def post_status(self) -> None:
        status = self.status()
        text = json.dumps(status, sort_keys=True)
        if text == self.posted or self.agent.api_cut:      # the heartbeat finds the API server again
            return
        try:
            new = self.agent.api.patch(self.api_path + "/status", {"metadata": {"uid": self.uid}, "status": status})
            self.obj["status"] = new["status"]
            self.posted = text
            self.agent.trace(self, "StatusPosted", ready=next(c["status"] for c in status["conditions"]
                                                              if c["type"] == "Ready"), phase=status["phase"])
        except Unreachable:
            self.agent.api_cut = True   # the next relist after the next heartbeat tries again
        except ApiError as e:
            if e.status not in (404, 409):
                raise

    @property
    def api_path(self) -> str:
        return f"/api/v1/namespaces/{self.ns}/pods/{self.obj['metadata']['name']}"

    def terminate(self) -> None:
        agent = self.agent
        grace = 2.0 if self.gone else grace_of(self.obj)
        agent.trace(self, "Terminating", grace_s=grace, gone=self.gone)
        stops = [threading.Thread(target=c.stop, args=(grace, "pod deleted")) for c in self.init + self.containers]
        for t in stops:
            t.start()
        for t in stops:
            t.join()
        self.remove_sandbox()
        for _ in range(600):            # until the API server forgets the pod, or for 10 minutes
            try:
                agent.api.delete(self.api_path, {"kind": "DeleteOptions", "apiVersion": "v1", "gracePeriodSeconds": 0,
                                                 "preconditions": {"uid": self.uid}})
                break
            except ApiError:
                break                   # 404: gone; 409: a new pod has this name
            except Unreachable:
                time.sleep(1.0)
        agent.trace(self, "Removed")
        agent.forget(self)

    def remove_sandbox(self) -> None:
        if alive(self.sandbox.get("pid")):
            os.kill(self.sandbox["pid"], signal.SIGKILL)
        if self.sandbox.get("netns"):
            net.del_pod(self.sandbox["netns"])
        for v in self.obj["spec"].get("volumes", []):
            if v.get("emptyDir", {}).get("medium") == "Memory":
                net.sh("umount", "-l", str(self.dir / "volumes" / v["name"]), check=False)
        if not self.obj["spec"].get("hostIPC"):
            net.sh("umount", "-l", str(self.dir / "shm"), check=False)
        self.agent.free_address(self.uid)
        for c in self.init + self.containers:      # keep the logs of the pod for the reader of the lab
            for log in c.dir.glob("*/log"):
                keep = self.agent.dir / "old_logs" / f"{self.obj['metadata']['name']}_{c.name}_{log.parent.name}.log"
                keep.parent.mkdir(exist_ok=True)
                shutil.copyfile(log, keep)
            for cg in c.dir.glob("*/spec.json"):
                path = (read_json(cg) or {}).get("cgroup")
                if path and os.path.isdir(path):
                    for _ in range(50):
                        try:
                            os.rmdir(path)
                            break
                        except OSError:
                            time.sleep(0.02)
        shutil.rmtree(self.dir, ignore_errors=True)


class Images:
    """The image table: which files and which environment stand for an image name. Nothing is downloaded."""

    def __init__(self, table: list[dict]):
        self.table = table

    def find(self, image: str) -> dict | None:
        import fnmatch

        return next((row for row in self.table if fnmatch.fnmatch(image, row["image"])), None)


class Agent:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.name, self.ip, self.mode, self.dns = cfg["name"], cfg["ip"], cfg["mode"], cfg["dns"]
        self.ns = f"node-{self.name}"
        self.dir = pathlib.Path(cfg["dir"])
        (self.dir / "pods").mkdir(parents=True, exist_ok=True)
        self.edge = cfg.get("edge", False)
        self.api = Client(cfg["kubeconfig"], timeout=5.0)
        self.images = Images(cfg["images"])
        self.service_env = {"KUBERNETES_SERVICE_HOST": cfg["service_host"], "KUBERNETES_SERVICE_PORT": "443",
                            "KUBERNETES_SERVICE_PORT_HTTPS": "443"}
        self.pods: dict[str, Pod] = {}
        self.lock = threading.RLock()
        self.network_ready = threading.Event()
        self.pod_cidr = self.gateway = ""
        self.events: queue.Queue = queue.Queue(maxsize=1000)
        self.trace_file = open(self.dir / "trace.jsonl", "a", buffering=1)
        self.data_cache: dict[str, dict] = {}
        self.node_uid = ""
        # True while the API server does not answer. Then the agent works from its copies and does not wait for
        # timeouts, as the caches and the status manager of a kubelet do.
        self.api_cut = False

    # Records.

    def trace(self, pod: Pod | None, what: str, **kw) -> None:
        """One line with the exact time of each action: the measurements of the tutorial read this file."""
        row = {"t": time.time(), "node": self.name, "event": what}
        if pod:
            row["pod"] = pod.obj["metadata"]["name"]
        self.trace_file.write(json.dumps({**row, **kw}) + "\n")

    def event(self, pod: Pod, reason: str, message: str, container: str = "", warning: bool = False, **kw) -> None:
        self.trace(pod, reason, container=container, message=message, **kw)
        meta = pod.obj["metadata"]
        now = time.time()
        ref = {"kind": "Pod", "apiVersion": "v1", "namespace": pod.ns, "name": meta["name"], "uid": pod.uid}
        if container:
            ref["fieldPath"] = f"spec.containers{{{container}}}"
        body = {"apiVersion": "v1", "kind": "Event", "metadata": {"namespace": pod.ns, "name":
                f"{meta['name']}.{time.time_ns():x}"}, "involvedObject": ref, "reason": reason, "message": message,
                "type": "Warning" if warning else "Normal", "firstTimestamp": logic.now_iso(now), "count": 1,
                "lastTimestamp": logic.now_iso(now), "source": {"component": "lab-agent", "host": self.name}}
        try:
            self.events.put_nowait(body)
        except queue.Full:
            pass

    def event_loop(self) -> None:
        """Send the events. The same message for the same pod raises the counter of the first event."""
        known: dict[tuple, tuple[str, int]] = {}
        while True:
            body = self.events.get()
            path = f"/api/v1/namespaces/{body['metadata']['namespace']}/events"
            key = (body["involvedObject"]["uid"], body["reason"], body["message"])
            name, count = known.get(key, ("", 0))
            try:
                if name:
                    self.api.patch(f"{path}/{name}", {"count": count + 1, "lastTimestamp": body["lastTimestamp"]})
                else:
                    name = self.api.create(path, body)["metadata"]["name"]
                known[key] = (name, count + 1)
            except (ApiError, Unreachable):
                pass

    # Data from the API server, with a copy for the time without it.

    def read_data(self, kind: str, ns: str, name: str) -> dict[str, str]:
        key = f"{kind}_{ns}_{name}"
        file = self.dir / "cache" / f"{key}.json"
        if self.api_cut and key in self.data_cache:
            return self.data_cache[key]
        try:
            obj = self.api.get(f"/api/v1/namespaces/{ns}/{'configmaps' if kind == 'ConfigMap' else 'secrets'}/{name}")
        except ApiError as e:
            raise logic.MissingRef(f'{kind.lower()} "{name}" not found') if e.status in (403, 404) else e
        except Unreachable:
            self.api_cut = True
            if key in self.data_cache:
                return self.data_cache[key]
            if self.edge and file.exists():
                return read_json(file)
            raise
        data = dict(obj.get("data") or {})
        if kind == "Secret":
            data = {k: base64.b64decode(v).decode() for k, v in data.items()}
        self.data_cache[key] = data
        if self.edge:
            file.parent.mkdir(exist_ok=True, mode=0o700)
            write_json(file, data)
        return data

    def token(self, pod: dict, seconds: int, audience: str | None) -> str:
        sa, ns = pod["spec"].get("serviceAccountName", "default"), pod["metadata"]["namespace"]
        spec = {"expirationSeconds": seconds, "boundObjectRef": {"kind": "Pod", "apiVersion": "v1", "uid":
                pod["metadata"]["uid"], "name": pod["metadata"]["name"]}}
        if audience:
            spec["audiences"] = [audience]
        r = self.api.create(f"/api/v1/namespaces/{ns}/serviceaccounts/{sa}/token",
                            {"apiVersion": "authentication.k8s.io/v1", "kind": "TokenRequest", "spec": spec})
        return r["status"]["token"]

    def make_cgroup(self, name: str, memory: int | None) -> str | None:
        """A cgroup for one container. Without a delegated memory controller the lab runs with no limits."""
        base = self.cfg.get("cgroup")
        if not base:
            return None
        path = f"{base}/{name}"
        os.makedirs(path, exist_ok=True)
        for file, value in (("memory.max", memory), ("memory.swap.max", 0 if memory else None),
                            ("memory.oom.group", 1 if memory else None)):
            if value is not None:
                with open(f"{path}/{file}", "w") as f:
                    f.write(str(value))
        return path

    # Addresses.

    def take_address(self, uid: str) -> str:
        with self.lock:
            table = read_json(self.dir / "ipam.json", {"last": 1, "used": {}})
            if uid not in table["used"]:
                address, table["last"] = logic.next_address(self.pod_cidr, set(table["used"].values()), table["last"])
                table["used"][uid] = address
                write_json(self.dir / "ipam.json", table)
            return table["used"][uid]

    def free_address(self, uid: str) -> None:
        with self.lock:
            table = read_json(self.dir / "ipam.json", {"last": 1, "used": {}})
            if table["used"].pop(uid, None):
                write_json(self.dir / "ipam.json", table)

    # The node object.

    def node_status(self) -> dict:
        c = self.cfg["capacity"]
        now = logic.now_iso()
        ready = {"type": "Ready", "status": "True", "reason": "KubeletReady", "message": "lab agent is running"}
        rest = [{"type": f"{k}Pressure", "status": "False", "reason": f"KubeletHasSufficient{k}", "message": ""}
                for k in ("Memory", "Disk", "PID")]
        return {"capacity": c, "allocatable": self.cfg["allocatable"],
                "conditions": [{**x, "lastHeartbeatTime": now, "lastTransitionTime": now} for x in [ready, *rest]],
                "addresses": [{"type": "InternalIP", "address": self.ip}, {"type": "Hostname", "address": self.name}],
                "daemonEndpoints": {"kubeletEndpoint": {"Port": 10250}},
                "nodeInfo": {"machineID": "", "systemUUID": "", "bootID": "", "kernelVersion": os.uname().release,
                             "osImage": "host system, read-only", "containerRuntimeVersion": "lab://1",
                             "kubeletVersion": self.cfg["version"], "kubeProxyVersion": "", "operatingSystem": "linux",
                             "architecture": "amd64"}}

    def register(self) -> None:
        body = {"apiVersion": "v1", "kind": "Node", "metadata": {"name": self.name, "labels": {
            "kubernetes.io/hostname": self.name, "kubernetes.io/os": "linux", "kubernetes.io/arch": "amd64",
            **self.cfg.get("labels", {})}}, "spec": {"taints": self.cfg.get("taints", [])},
            "status": self.node_status()}
        try:
            node = self.api.create("/api/v1/nodes", body)
        except ApiError as e:
            if e.status != 409:
                raise
            node = self.api.get(f"/api/v1/nodes/{self.name}")
        self.node_uid = node["metadata"]["uid"]

    def heartbeat_loop(self) -> None:
        """The lease each 10 s; the node status when it differs, and at least each 5 minutes."""
        path = "/apis/coordination.k8s.io/v1/namespaces/kube-node-lease/leases"
        last_status, was_cut = 0.0, False
        while True:
            begin = time.time()
            try:
                if not self.node_uid:
                    self.register()
                spec = {"holderIdentity": self.name, "leaseDurationSeconds": logic.LEASE_S,
                        "renewTime": logic.micro_iso(begin)}
                try:
                    self.api.patch(f"{path}/{self.name}", {"spec": spec})
                except ApiError as e:
                    if e.status != 404:
                        raise
                    self.api.create(path, {"apiVersion": "coordination.k8s.io/v1", "kind": "Lease", "metadata": {
                        "name": self.name, "ownerReferences": [{"apiVersion": "v1", "kind": "Node", "name": self.name,
                                                                "uid": self.node_uid}]}, "spec": spec})
                node = self.api.get(f"/api/v1/nodes/{self.name}")
                ready = next((c["status"] for c in node["status"].get("conditions", []) if c["type"] == "Ready"), "")
                same = node["status"].get("allocatable", {}).items() >= self.cfg["allocatable"].items()
                if ready != "True" or not same or begin - last_status > 300:
                    self.api.patch(f"/api/v1/nodes/{self.name}/status", {"status": self.node_status()})
                    last_status = begin
                if was_cut:
                    self.trace(None, "Reconnected")
                    self.drop_watch()
                was_cut = self.api_cut = False
            except (ApiError, Unreachable) as e:
                if not was_cut:
                    self.trace(None, "HeartbeatFailed", message=str(e))
                was_cut = True
                self.api_cut = isinstance(e, Unreachable)
            time.sleep(1.0 if was_cut else max(0.1, logic.HEARTBEAT_S - (time.time() - begin)))

    def network_loop(self) -> None:
        """The part of a CNI plugin: wait for the pod network of this node, then keep the ways to the others.

        It has its own user `lab-cni`. The credentials of a node may read only the Node object of that node.
        """
        api = Client(self.cfg["cni_kubeconfig"], timeout=5.0)
        while True:
            try:
                nodes = api.items("/api/v1/nodes")
                own = next((n for n in nodes if n["metadata"]["name"] == self.name), None)
                if own and own["spec"].get("podCIDR"):
                    if not self.network_ready.is_set():
                        self.set_network(own["spec"]["podCIDR"])
                    for n in nodes:
                        if n is not own and n["spec"].get("podCIDR"):
                            address = next(a["address"] for a in n["status"]["addresses"] if a["type"] == "InternalIP")
                            net.connect_peer(self.ns, address, n["spec"]["podCIDR"], self.mode)
            except Unreachable:
                pass
            except (ApiError, KeyError, StopIteration, RuntimeError) as e:
                print(f"network: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            time.sleep(0.2 if not self.network_ready.is_set() else 5.0)

    def set_network(self, cidr: str) -> None:
        self.pod_cidr = cidr
        self.gateway = net.setup_cni(self.ns, self.ip, cidr, self.mode)
        write_json(self.dir / "network.json", {"cidr": cidr})
        self.network_ready.set()

    # The pods of this node.

    def drop_watch(self) -> None:
        """After a cut the old connection can stay silent for minutes: close it, so that the agent lists again."""
        self.relist_now.set()
        self.api.abort_watch()

    def pod_loop(self) -> None:
        """List, then watch. After each break: list again, so the agent never misses a deletion."""
        path, mine = "/api/v1/pods", {"fieldSelector": f"spec.nodeName={self.name}"}
        while True:
            try:
                listing = self.api.get(path, **mine)
                seen = {p["metadata"]["uid"] for p in listing["items"]}
                self.adopt(skip=seen)           # folders of pods that were deleted while the agent was away
                for p in listing["items"]:
                    self.wanted(p)
                for uid in [u for u in self.pods if u not in seen]:
                    self.unwanted(uid)
                self.relist_now.clear()
                for e in self.api.watch(path, listing["metadata"]["resourceVersion"], timeout_s=60, **mine):
                    if e["type"] in ("ADDED", "MODIFIED"):
                        self.wanted(e["object"])
                    elif e["type"] == "DELETED":
                        self.unwanted(e["object"]["metadata"]["uid"])
                    if self.relist_now.is_set():
                        break
            except Unreachable:
                time.sleep(0.5)
            except ApiError as e:
                if e.status != 410:         # 410: the watch is too old, so list again
                    print(f"pods: {e}", file=sys.stderr, flush=True)
                time.sleep(0.5)

    def wanted(self, obj: dict) -> None:
        with self.lock:
            pod = self.pods.get(obj["metadata"]["uid"])
            if pod is None:
                if obj["status"].get("phase") in ("Succeeded", "Failed") and not obj["metadata"].get(
                        "deletionTimestamp"):
                    return
                obj.setdefault("status", {})
                pod = self.pods[obj["metadata"]["uid"]] = Pod(self, obj)
                self.trace(pod, "Bound")
                pod.start()
            else:
                pod.update(obj)

    def unwanted(self, uid: str) -> None:
        with self.lock:
            pod = self.pods.get(uid)
            if pod:
                pod.gone = True
                pod.wake.set()

    def forget(self, pod: Pod) -> None:
        with self.lock:
            self.pods.pop(pod.uid, None)

    def adopt(self, skip: set[str] = frozenset()) -> None:
        """Take over the pods on the disk: in edge mode at the start, and after each list to find leftovers."""
        saved = read_json(self.dir / "network.json")
        if saved and not self.network_ready.is_set():
            self.set_network(saved["cidr"])
        for file in sorted((self.dir / "pods").glob("*/pod.json")):
            obj = read_json(file)
            if obj and obj["metadata"]["uid"] not in skip and obj["metadata"]["uid"] not in self.pods:
                self.wanted(obj)

    def run(self) -> None:
        self.relist_now = threading.Event()
        self.trace(None, "AgentStart", edge=self.edge, pid=os.getpid())
        try:
            self.api.request("GET", "/readyz", raw=True)
        except (Unreachable, ApiError):
            if self.edge:
                self.adopt()
        for target in (self.heartbeat_loop, self.network_loop, self.event_loop, self.serve_logs):
            threading.Thread(target=target, daemon=True).start()
        self.pod_loop()

    # `kubectl logs`: the API server asks the agent on port 10250.

    def serve_logs(self) -> None:
        agent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                url = urllib.parse.urlparse(self.path)
                part = url.path.strip("/").split("/")
                query = dict(urllib.parse.parse_qsl(url.query))
                if len(part) != 4 or part[0] != "containerLogs":
                    self.send_error(404, "the lab agent serves container logs only")
                    return
                pod = next((p for p in list(agent.pods.values()) if p.key == f"{part[1]}/{part[2]}"), None)
                c = pod and next((c for c in pod.init + pod.containers if c.name == part[3]), None)
                attempt = c.attempt - (query.get("previous") == "true") if c else -1
                if attempt < 0:
                    self.send_error(400, "the container has no log yet")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                agent.copy_log(c, attempt, self.wfile, query)

            def log_message(self, *a):
                pass

        ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH, cafile=self.cfg["ca"])
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_cert_chain(self.cfg["cert"], self.cfg["key"])
        server = http.server.ThreadingHTTPServer((self.ip, 10250), Handler)
        server.daemon_threads = True
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
        server.serve_forever()

    def copy_log(self, c: Container, attempt: int, out, query: dict) -> None:
        path = c.dir / str(attempt) / "log"
        try:
            with open(path, "rb") as f:
                text = f.read()
                if "tailLines" in query:
                    n = int(query["tailLines"])
                    text = b"".join(text.splitlines(keepends=True)[-n:]) if n else b""
                out.write(text)
                out.flush()
                while query.get("follow") == "true":
                    text = f.read()
                    if text:
                        out.write(text)
                        out.flush()
                    elif not path.exists() or c.attempt != attempt or not c.running:
                        break
                    else:
                        time.sleep(0.1)
        except OSError:
            pass                        # the reader closed the connection


def main() -> None:
    with open(sys.argv[1]) as f:
        cfg = json.load(f)
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))      # the containers stay, as with a real kubelet
    Agent(cfg).run()


if __name__ == "__main__":
    main()
