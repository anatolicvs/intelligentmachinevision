# SPDX-License-Identifier: Apache-2.0
"""The rules of the node agent as pure functions and small state machines: no process, no socket, no clock.

Each rule copies the documented behavior of the kubelet. The defaults come from Kubernetes v1.37.4:
`pkg/kubelet/kubelet.go`, `pkg/kubelet/apis/config/v1beta1/defaults.go`.
"""
from __future__ import annotations

import dataclasses
import datetime
import math
import re

BACKOFF_INITIAL_S = 10.0     # initialCrashLoopBackOff
BACKOFF_MAX_S = 300.0        # MaxContainerBackOff
BACKOFF_RESET_S = 600.0      # a container that ran this long starts again with the initial delay (2 x maximum)
RELIST_S = 1.0               # genericPlegRelistPeriod: how often the agent looks for containers that ended
LEASE_S = 40                 # nodeLeaseDurationSeconds
HEARTBEAT_S = 10.0           # a quarter of the lease; also nodeStatusUpdateFrequency
SYNC_S = 60.0                # syncFrequency: how often mounted ConfigMaps are read again
DEFAULT_GRACE_S = 30

_SUFFIX = {"": 1, "n": 1e-9, "u": 1e-6, "m": 1e-3, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12, "P": 1e15,
           "Ki": 2**10, "Mi": 2**20, "Gi": 2**30, "Ti": 2**40, "Pi": 2**50}


def quantity(text) -> float:
    """'500m' -> 0.5, '64Mi' -> 67108864."""
    m = re.fullmatch(r"([0-9.]+(?:[eE][-+]?[0-9]+)?)([numkKMGTP]i?|)", str(text).strip())
    if not m or m.group(2) not in _SUFFIX:
        raise ValueError(f"not a quantity: {text!r}")
    return float(m.group(1)) * _SUFFIX[m.group(2)]


def allocatable(capacity_cpu: float, capacity_memory: float, reserved_cpu: float, reserved_memory: float,
                eviction_fraction: float) -> tuple[float, float]:
    """Node Allocatable: capacity minus the reserve minus the hard eviction threshold (memory only)."""
    return capacity_cpu - reserved_cpu, capacity_memory - reserved_memory - eviction_fraction * capacity_memory


def expand(text: str, env: dict[str, str]) -> str:
    """Replace $(NAME) in a command or a value. $$(NAME) stays as $(NAME); an unknown name stays as it is."""
    def one(m: re.Match) -> str:
        if m.group(0).startswith("$$"):
            return m.group(0)[1:]
        return env.get(m.group(1), m.group(0))
    return re.sub(r"\$?\$\(([A-Za-z_][A-Za-z0-9_.-]*)\)", one, text)


class MissingRef(Exception):
    """A ConfigMap, a Secret or a key is not there: the container waits with CreateContainerConfigError."""


def field_value(pod: dict, path: str) -> str:
    """The downward API: one field of the pod as a string."""
    special = {"status.podIP": pod["status"].get("podIP", ""), "status.hostIP": pod["status"].get("hostIP", ""),
               "spec.nodeName": pod["spec"].get("nodeName", ""),
               "spec.serviceAccountName": pod["spec"].get("serviceAccountName", "default")}
    if path in special:
        return special[path]
    m = re.fullmatch(r"metadata\.(labels|annotations)\['([^']+)'\]", path)
    if m:
        return pod["metadata"].get(m.group(1), {}).get(m.group(2), "")
    if path in ("metadata.name", "metadata.namespace", "metadata.uid"):
        return pod["metadata"][path.split(".")[1]]
    raise MissingRef(f"fieldPath {path} is not supported")


def container_env(container: dict, pod: dict, base: dict[str, str], read) -> dict[str, str]:
    """The environment of a container: the image, then envFrom, then env. `read(kind, name)` returns the data."""
    env = dict(base)

    def lookup(kind: str, ref: dict, key: str | None):
        try:
            data = read(kind, ref["name"])
        except MissingRef:
            if ref.get("optional"):
                return {} if key is None else None
            raise
        if key is None:
            return data
        if key not in data:
            if ref.get("optional"):
                return None
            raise MissingRef(f"couldn't find key {key} in {kind} {ref['name']}")
        return data[key]

    for src in container.get("envFrom", []):
        for field, kind in (("configMapRef", "ConfigMap"), ("secretRef", "Secret")):
            if field in src:
                env.update({src.get("prefix", "") + k: v for k, v in lookup(kind, src[field], None).items()})
    for e in container.get("env", []):
        if "value" in e or "valueFrom" not in e:
            env[e["name"]] = expand(e.get("value", ""), env)
            continue
        f = e["valueFrom"]
        if "fieldRef" in f:
            env[e["name"]] = field_value(pod, f["fieldRef"]["fieldPath"])
        elif "configMapKeyRef" in f:
            value = lookup("ConfigMap", f["configMapKeyRef"], f["configMapKeyRef"]["key"])
            if value is not None:
                env[e["name"]] = value
        elif "secretKeyRef" in f:
            value = lookup("Secret", f["secretKeyRef"], f["secretKeyRef"]["key"])
            if value is not None:
                env[e["name"]] = value
        else:
            raise MissingRef(f"valueFrom {sorted(f)} is not supported")
    return env


class Backoff:
    """The wait before the next start of a container: 0 s, 10 s, 20 s, 40 s ... 300 s."""

    def __init__(self, initial: float = BACKOFF_INITIAL_S, maximum: float = BACKOFF_MAX_S,
                 reset: float = BACKOFF_RESET_S):
        self.initial, self.maximum, self.reset = initial, maximum, reset
        self.delay = 0.0

    def after_exit(self, ran_s: float) -> float:
        """Call it when a container ended after `ran_s` seconds. Returns the wait, counted from the end."""
        if ran_s >= self.reset:
            self.delay = 0.0
        wait = self.delay
        self.delay = min(self.maximum, max(self.initial, 2 * self.delay))
        return wait


@dataclasses.dataclass
class ProbeState:
    """Counts the answers of one probe. `state` changes after enough equal answers in a row."""
    success_threshold: int = 1
    failure_threshold: int = 3
    state: bool | None = None       # None: no decision yet
    _last: bool | None = None
    _run: int = 0

    def answer(self, ok: bool) -> bool:
        """Add one answer. Returns True when the state changed."""
        self._run = self._run + 1 if ok == self._last else 1
        self._last = ok
        need = self.success_threshold if ok else self.failure_threshold
        if self._run >= need and self.state != ok:
            self.state = ok
            return True
        return False


def now_iso(t: float | None = None) -> str:
    t = datetime.datetime.now(datetime.timezone.utc).timestamp() if t is None else t
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def micro_iso(t: float) -> str:
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def should_restart(policy: str, exit_code: int) -> bool:
    return policy == "Always" or (policy == "OnFailure" and exit_code != 0)


def pod_phase(policy: str, states: list[dict], init_done: bool) -> str:
    """The phase from the container states. Each state: {'running': bool, 'exit_code': int or None, 'waiting': bool}."""
    if not init_done or not states:
        return "Pending"
    if all(s["exit_code"] is not None and not s["running"] and not should_restart(policy, s["exit_code"])
           for s in states):
        return "Succeeded" if all(s["exit_code"] == 0 for s in states) else "Failed"
    if any(s["running"] or s["exit_code"] is not None for s in states):
        return "Running"
    return "Pending"


def condition(kind: str, ok: bool, old: list[dict], now: str, reason: str = "", message: str = "") -> dict:
    """A pod condition. The transition time changes only when the status changes."""
    status = "True" if ok else "False"
    before = next((c for c in old if c["type"] == kind), None)
    since = before["lastTransitionTime"] if before and before["status"] == status else now
    out = {"type": kind, "status": status, "lastTransitionTime": since, "lastProbeTime": None}
    if reason:
        out["reason"] = reason
    if message:
        out["message"] = message
    return out


def next_address(pod_cidr: str, used: set[str], last: int) -> tuple[str, int]:
    """The next free address after `last` in round-robin order, as the IPAM plugin `host-local` does."""
    import ipaddress

    net = ipaddress.ip_network(pod_cidr)
    size = net.num_addresses
    for step in range(1, size):
        i = 2 + (last - 2 + step) % (size - 3)        # .0 is the network, .1 the gateway, the last the broadcast
        if str(net[i]) not in used:
            return str(net[i]), i
    raise RuntimeError(f"no free address in {pod_cidr}")


def t_interval(values: list[float], confidence: float = 0.95) -> tuple[float, float]:
    """Mean and half width of the Student t interval. The quantile comes from a bisection of the t distribution."""
    n = len(values)
    mean = math.fsum(values) / n
    if n < 2:
        return mean, float("nan")
    sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1))
    return mean, t_quantile(0.5 + confidence / 2, n - 1) * sd / math.sqrt(n)


def t_quantile(p: float, dof: int) -> float:
    """Quantile of the Student t distribution, p > 0.5, by Simpson integration and bisection."""
    c = math.exp(math.lgamma((dof + 1) / 2) - math.lgamma(dof / 2)) / math.sqrt(dof * math.pi)

    def cdf(t: float) -> float:
        n = 2000
        h = t / n
        f = [c * (1 + (i * h) ** 2 / dof) ** (-(dof + 1) / 2) for i in range(n + 1)]
        return 0.5 + h / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2]))

    lo, hi = 0.0, 1000.0
    while cdf(hi) < p:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return (lo + hi) / 2
