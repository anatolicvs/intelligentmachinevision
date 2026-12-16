# SPDX-License-Identifier: Apache-2.0
"""The network of the lab: nodes, pods and faults, made with `ip`, `bridge` and `tc` in private network namespaces.

    br-nodes (172.30.0.0/24)                the "machine room": one Ethernet segment for all nodes
      node-<name>: eth0 172.30.0.X          one network namespace for each node
        cni0 10.244.N.1                     the pod bridge of the node, as the CNI plugin `bridge` makes it
          pod-<id>: eth0 10.244.N.Y         one network namespace for each pod

Two ways to connect the pods of different nodes:

    routed    cni0 stays alone; each node has a route to the pod network of each other node (as in kindnet).
              IP routers do not forward multicast, so DDS multicast discovery stops at the node.
    flat      cni0 also holds a VXLAN device that floods broadcast and multicast to all nodes (as Flannel does
              not, and as Cilium does for the groups that you add). All pods share one Ethernet segment.
"""
from __future__ import annotations

import ipaddress
import os
import subprocess

NODE_NET = ipaddress.ip_network("172.30.0.0/24")
POD_NET = ipaddress.ip_network("10.244.0.0/16")
SERVICE_NET = ipaddress.ip_network("10.96.0.0/16")
MODES = ("routed", "flat")


def sh(*argv: str, check: bool = True, ns: str | None = None) -> str:
    """Run one command, in the network namespace `ns` when it is given."""
    if ns:
        argv = ("nsenter", f"--net=/run/netns/{ns}", *argv)
    p = subprocess.run(argv, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"{' '.join(argv)}: exit {p.returncode}: {p.stderr.strip()}")
    return p.stdout


def ip(args: str, ns: str | None = None, check: bool = True) -> str:
    return sh("ip", *args.split(), ns=ns, check=check)


def sysctl(ns: str, name: str, value: str | None = None) -> str:
    """Read or write a kernel setting of one network namespace. The names net.* belong to the namespace."""
    path = "/proc/sys/" + name.replace(".", "/")
    if value is not None:
        sh("sh", "-c", f'echo "$1" > {path}', "sh", value, ns=ns)
    return sh("cat", path, ns=ns).strip()


def fragment_memory(ns: str) -> int:
    """Bytes that the kernel of a namespace holds for IP packets that are not complete yet."""
    line = next(x for x in sh("cat", "/proc/net/sockstat", ns=ns).splitlines() if x.startswith("FRAG"))
    return int(line.split()[-1])


def machine_room() -> None:
    """The segment that joins the nodes. Run once, in the first network namespace of the lab."""
    ip("link set lo up")
    ip("link add br-nodes type bridge mcast_snooping 0")
    ip("link set br-nodes up")


def add_node(name: str, address: str) -> None:
    ns = f"node-{name}"
    ip(f"netns add {ns}")
    ip(f"link add u-{name} type veth peer name eth0 netns {ns}")
    ip(f"link set u-{name} master br-nodes up")
    ip("link set lo up", ns)
    ip(f"addr add {address}/{NODE_NET.prefixlen} dev eth0", ns)
    ip("link set eth0 up", ns)
    sysctl(ns, "net.ipv4.ip_forward", "1")


def setup_cni(ns: str, node_ip: str, pod_cidr: str, mode: str) -> str:
    """Make the pod bridge of a node. Returns the address of the bridge: the gateway of the pods."""
    net = ipaddress.ip_network(pod_cidr)
    gateway = str(net[1])
    if "cni0" in ip("-o link show", ns):
        return gateway
    ip("link add cni0 type bridge mcast_snooping 0", ns)
    prefix = net.prefixlen if mode == "routed" else POD_NET.prefixlen
    ip(f"addr add {gateway}/{prefix} dev cni0", ns)
    ip("link set cni0 up", ns)
    if mode == "flat":
        ip(f"link add vxlan0 type vxlan id 42 dstport 4789 local {node_ip} dev eth0", ns)
        ip("link set vxlan0 master cni0 mtu 1450 up", ns)
    # Pods that talk to an address outside the cluster network leave with the address of the node.
    sh("nft", f"add table ip lab; add chain ip lab post {{ type nat hook postrouting priority 100; }}; "
       f"add rule ip lab post ip saddr {pod_cidr} ip daddr != {{ {POD_NET}, {NODE_NET} }} masquerade", ns=ns)
    return gateway


def connect_peer(ns: str, peer_ip: str, peer_cidr: str, mode: str) -> None:
    """Tell a node how to reach the pods of another node."""
    if mode == "routed":
        ip(f"route replace {peer_cidr} via {peer_ip}", ns)
        return
    fdb = sh("bridge", "fdb", "show", "dev", "vxlan0", ns=ns)
    if not any(line.startswith("00:00:00:00:00:00") and f"dst {peer_ip} " in line + " " for line in fdb.splitlines()):
        sh("bridge", "fdb", "append", "00:00:00:00:00:00", "dev", "vxlan0", "dst", peer_ip, ns=ns)


def add_pod(node_ns: str, pod_ns: str, address: str, gateway: str, pod_cidr: str, mode: str) -> None:
    """Give a pod its own network namespace, one interface and one address."""
    prefix = ipaddress.ip_network(pod_cidr).prefixlen if mode == "routed" else POD_NET.prefixlen
    host_if = "v" + pod_ns.removeprefix("pod-")[:13]
    ip(f"netns add {pod_ns}")
    ip(f"link add {host_if} type veth peer name eth0 netns {pod_ns}", node_ns)
    ip(f"link set {host_if} master cni0 up", node_ns)
    ip("link set lo up", pod_ns)
    ip(f"addr add {address}/{prefix} dev eth0", pod_ns)
    ip("link set eth0 up" + (" mtu 1450" if mode == "flat" else ""), pod_ns)
    ip(f"route add default via {gateway}", pod_ns)


def del_pod(pod_ns: str) -> None:
    if os.path.exists(f"/run/netns/{pod_ns}"):
        ip(f"netns del {pod_ns}", check=False)


def set_link(node: str, up: bool) -> None:
    """Plug or unplug the network cable of a node. Run in the first namespace of the lab."""
    ip(f"link set u-{node} {'up' if up else 'down'}")


def shape(node: str, spec: str | None) -> None:
    """Delay, loss or rate on the cable of a node in both directions, for example `delay 20ms 5ms loss 1%`."""
    ns = f"node-{node}"
    for dev, where in ((f"u-{node}", None), ("eth0", ns)):
        sh("tc", "qdisc", "del", "dev", dev, "root", ns=where, check=False)
        if spec:
            sh("tc", "qdisc", "add", "dev", dev, "root", "netem", *spec.split(), ns=where)
