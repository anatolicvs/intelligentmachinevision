# SPDX-License-Identifier: Apache-2.0
"""The command line of the lab. `lab.sh` starts it in the ROS environment.

    doctor                     show what this machine allows
    up [--mode flat]           start the cluster and keep it until Ctrl-C or `down`
    down                       stop the cluster that `up` started
    kubectl ARGS               the official kubectl, inside the running cluster
    exec POD [-c NAME] -- CMD  run a command in a container of the running cluster
    shell                      a shell inside the namespaces of the running cluster
    run NAME [NAME ...]        run experiments and write results/NAME.json  (`run list` shows them)
    validate                   check each upstream manifest with a server-side dry run
    test [PYTEST ARGS]         all tests

The first process makes a user, network, mount, PID, IPC and UTS namespace. All programs of the lab live in there.
No other user can reach a port of the lab, and the kernel ends every process when the first one ends.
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

HERE = pathlib.Path(__file__).resolve().parents[1]


def pid_file() -> pathlib.Path:
    return pathlib.Path(os.environ.get("XDG_RUNTIME_DIR") or os.path.expanduser("~")) / "ros_k8s_lab.json"


def can_delegate() -> bool:
    """True when the systemd user manager can give the lab its own cgroup with the memory controller."""
    if not shutil.which("systemd-run") or not os.environ.get("XDG_RUNTIME_DIR"):
        return False
    script = 'cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup); grep -qw memory "$cg/cgroup.controllers" && test -w "$cg"'
    p = subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "-p", "Delegate=yes", "--", "sh", "-c", script],
                       capture_output=True)
    return p.returncode == 0


def enter_new(argv: list[str]) -> None:
    """Replace this process by the same program in new namespaces, with its own cgroup when that is possible."""
    cmd = ["unshare", "--user", "--map-root-user", "--net", "--mount", "--pid", "--ipc", "--uts", "--fork",
           "--mount-proc", "--kill-child", sys.executable, "-m", "k8slab", *argv]
    if can_delegate():
        # A cgroup that limits its children may hold no process itself: move this process into the child `lab` first.
        script = ('cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup); mkdir "$cg/lab" "$cg/containers"; '
                  'echo $$ > "$cg/lab/cgroup.procs"; echo "+memory +pids" > "$cg/cgroup.subtree_control" && '
                  'echo "+memory +pids" > "$cg/containers/cgroup.subtree_control" && '
                  'export K8SLAB_CGROUP="$cg/containers"; exec "$@"')
        cmd = ["systemd-run", "--user", "--scope", "--quiet", "-p", "Delegate=yes", "--", "sh", "-c", script, "lab",
               *cmd]
    os.environ["K8SLAB_INNER"] = "1"
    os.environ["K8SLAB_HOST"] = os.uname().nodename.split(".")[0]
    os.environ["K8SLAB_OUTER_NET"] = os.readlink("/proc/self/ns/net")
    os.environ["PYTHONPATH"] = f"{HERE}:{os.environ.get('PYTHONPATH', '')}"
    if argv[0] == "up":
        pid_file().write_text(json.dumps({"pid": os.getpid()}))
        pid_file().chmod(0o600)
    os.execvp(cmd[0], cmd)


def running_lab() -> int:
    """The PID of the first process inside the namespaces of the lab that `up` started."""
    try:
        outer = json.loads(pid_file().read_text())["pid"]
        for p in os.listdir("/proc"):
            if p.isdigit():
                try:
                    stat = pathlib.Path(f"/proc/{p}/stat").read_text()
                    cmd = pathlib.Path(f"/proc/{p}/cmdline").read_bytes()
                except OSError:
                    continue
                if int(stat.rsplit(")", 1)[1].split()[1]) == outer and b"k8slab" in cmd:
                    return int(p)
    except (OSError, ValueError, KeyError):
        pass
    sys.exit("No lab is running. Start one: bash integrations/ros_k8s/lab.sh up")


def enter_running(argv: list[str]) -> None:
    from .cluster import WORK, binaries

    pid = running_lab()
    os.environ["KUBECONFIG"] = f"{WORK}/pki/admin.kubeconfig"
    os.environ["PATH"] = f"{binaries()}:{os.environ['PATH']}"
    os.environ["K8SLAB_INNER"] = "1"
    os.environ["PYTHONPATH"] = f"{HERE}:{os.environ.get('PYTHONPATH', '')}"
    # `nsenter --wd` would open the folder before it enters the mount namespace; `env --chdir` opens it inside.
    os.execvp("nsenter", ["nsenter", f"--target={pid}", "--user", "--preserve-credentials", "--net", "--mount", "--pid",
                          "--ipc", "--uts", "env", f"--chdir={os.getcwd()}", *argv])


def init_process(main) -> None:
    """PID 1 of the lab: start the real program, collect ended orphans, and end when the program ends."""
    child = os.fork()
    if child == 0:
        prepare()
        sys.exit(main())
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda s, _: os.kill(child, s))
    while True:
        try:
            pid, status = os.wait()
        except InterruptedError:
            continue
        if pid == child:
            os._exit(abs(os.waitstatus_to_exitcode(status)) & 0xFF)


def prepare() -> None:
    """A private /run in memory: network namespaces, keys and the data of etcd live there."""
    from .net import sh

    sh("mount", "--make-rprivate", "/")
    sh("mount", "-t", "tmpfs", "-o", "mode=700,size=4g", "tmpfs", "/run")
    os.makedirs("/run/netns")


def doctor() -> int:
    from .cluster import binaries

    rows = []
    p = subprocess.run(["unshare", "-Urnm", "--pid", "--fork", "--mount-proc", "sh", "-c",
                        "ip link add br0 type bridge && ip link add ve0 type veth peer name ve1 && echo ok"],
                       capture_output=True, text=True)
    rows.append(("user, network, mount and PID namespaces without root", p.stdout.strip() == "ok", p.stderr.strip()))
    for tool in ("unshare", "nsenter", "ip", "bridge", "tc", "nft"):
        rows.append((f"program {tool}", shutil.which(tool) is not None, ""))
    rows.append(("memory limits (delegated cgroup of the systemd user session)", can_delegate(), "optional"))
    try:
        folder = binaries()
        rows.append(("pinned Kubernetes binaries", True, ""))
        v = subprocess.run([folder / "kubectl", "version", "--client"], capture_output=True, text=True).stdout
        rows.append(("kubectl starts", "v1.37" in v, v.splitlines()[0] if v else ""))
    except SystemExit as e:
        rows.append(("pinned Kubernetes binaries", False, str(e)))
    try:
        import rclpy  # noqa: F401

        rows.append(("ROS 2 Python client", True, os.environ.get("ROS_DISTRO", "")))
    except ImportError as e:
        rows.append(("ROS 2 Python client", False, str(e)))
    for what, ok, note in rows:
        print(f"{'ok  ' if ok else 'MISS'}  {what}" + (f"  ({note})" if note else ""))
    return 0 if all(ok or note == "optional" for _, ok, note in rows) else 1


def up(args: list[str]) -> int:
    from .cluster import Lab

    mode = args[args.index("--mode") + 1] if "--mode" in args else "routed"
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        with Lab(mode=mode, verbose=True):
            print("[lab] ready. Second terminal: bash integrations/ros_k8s/lab.sh kubectl get nodes", flush=True)
            while True:
                time.sleep(3600)
    except KeyboardInterrupt:
        print("[lab] stopped", flush=True)
    return 0


def inner(cmd: str, args: list[str]) -> int:
    if cmd == "up":
        return up(args)
    if cmd == "run":
        import experiments

        return experiments.main(args)
    if cmd == "validate":
        import validate_upstream

        return validate_upstream.main(args)
    if cmd == "python":                # for own experiments: lab.sh python FILE.py [ARGS]
        import runpy

        sys.argv = args
        runpy.run_path(args[0], run_name="__main__")
        return 0
    if cmd == "test":
        import pytest

        named = any((HERE / a.split("::")[0]).exists() for a in args)       # tests/test_stream.py runs this file only
        return pytest.main([*([] if named else [str(HERE / "tests")]), "-p", "no:cacheprovider", "-q", *args])
    sys.exit(__doc__)


def main() -> int:
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("help", [])
    if os.environ.get("K8SLAB_INNER") == "1" and os.getpid() == 1:
        init_process(lambda: inner(cmd, args))
    if cmd == "doctor":
        return doctor()
    if cmd == "down":
        os.kill(running_lab(), signal.SIGTERM)
        return 0
    if cmd == "kubectl":
        enter_running(["kubectl", *args])
    if cmd == "shell":
        enter_running(["bash", *args])
    if cmd == "exec":
        split = args.index("--")
        head, command = args[:split], args[split + 1:]
        name = head[head.index("-c") + 1] if "-c" in head else ""
        enter_running([sys.executable, "-c", "import sys; from k8slab.cluster import exec_by_name; "
                       "exec_by_name(sys.argv[1], sys.argv[2], sys.argv[3:])", head[0], name, *command])
    if cmd == "run" and (not args or args[0] == "list"):
        sys.path.insert(0, str(HERE))
        import experiments

        return experiments.main(["list"])
    if cmd in ("up", "run", "validate", "test", "python"):
        enter_new([cmd, *args])
    print(__doc__)
    return 0 if cmd in ("help", "-h", "--help") else 2


if __name__ == "__main__":
    sys.exit(main())
