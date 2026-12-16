# SPDX-License-Identifier: Apache-2.0
"""Container runtime of the lab: start one container from a JSON spec with Linux namespaces. Standard library only.

    python -I -S shim.py run SPEC.json       # returns at once; a detached shim watches the container
    python -I -S shim.py exec STATE.json -- COMMAND [ARG ...]

The shim plays the role of `containerd-shim` plus `runc`. It gives the container its own mount and PID namespace,
joins the network, IPC and UTS namespaces of the pod, limits memory through a cgroup, drops the capabilities that
a default container does not have, and then starts the command as PID 1. It survives a restart of the node agent,
and it reports through `state.json` (pid, started, finished, exit_code).

Not here: images (the container sees the host system files read-only), separate users, seccomp, CPU limits.
"""
from __future__ import annotations

import ctypes
import json
import os
import signal
import sys
import time
import warnings  # noqa: F401 - os.execvpe needs it, and after pivot_root the Python library is out of reach

libc = ctypes.CDLL(None, use_errno=True)
libc.mount.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_char_p]

MS_RDONLY, MS_NOSUID, MS_NODEV, MS_NOEXEC = 1, 2, 4, 8
MS_REMOUNT, MS_BIND, MS_REC, MS_PRIVATE = 32, 4096, 16384, 1 << 18
MNT_DETACH = 2
PR_CAPBSET_DROP, PR_SET_PDEATHSIG = 24, 1
SYS_PIVOT_ROOT = 155  # x86_64

# The default set of containerd: chown, dac_override, fowner, fsetid, kill, setgid, setuid, setpcap,
# net_bind_service, net_raw, sys_chroot, mknod, audit_write, setfcap.
DEFAULT_CAPS = {0, 1, 3, 4, 5, 6, 7, 8, 10, 13, 18, 27, 29, 31}
DEVICES = ("null", "zero", "full", "random", "urandom")


def _check(rc: int, what: str) -> None:
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"{what}: {os.strerror(err)}")


def mount(src: str | None, dst: str, fstype: str | None = None, flags: int = 0, data: str | None = None) -> None:
    enc = [None if s is None else s.encode() for s in (src, dst, fstype)]
    _check(libc.mount(enc[0], enc[1], enc[2], flags, None if data is None else data.encode()), f"mount {src} {dst}")


def bind(src: str, dst: str, read_only: bool) -> None:
    """Bind-mount a file or a folder. A read-only remount must repeat the flags that the host mount has."""
    if os.path.isdir(src):
        os.makedirs(dst, exist_ok=True)
    else:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.lexists(dst):
            open(dst, "w").close()
    mount(src, dst, None, MS_BIND | (0 if read_only else MS_REC))
    if read_only:
        keep = os.statvfs(dst).f_flag & (MS_NOSUID | MS_NODEV | MS_NOEXEC)
        mount(None, dst, None, MS_REMOUNT | MS_BIND | MS_RDONLY | keep)


def build_root(spec: dict) -> None:
    """Make the file system of the container on a fresh tmpfs and make it the root directory."""
    root = spec["root"]
    os.makedirs(root, exist_ok=True)
    mount(None, "/", None, MS_REC | MS_PRIVATE)
    mount("tmpfs", root, "tmpfs", MS_NOSUID | MS_NODEV, "mode=755,size=256m")
    for name in ("usr", "etc"):
        if name == "usr":
            bind("/usr", f"{root}/usr", True)
    for name in ("bin", "sbin", "lib", "lib64"):
        os.symlink(f"usr/{name}", f"{root}/{name}")
    os.makedirs(f"{root}/etc")
    for name in ("passwd", "group", "nsswitch.conf", "ld.so.cache", "ld.so.conf", "localtime", "ssl", "pki",
                 "alternatives", "crypto-policies", "services", "protocols"):
        if os.path.exists(f"/etc/{name}"):
            bind(os.path.realpath(f"/etc/{name}"), f"{root}/etc/{name}", True)
    for name in ("tmp", "run", "var/log", "root", "proc", "dev", "opt"):
        os.makedirs(f"{root}/{name}", exist_ok=True)
    os.chmod(f"{root}/tmp", 0o1777)
    mount("proc", f"{root}/proc", "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC)
    mount("tmpfs", f"{root}/dev", "tmpfs", MS_NOSUID, "mode=755,size=64k")
    for name in DEVICES:
        bind(f"/dev/{name}", f"{root}/dev/{name}", False)
    os.makedirs(f"{root}/dev/pts")
    mount("devpts", f"{root}/dev/pts", "devpts", MS_NOSUID | MS_NOEXEC, "newinstance,ptmxmode=0666")
    os.symlink("pts/ptmx", f"{root}/dev/ptmx")
    for i, name in enumerate(("stdin", "stdout", "stderr")):
        os.symlink(f"/proc/self/fd/{i}", f"{root}/dev/{name}")
    os.symlink("/proc/self/fd", f"{root}/dev/fd")
    for m in spec["mounts"]:
        bind(m["src"], root + m["dst"], m.get("ro", False))
    os.makedirs(f"{root}/.old")
    _check(libc.syscall(SYS_PIVOT_ROOT, root.encode(), f"{root}/.old".encode()), "pivot_root")
    os.chdir("/")
    _check(libc.umount2(b"/.old", MNT_DETACH), "umount")
    os.rmdir("/.old")


def drop_caps() -> None:
    for cap in range(64):
        if cap not in DEFAULT_CAPS:
            libc.prctl(PR_CAPBSET_DROP, cap, 0, 0, 0)


def join(pid: int, kinds: tuple[str, ...]) -> None:
    fds = [os.open(f"/proc/{pid}/ns/{k}", os.O_RDONLY) for k in kinds]
    for fd in fds:
        os.setns(fd)
        os.close(fd)


def exec_command(spec: dict) -> None:
    os.chdir(spec.get("cwd") or "/")
    os.execvpe(spec["argv"][0], spec["argv"], spec["env"])


def write_state(path: str, **kw) -> None:
    old = {}
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({**old, **kw}, f)
    os.rename(tmp, path)


def enter_cgroup(path: str | None) -> None:
    if path:
        with open(f"{path}/cgroup.procs", "w") as f:
            f.write("0")


def read_oom_kills(path: str | None) -> int:
    try:
        with open(f"{path}/memory.events") as f:
            return int(dict(line.split() for line in f)["oom_kill"])
    except (OSError, KeyError, ValueError):
        return 0


def run(spec_path: str) -> None:
    with open(spec_path) as f:
        spec = json.load(f)
    if os.fork():
        os._exit(0)          # the agent goes on; the shim now belongs to PID 1 of the lab
    os.setsid()
    log = os.open(spec["log"], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    null = os.open("/dev/null", os.O_RDONLY)
    os.dup2(null, 0), os.dup2(log, 1), os.dup2(log, 2)
    state = spec["state"]
    master = slave = None
    if spec.get("tty"):
        master, slave = os.openpty()
    ready_r, ready_w = os.pipe()     # closes on exec: the state file says "running" only after the command started
    if spec.get("sandbox_pid"):
        join(spec["sandbox_pid"], ("net", "ipc", "uts"))
    os.unshare(os.CLONE_NEWPID)
    pid = os.fork()
    if pid == 0:
        try:
            os.close(ready_r)
            libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
            enter_cgroup(spec.get("cgroup"))     # only the container: the shim must survive an OOM kill
            os.unshare(os.CLONE_NEWNS)
            os.setsid()
            build_root(spec)
            if slave is not None:
                for fd in (0, 1, 2):
                    os.dup2(slave, fd)
            if not spec.get("privileged"):
                drop_caps()
            exec_command(spec)
        except BaseException as e:  # noqa: BLE001 - the parent must learn the reason
            os.write(ready_w, f"{type(e).__name__}: {e}".encode())
            os._exit(128)
    os.close(ready_w)
    if slave is not None:
        os.close(slave)
    error = os.read(ready_r, 4096).decode()
    write_state(state, pid=pid, shim=os.getpid(), started=time.time(), error=error or None)
    if master is not None:
        while True:          # copy the terminal of the container into the log
            try:
                data = os.read(master, 65536)
            except OSError:
                break
            if not data:
                break
            os.write(log, data.replace(b"\r\n", b"\n"))
    _, status = os.waitpid(pid, 0)
    code = os.waitstatus_to_exitcode(status)
    write_state(state, finished=time.time(), exit_code=code if code >= 0 else 128 - code,
                oom_kills=read_oom_kills(spec.get("cgroup")))


def exec_in(state_path: str, argv: list[str]) -> None:
    """Run a command inside a container that runs (exec probes, preStop hooks, `lab.sh exec`)."""
    folder = os.path.dirname(state_path)
    with open(state_path) as f:
        pid = json.load(f)["pid"]
    with open(f"{folder}/spec.json") as f:
        spec = json.load(f)
    try:
        enter_cgroup(spec.get("cgroup"))
    except PermissionError:
        # `lab.sh exec` from a second terminal starts outside the cgroup tree of the lab, and the kernel refuses
        # the move. The command then shares the namespaces of the container, but not its memory limit.
        pass
    join(pid, ("net", "ipc", "uts", "pid", "mnt"))
    child = os.fork()
    if child == 0:
        os.chdir("/")
        if not spec.get("privileged"):
            drop_caps()
        exec_command({**spec, "argv": argv})
    _, status = os.waitpid(child, 0)
    code = os.waitstatus_to_exitcode(status)
    os._exit(code if code >= 0 else 128 - code)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    elif sys.argv[1] == "exec":
        exec_in(sys.argv[2], sys.argv[4:])
    else:
        sys.exit(__doc__)
