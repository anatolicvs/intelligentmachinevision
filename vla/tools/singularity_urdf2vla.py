#!/usr/bin/env python3
"""Zero-Docker Singularity dispatcher for upstream ``third_party/urdf2vla`` on a Slurm cluster.

Upstream ``urdf2vla`` (``src/urdf2vla/runtime/dispatch.py``) dispatches heavy skills via
``docker exec`` into ``urdf2vla-sim`` and ``urdf2vla-gr00t``. On EL9 HPC clusters with
Singularity (and no Docker daemon), this lightweight wrapper runs the **exact same
unmodified upstream submodule** by routing:
  - **host skills** (`init`, `inspect_robot`, `configure_robot`, `configure_task`,
    `configure_camera`, `configure_vla_interface`, `status`, `answer`, `show`, `diagnose`)
    directly in Python (`third_party/mujoco_playground/.venv/bin/python`) with
    ``URDF2VLA_RUNTIME=vla/singularity/runtime_singularity.yaml`` (`mode: local`);
  - **sim skills** (`import_robot`, `launch_sim`, `setup_teleoperation`,
    `collect_dataset`, `mimic_source`, `mimic_generate`) through
    ``vla/singularity/run_sim.sh`` (`urdf2vla_arena.sif`, RTX GPU);
  - **gr00t skills** (`convert_dataset`, `train_vla`) through
    ``vla/singularity/run_gr00t.sh`` (`urdf2vla_gr00t.sif`, >=44 GB GPU for training);
  - **evaluate_vla** by launching ``urdf2vla.gr00t.server`` inside ``urdf2vla_gr00t.sif``
    in the background and running ``urdf2vla.sim.entry evaluate_vla`` inside
    ``urdf2vla_arena.sif`` over ``127.0.0.1:<free_port>`` (both sharing the Slurm node's
    network namespace automatically under Singularity!).

Examples:
    python vla/tools/singularity_urdf2vla.py --dry-run import_robot --project projects/franka
    python vla/tools/singularity_urdf2vla.py inspect_robot --project projects/franka
    python vla/tools/singularity_urdf2vla.py collect_dataset --project projects/franka --device scripted --num-demos 50
    python vla/tools/singularity_urdf2vla.py convert_dataset --project projects/franka --dataset demos
    python vla/tools/singularity_urdf2vla.py evaluate_vla --project projects/franka --replay --dataset demos --episodes 4
"""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

VLA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = VLA_DIR.parent
UPSTREAM_ROOT = REPO_ROOT / "third_party" / "urdf2vla"
UPSTREAM_SRC = UPSTREAM_ROOT / "src"
RUNTIME_YAML = VLA_DIR / "singularity" / "runtime_singularity.yaml"
RUN_SIM = VLA_DIR / "singularity" / "run_sim.sh"
RUN_GROOT = VLA_DIR / "singularity" / "run_gr00t.sh"

SIM_SKILLS = {
    "import_robot",
    "launch_sim",
    "setup_teleoperation",
    "collect_dataset",
    "mimic_source",
    "mimic_generate",
}
GROOT_SKILLS = {"convert_dataset", "train_vla"}


def _extract_flag(argv: list[str], flag: str, default: str | None = None) -> str | None:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return default


def _build_env() -> dict[str, str]:
    env = dict(os.environ)
    env["URDF2VLA_RUNTIME"] = str(RUNTIME_YAML)
    env["PYTHONPATH"] = f"{UPSTREAM_SRC}:{env.get('PYTHONPATH', '')}".rstrip(":")
    return env


def _run_or_print(cmd: list[str], env: dict[str, str], dry_run: bool, cwd: Path | None = None) -> int:
    print("[singularity_urdf2vla] $", " ".join(shlex.quote(c) for c in cmd), flush=True)
    if dry_run:
        return 0
    return subprocess.call(cmd, env=env, cwd=str(cwd) if cwd else None)


def _run_evaluate_cohosted(extra: list[str], env: dict[str, str], dry_run: bool) -> int:
    """Co-host GR00T ZMQ server (`urdf2vla_gr00t.sif`) and Arena eval (`urdf2vla_arena.sif`) on one node."""
    sys.path.insert(0, str(UPSTREAM_SRC))
    from urdf2vla.ports import free_port

    proj_raw = _extract_flag(extra, "--project")
    if not proj_raw:
        print("[singularity_urdf2vla] evaluate_vla requires --project <dir>", file=sys.stderr)
        return 2
    proj = Path(proj_raw).resolve()
    dataset = _extract_flag(extra, "--dataset", "demos") or "demos"
    model = _extract_flag(extra, "--model")
    is_replay = "--replay" in extra
    is_droid = "--droid" in extra
    req_port = int(_extract_flag(extra, "--port", "5555") or "5555")
    port = req_port if dry_run else free_port(req_port)
    exec_h = _extract_flag(extra, "--execution-horizon", "16") or "16"

    # Build GR00T server arguments matching third_party/urdf2vla/src/urdf2vla/skills/evaluate.py
    srv_args = ["-m", "urdf2vla.gr00t.server"]
    if is_droid:
        srv_args += ["--model-path", model or "nvidia/GR00T-N1.7-DROID", "--embodiment-tag", "OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT"]
    else:
        ds_dir = proj / "datasets" / f"{dataset}_gr00t"
        mods = sorted(ds_dir.glob("urdf2vla_modality_*.py")) if ds_dir.exists() else []
        mod_path = str(mods[0]) if mods else str(ds_dir / "urdf2vla_modality_robot.py")
        srv_args += ["--urdf2vla-modality", mod_path, "--embodiment-tag", "new_embodiment"]
        if is_replay:
            srv_args += ["--dataset-path", str(ds_dir), "--modality-config-path", mod_path, "--execution-horizon", exec_h]
        else:
            if not model:
                print("[singularity_urdf2vla] evaluate_vla requires --model <ckpt> or --replay", file=sys.stderr)
                return 2
            mpath = Path(model)
            mpath = mpath if mpath.is_absolute() else (proj / mpath)
            srv_args += ["--model-path", str(mpath.resolve())]
    srv_args += ["--host", "127.0.0.1", "--port", str(port)]

    srv_cmd = [str(RUN_GROOT), *srv_args]
    sim_args = [a for a in extra]
    if "--port" not in sim_args:
        sim_args += ["--port", str(port)]
    sim_cmd = [str(RUN_SIM), "-m", "urdf2vla.sim.entry", "evaluate_vla", *sim_args]

    if dry_run:
        print("[singularity_urdf2vla] (background GR00T ZMQ server):")
        _run_or_print(srv_cmd, env, dry_run=True)
        print("[singularity_urdf2vla] (foreground Isaac Lab Arena client):")
        _run_or_print(sim_cmd, env, dry_run=True)
        return 0

    log_dir = proj / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    srv_log = log_dir / f"singularity_gr00t_server_{int(time.time())}.log"
    print(f"[singularity_urdf2vla] starting GR00T ZMQ server on 127.0.0.1:{port} (log: {srv_log})", flush=True)
    with open(srv_log, "w", encoding="utf-8") as lf:
        srv_proc = subprocess.Popen(srv_cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    try:
        ready = False
        for _ in range(300):
            if srv_proc.poll() is not None:
                break
            if srv_log.exists() and "Server ready" in srv_log.read_text(errors="replace"):
                ready = True
                break
            time.sleep(1.0)
        if not ready:
            print(f"[singularity_urdf2vla] GR00T server failed to become ready. See {srv_log}", file=sys.stderr)
            return 1
        return _run_or_print(sim_cmd, env, dry_run=False)
    finally:
        srv_proc.send_signal(signal.SIGTERM)
        try:
            srv_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv_proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run upstream urdf2vla skills on a Slurm cluster using Singularity instead of Docker.",
        add_help=True,
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the Singularity/Python command without executing")
    parser.add_argument("command", help="urdf2vla subcommand or skill (e.g. inspect_robot, import_robot, convert_dataset, evaluate_vla)")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments forwarded to urdf2vla")
    ns = parser.parse_args()

    cmd_name = ns.command
    rest = ns.args
    env = _build_env()

    if cmd_name in SIM_SKILLS:
        cmd = [str(RUN_SIM), "-m", "urdf2vla.sim.entry", cmd_name, *rest]
        return _run_or_print(cmd, env, ns.dry_run)

    if cmd_name in GROOT_SKILLS:
        cmd = [str(RUN_GROOT), "-m", "urdf2vla.gr00t.entry", cmd_name, *rest]
        return _run_or_print(cmd, env, ns.dry_run)

    if cmd_name == "evaluate_vla":
        return _run_evaluate_cohosted(rest, env, ns.dry_run)

    # Host skill / CLI command (`init`, `inspect_robot`, `configure_*`, `status`, `answer`, `view`, etc.)
    cmd = [sys.executable, "-m", "urdf2vla.cli", cmd_name, *rest]
    return _run_or_print(cmd, env, ns.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
