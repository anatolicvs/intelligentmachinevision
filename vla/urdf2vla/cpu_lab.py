"""Level 1 of the urdf2vla lesson: run the four host steps of upstream urdf2vla on several robots, on a CPU.

The four steps are inspect_robot, configure_robot, configure_task and configure_camera. Each step is one CLI call
that prints one JSON result (status ok | needs_input | error) and exits with 0, 2 or 1. This script runs them,
keeps the JSON, and writes one summary file. It changes no upstream file.

    export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
    PY=$IMV_DATA/urdf2vla/venv/bin/python                     # made by vla/urdf2vla/install_cpu.sh
    $PY -m vla.urdf2vla.cpu_lab                                # all robots → vla/urdf2vla/results/cpu_lab.json
    $PY -m vla.urdf2vla.cpu_lab --robots so101_raw             # one robot
    $PY -m vla.urdf2vla.cpu_lab --robots franka --cameras wrist,front --objects cube --tag franka_front

Knobs (each one changes project.yaml or answers.yaml before the steps run):
    --set robot.KEY=YAML      a field of project.yaml (for example robot.effort_limits='{".*": 20}')
    --answer KEY=VALUE        an answer, as `urdf2vla answer` saves it (for example grippers.0.open_position=upper)
    --cameras wrist,left,...  camera presets (wrist, left, right, front, side)
    --objects apple,cube      the objects of the pick-and-place task; --container klt_bin | plastic_tray | disc
    --finger-rule-v2          the proposed finger rule of urdf_lab.py (SO-101 then needs one answer less)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from vla.urdf2vla.pins import HERE, UPSTREAM_COMMIT, scrub, upstream_paths

HOST_STEPS = ["inspect_robot", "configure_robot", "configure_task", "configure_camera"]
EXIT = {0: "ok", 1: "error", 2: "needs_input"}

# The robots of the lesson. "example" = an upstream examples/*/project.yaml; "urdf" = a URDF with our fields.
ROBOTS: dict[str, dict] = {
    "franka": {"example": "franka"},
    "dual_franka": {"example": "dual_franka"},
    "crx3ia": {"example": "crx3ia"},
    "openarm": {"example": "openarm"},
    # SO-101 as it comes: no fields. urdf2vla takes wrist_roll for a finger joint (its child link is "gripper_link").
    "so101_raw": {"urdf": "so101", "robot": {}},
    # SO-101 with the two fields that the URDF cannot give: which joint is the finger, and where it opens.
    "so101": {"urdf": "so101", "robot": {"gripper_joints": ["gripper"], "gripper_open_position": "upper"}},
}


def data_dir() -> Path:
    d = os.environ.get("URDF2VLA_DATA") or (Path(os.environ["IMV_DATA"]) / "urdf2vla" if "IMV_DATA" in os.environ else None)
    if d is None:
        sys.exit("set IMV_DATA or URDF2VLA_DATA")
    return Path(d)


FINGER_RULE_V2 = False  # --finger-rule-v2: run the CLI through vla.urdf2vla.finger_rule


def cli(paths: dict, *args: str) -> tuple[int, dict]:
    """One urdf2vla CLI call. Returns the exit code and the JSON result."""
    env = {**os.environ, "URDF2VLA_RUNTIME": str(HERE / "runtime" / "cpu.yaml")}
    if FINGER_RULE_V2:
        cmd = [str(paths["venv_python"]), "-m", "vla.urdf2vla.finger_rule"]
        env["PYTHONPATH"] = str(HERE.parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
    else:
        cmd = [str(paths["venv_python"].parent / "urdf2vla")]
    p = subprocess.run([*cmd, *args], capture_output=True, text=True, env=env, cwd=paths["worktree"])
    try:
        out = json.loads(p.stdout)
    except json.JSONDecodeError:
        out = {"status": "error", "errors": [p.stdout[-500:], p.stderr[-500:]]}
    return p.returncode, out


def parse_kv(items: list[str]) -> dict[str, object]:
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        out[k] = yaml.safe_load(v)
    return out


def make_project(name: str, spec: dict, paths: dict, root: Path, sets: dict, cameras: list[str] | None,
                 objects: list[str] | None, container: str | None) -> Path:
    proj = root / name
    if proj.exists():
        shutil.rmtree(proj)
    if "example" in spec:
        src = paths["worktree"] / "examples" / spec["example"] / "project.yaml"
        code, r = cli(paths, "init", str(proj), "--from", str(src))
    else:
        code, r = cli(paths, "init", str(proj), "--urdf", str(paths[spec["urdf"]]), "--name", name.split("@")[0])
    if code != 0:
        raise RuntimeError(f"init {name}: {r.get('errors')}")
    pf = proj / "project.yaml"
    cfg = yaml.safe_load(pf.read_text()) or {}
    cfg.setdefault("robot", {}).update(spec.get("robot", {}))
    for key, value in sets.items():
        section, _, field = key.partition(".")
        cfg.setdefault(section, {})[field] = value
    if cameras:
        cfg["cameras"] = [{"preset": c} for c in cameras]
    if objects or container:
        cfg.setdefault("task", {})
        if objects:
            cfg["task"]["objects"] = objects
        if container:
            cfg["task"]["container"] = container
    pf.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return proj


def summarize(proj: Path) -> dict:
    """The facts a reader checks first: arm joints, hand link, finger joints, TCP, table, cameras."""
    gen = proj / "generated"
    out: dict = {}
    rc = gen / "robot_config.yaml"
    if rc.exists():
        r = yaml.safe_load(rc.read_text())
        out["arms"] = [{"joints": a.get("joints"), "ee_link": a.get("ee_link"), "tcp_offset": a.get("tcp_offset", {}).get("pos"),
                        "approach_axis": a.get("approach_axis")} for a in r.get("arms", [])]
        out["grippers"] = [{"joints": g.get("joints"), "open": g.get("open"), "close": g.get("close"),
                            "source": g.get("source")} for g in r.get("grippers", [])]
        out["provenance"] = r.get("provenance")
    tk = gen / "task.yaml"
    if tk.exists():
        t = yaml.safe_load(tk.read_text())
        out["table"] = t.get("table")
        out["objects"] = [o.get("name") if isinstance(o, dict) else o for o in t.get("objects", [])]
    cm = gen / "cameras.yaml"
    if cm.exists():
        c = yaml.safe_load(cm.read_text())
        out["cameras"] = [{"name": x.get("name"), "mount": x.get("mount"), "parent": x.get("parent_link"),
                           "source": x.get("source")} for x in c.get("cameras", [])]
    return out


def run_robot(name: str, spec: dict, paths: dict, root: Path, args) -> dict:
    t0 = time.time()
    proj = make_project(name, spec, paths, root, parse_kv(args.set), args.cameras, args.objects, args.container)
    for k, v in parse_kv(args.answer).items():
        cli(paths, "answer", "--project", str(proj), f"{k}={v}")
    steps = []
    for skill in HOST_STEPS:
        code, r = cli(paths, skill, "--project", str(proj))
        steps.append({
            "skill": skill, "exit": code, "status": r.get("status"),
            "questions": [{"key": q["key"], "candidates": q.get("candidates"), "reason": q.get("reason")} for q in r.get("questions", [])],
            "inferred": r.get("inferred", []), "warnings": r.get("warnings", []), "errors": r.get("errors", []),
        })
        # inspect_robot may pass with questions (upstream: passable_on_needs_input); any other step must be ok
        if code == 1 or (code == 2 and skill != "inspect_robot"):
            break
    return {"robot": name, "project": proj.name, "seconds": round(time.time() - t0, 1), "steps": steps,
            "all_ok": all(s["status"] == "ok" for s in steps) and len(steps) == len(HOST_STEPS), "config": summarize(proj)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--robots", default=",".join(ROBOTS),
                   help="comma list; ROBOT@COPY makes one more project of ROBOT, for example franka@c1")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=YAML")
    p.add_argument("--answer", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--cameras", type=lambda s: s.split(","), default=None)
    p.add_argument("--objects", type=lambda s: s.split(","), default=None)
    p.add_argument("--container", default=None)
    p.add_argument("--finger-rule-v2", action="store_true", help="use the proposed finger rule (urdf_lab.is_wrist_not_finger)")
    p.add_argument("--tag", default="cpu_lab", help="name of the results file and of the projects folder")
    p.add_argument("--out", type=Path, default=None, help="results file (default results/<tag>.json)")
    args = p.parse_args(argv)
    global FINGER_RULE_V2
    FINGER_RULE_V2 = args.finger_rule_v2
    data = data_dir()
    paths = upstream_paths(data)
    root = data / "projects" / args.tag
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.robots.split(","):
        row = run_robot(name, ROBOTS[name.split("@")[0]], paths, root, args)
        rows.append(row)
        last = row["steps"][-1]
        print(f"[cpu_lab] {name:12s} {'ALL OK' if row['all_ok'] else last['skill'] + ': ' + str(last['status'])} "
              f"({row['seconds']} s)")
        for q in (q for s in row["steps"] for q in s["questions"]):
            print(f"[cpu_lab]   question {q['key']}: {q['candidates']}")
    out = {"kind": "urdf2vla_cpu_lab", "upstream_commit": UPSTREAM_COMMIT, "argv": argv if argv is not None else sys.argv[1:],
           "robots": rows}
    dst = args.out or HERE / "results" / f"{args.tag}.json"
    dst.write_text(scrub(json.dumps(out, indent=1, ensure_ascii=False)) + "\n")
    print(f"[cpu_lab] wrote {scrub(str(dst))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
