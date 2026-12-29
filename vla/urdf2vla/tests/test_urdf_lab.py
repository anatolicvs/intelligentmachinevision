"""Tests of the urdf2vla lesson (level 1, CPU). Run them in the upstream venv that install_cpu.sh makes:

    export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
    $IMV_DATA/urdf2vla/venv/bin/python -m pytest vla/urdf2vla/tests -q

They compare our NumPy code with upstream urdf2vla (forward kinematics, the reach IK, the finger rule), check the
JSON contract of the CLI, and run the physical checks of urdf_lab on the robots of the lesson.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("urdf2vla", reason="run in the upstream venv (vla/urdf2vla/install_cpu.sh)")

from urdf2vla.schema.robot import RobotConfig  # noqa: E402
from urdf2vla.urdf import analysis as A  # noqa: E402
from urdf2vla.urdf.parser import parse_urdf  # noqa: E402
from urdf2vla.urdf.reach import ReachChecker  # noqa: E402

from vla.urdf2vla import cpu_lab, finger_rule  # noqa: E402
from vla.urdf2vla import urdf_lab as L  # noqa: E402
from vla.urdf2vla.pins import SO101_URDF, upstream_paths  # noqa: E402

DATA = Path(os.environ.get("URDF2VLA_DATA") or Path(os.environ.get("IMV_DATA", "/nonexistent")) / "urdf2vla")
PATHS = upstream_paths(DATA)
ROBOTS = ["franka", "dual_franka", "crx3ia", "openarm", "so101"]


def need(name: str) -> Path:
    p = PATHS[name]
    if not p.exists():
        pytest.skip(f"{p} is missing: run vla/urdf2vla/install_cpu.sh")
    return p


def quat_xyzw_matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def random_q(robot: L.Robot, rng: random.Random) -> dict[str, float]:
    """Random values inside the limits. Mimic followers get multiplier * leader + offset, written out, because
    upstream relative_transform leaves a joint that q does not name at 0 (it does not apply <mimic>)."""
    q = {}
    for j in robot.joints.values():
        if j.movable and not j.mimic:
            lo = j.lower if j.lower is not None else -math.pi
            hi = j.upper if j.upper is not None else math.pi
            q[j.name] = rng.uniform(lo, hi)
    for j in robot.joints.values():
        if j.mimic:
            leader, mult, off = j.mimic
            q[j.name] = mult * q.get(leader, 0.0) + off
    return q


# ------------------------------------------------------------------------------------------------ kinematics


@pytest.mark.parametrize("name", ROBOTS)
def test_fk_matches_upstream(name):
    """Our 4x4 forward kinematics = upstream analysis.relative_transform (quaternions) for every link, 5 poses."""
    path = need(name)
    ours, theirs = L.load(path), parse_urdf(path)
    root = ours.root()
    assert root == A.root_link(theirs)
    rng = random.Random(0)
    worst = 0.0
    for _ in range(5):
        q = random_q(ours, rng)
        for link in ours.links:
            t = L.fk(ours, root, link, q)
            u = A.relative_transform(theirs, root, link, q)
            worst = max(worst, float(np.abs(t[:3, 3] - np.array(u.pos)).max()),
                        float(np.abs(t[:3, :3] - quat_xyzw_matrix(u.rot)).max()))
    assert worst < 1e-9, worst


def test_fk_between_branches():
    """A path that goes up to the common ancestor and down again: left hand seen from the right hand."""
    path = need("dual_franka")
    ours, theirs = L.load(path), parse_urdf(path)
    q = random_q(ours, random.Random(1))
    t = L.fk(ours, "right_panda_hand", "left_panda_hand", q)
    u = A.relative_transform(theirs, "right_panda_hand", "left_panda_hand", q)
    assert np.allclose(t[:3, 3], u.pos, atol=1e-9)
    assert np.allclose(t[:3, :3], quat_xyzw_matrix(u.rot), atol=1e-9)


def test_jacobian_matches_finite_differences():
    path = need("franka")
    r = L.load(path)
    joints = [f"panda_joint{i}" for i in range(1, 8)]
    q = random_q(r, random.Random(2))
    point, direction = np.array([0, 0, 0.1003]), np.array([0, 0, 1.0])
    p, d, jac = L.jacobian(r, "panda_link0", "panda_hand", joints, q, point, direction)
    eps = 1e-6
    for i, n in enumerate(joints):
        q2 = dict(q, **{n: q[n] + eps})
        p2, d2, _ = L.jacobian(r, "panda_link0", "panda_hand", joints, q2, point, direction)
        assert np.allclose((p2 - p) / eps, jac[:3, i], atol=1e-5)
        assert np.allclose((d2 - d) / eps, jac[3:, i], atol=1e-5)


def _franka_config() -> RobotConfig:
    proj = DATA / "projects" / "cpu_lab" / "franka" / "generated" / "robot_config.yaml"
    if not proj.exists():
        pytest.skip("run python -m vla.urdf2vla.cpu_lab first")
    return RobotConfig.model_validate(yaml.safe_load(proj.read_text()))


def test_dls_ik_agrees_with_upstream_reach_checker():
    """Points above the Franka table, hand straight down: upstream ReachChecker and our dls_ik give the same answer,
    and every solution of ours is confirmed by forward kinematics."""
    cfg = _franka_config()
    arm = cfg.arms[0]
    path = Path(cfg.asset.host_path)
    ours = L.load(path)
    checker = ReachChecker(parse_urdf(path), cfg, arm)
    point, direction = np.array(arm.tcp_offset.pos), np.array(arm.approach_axis, dtype=float)
    seeds = [dict(cfg.default_pose or {}), {n: 0.0 for n in arm.joints}]
    agree = 0
    targets = [(x, y, z) for x in (0.35, 0.5, 0.65) for y in (-0.2, 0.0, 0.2) for z in (0.05, 0.25)] + [(1.2, 0.0, 0.1)]
    for tgt in targets:
        sol = None
        for s in seeds:
            sol, _ = L.dls_ik(ours, cfg.root_link, arm.ik_body, list(arm.joints), s, np.array(tgt), point, direction)
            if sol:
                break
        up = checker.reachable(tgt)
        agree += bool(sol) == up
        if sol:
            t = L.fk(ours, cfg.root_link, arm.ik_body, sol)
            assert np.linalg.norm((t @ np.append(point, 1))[:3] - tgt) < 0.003
            assert (t[:3, :3] @ direction) @ np.array([0, 0, -1.0]) > math.cos(math.radians(3))
    assert agree == len(targets)
    assert not checker.reachable((1.2, 0.0, 0.1))  # 1.2 m is beyond the Franka (about 0.85 m reach)


# ------------------------------------------------------------------------------------------------ inertia


def test_inertia_checks_catch_bad_bodies():
    good = L.Link("box", mass=1.0, inertia=np.diag([0.1, 0.1, 0.1]))
    flat = L.Link("bad", mass=1.0, inertia=np.diag([0.1, 0.1, 0.3]))  # 0.1 + 0.1 < 0.3: no real body
    neg = L.Link("neg", mass=1.0, inertia=np.diag([0.1, -0.1, 0.1]))
    assert L.inertia_issues(good) == []
    assert "triangle" in L.inertia_issues(flat)[0]
    assert "positive definite" in L.inertia_issues(neg)[0]
    assert "massless" in L.inertia_issues(L.Link("frame"))[0]


# SO-101: gripper_frame_link is a TCP frame written as a body of mass 1e-9 kg with a zero inertia tensor.
EXPECTED_BAD_INERTIA = {"so101": {"gripper_frame_link"}}


@pytest.mark.parametrize("name", ROBOTS)
def test_inertia_of_lesson_robots(name):
    """Links with <inertial> pass the checks, except the known cases; links without <inertial> are frames."""
    r = L.load(need(name))
    bad = {n for n, ln in r.links.items() if ln.mass is not None and L.inertia_issues(ln)}
    assert bad == EXPECTED_BAD_INERTIA.get(name, set())


# ------------------------------------------------------------------------------------------------ the SO-101 case


def _upstream_grippers_arms(path: Path):
    m = parse_urdf(path)
    art, _ = A.articulation_root(m, A.root_link(m))
    g = A.find_grippers(m, art)
    arms, _ = A.find_arms(m, art, g)
    return [x.joints for x in g], [(a.joints, a.tip_link) for a in arms]


def test_so101_upstream_takes_wrist_roll_for_a_finger(monkeypatch):
    monkeypatch.setattr(A, "_is_gripper_joint", finger_rule._UPSTREAM)
    grippers, arms = _upstream_grippers_arms(SO101_URDF)
    assert grippers == [["gripper", "wrist_roll"]]
    assert arms == [(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"], "wrist_link")]


def test_so101_finger_rule_v2(monkeypatch):
    monkeypatch.setattr(A, "_is_gripper_joint", finger_rule.is_gripper_joint_v2)
    grippers, arms = _upstream_grippers_arms(SO101_URDF)
    assert grippers == [["gripper"]]
    assert arms == [(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"], "gripper_link")]


@pytest.mark.parametrize("name", ["franka", "dual_franka", "crx3ia", "openarm"])
def test_finger_rule_v2_changes_nothing_else(name, monkeypatch):
    path = need(name)
    monkeypatch.setattr(A, "_is_gripper_joint", finger_rule._UPSTREAM)
    before = _upstream_grippers_arms(path)
    monkeypatch.setattr(A, "_is_gripper_joint", finger_rule.is_gripper_joint_v2)
    assert _upstream_grippers_arms(path) == before


# ------------------------------------------------------------------------------------------------ CLI contract


def test_cli_contract_exit_codes_and_json(tmp_path, monkeypatch):
    """Each step prints one JSON with status ok | needs_input | error and exits 0 | 2 | 1 (upstream docs/reference.md)."""
    need("franka")
    monkeypatch.setenv("URDF2VLA_DATA", str(DATA))
    monkeypatch.setattr(cpu_lab, "HERE", cpu_lab.HERE)  # results go to vla/urdf2vla/results/<tag>.json
    cpu_lab.main(["--robots", "franka,so101_raw", "--tag", "pytest_contract"])
    out = json.loads((cpu_lab.HERE / "results" / "pytest_contract.json").read_text())
    (cpu_lab.HERE / "results" / "pytest_contract.json").unlink()
    franka, so101 = out["robots"]
    assert franka["all_ok"] and [s["exit"] for s in franka["steps"]] == [0, 0, 0, 0]
    assert so101["steps"][0]["status"] == "needs_input" and so101["steps"][0]["exit"] == 2
    keys = {q["key"] for s in so101["steps"] for q in s["questions"]}
    assert keys == {"grippers.0.open_position"}
    for s in franka["steps"] + so101["steps"]:
        assert cpu_lab.EXIT[s["exit"]] == s["status"]
