"""Scenes and start states of the engine benchmark (ours, Apache-2.0).

Each scene is an exported scene.xml of the testbed. All engines get the same MuJoCo model: the output of the converter
of NablaEngine, which names each contact pair and leaves the physics as it is. All engines get the same states.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CONTROL_DT = 0.02  # one control step, as in the robot policies of the testbed
SCENES = {
    "kitchen": "kitchen_vggt/export/export.mujoco_urdf/simulation_mujoco/scene.xml",
    "tabletop": "tabletop_truth/export/export.mujoco_urdf/simulation_mujoco/scene.xml",
    "g1_counter": "mipnerf360/counter/robot/robot.g1/scene_robot.xml",
    "openarm": "openarm_truth/robot/robot.openarm/scene_openarm.xml",
    "tidybot": "tabletop_truth/robot/robot.tidybot/scene_robot.xml",
}


def absolute_xml(path: Path) -> str:
    """The MJCF text with absolute file names, so that it loads from any folder."""
    path = Path(path).resolve()
    root = ET.parse(path).getroot()
    comp = root.find("compiler")
    comp = comp if comp is not None else ET.SubElement(root, "compiler")
    mesh_dir = comp.get("meshdir") or comp.get("assetdir") or ""
    tex_dir = comp.get("texturedir") or comp.get("assetdir") or ""
    for e in root.iter():
        if e.get("file"):
            e.set("file", str((path.parent / (tex_dir if e.tag == "texture" else mesh_dir) / e.get("file")).resolve()))
    return ET.tostring(root, encoding="unicode")


def convert(path: Path, cone: str = "source") -> dict:
    """{"ok", "model" or "reason"}: the model for the engines, or the feature that NablaEngine does not have."""
    from nablaengine.envs import convert as nc
    from nablaengine.model import capability
    try:
        model = nc.to_engine(absolute_xml(path), cone=cone).model
    except (AssertionError, ValueError) as e:
        return {"ok": False, "reason": f"the converter stops: {str(e)[:160]}"}
    report = capability.check_forest(model)
    if not report.ok():
        return {"ok": False, "reason": report.table()[:400]}
    return {"ok": True, "model": model}


@dataclass
class States:
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray


def hold_ctrl(m, qpos: np.ndarray) -> np.ndarray:
    """Position targets equal to the joint angles of qpos."""
    return np.array([qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]] for a in range(m.nu)]) if m.nu else np.zeros(0)


def start_states(m, n: int, seed: int = 0, rollouts: int = 128, steps: int = 50) -> States:
    """n states from MuJoCo: free bodies get a random push along the table, actuators random targets near the pose."""
    import mujoco
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(m)
    base = m.key_qpos[0].copy() if m.nkey else m.qpos0.copy()
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    robot_root = {int(m.jnt_dofadr[j]) for j in free if m.nu and m.body_subtreemass[m.jnt_bodyid[j]] > 20}
    Q, V, U = [], [], []
    take = -(-n // rollouts)
    for _ in range(rollouts):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = base
        ctrl = hold_ctrl(m, base) + rng.normal(scale=0.05, size=m.nu)
        d.ctrl[:] = ctrl
        for j in free:
            a = int(m.jnt_dofadr[j])
            if a not in robot_root:
                d.qvel[a:a + 2] = rng.uniform(-0.8, 0.8, 2)
                d.qvel[a + 5] = rng.uniform(-3, 3)
        keep = set(rng.choice(np.arange(2, steps), take, replace=False).tolist())
        for k in range(steps):
            mujoco.mj_step(m, d)
            if k in keep:
                Q.append(d.qpos.copy()), V.append(d.qvel.copy()), U.append(ctrl)
    order = rng.permutation(len(Q))[:n]
    return States(np.array(Q)[order], np.array(V)[order], np.array(U)[order])


def converged(m):
    """A copy of the model whose solver stops only at the solution: the reference of all errors."""
    import copy
    m = copy.deepcopy(m)
    m.opt.iterations, m.opt.ls_iterations, m.opt.tolerance, m.opt.ls_tolerance = 2000, 200, 1e-13, 1e-10
    return m


def reference_step(m, s: States, substeps: int, qvel: np.ndarray | None = None, threads: int = 1) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """(qpos', qvel', (most contacts, most rows)) after one control step of float64 MuJoCo, with a cold start of the solver."""
    from concurrent.futures import ThreadPoolExecutor

    import mujoco
    V = s.qvel if qvel is None else qvel

    def part(idx):
        d = mujoco.MjData(m)
        out = []
        for i in idx:
            mujoco.mj_resetData(m, d)
            d.qpos[:], d.qvel[:], d.ctrl[:] = s.qpos[i], V[i], s.ctrl[i]
            ncon = nefc = 0
            for _ in range(substeps):
                mujoco.mj_step(m, d)
                ncon, nefc = max(ncon, d.ncon), max(nefc, d.nefc)
            out.append((i, d.qpos.copy(), d.qvel.copy(), ncon, nefc))
        return out

    with ThreadPoolExecutor(threads) as pool:
        rows = [r for p in pool.map(part, np.array_split(np.arange(len(V)), threads)) for r in p]
    rows.sort(key=lambda r: r[0])
    return np.array([r[1] for r in rows]), np.array([r[2] for r in rows]), (max(r[3] for r in rows), max(r[4] for r in rows))
