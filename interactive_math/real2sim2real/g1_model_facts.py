# SPDX-License-Identifier: Apache-2.0
"""Numbers of the G1 walking model that the notebooks 53 and 57 of this folder use.

The notebooks run in the browser (Pyodide) and have no MuJoCo, so they hold these numbers as constants.
This script computes them again from real2sim2real/robots/g1_loco/model.py with MuJoCo and prints them as JSON.
Run it in the core environment of real2sim2real (MuJoCo 4.0.1), from the repository root:

    IMV_DATA=${IMV_DATA:-$HOME/imv_data}
    "$IMV_DATA/real2sim2real/envs/core/bin/python" interactive_math/real2sim2real/g1_model_facts.py

All poses start from the key "knees_bent". The load is a 0.3 kg point mass with its centre at the right palm
site. model.build_spec(payload) adds the payload body with explicitinertial but leaves ipos unset; MuJoCo 4.0.1
then places its centre of mass 0.09 m beyond the palm site. This script sets ipos to 0, so the mass sits at the
site; `payload_com_beyond_palm_m` reports where model.build_spec puts it.
"""
from __future__ import annotations

import json
import pathlib
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from real2sim2real.robots.g1_loco import model as M  # noqa: E402

LOAD_KG = 0.3
ARM_FORWARD = {"right_shoulder_pitch_joint": -0.69, "right_shoulder_roll_joint": 0.0, "right_elbow_joint": 0.0}


def _model(load_kg: float = 0.0, at_palm: bool = True) -> mujoco.MjModel:
    spec = M.build_spec(("right", load_kg) if load_kg > 0 else None)
    if load_kg > 0 and at_palm:
        spec.body("right_payload").ipos = [0.0, 0.0, 0.0]
    model = spec.compile()
    qpos, ctrl = M.default_qpos_ctrl(model)
    spec.add_key(name="knees_bent", qpos=qpos.tolist(), ctrl=ctrl.tolist())
    return spec.compile()


def _data(m, changes=None):
    d = mujoco.MjData(m)
    d.qpos[:] = m.key("knees_bent").qpos
    for name, value in (changes or {}).items():
        d.qpos[m.joint(name).qposadr[0]] = value
    mujoco.mj_forward(m, d)
    return d


def _wrist(m, d) -> tuple[float, float]:
    """Gravity torque that the right wrist pitch servo must hold (qfrc_bias at rest) and the joint inertia."""
    dof = m.joint("right_wrist_pitch_joint").dofadr[0]
    e = np.zeros(m.nv)
    e[dof] = 1.0
    me = np.zeros(m.nv)
    mujoco.mj_mulM(m, d, me, e)
    return float(d.qfrc_bias[dof]), float(me[dof])


def facts() -> dict:
    m = _model()
    d = _data(m)
    arm = m.body("right_shoulder_pitch_link").id
    palm = m.site("right_palm").id
    hand = m.body("right_wrist_yaw_link").id
    foot = m.geom("right_foot").id
    com0, arm0, palm0 = d.subtree_com[0].copy(), d.subtree_com[arm].copy(), d.site_xpos[palm].copy()
    rot = d.geom_xmat[foot].reshape(3, 3)
    front = d.geom_xpos[foot] + rot[:, 0] * m.geom_size[foot][0]
    back = d.geom_xpos[foot] - rot[:, 0] * m.geom_size[foot][0]
    hold_bare, inertia_bare = _wrist(m, d)
    d1 = _data(m, ARM_FORWARD)
    com1, arm1, palm1, shoulder1 = d1.subtree_com[0], d1.subtree_com[arm], d1.site_xpos[palm], d1.xpos[arm]
    ml = _model(LOAD_KG, at_palm=True)
    dl = _data(ml)
    hold_load, inertia_load = _wrist(ml, dl)
    mb = _model(LOAD_KG, at_palm=False)
    db = _data(mb)
    pay = mb.body("right_payload").id
    return {
        "mujoco": mujoco.__version__,
        "total_kg": float(m.body_subtreemass[0]),
        "arm_kg": float(m.body_subtreemass[arm]),
        "com_height_m": float(com0[2]),
        "front_margin_m": float(front[0] - com0[0]),
        "back_margin_m": float(com0[0] - back[0]),
        "palm_x0_m": float(palm0[0] - com0[0]),
        "arm_dx_m": float(arm1[0] - arm0[0]),
        "palm_x_m": float(palm1[0] - com0[0]),
        "com_dx_arm_m": float(com1[0] - com0[0]),
        "shoulder_palm_m": float(np.linalg.norm(palm1 - shoulder1)),
        "palm_offset_m": float(np.linalg.norm(d.site_xpos[palm] - d.xipos[hand])),
        "wrist_hold_Nm": hold_bare,
        "wrist_inertia": inertia_bare,
        "wrist_hold_load_Nm": hold_load,
        "wrist_inertia_load": inertia_load,
        "load_kg": LOAD_KG,
        "payload_com_beyond_palm_m": float(np.linalg.norm(db.xipos[pay] - db.site_xpos[mb.site("right_palm").id])),
    }


if __name__ == "__main__":
    print(json.dumps(facts(), indent=1))
