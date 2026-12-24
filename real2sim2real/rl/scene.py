"""Names and indices of one exported OpenArm scene, for both engines."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..plugins import robot_openarm as P
from ..robots import openarm as O
from ..robots import tidybot as T
from .task import Frame


@dataclass(frozen=True)
class Scene:
    side: str
    target: str
    q_adr: np.ndarray           # (8,) arm joints and first finger joint in qpos
    v_adr: np.ndarray
    act: np.ndarray             # (8,) actuators
    site: int
    body: int                   # the target
    obj_q: int                  # start of its free joint in qpos and qvel
    obj_v: int
    neighbours: np.ndarray      # bodies of the other movable objects
    fingers: tuple[int, int]
    hand_bodies: np.ndarray     # bodies that may hold the object under the success rule
    hand_geoms: np.ndarray      # geoms whose friction the experiments change
    grasp_local: np.ndarray     # (3,) grasp point in the axes of the target body
    frame: Frame


def read_scene(task: dict, m, d, device: str = "cpu") -> Scene:
    """d: the state right after the 0.5 s at rest, where the scripted pick plans its grasp."""
    side, target = task["arm"], task["target"]
    joints = [O.name(j) for j in (*O.ARM_JOINTS[side], O.FINGER_JOINT[side])]
    acts = np.array([m.actuator(O.name(a)).id for a in (*O.ARM_ACTUATORS[side], O.FINGER_ACTUATOR[side])])
    body, joint = m.body(target).id, m.body(target).jntadr[0]
    fp = T.footprint(m, d, body)
    point = np.r_[fp.center, P.grasp_z(fp)]
    t = lambda x: torch.as_tensor(np.array(x, float), dtype=torch.float32, device=device)
    yaw, ped = task["pedestal"]["yaw"], task["pedestal"]
    ee = O.name(f"openarm_{side}_ee_")
    return Scene(
        side=side, target=target,
        q_adr=np.array([m.joint(j).qposadr[0] for j in joints]), v_adr=np.array([m.joint(j).dofadr[0] for j in joints]),
        act=acts, site=m.site(O.name(f"{side}_grip_site")).id, body=body,
        obj_q=int(m.jnt_qposadr[joint]), obj_v=int(m.jnt_dofadr[joint]),
        neighbours=np.array([m.body(n).id for n in task["movable"] if n != target], int),
        fingers=tuple(m.body(f"{ee}{x}_finger").id for x in ("inner", "outer")),
        hand_bodies=np.array([b for b in range(m.nbody) if m.body(b).name.startswith(ee)]),
        hand_geoms=np.array(P.hand_geoms(m, side)),
        grasp_local=d.xmat[body].reshape(3, 3).T @ (point - d.xpos[body]),
        frame=Frame(base_pos=t([ped["x"], ped["y"], ped["z"]]), base_mat=t(T.rot_z(yaw)),
                    ready=t([*task["ready_qpos"][side], O.FINGER_OPEN[side]]),
                    lo=t(m.actuator_ctrlrange[acts, 0]), hi=t(m.actuator_ctrlrange[acts, 1]),
                    kp=t(m.actuator_gainprm[acts[:7], 0]), open_sign=float(np.sign(O.FINGER_OPEN[side])),
                    lift_ok_m=P.LIFT_OK_M, hold_radius_m=P.HOLD_RADIUS_M))
