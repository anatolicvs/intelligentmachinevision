"""No synthetic grasp shortcuts: a static audit of a MuJoCo model and a guarded simulator.

Rule: a manipulated object moves only by contact forces from the robot fingers, the support or
other objects. The rules follow the Recova build playbook ("No welds, mocap constraints, scripted
object motion, applied forces or teleports"):

1. No equality constraint (weld, connect, joint, tendon) touches an object body or its joint.
2. No object is a mocap body, and no object has gravity compensation.
3. No actuator acts on an object joint, and no adhesion actuator exists.
4. While a policy runs, nobody writes object qpos or qvel, and xfrc_applied stays zero.
5. Friction stays physical: no geom or contact pair has a sliding coefficient above MAX_SLIDE_FRICTION.
   OpenReal2Sim sets finger-pad pairs to 200 (constants.yaml:16-34): such a value glues the object.

Rules 1 to 3 are checked on the model. Rule 4 is enforced by GuardedSim: the policy loop only calls
step(ctrl); the guard compares the object state before each step with the state after the last one.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


MAX_SLIDE_FRICTION = 2.0  # rubber on dry wood or metal is about 1; 2 leaves a margin


@dataclass
class AuditReport:
    violations: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations


def _object_bodies(m, object_names: list[str]) -> set[int]:
    import mujoco
    ids = set()
    for name in object_names:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        if b < 0:
            raise KeyError(f"no body {name!r}")
        stack = [b]
        while stack:  # the object and all bodies below it
            cur = stack.pop()
            ids.add(cur)
            stack.extend(int(c) for c in np.flatnonzero(m.body_parentid == cur) if c != cur)
    return ids


def audit_model(m, object_names: list[str]) -> AuditReport:
    import mujoco
    rep = AuditReport()
    objs = _object_bodies(m, object_names)
    obj_joints = {j for j in range(m.njnt) if m.jnt_bodyid[j] in objs}
    WELD, CONNECT, JOINT = (int(x) for x in (mujoco.mjtEq.mjEQ_WELD, mujoco.mjtEq.mjEQ_CONNECT, mujoco.mjtEq.mjEQ_JOINT))
    for e in range(m.neq):
        t = int(m.eq_type[e])
        o1, o2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        if t in (WELD, CONNECT):
            # obj ids are bodies (or sites when eq_objtype says so)
            if int(m.eq_objtype[e]) == int(mujoco.mjtObj.mjOBJ_SITE):
                o1, o2 = int(m.site_bodyid[o1]), int(m.site_bodyid[o2])
            if o1 in objs or o2 in objs:
                rep.violations.append(f"equality {e} ({'weld' if t == WELD else 'connect'}) touches an object body")
        elif t == JOINT and (o1 in obj_joints or o2 in obj_joints):
            rep.violations.append(f"equality {e} (joint) touches an object joint")
    for b in objs:
        if m.body_mocapid[b] >= 0:
            rep.violations.append(f"object body {m.body(b).name} is a mocap body")
        if m.body_gravcomp[b] != 0:
            rep.violations.append(f"object body {m.body(b).name} has gravity compensation")
    TRN_JOINT = {int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)}
    for a in range(m.nu):
        if int(m.actuator_trntype[a]) in TRN_JOINT and int(m.actuator_trnid[a, 0]) in obj_joints:
            rep.violations.append(f"actuator {m.actuator(a).name} drives an object joint")
        if int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_BODY):
            rep.violations.append(f"actuator {m.actuator(a).name} is an adhesion (body) actuator")
    for g in range(m.ngeom):
        if m.geom_friction[g, 0] > MAX_SLIDE_FRICTION:
            rep.violations.append(f"geom {m.geom(g).name or g} sliding friction {m.geom_friction[g, 0]:.3g}")
    for p in range(m.npair):
        if m.pair_friction[p, :2].max() > MAX_SLIDE_FRICTION:
            rep.violations.append(f"contact pair {p} sliding friction {m.pair_friction[p, :2].max():.3g}")
    return rep


class ShortcutError(RuntimeError):
    pass


class GuardedSim:
    """The only door for a policy into the simulator. Object state changes only through mj_step."""

    def __init__(self, m, d, object_names: list[str], n_substeps: int = 1):
        import mujoco
        self._mj, self.m, self.d, self.n_substeps = mujoco, m, d, n_substeps
        rep = audit_model(m, object_names)
        if not rep.ok:
            raise ShortcutError("; ".join(rep.violations))
        objs = _object_bodies(m, object_names)
        joints = [j for j in range(m.njnt) if m.jnt_bodyid[j] in objs]
        self._qpos_idx = np.concatenate([np.arange(m.jnt_qposadr[j], m.jnt_qposadr[j] + _nq(mujoco, m, j)) for j in joints]) if joints else np.zeros(0, int)
        self._qvel_idx = np.concatenate([np.arange(m.jnt_dofadr[j], m.jnt_dofadr[j] + _nv(mujoco, m, j)) for j in joints]) if joints else np.zeros(0, int)
        self._objs = np.array(sorted(objs))
        self._eq_active = self.d.eq_active.copy()
        self._snapshot()

    def _snapshot(self):
        self._qpos = self.d.qpos[self._qpos_idx].copy()
        self._qvel = self.d.qvel[self._qvel_idx].copy()

    def step(self, ctrl: np.ndarray) -> None:
        if not (np.array_equal(self.d.qpos[self._qpos_idx], self._qpos)
                and np.array_equal(self.d.qvel[self._qvel_idx], self._qvel)):
            raise ShortcutError("object state was written outside step()")
        if np.any(self.d.xfrc_applied[self._objs] != 0):
            raise ShortcutError("external force on an object body")
        if self.m.neq and not np.array_equal(self.d.eq_active, self._eq_active):
            raise ShortcutError("equality activation changed")
        self.d.ctrl[:] = ctrl
        self._mj.mj_step(self.m, self.d, self.n_substeps)
        self._snapshot()


def _nq(mujoco, m, j) -> int:
    return {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}.get(int(m.jnt_type[j]), 1)


def _nv(mujoco, m, j) -> int:
    return {int(mujoco.mjtJoint.mjJNT_FREE): 6, int(mujoco.mjtJoint.mjJNT_BALL): 3}.get(int(m.jnt_type[j]), 1)
