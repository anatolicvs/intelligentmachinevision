"""No synthetic grasp shortcuts: a static audit of a MuJoCo model and a guarded simulator.

Rule: a manipulated object moves only by contact forces from the robot fingers, the support or
other objects. The rules follow the Recova build playbook ("No welds, mocap constraints, scripted
object motion, applied forces or teleports"):

1. No equality constraint (weld, connect, joint), tendon or flex ties an object to anything, and no object is
   a child of a moving body.
2. No object is a mocap body or has gravity compensation, and its free joint has no spring, damping or dry
   friction. No mocap body has a colliding geom: a script could push the object with it.
3. No actuator acts on an object, through a joint, tendon, site or slider-crank. No adhesion actuator exists.
4. While a policy runs, nobody writes object qpos or qvel, xfrc_applied and qfrc_applied stay zero on the
   object, and the model stays as audited.
5. Contacts stay physical: no sliding friction above MAX_SLIDE_FRICTION, no adhesion, no surface velocity, no wind.
   OpenReal2Sim sets finger-pad pairs to 200 (constants.yaml:30-34): such a value glues the object.

Rules 1 to 3 and 5 are checked on the model. Rule 4 is enforced by GuardedSim: the policy loop only calls step(ctrl);
the guard compares states and the model between steps. Not checked: mesh data after the start, engine plugins and
callbacks, and state writes or forces on the robot itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


MAX_SLIDE_FRICTION = 2.0  # largest sliding friction coefficient that the audit accepts (rule 5)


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


def _tendon_bodies(m, t: int) -> set[int]:
    """The bodies that tendon t pulls: at its sites, at the geoms it wraps around, at its joints."""
    import mujoco
    W = mujoco.mjtWrap
    body_of = {int(W.mjWRAP_JOINT): m.jnt_bodyid, int(W.mjWRAP_SITE): m.site_bodyid,
               int(W.mjWRAP_SPHERE): m.geom_bodyid, int(W.mjWRAP_CYLINDER): m.geom_bodyid}
    path = range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t])
    return {int(body_of[int(m.wrap_type[w])][m.wrap_objid[w]]) for w in path if int(m.wrap_type[w]) in body_of}


def _flex_bodies(m, f: int) -> set[int]:
    v, n = m.flex_vertadr[f], m.flex_nodeadr[f]
    ids = [*m.flex_vertbodyid[v:v + m.flex_vertnum[f]], *m.flex_nodebodyid[n:n + m.flex_nodenum[f]]]
    return {int(b) for b in ids if b >= 0}


def _actuator_target(m, a: int) -> tuple[str, set[int]]:
    """What actuator a acts through, and the bodies of that target."""
    import mujoco
    T = mujoco.mjtTrn
    kind, ids = int(m.actuator_trntype[a]), [int(i) for i in m.actuator_trnid[a]]
    if kind == int(T.mjTRN_TENDON):
        return "tendon", _tendon_bodies(m, ids[0])
    if kind in (int(T.mjTRN_JOINT), int(T.mjTRN_JOINTINPARENT)) or (kind == int(T.mjTRN_SO3) and ids[1] < 0):
        return "joint", {int(m.jnt_bodyid[ids[0]])}
    if kind in (int(T.mjTRN_SITE), int(T.mjTRN_SLIDERCRANK), int(T.mjTRN_SO3)):
        return "site", {int(m.site_bodyid[i]) for i in ids if i >= 0}
    if kind == int(T.mjTRN_BODY):
        return "adhesion", set()
    raise ValueError(f"actuator {m.actuator(a).name}: unknown transmission type {kind}")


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
    for t in range(m.ntendon):
        if _tendon_bodies(m, t) & objs:
            rep.violations.append(f"tendon {m.tendon(t).name or t} touches an object body")
    for f in range(m.nflex):
        bodies = _flex_bodies(m, f)
        if bodies & objs and bodies - objs:
            rep.violations.append(f"flex {f} ties an object body to another body")
    for b in objs:
        name, up = m.body(b).name, int(m.body_parentid[b])
        if m.body_mocapid[b] >= 0:
            rep.violations.append(f"object body {name} is a mocap body")
        if m.body_gravcomp[b] != 0:
            rep.violations.append(f"object body {name} has gravity compensation")
        while up and up not in objs:
            if m.body_dofnum[up] or m.body_mocapid[up] >= 0:
                rep.violations.append(f"object body {name} moves with body {m.body(up).name}")
            up = int(m.body_parentid[up])
    for j in obj_joints:
        if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            v = slice(m.jnt_dofadr[j], m.jnt_dofadr[j] + 6)
            passive = (m.jnt_stiffness[j], m.jnt_stiffnesspoly[j], m.dof_damping[v], m.dof_dampingpoly[v], m.dof_frictionloss[v])
            if any(np.any(x) for x in passive):
                rep.violations.append(f"the free joint of {m.body(m.jnt_bodyid[j]).name} has a spring, damping or dry friction")
    in_pair = {int(g) for g in (*m.pair_geom1, *m.pair_geom2)}
    for g in range(m.ngeom):
        root = int(m.body_rootid[m.geom_bodyid[g]])
        if m.body_mocapid[root] >= 0 and (m.geom_contype[g] or m.geom_conaffinity[g] or g in in_pair):
            rep.violations.append(f"mocap body {m.body(root).name} has a colliding geom {m.geom(g).name or g}")
    for a in range(len(m.actuator_trntype)):  # not m.nu: one actuator can have several controls
        via, bodies = _actuator_target(m, a)
        if via == "adhesion":
            rep.violations.append(f"actuator {m.actuator(a).name} is an adhesion (body) actuator")
        elif bodies & objs:
            rep.violations.append(f"actuator {m.actuator(a).name} drives an object {via}")
    for what, friction in (("geom", m.geom_friction[:, 0]), ("contact pair", m.pair_friction[:, :2].max(axis=1, initial=0)),
                           ("flex", m.flex_friction[:, 0])):
        for k in np.flatnonzero(friction > MAX_SLIDE_FRICTION):
            name = m.geom(k).name if what == "geom" else ""
            rep.violations.append(f"{what} {name or k} sliding friction {friction[k]:.3g}")
    if m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_OVERRIDE) and m.opt.o_friction[:2].max() > MAX_SLIDE_FRICTION:
        rep.violations.append(f"contact override sliding friction {m.opt.o_friction[:2].max():.3g}")
    for k in np.flatnonzero(m.geom_adhesion):
        rep.violations.append(f"geom {m.geom(k).name or k} has contact adhesion")
    for k in np.flatnonzero(m.pair_adhesion):
        rep.violations.append(f"contact pair {k} has contact adhesion")
    for k in np.flatnonzero(m.geom_surfacevel.any(axis=1)):
        rep.violations.append(f"geom {m.geom(k).name or k} has a surface velocity")
    if m.opt.wind.any():
        rep.violations.append(f"wind {m.opt.wind.tolist()}")
    return rep


class ShortcutError(RuntimeError):
    pass


# Fields that move nothing (looks, names, sensors, keyframes), and mesh data, which is too big to compare at each step.
_NOT_COMPARED = ("name", "tex_", "mat_", "light_", "cam_", "skin_", "text_", "tuple_", "numeric_", "sensor_", "key_",
                 "mesh_", "bvh_", "oct_")
_NOT_COMPARED_END = ("_rgba", "_group", "_matid", "_user", "_castshadow")


class _ModelWatch:
    """Finds edits of the physics fields of a model. The arrays are views into the model, so each compare reads the current values."""

    def __init__(self, m):
        arrays = {n: a for n in dir(m) if not n.startswith(("__", *_NOT_COMPARED)) and not n.endswith(_NOT_COMPARED_END)
                  and isinstance(a := getattr(m, n), np.ndarray) and a.size}
        options = {n: getattr(m.opt, n) for n in dir(m.opt) if not n.startswith("_")}
        arrays |= {f"opt.{n}": a for n, a in options.items() if isinstance(a, np.ndarray)}
        self._arrays = [(n, a, a.tobytes()) for n, a in arrays.items()]
        self._opt = m.opt
        self._scalars = [(n, v) for n, v in options.items() if isinstance(v, (int, float))]

    def edits(self) -> list[str]:
        return ([n for n, a, before in self._arrays if a.tobytes() != before]
                + [f"opt.{n}" for n, before in self._scalars if getattr(self._opt, n) != before])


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
        self._model = _ModelWatch(m)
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
        if np.any(self.d.qfrc_applied[self._qvel_idx] != 0):
            raise ShortcutError("generalized force on an object joint")
        if self.m.neq and not np.array_equal(self.d.eq_active, self._eq_active):
            raise ShortcutError("equality activation changed")
        if edits := self._model.edits():
            raise ShortcutError(f"the model changed after the audit: {', '.join(edits)}")
        self.d.ctrl[:] = ctrl
        self._mj.mj_step(self.m, self.d, self.n_substeps)
        self._snapshot()


def _nq(mujoco, m, j) -> int:
    return {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}.get(int(m.jnt_type[j]), 1)


def _nv(mujoco, m, j) -> int:
    return {int(mujoco.mjtJoint.mjJNT_FREE): 6, int(mujoco.mjtJoint.mjJNT_BALL): 3}.get(int(m.jnt_type[j]), 1)
