"""TidyBot in an exported scene: composition, inverse kinematics, a scripted expert and recording.

The robot is the Stanford TidyBot of MuJoCo Menagerie: a holonomic base (slide joints joint_x and
joint_y, hinge joint_th, position actuators), a Kinova Gen3 arm (joint_1 to joint_7, position
actuators) and a Robotiq 2F-85 gripper (actuator fingers_actuator, ctrl 0 = open, 255 = closed).
The model loads at run time from the submodule third_party/mujoco_menagerie; compose() copies its
meshes into the scene bundle beside the composed scene.

The expert moves the robot only through actuator targets, and the simulator only through
GuardedSim.step (core/audit.py). The target leaves the table only by friction at the finger pads:
no weld, no mocap, no applied force, no teleport after reset.

Frames: the world of the exported scene (+z up, floor at z = 0). The base joints are relative to
the frame where compose() attaches the robot ("base_pose" in task.json).

Two task types ("task_type" in task.json): pick and place (the default) and remove and hold
(robots/hold.py): take the target off its support, back the base away, hold the target in the air.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core import audit as A
from . import hold as H

ROBOT_DIR = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie" / "stanford_tidybot"
PREFIX = "tidybot/"
BASE_JOINTS = ("joint_x", "joint_y", "joint_th")
ARM_JOINTS = tuple(f"joint_{i}" for i in range(1, 8))
GRIPPER = "fingers_actuator"
ACTUATORS = (*BASE_JOINTS, *ARM_JOINTS, GRIPPER)  # action and state order
PADS = ("left_pad1", "left_pad2", "right_pad1", "right_pad2")

BASE_RADIUS_M = 0.284   # bumper radius of the base mesh (geom AABB of the bumper)
BASE_CLEARANCE_M = 0.03
GRIP_SITE_Z = -0.1921   # pad centre in the bracelet frame: pinch_site (-0.1815) plus 10.6 mm (measured)
OPEN_GAP_M = 0.085      # inner pad gap of the open 2F-85 (Robotiq stroke 85 mm)
PAD_THICKNESS_M = 0.008  # pad_box size 0.004 half thickness
CONTROL_HZ = 10.0
IMAGE_SIZE = 224
GOAL_RADIUS_M = 0.07
TILTS_DEG = (0.0, 15.0, 30.0, 45.0, 60.0)


# -- small rotation helpers --------------------------------------------------------------------
def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def mat2quat(R: np.ndarray) -> np.ndarray:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, float).reshape(-1))
    return q


def quat2mat(q: np.ndarray) -> np.ndarray:
    import mujoco
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def rotvec(R: np.ndarray) -> np.ndarray:
    """Axis times angle of the rotation R."""
    q = mat2quat(R)
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    if s < 1e-12:
        return np.zeros(3)
    return q[1:] / s * 2.0 * np.arctan2(s, q[0])


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)


def look_at_quat(eye, target) -> np.ndarray:
    """MuJoCo camera quaternion: the camera looks along its -z axis, +y is up in the image."""
    z = np.asarray(eye, float) - np.asarray(target, float)
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    return mat2quat(np.c_[x, np.cross(z, x), z])


# -- geometry of the scene ---------------------------------------------------------------------
def _convex_hull_2d(P: np.ndarray) -> np.ndarray:
    """Monotone chain. Returns the hull vertices in counter-clockwise order."""
    P = np.unique(np.round(P, 6), axis=0)
    if len(P) < 3:
        return P
    P = P[np.lexsort((P[:, 1], P[:, 0]))]

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and cross(h[-1] - h[-2], p - h[-2]) <= 0:
                h.pop()
            h.append(p)
        return h
    lower, upper = half(P), half(P[::-1])
    return np.array(lower[:-1] + upper[:-1])


def min_area_rect(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre (2,), axes (2, 2) as rows, half sizes (2,) of the smallest enclosing rectangle."""
    H = _convex_hull_2d(np.asarray(xy, float))
    best = None
    for i in range(len(H)):
        e = H[(i + 1) % len(H)] - H[i]
        if np.linalg.norm(e) < 1e-9:
            continue
        u = e / np.linalg.norm(e)
        ax = np.array([u, [-u[1], u[0]]])
        loc = H @ ax.T
        lo, hi = loc.min(0), loc.max(0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            best = (area, ax, lo, hi)
    _, ax, lo, hi = best
    return ((lo + hi) / 2) @ ax, ax, (hi - lo) / 2


def collision_points(m, d, body: int) -> np.ndarray:
    """World points of the collision geoms of one body: mesh vertices, or box corners of other shapes."""
    import mujoco
    pts = []
    for g in np.flatnonzero(m.geom_bodyid == body):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]: m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        else:
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            v = c + h * np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        pts.append(v @ R.T + p)
    if not pts:
        raise ValueError(f"body {m.body(body).name} has no collision geometry")
    return np.concatenate(pts)


@dataclass
class TableTop:
    z: float
    center: np.ndarray  # (2,)
    axes: np.ndarray    # (2, 2), rows are unit axes
    half: np.ndarray    # (2,)

    def local(self, xy) -> np.ndarray:
        return (np.asarray(xy, float) - self.center) @ self.axes.T

    def contains(self, xy, margin: float = 0.0) -> bool:
        return bool(np.all(np.abs(self.local(xy)) <= self.half - margin))

    def to_json(self) -> dict:
        return {"z": self.z, "center": self.center.tolist(), "axes": self.axes.tolist(), "half": self.half.tolist()}

    @staticmethod
    def from_json(t: dict) -> "TableTop":
        return TableTop(float(t["z"]), np.array(t["center"]), np.array(t["axes"]), np.array(t["half"]))


def table_top(m, d, body: int) -> TableTop:
    P = collision_points(m, d, body)
    z = float(P[:, 2].max())
    c, ax, h = min_area_rect(P[P[:, 2] > z - 0.01, :2])
    return TableTop(z, c, ax, h)


@dataclass
class Footprint:
    center: np.ndarray  # (2,) world xy of the rectangle centre
    axes: np.ndarray
    half: np.ndarray
    bottom: float
    top: float

    @property
    def radius(self) -> float:
        return float(np.linalg.norm(self.half))

    @property
    def height(self) -> float:
        return self.top - self.bottom


def footprint(m, d, body: int) -> Footprint:
    P = collision_points(m, d, body)
    c, ax, h = min_area_rect(P[:, :2])
    return Footprint(c, ax, h, float(P[:, 2].min()), float(P[:, 2].max()))


# -- composition -------------------------------------------------------------------------------
def place_base(top: TableTop, target_xy) -> tuple[np.ndarray, float]:
    """Base on the floor at a long side of the table, the side nearest the target, facing the table.

    The base centre stays BASE_RADIUS_M + BASE_CLEARANCE_M outside the table edge, so the base never
    goes under the top (a scanned table hull reaches the floor). The arm stands on the base centre.
    """
    loc = top.local(target_xy)
    k = int(np.argmin(top.half))  # the axis across the long sides
    s = 1.0 if loc[k] >= 0 else -1.0
    n = s * top.axes[k]  # outward normal of the chosen side
    xy = top.center + n * (top.half[k] + BASE_RADIUS_M + BASE_CLEARANCE_M)
    return xy, float(np.arctan2(-n[1], -n[0]))


def compose(scene_xml: Path, out: Path, *, base_xy, base_yaw: float, goal: dict | None, exterior: dict,
            robot_dir: Path = ROBOT_DIR, pad_friction: float | None = None, pad_condim: int | None = None,
            object_names: list[str] = ()) -> Path:
    """Write out/scene_robot.xml: the scene, the TidyBot, the exterior camera and the goal marker.

    Meshes go to out/meshes (scene meshes as exported, robot meshes under tidybot/), so the folder
    loads on its own. Returns the path of the written XML. goal None (remove and hold): no marker.
    """
    import mujoco
    out = Path(out)
    mesh_dir = out / "meshes"
    if mesh_dir.exists():
        shutil.rmtree(mesh_dir)
    shutil.copytree(Path(scene_xml).parent / "meshes", mesh_dir)
    shutil.copytree(Path(robot_dir) / "assets", mesh_dir / "tidybot")
    spec = mujoco.MjSpec.from_file(str(scene_xml))
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST  # the robot model needs it (actuator damping)
    robot = mujoco.MjSpec.from_file(str(Path(robot_dir) / "tidybot.xml"))
    for mesh in robot.meshes:
        mesh.file = "tidybot/" + mesh.file
    robot.modelfiledir, robot.meshdir = str(out), "meshes"  # resolve robot meshes from the copies
    robot.body("bracelet_link").add_site(name="grip_site", pos=[0, 0, GRIP_SITE_Z], quat=[0, 1, 0, 0])
    for name in PADS:
        g = robot.geom(name)
        if pad_friction is not None:
            g.friction = [pad_friction, g.friction[1], g.friction[2]]
        if pad_condim is not None:
            g.condim = pad_condim
    frame = spec.worldbody.add_frame(pos=[float(base_xy[0]), float(base_xy[1]), 0.0],
                                     quat=mat2quat(rot_z(base_yaw)))
    spec.attach(robot, prefix=PREFIX, frame=frame)
    spec.worldbody.add_camera(name="exterior", pos=exterior["pos"], quat=exterior["quat"], fovy=exterior["fovy"])
    if goal is not None:
        spec.worldbody.add_geom(name="goal_region", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                size=[goal["radius"], 0.0008, 0], pos=[*goal["center"], goal["z"] + 0.0009],
                                rgba=[0.1, 0.8, 0.2, 0.5], contype=0, conaffinity=0, group=2, mass=0)
    spec.meshdir = "meshes"
    spec.modelfiledir = str(out)
    path = out / "scene_robot.xml"
    spec.compile()
    path.write_text(spec.to_xml())
    m = mujoco.MjModel.from_xml_path(str(path))
    rep = A.audit_model(m, list(object_names))
    if not rep.ok:
        raise A.ShortcutError("; ".join(rep.violations))
    return path


def exterior_camera(m, d, top: TableTop, base_xy, look_at, fovy: float = 60.0) -> dict:
    """A fixed camera across the table from the robot, 35 degrees to the side, looking at the workspace.

    If a static geom (wall) lies between the camera and the table, the camera moves closer.
    """
    import mujoco
    f = top.center - np.asarray(base_xy, float)
    f /= np.linalg.norm(f)
    side = np.array([-f[1], f[0]])
    target = np.array([look_at[0], look_at[1], top.z + 0.05])
    for dist in np.arange(1.1, 0.5, -0.1):
        a = np.radians(35.0)
        xy = top.center + dist * (np.cos(a) * f + np.sin(a) * side)
        eye = np.array([xy[0], xy[1], top.z + 0.6 * dist])
        gid = np.array([-1], np.int32)
        v = target - eye
        hit = mujoco.mj_ray(m, d, eye, v / np.linalg.norm(v), None, 1, -1, gid)
        if hit < 0 or hit >= np.linalg.norm(v) - 0.35:  # nothing before the table region
            break
    return {"pos": eye.tolist(), "quat": look_at_quat(eye, target).tolist(), "fovy": fovy, "look_at": target.tolist()}


# -- inverse kinematics ------------------------------------------------------------------------
class ArmIK:
    """Damped least squares on the grip site (pad centre), position and orientation, 7 arm joints.

    The solver works on its own MjData (kinematics only), so it never touches the simulation state.
    A null-space term pulls the arm toward a rest posture; joint limits clip each step.
    """

    def __init__(self, m, qpos_base: np.ndarray | None = None, damping: float = 0.02, rot_weight: float = 0.3):
        import mujoco
        self.mj, self.m = mujoco, m
        self.d = mujoco.MjData(m)
        if qpos_base is not None:
            self.d.qpos[:] = qpos_base
        self.jnt = np.array([m.joint(PREFIX + j).id for j in ARM_JOINTS])
        self.qadr, self.vadr = m.jnt_qposadr[self.jnt], m.jnt_dofadr[self.jnt]
        self.lim = m.jnt_limited[self.jnt].astype(bool)
        self.lo, self.hi = m.jnt_range[self.jnt, 0] + 0.02, m.jnt_range[self.jnt, 1] - 0.02
        self.site = m.site(PREFIX + "grip_site").id
        self.act = np.array([m.actuator(PREFIX + j).id for j in ARM_JOINTS])
        self.kp = m.actuator_gainprm[self.act, 0].copy()
        self.lam, self.wr = damping, rot_weight
        self._jp, self._jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.qadr] = q
        self.mj.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, pos, R, q0, rest=None, iters: int = 100, tol_p: float = 5e-4, tol_r: float = 5e-3,
              null_gain: float = 0.05) -> tuple[np.ndarray, bool]:
        q = np.array(q0, float)
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep, er = np.asarray(pos) - p, rotvec(np.asarray(R) @ Rc.T)
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                return q, True
            self.mj.mj_comPos(self.m, self.d)
            self.mj.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
            J = np.r_[self._jp[:, self.vadr], self.wr * self._jr[:, self.vadr]]
            e = np.r_[ep, self.wr * er]
            Jinv = J.T @ np.linalg.inv(J @ J.T + self.lam ** 2 * np.eye(6))
            dq = Jinv @ e
            if rest is not None:
                dq += (np.eye(7) - Jinv @ J) @ (null_gain * (np.asarray(rest) - q))
            q = q + np.clip(dq, -0.25, 0.25)
            q[self.lim] = np.clip(q[self.lim], self.lo[self.lim], self.hi[self.lim])
        p, Rc = self.fk(q)
        return q, bool(np.linalg.norm(np.asarray(pos) - p) < tol_p * 4 and np.linalg.norm(rotvec(np.asarray(R) @ Rc.T)) < tol_r * 4)

    def ctrl(self, q) -> np.ndarray:
        """Position targets that hold q against gravity: q + g(q) / kp (gravity feed-forward)."""
        m, d = self.m, self.d
        d.qpos[self.qadr] = q
        d.qvel[:] = 0
        self.mj.mj_kinematics(m, d)
        self.mj.mj_comPos(m, d)
        self.mj.mj_comVel(m, d)
        bias = np.zeros(m.nv)
        self.mj.mj_rne(m, d, 0, bias)
        u = np.asarray(q, float) + bias[self.vadr] / self.kp
        lim = m.actuator_ctrllimited[self.act].astype(bool)
        u[lim] = np.clip(u[lim], m.actuator_ctrlrange[self.act[lim], 0], m.actuator_ctrlrange[self.act[lim], 1])
        return u


def grasp_frame(closing_axis, tilt_dir, alpha: float) -> np.ndarray:
    """Rotation of the grip site: x = closing axis (horizontal), z = approach, tilted by alpha toward tilt_dir."""
    u = np.r_[np.asarray(tilt_dir, float)[:2], 0.0]
    u /= np.linalg.norm(u)
    z = np.sin(alpha) * u + np.cos(alpha) * np.array([0.0, 0.0, -1.0])
    x = np.r_[np.asarray(closing_axis, float)[:2], 0.0]
    x -= z * (x @ z)
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


def ready_posture(ik: ArmIK, top: TableTop, arm_xy, look_xy, seed: int = 0, tries: int = 200) -> np.ndarray:
    """An arm posture with the grip above the workspace: the highest reachable grip (0.25 m to 0.15 m
    over the table, tilt 30 to 60 degrees toward the table), then the largest joint-limit margin."""
    rng = np.random.default_rng(seed)
    radial = np.asarray(look_xy, float) - np.asarray(arm_xy, float)
    for dz in (0.25, 0.20, 0.15):
        for deg in (30.0, 45.0, 60.0):
            R = grasp_frame([-radial[1], radial[0]], radial, np.radians(deg))
            pos = np.array([look_xy[0], look_xy[1], top.z + dz])
            best = None
            for _ in range(tries):
                q0 = rng.uniform(-np.pi, np.pi, 7)
                q0[ik.lim] = rng.uniform(ik.lo[ik.lim], ik.hi[ik.lim])
                q, ok = ik.solve(pos, R, q0, iters=300)
                if ok:
                    margin = float(np.min(np.r_[q[ik.lim] - ik.lo[ik.lim], ik.hi[ik.lim] - q[ik.lim]]))
                    if best is None or margin > best[0]:
                        best = (margin, q)
            if best is not None:
                return (best[1] + np.pi) % (2 * np.pi) - np.pi
    raise RuntimeError("no ready posture above the workspace: the table is out of reach")


# -- task and environment ----------------------------------------------------------------------
@dataclass
class Task:
    target: str
    others: list[str]              # every other movable object
    distractors: list[str]
    support: str
    top: TableTop
    goal_center: np.ndarray
    goal_radius: float
    arm_xy: np.ndarray             # world xy of the arm axis (the base centre)
    forward: np.ndarray            # unit vector from the base toward the table
    reach: tuple[float, float]     # radial band of the arm axis for target and goal
    sector_deg: float
    ready_qpos: np.ndarray
    instruction: str
    lift_m: float = 0.12
    raw: dict = field(default_factory=dict)
    task_type: str = H.TASK_PICK_PLACE
    hold: H.HoldSpec | None = None  # thresholds of remove and hold
    back_m: float = 0.0             # remove and hold: the base backs away this far from the support

    @staticmethod
    def from_json(t: dict) -> "Task":
        goal = t.get("goal_region")  # remove and hold has no goal disk
        kind = t.get("task_type", H.TASK_PICK_PLACE)
        return Task(t["target"], t["others"], t["distractors"], t["support"], TableTop.from_json(t["table_top"]),
                    np.array(goal["center"]) if goal else None, float(goal["radius"]) if goal else 0.0,
                    np.array(t["arm_xy"]), np.array(t["forward"]), tuple(t["reach"]["radius_m"]),
                    float(t["reach"]["sector_deg"]), np.array(t["ready_qpos"]), t["instruction"],
                    float(t.get("lift_m", 0.12)), t, kind,
                    H.HoldSpec.from_json(t.get("hold")) if kind == H.TASK_HOLD else None,
                    float(t.get("back_m", 0.0)))


class TidyBotEnv:
    """The composed scene at CONTROL_HZ. reset() may set qpos; after it only step() moves anything."""

    def __init__(self, xml_path: Path, task: Task, image_size: int = IMAGE_SIZE, interpolate: bool = True):
        import mujoco
        self.interpolate = interpolate
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(self.m)
        self.task = task
        self.movable = [task.target, *task.others]
        self.n_sub = int(round(1.0 / (CONTROL_HZ * self.m.opt.timestep)))
        self.act = np.array([self.m.actuator(PREFIX + a).id for a in ACTUATORS])
        jn = [*BASE_JOINTS, *ARM_JOINTS]
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(PREFIX + j).id] for j in jn])
        self.tendon = self.m.tendon(PREFIX + "split").id
        self.body = {n: self.m.body(n).id for n in self.movable}
        self.geoms = {n: set(np.flatnonzero(self.m.geom_bodyid == b).tolist()) for n, b in self.body.items()}
        self.pad_left = {self.m.geom(PREFIX + g).id for g in PADS[:2]}
        self.pad_right = {self.m.geom(PREFIX + g).id for g in PADS[2:]}
        self.robot_bodies = {b for b in range(self.m.nbody) if self.m.body(b).name.startswith(PREFIX)}
        self.size = image_size
        self._renderer = None
        self.sim: A.GuardedSim | None = None
        mujoco.mj_forward(self.m, self.d)
        self._q0 = self.d.qpos.copy()
        self.fp0 = {n: footprint(self.m, self.d, self.body[n]) for n in self.movable}
        self.ik = ArmIK(self.m, self._q0)
        # Remove and hold: the gripper (the 2F-85 below bracelet_link) is the hand; the monitor runs in step().
        self.hold = H.HoldMonitor(task.hold or H.HoldSpec(), CONTROL_HZ) if task.task_type == H.TASK_HOLD else None
        if self.hold is not None:
            root = self.m.body(PREFIX + "base").id
            hand_bodies = {b for b in range(self.m.nbody) if b == root or _below(self.m, b, root)}
            self.hand_geoms = {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in hand_bodies}
            self.support_geoms = set(np.flatnonzero(self.m.geom_bodyid == self.m.body(task.support).id).tolist())
            self.grip_site = self.m.site(PREFIX + "grip_site").id
            self.weight_n = float(self.m.body_subtreemass[self.body[task.target]] * -self.m.opt.gravity[2])

    # reset: the only place that writes qpos
    def reset(self, seed: int | None, randomize: bool = True) -> None:
        mj, m, d = self.mj, self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[:] = self._q0
        d.qpos[self.qadr[3:]] = self.task.ready_qpos
        if randomize and seed is not None:
            for name, (xy, yaw) in sample_layout(np.random.default_rng(seed), self.task, self.fp0).items():
                self._place(name, xy, yaw)
        mj.mj_forward(m, d)
        self.start = {n: self.object_center(n) for n in self.movable}
        self.sim = A.GuardedSim(m, d, self.movable, n_substeps=1)
        self.t = 0
        self._last = None
        if self.hold is not None:
            self.hold.reset()

    def _place(self, name: str, center_xy, yaw: float) -> None:
        """Turn the object about the vertical through its footprint centre and move that centre to center_xy."""
        m, d = self.m, self.d
        j = int(np.flatnonzero(m.jnt_bodyid == self.body[name])[0])
        a = m.jnt_qposadr[j]
        p0, q0 = self._q0[a:a + 3], self._q0[a + 3:a + 7]
        c0 = self.fp0[name].center
        Rz = rot_z(yaw)
        d.qpos[a:a + 2] = np.asarray(center_xy) + (Rz[:2, :2] @ (p0[:2] - c0))
        d.qpos[a + 2] = p0[2]
        q = np.zeros(4)
        self.mj.mju_mulQuat(q, mat2quat(Rz), q0)
        d.qpos[a + 3:a + 7] = q

    def step(self, action: np.ndarray) -> None:
        """One control period. The servo ramps each actuator target from the last action to this one
        over the n_sub physics steps, as a robot driver interpolates between policy targets."""
        ctrl = np.zeros(self.m.nu)
        a0 = self._last if self._last is not None else np.asarray(action, float)
        for k in range(1, self.n_sub + 1):
            ctrl[self.act] = a0 + (np.asarray(action, float) - a0) * (k / self.n_sub if self.interpolate else 1.0)
            self.sim.step(ctrl)
        self._last = np.asarray(action, float).copy()
        self.t += 1
        if self.hold is not None:
            self.hold.update(self.hold_sample())

    def hold_sample(self) -> dict:
        """One tick of the remove-and-hold check (robots/hold.py): the four conditions and the forces."""
        t = self.task
        name = t.target
        c = self.object_center(name)
        bottom = float(collision_points(self.m, self.d, self.body[name])[:, 2].min())
        con = H.object_contacts(self.m, self.d, self.geoms[name], self.hand_geoms)
        pads = set(con["hand_geoms"])
        carry = float(np.linalg.norm(c[:2] - self.start[name][:2]))
        R, p = self.d.site_xmat[self.grip_site].reshape(3, 3), self.d.site_xpos[self.grip_site]
        return {"lifted": bottom - t.top.z >= t.hold.min_height_m, "free": not con["other_geoms"],
                "two_sides": bool(pads & self.pad_left and pads & self.pad_right),
                "removed": (not t.top.contains(c[:2])) or carry >= t.hold.carry_m,
                "support_contact": bool(set(con["other_geoms"]) & self.support_geoms),
                "height_m": bottom - t.top.z, "carry_m": carry, "in_grip": R.T @ (c - p),
                "normal_N": con["normal_N"], "hand_force_over_weight": float(np.linalg.norm(con["hand_force"])) / self.weight_n,
                "friction_use": con["friction_use"], "friction_use_max": con["friction_use_max"]}

    # observations
    def state(self) -> dict:
        d = self.d
        q = d.qpos[self.qadr]
        closure = d.ten_length[self.tendon] / 0.8 * 255.0  # driver range 0 to 0.8 rad, ctrl units
        return {"base_pose": q[:3].copy(), "arm_qpos": q[3:].copy(), "gripper_closure": float(closure),
                "gripper_opening_m": self.pad_gap(),
                "state": np.r_[q, closure].astype(np.float32)}

    def pad_gap(self) -> float:
        m, d = self.m, self.d
        L = d.geom_xpos[[m.geom(PREFIX + g).id for g in PADS[:2]]].mean(0)
        R = d.geom_xpos[[m.geom(PREFIX + g).id for g in PADS[2:]]].mean(0)
        return float(max(0.0, np.linalg.norm(L - R) - PAD_THICKNESS_M))

    def render(self) -> tuple[np.ndarray, np.ndarray]:
        if self._renderer is None:
            self._renderer = self.mj.Renderer(self.m, self.size, self.size)
        imgs = []
        for cam in ("exterior", PREFIX + "wrist"):
            self._renderer.update_scene(self.d, camera=cam)
            imgs.append(self._renderer.render().copy())
        return imgs[0], imgs[1]

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # contact measurements of the expert and of the success check
    def pad_force(self, name: str) -> tuple[float, bool, bool]:
        """Sum of normal forces between the pads and the object; touch left, touch right."""
        m, d, mj = self.m, self.d, self.mj
        f6, tot, left, right = np.zeros(6), 0.0, False, False
        obj = self.geoms[name]
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            other = g2 if g1 in obj else g1 if g2 in obj else None
            if other is None:
                continue
            if other in self.pad_left or other in self.pad_right:
                mj.mj_contactForce(m, d, i, f6)
                tot += f6[0]
                left |= other in self.pad_left
                right |= other in self.pad_right
        return tot, left, right

    def robot_touches(self, name: str) -> bool:
        obj = self.geoms[name]
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in obj and self.m.geom_bodyid[g2] in self.robot_bodies) or \
               (g2 in obj and self.m.geom_bodyid[g1] in self.robot_bodies):
                return True
        return False

    def object_center(self, name: str) -> np.ndarray:
        """World xyz of the footprint centre at mid height (the body frame carries the offset)."""
        b = self.body[name]
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ self._center_offset(name)

    def _center_offset(self, name: str) -> np.ndarray:
        if not hasattr(self, "_offs"):
            self._offs = {}
        if name not in self._offs:
            b, fp = self.body[name], self.fp0[name]
            d0 = self.mj.MjData(self.m)
            d0.qpos[:] = self._q0
            self.mj.mj_kinematics(self.m, d0)
            c = np.r_[fp.center, (fp.bottom + fp.top) / 2]
            self._offs[name] = d0.xmat[b].reshape(3, 3).T @ (c - d0.xpos[b])
        return self._offs[name]

    def evaluate(self) -> dict:
        """Success: the target rests upright inside the goal disk, released; no object left the table.

        Remove and hold: the hold monitor decides (robots/hold.py); no other object may leave the table."""
        if self.hold is not None:
            return self.evaluate_hold()
        t, top = self.task, self.task.top
        c = self.object_center(t.target)
        b = self.body[t.target]
        tilt = float(np.degrees(np.arccos(np.clip(self._up_alignment(t.target), -1, 1))))
        speed = float(np.linalg.norm(self.d.cvel[b][3:]))
        bottom = c[2] - self.fp0[t.target].height / 2
        in_goal = bool(np.linalg.norm(c[:2] - t.goal_center) <= t.goal_radius)
        resting = bool(speed < 0.02 and abs(bottom - top.z) < 0.01 and tilt < 15.0)
        released = not self.robot_touches(t.target)
        off = [n for n in t.others if not (top.contains(self.object_center(n)[:2]) and
                                           self.object_center(n)[2] > top.z)]
        moved = {n: float(np.linalg.norm(self.object_center(n)[:2] - self.start[n][:2])) for n in t.others}
        return {"success": bool(in_goal and resting and released and not off), "in_goal": in_goal,
                "resting": resting, "released": released, "knocked_off": off,
                "others_moved_max_m": max(moved.values(), default=0.0),
                "goal_distance_m": float(np.linalg.norm(c[:2] - t.goal_center)), "tilt_deg": tilt}

    def _up_alignment(self, name: str) -> float:
        """Cosine between the object's start up axis and its current one."""
        b = self.body[name]
        a = self.m.jnt_qposadr[int(np.flatnonzero(self.m.jnt_bodyid == b)[0])]
        R0 = quat2mat(self._q0[a + 3:a + 7])
        R = self.d.xmat[b].reshape(3, 3)
        # The up axis in the object frame at the start is R0^T z; reset turns only about z.
        u = R0.T @ np.array([0, 0, 1.0])
        return float((R @ u)[2])

    def evaluate_hold(self) -> dict:
        """Remove and hold: success = the last hold_s of ticks all count as held, and no other object
        left the table."""
        t, top = self.task, self.task.top
        rep = self.hold.report()
        off = [n for n in t.others if not (top.contains(self.object_center(n)[:2]) and self.object_center(n)[2] > top.z)]
        moved = {n: float(np.linalg.norm(self.object_center(n)[:2] - self.start[n][:2])) for n in t.others}
        return {**rep, "success": bool(rep["success"] and not off), "knocked_off": off,
                "others_moved_max_m": max(moved.values(), default=0.0), "task_type": H.TASK_HOLD}


def _below(m, b: int, root: int) -> bool:
    """True if body b lies in the subtree of body root."""
    while b > 0:
        b = int(m.body_parentid[b])
        if b == root:
            return True
    return False


def sample_layout(rng, task: Task, fps: dict[str, Footprint], tries: int = 500) -> dict:
    """Random footprint centres and yaw: target and goal clear inside the reach band, distractors on the table.

    Remove and hold has no goal disk (task.goal_center is None): the goal checks drop out."""
    top = task.top
    r_lo, r_hi = task.reach
    sec = np.radians(task.sector_deg)
    fwd_ang = np.arctan2(task.forward[1], task.forward[0])
    out = {}
    rt = fps[task.target].radius
    has_goal = task.goal_center is not None
    for _ in range(tries):
        r, a = rng.uniform(r_lo, r_hi), fwd_ang + rng.uniform(-sec, sec)
        xy = task.arm_xy + r * np.array([np.cos(a), np.sin(a)])
        if top.contains(xy, rt + 0.02) and (not has_goal or
                                            np.linalg.norm(xy - task.goal_center) > task.goal_radius + rt + 0.06):
            out[task.target] = (xy, rng.uniform(-np.pi, np.pi))
            break
    else:
        raise RuntimeError("no target placement inside the reach band")
    placed = [(out[task.target][0], rt, 0.05)]  # the fingers need 5 cm beside the target
    for name in task.others:
        r = fps[name].radius
        for _ in range(tries):
            loc = rng.uniform(-top.half + r + 0.02, top.half - r - 0.02)
            xy = top.center + loc @ top.axes
            if has_goal and np.linalg.norm(xy - task.goal_center) < task.goal_radius + r + 0.02:
                continue
            if all(np.linalg.norm(xy - p) > r + rp + gap for p, rp, gap in placed):
                out[name] = (xy, rng.uniform(-np.pi, np.pi))
                placed.append((xy, r, 0.02))
                break
        else:
            raise RuntimeError(f"no free placement for {name}")
    return out


# -- scripted expert ---------------------------------------------------------------------------
@dataclass
class Segment:
    name: str
    pos: np.ndarray
    R: np.ndarray
    speed: float          # m/s of the grip point
    gripper: float        # ctrl held during the segment
    hold: int = 0         # extra ticks at the end


class Expert:
    """Pick and place by friction: approach, descend, close to a contact force, lift, carry, lower, open, retreat.

    It reads the object pose from the simulator (a privileged expert) and acts only through the
    11 actuator targets. The grasp crosses the narrow side of the target footprint; a round or square
    footprint is gripped across the direction tangential to the arm. The approach is top-down, tilted
    about the closing axis (the wrist leans toward the robot) by the smallest angle in TILTS_DEG that keeps
    every key pose inside the arm reach. On the synthetic 0.74 m table every plan needs 30 degrees or more
    (results/tidybot_expert_synthetic.json): the arm shoulder sits only 0.49 m above the floor.
    At the goal the grip turns about the vertical only, so the target lands upright.
    """

    ANGULAR_SPEED = 1.0  # rad/s
    CLOSE_STEP = 40.0    # gripper ctrl per tick while closing
    GRIP_FORCE_N = 20.0  # stop closing at this pad normal force (sum of both sides)

    def __init__(self, env: TidyBotEnv):
        self.env, self.task, self.ik = env, env.task, env.ik
        self.log: dict = {}

    def plan(self) -> bool:
        env, t = self.env, self.task
        fp = footprint(env.m, env.d, env.body[t.target])
        self.fp = fp
        c = fp.center
        radial = c - t.arm_xy
        ratio = fp.half.max() / max(fp.half.min(), 1e-6)
        closing = fp.axes[int(np.argmin(fp.half))] if ratio > 1.15 else np.array([-radial[1], radial[0]])
        width = 2 * fp.half.min()
        if width > OPEN_GAP_M - 0.01:
            self.log["fail"] = "too_wide"
            return False
        tilt_dir = np.array([-closing[1], closing[0]])
        if tilt_dir @ radial < 0:
            tilt_dir = -tilt_dir
        _, R_cur = self.ik.fk(self.env.d.qpos[self.env.qadr[3:]])
        if closing @ R_cur[:2, 0] < 0:
            closing = -closing
        depth = float(np.clip(0.35 * fp.height, 0.012, 0.035))
        grip = np.r_[c, fp.top - depth]
        others_h = max((env.fp0[n].height for n in t.others), default=0.0)
        lift = max(t.lift_m, others_h + 0.03)  # the target bottom clears the tallest other object
        if t.task_type == H.TASK_HOLD:
            return self._plan_hold(closing, tilt_dir, grip, max(lift, t.hold.min_height_m + 0.05), float(width))
        goal_dir = t.goal_center - t.arm_xy
        q = t.ready_qpos.copy()
        for deg in TILTS_DEG:
            a = np.radians(deg)
            Rg = grasp_frame(closing, tilt_dir, a)
            dpsi = 0.0 if deg == 0 else float(np.arctan2(goal_dir[1], goal_dir[0]) - np.arctan2(tilt_dir[1], tilt_dir[0]))
            dpsi = (dpsi + np.pi) % (2 * np.pi) - np.pi
            Rp = rot_z(dpsi) @ Rg
            pre = grip - 0.10 * Rg[:, 2]
            lifted = grip + [0, 0, lift]
            carry = np.r_[t.goal_center, lifted[2]]
            place = np.r_[t.goal_center, grip[2] + 0.006]
            retreat = place - 0.10 * Rp[:, 2] + [0, 0, 0.05]
            keys = [(pre, Rg), (grip, Rg), (lifted, Rg), (carry, Rp), (place, Rp), (retreat, Rp)]
            qq, ok = q.copy(), True
            for pos, R in keys:
                qq, ok = self.ik.solve(pos, R, qq, rest=t.ready_qpos, iters=200)
                if not ok:
                    break
            if ok:
                self.alpha_deg, self.Rg, self.Rp = deg, Rg, Rp
                self.points = dict(pre=pre, grip=grip, lifted=lifted, carry=carry, place=place, retreat=retreat)
                self.log.update(tilt_deg=deg, grip_width_m=float(width), lift_m=float(lift))
                return True
        self.log["fail"] = "unreachable"
        return False

    HOLD_MARGIN_M = 0.03    # remove and hold: free gap between the retracted object footprint and the support edge
    BASE_SPEED = 0.15       # m/s of the base while it backs away with the object

    def _plan_hold(self, closing, tilt_dir, grip: np.ndarray, lift: float, width: float) -> bool:
        """Key poses of remove and hold: pre-grasp, grasp, lift, then the grip pulled back toward the arm
        axis until the object footprint clears the support edge by HOLD_MARGIN_M (or as far as the arm reaches).
        The grip keeps the grasp orientation, so the object does not turn in the hand."""
        t = self.task
        u = np.r_[grip[:2] - t.arm_xy, 0.0]
        r_g = float(np.linalg.norm(u))
        u /= max(r_g, 1e-9)
        lo, hi = 0.0, r_g  # the support edge along u, by bisection (the grip point lies over the top)
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if t.top.contains(t.arm_xy + mid * u[:2]) else (mid, hi)
        r_out = hi - self.fp.radius - self.HOLD_MARGIN_M
        radii = [r for r in np.arange(r_out, r_g, 0.05)] + [r_g]
        q0 = t.ready_qpos.copy()
        for deg in TILTS_DEG:
            Rg = grasp_frame(closing, tilt_dir, np.radians(deg))
            pre = grip - 0.10 * Rg[:, 2]
            lifted = grip + [0, 0, lift]
            qq, ok = q0.copy(), True
            for pos in (pre, grip, lifted):
                qq, ok = self.ik.solve(pos, Rg, qq, rest=t.ready_qpos, iters=200)
                if not ok:
                    break
            if not ok:
                continue
            for r in radii:  # the most retracted hold pose that solves
                hold = np.r_[t.arm_xy + r * u[:2], lifted[2]]
                _, ok_h = self.ik.solve(hold, Rg, qq, rest=t.ready_qpos, iters=200)
                if ok_h:
                    self.alpha_deg, self.Rg, self.Rp = deg, Rg, Rg
                    self.points = dict(pre=pre, grip=grip, lifted=lifted, hold=hold)
                    self.log.update(tilt_deg=deg, grip_width_m=width, lift_m=float(lift),
                                    retract_m=float(r_g - r), edge_from_arm_m=float(hi))
                    return True
        self.log["fail"] = "unreachable"
        return False

    def run(self, record: bool = False, max_ticks: int = 400, stop_after: str | None = None) -> dict:
        """One episode from the current reset. Returns the recorded arrays and the evaluation.

        stop_after="lift" ends the episode with the target held in the air (grip bench tests).
        """
        env = self.env
        rec = {"exterior_rgb": [], "wrist_rgb": [], "state": [], "actions": [], "arm_qpos": [],
               "gripper_opening_m": [], "base_pose": [], "target_pose": []}
        base = env.d.qpos[env.qadr[:3]].copy()
        q_cmd = env.d.qpos[env.qadr[3:]].copy()
        grip_ctrl = 0.0
        ticks = {"n": 0}
        site = env.m.site(PREFIX + "grip_site").id
        target = self.task.target

        def in_grip() -> np.ndarray:
            """Target centre in the frame of the grip site."""
            return env.d.site_xmat[site].reshape(3, 3).T @ (env.object_center(target) - env.d.site_xpos[site])

        def tick(arm_q, g):
            if ticks["n"] >= max_ticks:
                raise _Timeout
            action = np.r_[base, env.ik.ctrl(arm_q), g]
            if record:
                s = env.state()
                ext, wr = env.render()
                rec["exterior_rgb"].append(ext)
                rec["wrist_rgb"].append(wr)
                rec["state"].append(s["state"])
                rec["arm_qpos"].append(s["arm_qpos"])
                rec["gripper_opening_m"].append([s["gripper_opening_m"]])
                rec["base_pose"].append(s["base_pose"])
                b = env.body[target]
                rec["target_pose"].append(np.r_[env.d.xpos[b], env.d.xquat[b]])
                rec["actions"].append(action)
            env.step(action)
            ticks["n"] += 1

        def move(seg: Segment, probe=None):
            nonlocal q_cmd
            p0, R0 = self.ik.fk(q_cmd)
            q0, q1 = mat2quat(R0), mat2quat(seg.R)
            dist = np.linalg.norm(seg.pos - p0)
            ang = np.linalg.norm(rotvec(seg.R @ R0.T))
            n = max(1, int(np.ceil(max(dist / seg.speed, ang / self.ANGULAR_SPEED) * CONTROL_HZ)))
            for k in range(1, n + 1 + seg.hold):
                if k <= n:
                    s = k / n
                    s = s * s * (3 - 2 * s)  # smooth start and stop
                    q_cmd, _ = self.ik.solve(p0 + s * (seg.pos - p0), quat2mat(slerp(q0, q1, s)), q_cmd,
                                             rest=self.task.ready_qpos, iters=40)
                tick(q_cmd, seg.gripper)
                if probe is not None:
                    probe()

        try:
            for _ in range(5):  # settle
                tick(q_cmd, 0.0)
            if not self.plan():
                raise _Abort
            P, Rg, Rp = self.points, self.Rg, self.Rp
            move(Segment("approach", P["pre"], Rg, 0.25, 0.0))
            move(Segment("descend", P["grip"], Rg, 0.06, 0.0, hold=2))
            # close until both pads press the target with GRIP_FORCE_N, or the closing limit 255
            while grip_ctrl < 255.0:
                grip_ctrl = min(255.0, grip_ctrl + self.CLOSE_STEP)
                tick(q_cmd, grip_ctrl)
                f, left, right = env.pad_force(target)
                if left and right and f >= self.GRIP_FORCE_N:
                    break
            for _ in range(3):
                tick(q_cmd, grip_ctrl)
            f, left, right = env.pad_force(target)
            self.log.update(close_ctrl=grip_ctrl, close_force_N=float(f), both_pads=bool(left and right))
            move(Segment("lift", P["lifted"], Rg, 0.06, grip_ctrl, hold=2))
            ref = in_grip()  # in-hand offset after the lift
            self.log.update(lifted=bool(env.object_center(target)[2] - self.fp.height / 2 > self.task.top.z + 0.03),
                            obj_in_grip_mm=(1000 * ref).round(1).tolist())
            if stop_after == "lift":
                self.log["stopped_after"] = "lift"
                raise _Abort
            forces, slips = [], []

            def probe():
                forces.append(env.pad_force(target)[0])
                slips.append(float(np.linalg.norm(in_grip() - ref)))
            if self.task.task_type == H.TASK_HOLD:
                # remove and hold: pull the object back over the edge, back the base away, hold still
                self.log["lifted_after_grasp"] = self.log.pop("lifted")
                move(Segment("retract", P["hold"], Rg, 0.10, grip_ctrl, hold=2), probe)
                yaw = float(self.task.raw["base_pose"]["yaw"])
                back = rot_z(-yaw)[:2, :2] @ (-np.asarray(self.task.forward, float) * self.task.back_m)
                b0, n = base.copy(), max(1, int(np.ceil(self.task.back_m / self.BASE_SPEED * CONTROL_HZ)))
                for k in range(1, n + 1):
                    s = k / n
                    base[:2] = b0[:2] + (s * s * (3 - 2 * s)) * back
                    tick(q_cmd, grip_ctrl)
                    probe()
                for _ in range(env.hold.need + 10):  # hold still: hold_s and 1 s more
                    tick(q_cmd, grip_ctrl)
                    probe()
                self.log.update(carry_force_N=float(np.mean(forces)), carry_force_min_N=float(np.min(forces)),
                                carry_slip_mm=float(1000 * max(slips)), back_m=float(self.task.back_m))
                raise _Abort
            # carry: aim the grip so that the object centre lands on the goal centre
            shift = Rp @ ref
            off = np.r_[shift[:2], 0.0]
            move(Segment("carry", P["carry"] - off, Rp, 0.20, grip_ctrl, hold=2), probe)
            move(Segment("lower", P["place"] - off, Rp, 0.05, grip_ctrl, hold=1))
            self.log.update(carry_force_N=float(np.mean(forces)), carry_force_min_N=float(np.min(forces)),
                            slip_mm=float(1000 * max(slips)))
            for k in range(1, 4):
                tick(q_cmd, grip_ctrl * (1 - k / 3))
            for _ in range(5):
                tick(q_cmd, 0.0)
            move(Segment("retreat", P["retreat"] - off, Rp, 0.15, 0.0))
            for _ in range(10):
                tick(q_cmd, 0.0)
        except _Abort:
            pass
        except _Timeout:
            self.log["fail"] = "timeout"
        result = {**env.evaluate(), **self.log, "ticks": ticks["n"]}
        if record:
            result["arrays"] = {k: np.asarray(v) for k, v in rec.items()}
        return result


class _Abort(Exception):
    pass


class _Timeout(Exception):
    pass


def failure_mode(r: dict) -> str:
    if r.get("task_type") == H.TASK_HOLD:
        return H.hold_failure_mode(r)
    if r["success"]:
        return "none"
    if r.get("fail"):
        return r["fail"]
    if not r.get("both_pads", True):
        return "grasp_missed"
    if not r.get("lifted", True):
        return "not_lifted"
    if r["knocked_off"]:
        return "knocked_off"
    if not r["released"]:
        return "not_released"
    if not r["in_goal"]:
        return "outside_goal"
    return "not_resting"


def run_episode(env: TidyBotEnv, seed: int, record: bool = False) -> dict:
    env.reset(seed)
    r = Expert(env).run(record=record)
    r["seed"] = seed
    r["failure_mode"] = failure_mode(r)
    return r


def save_episode(path: Path, r: dict, task: Task, physics_dt: float, **extra: np.ndarray) -> None:
    a = r["arrays"]
    np.savez_compressed(
        path, exterior_rgb=a["exterior_rgb"].astype(np.uint8), wrist_rgb=a["wrist_rgb"].astype(np.uint8),
        state=a["state"].astype(np.float32), actions=a["actions"].astype(np.float32),
        arm_qpos=a["arm_qpos"].astype(np.float32), gripper_opening_m=a["gripper_opening_m"].astype(np.float32),
        base_pose=a["base_pose"].astype(np.float32), target_pose=a["target_pose"].astype(np.float32),
        timestamp=(np.arange(len(a["actions"])) / CONTROL_HZ).astype(np.float32),
        instruction=np.array(task.instruction), success=np.array(r["success"]),
        control_hz=np.array(CONTROL_HZ), physics_dt=np.array(physics_dt),
        actuators=np.array([PREFIX + n for n in ACTUATORS]), **extra)
