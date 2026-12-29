"""Unitree G1 with hands in an exported scene: composition, walking, arm inverse kinematics and a scripted expert.

The robot is the G1 with Dex3-1 hands of MuJoCo Menagerie, built by robots/g1_loco/model.py as the
walking policy saw it in training: joint gains, foot boxes, foot-floor pairs and sensors. The pelvis
is a free body. A trained ONNX policy (robots/g1_loco/player.py) drives legs and waist at 50 Hz from
a velocity command; the caller drives the 14 arm joints and the 14 finger joints.

compose() adds the robot to the scene and changes only these items:
- Contacts. In training only the feet touch the floor (explicit pairs). Here every other collision
  geom of the robot also touches the scene objects, the table and the walls, but not the floor and
  not the robot itself (contype and conaffinity bits, see _contact_bits). The hand geoms get friction
  HAND_FRICTION and condim 4: tangential plus torsional friction, so a soft finger pad resists a twist
  of the held object about the contact normal. Rolling friction (condim 6) is left out: rigid tins and
  boxes do not roll under a finger, and rolling terms only add solver load.
- Solver. Elliptic friction cones with impratio 10, as in the exported scene: this setting works against
  the slow slip of a held object. 30 solver and 20 line-search iterations instead of 3 and 5
  (results/g1_expert_tabletop_r2s.json lists the walking check under both settings).
- Cameras "exterior" (fixed in the world) and "wrist" (on the right palm, looking along the fingers),
  a grasp site in the right hand and the goal marker.

Nothing in the model moves an object except contact: no weld, no mocap, no attach joint. The audit of
core/audit.py runs on the composed model, and every physics step goes through GuardedSim.

Frames: the world of the exported scene (+z up, floor at z = 0). The pelvis yaw is the heading.

Two task types ("task_type" in task.json): pick, carry and place (the default) and remove and hold
(robots/hold.py): grasp the target, lift it, step back from the support and hold it standing.
"""
from __future__ import annotations

import shutil
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core import audit as A
from . import hold as H
from .g1_loco import layout as L
from .g1_loco import model as M
from .tidybot import Footprint, TableTop, footprint, look_at_quat, mat2quat, quat2mat, rot_z, rotvec, slerp

SIDE_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
FINGERS = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
ARM_R = tuple(f"right_{j}_joint" for j in SIDE_JOINTS)
ARM_L = tuple(f"left_{j}_joint" for j in SIDE_JOINTS)
HAND_R = tuple(f"right_hand_{j}_joint" for j in FINGERS)
HAND_L = tuple(f"left_hand_{j}_joint" for j in FINGERS)
JOINTS = (*ARM_R, *ARM_L, *HAND_R, *HAND_L)              # 28 joint targets of an action
COMMAND = ("cmd_vx", "cmd_vy", "cmd_yaw_rate")
ACTION_NAMES = (*COMMAND, *JOINTS)                         # 31 numbers, the action order
STATE_NAMES = ("base_vx", "base_vy", "base_yaw_rate", *JOINTS)

CONTROL_HZ = 10.0
WALK_TICKS = int(round(1.0 / (CONTROL_HZ * L.CTRL_DT)))    # walking-policy steps per action (5)
IMAGE_SIZE = 224
GOAL_RADIUS_M = 0.07

HAND_FRICTION = 1.0     # sliding friction of the hand geoms (friction_ablation in results/g1_expert_tabletop_r2s.json)
BODY_FRICTION = 0.6     # bare robot links
HAND_CONDIM = 4
SOLVER = {"cone": "elliptic", "impratio": 10.0, "iterations": 30, "ls_iterations": 20}
GRASP_POS = (0.118, 0.052, 0.0)   # aim point, wrist_yaw_link frame: axis of a 7 cm cylinder on the palm
WRIST_CAM = {"pos": (0.035, 0.0, 0.075), "look_at": (0.20, 0.05, 0.0), "fovy": 75.0}

# Contact bits: scene geoms keep contype 1; those above the floor also get conaffinity bit 2.
# Robot geoms get contype 2 and conaffinity 0: they touch scene geoms with bit 2, never the floor
# (the feet touch it through their own pairs) and never each other (as in training).
ROBOT_CONTYPE, SCENE_BIT = 2, 2


def robot_dir() -> Path:
    return M.menagerie_dir() / "unitree_g1"


# -- composition -------------------------------------------------------------------------------
def _robot_bodies(m) -> set[int]:
    """Body ids of the robot: the pelvis and its subtree."""
    root = m.body("pelvis").id
    return {b for b in range(m.nbody) if b == root or _is_below(m, b, root)}


def _is_below(m, b: int, root: int) -> bool:
    while b > 0:
        b = int(m.body_parentid[b])
        if b == root:
            return True
    return False


def _hand_geom(spec_geom) -> bool:
    name = spec_geom.parent.name
    return "_hand_" in name or name.endswith("wrist_yaw_link")


def compose(scene_xml: Path, out: Path, *, goal: dict | None, exterior: dict, object_names: list[str],
            hand_friction: float = HAND_FRICTION, hand_condim: int = HAND_CONDIM, solver: dict | None = None) -> Path:
    """Write out/scene_robot.xml: the G1 of the walking policy, the scene, cameras, grasp site and goal marker.

    The robot comes first in the body tree, so its free joint is qpos[0:7], as the walking player expects.
    Meshes go to out/meshes (scene meshes as exported, robot meshes under g1/). Returns the XML path.
    goal None (remove and hold): no goal marker.
    """
    import mujoco
    solver = {**SOLVER, **(solver or {})}
    out = Path(out)
    mesh_dir = out / "meshes"
    if mesh_dir.exists():
        shutil.rmtree(mesh_dir)
    shutil.copytree(Path(scene_xml).parent / "meshes", mesh_dir)
    robot = M.build_spec()
    (mesh_dir / "g1").mkdir()
    for mesh in robot.meshes:
        shutil.copy2(robot_dir() / "assets" / mesh.file, mesh_dir / "g1" / Path(mesh.file).name)
        mesh.file = "g1/" + Path(mesh.file).name
    robot.delete(robot.geom("floor"))   # the scene floor (same plane z = 0) takes over the foot pairs
    for light in list(robot.lights):
        robot.delete(light)               # the scene brings its own light
    for g in robot.geoms:
        if g.group != 3 or g.name in ("left_foot", "right_foot"):
            continue
        g.contype, g.conaffinity, g.priority = ROBOT_CONTYPE, 0, 1
        if _hand_geom(g):
            g.friction, g.condim = [hand_friction, 0.005, 0.0001], hand_condim
        else:
            g.friction, g.condim = [BODY_FRICTION, 0.005, 0.0001], 3
    hand = robot.body("right_wrist_yaw_link")
    hand.add_site(name="right_grasp", pos=list(GRASP_POS), size=[0.008, 0, 0], rgba=[0.9, 0.2, 0.2, 1], group=5)
    eye, tgt = np.array(WRIST_CAM["pos"]), np.array(WRIST_CAM["look_at"])
    hand.add_camera(name="wrist", pos=eye.tolist(), quat=_look_at_local(eye, tgt, up=(0, 0, 1)).tolist(),
                    fovy=WRIST_CAM["fovy"])

    opt = robot.option
    opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC if solver["cone"] == "elliptic" else mujoco.mjtCone.mjCONE_PYRAMIDAL
    opt.impratio, opt.iterations, opt.ls_iterations = solver["impratio"], solver["iterations"], solver["ls_iterations"]
    scene = mujoco.MjSpec.from_file(str(scene_xml))
    scene.option.cone, scene.option.impratio = opt.cone, opt.impratio  # the robot options rule
    for name in ("visual", "collision"):  # class names of the scene clash with the robot classes
        if scene.find_default(name) is not None:
            scene.find_default(name).name = "scene_" + name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # attach with an empty prefix: the reload below checks the XML
        robot.attach(scene, frame=robot.worldbody.add_frame(), prefix="")
    robot.worldbody.add_camera(name="exterior", pos=exterior["pos"], quat=exterior["quat"], fovy=exterior["fovy"])
    if goal is not None:
        robot.worldbody.add_geom(name="goal_region", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                 size=[goal["radius"], 0.0008, 0], pos=[*goal["center"], goal["z"] + 0.0009],
                                 rgba=[0.1, 0.8, 0.2, 0.5], contype=0, conaffinity=0, group=2, mass=0)
    robot.meshdir = robot.texturedir = "meshes"
    robot.modelfiledir = str(out)
    path = out / "scene_robot.xml"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = robot.compile()
        _contact_bits(robot, m)
        m = robot.compile()
        qpos, ctrl = M.default_qpos_ctrl(m)
        robot.add_key(name="knees_bent", qpos=qpos.tolist(), ctrl=ctrl.tolist())
        robot.compile()
        path.write_text(robot.to_xml())
    m = mujoco.MjModel.from_xml_path(str(path))
    rep = A.audit_model(m, list(object_names))
    if not rep.ok:
        raise A.ShortcutError("; ".join(rep.violations))
    return path


def _contact_bits(spec, m) -> None:
    """Scene collision geoms above the floor get conaffinity bit SCENE_BIT, so the robot can touch them."""
    import mujoco
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    robot = _robot_bodies(m)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in robot or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        top = d.geom_xpos[g][2] + _half_height(m, d, g)
        if top > 0.02:  # not the floor slab
            sg = spec.geom(m.geom(g).name)
            sg.conaffinity = int(m.geom_conaffinity[g]) | SCENE_BIT


def _half_height(m, d, g: int) -> float:
    R = d.geom_xmat[g].reshape(3, 3)
    return float(np.abs(R[2]) @ m.geom_aabb[g, 3:])


def _look_at_local(eye, target, up=(0, 0, 1)) -> np.ndarray:
    """Camera quaternion in a body frame: looks from eye to target, image up near `up`."""
    z = np.asarray(eye, float) - np.asarray(target, float)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    return mat2quat(np.c_[x, np.cross(z, x), z])


def exterior_camera(m, d, top: TableTop, side_normal, fovy: float = 70.0, dist: float = 1.5) -> dict:
    """A fixed camera across the table from the grasp side, 35 degrees to the left, looking down at a
    point between the table and the start area: it sees the table, the robot at both stances and the
    start area. If a wall blocks the view, the camera moves closer."""
    import mujoco
    n = np.asarray(side_normal, float)          # outward normal of the grasp side
    f = -n
    side = np.array([-f[1], f[0]])
    target = np.r_[top.center + 0.45 * n, top.z - 0.15]
    for r in np.arange(dist, 0.7, -0.1):
        a = np.radians(35.0)
        xy = top.center + r * (np.cos(a) * f + np.sin(a) * side)
        eye = np.array([xy[0], xy[1], top.z + 0.65 * r + 0.15])
        gid = np.array([-1], np.int32)
        v = target - eye
        hit = mujoco.mj_ray(m, d, eye, v / np.linalg.norm(v), None, 1, -1, gid)
        if hit < 0 or hit >= np.linalg.norm(v) - 0.6:
            break
    return {"pos": eye.tolist(), "quat": look_at_quat(eye, target).tolist(), "fovy": fovy, "look_at": target.tolist()}


# -- inverse kinematics ------------------------------------------------------------------------
class ArmIK:
    """Damped least squares on the grasp site of the right hand: position and orientation, 7 arm joints.

    The solver owns a kinematics-only MjData. sync() copies the current robot state into it (base,
    legs, waist), so a solve answers "which arm angles put the hand there, with the body as it stands now".
    A null-space term pulls the arm toward a rest posture; joint limits clip each step.
    """

    def __init__(self, m, joints=ARM_R, site: str = "right_grasp", damping: float = 0.03, rot_weight: float = 0.3):
        import mujoco
        self.mj, self.m = mujoco, m
        self.d = mujoco.MjData(m)
        self.jnt = np.array([m.joint(j).id for j in joints])
        self.qadr, self.vadr = m.jnt_qposadr[self.jnt], m.jnt_dofadr[self.jnt]
        self.lo, self.hi = m.jnt_range[self.jnt, 0] + 0.02, m.jnt_range[self.jnt, 1] - 0.02
        self.site = m.site(site).id
        self.act = np.array([int(np.flatnonzero((m.actuator_trnid[:, 0] == j))[0]) for j in self.jnt])
        self.kp = m.actuator_gainprm[self.act, 0].copy()
        self.lam, self.wr = damping, rot_weight
        self._jp, self._jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def sync(self, qpos: np.ndarray) -> None:
        self.d.qpos[:] = qpos

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.qadr] = q
        self.mj.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, pos, R, q0, rest=None, iters: int = 100, tol_p: float = 1e-3, tol_r: float = 1e-2,
              null_gain: float = 0.05) -> tuple[np.ndarray, bool]:
        q = np.clip(np.array(q0, float), self.lo, self.hi)
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep, er = np.asarray(pos) - p, rotvec(np.asarray(R) @ Rc.T)
            if np.linalg.norm(ep) < tol_p and (self.wr == 0 or np.linalg.norm(er) < tol_r):
                return q, True
            self.mj.mj_comPos(self.m, self.d)
            self.mj.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
            J = np.r_[self._jp[:, self.vadr], self.wr * self._jr[:, self.vadr]]
            e = np.r_[ep, self.wr * er]
            Jinv = J.T @ np.linalg.inv(J @ J.T + self.lam ** 2 * np.eye(6))
            dq = Jinv @ e
            if rest is not None:
                dq += (np.eye(len(q)) - Jinv @ J) @ (null_gain * (np.asarray(rest) - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        p, Rc = self.fk(q)
        rot_ok = self.wr == 0 or np.linalg.norm(rotvec(np.asarray(R) @ Rc.T)) < 4 * tol_r
        return q, bool(np.linalg.norm(np.asarray(pos) - p) < 4 * tol_p and rot_ok)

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
        return np.clip(u, m.actuator_ctrlrange[self.act, 0], m.actuator_ctrlrange[self.act, 1])


def grasp_frame(heading: float) -> np.ndarray:
    """Rotation of the grasp site for an upright cylinder: fingers (x) point along `heading` (world yaw),
    the finger joint axes (z) point up, the palm normal (y) points to the cylinder axis."""
    x = np.array([np.cos(heading), np.sin(heading), 0.0])
    z = np.array([0.0, 0.0, 1.0])
    return np.c_[x, np.cross(z, x), z]


# -- task geometry -----------------------------------------------------------------------------
def side_frame(top: TableTop, normal) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """For the table side with outward normal `normal`: the robot forward f = -n, its left, and the
    half size of the top along n (the distance from the centre to that edge)."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    k = int(np.argmax(np.abs(top.axes @ n)))
    f = -n
    return n, f, np.array([-f[1], f[0]]), float(top.half[k])


def stance_for(point_xy, normal, reach: dict) -> tuple[np.ndarray, float]:
    """Pelvis xy and heading that put `point_xy` at the nominal grasp offset: forward, to the right."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    f = -n
    left = np.array([-f[1], f[0]])
    xy = np.asarray(point_xy, float) - f * reach["forward_m"] + left * reach["right_m"]
    return xy, float(np.arctan2(f[1], f[0]))


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


@dataclass
class Task:
    target: str
    others: list[str]
    distractors: list[str]
    support: str
    top: TableTop
    goal_center: np.ndarray
    goal_radius: float
    grasp_normal: np.ndarray       # outward normal of the table side where the robot grasps
    place_normal: np.ndarray       # outward normal of the side where it places
    target_band: tuple[float, float]   # distance of the target centre from the grasp edge
    target_lateral: tuple[float, float]  # position along the grasp edge, from the table centre
    reach: dict                    # forward_m, right_m, heading_deg (fingers, relative to the robot)
    start: dict                    # distance_m, lateral_m, yaw_deg
    ready_right: np.ndarray
    ready_left: np.ndarray
    instruction: str
    lift_m: float = 0.08
    raw: dict = field(default_factory=dict)
    task_type: str = H.TASK_PICK_PLACE
    hold: H.HoldSpec | None = None  # thresholds of remove and hold
    back_m: float = 0.35            # remove and hold: the robot steps back this far with the object

    @staticmethod
    def from_json(t: dict) -> "Task":
        goal, place = t.get("goal_region"), t.get("place_side")  # remove and hold has neither
        kind = t.get("task_type", H.TASK_PICK_PLACE)
        return Task(t["target"], t["others"], t["distractors"], t["support"], TableTop.from_json(t["table_top"]),
                    np.array(goal["center"]) if goal else None, float(goal["radius"]) if goal else 0.0,
                    np.array(t["grasp_side"]["normal"]), np.array(place["normal"]) if place else None,
                    tuple(t["target_band_m"]), tuple(t["target_lateral_m"]), t["reach"], t["start"],
                    np.array(t["ready_qpos"]["right_arm"]), np.array(t["ready_qpos"]["left_arm"]),
                    t["instruction"], float(t.get("lift_m", 0.08)), t, kind,
                    H.HoldSpec.from_json(t.get("hold")) if kind == H.TASK_HOLD else None,
                    float(t.get("back_m", 0.35)))

    @property
    def lift_hold_m(self) -> float:
        """Lift of remove and hold: the object bottom 4 cm above the height threshold."""
        return max(self.lift_m, self.hold.min_height_m + 0.04) if self.hold else self.lift_m


KEEP_GAP_M = 0.11      # free gap around the target and the goal: the open fingers reach 10 cm
CORRIDOR_HALF_M = 0.14  # half width of the arm corridor from the edge to the target or the goal


def _in_corridor(xy, point, normal, half_width: float) -> bool:
    """True if xy lies in the strip that starts at `point` and runs along `normal`, without an end."""
    n = np.asarray(normal, float)
    t = np.array([-n[1], n[0]])
    rel = np.asarray(xy, float) - np.asarray(point, float)
    return bool(rel @ n >= -0.02 and abs(rel @ t) <= half_width)


def sample_layout(rng, task: Task, fps: dict[str, Footprint], tries: int = 2000) -> dict:
    """Random footprint centres and yaw: the target near the grasp edge, distractors on the table, clear
    of the target, the goal and the two arm corridors. Remove and hold has no goal (task.goal_center None)."""
    top = task.top
    n, f, left, half = side_frame(top, task.grasp_normal)
    edge_mid = top.center + n * half
    rt = fps[task.target].radius
    has_goal = task.goal_center is not None
    out = {}
    for _ in range(tries):
        xy = edge_mid + f * rng.uniform(*task.target_band) + left * rng.uniform(*task.target_lateral)
        if top.contains(xy, rt + 0.02) and (not has_goal or
                                            np.linalg.norm(xy - task.goal_center) > task.goal_radius + rt + 0.25):
            out[task.target] = (xy, rng.uniform(-np.pi, np.pi))
            break
    else:
        raise RuntimeError("no target placement near the grasp edge")
    txy = out[task.target][0]
    placed = [(txy, rt, KEEP_GAP_M)] + ([(task.goal_center, task.goal_radius, KEEP_GAP_M)] if has_goal else [])
    for name in task.others:
        r = fps[name].radius
        for _ in range(tries):
            loc = rng.uniform(-top.half + r + 0.02, top.half - r - 0.02)
            xy = top.center + loc @ top.axes
            if _in_corridor(xy, txy, task.grasp_normal, CORRIDOR_HALF_M + r) or \
               (has_goal and _in_corridor(xy, task.goal_center, task.place_normal, CORRIDOR_HALF_M + r)):
                continue
            if all(np.linalg.norm(xy - p) > r + rp + gap for p, rp, gap in placed):
                out[name] = (xy, rng.uniform(-np.pi, np.pi))
                placed.append((xy, r, 0.02))
                break
        else:
            raise RuntimeError(f"no free placement for {name}")
    return out


# -- environment -------------------------------------------------------------------------------
def _guarded_player_class():
    from .g1_loco import player as P

    class GuardedPlayer(P.G1LocoPlayer):
        """The walking player with every physics step routed through GuardedSim."""
        sim: A.GuardedSim | None = None

        def _physics(self) -> None:
            for _ in range(L.N_SUBSTEPS):
                self.sim.step(self.data.ctrl.copy())
    return GuardedPlayer


class G1Env:
    """The composed scene at CONTROL_HZ. reset() may set qpos; after it only step() moves anything.

    An action is 31 numbers (ACTION_NAMES): the walking command (vx, vy, yaw rate, pelvis frame) and
    28 joint targets (right arm, left arm, right hand, left hand). One step runs WALK_TICKS walking-policy
    steps of 20 ms; the joint targets ramp linearly from the last action to this one over those steps.
    """

    def __init__(self, xml_path: Path, task: Task, image_size: int = IMAGE_SIZE, onnx: str | Path | None = None):
        import mujoco
        self.mj = mujoco
        self.task = task
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.player = _guarded_player_class()(onnx, model=self.m)
        self.d = self.player.data
        self.movable = [task.target, *task.others]
        self.qadr = np.array([self.m.joint(j).qposadr[0] for j in JOINTS])
        self.body = {n: self.m.body(n).id for n in self.movable}
        self.geoms = {n: set(np.flatnonzero(self.m.geom_bodyid == b).tolist()) for n, b in self.body.items()}
        self.robot_bodies = _robot_bodies(self.m)
        hand = {g for g in range(self.m.ngeom) if self.m.geom_contype[g] == ROBOT_CONTYPE and
                self._right_hand_body(int(self.m.geom_bodyid[g]))}
        self.thumb = {g for g in hand if "thumb" in self.m.body(self.m.geom_bodyid[g]).name}
        self.fingers = {g for g in hand if any(k in self.m.body(self.m.geom_bodyid[g]).name for k in ("middle", "index"))}
        self.hand = hand
        self.support_geoms = set(np.flatnonzero(self.m.geom_bodyid == self.m.body(task.support).id).tolist())
        self.size = image_size
        self._renderer = None
        self.sim: A.GuardedSim | None = None
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key("knees_bent").id)
        mujoco.mj_forward(self.m, self.d)
        self._q0 = self.d.qpos.copy()
        self.fp0 = {n: footprint(self.m, self.d, self.body[n]) for n in self.movable}
        self.ik = ArmIK(self.m)
        self.ik_left = ArmIK(self.m, ARM_L, "left_palm", rot_weight=0.0)
        self.grasp_site = self.m.site("right_grasp").id
        # Remove and hold: the right hand (palm and fingers) is the hand; the monitor runs in step().
        self.hold = H.HoldMonitor(task.hold or H.HoldSpec(), CONTROL_HZ) if task.task_type == H.TASK_HOLD else None
        self.weight_n = float(self.m.body_subtreemass[self.body[task.target]] * -self.m.opt.gravity[2])

    def _right_hand_body(self, b: int) -> bool:
        name = self.m.body(b).name
        return name.startswith("right_hand_") or name == "right_wrist_yaw_link"

    # reset: the only place that writes qpos
    def reset(self, seed: int | None, randomize: bool = True) -> None:
        rng = np.random.default_rng(seed) if seed is not None else None
        xy, yaw = self.start_pose(rng if randomize else None)
        self.player.reset(base_xy=tuple(xy), yaw=yaw, command=(0.0, 0.0, 0.0))
        d = self.d
        for name in self.movable:  # objects back to their exported pose
            j = int(np.flatnonzero(self.m.jnt_bodyid == self.body[name])[0])
            a = self.m.jnt_qposadr[j]
            d.qpos[a:a + 7] = self._q0[a:a + 7]
        if randomize and rng is not None:
            for name, (cxy, cyaw) in sample_layout(rng, self.task, self.fp0).items():
                self._place(name, cxy, cyaw)
        self.mj.mj_forward(self.m, d)
        self.start = {n: self.object_center(n) for n in self.movable}
        self.sim = A.GuardedSim(self.m, d, self.movable, n_substeps=1)
        self.player.sim = self.sim
        self.t = 0
        self.fell = False
        self._last = None
        if self.hold is not None:
            self.hold.reset()

    def start_pose(self, rng) -> tuple[np.ndarray, float]:
        """Pelvis xy and heading at the start: in front of the grasp side, facing the table."""
        s, top = self.task.start, self.task.top
        n, f, left, half = side_frame(top, self.task.grasp_normal)
        u = (lambda lo, hi: rng.uniform(lo, hi)) if rng is not None else (lambda lo, hi: 0.5 * (lo + hi))
        xy = top.center + n * (half + u(*s["distance_m"])) + left * u(*s["lateral_m"])
        yaw = float(np.arctan2(f[1], f[0])) + np.radians(u(-s["yaw_deg"], s["yaw_deg"]))
        return xy, yaw

    def _place(self, name: str, center_xy, yaw: float) -> None:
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
        a = np.asarray(action, float)
        cmd = np.clip(a[:3], L.CMD_LOW, L.CMD_HIGH)  # the command range of training
        j1 = a[3:]
        j0 = self._last[3:] if self._last is not None else j1
        for k in range(1, WALK_TICKS + 1):
            q = j0 + (j1 - j0) * (k / WALK_TICKS)
            # player order: arms left then right, hands left then right
            self.player.step(cmd, np.r_[q[7:14], q[0:7]], np.r_[q[21:28], q[14:21]])
            self.fell |= self.player.fallen()
        self._last = a.copy()
        self.t += 1
        if self.hold is not None:
            self.hold.update(self.hold_sample())

    def hold_sample(self) -> dict:
        """One tick of the remove-and-hold check (robots/hold.py): the four conditions and the forces."""
        from .tidybot import collision_points
        t = self.task
        name = t.target
        c = self.object_center(name)
        bottom = float(collision_points(self.m, self.d, self.body[name])[:, 2].min())
        con = H.object_contacts(self.m, self.d, self.geoms[name], self.hand)
        touch = set(con["hand_geoms"])
        carry = float(np.linalg.norm(c[:2] - self.start[name][:2]))
        R, p = self.d.site_xmat[self.grasp_site].reshape(3, 3), self.d.site_xpos[self.grasp_site]
        return {"lifted": bottom - t.top.z >= t.hold.min_height_m, "free": not con["other_geoms"],
                "two_sides": bool(touch & self.thumb and touch & self.fingers),
                "removed": (not t.top.contains(c[:2])) or carry >= t.hold.carry_m,
                "support_contact": bool(set(con["other_geoms"]) & self.support_geoms),
                "height_m": bottom - t.top.z, "carry_m": carry, "in_grip": R.T @ (c - p),
                "normal_N": con["normal_N"], "hand_force_over_weight": float(np.linalg.norm(con["hand_force"])) / self.weight_n,
                "friction_use": con["friction_use"], "friction_use_max": con["friction_use_max"]}

    # observations
    def base_pose(self) -> np.ndarray:
        q = self.d.qpos
        w, x, y, z = q[3:7]
        return np.array([q[0], q[1], np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))])

    def state(self) -> dict:
        v = self.player.base_velocity()
        q = self.d.qpos[self.qadr]
        return {"base_velocity": v, "base_pose": self.base_pose(), "joints": q.copy(),
                "state": np.r_[v, q].astype(np.float32)}

    def render(self) -> tuple[np.ndarray, np.ndarray]:
        if self._renderer is None:
            self._renderer = self.mj.Renderer(self.m, self.size, self.size)
        imgs = []
        for cam in ("exterior", "wrist"):
            self._renderer.update_scene(self.d, camera=cam)
            imgs.append(self._renderer.render().copy())
        return imgs[0], imgs[1]

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # contact measurements of the expert and of the success check
    def hand_force(self, name: str) -> tuple[float, bool, bool]:
        """Sum of normal forces between the right hand and the object; thumb touches, a finger touches."""
        m, d, mj = self.m, self.d, self.mj
        f6, tot, thumb, finger = np.zeros(6), 0.0, False, False
        obj = self.geoms[name]
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            other = g2 if g1 in obj else g1 if g2 in obj else None
            if other is None or other not in self.hand:
                continue
            mj.mj_contactForce(m, d, i, f6)
            tot += f6[0]
            thumb |= other in self.thumb
            finger |= other in self.fingers
        return tot, thumb, finger

    def support_force(self, name: str) -> float:
        """Normal force between the object and its support."""
        f6, tot = np.zeros(6), 0.0
        obj = self.geoms[name]
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in obj and g2 in self.support_geoms) or (g2 in obj and g1 in self.support_geoms):
                self.mj.mj_contactForce(self.m, self.d, i, f6)
                tot += f6[0]
        return tot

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

    def _up_alignment(self, name: str) -> float:
        b = self.body[name]
        a = self.m.jnt_qposadr[int(np.flatnonzero(self.m.jnt_bodyid == b)[0])]
        u = quat2mat(self._q0[a + 3:a + 7]).T @ np.array([0, 0, 1.0])
        return float((self.d.xmat[b].reshape(3, 3) @ u)[2])

    def evaluate(self) -> dict:
        """Success: the target rests upright in the goal disk, released; no object left the table; no fall.

        Remove and hold: the hold monitor decides (robots/hold.py); no fall, no other object off the table."""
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
        fell = bool(self.fell or self.player.fallen())
        moved = {n: float(np.linalg.norm(self.object_center(n)[:2] - self.start[n][:2])) for n in t.others}
        return {"success": bool(in_goal and resting and released and not off and not fell), "in_goal": in_goal,
                "resting": resting, "released": released, "knocked_off": off, "fell": fell,
                "others_moved_max_m": max(moved.values(), default=0.0),
                "goal_distance_m": float(np.linalg.norm(c[:2] - t.goal_center)), "tilt_deg": tilt}

    def evaluate_hold(self) -> dict:
        """Remove and hold: success = the last hold_s of ticks all count as held, the robot did not fall,
        and no other object left the table."""
        t, top = self.task, self.task.top
        rep = self.hold.report()
        off = [n for n in t.others if not (top.contains(self.object_center(n)[:2]) and self.object_center(n)[2] > top.z)]
        fell = bool(self.fell or self.player.fallen())
        moved = {n: float(np.linalg.norm(self.object_center(n)[:2] - self.start[n][:2])) for n in t.others}
        return {**rep, "success": bool(rep["success"] and not off and not fell), "knocked_off": off, "fell": fell,
                "others_moved_max_m": max(moved.values(), default=0.0), "task_type": H.TASK_HOLD}


# -- scripted expert ---------------------------------------------------------------------------
# Right-hand synergy in FINGERS order (thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1).
# Open: fingers straight, thumb swung back from the fingers. Closed: a power grasp; the finger servos
# stop at contact and press with their torque limit (1.4 N m, 2.45 N m at thumb_0).
HAND_OPEN = np.array([0.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0])
HAND_CLOSED = np.array([0.0, -0.9, -1.4, 1.5, 1.6, 1.5, 1.6])
HAND_REST = np.zeros(7)


def _smooth(s: float) -> float:
    return s * s * (3 - 2 * s)


class Expert:
    """Walk, grasp by friction, carry around the table corner, place, release, step back.

    It reads object and robot poses from the simulator (a privileged expert) and acts only through
    the 31 numbers of an action. The walking command comes from a proportional controller on the pelvis
    pose (heading and distance to the next stance point); the right arm follows damped least squares
    on the grasp site; the hand closes along one synergy until the thumb and a finger press the target.
    """

    PRE_OFFSET_M = 0.07     # pre-grasp: the palm this far back from the target, along the palm normal
    CLOSE_STEP = 0.12       # synergy fraction per tick while closing
    GRIP_FORCE_N = 15.0     # stop closing at this hand normal force (thumb and a finger in contact)
    SQUEEZE = 0.15          # extra synergy after the stop, so the servos press
    BACK_M = 0.35           # back-off distance from a stance before walking around the table
    CORNER_M = 0.85         # distance of the corner waypoint from the table corner
    ANG_SPEED = 1.0         # rad/s of the hand orientation
    KP_XY, KP_YAW = 1.5, 1.5
    VX, VY, WZ = (-0.35, 0.5), 0.25, 0.6   # limits of the walking command: vx (back, forward) and vy in m/s, yaw rate in rad/s
    MIN_CMD = 0.12          # a command below STAND_EPS would stop the gait before the stance is reached

    def __init__(self, env: G1Env):
        self.env, self.task = env, env.task
        self.log: dict = {}

    # geometry of the plan
    def stances(self) -> dict:
        t, env = self.task, self.env
        c = env.object_center(t.target)
        s1, y1 = stance_for(c[:2], t.grasp_normal, t.reach)
        if t.task_type == H.TASK_HOLD:  # remove and hold: the grasp stance and the step back from it
            n1, _, _, _ = side_frame(t.top, t.grasp_normal)
            return {"stance1": (s1, y1), "approach": (s1 + n1 * self.BACK_M, y1), "back1": (s1 + n1 * t.back_m, y1)}
        s2, y2 = stance_for(t.goal_center, t.place_normal, t.reach)
        n1, _, _, h1 = side_frame(t.top, t.grasp_normal)
        n2, _, _, h2 = side_frame(t.top, t.place_normal)
        corner = t.top.center + n1 * h1 + n2 * h2
        diag = (n1 + n2) / np.linalg.norm(n1 + n2)
        return {"stance1": (s1, y1), "stance2": (s2, y2),
                "approach": (s1 + n1 * self.BACK_M, y1), "back1": (s1 + n1 * self.BACK_M, y1),
                "corner": (corner + diag * self.CORNER_M, y1 + wrap(y2 - y1) / 2),
                "back2": (s2 + n2 * self.BACK_M, y2)}

    def run(self, record: bool = False, max_ticks: int = 700, stop_after: str | None = None) -> dict:
        env, t = self.env, self.task
        rec = {k: [] for k in ("exterior_rgb", "wrist_rgb", "state", "actions", "base_pose", "base_velocity",
                               "target_pose", "hand_force_N", "phase")}
        ticks = {"n": 0}
        st = {"q_r": env.d.qpos[env.ik.qadr].copy(), "q_l": env.d.qpos[env.ik_left.qadr].copy(),
              "hand": HAND_REST.copy(), "phase": "settle"}
        target = t.target
        weight = float(env.m.body_subtreemass[env.body[target]] * -env.m.opt.gravity[2])

        def tick(cmd=(0.0, 0.0, 0.0)):
            if ticks["n"] >= max_ticks:
                raise _Timeout
            env.ik.sync(env.d.qpos)
            u_r = env.ik.ctrl(st["q_r"])
            env.ik_left.sync(env.d.qpos)
            u_l = env.ik_left.ctrl(st["q_l"])
            action = np.r_[cmd, u_r, u_l, st["hand"], HAND_REST]
            if record:
                s = env.state()
                ext, wr = env.render()
                rec["exterior_rgb"].append(ext)
                rec["wrist_rgb"].append(wr)
                rec["state"].append(s["state"])
                rec["base_pose"].append(s["base_pose"])
                rec["base_velocity"].append(s["base_velocity"])
                b = env.body[target]
                rec["target_pose"].append(np.r_[env.d.xpos[b], env.d.xquat[b]])
                rec["hand_force_N"].append([env.hand_force(target)[0]])
                rec["phase"].append(st["phase"])
                rec["actions"].append(action)
            env.step(action)
            ticks["n"] += 1
            if env.fell:
                raise _Fell

        def hand_pose():
            env.ik.sync(env.d.qpos)
            return env.ik.fk(st["q_r"])

        def solve(pos, R, iters=40):
            env.ik.sync(env.d.qpos)
            q, ok = env.ik.solve(pos, R, st["q_r"], rest=t.ready_right, iters=iters)
            st["q_r"] = q
            return ok

        def move(pos, R, speed, hold=0, until=None):
            p0, R0 = hand_pose()
            q0, q1 = mat2quat(R0), mat2quat(R)
            dist, ang = np.linalg.norm(np.asarray(pos) - p0), np.linalg.norm(rotvec(R @ R0.T))
            n = max(1, int(np.ceil(max(dist / speed, ang / self.ANG_SPEED) * CONTROL_HZ)))
            for k in range(1, n + 1 + hold):
                s = _smooth(min(k / n, 1.0))
                solve(p0 + s * (np.asarray(pos) - p0), quat2mat(slerp(q0, q1, s)))
                tick()
                if until is not None and until():
                    return True
            return False

        def joints_to(q_r, q_l, n):
            a_r, a_l = st["q_r"].copy(), st["q_l"].copy()
            for k in range(1, n + 1):
                s = _smooth(k / n)
                st["q_r"], st["q_l"] = a_r + s * (q_r - a_r), a_l + s * (q_l - a_l)
                tick()

        def walk(goals, arm=None, max_leg=250):
            """Drive the pelvis through (xy, yaw, final) goals; arm() updates the right-arm solution."""
            for xy, yaw, final in goals:
                tol_xy, tol_yaw = (0.03, np.radians(4)) if final else (0.12, np.radians(20))
                for _ in range(max_leg):
                    x, y, th = env.base_pose()
                    e = rot_z(-th)[:2, :2] @ (np.asarray(xy) - [x, y])
                    dy = wrap(yaw - th)
                    if np.linalg.norm(e) < tol_xy and abs(dy) < tol_yaw:
                        break
                    v = self.KP_XY * e
                    scale = min(1.0, (self.VX[1] if v[0] > 0 else -self.VX[0]) / max(abs(v[0]), 1e-9),
                                self.VY / max(abs(v[1]), 1e-9))
                    cmd = np.r_[v * scale, np.clip(self.KP_YAW * dy, -self.WZ, self.WZ)]
                    if np.linalg.norm(cmd) < self.MIN_CMD:
                        cmd *= self.MIN_CMD / max(np.linalg.norm(cmd), 1e-9)
                    if arm is not None:
                        arm()
                    tick(cmd)
                else:
                    raise _Abort("walk_timeout")
            for _ in range(6):  # stand still and settle
                if arm is not None:
                    arm()
                tick()

        def in_grip():
            d = env.d
            return d.site_xmat[env.grasp_site].reshape(3, 3).T @ (env.object_center(target) - d.site_xpos[env.grasp_site])

        def to_body(p):
            x, y, th = env.base_pose()
            return np.r_[rot_z(-th)[:2, :2] @ (p[:2] - [x, y]), p[2]]

        def to_world(pb):
            x, y, th = env.base_pose()
            return np.r_[rot_z(th)[:2, :2] @ pb[:2] + [x, y], pb[2]]

        plan = self.stances()
        self.log["plan"] = {k: [*np.round(v[0], 3).tolist(), round(float(v[1]), 3)] for k, v in plan.items()}
        try:
            for _ in range(3):
                tick()
            st["phase"] = "raise"
            st["hand"] = HAND_OPEN.copy()
            joints_to(t.ready_right, t.ready_left, 10)
            st["phase"] = "walk_to_table"
            walk([(*plan["approach"], False), (*plan["stance1"], True)])
            # grasp plan at the actual stance: the first finger heading that solves pre, grasp and lift
            st["phase"] = "reach"
            fp = footprint(env.m, env.d, env.body[target])
            c = env.object_center(target)
            zg = max(fp.bottom + 0.5 * (fp.top - fp.bottom), t.top.z + 0.059)
            grip = np.r_[c[:2], zg]
            th = env.base_pose()[2]
            chosen = None
            lift = t.lift_hold_m  # = lift_m for pick and place
            for psi in t.reach["heading_deg"]:
                Rg = grasp_frame(th + np.radians(psi))
                pre = grip - self.PRE_OFFSET_M * Rg[:, 1]
                env.ik.sync(env.d.qpos)
                q, ok = st["q_r"], True
                for p in (pre, grip, grip + [0, 0, lift]):
                    q, ok = env.ik.solve(p, Rg, q, rest=t.ready_right, iters=200)
                    if not ok:
                        break
                if ok:
                    chosen = (psi, Rg, pre)
                    break
            if chosen is None:
                raise _Abort("unreachable")
            psi, Rg, pre = chosen
            self.log.update(heading_deg=psi, grip_z=float(zg), stance1_error_m=float(np.linalg.norm(
                env.base_pose()[:2] - plan["stance1"][0])))
            move(pre, Rg, 0.25, hold=1)
            st["phase"] = "approach"
            move(grip, Rg, 0.05, hold=2)
            st["phase"] = "close"
            s = 0.0
            while s < 1.0:
                s = min(1.0, s + self.CLOSE_STEP)
                st["hand"] = HAND_OPEN + s * (HAND_CLOSED - HAND_OPEN)
                tick()
                f, thumb, finger = env.hand_force(target)
                if thumb and finger and f >= self.GRIP_FORCE_N:
                    break
            s_close = min(1.0, s + self.SQUEEZE)
            st["hand"] = HAND_OPEN + s_close * (HAND_CLOSED - HAND_OPEN)
            for _ in range(3):
                tick()
            f, thumb, finger = env.hand_force(target)
            self.log.update(close_synergy=float(s_close), close_force_N=float(f), thumb_and_finger=bool(thumb and finger))
            if not (thumb and finger):
                raise _Abort("grasp_missed")
            st["phase"] = "lift"
            move(grip + [0, 0, lift], Rg, 0.06, hold=3)
            ref = in_grip()
            c = env.object_center(target)
            self.log.update(lifted=bool(c[2] - self.fp_height() / 2 > t.top.z + 0.03),
                            obj_in_grip_mm=(1000 * ref).round(1).tolist(), weight_N=weight)
            if stop_after == "lift":
                self.log["stopped_after"] = "lift"
                raise _Abort(None)
            if not self.log["lifted"]:
                raise _Abort("not_lifted")  # no second try: the episode ends as a failure
            if t.task_type == H.TASK_HOLD:
                self._hold_phase(st, tick, move, walk, solve, hand_pose, to_body, to_world, in_grip, ref, plan, psi)
            # carry: the hand 8 cm closer to the body, fixed in the pelvis frame while walking
            forces, slips = [], []
            st["phase"] = "carry"
            p_l, _ = hand_pose()
            carry_b = to_body(p_l)
            carry_b[:2] -= np.array([0.08, 0.0])
            move(to_world(carry_b), grasp_frame(env.base_pose()[2] + np.radians(psi)), 0.10, hold=1)

            def arm_carry():
                solve(to_world(carry_b), grasp_frame(env.base_pose()[2] + np.radians(psi)))
                forces.append(env.hand_force(target)[0])
                slips.append(float(np.linalg.norm(in_grip() - ref)))
            st["phase"] = "walk_around"
            walk([(*plan["back1"], False), (*plan["corner"], False), (*plan["back2"], False),
                  (*plan["stance2"], True)], arm=arm_carry)
            self.log.update(carry_force_N=float(np.mean(forces)), carry_force_min_N=float(np.min(forces)),
                            slip_mm=float(1000 * max(slips)), held_after_walk=bool(env.robot_touches(target)),
                            stance2_error_m=float(np.linalg.norm(env.base_pose()[:2] - plan["stance2"][0])))
            # place: the target centre over the goal centre, then down until the table carries it
            st["phase"] = "place"
            Rp = grasp_frame(env.base_pose()[2] + np.radians(psi))
            shift = Rp @ in_grip()
            h = self.fp_height()
            place = np.r_[t.goal_center - shift[:2], t.top.z + h / 2 - shift[2] + 0.004]
            above = place + [0, 0, t.lift_m]
            move(above, Rp, 0.15, hold=1)
            st["phase"] = "lower"
            move(place, Rp, 0.04, hold=2, until=lambda: env.support_force(target) > 0.5 * weight)
            st["phase"] = "release"
            h0 = st["hand"].copy()
            for k in range(1, 5):
                st["hand"] = h0 + (k / 4) * (HAND_OPEN - h0)
                tick()
            for _ in range(3):
                tick()
            st["phase"] = "retreat"
            p_now, _ = hand_pose()
            move(p_now - 0.08 * Rp[:, 1] + [0, 0, 0.05], Rp, 0.15)
            st["phase"] = "step_back"  # the hand keeps its place in the pelvis frame, then the arms go to ready
            hold_b = to_body(hand_pose()[0])
            walk([(plan["back2"][0], plan["back2"][1], False)],
                 arm=lambda: solve(to_world(hold_b), grasp_frame(env.base_pose()[2] + np.radians(psi))))
            joints_to(t.ready_right, t.ready_left, 8)
            for _ in range(10):
                tick()
        except _Abort as e:
            if e.args and e.args[0]:
                self.log["fail"] = e.args[0]
        except _Fell:
            self.log["fail"] = "fell"
        except _Timeout:
            self.log["fail"] = "timeout"
        result = {**env.evaluate(), **self.log, "ticks": ticks["n"], "last_phase": st["phase"]}
        if record:
            result["arrays"] = {k: np.asarray(v) for k, v in rec.items()}
        return result

    def fp_height(self) -> float:
        return self.env.fp0[self.task.target].height

    def _hold_phase(self, st, tick, move, walk, solve, hand_pose, to_body, to_world, in_grip, ref, plan, psi) -> None:
        """Remove and hold after the lift: pull the hand 8 cm toward the body, step back task.back_m from the
        support with the hand fixed in the pelvis frame, then stand and hold for hold_s and 1 s more.
        Ends the episode (raises _Abort with no failure label)."""
        env, t = self.env, self.task
        target = t.target
        self.log["lifted_after_grasp"] = self.log.pop("lifted")
        forces, slips = [], []
        st["phase"] = "carry"
        p_l, _ = hand_pose()
        carry_b = to_body(p_l)
        carry_b[:2] -= np.array([0.08, 0.0])
        move(to_world(carry_b), grasp_frame(env.base_pose()[2] + np.radians(psi)), 0.10, hold=1)

        def arm_carry():
            solve(to_world(carry_b), grasp_frame(env.base_pose()[2] + np.radians(psi)))
            forces.append(env.hand_force(target)[0])
            slips.append(float(np.linalg.norm(in_grip() - ref)))
        st["phase"] = "step_back"
        walk([(*plan["back1"], False)], arm=arm_carry)  # coarse goal (12 cm, 20 degrees): the hold needs no exact stance
        st["phase"] = "hold"
        for _ in range(env.hold.need + 10):
            arm_carry()
            tick()
        self.log.update(carry_force_N=float(np.mean(forces)), carry_force_min_N=float(np.min(forces)),
                        carry_slip_mm=float(1000 * max(slips)), held_after_walk=bool(env.robot_touches(target)),
                        back_error_m=float(np.linalg.norm(env.base_pose()[:2] - plan["back1"][0])),
                        back_m=float(t.back_m))
        raise _Abort(None)


class _Abort(Exception):
    pass


class _Timeout(Exception):
    pass


class _Fell(Exception):
    pass


def failure_mode(r: dict) -> str:
    if r.get("task_type") == H.TASK_HOLD:
        return H.hold_failure_mode(r)
    if r["success"]:
        return "none"
    if r.get("fail"):
        return r["fail"]
    if r.get("fell"):
        return "fell"
    if not r.get("thumb_and_finger", True):
        return "grasp_missed"
    if not r.get("lifted", True):
        return "not_lifted"
    if not r.get("held_after_walk", True):
        return "dropped_while_walking"
    if r["knocked_off"]:
        return "knocked_off"
    if not r["released"]:
        return "not_released"
    if not r["in_goal"]:
        return "outside_goal"
    return "not_resting"


def run_episode(env: G1Env, seed: int, record: bool = False) -> dict:
    env.reset(seed)
    r = Expert(env).run(record=record)
    r["seed"] = seed
    r["failure_mode"] = failure_mode(r)
    return r


def save_episode(path: Path, r: dict, task: Task, physics_dt: float) -> None:
    a = r["arrays"]
    n = len(a["actions"])
    np.savez_compressed(
        path, exterior_rgb=a["exterior_rgb"].astype(np.uint8), wrist_rgb=a["wrist_rgb"].astype(np.uint8),
        state=a["state"].astype(np.float32), actions=a["actions"].astype(np.float32),
        base_pose=a["base_pose"].astype(np.float32), base_velocity=a["base_velocity"].astype(np.float32),
        target_pose=a["target_pose"].astype(np.float32), hand_force_N=a["hand_force_N"].astype(np.float32),
        phase=np.asarray(a["phase"], dtype=str),
        timestamp=(np.arange(n) / CONTROL_HZ).astype(np.float32),
        instruction=np.array(task.instruction), success=np.array(r["success"]),
        control_hz=np.array(CONTROL_HZ), physics_dt=np.array(physics_dt),
        walk_policy_hz=np.array(1.0 / L.CTRL_DT), actuators=np.array(ACTION_NAMES),
        state_names=np.array(STATE_NAMES))
