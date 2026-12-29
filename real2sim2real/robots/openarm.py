"""OpenArm 2.0 (Enactic, Apache-2.0) in a scanned scene: composition, placement, inverse kinematics, reach map.

The robot model comes from the submodule third_party/openarm_mujoco (v2/pedestal/assembly.xml and
v2/components/actuators/position.xml), loaded at run time. Nothing of it is copied into this repository.

The pedestal of OpenArm puts both shoulders 0.697 m above its foot. A table is about 0.74 m high, so the
arms would hang below the table top. compose() therefore sets the pedestal on a static riser: the shoulders
end SHOULDER_ABOVE_M above the table top, as a person who stands at a table.

Frames: world +Z up, metres, floor z = 0 (the export stage of real2sim2real). The pedestal looks along its
local +X; place_pedestal() turns local +X toward the table centre.
"""
from __future__ import annotations

import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core import audit as A
from . import tidybot as T  # shared geometry helpers: TableTop, footprints, quaternions, exterior camera

# The upstream assembly attaches its parts with an empty prefix on purpose; MuJoCo warns on each compile.
warnings.filterwarnings("ignore", message="Attaching a spec with an empty prefix")
REPO = Path(__file__).resolve().parents[2]
OPENARM_DIR = REPO / "third_party" / "openarm_mujoco" / "v2"
PREFIX = "openarm/"
SIDES = ("left", "right")
ARM_JOINTS = {s: tuple(f"openarm_{s}_joint{i}" for i in range(1, 8)) for s in SIDES}
FINGER_JOINT = {s: f"openarm_{s}_finger_joint1" for s in SIDES}
ARM_ACTUATORS = {s: tuple(f"{s}_joint{i}_ctrl" for i in range(1, 8)) for s in SIDES}
FINGER_ACTUATOR = {s: f"{s}_finger1_ctrl" for s in SIDES}
ACTUATORS = (*ARM_ACTUATORS["left"], FINGER_ACTUATOR["left"], *ARM_ACTUATORS["right"], FINGER_ACTUATOR["right"])
EE_BODY = {s: f"openarm_{s}_ee_base_link" for s in SIDES}
SHOULDER_LOCAL_Z = 0.697   # base_link height on the pedestal (v2/pedestal/assembly.xml, frame pos 0 0 0.697)
SHOULDER_ABOVE_M = 0.25    # shoulder height above the table top after the riser
SHOULDER_Y_M = 0.1525      # lateral offset of each hanging arm (joint2) from the pedestal axis
BACK_M = 0.16              # pedestal frame behind the table edge; the base plate reaches 0.095 m forward
RISER_HALF = (0.12, 0.17)  # riser half sizes along local x and y; centre at local x = RISER_X
RISER_X = -0.05
GRIP_DEPTH_M = 0.155       # grip site below the wrist frame: the centre of the two front finger pads
# Finger angle: 0 is closed, +-0.785 rad is open (sign per side, v2/components/shared_*_arm.xml).
FINGER_OPEN = {"left": 0.785, "right": -0.785}
FINGER_SQUEEZE = {"left": -0.4, "right": 0.4}  # the ends of the actuator ctrlrange: a target past contact squeezes
# Options of the upstream assembly (v2/pedestal/assembly.xml); <option> does not carry across attach.
OPTION = {"timestep": 0.001, "impratio": 10.0, "noslip_iterations": 3}
CONTROL_HZ = 10.0
IMAGE_SIZE = 224


def _wrapper_xml(robot_dir: Path) -> str:
    """A model that holds the pedestal assembly and its position actuators, with the upstream options."""
    return f"""<mujoco model="openarm_v2_pedestal">
  <option timestep="{OPTION['timestep']}" integrator="implicitfast" cone="elliptic" impratio="{OPTION['impratio']}"
          noslip_iterations="{OPTION['noslip_iterations']}"/>
  <asset><model name="arm_pedestal" file="{robot_dir / 'pedestal' / 'assembly.xml'}"/></asset>
  <worldbody><attach model="arm_pedestal" prefix=""/></worldbody>
  <include file="{robot_dir / 'components' / 'actuators' / 'position.xml'}"/>
</mujoco>"""


def robot_spec(robot_dir: Path = OPENARM_DIR):
    """The OpenArm pedestal model as an MjSpec, with a grip site at the finger pads of each arm."""
    import mujoco
    if not (robot_dir / "pedestal" / "assembly.xml").exists():
        raise FileNotFoundError(f"{robot_dir}: run `git submodule update --init third_party/openarm_mujoco`")
    spec = mujoco.MjSpec.from_string(_wrapper_xml(Path(robot_dir).resolve()))
    for s in SIDES:
        # quat (0 1 0 0): a half turn about local x, so the site z axis points out of the palm, toward the tips.
        spec.body(EE_BODY[s]).add_site(name=f"{s}_grip_site", pos=[0, 0, -GRIP_DEPTH_M], quat=[0, 1, 0, 0],
                                       size=[0.006, 0, 0], rgba=[0.9, 0.2, 0.9, 1], group=4)
    return spec


def place_pedestal(top: T.TableTop, target_xy, back_m: float = BACK_M) -> tuple[np.ndarray, float, str]:
    """Pedestal behind the table side nearest the target, local +X toward the table, one shoulder in line with it.

    Returns the pedestal xy, its yaw and the arm ("left" or "right") whose shoulder faces the target.
    The four sides of the table top are tried; the side with the smallest target depth wins.
    """
    loc = top.local(target_xy)
    best = None
    for k in (0, 1):
        for sgn in (1.0, -1.0):
            depth = top.half[k] - sgn * loc[k]  # distance of the target from this edge
            if best is None or depth < best[0]:
                best = (depth, k, sgn)
    _, k, sgn = best
    n = sgn * top.axes[k]                      # outward normal of the chosen side
    on_edge = np.asarray(target_xy, float) - (n @ (np.asarray(target_xy, float) - top.center) - top.half[k]) * n
    yaw = float(np.arctan2(-n[1], -n[0]))
    left_dir = np.array([-(-n)[1], (-n)[0]])   # pedestal local +Y in world
    # The arm on the side of the table centre: the pedestal then stands farther out than the target.
    side = "right" if (np.asarray(target_xy, float) - top.center) @ left_dir > 0 else "left"
    shift = -SHOULDER_Y_M if side == "left" else SHOULDER_Y_M  # move the pedestal so that shoulder lines up
    xy = on_edge + n * back_m + left_dir * shift
    return xy, yaw, side


def frame_height(table_z: float, shoulder_above: float = SHOULDER_ABOVE_M) -> float:
    """Height of the pedestal foot (top of the riser) that puts the shoulders shoulder_above over the table."""
    return max(0.0, table_z + shoulder_above - SHOULDER_LOCAL_Z)


def compose(scene_xml: Path, out: Path, *, base_xy, base_yaw: float, base_z: float, exterior: dict | None = None,
            robot_dir: Path = OPENARM_DIR, object_names: list[str] = ()) -> Path:
    """Write out/scene_openarm.xml: the exported scene, a riser, the OpenArm pedestal and an exterior camera.

    Meshes go to out/meshes (scene meshes as exported, robot meshes under openarm/), so the folder loads alone.
    The scene gets the upstream OpenArm options (1 ms step, implicitfast, elliptic cones, impratio 10, noslip 3).
    """
    import mujoco
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mesh_dir = out / "meshes"
    if mesh_dir.exists():
        shutil.rmtree(mesh_dir)
    shutil.copytree(Path(scene_xml).parent / "meshes", mesh_dir)
    shutil.copytree(Path(robot_dir) / "assets", mesh_dir / "openarm")
    spec = mujoco.MjSpec.from_file(str(scene_xml))
    spec.option.timestep = OPTION["timestep"]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = OPTION["impratio"]
    spec.option.noslip_iterations = OPTION["noslip_iterations"]
    robot = robot_spec(robot_dir)
    # The nested upstream models keep their own mesh folder ("../assets"), so a relative name would resolve
    # there. Absolute names into the copy load everywhere; the written XML gets them back as relative names.
    copy = (mesh_dir / "openarm").resolve()
    for mesh in robot.meshes:
        mesh.file = str(copy / mesh.file)
    R = T.rot_z(base_yaw)
    quat = T.mat2quat(R)
    if base_z > 0:  # the riser: a static box from the floor to the pedestal foot
        c = np.r_[np.asarray(base_xy, float) + R[:2, :2] @ np.array([RISER_X, 0.0]), base_z / 2]
        spec.worldbody.add_geom(name="openarm_riser", type=mujoco.mjtGeom.mjGEOM_BOX,
                                size=[RISER_HALF[0], RISER_HALF[1], base_z / 2], pos=c.tolist(), quat=quat.tolist(),
                                rgba=[0.35, 0.36, 0.38, 1])
    frame = spec.worldbody.add_frame(pos=[float(base_xy[0]), float(base_xy[1]), float(base_z)], quat=quat.tolist())
    spec.attach(robot, prefix=PREFIX, frame=frame)
    if exterior is not None:
        spec.worldbody.add_camera(name="exterior", pos=exterior["pos"], quat=exterior["quat"], fovy=exterior["fovy"])
    spec.meshdir = "meshes"
    spec.modelfiledir = str(out)
    spec.compile()
    path = out / "scene_openarm.xml"
    path.write_text(spec.to_xml().replace(str(mesh_dir.resolve()) + "/", ""))
    m = mujoco.MjModel.from_xml_path(str(path))
    rep = A.audit_model(m, list(object_names))
    if not rep.ok:
        raise A.ShortcutError("; ".join(rep.violations))
    return path


def name(n: str) -> str:
    return PREFIX + n


class ArmIK:
    """Damped least squares on the grip site of one arm, position and orientation, 7 joints.

    Works on its own MjData (kinematics only). A null-space term pulls toward a rest posture; limits clip each step.
    """

    def __init__(self, m, side: str, qpos_base: np.ndarray | None = None, damping: float = 0.02,
                 rot_weight: float = 0.3):
        import mujoco
        self.mj, self.m, self.side = mujoco, m, side
        self.d = mujoco.MjData(m)
        if qpos_base is not None:
            self.d.qpos[:] = qpos_base
        self.jnt = np.array([m.joint(name(j)).id for j in ARM_JOINTS[side]])
        self.qadr, self.vadr = m.jnt_qposadr[self.jnt], m.jnt_dofadr[self.jnt]
        self.lo, self.hi = m.jnt_range[self.jnt, 0] + 0.02, m.jnt_range[self.jnt, 1] - 0.02
        self.site = m.site(name(f"{side}_grip_site")).id
        self.act = np.array([m.actuator(name(a)).id for a in ARM_ACTUATORS[side]])
        self.kp = m.actuator_gainprm[self.act, 0].copy()
        self.lam, self.wr = damping, rot_weight
        self._jp, self._jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.qadr] = q
        self.mj.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, pos, R, q0, rest=None, iters: int = 150, tol_p: float = 5e-4, tol_r: float = 5e-3,
              null_gain: float = 0.05) -> tuple[np.ndarray, bool]:
        q = np.clip(np.array(q0, float), self.lo, self.hi)
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep, er = np.asarray(pos) - p, T.rotvec(np.asarray(R) @ Rc.T)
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
            q = np.clip(q + np.clip(dq, -0.25, 0.25), self.lo, self.hi)
        p, Rc = self.fk(q)
        return q, bool(np.linalg.norm(np.asarray(pos) - p) < 4 * tol_p
                       and np.linalg.norm(T.rotvec(np.asarray(R) @ Rc.T)) < 4 * tol_r)

    def ctrl(self, q, payload_kg: float = 0.0) -> np.ndarray:
        """Position targets that hold q against gravity: q + (g(q) + J^T w) / kp.

        g(q) is the gravity torque of the arm. w is the weight of a held payload at the grip site (a controller
        that knows the object mass adds it; the scene physics stays unchanged)."""
        m, d = self.m, self.d
        d.qpos[self.qadr] = q
        d.qvel[:] = 0
        self.mj.mj_kinematics(m, d)
        self.mj.mj_comPos(m, d)
        self.mj.mj_comVel(m, d)
        bias = np.zeros(m.nv)
        self.mj.mj_rne(m, d, 0, bias)
        if payload_kg:
            self.mj.mj_jacSite(m, d, self._jp, self._jr, self.site)
            bias -= self._jp.T @ (payload_kg * m.opt.gravity)
        u = np.asarray(q, float) + bias[self.vadr] / self.kp
        return np.clip(u, m.actuator_ctrlrange[self.act, 0], m.actuator_ctrlrange[self.act, 1])


@dataclass
class ReachMap:
    """Grid points over the table top and which arm reaches each one, at two heights, gripper tilted 45 degrees at most."""
    xy: np.ndarray          # (N, 2)
    reach: dict             # side -> (N,) bool: both the pre-grasp and the grasp height solve

    def coverage(self, side: str | None = None) -> float:
        hit = np.any([self.reach[s] for s in SIDES], axis=0) if side is None else self.reach[side]
        return float(np.mean(hit)) if hit.size else 0.0


def grasp_frame(radial, tilt: float, yaw: float = 0.0) -> np.ndarray:
    """Grip-site frame: z (approach) tilted by `tilt` from straight down toward the horizontal direction `radial`.

    The closing axis y stays horizontal. For tilt 0, `yaw` turns y about the vertical.
    """
    r = np.r_[np.asarray(radial, float)[:2], 0.0]
    r /= np.linalg.norm(r)
    z = np.cos(tilt) * np.array([0.0, 0.0, -1.0]) + np.sin(tilt) * r
    y = np.array([-r[1], r[0], 0.0])
    if tilt == 0.0 and yaw:
        c, s = np.cos(yaw), np.sin(yaw)
        y = np.array([c * y[0] - s * y[1], s * y[0] + c * y[1], 0.0])
    return np.column_stack([np.cross(y, z), y, z])


TILTS_DEG = (0.0, 15.0, 30.0, 45.0)
MAX_REACH_M = 0.66  # from link1: 0.06 to joint2, 0.436 to the wrist, 0.155 to the grip site (0.651), rounded up
SEEDS = (np.array([0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0]), np.array([0.0, -0.5, 0.0, 1.0, 0.0, 0.0, 0.0]),
         np.array([0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0]))
REST = np.array([0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0])


def shoulder_xy(m, d, side: str) -> np.ndarray:
    return d.body(name(f"openarm_{side}_link1")).xpos[:2].copy()


def solve_grasp(ik: ArmIK, xy, z_top: float, radial, heights=(0.10, 0.03), q0=None):
    """Joint angles for the pre-grasp and the grasp over the point xy, or None. Tries tilts and, at tilt 0, yaws.

    Returns (tilt_deg, [q for each height]) of the first frame that solves all heights in a row.
    """
    for tilt in TILTS_DEG:
        for yaw in ((0.0, np.pi / 4, np.pi / 2, -np.pi / 4) if tilt == 0.0 else (0.0,)):
            R = grasp_frame(radial, np.radians(tilt), yaw)
            for start in ((q0,) if q0 is not None else SEEDS):
                q, qs = start, []
                for h in heights:
                    q, ok = ik.solve(np.r_[xy, z_top + h], R, q, rest=REST)
                    if not ok:
                        break
                    qs.append(q)
                if len(qs) == len(heights):
                    return tilt, qs
    return None


def solve_pick(ik: ArmIK, xy, z: float, radial, back: float = 0.10, lift: float = 0.10, q0=None):
    """Joint angles of a pick at the world point (xy, z): pre-grasp, grasp, lift. Or None.

    The pre-grasp lies `back` metres behind the grasp along the approach axis, so the open fingers slide over the
    object along that axis and never come down on its top. The lift goes straight up by `lift`.
    Returns (tilt_deg, [q_pre, q_grasp, q_lift]) of the first frame and seed that solves all three.
    """
    grasp = np.r_[np.asarray(xy, float)[:2], z]
    frames = [(tilt, yaw, b) for b in (back, 0.6 * back) for tilt in TILTS_DEG
              for yaw in ((0.0, np.pi / 4, np.pi / 2, -np.pi / 4) if tilt == 0.0 else (0.0,))]
    for tilt, yaw, b in frames:  # a shorter approach (0.6 x back) only when the full one is out of reach
        R = grasp_frame(radial, np.radians(tilt), yaw)
        targets = (grasp - b * R[:, 2], grasp, grasp + [0.0, 0.0, lift])
        for start in ((q0,) if q0 is not None else SEEDS):
            q, qs = start, []
            for pos in targets:
                q, ok = ik.solve(pos, R, q, rest=REST)
                if not ok:
                    break
                qs.append(q)
            if len(qs) == 3:
                return tilt, qs
    return None


def ready_pose(ik: ArmIK, m, d, top: T.TableTop, forward, ahead: float = 0.30, over: float = 0.15) -> np.ndarray:
    """Hand `ahead` in front of its shoulder and `over` above the table top, gripper down or tilted forward."""
    xy = shoulder_xy(m, d, ik.side) + np.asarray(forward) * ahead
    plan = solve_grasp(ik, xy, top.z, forward, heights=(over,))
    if plan is None:
        raise RuntimeError(f"no ready pose for the {ik.side} arm")
    return plan[1][0]


def reach_map(m, top: T.TableTop, step: float = 0.05, heights=(0.10, 0.03)) -> ReachMap:
    """For each grid point of the table top: does an arm reach it from above (pre-grasp and grasp height)?"""
    import mujoco
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    u = np.arange(-top.half[0] + step / 2, top.half[0], step)
    v = np.arange(-top.half[1] + step / 2, top.half[1], step)
    grid = np.array([top.center + a * top.axes[0] + b * top.axes[1] for a in u for b in v])
    reach = {}
    for s in SIDES:
        ik, sh = ArmIK(m, s), shoulder_xy(m, d, s)
        # Shoulder to wrist is 0.436 m and the grip site is 0.155 m past the wrist: a point farther than
        # MAX_REACH_M (horizontal) from the shoulder cannot be reached, so the solver skips it.
        reach[s] = np.array([np.linalg.norm(xy - sh) <= MAX_REACH_M
                             and solve_grasp(ik, xy, top.z, xy - sh, heights) is not None for xy in grid])
    return ReachMap(grid, reach)
