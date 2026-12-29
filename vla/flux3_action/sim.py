# SPDX-License-Identifier: Apache-2.0
"""A Franka Panda tabletop task in the DROID observation and action contract.

The scene: the Panda arm with the Franka hand (MuJoCo Menagerie), a table, an open bowl and two cubes
(red, green). The instruction names one cube; the task is to put that cube in the bowl.

Observation: three RGB cameras at 360 x 640 (wrist, left and right exterior) and an 8-dim state
(7 joint positions in rad, gripper closed fraction in [0, 1]). Action: 8 values (7 absolute joint
position targets in rad, gripper closed-fraction command). One step holds the action for 1/15 s.

The scripted expert plans top-down grasps with damped least-squares IK on a gripper-center site and
interpolates the joint targets with a minimum-jerk profile. It starts from any current state.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

import mujoco
import numpy as np

from vla.flux3_action import pins

TASKS = {"red": "put the red cube in the bowl", "green": "put the green cube in the bowl"}
FPS = 15
N_SUBSTEPS = 68  # physics steps per control step (0.98 ms); a coarser step lets a held cube creep on the finger pads
TIMESTEP = 1.0 / (FPS * N_SUBSTEPS)
IMG_H, IMG_W = pins.CAMERA_HW
CAMERAS = ("wrist", "left", "right")
JOINT_NAMES = tuple(f"joint_{i}" for i in range(7)) + ("gripper",)
PANDA_DIR = pins.ROOT / "menagerie" / "franka_emika_panda"

HOME = np.array([0.0, -np.pi / 5, 0.0, -4 * np.pi / 5, 0.0, 3 * np.pi / 5, np.pi / 4])
FINGER_OPEN = 0.04  # m, travel of one finger
OPEN_CTRL = 255.0  # finger actuator ctrl of the open hand (menagerie ctrlrange 0..255)
FINGER_KP, FINGER_KV = 400.0, 20.0  # N/m, N s/m of the finger servo (tendon of both fingers)
GRIP_SITE_Z = 0.1034  # m, gripper center below the hand frame (Franka TCP)

CUBE_HALF = 0.0225  # m, 4.5 cm cubes
CUBE_MASS = 0.05  # kg
BOWL_R_IN, BOWL_WALL, BOWL_H, BOWL_BASE = 0.07, 0.01, 0.05, 0.008  # m
BOWL_R_OUT = BOWL_R_IN + BOWL_WALL
WORKSPACE_X, WORKSPACE_Y = (0.36, 0.64), (-0.24, 0.24)  # m, sampling box of object centers
MIN_CUBE_BOWL, MIN_CUBE_CUBE = 0.15, 0.10  # m, minimal center distances

# exterior cameras in front of the robot, left and right of the workspace, looking down at it; every object
# center of the sampling box and the carry height stay at least 25 px inside both images
EXTERIOR_CAMERAS = {"left": (1.0, 0.55, 0.5), "right": (1.0, -0.55, 0.5)}
EXTERIOR_LOOK_AT = (0.48, 0.0, 0.10)
EXTERIOR_FOVY = 45.0  # deg, vertical
# wrist camera in the hand frame: beside the fingers, tilted toward them so the fingertips show at the bottom
WRIST_POS = (0.075, 0.0, 0.02)
WRIST_TILT_DEG = 15.0
WRIST_FOVY = 68.0


def _look_at_quat(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Quaternion of a MuJoCo camera at pos that looks at target (camera looks along its -z)."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, -f]).ravel())
    return q


def build_spec() -> mujoco.MjSpec:
    """The scene as an MjSpec: the menagerie panda.xml plus table, bowl, cubes, cameras and lights."""
    spec = mujoco.MjSpec.from_file(str(PANDA_DIR / "panda.xml"))
    spec.modelname = "flux3_franka_bowl"
    spec.option.timestep = TIMESTEP
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.visual.global_.offwidth = 2 * IMG_W
    spec.visual.global_.offheight = 2 * IMG_H
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.quality.shadowsize = 4096

    # gravity compensation of the arm and hand, as the Franka controller does
    for name in ("link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand", "left_finger",
                 "right_finger"):
        spec.body(name).gravcomp = 1.0
    spec.body("hand").add_site(name="grip", pos=[0.0, 0.0, GRIP_SITE_Z], size=[0.004, 0, 0], rgba=[1, 1, 0, 0],
                               group=4)
    # finger servo: same ctrl range (0..255 -> 0..0.04 m), stiffer than the menagerie kp = 100 N/m so that
    # the hand squeezes a 4.5 cm cube with about 9 N instead of 2 N
    fingers = spec.actuator("actuator8")
    fingers.gainprm[0] = FINGER_KP * FINGER_OPEN / OPEN_CTRL
    fingers.biasprm[1] = -FINGER_KP
    fingers.biasprm[2] = -FINGER_KV

    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.75, 0.78, 0.82], rgb2=[0.35, 0.37, 0.40], width=512, height=3072)
    spec.add_texture(name="floor", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.42, 0.42, 0.44], rgb2=[0.36, 0.36, 0.38], width=300, height=300)
    spec.add_texture(name="wood", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                     rgb1=[0.66, 0.52, 0.37], rgb2=[0.60, 0.46, 0.32], mark=mujoco.mjtMark.mjMARK_RANDOM,
                     markrgb=[0.56, 0.43, 0.30], random=0.3, width=512, height=512)
    spec.add_material(name="floor", textures=["", "floor"], texrepeat=[8, 8], texuniform=True, reflectance=0.05)
    spec.add_material(name="table", textures=["", "wood"], texrepeat=[2, 2], texuniform=True, specular=0.2)
    spec.add_material(name="bowl", rgba=[0.72, 0.80, 0.92, 1], specular=0.4, shininess=0.6)
    spec.add_material(name="cube_red", rgba=[0.85, 0.08, 0.08, 1], specular=0.3)
    spec.add_material(name="cube_green", rgba=[0.10, 0.65, 0.15, 1], specular=0.3)
    spec.add_material(name="leg", rgba=[0.25, 0.25, 0.27, 1])

    world = spec.worldbody
    world.add_light(name="top", pos=[0.4, 0.0, 2.0], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                    diffuse=[0.55, 0.55, 0.55], specular=[0.1, 0.1, 0.1], castshadow=True)
    world.add_light(name="fill", pos=[1.5, 0.0, 1.2], dir=[-1, 0, -0.6], diffuse=[0.25, 0.25, 0.25],
                    specular=[0, 0, 0], castshadow=False)
    floor_z = -0.76
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], pos=[0, 0, floor_z],
                   material="floor")
    # table top at z = 0, the robot base stands on it
    tx, ty, tz = (-0.30, 1.05), (-0.75, 0.75), 0.03
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, material="table",
                   size=[(tx[1] - tx[0]) / 2, (ty[1] - ty[0]) / 2, tz / 2],
                   pos=[(tx[0] + tx[1]) / 2, 0.0, -tz / 2])
    for lx in (tx[0] + 0.05, tx[1] - 0.05):
        for ly in (ty[0] + 0.05, ty[1] - 0.05):
            world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.025, 0.025, (-floor_z - tz) / 2],
                           pos=[lx, ly, (floor_z - tz) / 2], material="leg", contype=0, conaffinity=0)

    # the bowl: a base plate and a ring of wall boxes on a mocap body (placed at reset)
    bowl = world.add_body(name="bowl", mocap=True)
    bowl.add_geom(name="bowl_base", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[BOWL_R_OUT, BOWL_BASE / 2, 0],
                  pos=[0, 0, BOWL_BASE / 2], material="bowl")
    n_wall = 20
    r_mid = BOWL_R_IN + BOWL_WALL / 2
    half_len = r_mid * np.tan(np.pi / n_wall) + 0.002
    for k in range(n_wall):
        a = 2 * np.pi * k / n_wall
        bowl.add_geom(name=f"bowl_wall{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[BOWL_WALL / 2, half_len, BOWL_H / 2],
                      pos=[r_mid * np.cos(a), r_mid * np.sin(a), BOWL_H / 2],
                      quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)], material="bowl")

    for color in ("red", "green"):
        cube = world.add_body(name=f"{color}_cube", pos=[0.5, 0.0, CUBE_HALF])
        cube.add_freejoint(name=f"{color}_cube")
        cube.add_geom(name=f"{color}_cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3, mass=CUBE_MASS,
                      material=f"cube_{color}", friction=[1.2, 0.01, 0.001], condim=4,
                      solref=[0.004, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2.0])

    # exterior cameras on both sides of the table (DROID: two side cameras); fovy of a ZED 2 at 16:9
    for name, pos in EXTERIOR_CAMERAS.items():
        world.add_camera(name=name, pos=list(pos), quat=list(_look_at_quat(pos, EXTERIOR_LOOK_AT)),
                         fovy=EXTERIOR_FOVY)
    # wrist camera on the hand, beside the fingers, looking along them toward the fingertips
    wpos = np.array(WRIST_POS)
    tilt = np.deg2rad(WRIST_TILT_DEG)
    fwd = np.array([-np.sin(tilt), 0.0, np.cos(tilt)])
    spec.body("hand").add_camera(name="wrist", pos=list(wpos), quat=list(_look_at_quat(wpos, wpos + fwd, (1, 0, 0))),
                                 fovy=WRIST_FOVY)
    return spec


@lru_cache(maxsize=1)
def build_model() -> mujoco.MjModel:
    """The compiled scene, built once per process."""
    return build_spec().compile()


def sample_layout(seed: int) -> dict:
    """Positions (x, y) and yaws of both cubes and the bowl center, a pure function of the seed."""
    rng = np.random.default_rng(seed)
    for _ in range(10_000):
        xy = rng.uniform([WORKSPACE_X[0], WORKSPACE_Y[0]], [WORKSPACE_X[1], WORKSPACE_Y[1]], size=(3, 2))
        bowl, red, green = xy
        if (np.linalg.norm(red - bowl) >= MIN_CUBE_BOWL and np.linalg.norm(green - bowl) >= MIN_CUBE_BOWL
                and np.linalg.norm(red - green) >= MIN_CUBE_CUBE):
            yaw = rng.uniform(-np.pi / 4, np.pi / 4, size=2)
            return {"bowl": bowl, "red": red, "green": green, "red_yaw": yaw[0], "green_yaw": yaw[1]}
    raise RuntimeError(f"no layout found for seed {seed}")


_RENDERERS: dict[int, mujoco.Renderer] = {}


def _renderer(model: mujoco.MjModel) -> mujoco.Renderer:
    """One offscreen renderer per model and process, created on the first rendered observation."""
    if id(model) not in _RENDERERS:
        _RENDERERS[id(model)] = mujoco.Renderer(model, height=IMG_H, width=IMG_W)
    return _RENDERERS[id(model)]


class FrankaBowlEnv:
    """Put the named cube in the bowl. Deterministic: the seed fixes the layout and the initial state."""

    def __init__(self, task: str, seed: int, max_steps: int = 300, render: bool = True):
        if task not in TASKS:
            raise ValueError(f"task must be one of {sorted(TASKS)}, got {task!r}")
        self.task, self.seed, self.max_steps, self.render = task, int(seed), int(max_steps), bool(render)
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self._arm_qadr = np.array([m.jnt_qposadr[m.joint(f"joint{i}").id] for i in range(1, 8)])
        self._arm_dadr = np.array([m.jnt_dofadr[m.joint(f"joint{i}").id] for i in range(1, 8)])
        self._finger_qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in ("finger_joint1", "finger_joint2")])
        self.joint_low = np.array([m.jnt_range[m.joint(f"joint{i}").id, 0] for i in range(1, 8)])
        self.joint_high = np.array([m.jnt_range[m.joint(f"joint{i}").id, 1] for i in range(1, 8)])
        self._cube_qadr = {c: m.jnt_qposadr[m.joint(f"{c}_cube").id] for c in ("red", "green")}
        self._cube_dadr = {c: m.jnt_dofadr[m.joint(f"{c}_cube").id] for c in ("red", "green")}
        self._cube_geom = {c: m.geom(f"{c}_cube").id for c in ("red", "green")}
        self._bowl_mocap = m.body_mocapid[m.body("bowl").id]
        self.grip_site = m.site("grip").id
        fingers = {m.body("left_finger").id: 0, m.body("right_finger").id: 1}
        self._finger_geoms = {g: fingers[m.geom_bodyid[g]] for g in range(m.ngeom)
                              if m.geom_bodyid[g] in fingers and (m.geom_contype[g] or m.geom_conaffinity[g])}
        self._cam_ids = {c: m.camera(c).id for c in CAMERAS}
        self.t = 0
        self.layout: dict = {}
        self.reset()

    @property
    def instruction(self) -> str:
        return TASKS[self.task]

    # -- simulation -------------------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> dict:
        """Place the robot at HOME and the objects from the seed; return the first observation."""
        if seed is not None:
            self.seed = int(seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self.layout = sample_layout(self.seed)
        d.qpos[self._arm_qadr] = HOME
        d.qpos[self._finger_qadr] = FINGER_OPEN
        for c in ("red", "green"):
            a = self._cube_qadr[c]
            yaw = self.layout[f"{c}_yaw"]
            d.qpos[a:a + 3] = [*self.layout[c], CUBE_HALF]
            d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.mocap_pos[self._bowl_mocap] = [*self.layout["bowl"], 0.0]
        d.ctrl[:7] = HOME
        d.ctrl[7] = OPEN_CTRL
        mujoco.mj_forward(m, d)
        mujoco.mj_step(m, d, nstep=N_SUBSTEPS)  # let the cubes settle on the table
        self.t = 0
        return self.observe()

    def step(self, action: np.ndarray) -> tuple[dict, bool]:
        """Hold the clipped joint targets and the gripper command for 1/FPS s; return (obs, done)."""
        a = np.asarray(action, dtype=np.float64).reshape(8)
        d = self.data
        d.ctrl[:7] = np.clip(a[:7], self.joint_low, self.joint_high)
        d.ctrl[7] = (1.0 - np.clip(a[7], 0.0, 1.0)) * OPEN_CTRL
        mujoco.mj_step(self.model, d, nstep=N_SUBSTEPS)
        self.t += 1
        done = self.success() or self.t >= self.max_steps
        return self.observe(), done

    def state(self) -> np.ndarray:
        """7 arm joint positions (rad) and the gripper closed fraction (0 open, 1 closed), float32."""
        d = self.data
        frac = 1.0 - d.qpos[self._finger_qadr].sum() / (2 * FINGER_OPEN)
        return np.append(d.qpos[self._arm_qadr], np.clip(frac, 0.0, 1.0)).astype(np.float32)

    def observe(self) -> dict:
        obs = {"state": self.state()}
        if self.render:
            r = _renderer(self.model)
            for c in CAMERAS:
                r.update_scene(self.data, camera=self._cam_ids[c])
                obs[c] = r.render().copy()
        return obs

    def snapshot(self) -> tuple[np.ndarray, int]:
        """Full physics state and step count, for restore()."""
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        s = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, s, spec)
        return s, self.t

    def restore(self, snap: tuple[np.ndarray, int]) -> dict:
        s, self.t = snap
        mujoco.mj_setState(self.model, self.data, s, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    # -- task -------------------------------------------------------------------------------------
    def cube_pose(self, color: str | None = None) -> tuple[np.ndarray, float]:
        """Position (3,) and yaw (rad) of a cube, the target cube by default."""
        a = self._cube_qadr[color or self.task]
        q = self.data.qpos[a + 3:a + 7]
        yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        return self.data.qpos[a:a + 3].copy(), float(yaw)

    @property
    def bowl_pos(self) -> np.ndarray:
        return self.data.mocap_pos[self._bowl_mocap].copy()

    def grip_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.grip_site].copy()

    def finger_contacts(self, color: str | None = None) -> set[int]:
        """Fingers (0 left, 1 right) that touch the cube."""
        g = self._cube_geom[color or self.task]
        d = self.data
        out = set()
        for i in range(d.ncon):
            g1, g2 = d.contact.geom1[i], d.contact.geom2[i]
            if g1 == g and g2 in self._finger_geoms:
                out.add(self._finger_geoms[g2])
            elif g2 == g and g1 in self._finger_geoms:
                out.add(self._finger_geoms[g1])
        return out

    def holding(self, color: str | None = None) -> bool:
        """Both fingers touch the cube and it is off the table."""
        p, _ = self.cube_pose(color)
        return len(self.finger_contacts(color)) == 2 and p[2] > CUBE_HALF + 0.01

    def in_bowl(self, color: str | None = None) -> bool:
        p, _ = self.cube_pose(color)
        b = self.bowl_pos
        return bool(np.linalg.norm(p[:2] - b[:2]) < BOWL_R_IN and p[2] < BOWL_H)

    def success(self) -> bool:
        """Target cube inside the bowl, at rest, and no finger touches it."""
        dadr = self._cube_dadr[self.task]
        v = self.data.qvel[dadr:dadr + 6]
        resting = np.linalg.norm(v[:3]) < 0.02 and np.linalg.norm(v[3:]) < 0.5
        return bool(self.in_bowl() and resting and not self.finger_contacts())


# -- scripted expert ------------------------------------------------------------------------------
def _min_jerk(n: int) -> np.ndarray:
    tau = np.arange(1, n + 1) / n
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def _yaw_rot(yaw: float) -> np.ndarray:
    """Hand orientation that points the fingers down with the finger axis at yaw (columns x, y, z)."""
    y = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([np.cross(y, z), y, z])


class ScriptedExpert:
    """Top-down pick and place from the current state of an env.

    act() returns the next 8-dim action. The plan: (raise and open), approach above the cube, descend,
    close, lift, move over the bowl, lower, open, retreat. Waypoints come from damped least-squares IK on
    the gripper-center site; joint targets follow a minimum-jerk profile between waypoints. After the lift
    the expert checks the grasp and replans on a miss; it also replans whenever its plan runs out.
    noise in [0, 1] scales seeded perturbations of waypoints and durations (0: no perturbation).
    """

    APPROACH_DZ = 0.12  # m, pre-grasp height above the cube center
    CARRY_Z = 0.22  # m, gripper-center height of lift and transport
    RELEASE_Z = 0.12  # m, gripper-center height of the release over the bowl
    RETREAT_Z = 0.26
    V_LIN, V_SLOW, V_JOINT = 0.30, 0.15, 1.0  # m/s, m/s, rad/s

    def __init__(self, env: FrankaBowlEnv, noise: float = 0.0, seed: int | None = None):
        self.env, self.noise = env, float(noise)
        self.rng = np.random.default_rng([env.seed if seed is None else seed, 7])
        m = env.model
        self._ik_data = mujoco.MjData(m)
        self._jacp, self._jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self._queue: list = []
        self.replans = 0
        _, home_rot = self.fk(HOME)
        self.home_yaw = float(np.arctan2(home_rot[1, 1], home_rot[0, 1]))

    # -- kinematics -------------------------------------------------------------------------------
    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self._ik_data
        d.qpos[self.env._arm_qadr] = q
        mujoco.mj_kinematics(self.env.model, d)
        return d.site_xpos[self.env.grip_site].copy(), d.site_xmat[self.env.grip_site].reshape(3, 3).copy()

    def ik(self, pos: np.ndarray, rot: np.ndarray, q0: np.ndarray, iters: int = 300) -> np.ndarray:
        """Damped least squares on position and orientation, null-space pull toward HOME."""
        m, d, env = self.env.model, self._ik_data, self.env
        q = q0.copy()
        lam2, dadr = 1e-4, env._arm_dadr
        for _ in range(iters):
            d.qpos[env._arm_qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p = d.site_xpos[env.grip_site]
            r = d.site_xmat[env.grip_site].reshape(3, 3)
            e = np.concatenate([pos - p, 0.5 * sum(np.cross(r[:, k], rot[:, k]) for k in range(3))])
            if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 2e-3:
                break
            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, env.grip_site)
            jac = np.vstack([self._jacp[:, dadr], self._jacr[:, dadr]])
            jjt_inv = np.linalg.inv(jac @ jac.T + lam2 * np.eye(6))
            dq = jac.T @ jjt_inv @ e
            dq += (np.eye(7) - jac.T @ jjt_inv @ jac) @ (0.1 * (HOME - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), env.joint_low + 1e-3, env.joint_high - 1e-3)
        return q

    # -- planning ---------------------------------------------------------------------------------
    def _jitter(self, scale: float, size=None):
        return self.rng.normal(0.0, scale * self.noise, size=size) if self.noise > 0 else np.zeros(size or ())

    def _segment(self, q_a, g_a, pos, rot, g_b, v_lin, min_steps=4, ramp=None, straight=False):
        """Actions from (q_a, g_a) to the IK solution at pos/rot with gripper g_b; returns (actions, q_b).

        straight=False: minimum-jerk interpolation in joint space between the two IK solutions.
        straight=True: the gripper center follows the straight line with minimum-jerk timing (IK per step).
        """
        q_b = self.ik(pos, rot, q_a)
        p_a, _ = self.fk(q_a)
        n = max(min_steps, int(np.ceil(FPS * max(np.linalg.norm(pos - p_a) / v_lin,
                                                  np.abs(q_b - q_a).max() / self.V_JOINT))))
        if self.noise > 0:
            n = max(min_steps, int(round(n * self.rng.uniform(1 - 0.15 * self.noise, 1 + 0.3 * self.noise))))
        s = _min_jerk(n)
        g_s = g_a + np.minimum(np.arange(1, n + 1) / (ramp or n), 1.0) * (g_b - g_a)
        if not straight:
            return [np.append(q_a + si * (q_b - q_a), gi) for si, gi in zip(s, g_s)], q_b
        acts, q = [], q_a
        for si, gi in zip(s, g_s):
            q = self.ik(p_a + si * (pos - p_a), rot, q)
            acts.append(np.append(q, gi))
        return acts, q

    def _hold(self, q, g_a, g_b, n, ramp):
        return [np.append(q, g_a + min((k + 1) / ramp, 1.0) * (g_b - g_a)) for k in range(n)]

    def plan(self) -> None:
        """Replace the queue with a plan from the current state of the env."""
        env = self.env
        st = env.state().astype(np.float64)
        q, g = st[:7], float(st[7])
        cube, cube_yaw = env.cube_pose()
        bowl = env.bowl_pos
        grip = env.grip_pos()
        # finger axis along a cube face normal, the one closest to the home yaw
        k = np.round((self.home_yaw - cube_yaw) / (np.pi / 2))
        yaw = cube_yaw + k * np.pi / 2 + self._jitter(0.05)
        rot = _yaw_rot(yaw)
        acts: list = []
        if env.holding():
            g = 1.0
        else:
            if g > 0.1 or grip[2] < cube[2] + 0.06:
                up = np.array([grip[0], grip[1], max(grip[2] + 0.05, self.CARRY_Z)])
                a, q = self._segment(q, g, up, rot, 0.0, self.V_LIN, ramp=4)
                acts += a
                g = 0.0
            above = cube + np.array([0, 0, self.APPROACH_DZ]) + np.append(self._jitter(0.01, 2), self._jitter(0.02))
            a, q = self._segment(q, g, above, rot, 0.0, self.V_LIN, min_steps=8)
            acts += a
            grasp = cube + np.append(np.clip(self._jitter(0.003, 2), -0.006, 0.006), 0.0)
            a, q = self._segment(q, 0.0, grasp, rot, 0.0, self.V_SLOW, min_steps=6, straight=True)
            acts += a
            acts += self._hold(q, 0.0, 1.0, 10, ramp=5)
            g = 1.0
        p, _ = self.fk(q)
        lift = np.array([p[0], p[1], self.CARRY_Z])
        a, q = self._segment(q, g, lift, rot, 1.0, self.V_SLOW, min_steps=6, straight=True)
        acts += a + ["check_grasp"]
        over = np.array([bowl[0], bowl[1], self.CARRY_Z]) + np.append(self._jitter(0.008, 2), self._jitter(0.02))
        a, q = self._segment(q, 1.0, over, rot, 1.0, self.V_LIN, min_steps=8)
        acts += a
        low = np.array([over[0], over[1], self.RELEASE_Z + self._jitter(0.01)])
        a, q = self._segment(q, 1.0, low, rot, 1.0, self.V_SLOW, min_steps=5, straight=True)
        acts += a
        acts += self._hold(q, 1.0, 0.0, 8, ramp=3)
        a, q = self._segment(q, 0.0, np.array([low[0], low[1], self.RETREAT_Z]), rot, 0.0, self.V_LIN, min_steps=6,
                             straight=True)
        acts += a
        self._queue = acts

    def act(self) -> np.ndarray:
        """The next action (float32, shape (8,))."""
        while True:
            if not self._queue:
                self.plan()
                self.replans += 1
            item = self._queue.pop(0)
            if isinstance(item, str):
                if item == "check_grasp" and not self.env.holding():
                    self._queue = []
                continue
            return item.astype(np.float32)


def expert_actions(env: FrankaBowlEnv, noise: float = 0.0, seed: int | None = None) -> Iterator[np.ndarray]:
    """Generator form of ScriptedExpert: yields the next action for the current env state, forever."""
    expert = ScriptedExpert(env, noise=noise, seed=seed)
    while True:
        yield expert.act()


def run_expert(env: FrankaBowlEnv, noise: float = 0.0, seed: int | None = None,
               reset: bool = True) -> tuple[list[np.ndarray], list[dict], bool]:
    """Roll out the expert until done; returns (actions, observations before each action, success).

    reset=False continues from the current state of env, for example after a failed policy rollout.
    """
    obs = env.reset() if reset else env.observe()
    expert = ScriptedExpert(env, noise=noise, seed=seed)
    actions, observations = [], []
    done = env.success() or env.t >= env.max_steps
    while not done:
        a = expert.act()
        actions.append(a)
        observations.append(obs)
        obs, done = env.step(a)
    return actions, observations, env.success()
