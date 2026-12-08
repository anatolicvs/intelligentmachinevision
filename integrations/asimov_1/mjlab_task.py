"""An mjlab velocity task for Asimov 1, built from the mjlab G1 template and the Asimov manual.

Upstream publishes no training code (its README roadmap marks "Locomotion policy" as coming).
Its manual says: train "using Isaac Lab or MJLab templates". Its 25-DoF MJCF fits the mjlab G1
velocity template name for name: the sensors `imu_ang_vel`, `imu_lin_vel`, `root_angmom`, the
foot sites `left_foot`/`right_foot` and the geoms `left_foot1_collision` to `4`. The MJCF
comment says that the training code adds position actuators (`BuiltinPositionActuatorCfg`).

So this task takes the G1 flat-ground configuration of mjlab 1.6.1 and changes only:

| Item | Value | Source |
|---|---|---|
| Robot | upstream `asimov_1_25dof.xml`, read from the submodule | upstream `sim-model/` |
| Gains | kp = a w^2, kd = 2 zeta a w, w = 2 pi 10 Hz, zeta = 2 | mjlab G1 rule |
| Armature, effort limit | `armature`, `actuatorfrcrange` of each MJCF joint | upstream MJCF |
| Action scale | 0.30 * effort / stiffness | Asimov manual |
| Commands | x (-0.8, 0.8), y (-0.6, 0.6), yaw (-0.6, 0.6) m/s, rad/s | Asimov manual |
| Fall | tilt above 45 deg ends the episode | Asimov manual |

The PPO settings stay those of the G1 template. The Asimov manual lists the same ten values.
Run through `train_asimov.py`; it needs an environment with mjlab (see the Slurm script).

Attribution: this file builds on mjlab 1.6.1 (Apache-2.0, https://github.com/mujocolab/mjlab).
It imports the G1 velocity configuration of `mjlab/tasks/velocity/config/g1/` and changes the
items above. It copies no mjlab code. It reads the upstream MJCF (CERN-OHL-S-2.0) at run time.
"""

import math
from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

TASK_ID = "Mjlab-Velocity-Flat-Asimov-1"
REPO = Path(__file__).resolve().parents[2]
ASIMOV_XML = REPO / "third_party" / "asimov-1" / "sim-model" / "asimov_1_25dof" / "xml" / "asimov_1_25dof.xml"
NATURAL_FREQ = 2.0 * math.pi * 10.0  # rad/s, the mjlab G1 rule
DAMPING_RATIO = 2.0
ACTION_FACTOR = 0.30  # Asimov manual: action_scale = 0.30 * effort / stiffness
TORSO = "waist_yaw_link"
FOOT_GEOMS = tuple(f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 5))

# Knees bent a little: left hip -0.3, knee 0.6, ankle -0.3 rad keep the sole flat
# (kinematics.ik_sagittal); the right side mirrors the signs. The elbows keep their MJCF
# `ref` of +-0.785 rad; a target of 0 would swing the forearms into the body.
HOME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.61),
    joint_pos={
        "left_hip_pitch_joint": -0.3, "left_knee_joint": 0.6, "left_ankle_pitch_joint": -0.3,
        "right_hip_pitch_joint": 0.3, "right_knee_joint": -0.6, "right_ankle_pitch_joint": 0.3,
        "left_elbow_joint": 0.785398, "right_elbow_joint": -0.785398, ".*": 0.0,
    },
    joint_vel={".*": 0.0},
)


def get_spec():
    """The upstream MJCF without its floor, lights and skybox (the mjlab scene has its own)."""
    spec = mujoco.MjSpec.from_file(str(ASIMOV_XML))
    for geom in list(spec.worldbody.geoms):
        spec.delete(geom)
    for light in list(spec.worldbody.lights):
        spec.delete(light)
    for tex in list(spec.textures):
        if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            spec.delete(tex)
    return spec


def joint_constants():
    """Armature and torque limit of each hinge joint, read from the upstream MJCF."""
    m = mujoco.MjModel.from_xml_path(str(ASIMOV_XML))
    out = {}
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            out[m.joint(j).name] = (float(m.dof_armature[m.jnt_dofadr[j]]), float(m.jnt_actfrcrange[j, 1]))
    return out


def actuators():
    """One position actuator per joint, gains from the armature (mjlab G1 rule)."""
    cfgs = []
    for name, (arm, effort) in joint_constants().items():
        cfgs.append(BuiltinPositionActuatorCfg(
            target_names_expr=(name,),
            stiffness=arm * NATURAL_FREQ ** 2,
            damping=2.0 * DAMPING_RATIO * arm * NATURAL_FREQ,
            effort_limit=effort,
            armature=arm,
        ))
    return tuple(cfgs)


def action_scale():
    return {a.target_names_expr[0]: ACTION_FACTOR * a.effort_limit / a.stiffness for a in actuators()}


def robot_cfg():
    return EntityCfg(
        init_state=HOME,
        collisions=(),  # keep the collision geoms and foot friction of the upstream MJCF
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(actuators=actuators(), soft_joint_pos_limit_factor=0.9),
    )


POSE_STD_WALK = {
    r".*hip_pitch.*": 0.3, r".*hip_roll.*": 0.15, r".*hip_yaw.*": 0.15, r".*knee.*": 0.35,
    r".*ankle_pitch.*": 0.25, r".*ankle_roll.*": 0.1, r".*waist_yaw.*": 0.2, r".*neck.*": 0.1,
    r".*shoulder_pitch.*": 0.15, r".*shoulder_roll.*": 0.15, r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.15, r".*wrist.*": 0.3,
}


def asimov_flat_env_cfg(play=False) -> ManagerBasedRlEnvCfg:
    cfg = unitree_g1_flat_env_cfg(play=play)
    cfg.scene.entities = {"robot": robot_cfg()}

    sensors = []
    for s in cfg.scene.sensors or ():
        if s.name == "self_collision":
            s = ContactSensorCfg(
                name="self_collision",
                primary=ContactMatch(mode="subtree", pattern="pelvis_link", entity="robot"),
                secondary=ContactMatch(mode="subtree", pattern="pelvis_link", entity="robot"),
                fields=("found", "force"), reduce="none", num_slots=1, history_length=4)
        sensors.append(s)
    cfg.scene.sensors = tuple(sensors)

    action = cfg.actions["joint_pos"]
    assert isinstance(action, JointPositionActionCfg)
    action.scale = action_scale()
    cfg.viewer.body_name = TORSO

    twist = cfg.commands["twist"]
    assert isinstance(twist, UniformVelocityCommandCfg)
    twist.ranges.lin_vel_x = (-0.8, 0.8)
    twist.ranges.lin_vel_y = (-0.6, 0.6)
    twist.ranges.ang_vel_z = (-0.6, 0.6)
    twist.viz.z_offset = 1.3
    cfg.curriculum.pop("command_vel", None)  # keep the envelope of the manual

    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
    cfg.events["base_com"].params["asset_cfg"].body_names = (TORSO,)
    cfg.rewards["upright"].params["asset_cfg"].body_names = (TORSO,)
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (TORSO,)
    cfg.rewards["pose"].params["std_walking"] = dict(POSE_STD_WALK)
    cfg.rewards["pose"].params["std_running"] = {k: 1.5 * v for k, v in POSE_STD_WALK.items()}
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(45.0)
    return cfg


def asimov_ppo_cfg():
    cfg = unitree_g1_ppo_runner_cfg()
    cfg.experiment_name = "asimov_1_velocity"
    return cfg


register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=asimov_flat_env_cfg(),
    play_env_cfg=asimov_flat_env_cfg(play=True),
    rl_cfg=asimov_ppo_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)
