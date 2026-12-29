"""MJX training task: the G1 with hands walks on velocity commands while the arms move on their own.

The class extends the G1 joystick task of MuJoCo Playground (rss2025/mujoco_playground/_src/
locomotion/g1/joystick.py, Apache-2.0). It keeps the reward terms except collision, and most weights. Changes:
- Model: model.build_model() (menagerie G1 with hands, 43 actuators), not the 29-joint Playground file.
- Action: 15 targets for legs and waist. Arms and fingers follow random smooth targets
  (arms.py has the same rule in NumPy), so the walking policy learns to carry any arm motion.
- Payload: 0 to 0.5 kg at one palm, as a gravity force with its torque (xfrc_applied); a new
  payload every 5 to 15 s (also none), as when the robot picks up or puts down an object.
- Commands for indoor walking (layout.CMD_LOW/HIGH), with "stand still" as a mode: the gait
  clock holds both feet down and the reward asks for the default leg pose.
- The pose, hip and knee terms use only the policy joints (the hip term without the shape bug
  that the upstream code documents in _cost_joint_deviation_hip).
- Termination also when the pelvis drops below 0.4 m or the torso tilts more than 72 degrees.
"""
from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jp
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math

from mujoco_playground._src import gait
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.g1 import joystick

from . import arms as A
from . import layout as L
from . import model as M

GRAVITY = 9.81


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=L.CTRL_DT,
        sim_dt=L.SIM_DT,
        episode_length=1000,
        action_repeat=1,
        action_scale=L.ACTION_SCALE,
        soft_joint_pos_limit_factor=0.95,
        impl="jax",
        naconmax=16 * 8192,
        njmax=49 * 2 + 16 * 4,
        noise_config=config_dict.create(
            level=1.0,
            scales=config_dict.create(**L.OBS_NOISE),
        ),
        reward_config=config_dict.create(
            scales=config_dict.create(
                tracking_lin_vel=1.0, tracking_ang_vel=0.75,          # upstream
                ang_vel_xy=-0.15, orientation=-2.0,                    # upstream
                action_rate=-0.01,                                     # upstream 0: smoother targets for sim2sim
                feet_air_time=2.0, feet_slip=-0.25, feet_phase=1.0,    # upstream
                stand_still=-1.0, termination=-100.0,                  # upstream
                contact_force=-0.01,                                   # upstream
                joint_deviation_knee=-0.1, joint_deviation_hip=-0.5,  # hip: upstream -0.25 with a 2x to 4x shape bug
                dof_pos_limits=-1.0, pose=-0.1,                        # upstream
            ),
            tracking_sigma=0.25,
            max_foot_height=0.15,
            max_contact_force=500.0,
        ),
        push_config=config_dict.create(enable=True, interval_range=[5.0, 10.0], magnitude_range=[0.1, 1.5]),
        command_config=config_dict.create(
            low=L.CMD_LOW.tolist(), high=L.CMD_HIGH.tolist(), p_stand=0.2, p_zero_vy=0.3, p_zero_yaw=0.3,
            resample_s=[3.0, 8.0],
        ),
        arm_config=config_dict.create(segment_s=list(A.SEGMENT_S), p_default=A.P_DEFAULT, range_shrink=A.RANGE_SHRINK),
        payload_config=config_dict.create(max_kg=0.5, p_none=0.3, resample_s=[5.0, 15.0]),
        min_base_height=0.4,
        min_torso_up=0.3,
    )


class G1LocoEnv(joystick.Joystick):
    """Velocity tracking for legs and waist; arms, fingers and payload are disturbances."""

    def __init__(self, config: config_dict.ConfigDict | None = None,
                 config_overrides: dict[str, Any] | None = None):
        mjx_env.MjxEnv.__init__(self, config or default_config(), config_overrides)
        self._mj_model = M.build_model()
        self._mj_model.opt.timestep = self.sim_dt
        self._mjx_model = mjx_env.put_model(self._mj_model, impl=self._config.impl)
        self._xml_path = "real2sim2real/robots/g1_loco/model.py"
        self._post_init()

    # ------------------------------------------------------------------ setup
    def _post_init(self) -> None:
        m = self._mj_model
        ix = M.Index(m)
        self._ix = ix
        key = m.key("knees_bent")
        self._init_q = jp.array(key.qpos)
        self._init_ctrl = jp.array(key.ctrl)
        self._q_pol, self._v_pol, self._a_pol = jp.array(ix.q_pol), jp.array(ix.v_pol), jp.array(ix.a_pol)
        self._q_arm, self._v_arm, self._a_arm = jp.array(ix.q_arm), jp.array(ix.v_arm), jp.array(ix.a_arm)
        self._q_hand, self._a_hand = jp.array(ix.q_hand), jp.array(ix.a_hand)
        self._q_body = jp.concatenate([self._q_pol, self._q_arm])
        self._v_body = jp.concatenate([self._v_pol, self._v_arm])
        self._default_pose = jp.array(ix.default_pol)        # used by inherited helpers
        self._default_arm = jp.array(ix.default_arm)
        self._default_hand = jp.array(ix.default_hand)
        lo, hi = ix.pol_range.T
        c, r = (lo + hi) / 2, hi - lo
        f = self._config.soft_joint_pos_limit_factor
        self._soft_lowers, self._soft_uppers = jp.array(c - 0.5 * r * f), jp.array(c + 0.5 * r * f)
        shrink = self._config.arm_config.range_shrink
        self._arm_lim = jp.array(A.soft_range(ix.arm_range, shrink))
        self._hand_lim = jp.array(A.soft_range(ix.hand_range, shrink))
        names = list(L.POLICY_JOINTS)
        self._hip_idx = jp.array([names.index(f"{s}_hip_{j}_joint") for s in L.SIDES for j in ("roll", "yaw")])
        self._knee_idx = jp.array([names.index(f"{s}_knee_joint") for s in L.SIDES])
        # Weights of the pose term (hip pitch and knee free to move). Upstream lists them but does not apply them.
        self._weights = jp.array([0.01, 1.0, 1.0, 0.01, 1.0, 1.0] * 2 + [1.0, 1.0, 1.0])
        self._feet_site_id = np.array(ix.feet_sites)
        self._palm_site_id = np.array(ix.palm_sites)
        self._hand_body_id = np.array(ix.hand_bodies)
        self._pelvis_imu_site_id = ix.pelvis_imu
        self._sensor_adr = {m.sensor(i).name: int(m.sensor_adr[i]) for i in range(m.nsensor)}
        adr = []
        for s in L.SIDES:
            a0 = self._sensor_adr[f"{s}_foot_global_linvel"]
            adr.append(list(range(a0, a0 + 3)))
        self._foot_linvel_sensor_adr = jp.array(adr)

    @property
    def action_size(self) -> int:
        return len(L.POLICY_JOINTS)

    def _found(self, data: mjx.Data, name: str) -> jax.Array:
        return data.sensordata[self._sensor_adr[name]] > 0

    # ------------------------------------------------------------- sampling
    def sample_command(self, rng: jax.Array) -> jax.Array:
        cc = self._config.command_config
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        c = jax.random.uniform(k1, (3,), minval=jp.array(cc.low), maxval=jp.array(cc.high))
        c = c.at[1].multiply(jax.random.uniform(k2) >= cc.p_zero_vy)
        c = c.at[2].multiply(jax.random.uniform(k3) >= cc.p_zero_yaw)
        stand = (jax.random.uniform(k4) < cc.p_stand) | (jp.linalg.norm(c) < L.STAND_EPS)
        return jp.where(stand, jp.zeros(3), c)

    def _sample_goal(self, rng, default, lim):
        k1, k2, k3 = jax.random.split(rng, 3)
        u = jax.random.uniform(k1, default.shape, minval=lim[:, 0], maxval=lim[:, 1])
        amp = jp.repeat(jax.random.uniform(k2, (2,)), default.shape[0] // 2)
        goal = default + amp * (u - default)
        return jp.where(jax.random.uniform(k3) < self._config.arm_config.p_default, default, goal)

    def _sample_T(self, rng):
        lo, hi = self._config.arm_config.segment_s
        return jax.random.uniform(rng, minval=lo, maxval=hi)

    def _sample_payload(self, rng):
        pc = self._config.payload_config
        k1, k2, k3 = jax.random.split(rng, 3)
        kg = jax.random.uniform(k1, minval=0.0, maxval=pc.max_kg) * (jax.random.uniform(k2) >= pc.p_none)
        side = jax.random.bernoulli(k3)
        return jp.where(side, jp.array([0.0, 1.0]), jp.array([1.0, 0.0])) * kg

    def _timer(self, rng, lo_hi):
        return jp.round(jax.random.uniform(rng, minval=lo_hi[0], maxval=lo_hi[1]) / self.dt).astype(jp.int32)

    @staticmethod
    def _seg_target(seg):
        s = jp.clip(seg["t"] / seg["T"], 0.0, 1.0)
        return seg["start"] + (seg["goal"] - seg["start"]) * s * s * (3.0 - 2.0 * s)

    def _seg_advance(self, seg, rng, default, lim):
        t = seg["t"] + self.dt
        new = t >= seg["T"]
        k1, k2 = jax.random.split(rng)
        return {
            "start": jp.where(new, seg["goal"], seg["start"]),
            "goal": jp.where(new, self._sample_goal(k1, default, lim), seg["goal"]),
            "t": jp.where(new, 0.0, t),
            "T": jp.where(new, self._sample_T(k2), seg["T"]),
        }

    def _new_seg(self, rng, default, lim):
        k1, k2 = jax.random.split(rng)
        return {"start": default, "goal": self._sample_goal(k1, default, lim), "t": jp.zeros(()),
                "T": self._sample_T(k2)}

    def _phase_init(self, cmd):
        stand = jp.linalg.norm(cmd) < L.STAND_EPS
        return jp.where(stand, jp.array(L.STAND_PHASE), jp.array(L.WALK_PHASE0))

    def _phase_advance(self, phase, cmd, phase_dt):
        stand = jp.linalg.norm(cmd) < L.STAND_EPS
        was_stand = jp.all(jp.abs(phase - jp.array(L.STAND_PHASE)) < 1e-4)
        p = jp.where(was_stand, jp.array(L.WALK_PHASE0), phase) + phase_dt
        p = jp.fmod(p + jp.pi, 2 * jp.pi) - jp.pi
        return jp.where(stand, jp.array(L.STAND_PHASE), p)

    def _payload_wrench(self, data, payload):
        """xfrc_applied of a point mass at each palm: force -m g z and its torque about the body CoM."""
        f = jp.zeros((2, 3)).at[:, 2].set(-GRAVITY * payload)
        r = data.site_xpos[self._palm_site_id] - data.xipos[self._hand_body_id]
        tau = jp.cross(r, f)
        x = jp.zeros((self._mjx_model.nbody, 6))
        return x.at[self._hand_body_id, :3].set(f).at[self._hand_body_id, 3:].set(tau)

    # ---------------------------------------------------------------- reset
    def reset(self, rng: jax.Array) -> mjx_env.State:
        keys = jax.random.split(rng, 13)
        qpos = self._init_q
        qvel = jp.zeros(self.mjx_model.nv)
        dxy = jax.random.uniform(keys[0], (2,), minval=-0.5, maxval=0.5)
        qpos = qpos.at[0:2].add(dxy)
        yaw = jax.random.uniform(keys[1], (1,), minval=-3.14, maxval=3.14)
        qpos = qpos.at[3:7].set(math.quat_mul(qpos[3:7], math.axis_angle_to_quat(jp.array([0.0, 0, 1]), yaw)))
        qpol = qpos[self._q_pol] * jax.random.uniform(keys[2], (len(L.POLICY_JOINTS),), minval=0.5, maxval=1.5)
        qpos = qpos.at[self._q_pol].set(qpol)
        arm = self._new_seg(keys[3], self._default_arm, self._arm_lim)
        hand = self._new_seg(keys[4], self._default_hand, self._hand_lim)
        qpos = qpos.at[self._q_arm].set(arm["start"]).at[self._q_hand].set(hand["start"])
        qvel = qvel.at[0:6].set(jax.random.uniform(keys[5], (6,), minval=-0.5, maxval=0.5))
        ctrl = self._init_ctrl.at[self._a_pol].set(qpol)
        data = mjx_env.make_data(self.mj_model, qpos=qpos, qvel=qvel, ctrl=ctrl, impl=self.mjx_model.impl.value,
                                 naconmax=self._config.naconmax, njmax=self._config.njmax)
        data = mjx.forward(self.mjx_model, data)

        lo, hi = L.GAIT_FREQ_RANGE
        gait_freq = jax.random.uniform(keys[6], (1,), minval=lo, maxval=hi)
        cmd = self.sample_command(keys[7])
        payload = self._sample_payload(keys[8])
        pc = self._config.push_config
        info = {
            "rng": keys[9],
            "step": 0,
            "command": cmd,
            "cmd_timer": self._timer(keys[10], self._config.command_config.resample_s),
            "payload": payload,
            "payload_timer": self._timer(keys[11], self._config.payload_config.resample_s),
            "arm": arm,
            "hand": hand,
            "last_act": jp.zeros(self.action_size),
            "last_last_act": jp.zeros(self.action_size),
            "motor_targets": qpol,
            "feet_air_time": jp.zeros(2),
            "last_contact": jp.zeros(2, dtype=bool),
            "swing_peak": jp.zeros(2),
            "phase_dt": 2 * jp.pi * self.dt * gait_freq,
            "phase": self._phase_init(cmd),
            "push": jp.array([0.0, 0.0]),
            "push_step": 0,
            "push_interval_steps": self._timer(keys[12], pc.interval_range),
        }
        data = data.replace(xfrc_applied=self._payload_wrench(data, payload))
        metrics = {f"reward/{k}": jp.zeros(()) for k in self._config.reward_config.scales.keys()}
        metrics["swing_peak"] = jp.zeros(())
        metrics["payload_kg"] = jp.zeros(())
        metrics["stand"] = jp.zeros(())
        contact = jp.stack([self._found(data, f"{s}_foot_floor_found") for s in L.SIDES])
        obs = self._get_obs(data, info, contact)
        reward, done = jp.zeros(2)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    # ----------------------------------------------------------------- step
    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info = state.info
        info["rng"], k_push1, k_push2, k_arm, k_hand, k_cmd, k_cmdt, k_pay, k_payt = jax.random.split(info["rng"], 9)
        pc = self._config.push_config
        push_theta = jax.random.uniform(k_push1, maxval=2 * jp.pi)
        push_mag = jax.random.uniform(k_push2, minval=pc.magnitude_range[0], maxval=pc.magnitude_range[1])
        push = jp.array([jp.cos(push_theta), jp.sin(push_theta)])
        push *= jp.mod(info["push_step"] + 1, info["push_interval_steps"]) == 0
        push *= pc.enable
        data = state.data.replace(qvel=state.data.qvel.at[:2].add(push * push_mag))
        data = data.replace(xfrc_applied=self._payload_wrench(data, info["payload"]))

        motor_targets = self._default_pose + action * self._config.action_scale
        ctrl = self._init_ctrl.at[self._a_pol].set(motor_targets)
        ctrl = ctrl.at[self._a_arm].set(self._seg_target(info["arm"]))
        ctrl = ctrl.at[self._a_hand].set(self._seg_target(info["hand"]))
        data = mjx_env.step(self.mjx_model, data, ctrl, self.n_substeps)
        info["motor_targets"] = motor_targets

        contact = jp.stack([self._found(data, f"{s}_foot_floor_found") for s in L.SIDES])
        contact_filt = contact | info["last_contact"]
        first_contact = (info["feet_air_time"] > 0.0) * contact_filt
        info["feet_air_time"] += self.dt
        p_fz = data.site_xpos[self._feet_site_id][..., -1]
        info["swing_peak"] = jp.maximum(info["swing_peak"], p_fz)

        done = self._get_termination(data)
        cmd = info["command"]
        rewards = self._get_reward(data, action, info, state.metrics, done, first_contact, contact)
        rewards = {k: v * self._config.reward_config.scales[k] for k, v in rewards.items()}
        reward = jp.clip(sum(rewards.values()) * self.dt, -10000.0, 10000.0)

        # Bookkeeping for the next step: gait clock with this step's command, then new command and payload.
        info["push"] = push
        info["step"] += 1
        info["push_step"] += 1
        info["phase"] = self._phase_advance(info["phase"], cmd, info["phase_dt"])
        info["last_last_act"] = info["last_act"]
        info["last_act"] = action
        info["arm"] = self._seg_advance(info["arm"], k_arm, self._default_arm, self._arm_lim)
        info["hand"] = self._seg_advance(info["hand"], k_hand, self._default_hand, self._hand_lim)
        info["cmd_timer"] -= 1
        new_cmd = info["cmd_timer"] <= 0
        info["command"] = jp.where(new_cmd, self.sample_command(k_cmd), cmd)
        info["cmd_timer"] = jp.where(new_cmd, self._timer(k_cmdt, self._config.command_config.resample_s),
                                     info["cmd_timer"])
        info["payload_timer"] -= 1
        new_pay = info["payload_timer"] <= 0
        info["payload"] = jp.where(new_pay, self._sample_payload(k_pay), info["payload"])
        info["payload_timer"] = jp.where(new_pay, self._timer(k_payt, self._config.payload_config.resample_s),
                                         info["payload_timer"])
        info["feet_air_time"] *= ~contact
        info["last_contact"] = contact
        info["swing_peak"] *= ~contact
        for k, v in rewards.items():
            state.metrics[f"reward/{k}"] = v
        state.metrics["swing_peak"] = jp.mean(info["swing_peak"])
        state.metrics["payload_kg"] = jp.sum(info["payload"])
        state.metrics["stand"] = (jp.linalg.norm(cmd) < L.STAND_EPS).astype(jp.float32)

        obs = self._get_obs(data, info, contact)
        done = done.astype(reward.dtype)
        return state.replace(data=data, obs=obs, reward=reward, done=done, info=info)

    def _get_termination(self, data: mjx.Data) -> jax.Array:
        torso_up = self.get_gravity(data, "torso")[-1]
        fall = (torso_up < self._config.min_torso_up) | (data.qpos[2] < self._config.min_base_height)
        feet = self._found(data, "right_foot_left_foot_found")
        return fall | feet | jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()

    # ---------------------------------------------------------- observation
    def _noisy(self, info, x, scale):
        info["rng"], k = jax.random.split(info["rng"])
        return x + (2 * jax.random.uniform(k, shape=x.shape) - 1) * self._config.noise_config.level * scale

    def _get_obs(self, data: mjx.Data, info: dict[str, Any], contact: jax.Array) -> mjx_env.Observation:
        sc = self._config.noise_config.scales
        gyro = self.get_gyro(data, "pelvis")
        gravity = data.site_xmat[self._pelvis_imu_site_id].T @ jp.array([0.0, 0.0, -1.0])
        linvel = self.get_local_linvel(data, "pelvis")
        q_pol = data.qpos[self._q_pol] - self._default_pose
        dq_pol = data.qvel[self._v_pol]
        q_arm = data.qpos[self._q_arm] - self._default_arm
        dq_arm = data.qvel[self._v_arm]
        phase = jp.concatenate([jp.cos(info["phase"]), jp.sin(info["phase"])])
        parts = {
            "local_linvel": self._noisy(info, linvel, sc.local_linvel),
            "gyro": self._noisy(info, gyro, sc.gyro),
            "gravity": self._noisy(info, gravity, sc.gravity),
            "command": info["command"],
            "q_policy": self._noisy(info, q_pol, sc.q_policy),
            "dq_policy": self._noisy(info, dq_pol, sc.dq_policy),
            "q_arm": self._noisy(info, q_arm, sc.q_arm),
            "dq_arm": self._noisy(info, dq_arm, sc.dq_arm),
            "last_action": info["last_act"],
            "phase": phase,
        }
        state = jp.concatenate([parts[name] for name, _ in L.OBS_FIELDS])
        feet_vel = data.sensordata[self._foot_linvel_sensor_adr].ravel()
        privileged = jp.hstack([
            state, gyro, self.get_accelerometer(data, "pelvis"), gravity, linvel,
            self.get_global_angvel(data, "pelvis"),
            data.qpos[self._q_body] - jp.concatenate([self._default_pose, self._default_arm]),
            data.qvel[self._v_body], data.qpos[2], data.actuator_force[self._a_pol],
            contact, feet_vel, info["feet_air_time"], info["payload"],
            self._seg_target(info["arm"]) - self._default_arm,
        ])
        return {"state": state, "privileged_state": privileged}

    # --------------------------------------------------------------- reward
    def _get_reward(self, data, action, info, metrics, done, first_contact, contact) -> dict[str, jax.Array]:
        del metrics
        cmd = info["command"]
        stand = jp.linalg.norm(cmd) < L.STAND_EPS
        qpol = data.qpos[self._q_pol]
        return {
            "tracking_lin_vel": self._reward_tracking_lin_vel(cmd, self.get_local_linvel(data, "pelvis")),
            "tracking_ang_vel": self._reward_tracking_ang_vel(cmd, self.get_gyro(data, "pelvis")),
            "ang_vel_xy": self._cost_ang_vel_xy(self.get_global_angvel(data, "torso")),
            "orientation": self._cost_orientation(self.get_gravity(data, "torso")),
            "action_rate": self._cost_action_rate(action, info["last_act"], info["last_last_act"]),
            "feet_slip": self._cost_feet_slip(data, contact, info),
            "feet_air_time": self._reward_feet_air_time(info["feet_air_time"], first_contact, cmd) * (~stand),
            "feet_phase": self._feet_phase(data, info["phase"]),
            "termination": self._cost_termination(done),
            "stand_still": jp.sum(jp.abs(qpol - self._default_pose)) * stand,
            "contact_force": self._cost_contact_force(data),
            "joint_deviation_hip": self._hip_deviation(qpol, cmd),
            "joint_deviation_knee": jp.sum(jp.abs(qpol[self._knee_idx] - self._default_pose[self._knee_idx])),
            "dof_pos_limits": self._cost_joint_pos_limits(qpol),
            "pose": jp.sum(self._weights * jp.square(qpol - self._default_pose)),
        }

    def _hip_deviation(self, qpol, cmd):
        err = jp.abs(qpol[self._hip_idx] - self._default_pose[self._hip_idx])
        w = jp.where(jp.abs(cmd[1]) > 0.1, jp.array([0.0, 1.0, 0.0, 1.0]), jp.ones(4))
        return jp.sum(err * w)

    def _feet_phase(self, data, phase):
        """Swing-height tracking of the gait clock; in stand mode the clock asks for both feet down."""
        foot_z = data.site_xpos[self._feet_site_id][..., -1]
        rz = gait.get_rz(phase, swing_height=self._config.reward_config.max_foot_height)
        return jp.exp(-jp.sum(jp.square(foot_z - rz)) / 0.01)


def domain_randomize(model: mjx.Model, rng: jax.Array, nbody: int, torso_id: int, n_body_dof: int = 49):
    """Per-environment physics: foot friction, joint friction loss, armature, link masses (upstream also shifts qpos0)."""

    @jax.vmap
    def rand(rng):
        k = jax.random.split(rng, 5)
        friction = jax.random.uniform(k[0], minval=0.4, maxval=1.0)
        pair_friction = model.pair_friction.at[0:2, 0:2].set(friction)
        fl = model.dof_frictionloss.at[6:].multiply(jax.random.uniform(k[1], (n_body_dof - 6,), minval=0.5, maxval=2.0))
        arm = model.dof_armature.at[6:].multiply(jax.random.uniform(k[2], (n_body_dof - 6,), minval=1.0, maxval=1.05))
        mass = model.body_mass * jax.random.uniform(k[3], (nbody,), minval=0.9, maxval=1.1)
        mass = mass.at[torso_id].add(jax.random.uniform(k[4], minval=-1.0, maxval=1.0))
        return pair_friction, fl, arm, mass

    pair_friction, fl, arm, mass = rand(rng)
    in_axes = jax.tree_util.tree_map(lambda x: None, model)
    in_axes = in_axes.tree_replace({"pair_friction": 0, "dof_frictionloss": 0, "dof_armature": 0, "body_mass": 0})
    model = model.tree_replace({"pair_friction": pair_friction, "dof_frictionloss": fl, "dof_armature": arm,
                                "body_mass": mass})
    return model, in_axes
