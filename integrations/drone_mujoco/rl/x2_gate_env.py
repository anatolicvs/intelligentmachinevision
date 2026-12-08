"""Gymnasium environment: the Skydio X2 flies the three-gate course in MuJoCo.

Action (4, in [-1, 1]): collective thrust and body rates (CTBR) in the flight frame F (forward-left-up).
  c = clip(g (1 + 2 a0), 0, c_max) is the mass-normalised collective thrust (nominal mass),
  omega_des = a[1:4] * OMEGA_MAX. Our rate controller and the X2 mixer (physics.py) turn it into four
  rotor thrusts at the physics rate. Kaufmann et al. 2022 (ICRA, arXiv:2202.10796) report that CTBR
  transfers better to the real vehicle than single-rotor thrusts; Kaufmann et al. 2023 (Nature 620:982)
  use CTBR for the champion-level racing policy.
Observation (46, flight frame unless noted): world position (3), velocity in F (3), rotation matrix
  R_WF (9), body rates in F (3), the 4 inner corners of the next gate relative to the drone in F (12),
  the same for the gate after it (12), the last action (4). Kaufmann et al. 2023 use position,
  velocity, rotation matrix, the 4 corners of the next gate and the last action.
Reward (Kaufmann et al. 2023, Methods): r = r_prog + r_perc - r_cmd - r_crash with
  r_prog = l1 (d_{t-1} - d_t), d = distance to the centre of the next gate,
  r_perc = l2 exp(l3 delta^4), delta = angle between the camera axis (nose) and the next gate centre,
  r_cmd = l4 |omega_cmd| + l5 |a_t - a_{t-1}|^2, r_crash = 5 and end of episode on a crash.
  The coefficients l1..l5 are ours (the paper lists its values in Extended Data Table 1a).
Crash: a contact of an X2 collision geom with the floor or a gate frame, leaving the bounds, or a
  crossing of the next gate plane outside its opening. Success: all three gates in order, then the
  finish plane x = -8 m inside the same opening size around (-8, 0, 1).
Disturbances (EnvConfig): domain randomisation of mass, inertia, thrust constant, motor lag, rotor
  drag; action latency; sensor noise; mean wind plus Dryden turbulence (physics.py).
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, replace
from typing import ClassVar

import gymnasium as gym
import mujoco
import numpy as np

from integrations.drone_mujoco.rl import physics as P
from integrations.drone_mujoco.scene import course as C

OBS_DIM = 46
ACT_DIM = 4
OMEGA_MAX = np.array([5.0, 5.0, 2.5])  # rad/s, roll pitch yaw in F
C_MAX_G = 3.0  # collective thrust limit in g (the rotors could give 4 g at 13 N each)
FINISH = {"name": "finish", "pos": tuple(C.GATE_SPEC["finish_pos"]), "yaw_deg": 0.0}


@dataclass
class EnvConfig:
    """Everything that defines one training or evaluation condition."""

    track: str = "fixed"
    rotated: bool = True
    dt_physics: float = 0.002  # 500 Hz physics
    rate_hz: float = 250.0  # rate loop and mixer
    policy_hz: float = 50.0
    episode_s: float = 15.0
    random_start_prob: float = 0.0  # Kaufmann et al. 2023 reset each agent at a random gate
    start_pos_noise: float = 0.0  # m, uniform in each axis
    start_yaw_noise_deg: float = 0.0
    # Domain randomisation (multiplicative ranges around the Menagerie values)
    randomize_dynamics: bool = False
    mass_scale: tuple = (0.8, 1.2)  # Molchanov et al. 2019: about 20 % around nominal works best
    inertia_scale: tuple = (0.8, 1.2)
    thrust_scale: tuple = (0.9, 1.1)  # each rotor on its own
    motor_tau: tuple = (0.01, 0.04)  # s, nominal 0.02
    drag_coeff: tuple = (0.2, 0.6)  # 1/s, Faessler et al. 2018 measured 0.24 to 0.54
    latency_s: tuple = (0.0, 0.04)  # s, action delay
    nominal_motor_tau: float = 0.02
    nominal_drag: float = 0.4
    # Wind
    wind: bool = False
    mean_wind_ms: tuple = (0.0, 3.0)  # horizontal mean wind speed, uniform direction
    w20_knots: tuple = (0.0, 15.0)  # MIL-F-8785C: 15 kt at 20 ft is light turbulence
    # Sensor noise (standard deviations), applied to the observation and the gyro of the rate loop
    sensor_noise: bool = False
    noise_pos: float = 0.02
    noise_vel: float = 0.05
    noise_att: float = 0.01  # rad, small rotation
    noise_gyro: float = 0.02  # rad/s
    # Reward coefficients
    k_prog: float = 3.0  # our course is short (about 9 m): 3 per metre keeps progress above the crash penalty
    k_perc: float = 0.001
    k_perc_exp: float = -10.0
    k_rate: float = 0.002
    k_smooth: float = 0.001
    crash_penalty: float = 5.0
    # Bounds (world, m)
    bounds_lo: tuple = (-10.0, -4.0, 0.0)
    bounds_hi: tuple = (2.0, 4.0, 4.0)
    compute_h: bool = False  # signed distance to the nearest obstacle in info (costly)

    @property
    def n_sub(self) -> int:
        """Rate-loop ticks per policy step."""
        return round(self.rate_hz / self.policy_hz)

    @property
    def phys_per_tick(self) -> int:
        """Physics steps per rate-loop tick."""
        return round(1.0 / (self.rate_hz * self.dt_physics))

    @property
    def max_steps(self) -> int:
        return round(self.episode_s * self.policy_hz)

    def to_dict(self) -> dict:
        return asdict(self)


def stage_config(name: str, **overrides) -> EnvConfig:
    """The conditions of this lesson: 'nominal' (stage A), 'randomized' (stage B and held-out test)."""
    if name == "nominal":
        cfg = EnvConfig(track="fixed", rotated=True, random_start_prob=0.25, start_pos_noise=0.1, start_yaw_noise_deg=10)
    elif name == "randomized":
        cfg = EnvConfig(
            track="random",
            rotated=True,
            random_start_prob=0.25,
            start_pos_noise=0.1,
            start_yaw_noise_deg=10,
            randomize_dynamics=True,
            wind=True,
            sensor_noise=True,
        )
    else:
        raise ValueError(name)
    return replace(cfg, **overrides)


def eval_config(name: str) -> EnvConfig:
    """Evaluation: always from the start pose, no random start."""
    return stage_config(name, random_start_prob=0.0, start_pos_noise=0.0, start_yaw_noise_deg=0.0)


def _base_model(cfg: EnvConfig) -> mujoco.MjModel:
    spec = C.build_course_spec("fixed", rotated=False, timestep=cfg.dt_physics)
    for i in range(4):
        act = spec.actuator(f"thrust{i + 1}") if hasattr(spec, "actuator") else spec.find_actuator(f"thrust{i + 1}")
        act.dyntype = mujoco.mjtDyn.mjDYN_FILTEREXACT
        prm = np.zeros(len(act.dynprm))
        prm[0] = cfg.nominal_motor_tau
        act.dynprm = prm
    return spec.compile()


class BatchX2GateEnv:
    """n independent X2 gate environments stepped together in one process (auto-reset).

    Each vehicle has its own MjModel copy (domain randomisation writes into it) and MjData.
    step() returns obs, reward, terminated, truncated, info; a finished vehicle is reset at once,
    and info["final_obs"] holds its last observation.
    """

    def __init__(self, n: int, cfg: EnvConfig, seed: int = 0, auto_reset: bool = True):
        self.n, self.cfg, self.auto_reset = n, cfg, auto_reset
        self.rng = np.random.default_rng(seed)
        base = _base_model(cfg)
        self.models = [_copy_model(base) for _ in range(n)]
        self.datas = [mujoco.MjData(m) for m in self.models]
        self.geom = P.X2Geometry.from_model(base)
        self.ctrl = P.RateController(self.geom)
        self.body = base.body("x2").id
        self.nom_mass = float(base.body_mass[self.body])
        self.nom_inertia = np.array(base.body_inertia[self.body])
        self.x2_geoms = set(C.x2_collision_geoms(base))
        self.obst_geoms = set(C.obstacle_geoms(base))
        self.x2_geom_list = sorted(self.x2_geoms)
        self.obst_geom_list = sorted(self.obst_geoms)
        self.dt = 1.0 / cfg.policy_hz
        self.qpos = [d.qpos for d in self.datas]
        self.qvel = [d.qvel for d in self.datas]
        self.ctrl_v = [d.ctrl for d in self.datas]
        self.xfrc = [d.xfrc_applied[self.body] for d in self.datas]
        self.wind = P.DrydenWind(n, self.dt, self.rng)
        # per-vehicle state
        self.tgt_pos = np.zeros((n, 4, 3))
        self.tgt_R = np.zeros((n, 4, 3, 3))
        self.corners = np.zeros((n, 4, 4, 3))
        self.next_idx = np.zeros(n, dtype=int)
        self.steps = np.zeros(n, dtype=int)
        self.hist = np.zeros((n, 4, ACT_DIM))  # last actions, newest first
        self.prev_action = np.zeros((n, ACT_DIM))
        self.prev_dist = np.zeros(n)
        self.lat_sub = np.zeros(n, dtype=int)
        self.mass = np.full(n, self.nom_mass)
        self.drag = np.zeros((n, 3))
        self.layouts: list = [None] * n
        self.ep_return = np.zeros(n)
        self.conditions: list = [{} for _ in range(n)]
        self._forced_layouts: dict = {}
        self._forced_conditions: dict = {}
        self.obs = np.zeros((n, OBS_DIM))

    # ---------- reset ----------
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.wind.rng = self.rng
        self._reset_idx(np.arange(self.n))
        return self.obs.copy()

    def force_next(self, i: int, layout: list | None = None, condition: dict | None = None) -> None:
        """Fix the track and the condition of the next reset of vehicle i (used by evaluation)."""
        if layout is not None:
            self._forced_layouts[i] = layout
        if condition is not None:
            self._forced_conditions[i] = condition

    def sample_condition(self, rng: np.random.Generator) -> dict:
        cfg = self.cfg
        cond = {
            "mass_scale": 1.0,
            "inertia_scale": [1.0, 1.0, 1.0],
            "thrust_scale": [1.0] * 4,
            "motor_tau": cfg.nominal_motor_tau,
            "drag": [cfg.nominal_drag, cfg.nominal_drag, 0.0],
            "latency_s": 0.0,
            "mean_wind": [0.0, 0.0, 0.0],
            "w20": 0.0,
        }
        if cfg.randomize_dynamics:
            cond["mass_scale"] = float(rng.uniform(*cfg.mass_scale))
            cond["inertia_scale"] = rng.uniform(*cfg.inertia_scale, 3).tolist()
            cond["thrust_scale"] = rng.uniform(*cfg.thrust_scale, 4).tolist()
            cond["motor_tau"] = float(rng.uniform(*cfg.motor_tau))
            dxy = rng.uniform(*cfg.drag_coeff, 2)
            cond["drag"] = [float(dxy[0]), float(dxy[1]), 0.0]
            cond["latency_s"] = float(rng.uniform(*cfg.latency_s))
        if cfg.wind:
            speed = float(rng.uniform(*cfg.mean_wind_ms))
            ang = float(rng.uniform(-math.pi, math.pi))
            cond["mean_wind"] = [speed * math.cos(ang), speed * math.sin(ang), 0.0]
            cond["w20"] = float(rng.uniform(*cfg.w20_knots)) * P.KNOT
        return cond

    def _apply_condition(self, i: int, cond: dict) -> None:
        m = self.models[i]
        m.body_mass[self.body] = self.nom_mass * cond["mass_scale"]
        m.body_inertia[self.body] = self.nom_inertia * np.asarray(cond["inertia_scale"])
        m.actuator_gainprm[:, 0] = cond["thrust_scale"]
        m.actuator_dynprm[:, 0] = cond["motor_tau"]
        self.mass[i] = self.nom_mass * cond["mass_scale"]
        self.drag[i] = cond["drag"]
        self.lat_sub[i] = round(cond["latency_s"] * self.cfg.rate_hz)  # in rate-loop ticks

    def _reset_idx(self, idx: np.ndarray) -> None:
        cfg = self.cfg
        if len(idx) == 0:
            return
        winds, w20s, heights = [], [], []
        for i in idx:
            i = int(i)
            layout = self._forced_layouts.pop(i, None)
            if layout is None:
                layout = C.gate_layout(cfg.track, cfg.rotated, int(self.rng.integers(2**31)))
            cond = self._forced_conditions.pop(i, None) or self.sample_condition(self.rng)
            self.layouts[i], self.conditions[i] = layout, cond
            self._apply_condition(i, cond)
            m, d = self.models[i], self.datas[i]
            mujoco.mj_resetData(m, d)
            C.set_gate_layout(m, d, layout)
            targets = [*layout, FINISH]
            for k, g in enumerate(targets):
                self.tgt_pos[i, k] = g["pos"]
                self.tgt_R[i, k] = P.quat_to_mat_batch(C.yaw_quat(g["yaw_deg"])[None])[0]
            self.corners[i] = _corners(self.tgt_pos[i], self.tgt_R[i])
            start_k = 0
            if cfg.random_start_prob > 0 and self.rng.uniform() < cfg.random_start_prob:
                start_k = int(self.rng.integers(1, 4))  # in front of gate 2, gate 3 or the finish
            if start_k == 0:
                pos = np.array(C.GATE_SPEC["start_pos"]) + self.rng.uniform(-1, 1, 3) * cfg.start_pos_noise
                yaw = math.radians(self.rng.uniform(-1, 1) * cfg.start_yaw_noise_deg)
                vel = np.zeros(3)
            else:
                prev, nxt = self.tgt_pos[i, start_k - 1], self.tgt_pos[i, start_k]
                frac = self.rng.uniform(0.2, 0.6)
                pos = prev + frac * (nxt - prev) + self.rng.uniform(-0.2, 0.2, 3)
                pos[2] = max(pos[2], 0.4)
                normal = self.tgt_R[i, start_k][:, 0]
                s_plane = float((pos - nxt) @ normal)
                if s_plane < 0.5:  # start in front of the next gate plane
                    pos = pos + (0.5 - s_plane) * normal
                head = nxt - pos
                yaw = math.atan2(head[1], head[0]) - math.pi  # nose (-x_B) towards the next gate
                yaw += math.radians(self.rng.uniform(-1, 1) * cfg.start_yaw_noise_deg)
                vel = head / (np.linalg.norm(head) + 1e-9) * self.rng.uniform(0.0, 2.0)
            d.qpos[0:3] = pos
            d.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
            d.qvel[0:3] = vel
            hover = self.nom_mass * P.G / 4.0
            d.ctrl[:] = hover
            d.act[:] = hover / np.asarray(cond["thrust_scale"])  # rotors spin at nominal hover at the start
            mujoco.mj_forward(m, d)
            self.next_idx[i] = start_k
            self.steps[i] = 0
            self.hist[i] = 0.0
            self.prev_action[i] = 0.0
            self.prev_dist[i] = np.linalg.norm(self.tgt_pos[i, start_k] - pos)
            self.ep_return[i] = 0.0
            winds.append(cond["mean_wind"])
            w20s.append(cond["w20"])
            heights.append(pos[2])
        self.wind.reset(idx, np.array(winds), np.array(w20s), np.array(heights))
        for i in idx:
            self.models[int(i)].opt.wind[:] = self.wind.mean[int(i)]
        self._observe(idx)

    # ---------- observation ----------
    def _state(self, idx):
        pos = np.array([self.datas[i].qpos[0:3] for i in idx])
        quat = np.array([self.datas[i].qpos[3:7] for i in idx])
        vel = np.array([self.datas[i].qvel[0:3] for i in idx])
        omega_b = np.array([self.datas[i].qvel[3:6] for i in idx])
        return pos, quat, vel, omega_b

    def _observe(self, idx) -> None:
        cfg = self.cfg
        pos, quat, vel, omega_b = self._state(idx)
        R_wb = P.quat_to_mat_batch(quat)
        if cfg.sensor_noise:
            k = len(idx)
            pos = pos + self.rng.normal(0, cfg.noise_pos, (k, 3))
            vel = vel + self.rng.normal(0, cfg.noise_vel, (k, 3))
            omega_b = omega_b + self.rng.normal(0, cfg.noise_gyro, (k, 3))
            R_wb = _small_rotation(self.rng.normal(0, cfg.noise_att, (k, 3))) @ R_wb
        R_wf = R_wb @ P.R_BF
        v_f = np.einsum("nji,nj->ni", R_wf, vel)
        w_f = omega_b @ P.R_BF.T  # R_BF is its own inverse
        nk = self.next_idx[idx]
        nk2 = np.minimum(nk + 1, 3)
        rel1 = self.corners[idx, nk] - pos[:, None, :]
        rel2 = self.corners[idx, nk2] - pos[:, None, :]
        c1 = np.einsum("nji,ncj->nci", R_wf, rel1).reshape(len(idx), 12)
        c2 = np.einsum("nji,ncj->nci", R_wf, rel2).reshape(len(idx), 12)
        self.obs[idx] = np.concatenate(
            [pos, v_f, R_wf.reshape(len(idx), 9), w_f, c1, c2, self.prev_action[idx]], axis=1
        )

    # ---------- step ----------
    def step(self, action: np.ndarray):
        cfg = self.cfg
        n = self.n
        action = np.clip(np.asarray(action, dtype=float).reshape(n, ACT_DIM), -1.0, 1.0)
        self.hist[:, 1:] = self.hist[:, :-1]
        self.hist[:, 0] = action
        pos0, _, vel0, _ = self._state(range(n))
        # wind for this control period: mean + Dryden gusts, into MuJoCo's fluid model and the rotor drag
        if cfg.wind:
            wind_w = self.wind.step(vel0, pos0[:, 2])
        else:
            wind_w = np.zeros((n, 3))
        for i in range(n):
            self.models[i].opt.wind[:] = wind_w[i]
        crashed = np.zeros(n, dtype=bool)
        ar = np.arange(n)
        npt = cfg.phys_per_tick
        qp = np.zeros((n, 7))
        qv = np.zeros((n, 6))
        for j in range(cfg.n_sub):
            li = np.clip(np.ceil((self.lat_sub - j) / cfg.n_sub).astype(int), 0, 3)
            a = self.hist[ar, li]
            live = np.flatnonzero(~crashed)
            if len(live) == 0:
                break
            for i in live:
                qp[i] = self.qpos[i]
                qv[i] = self.qvel[i]
            quat, vel, omega_b = qp[live, 3:7], qv[live, 0:3], qv[live, 3:6]
            if cfg.sensor_noise:
                omega_b = omega_b + self.rng.normal(0, cfg.noise_gyro, omega_b.shape)
            c = np.clip(P.G * (1.0 + 2.0 * a[live, 0]), 0.0, C_MAX_G * P.G)
            w_des_b = (a[live, 1:] * OMEGA_MAX) * P.R_BF_DIAG
            thrusts = self.ctrl(self.nom_mass * c, w_des_b, omega_b)
            R_wb = P.quat_to_mat_batch(quat)
            f_drag = P.rotor_drag_force(self.mass[live], R_wb, vel - wind_w[live], self.drag[live])
            for k, i in enumerate(live):
                d = self.datas[i]
                self.ctrl_v[i][:] = thrusts[k]
                self.xfrc[i][:3] = f_drag[k]
                mujoco.mj_step(self.models[i], d, npt)
                if d.ncon and self._drone_contact(d):
                    crashed[i] = True
        pos, quat, vel, omega_b = self._state(range(n))
        self.steps += 1
        reward = np.zeros(n)
        info = {"gate_passed": np.zeros(n, dtype=bool), "success": np.zeros(n, dtype=bool)}
        crash_kind = np.array([""] * n, dtype=object)
        crash_kind[crashed] = "contact"
        # gate plane crossing between the last and this control step
        k = self.next_idx
        gp, gR = self.tgt_pos[ar, k], self.tgt_R[ar, k]
        s0 = np.einsum("ni,ni->n", pos0 - gp, gR[:, :, 0])
        s1 = np.einsum("ni,ni->n", pos - gp, gR[:, :, 0])
        cross = (s0 > 0) & (s1 <= 0) & ~crashed
        frac = np.where(cross, s0 / np.maximum(s0 - s1, 1e-12), 0.0)
        hit = pos0 + frac[:, None] * (pos - pos0)
        lat = np.einsum("ni,ni->n", hit - gp, gR[:, :, 1])
        ver = np.einsum("ni,ni->n", hit - gp, gR[:, :, 2])
        inside = (np.abs(lat) < C.GATE_SPEC["opening_width"] / 2) & (np.abs(ver) < C.GATE_SPEC["opening_height"] / 2)
        passed = cross & inside
        missed = cross & ~inside
        crash_kind[missed] = "missed_gate"
        out = np.any(pos < np.asarray(cfg.bounds_lo), axis=1) | np.any(pos > np.asarray(cfg.bounds_hi), axis=1)
        crash_kind[out & (crash_kind == "")] = "out_of_bounds"
        success = passed & (k == 3)
        info["gate_passed"] = passed & (k < 3)
        info["success"] = success
        self.next_idx = np.where(passed, np.minimum(k + 1, 3), k)
        # progress reward against the (possibly new) next gate; on a pass, use the new gate for both terms
        k2 = self.next_idx
        dist = np.linalg.norm(self.tgt_pos[ar, k2] - pos, axis=1)
        dist_prev = np.where(passed, np.linalg.norm(self.tgt_pos[ar, k2] - pos0, axis=1), self.prev_dist)
        r_prog = cfg.k_prog * (dist_prev - dist)
        R_wf = P.quat_to_mat_batch(quat) @ P.R_BF
        to_gate = self.tgt_pos[ar, k2] - pos
        cosang = np.einsum("ni,ni->n", R_wf[:, :, 0], to_gate) / np.maximum(dist, 1e-9)
        delta = np.arccos(np.clip(cosang, -1.0, 1.0))
        r_perc = cfg.k_perc * np.exp(cfg.k_perc_exp * delta**4)
        r_cmd = cfg.k_rate * np.linalg.norm(action[:, 1:] * OMEGA_MAX, axis=1) + cfg.k_smooth * np.sum(
            (action - self.prev_action) ** 2, axis=1
        )
        failed = crash_kind != ""
        reward = r_prog + r_perc - r_cmd - cfg.crash_penalty * failed
        terminated = failed | success
        truncated = (self.steps >= cfg.max_steps) & ~terminated
        self.prev_dist = dist
        self.prev_action = action.copy()
        self.ep_return += reward
        info["crash_kind"] = crash_kind
        info["cost"] = failed.astype(float)
        info["gates"] = np.where(success, 3, np.minimum(self.next_idx, 3))
        info["time_s"] = self.steps * self.dt
        info["wind_w"] = wind_w
        if cfg.compute_h:
            info["h"] = np.array([self.signed_distance(i) for i in range(n)])
        self._observe(np.arange(n))
        done = terminated | truncated
        info["final_obs"] = self.obs.copy()
        info["episode_return"] = self.ep_return.copy()
        info["done"] = done
        if self.auto_reset and np.any(done):
            self._reset_idx(np.flatnonzero(done))
        return self.obs.copy(), reward, terminated, truncated, info

    def _drone_contact(self, d: mujoco.MjData) -> bool:
        for c in d.contact[: d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.x2_geoms and g2 in self.obst_geoms) or (g2 in self.x2_geoms and g1 in self.obst_geoms):
                return True
        return False

    def signed_distance(self, i: int, distmax: float = 5.0) -> float:
        """h: smallest signed distance (m) between an X2 collision geom and the floor or a gate geom.

        mj_geomDistance gives a negative value for penetration. h < 0 means contact.
        """
        m, d = self.models[i], self.datas[i]
        best = distmax
        fromto = np.zeros(6)
        for g1 in self.x2_geom_list:
            for g2 in self.obst_geom_list:
                best = min(best, mujoco.mj_geomDistance(m, d, g1, g2, distmax, fromto))
        return float(best)


def _copy_model(model: mujoco.MjModel) -> mujoco.MjModel:
    return copy.deepcopy(model)


def _corners(pos: np.ndarray, R: np.ndarray) -> np.ndarray:
    half_w = C.GATE_SPEC["opening_width"] / 2.0
    half_h = C.GATE_SPEC["opening_height"] / 2.0
    local = np.array([[0.0, half_w, half_h], [0.0, -half_w, half_h], [0.0, -half_w, -half_h], [0.0, half_w, -half_h]])
    return np.einsum("gij,cj->gci", R, local) + pos[:, None, :]


def _small_rotation(rv: np.ndarray) -> np.ndarray:
    """Rotation matrices (n, 3, 3) of small rotation vectors (Rodrigues)."""
    th = np.linalg.norm(rv, axis=1)[:, None, None]
    K = np.zeros((len(rv), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -rv[:, 2], rv[:, 1], -rv[:, 0]
    K = K - K.transpose(0, 2, 1)
    th_safe = np.maximum(th, 1e-12)
    return np.eye(3) + np.sin(th) / th_safe * K + (1 - np.cos(th)) / th_safe**2 * (K @ K)


class X2GateEnv(gym.Env):
    """Single-vehicle Gymnasium wrapper around BatchX2GateEnv (no auto-reset)."""

    metadata: ClassVar[dict] = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None, camera: str = C.CHASE_CAMERA):
        self.cfg = config or stage_config("nominal")
        self.batch = BatchX2GateEnv(1, self.cfg, seed=0, auto_reset=False)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), dtype=np.float64)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (ACT_DIM,), dtype=np.float32)
        self.render_mode, self.camera = render_mode, camera
        self._renderer = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.batch.rng = np.random.default_rng(seed)
            self.batch.wind.rng = self.batch.rng
        options = options or {}
        self.batch.force_next(0, options.get("layout"), options.get("condition"))
        self.batch._reset_idx(np.array([0]))
        return self.batch.obs[0].copy(), self._info()

    def _info(self) -> dict:
        b = self.batch
        return {
            "layout": copy.deepcopy(b.layouts[0]),
            "condition": copy.deepcopy(b.conditions[0]),
            "next_gate": int(b.next_idx[0]),
        }

    def step(self, action):
        obs, r, term, trunc, info = self.batch.step(np.asarray(action)[None])
        out = {}
        for k, v in info.items():
            if isinstance(v, np.ndarray):
                v = v[0]
                v = np.copy(v) if isinstance(v, np.ndarray) else (v.item() if hasattr(v, "item") else v)
            out[k] = v
        out.update(self._info())
        return obs[0], float(r[0]), bool(term[0]), bool(trunc[0]), out

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.batch.models[0], 360, 640)
        self._renderer.update_scene(self.batch.datas[0], camera=self.camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def condition_summary(cond: dict) -> dict:
    out = dict(cond)
    out["mean_wind_speed"] = float(np.linalg.norm(cond["mean_wind"][:2]))
    return out


__all__ = [
    "ACT_DIM",
    "OBS_DIM",
    "BatchX2GateEnv",
    "EnvConfig",
    "X2GateEnv",
    "eval_config",
    "stage_config",
]
