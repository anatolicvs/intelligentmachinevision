"""Thousands of copies of an exported OpenArm scene in MuJoCo Warp, with the interface that DexRL trains on.

Every world holds the scene of the scan. At its reset a world draws the place of the target, the friction of the hand
and the mass of the target from the ranges of the curriculum. The robot moves the target only through contacts: a step
writes motor commands and nothing else. The physics settings differ from the scene file in three points, all for speed:
a time step of 2.5 ms, no noslip passes, and fewer solver iterations. The test (evaluate.py) uses the file as it is.
"""
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from ..plugins.robot_openarm import start_episode
from . import task as K
from .scene import read_scene

TIMESTEP = 0.0025
SUBSTEPS = int(round(1 / (K.CONTROL_HZ * TIMESTEP)))
SOLVER_ITERATIONS, LINE_SEARCH_ITERATIONS = 15, 25
CONTACTS_PER_WORLD, ROWS_PER_WORLD = 48, 240


def settled(robot_dir: Path, seconds: float = 0.5):
    """Task, model and state after the rest phase of the scripted pick, in MuJoCo C with the settings of the file."""
    task, m, d, _, ctrl = start_episode(robot_dir)
    d.ctrl[:] = ctrl
    for _ in range(int(round(seconds / m.opt.timestep))):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    return task, m, d


class LiftEnv:
    metadata: dict = {}

    def __init__(self, robot_dir: Path, num_envs: int, device: str = "cuda:0", seed: int = 0,
                 curriculum: K.Curriculum | None = None):
        wp.init()
        self.num_envs, self.device, self.max_episode_length = num_envs, torch.device(device), K.STEPS
        self.curriculum = curriculum or K.Curriculum()
        self.rng = torch.Generator(self.device).manual_seed(seed)
        self.task, m, d = settled(robot_dir)
        self.sc = sc = read_scene(self.task, m, d, device)
        box = lambda n: gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self.single_observation_space = gym.spaces.Dict({"policy": box(K.N_POLICY), "critic": box(K.N_CRITIC)})
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (K.N_ACT,), np.float32)
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, num_envs)

        m.opt.timestep, m.opt.noslip_iterations = TIMESTEP, 0
        m.opt.iterations, m.opt.ls_iterations = SOLVER_ITERATIONS, LINE_SEARCH_ITERATIONS
        self.m = m
        n = num_envs
        with wp.ScopedDevice(device):
            self.wm = wm = mjw.put_model(m)
            # One friction and one mass for each world: these model fields get a world axis.
            wm.geom_friction = wp.array(np.tile(m.geom_friction[None], (n, 1, 1)), dtype=wp.vec3)
            wm.body_mass = wp.array(np.tile(m.body_mass[None], (n, 1)), dtype=float)
            wm.body_inertia = wp.array(np.tile(m.body_inertia[None], (n, 1, 1)), dtype=wp.vec3)
            self.wd = wd = mjw.make_data(m, nworld=n, naconmax=CONTACTS_PER_WORLD * n, njmax=ROWS_PER_WORLD)
        view = wp.to_torch
        self.qpos, self.qvel, self.ctrl, self.warm = view(wd.qpos), view(wd.qvel), view(wd.ctrl), view(wd.qacc_warmstart)
        self.xpos, self.xmat, self.xipos = view(wd.xpos), view(wd.xmat), view(wd.xipos)
        self.site_xpos, self.site_xmat, self.bias = view(wd.site_xpos), view(wd.site_xmat), view(wd.qfrc_bias)
        self.nacon, self.c_geom, self.c_world, self.c_dist = (
            view(wd.nacon), view(wd.contact.geom), view(wd.contact.worldid), view(wd.contact.dist))
        self.friction_t, self.mass_t, self.inertia_t = view(wm.geom_friction), view(wm.body_mass), view(wm.body_inertia)

        t = lambda x, dt=torch.float32: torch.as_tensor(np.array(x), dtype=dt, device=self.device)
        i = lambda x: t(x, torch.long)
        self.q_adr, self.v_adr, self.act, self.hand_geoms = i(sc.q_adr), i(sc.v_adr), i(sc.act), i(sc.hand_geoms)
        self.neighbours = i(sc.neighbours)
        self.qpos0, self.ctrl0, self.bias0 = t(d.qpos), t(d.ctrl), t(d.qfrc_bias)
        self.neigh0, self.grasp_local = t(d.xpos[sc.neighbours]), t(sc.grasp_local)
        self.z0 = torch.full((n,), float(d.xipos[sc.body, 2]), device=self.device)
        # Class of each geom: 0 target, 1 and 2 the fingers, 3 other parts of the hand, 4 everything else.
        geom_class = np.full(m.ngeom, 4)
        geom_class[np.isin(m.geom_bodyid, sc.hand_bodies)] = 3
        for k, b in enumerate(sc.fingers):
            geom_class[m.geom_bodyid == b] = k + 1
        geom_class[m.geom_bodyid == sc.body] = 0
        self.geom_class = i(geom_class)

        z = lambda *s: torch.zeros((n, *s), device=self.device)
        self.target, self.action, self.friction, self.mass = z(K.N_ACT), z(K.N_ACT), z(), z()
        self.steps, self.touch, self.other = z(), z(2), z()
        with wp.ScopedDevice(device):
            self.reset_worlds(torch.ones(n, dtype=torch.bool, device=self.device))
            mjw.step(wm, wd)                                 # loads the kernels before the capture
            with wp.ScopedCapture() as physics:
                for _ in range(SUBSTEPS):
                    mjw.step(wm, wd)
            mjw.kinematics(wm, wd), mjw.com_pos(wm, wd)
            with wp.ScopedCapture() as poses:
                mjw.kinematics(wm, wd), mjw.com_pos(wm, wd)
        self._physics, self._poses = physics.graph, poses.graph

    @property
    def unwrapped(self):
        return self

    def _uniform(self, *shape, lo=0.0, hi=1.0):
        return lo + (hi - lo) * torch.rand(shape, generator=self.rng, device=self.device)

    def reset_worlds(self, mask: torch.Tensor) -> None:
        """New start for the worlds in mask: scene at rest, target moved, friction and mass drawn."""
        n, r, sc = self.num_envs, self.curriculum.ranges(), self.sc
        w = mask[:, None]
        qpos = self.qpos0.expand(n, -1).clone()
        qpos[:, sc.obj_q:sc.obj_q + 2] += self._uniform(n, 2, lo=-r["jitter_m"], hi=r["jitter_m"])
        qpos[:, self.q_adr[:7]] += self._uniform(n, 7, lo=-0.03, hi=0.03)
        self.qpos.copy_(torch.where(w, qpos, self.qpos))
        for x, v in ((self.qvel, 0.0), (self.warm, 0.0), (self.ctrl, self.ctrl0), (self.bias, self.bias0),
                     (self.target, qpos[:, self.q_adr]), (self.action, 0.0), (self.touch, 0.0)):
            x.copy_(torch.where(w, torch.as_tensor(v, device=self.device, dtype=x.dtype), x))
        low = float(np.log(r["friction_low"]))
        self.friction = torch.where(mask, torch.exp(self._uniform(n, lo=low, hi=0.0)), self.friction)
        self.mass = torch.where(mask, self._uniform(n, lo=1 - r["mass_share"], hi=1 + r["mass_share"]), self.mass)
        self.friction_t[:, self.hand_geoms, 0] = self.friction[:, None]
        self.mass_t[:, sc.body] = self.mass * float(self.m.body_mass[sc.body])
        self.inertia_t[:, sc.body] = self.mass[:, None] * torch.as_tensor(self.m.body_inertia[sc.body], dtype=torch.float32, device=self.device)
        self.steps = torch.where(mask, 0.0, self.steps)
        self.other = torch.where(mask, 0.0, self.other)

    def _contacts(self) -> None:
        """Which kinds of bodies touch the target in each world, from the contact list of the last physics step."""
        k = torch.arange(len(self.c_world), device=self.device) < self.nacon[0]
        g = self.geom_class[self.c_geom.clamp(min=0).long()]
        hit = k & (self.c_dist < 0) & (g.min(1).values == 0)
        flags = torch.zeros((self.num_envs, 5), device=self.device)
        flags.index_put_((self.c_world.clamp(min=0).long(), g.max(1).values), hit.float(), accumulate=True)
        self.touch, self.other = (flags[:, 1:3] > 0).float(), (flags[:, 4] > 0).float()

    def state(self) -> K.State:
        b, s, sc = self.sc.body, self.sc.site, self.sc
        obj_mat = self.xmat[:, b]
        return K.State(
            q=self.qpos[:, self.q_adr], qd=self.qvel[:, self.v_adr], target=self.target, action=self.action,
            grip_pos=self.site_xpos[:, s], grip_mat=self.site_xmat[:, s], obj_pos=self.xipos[:, b], obj_mat=obj_mat,
            obj_vel=self.qvel[:, sc.obj_v:sc.obj_v + 6], grasp_point=self.xpos[:, b] + obj_mat @ self.grasp_local,
            z0=self.z0, step=self.steps, touch=self.touch, other=self.other,
            neighbours_m=(self.xpos[:, self.neighbours] - self.neigh0).norm(dim=2).sum(1),
            friction=self.friction, mass=self.mass)

    def _obs(self) -> dict[str, torch.Tensor]:
        policy, critic = K.observe(self.state(), self.sc.frame)
        return {"policy": policy, "critic": critic}

    def reset(self, **_):
        self.reset_worlds(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        wp.capture_launch(self._poses)
        return self._obs(), {}

    def step(self, action: torch.Tensor):
        f, last = self.sc.frame, self.action.clone()
        self.action = action.detach().clamp(-1, 1).clone()
        self.target = K.next_target(self.action, self.target, self.qpos[:, self.q_adr], f)
        self.ctrl[:, self.act] = K.motor_command(self.target, self.bias[:, self.v_adr[:7]], f)
        wp.capture_launch(self._physics)
        wp.capture_launch(self._poses)
        self.steps = self.steps + 1
        self._contacts()
        s = self.state()
        # A world whose numbers are not finite ends without reward. A world whose target left the table ends too.
        broken = ~torch.isfinite(self.qpos).all(1) | ~torch.isfinite(self.qvel).all(1)
        lost = (s.obj_pos[:, 2] < self.z0 - 0.1) | ((s.obj_pos - s.grip_pos).norm(dim=1) > 1.0)
        rew, terms = K.reward(s, f, last)
        rew = torch.where(broken, 0.0, rew)
        won = K.success(s, f) & ~broken
        done = broken | lost | (self.steps >= K.STEPS)
        info = {f"reward/{k}": torch.where(broken, 0.0, v) for k, v in terms.items()}
        c = self.curriculum
        if done.any():                                       # only a full episode counts as won
            c.record(float((won & done).sum()), int(done.sum()), need=self.num_envs)
            self.reset_worlds(done)
            wp.capture_launch(self._poses)
        info |= {"success_now": won.float(), "curriculum/level": float(c.level), "curriculum/success_rate": c.success_rate,
                 "curriculum/friction_low": c.ranges()["friction_low"], "broken_worlds": broken.float()}
        # The policy sees the clock, so the end of the time is a real end: no value is added after it.
        return self._obs(), rew, done, torch.zeros_like(done), info

    def close(self) -> None:
        pass
