"""The lift task, written once for both engines: frames, observation, controller, reward and curriculum.

Training runs thousands of worlds in MuJoCo Warp (lift_env.py). The test runs one world in MuJoCo C under GuardedSim
(evaluate.py). Both fill the same `State` and call the functions of this file, so the policy sees the same numbers.
All tensors have the world index first. Positions are in the frame of the robot pedestal, so a policy does not depend
on where the scan put the origin.

Three ideas come from the lift tasks of NVlabs/Dex; the code here is our own:
- a gate: lifting pays only while the hand is at the object, so a knocked object earns nothing;
- a policy without knowledge of friction and mass, and a critic that knows both (the critic is not needed later);
- a curriculum that makes the randomization wider only after the policy succeeds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch

CONTROL_HZ = 20.0
EPISODE_S = 6.0                 # the scripted pick takes 6.1 s
STEPS = int(EPISODE_S * CONTROL_HZ)
ARM_STEP_RAD = 0.06             # largest change of an arm target in one control step
FINGER_STEP_RAD = 0.15
LEASH_RAD = 0.35                # an arm target stays this close to the measured angle
N_ACT = 8                       # seven arm joints, one finger command
N_POLICY = 3 * 8 + 3 + 6 + 3 + 6 + 3 + 6 + 1 + 1 + 8
N_CRITIC = N_POLICY + 2 + 2 + 1


@dataclass
class State:
    """What the policy, the critic and the reward read. n worlds."""
    q: torch.Tensor             # (n, 8) arm joints, first finger joint
    qd: torch.Tensor            # (n, 8)
    target: torch.Tensor        # (n, 8) joint targets of the controller, before gravity compensation
    action: torch.Tensor        # (n, 8) last action
    grip_pos: torch.Tensor      # (n, 3) world
    grip_mat: torch.Tensor      # (n, 3, 3)
    obj_pos: torch.Tensor       # (n, 3) centre of mass, world
    obj_mat: torch.Tensor       # (n, 3, 3)
    obj_vel: torch.Tensor       # (n, 6) linear, angular
    grasp_point: torch.Tensor   # (n, 3) the point of the object that the grip site should reach, world
    z0: torch.Tensor            # (n,) height of the centre of mass at the start
    step: torch.Tensor          # (n,) control steps since the start
    touch: torch.Tensor         # (n, 2) inner and outer finger touch the object
    other: torch.Tensor         # (n,) something that is no finger touches the object
    neighbours_m: torch.Tensor  # (n,) how far the other objects moved, summed
    friction: torch.Tensor      # (n,) sliding friction of the hand
    mass: torch.Tensor          # (n,) mass of the object as a share of the scanned mass

    def __post_init__(self):
        n = len(self.q)
        for f in fields(self):
            assert len(getattr(self, f.name)) == n, f.name


@dataclass(frozen=True)
class Frame:
    """Constants of one scene."""
    base_pos: torch.Tensor      # (3,)
    base_mat: torch.Tensor      # (3, 3) pedestal axes in the world
    ready: torch.Tensor         # (8,) ready pose with open fingers
    lo: torch.Tensor            # (8,) limits of the targets
    hi: torch.Tensor
    kp: torch.Tensor            # (7,) stiffness of the arm motors, N m / rad
    open_sign: float            # sign of the open finger angle
    lift_ok_m: float            # success rule of the scripted pick
    hold_radius_m: float


def observe(s: State, f: Frame) -> tuple[torch.Tensor, torch.Tensor]:
    """Policy and critic observation, both (n, ...). Lengths in metres, scaled to about one."""
    R = f.base_mat                                          # world vector v in pedestal axes: v @ R
    grip_R = R.T @ s.grip_mat
    to_obj = torch.einsum("nij,ni->nj", s.grip_mat, s.grasp_point - s.grip_pos)  # in the frame of the hand
    policy = torch.cat([
        s.q - f.ready, 0.2 * s.qd, 5 * (s.target - s.q),
        2 * (s.grip_pos - f.base_pos) @ R, grip_R[:, :, :2].flatten(1),
        5 * to_obj, (R.T @ s.obj_mat)[:, :, :2].flatten(1),
        2 * (s.obj_pos - f.base_pos) @ R, torch.cat([s.obj_vel[:, :3] @ R, 0.2 * s.obj_vel[:, 3:]], 1),
        10 * (s.obj_pos[:, 2] - s.z0)[:, None], 2 * s.step[:, None] / STEPS - 1,
        s.action], 1)
    critic = torch.cat([policy, s.touch, torch.stack([s.friction.log(), 3 * (s.mass - 1)], 1), 10 * s.neighbours_m[:, None]], 1)
    return policy, critic


def next_target(action: torch.Tensor, target: torch.Tensor, q: torch.Tensor, f: Frame) -> torch.Tensor:
    """The action moves the joint targets by a bounded step. Finger command +1 opens, -1 closes."""
    a = action.clamp(-1, 1)
    arm = target[:, :7] + ARM_STEP_RAD * a[:, :7]
    arm = torch.minimum(torch.maximum(arm, q[:, :7] - LEASH_RAD), q[:, :7] + LEASH_RAD)
    finger = target[:, 7:] + FINGER_STEP_RAD * f.open_sign * a[:, 7:]
    return torch.minimum(torch.maximum(torch.cat([arm, finger], 1), f.lo), f.hi)


def motor_command(target: torch.Tensor, gravity: torch.Tensor, f: Frame) -> torch.Tensor:
    """Position command of the motors: the target plus the angle that holds the arm (gravity: (n, 7) N m)."""
    u = torch.cat([target[:, :7] + gravity / f.kp, target[:, 7:]], 1)
    return torch.minimum(torch.maximum(u, f.lo), f.hi)


def success(s: State, f: Frame) -> torch.Tensor:
    """The rule of the scripted pick (plugins/robot_openarm.judge) at this moment."""
    near = (s.obj_pos - s.grip_pos).norm(dim=1) <= f.hold_radius_m
    return (s.obj_pos[:, 2] - s.z0 >= f.lift_ok_m) & near & (s.touch.sum(1) > 0) & (s.other == 0)


def reward(s: State, f: Frame, last_action: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Sum of the terms, and the terms. Each term is per control step."""
    dist = (s.grasp_point - s.grip_pos).norm(dim=1)
    gate = torch.exp(-(dist / 0.05) ** 2)                   # 1 at the grasp point, 0.37 at 5 cm
    both = s.touch.min(1).values
    height = (s.obj_pos[:, 2] - s.z0).clamp(0.0, 0.08) / 0.08
    upright = s.obj_mat[:, 2, 2].clamp(0.0, 1.0)
    terms = {
        "reach": 0.5 * (1 - torch.tanh(5 * dist)) + 0.5 * gate,
        "grasp": 0.5 * gate * both,
        "lift": 4.0 * gate * both * height * upright,
        "success": 3.0 * success(s, f).float(),
        "neighbours": -2.0 * (s.neighbours_m / 0.05).clamp(max=1.0),
        "action_change": -0.02 * (s.action - last_action).square().sum(1),
        "joint_speed": -0.01 * s.qd[:, :7].square().sum(1),
    }
    return sum(terms.values()), terms


@dataclass
class Curriculum:
    """Level 0 is the scanned scene with a rough hand. The last level has a slippery hand and moved objects."""
    levels: int = 20
    level: int = 0
    raise_at: float = 0.7       # share of successful episodes that opens the next level
    friction_low: tuple[float, float] = (0.8, 0.04)   # lowest hand friction, first and last level (log scale)
    jitter_m: tuple[float, float] = (0.01, 0.04)
    mass_share: tuple[float, float] = (0.0, 0.3)
    success_rate: float = 0.0
    _done: int = 0
    _won: float = 0.0

    def ranges(self) -> dict[str, float]:
        x = self.level / self.levels
        mix = lambda r: r[0] + x * (r[1] - r[0])
        return {"friction_low": math.exp(mix([math.log(v) for v in self.friction_low])),
                "jitter_m": mix(self.jitter_m), "mass_share": mix(self.mass_share)}

    def record(self, won: float, done: int, need: int) -> None:
        """Count finished episodes; after `need` of them, set the rate and maybe raise the level."""
        self._won, self._done = self._won + won, self._done + done
        if self._done >= need:
            self.success_rate = self._won / self._done
            self._won, self._done = 0.0, 0
            if self.success_rate >= self.raise_at and self.level < self.levels:
                self.level += 1
