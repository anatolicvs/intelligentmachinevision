"""Scripted gaits: the motion data of the lesson.

Character animation learns from motion capture: clips of poses, recorded from an actor. We have no
license-free motion capture of a Go1, so a script writes the clips. A clip here has the same content as
a motion capture clip: joint angles for each frame, the root velocity, and foot contacts. The script
also knows the gait phase, which motion capture does not give. The lesson uses that phase only as the
truth to check a learned phase against.

Gait model (our own, in the style of textbook foot-trajectory gaits):
  - each leg has a phase in cycles, the gait phase plus a fixed offset for the leg;
  - for a share `duty` of the cycle the foot is on the ground and moves backward under the body;
  - for the rest it swings forward and lifts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import robot

FPS = 60  # frames per second of each clip
SEQUENCE_WINDOW = 0.5  # s, the future that one prediction covers (upstream: Demos/Locomotion/Quadruped/Program.py:45)
SEQUENCE_LENGTH = 16  # frames in that window (upstream: Program.py:46)


@dataclass(frozen=True)
class Gait:
    name: str
    offsets: tuple  # phase offset of FR, FL, RR, RL in cycles
    duty: float  # share of the cycle with the foot on the ground


GAITS = {
    "trot": Gait("trot", (0.0, 0.5, 0.5, 0.0), 0.5),  # diagonal legs move together
    "pace": Gait("pace", (0.0, 0.5, 0.0, 0.5), 0.5),  # the two legs of one side move together
    "bound": Gait("bound", (0.0, 0.0, 0.5, 0.5), 0.5),  # the front legs move together, then the rear legs
    "walk": Gait("walk", (0.0, 0.5, 0.75, 0.25), 0.75),  # one foot in the air at a time
}

STANCE_HEIGHT = 0.27  # m, hip above the foot center while standing
SWING_HEIGHT = 0.09  # m, largest lift of a foot
STANCE_WIDTH = 0.02  # m, feet placed this far outward of the thigh joint


def stride_frequency(command):
    """Steps per second for a command (vx, vy, wz): faster commands take quicker steps. Hz."""
    command = np.asarray(command, dtype=float)
    speed = np.hypot(command[..., 0], command[..., 1]) + 0.25 * np.abs(command[..., 2])
    return 2.4 + 1.0 * speed


def rest_feet():
    """Foot positions of the standing pose, hip frames, shape (4, 3)."""
    rest = np.zeros((4, 3))
    rest[:, 1] = robot.SIDE * (robot.ABDUCTION_OFFSET + STANCE_WIDTH)
    rest[:, 2] = -STANCE_HEIGHT
    return rest


def _hermite(u, p0, p1, m0, m1):
    """Cubic curve from p0 to p1 over u in 0..1 with end slopes m0 and m1."""
    h00 = 2 * u**3 - 3 * u**2 + 1
    h10 = u**3 - 2 * u**2 + u
    h01 = -2 * u**3 + 3 * u**2
    h11 = u**3 - u**2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


def foot_targets(gait, psi, command, amplitude=1.0):
    """Foot positions in the hip frames, and contact flags, for gait phase psi (cycles).

    psi (T,), command (T, 3) = vx, vy (m/s) and wz (rad/s), amplitude (T,) in 0..1 (0 = standing).
    Returns feet (T, 4, 3) in meters and contact (T, 4), 1 while the foot is on the ground.
    """
    psi = np.atleast_1d(np.asarray(psi, dtype=float))
    command = np.broadcast_to(np.asarray(command, dtype=float), psi.shape + (3,))
    amplitude = np.broadcast_to(np.asarray(amplitude, dtype=float), psi.shape)
    rest = rest_feet()
    lever = robot.HIP_OFFSETS + rest  # foot position in the trunk frame, for the turn part of the stride
    freq = stride_frequency(command)
    # Velocity of the trunk over the ground at each foot: v + w x r. A stance foot moves with the opposite sign.
    vx = command[:, None, 0] - command[:, None, 2] * lever[None, :, 1]
    vy = command[:, None, 1] + command[:, None, 2] * lever[None, :, 0]
    stride = np.stack([vx, vy], axis=-1) * (gait.duty / freq)[:, None, None] * amplitude[:, None, None]
    leg_phase = (psi[:, None] + np.asarray(gait.offsets)[None, :]) % 1.0
    stance = leg_phase < gait.duty
    s = np.where(stance, leg_phase / gait.duty, 0.0)[..., None]
    u = np.where(stance, 0.0, (leg_phase - gait.duty) / (1.0 - gait.duty))[..., None]
    # Stance: a straight line from +stride/2 to -stride/2. Swing: back to +stride/2, leaving and landing
    # with the speed of the stance part, so the foot has no speed jump.
    slope = -stride * (1.0 - gait.duty) / gait.duty
    xy_stance = stride * (0.5 - s)
    xy_swing = _hermite(u, -0.5 * stride, 0.5 * stride, slope, slope)
    xy = np.where(stance[..., None], xy_stance, xy_swing)
    lift = np.where(stance, 0.0, SWING_HEIGHT * amplitude[:, None] * np.sin(np.pi * u[..., 0]) ** 2)
    feet = np.broadcast_to(rest, psi.shape + (4, 3)).copy()
    feet[..., :2] += xy
    feet[..., 2] += lift
    contact = (stance | (amplitude[:, None] < 1e-6)).astype(float)
    return feet, contact


def clip(gait="trot", command=(0.5, 0.0, 0.0), duration=4.0, start_phase=0.0, from_stand=0.0, fps=FPS):
    """One motion clip.

    from_stand > 0: the robot stands for that many seconds, then starts to step. The amplitude rises
    over 0.3 s. start_phase picks the legs that lift first (0 or 0.5 for a trot).
    Returns a dict: t (T,), q (T, 12) rad, psi (T,) cycles, freq (T,) Hz, command (T, 3), root_velocity (T, 3),
    contact (T, 4), amplitude (T,), gait (name), fps.
    """
    g = GAITS[gait]
    n = int(round(duration * fps))
    t = np.arange(n) / fps
    command = np.broadcast_to(np.asarray(command, dtype=float), (n, 3)).copy()
    amplitude = np.clip((t - from_stand) / 0.3, 0.0, 1.0) if from_stand > 0 else np.ones(n)
    freq = stride_frequency(command)
    moving = (t >= from_stand).astype(float)
    psi = start_phase + np.concatenate([[0.0], np.cumsum(freq[:-1] * moving[:-1]) / fps])
    feet, contact = foot_targets(g, psi, command, amplitude)
    q = robot.leg_ik(feet).reshape(n, 12)
    return {"t": t, "q": q, "psi": psi, "freq": freq * moving, "command": command * moving[:, None],
            "root_velocity": command * amplitude[:, None], "contact": contact, "amplitude": amplitude,
            "gait": gait, "fps": fps}


def dataset(seed=0, clips_per_gait=40, gaits=("trot",), duration=4.0, starts=40):
    """The motion data: steady clips with random commands, and clips that start from standing.

    A start clip lifts one diagonal pair first or the other, at random with equal odds. The pose and the
    command at the start are the same in both cases. This is the ambiguity that section 3 of the lesson studies.
    """
    rng = np.random.default_rng(seed)
    clips = []
    for gait in gaits:
        for _ in range(clips_per_gait):
            command = (rng.uniform(0.1, 0.8), 0.0, rng.uniform(-0.6, 0.6))
            clips.append(clip(gait, command, duration, start_phase=rng.uniform()))
        for k in range(starts):
            command = (rng.uniform(0.2, 0.8), 0.0, 0.0)
            # A start phase of 0.5 * duty puts the legs of offset 0 in mid stance; 0.5 more swaps the pairs.
            clips.append(clip(gait, command, 2.5, start_phase=0.5 * (k % 2), from_stand=rng.uniform(0.5, 1.0)))
    return clips
