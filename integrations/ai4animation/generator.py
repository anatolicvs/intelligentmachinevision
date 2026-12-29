"""The kinematic motion generator: features, training data and the run-time loop.

The loop follows the upstream quadruped controller (Demos/Locomotion/Quadruped/Program.py, lines 273 to
286 and 548 to 600): every 0.1 s a network reads the current pose and the command and predicts the next
0.5 s of motion as 16 poses. Between two predictions the output blends from the old sequence into the
new one. The loop never looks at a robot or at physics: it feeds on its own output.

Our pose is the vector of 12 joint angles of the Go1. Upstream uses bone positions and rotations of a
character in the root frame. Our command is (vx, vy, wz). Upstream uses a future root path of 16 samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import gaits, phase, robot

STRIDE = int(round(gaits.FPS * gaits.SEQUENCE_WINDOW / (gaits.SEQUENCE_LENGTH - 1)))  # frames between two poses
PREDICT_EVERY = gaits.FPS // 10  # frames between two predictions: 10 predictions per second, as upstream
X_DIM = 12 + 12 + 3
Y_DIM = gaits.SEQUENCE_LENGTH * 12


def joint_velocity(q, fps=gaits.FPS):
    """Backward difference, the velocity that the run-time loop can compute. (T, 12) rad/s."""
    dq = np.zeros_like(q)
    dq[1:] = (q[1:] - q[:-1]) * fps
    dq[0] = dq[1] if len(q) > 1 else 0.0
    return dq


def samples(clips):
    """Training pairs from clips. X = pose, joint velocity, command. Y = the next 0.5 s as 16 poses.

    Y starts with the current pose, as in the paper (section 4, stage 2).
    Returns X (S, 27), Y (S, 192) and info (S, 2) = clip index and frame index.
    """
    xs, ys, info = [], [], []
    span = (gaits.SEQUENCE_LENGTH - 1) * STRIDE
    for ci, c in enumerate(clips):
        q, dq = c["q"], joint_velocity(c["q"], c["fps"])
        for i in range(len(q) - span):
            xs.append(np.concatenate([q[i], dq[i], c["command"][i]]))
            ys.append(q[i: i + span + 1: STRIDE].ravel())
            info.append((ci, i))
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32), np.array(info)


@dataclass
class Rollout:
    q: np.ndarray  # (T, 12) rad, the generated reference at gaits.FPS
    command: np.ndarray  # (T, 3)
    spread: np.ndarray  # (P,) rad, mean distance between the candidates of each prediction


def rollout(model, command, q0=None, k=1, seed=0, fps=gaits.FPS):
    """Runs the generator on its own output. command (T, 3). Returns a Rollout.

    k > 1 samples k candidate futures at each prediction and keeps the one that starts nearest to the
    current pose (the selection rule of the paper, section 4, stage 2).
    """
    import torch

    command = np.asarray(command, dtype=float)
    gen = torch.Generator().manual_seed(seed)
    q = robot.leg_ik(gaits.rest_feet()).reshape(12) if q0 is None else np.asarray(q0, dtype=float)
    dq = np.zeros(12)
    old = new = None  # (start frame, sequence (16, 12))
    out, spread = [], []

    def at(seq, frame):
        start, poses = seq
        pos = min((frame - start) / STRIDE, gaits.SEQUENCE_LENGTH - 1.0)
        lo = int(np.floor(pos))
        hi = min(lo + 1, gaits.SEQUENCE_LENGTH - 1)
        return poses[lo] + (poses[hi] - poses[lo]) * (pos - lo)

    for frame in range(len(command)):
        if frame % PREDICT_EVERY == 0:
            x = torch.tensor(np.concatenate([q, dq, command[frame]])[None], dtype=torch.float32)
            cands = model.sample(x, k, gen)[0].numpy().reshape(k, gaits.SEQUENCE_LENGTH, 12).astype(float)
            spread.append(float(np.mean(np.abs(cands - cands.mean(0)))))
            best = int(np.argmin(np.sum((cands[:, 0] - q) ** 2, axis=-1)))
            old, new = new, (frame, cands[best])
        target = at(new, frame + 1)
        if old is not None:
            w = (frame + 1 - new[0]) / PREDICT_EVERY
            target = (1.0 - min(w, 1.0)) * at(old, frame + 1) + min(w, 1.0) * target
        out.append(q.copy())
        dq, q = (target - q) * fps, target
    return Rollout(q=np.array(out), command=command, spread=np.array(spread))


def stance_mask(q, tolerance=0.01):
    """Which feet a kinematic pose puts on the ground: the feet within `tolerance` m of the lowest foot."""
    z = robot.feet_in_trunk(q)[..., 2]
    return z < z.min(axis=-1, keepdims=True) + tolerance


def implied_speed(q, fps=gaits.FPS):
    """The forward speed that the stance feet of a joint sequence imply, m/s, one value for each frame.

    A foot on the ground does not move over the ground. So the trunk moves with minus the speed of the
    stance feet in the trunk frame. Animation calls a mismatch with the root speed foot sliding.
    """
    feet = robot.feet_in_trunk(q)
    v = np.gradient(feet[..., 0], axis=0) * fps
    on = stance_mask(q)
    return -(v * on).sum(-1) / np.maximum(on.sum(-1), 1)


def gait_summary(q, fps=gaits.FPS):
    """Step frequency (Hz), swing lift (m) and implied speed (m/s) of a joint sequence, from its feet."""
    feet = robot.feet_in_trunk(q)
    z = feet[..., 2] - feet[..., 2].mean(0)
    _, freq, _ = phase.fft_parameters(z.T, 1.0 / fps)
    lift = feet[..., 2].max(0) - feet[..., 2].min(0)
    return {"step_frequency_hz": float(np.mean(freq)), "lift_m": float(np.mean(lift)),
            "implied_speed_mps": float(np.mean(implied_speed(q, fps)))}
