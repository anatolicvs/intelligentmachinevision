"""A kinematic flight through the gate course: positions and attitudes for camera renders.

This is no physics flight: the X2 pose is set directly (qpos of the free joint). It gives the perception
lesson frames with known poses. The attitude follows the path: yaw along the velocity, a constant nose-down
pitch, and the bank angle of a coordinated turn, phi = atan(a_lateral / g).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline

from integrations.drone_mujoco.perception import transforms as tf
from integrations.drone_mujoco.scene import course

G = 9.81


def waypoints(layout: list[dict], lead: float = 1.0) -> np.ndarray:
    """Start, then for each gate a point `lead` m before it, its centre and a point after it, then the finish."""
    pts = [np.array(course.GATE_SPEC["start_pos"], float)]
    for g in layout:
        c = np.array(g["pos"], float)
        yaw = math.radians(g["yaw_deg"])
        n = np.array([math.cos(yaw), math.sin(yaw), 0.0])  # gate +x: the side the drone comes from
        pts += [c + lead * n, c, c - lead * n]
    pts.append(np.array(course.GATE_SPEC["finish_pos"], float))
    return np.array(pts)


def flight(layout: list[dict], speed: float = 2.0, rate: float = 30.0, pitch_deg: float = 8.0, max_roll_deg: float = 25.0):
    """Body poses T_WB (N, 4, 4) and times (N,) at constant speed along a spline through the waypoints."""
    P = waypoints(layout)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    spline = CubicSpline(s, P, bc_type="natural")
    # resample by arc length of the spline itself
    fine = np.linspace(0, s[-1], 20000)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(spline(fine), axis=0), axis=1))])
    t = np.arange(0.0, arc[-1] / speed, 1.0 / rate)
    u = np.interp(t * speed, arc, fine)
    pos = spline(u)
    vel = spline(u, 1)
    vel = vel / np.linalg.norm(vel, axis=1, keepdims=True) * speed
    acc = np.gradient(vel, 1.0 / rate, axis=0)
    poses = []
    for p, v, a in zip(pos, vel, acc):
        yaw = math.atan2(v[1], v[0])
        left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        roll = -math.atan2(float(a @ left), G)  # left turn: left side down
        roll = float(np.clip(roll, -math.radians(max_roll_deg), math.radians(max_roll_deg)))
        pitch = math.radians(pitch_deg)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        R_WF = Rz @ Ry @ Rx  # flight frame: forward-left-up
        poses.append(tf.se3(R_WF @ course.R_BODY_FROM_FLIGHT.T, p))
    return np.array(poses), t
