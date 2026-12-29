# SPDX-License-Identifier: Apache-2.0
"""The free-flight step of Project AirSim's Fast Physics, rebuilt in NumPy from the C++ source.

One call of `Drone.step(signals)` does what one simulator step does, in the same order:

    1. physics   move the body with the force and torque that the last step stored
    2. air       read the air density at the new height
    3. rotors    filter the four control signals and turn them into thrust and torque
    4. wrench    add up the rotors and store force and torque for the next step

A wrench is a force and a torque together. All axes are NED: x north, y east, z down, so "up" is
negative z. Quaternions are (w, x, y, z) and turn body axes into world axes.
Sources: physics/src/fast_physics.cpp, core_sim/src/actuators/rotor.cpp, core_sim/src/scene.cpp.
Ground contact is not part of this file: the comparison flights stay in the air.
"""
from __future__ import annotations

import numpy as np

GRAVITY = 9.80665        # m/s^2, core_sim/earth_utils.hpp
RHO_ROTOR = 1.225        # kg/m^3, rotor.hpp uses it for the maximum thrust
RHO_SEA = 1.224999       # kg/m^3, the density ratio divides by it
EARTH_RADIUS = 6378137.0


def air_density(altitude_m: float) -> float:
    """Standard atmosphere below 11 km: temperature falls 6.5 K per km, pressure follows from it."""
    height_km = EARTH_RADIUS / 1000 * (altitude_m / 1000) / (EARTH_RADIUS / 1000 + altitude_m / 1000)
    temperature = 288.15 - 6.5 * height_km
    pressure = 101325.0 * (288.15 / temperature) ** -5.255877
    return pressure / 287.053 / temperature


def quat_multiply(a, b):
    w, x, y, z = a
    W, X, Y, Z = b
    return np.array([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y,
                     w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W])


def quat_to_matrix(q):
    """Rotation matrix that turns a body vector into a world vector."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _numbers(text: str) -> np.ndarray:
    return np.array([float(v) for v in text.split()])


class Drone:
    """A rigid body with rotors, built from a Project AirSim robot configuration (a dict)."""

    def __init__(self, config: dict, position=(0.0, 0.0, 0.0), home_altitude: float = 0.0, dt: float = 0.003,
                 drag: bool = True, stale_attitude: bool = True, mass_of: str = "all links", dtype=np.float32):
        self.dt, self.home_altitude, self.drag, self.stale_attitude = dt, home_altitude, drag, stale_attitude
        self.dtype = dtype                                           # the simulator computes in 32 bit
        links = config["links"]
        # Release 1.1.0 used the frame alone. Upstream commit 567130a counts every link.
        counted = links if mass_of == "all links" else links[:1]
        self.mass = sum(link["inertial"]["mass"] for link in counted)
        self.inertia = self._inertia(links).astype(dtype)
        self.areas = sum(self._areas(link["inertial"]["aerodynamics"]) for link in links).astype(dtype)
        self.drag_factor = links[0]["inertial"]["aerodynamics"]["drag-coefficient"] / 2
        self.rotors = [self._rotor(a, dtype) for a in config["actuators"] if a["type"] == "rotor"]
        self.names = [r["name"] for r in self.rotors]
        zero = lambda n=3: np.zeros(n, dtype)
        self.position = np.array(position, dtype)
        self.quat = np.array([1, 0, 0, 0], dtype)
        self.velocity, self.rate = zero(), zero()                    # world frame, body frame
        self.accel, self.rate_accel = zero(), zero()
        self.filtered = zero(len(self.rotors))
        self.force, self.torque = zero(), zero()                     # stored for the next step

    # configuration -> numbers
    @staticmethod
    def _inertia(links) -> np.ndarray:
        """Diagonal inertia. Every other link counts as mass times squared distance from the frame."""
        root = links[0]["inertial"]
        x, y, z = _numbers(root["inertia"]["geometry"]["box"]["size"])
        inertia = root["mass"] / 12 * np.array([y * y + z * z, x * x + z * z, x * x + y * y])
        for link in links[1:]:
            x, y, z = _numbers(link["inertial"]["origin"]["xyz"])
            inertia += link["inertial"]["mass"] * np.array([y * y + z * z, x * x + z * z, x * x + y * y])
        return inertia

    @staticmethod
    def _areas(aero: dict) -> np.ndarray:
        """Area that each body axis sees: a box for the frame, a flat cylinder for a propeller."""
        geometry = aero["geometry"]
        if "box" in geometry:
            x, y, z = _numbers(geometry["box"]["size"])
            return np.array([y * z, x * z, x * y])
        r, length = geometry["cylinder"]["radius"], geometry["cylinder"]["length"]
        return np.array([2 * r * length, 2 * r * length, np.pi * r * r])

    @staticmethod
    def _rotor(actuator: dict, dtype) -> dict:
        s = actuator["rotor-settings"]
        turns = s["max-rpm"] / 60
        d = s["propeller-diameter"]
        return {
            "name": actuator["name"],
            "at": _numbers(actuator["origin"]["xyz"]).astype(dtype),
            "axis": _numbers(s["normal-vector"]).astype(dtype),
            "thrust": s["coeff-of-thrust"] * RHO_ROTOR * turns ** 2 * d ** 4,
            "torque": s["coeff-of-torque"] * RHO_ROTOR * turns ** 2 * d ** 5 / (2 * np.pi),
            "spin": 1 if s["turning-direction"] == "clock-wise" else -1,
            "lag": s["smoothing-tc"],
        }

    # one simulator step
    def drag_force(self, velocity_world: np.ndarray, rotation: np.ndarray, density: float) -> np.ndarray:
        """Each of the six faces brakes with Cd/2 * area * density * (speed normal to the face)^2."""
        body = rotation.T @ velocity_world
        speed = np.linalg.norm(body)
        normal_speed = np.abs(body)                      # only the face that meets the air counts
        seen = normal_speed > 0.1                        # kDragMinVelocity
        if not seen.any():
            return np.zeros(3, self.dtype)
        size = self.drag_factor * density * np.sum(self.areas[seen] * normal_speed[seen] ** 2)
        return rotation @ (-size * body / speed)

    def step(self, signals) -> None:
        dt = self.dt
        rotation = quat_to_matrix(self.quat)

        # 1. physics: velocity Verlet for the position, an axis-angle turn for the attitude
        velocity_mid = self.velocity + 0.5 * dt * self.accel
        rate_mid = self.rate + 0.5 * dt * self.rate_accel
        force = self.force.copy()
        if self.drag:
            force += self.drag_force(velocity_mid, rotation, air_density(self.home_altitude - self.position[2]))
        accel = force / self.mass + np.array([0, 0, GRAVITY], self.dtype)
        rate_accel = (self.torque - np.cross(rate_mid, self.inertia * rate_mid)) / self.inertia
        self.velocity = self.velocity + 0.5 * dt * (self.accel + accel)
        self.rate = self.rate + 0.5 * dt * (self.rate_accel + rate_accel)
        self.accel, self.rate_accel = accel, rate_accel
        self.position = self.position + dt * velocity_mid
        speed = np.linalg.norm(rate_mid)
        if speed > 0:
            half = 0.5 * speed * dt
            turn = np.concatenate([[np.cos(half)], np.sin(half) * rate_mid / speed])
            self.quat = quat_multiply(self.quat, turn)
            self.quat /= np.linalg.norm(self.quat)

        # 2. air at the new height
        ratio = air_density(self.home_altitude - self.position[2]) / RHO_SEA

        # 3. rotors, 4. wrench for the next step
        body_force, body_torque = np.zeros(3, self.dtype), np.zeros(3, self.dtype)
        for i, (rotor, signal) in enumerate(zip(self.rotors, signals)):
            keep = float(np.exp(-dt / rotor["lag"])) if rotor["lag"] > 0 else 0.0
            self.filtered[i] = keep * self.filtered[i] + (1 - keep) * float(self.dtype(np.clip(signal, 0, 1)))
            thrust = rotor["axis"] * self.filtered[i] * rotor["thrust"] * ratio
            body_force += thrust
            body_torque += np.cross(rotor["at"], thrust)
            body_torque += rotor["axis"] * self.filtered[i] * rotor["torque"] * ratio * rotor["spin"]
        # The simulator turns the force with the attitude from the start of the step, one step old.
        self.force = (rotation if self.stale_attitude else quat_to_matrix(self.quat)) @ body_force
        self.torque = body_torque

    def hover_signal(self) -> float:
        """Control signal at which the rotors carry the weight at the home altitude."""
        total = sum(r["thrust"] for r in self.rotors) * air_density(self.home_altitude) / RHO_SEA
        return self.mass * GRAVITY / total
