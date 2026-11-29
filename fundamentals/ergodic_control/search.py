"""Robot application: the TurtleBot3 Lime searches its room for one hidden object.

Plain words. Somebody lost an object in the room. A belief map says where it probably is. The robot has a
sensor that sees a disc around it; walls block the view. The robot drives until the sensor detects the object.
Question: which driving strategy finds the object soonest?

The paper describes this use (section 6.1, pages 104-105: search with a probability density of the target
location, binary sensors with low information). All of the code and the numbers of this file are ours.

Model.
    room         isaac-sim/lime_lab/mapping.py `build_ground_truth_grid` (maps.lime_room)
    robot        systems.LimeDiffDrive (Lime wheel geometry and limits)
    sensor       a disc of radius `radius` with line of sight. While a cell is in view, the sensor detects an
                 object in that cell with the rate `rate` (1/s). rate = inf: the first look detects it.
    belief       probability of the object for each cell. After a time tau in view without a detection,
                 Bayes' rule multiplies the belief of the cell by exp(-rate * tau).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fundamentals.ergodic_control import maps
from fundamentals.ergodic_control.baselines import (GreedyController, Navigator, RandomWalkController,
                                                    WaypointController, lanes_for_spacing,
                                                    lawnmower_waypoints)
from fundamentals.ergodic_control.hedac import Hedac, HedacController
from fundamentals.ergodic_control.systems import LimeDiffDrive, simulate


@dataclass
class Sensor:
    radius: float = 0.40          # meters (ours: an assumed detection range for a small object)
    rate: float = np.inf          # detections per second while the object is in view


class SearchTracker:
    """Keeps, for each cell, the time it was in view. Gives the detection probability and the posterior."""

    def __init__(self, workspace: maps.Workspace, belief_mass: np.ndarray, sensor: Sensor, dt: float):
        self.ws, self.grid, self.sensor, self.dt = workspace, workspace.grid, sensor, dt
        self.belief = belief_mass / belief_mass.sum()          # probability for each cell (sums to 1)
        self.dwell = np.zeros(self.grid.shape)                 # seconds in view
        half = int(np.ceil(sensor.radius / self.grid.resolution))
        dr, dc = np.mgrid[-half:half + 1, -half:half + 1]
        self._dr, self._dc = dr.ravel(), dc.ravel()
        self._centers = self.grid.centers()
        self._samples = np.linspace(0.0, 1.0, 2 * half + 2)[None, :, None]
        self.history = []                                      # detection probability after each step

    def visible(self, position):
        """(rows, cols) of the cells inside the sensor disc with a free line of sight."""
        row, col = self.grid.cell(position)
        rows, cols = row + self._dr, col + self._dc
        inside = (rows >= 0) & (rows < self.grid.shape[0]) & (cols >= 0) & (cols < self.grid.shape[1])
        rows, cols = rows[inside], cols[inside]
        centers = self._centers[rows, cols]
        position = np.asarray(position, dtype=float)
        near = np.linalg.norm(centers - position, axis=1) <= self.sensor.radius
        rows, cols, centers = rows[near], cols[near], centers[near]
        points = position + self._samples * (centers[:, None, :] - position)      # (cells, samples, 2)
        p_rows, p_cols = self.grid.cells(points.reshape(-1, 2))
        blocked = self.ws.occupied[p_rows, p_cols].reshape(len(rows), -1).any(axis=1)
        return rows[~blocked], cols[~blocked]

    def observe(self, position) -> None:
        rows, cols = self.visible(position)
        self.dwell[rows, cols] += self.dt
        self.history.append(self.detection_probability())

    def miss(self) -> np.ndarray:
        """For each cell: the probability of no detection up to now, if the object is in that cell."""
        if np.isinf(self.sensor.rate):
            return (self.dwell == 0.0).astype(float)
        return np.exp(-self.sensor.rate * self.dwell)

    def detection_probability(self) -> float:
        return float(np.sum(self.belief * (1.0 - self.miss())))

    def posterior(self) -> np.ndarray:
        """The belief after the sensor found nothing up to now (Bayes' rule), as a probability for each cell."""
        post = self.belief * self.miss()
        total = post.sum()
        return post / total if total > 0.0 else post


def random_belief(rng: np.random.Generator, workspace: maps.Workspace, hotspots: int = 3,
                  uniform_share: float = 0.15, floor: np.ndarray | None = None):
    """A prior belief: a few Gaussian hotspots at free places plus a flat share. Returns the cell probabilities.

    The object can lie in each cell of the floor that holds no obstacle (`floor`, default: not occupied).
    """
    floor = ~workspace.occupied if floor is None else floor
    centers = workspace.grid.centers()
    candidates = centers[workspace.free]
    means = candidates[rng.choice(len(candidates), size=hotspots, replace=False)]
    sigmas = rng.uniform(0.25, 0.55, size=hotspots)
    weights = rng.dirichlet(np.full(hotspots, 4.0))
    mixture = maps.GaussianMixture(means, np.array([s**2 * np.eye(2) for s in sigmas]), weights)
    density = maps.density_on_grid(workspace, mixture.pdf, uniform_share=uniform_share, mask=floor)
    return density * workspace.grid.cell_area, mixture


def make_controller(method: str, system, workspace, tracker: SearchTracker, dt: float, start,
                    rng: np.random.Generator, navigator: Navigator | None = None, diffusion: float = 0.3):
    """Builds one search strategy. `method` is hedac, hedac_exp, lawnmower, random_walk or greedy."""
    sensor = tracker.sensor
    belief_density = tracker.belief / workspace.grid.cell_area
    if method in ("hedac", "hedac_exp"):
        target = maps.detection_density(workspace, belief_density, sensor.radius)
        rate = 1.0 if np.isinf(sensor.rate) else sensor.rate
        hedac = Hedac(workspace, target, diffusion=diffusion, agent_sigma=0.5 * sensor.radius,
                      source="relu2" if method == "hedac" else "exp",
                      exp_gain=rate * np.pi * sensor.radius**2)
        return HedacController(hedac, system, dt)
    if method == "lawnmower":
        waypoints = lawnmower_waypoints(workspace, lanes_for_spacing(workspace, 1.8 * sensor.radius), start)
        return WaypointController(system, workspace, waypoints, navigator=navigator)
    if method == "random_walk":
        return RandomWalkController(system, workspace, rng, dt)
    if method == "greedy":
        def density():
            return maps.detection_density(workspace, tracker.posterior() / workspace.grid.cell_area, sensor.radius)
        return GreedyController(system, workspace, density, dt, replan_seconds=2.0, navigator=navigator)
    raise ValueError(f"unknown search method: {method}")


def run_search(method: str, workspace: maps.Workspace, belief_mass: np.ndarray, sensor: Sensor, start,
               seconds: float, dt: float, rng: np.random.Generator, object_cell=None, uniform_draw=None,
               navigator: Navigator | None = None, diffusion: float = 0.3) -> dict:
    """Runs one search. Returns the detection curve, the expected time to detect and the path.

    expected_time = integral of (1 - P_detect(t)) dt up to `seconds`. This is the mean time to detect over
    all object places of the belief, with the time of a failed search set to `seconds`.
    object_cell and uniform_draw fix one hidden object: the result then holds its detection time (or None).
    """
    system = LimeDiffDrive()
    tracker = SearchTracker(workspace, belief_mass, sensor, dt)
    x0 = system.initial_state(start, 0.0)
    controller = make_controller(method, system, workspace, tracker, dt, start, rng, navigator, diffusion)
    steps = int(round(seconds / dt))
    object_dwell = []

    def on_step(k, x):
        tracker.observe(x[:2])
        if object_cell is not None:
            object_dwell.append(tracker.dwell[object_cell])

    rollout = simulate(system, controller, x0, steps, dt, workspace=workspace, on_step=on_step)
    curve = np.array(tracker.history)
    result = {
        "method": method,
        "curve": curve,
        "expected_time": float(np.sum(1.0 - curve) * dt),
        "p_detect_end": float(curve[-1]),
        "time_to_half": _first_time(curve, 0.5, dt),
        "time_to_90": _first_time(curve, 0.9, dt),
        "path_length": rollout.path_length,
        "blocked_steps": rollout.blocked_steps,
        "compute_seconds": rollout.compute_seconds,
        "states": rollout.states,
    }
    if object_cell is not None:
        dwell = np.array(object_dwell)
        if np.isinf(sensor.rate):
            hit = dwell > 0.0
        else:
            hit = 1.0 - np.exp(-sensor.rate * dwell) >= uniform_draw
        result["object_time"] = float((np.argmax(hit) + 1) * dt) if hit.any() else None
    return result


def _first_time(curve: np.ndarray, level: float, dt: float):
    above = curve >= level
    return float((np.argmax(above) + 1) * dt) if above.any() else None
