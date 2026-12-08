"""Navigation: a cost map, a path through it, and a controller that follows the path.

Upstream gives this job to Nav2 (tutorial 11). Nav2 has three parts, and so has this module:

    cost map     which cells are too near to a wall for the center of the robot
    planner      the cheapest chain of free cells from the robot to the goal (A*)
    controller   the wheel command for the next moment (MPPI)

The controller is the class `Mppi` of the lesson `fundamentals/mppi`. This module gives it a
model of a differential-drive robot and a cost. Upstream uses the MPPI controller of Nav2
(`ros2_ws/src/lime_isaac_bringup/config/nav2_params.yaml:78`).
"""

import heapq
import math

import numpy as np
from scipy.ndimage import distance_transform_edt

from fundamentals.mppi.core import Mppi, MppiConfig

from . import room, sensors
from .diffdrive import wrap

# nav2_params.yaml:82-93: the limits that upstream gives to the controller.
V_MAX, W_MAX, A_MAX, AW_MAX = 0.3, 1.2, 3.0, 3.5  # m/s, rad/s, m/s^2, rad/s^2
ROBOT_RADIUS = 0.25  # m: a disc around base_footprint that holds the base (its far corner is 0.26 m away)
INFLATION, COST_SCALING = 0.30, 3.0  # m, 1/m (nav2_params.yaml:129)
OBSTACLE_RANGE = 3.0  # m: a lidar point farther away does not mark a cell (nav2_params.yaml:141)
CONTROL_DT, HORIZON, SAMPLES = 0.1, 28, 500  # upstream: 0.05 s, 56 steps, 2000 samples at 20 Hz
LOOKAHEAD = 0.5  # m: the controller aims at the path point this far ahead
XY_TOLERANCE, YAW_TOLERANCE = 0.10, 0.05  # m, rad (upstream goal checker: 0.25 m, 0.2 rad)


class Costmap:
    """The map of the room plus what the lidar found, grown by the size of the robot."""

    def __init__(self, occupied, resolution=room.MAP_RESOLUTION, origin=room.MAP_ORIGIN, robot_radius=ROBOT_RADIUS,
                 inflation=INFLATION, scaling=COST_SCALING):
        self.static, self.marks = occupied.copy(), np.zeros_like(occupied)
        self.resolution, self.origin = resolution, origin
        self.robot_radius, self.inflation, self.scaling = robot_radius, inflation, scaling
        self.update()

    def update(self):
        """lethal: the robot center cannot be here. cost: 1 at a lethal cell, then down to 0 with the distance."""
        distance = distance_transform_edt(~(self.static | self.marks)) * self.resolution
        self.lethal = distance <= self.robot_radius
        soft = np.exp(-self.scaling * (distance - self.robot_radius))
        self.cost = np.where(self.lethal, 1.0, np.where(distance < self.robot_radius + self.inflation, soft, 0.0))

    def cells(self, xy):
        xy = np.asarray(xy, dtype=float)
        col = np.floor((xy[..., 0] - self.origin[0]) / self.resolution).astype(int)
        row = np.floor((xy[..., 1] - self.origin[1]) / self.resolution).astype(int)
        return row, col

    def center(self, row, col):
        return (self.origin[0] + (col + 0.5) * self.resolution, self.origin[1] + (row + 0.5) * self.resolution)

    def lookup(self, xy):
        """(lethal, cost) at world points of any shape (..., 2). A point outside the map is lethal."""
        row, col = self.cells(xy)
        inside = (row >= 0) & (col >= 0) & (row < self.static.shape[0]) & (col < self.static.shape[1])
        row, col = np.clip(row, 0, self.static.shape[0] - 1), np.clip(col, 0, self.static.shape[1] - 1)
        return self.lethal[row, col] | ~inside, np.where(inside, self.cost[row, col], 1.0)

    def mark(self, points):
        """Marks the cells of lidar points as occupied. Returns True when a new cell came in."""
        if len(points) == 0:
            return False
        row, col = self.cells(points)
        inside = (row >= 0) & (col >= 0) & (row < self.static.shape[0]) & (col < self.static.shape[1])
        row, col = row[inside], col[inside]
        new = ~(self.static[row, col] | self.marks[row, col])
        if not new.any():
            return False
        self.marks[row[new], col[new]] = True
        self.update()
        return True


def nearest_free(lethal, cell):
    """The free cell nearest to `cell` (the cell itself when it is free)."""
    if not lethal[cell]:
        return cell
    rows, cols = np.nonzero(~lethal)
    best = np.argmin((rows - cell[0]) ** 2 + (cols - cell[1]) ** 2)
    return int(rows[best]), int(cols[best])


def astar(lethal, cost, start, goal, cost_weight=4.0):
    """The cheapest chain of cells from `start` to `goal`, or None. Cells are (row, column).

    One step costs its length times (1 + cost_weight * cost of the new cell). The search looks
    first at the cell with the lowest sum: cost so far plus straight distance to the goal.
    """
    start, goal = nearest_free(lethal, start), nearest_free(lethal, goal)
    steps = [(dr, dc, math.hypot(dr, dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
    best, parent = {start: 0.0}, {}
    queue = [(0.0, start)]
    while queue:
        _, cell = heapq.heappop(queue)
        if cell == goal:
            path = [cell]
            while cell in parent:
                cell = parent[cell]
                path.append(cell)
            return path[::-1]
        for dr, dc, length in steps:
            nxt = (cell[0] + dr, cell[1] + dc)
            if not (0 <= nxt[0] < lethal.shape[0] and 0 <= nxt[1] < lethal.shape[1]) or lethal[nxt]:
                continue
            g = best[cell] + length * (1.0 + cost_weight * cost[nxt])
            if g < best.get(nxt, math.inf):
                best[nxt], parent[nxt] = g, cell
                heapq.heappush(queue, (g + math.hypot(goal[0] - nxt[0], goal[1] - nxt[1]), nxt))
    return None


def plan_path(costmap, start_xy, goal_xy):
    """World path (N, 2) from start to goal, or None. The last point is the goal itself when it is free."""
    start = tuple(int(v) for v in costmap.cells(start_xy))
    goal = tuple(int(v) for v in costmap.cells(goal_xy))
    cells = astar(costmap.lethal, costmap.cost, start, goal)
    if cells is None:
        return None
    path = np.array([costmap.center(r, c) for r, c in cells])
    if not costmap.lethal[goal]:
        path[-1] = goal_xy
    path[0] = start_xy
    return path


def path_length(path):
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


# ------------------------------------------------------------------ the model and the cost for MPPI
def unicycle_rollout(x0, tries, u_last, dt=CONTROL_DT, **_context):
    """Drives K input sequences (K, T, 2) of (v, w) from the pose x0 = (x, y, yaw).

    Returns the poses (K, T+1, 3) and the inputs after the limits (K, T, 2).
    """
    samples, horizon, _ = tries.shape
    states, applied = np.empty((samples, horizon + 1, 3)), np.empty((samples, horizon, 2))
    state = np.broadcast_to(np.asarray(x0, dtype=float), (samples, 3)).copy()
    previous = np.broadcast_to(np.asarray(u_last, dtype=float), (samples, 2)).copy()
    states[:, 0] = state
    for t in range(horizon):
        v = np.clip(tries[:, t, 0], previous[:, 0] - A_MAX * dt, previous[:, 0] + A_MAX * dt).clip(0.0, V_MAX)
        w = np.clip(tries[:, t, 1], previous[:, 1] - AW_MAX * dt, previous[:, 1] + AW_MAX * dt).clip(-W_MAX, W_MAX)
        state = state + dt * np.stack((v * np.cos(state[:, 2]), v * np.sin(state[:, 2]), w), axis=1)
        previous = np.stack((v, w), axis=1)
        applied[:, t], states[:, t + 1] = previous, state
    return states, applied


def path_cost(states, applied, u_last, carrot, lookup, **_context):
    """One number for each rollout: far from the carrot is bad, near a wall is bad, a hit is very bad."""
    xy = states[:, 1:, :2]
    distance = np.linalg.norm(xy - carrot, axis=-1)
    lethal, soft = lookup(xy)
    turn = np.abs(np.diff(applied[:, :, 1], axis=1)).sum(axis=1)
    return (4.0 * distance[:, -1] + distance.mean(axis=1) + 0.3 * soft.mean(axis=1)
            + 100.0 * lethal.any(axis=1) + 0.02 * turn)


class Navigator:
    """Drives the robot to a goal. Call `tick` 10 times each simulated second.

    The pose comes from the simulator (the true pose). Upstream finds the pose with a particle
    filter on the map (AMCL). The obstacles that are not in the map come from the lidar.
    """

    def __init__(self, sim, occupied=None, seed=0, use_lidar=True):
        self.sim, self.use_lidar = sim, use_lidar
        self.costmap = Costmap(room.occupancy() if occupied is None else occupied)
        # feasible_plan: the plan keeps the inputs after the limits. Without it the planned speed can sink
        # below zero when the robot brakes. All rollouts then stand still and the robot stops short of the goal.
        config = MppiConfig(horizon=HORIZON, samples=SAMPLES, temperature=0.05, sigma=(0.08, 0.4), smooth_window=5,
                            feasible_plan=True)
        self.mppi = Mppi(config, unicycle_rollout, path_cost, seed=seed)
        self.goal = self.goal_yaw = self.path = None
        self.arrived = False  # True from the moment the robot is at the goal position: only the turn is left
        self.u_last, self.ticks, self.replans, self.plans = np.zeros(2), 0, 0, []

    def set_goal(self, xy, yaw=None):
        self.goal, self.goal_yaw, self.path, self.arrived = np.asarray(xy, dtype=float), yaw, None, False
        self.mppi.reset(seed=0)
        self.u_last = np.zeros(2)

    def sense(self):
        """One lidar scan into the cost map. Returns True when the map changed."""
        ranges = sensors.scan_fix(self.sim.scan())
        ranges = np.where(ranges <= OBSTACLE_RANGE, ranges, np.inf)
        return self.costmap.mark(sensors.scan_points(ranges, self.sim.lidar_pose()))

    def blocked(self):
        return bool(self.costmap.lookup(self.path)[0][1:-1].any())

    def carrot(self, position):
        """The path point LOOKAHEAD ahead of the path point that is nearest to the robot."""
        nearest = int(np.argmin(np.linalg.norm(self.path - position, axis=1)))
        ahead = np.cumsum(np.linalg.norm(np.diff(self.path[nearest:], axis=0), axis=1))
        index = int(np.searchsorted(ahead, LOOKAHEAD))
        return self.path[min(nearest + 1 + index, len(self.path) - 1)]

    def stop(self):
        self.sim.cmd_vel(0.0, 0.0)
        self.u_last = np.zeros(2)

    def tick(self):
        """One control cycle. Returns "running", "reached" or "failed"."""
        x, y, yaw = self.sim.pose()
        position = np.array([x, y])
        self.ticks += 1
        changed = self.sense() if self.use_lidar and self.ticks % 2 == 1 else False  # the lidar turns 5 times each second
        if self.path is None or (changed and self.blocked()):
            self.path = plan_path(self.costmap, position, self.goal)
            self.replans += 1
            if self.path is None:
                self.stop()
                return "failed"
            self.plans.append(self.path.copy())
        self.arrived = self.arrived or np.linalg.norm(self.goal - position) < XY_TOLERANCE
        if self.arrived:
            error = 0.0 if self.goal_yaw is None else wrap(self.goal_yaw - yaw)
            if abs(error) < YAW_TOLERANCE:
                self.stop()
                return "reached"
            self.u_last = np.array([0.0, math.copysign(min(0.8, max(0.1, 1.5 * abs(error))), error)])
        else:
            carrot = self.carrot(position)
            error = wrap(math.atan2(carrot[1] - y, carrot[0] - x) - yaw)
            if abs(error) > 0.7:  # the path starts behind or beside the robot: turn first
                self.u_last = np.array([0.0, math.copysign(min(W_MAX, 1.5 * abs(error)), error)])
                self.mppi.reset(seed=self.ticks)
            else:
                plan = self.mppi.plan((x, y, yaw), u_last=self.u_last, carrot=carrot, lookup=self.costmap.lookup)
                self.u_last = plan.inputs[0].copy()
        self.sim.cmd_vel(*self.u_last)
        return "running"
