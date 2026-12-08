"""The admissible sampler: draw one task instance from a seed, inside fixed bounds.

An instance is a set of tools with poses on a tray. The sampler draws a pose, checks
it, and draws again when the check fails (rejection sampling). The checks are the
rules that make an instance admissible: each tool lies on the tray (the robot can
reach it) and no two tools overlap (the scene is physically possible). A level is a
set of bounds for the same sampler.

The structure follows the upstream sampler of tool hanging,
third_party/VABAR/tasks/tool_hanging/layouts.py (`sample_level2_layout`): the same
rectangle test, the same seed rule, the same limit of 4096 draws. The task, the sizes
and the bounds of the levels here are ours.
"""

import hashlib
from dataclasses import dataclass

import numpy as np

TRAY_HALF = (0.18, 0.23)  # m; the bin region of the upstream sorting documents: (:ranges ((-0.18 -0.23 0.18 0.23)))
TOOL_HALF = (0.055, 0.012)  # m; half length and half width of one tool (ours)
MAX_DRAWS = 4096  # as upstream: after that many rejected draws the sampler stops with an error


@dataclass(frozen=True)
class Level:
    """The bounds of one difficulty level."""

    name: str
    count: tuple  # (fewest, most) tools that the robot must move
    distractors: tuple  # (fewest, most) tools that the robot must leave on the tray
    clearance: float  # m; free distance that the sampler keeps around each tool
    yaw: float  # rad; largest rotation from the nominal direction
    region: float  # share of the tray where tool centers can lie, 0 to 1


LEVELS = {
    1: Level("L1", count=(2, 2), distractors=(0, 0), clearance=0.040, yaw=np.deg2rad(10.0), region=0.6),
    2: Level("L2", count=(4, 8), distractors=(1, 3), clearance=0.001, yaw=np.pi, region=1.0),
}


@dataclass(frozen=True)
class Tool:
    name: str
    x: float
    y: float
    yaw: float
    target: bool  # True: the robot must move it. False: a distractor.

    @property
    def xy(self):
        return np.array((self.x, self.y))


@dataclass(frozen=True)
class Instance:
    """One drawn task instance: the tau_i of the paper."""

    level: str  # "L1" or "L2"
    seed: int
    episode: int
    tools: tuple
    draws: int  # poses that the sampler drew, the rejected ones too

    @property
    def targets(self):
        return tuple(t for t in self.tools if t.target)

    def key(self):
        """A short fingerprint of the instance. Two equal instances have the same key."""
        text = ";".join(f"{t.name},{t.x:.9f},{t.y:.9f},{t.yaw:.9f},{int(t.target)}" for t in self.tools)
        return hashlib.sha256(text.encode()).hexdigest()[:12]


def corners(position, half, yaw, clearance=0.0):
    """The 4 corners of a rectangle with center `position`, half sizes `half` and rotation `yaw`."""
    a, b = half[0] + clearance, half[1] + clearance
    local = np.array(((a, b), (a, -b), (-a, -b), (-a, b)))
    c, s = np.cos(yaw), np.sin(yaw)
    return local @ np.array(((c, -s), (s, c))).T + np.asarray(position, dtype=float)


def overlap(a, b):
    """True when two rectangles (4 corners each) overlap. Separating-axis test.

    Two convex shapes do not overlap exactly when one edge direction of one of them
    separates them: seen along the normal of that edge, the two shadows do not touch.
    """
    for polygon in (a, b):
        for edge in (np.roll(polygon, -1, axis=0) - polygon)[:2]:
            normal = np.array((-edge[1], edge[0]))
            pa, pb = a @ normal, b @ normal
            if pa.max() < pb.min() or pb.max() < pa.min():
                return False
    return True


def gap(a, b):
    """Free distance between two rectangles (4 corners each), in m. 0 when they overlap."""
    if overlap(a, b):
        return 0.0
    best = np.inf
    for points, shape in ((a, b), (b, a)):
        start = shape
        edge = np.roll(shape, -1, axis=0) - shape
        rel = points[:, None, :] - start[None, :, :]  # each corner against each edge
        t = np.clip((rel * edge[None]).sum(axis=2) / (edge * edge).sum(axis=1)[None], 0.0, 1.0)
        nearest = start[None] + t[..., None] * edge[None]
        best = min(best, float(np.sqrt(((points[:, None, :] - nearest) ** 2).sum(axis=2)).min()))
    return best


def episode_seed(seed, episode):
    """The upstream rule: one episode draws from `seed + episode` and from nothing else."""
    return int(seed) + int(episode)


def sample_instance(level, seed, episode, tray_half=TRAY_HALF, tool_half=TOOL_HALF):
    """Draws one admissible instance of a level. The same (level, seed, episode) gives the same instance."""
    spec = LEVELS[level] if not isinstance(level, Level) else level
    rng = np.random.default_rng(episode_seed(seed, episode))
    half = np.asarray(tray_half, dtype=float)
    n_targets = int(rng.integers(spec.count[0], spec.count[1] + 1))
    n_distractors = int(rng.integers(spec.distractors[0], spec.distractors[1] + 1))
    names = [(f"tool_{i}", True) for i in range(n_targets)] + [(f"distractor_{i}", False) for i in range(n_distractors)]
    tools, occupied, draws = [], [], 0
    for name, target in names:
        for _ in range(MAX_DRAWS):
            draws += 1
            position = rng.uniform(-spec.region * half, spec.region * half)
            yaw = float(rng.uniform(-spec.yaw, spec.yaw))
            body = corners(position, tool_half, yaw)
            if not (np.all(body.min(axis=0) >= -half) and np.all(body.max(axis=0) <= half)):
                continue  # robot feasibility: the whole tool lies on the tray
            padded = corners(position, tool_half, yaw, spec.clearance)
            if any(overlap(padded, other) for other in occupied):
                continue  # physical feasibility: no tool lies in another tool
            occupied.append(padded)
            tools.append(Tool(name, float(position[0]), float(position[1]), yaw, target))
            break
        else:
            raise RuntimeError(f"no admissible pose for {name} after {MAX_DRAWS} draws")
    return Instance(spec.name, int(seed), int(episode), tuple(tools), draws)


def nearest_gap(instance, tool_half=TOOL_HALF):
    """For each target tool: the free distance to its nearest neighbor, in m. inf for a lone tool."""
    shapes = {t.name: corners(t.xy, tool_half, t.yaw) for t in instance.tools}
    out = []
    for t in instance.targets:
        others = [gap(shapes[t.name], shapes[o.name]) for o in instance.tools if o.name != t.name]
        out.append(min(others) if others else np.inf)
    return out
