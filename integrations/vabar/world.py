"""A small workcell that writes execution records: look, grasp, place, check.

The task: move each target tool from the tray into a box through a slot. It is a
model of the syringe-packing task of VABAR, in two dimensions and with no physics
engine. Each stage has one clear way to fail:

    look    the camera estimate is off; a near neighbor can confuse the detector
    grasp   the jaws miss the tool, hit a neighbor, or the tool slips
    place   the tool misses the slot
    box     a tool that lands on the pile blocks the slot (a jam)

Each attempt writes one `Step`. Its fields are the symbols of the paper (section
"Task Execution Records"): the true state s, the observations o, the estimate s_hat,
the action a, the contacts C, the next state, and the event e that the program sees.

All numbers of `Cell` are ours. They are set so that each failure type occurs; they
are not fitted to a result of the paper.
"""

from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from .sampler import TOOL_HALF, corners, gap, overlap

STAGES = ("perception", "grasp", "motion", "jam")


@dataclass(frozen=True)
class Cell:
    """The constants of the workcell."""

    look_sigma: float = 0.0020  # m; noise of one camera look
    occlusion_range: float = 0.030  # m; a neighbor nearer than this can confuse the detector
    confusion: float = 0.35  # chance of a confused look when the neighbor touches the tool
    jaw_tol: float = 0.006  # m; largest error across the tool at which the jaws still close on it
    along_tol: float = 0.030  # m; largest error along the tool
    jaw_half: tuple = (0.010, 0.032)  # m; half sizes of the closing gripper: along and across the tool
    grasp_offsets: tuple = (0.0, 0.030, -0.030)  # m; grasp points along the tool that the clearance check tries
    margin: float = 0.003  # m; free distance that the clearance check asks for
    slip: float = 0.03  # chance that a good grasp slips
    place_sigma: float = 0.0040  # m; error of a fast placement
    place_sigma_slow: float = 0.0015  # m; error of a slow placement
    slot_tol: float = 0.0075  # m; largest placement error that still goes through the slot
    jam: tuple = (0.0, 0.0, 0.0, 0.10, 0.25, 0.45)  # chance of a jam by the count of tools in the box
    unjam: float = 0.70  # chance that one push frees a blocked tool
    t_look: float = 0.8  # s; one camera look
    t_check: float = 1.5  # s; the clearance check
    t_grasp: float = 2.0  # s; one grasp
    t_place: float = 3.0  # s; one fast placement
    t_slow: float = 3.0  # s; more time of a slow placement
    t_unjam: float = 4.0  # s; one push


@dataclass(frozen=True)
class Policy:
    """The parameters of the robot program. An edit of the feedback loop changes one of them."""

    looks: int = 1  # camera looks for one estimate; the estimate is their median
    check_clearance: bool = False  # choose a grasp point with free space around it
    regrasp: int = 0  # more grasp attempts after a failed one
    slow_place: bool = False  # place slowly: less error, more time
    unjam: bool = False  # push a blocked tool one time before the program stops

    def label(self):
        parts = [f"looks={self.looks}"]
        parts += [name for name in ("check_clearance", "slow_place", "unjam") if getattr(self, name)]
        if self.regrasp:
            parts.append(f"regrasp={self.regrasp}")
        return ", ".join(parts)


@dataclass
class Step:
    """The execution record of one tool."""

    tool: str
    s: tuple  # true pose (x, y, yaw): privileged, only the simulator knows it
    o: list = field(default_factory=list)  # the camera looks (x, y)
    s_hat: tuple = ()  # the estimate (x, y)
    a: tuple = ()  # the commanded grasp point (x, y)
    contacts: list = field(default_factory=list)  # C: names of the tools that the gripper touched; privileged
    err_across: float = 0.0  # error of the estimate across the tool, m; privileged
    err_along: float = 0.0  # error of the estimate along the tool, m; privileged
    place_error: float = 0.0  # placement error, m; privileged
    fill: int = 0  # tools in the box before this attempt
    grasps: int = 0  # grasp attempts
    event: str = ""  # e: what the program sees: posted, grasp_failed, place_failed, blocked, not_attempted
    time_s: float = 0.0

    @property
    def posted(self):
        return self.event == "posted"


MAX_LOOKS, MAX_GRASPS = 5, 3


def draw_noise(rng):
    """All random numbers of one tool attempt. A replay with the same numbers gives the same attempt."""
    return {
        "look": rng.standard_normal((MAX_GRASPS, MAX_LOOKS, 2)),
        "confuse": rng.uniform(size=(MAX_GRASPS, MAX_LOOKS)),
        "slip": rng.uniform(size=MAX_GRASPS),
        "place": float(rng.standard_normal()),
        "jam": float(rng.uniform()),
        "unjam": float(rng.uniform()),
    }


@lru_cache(maxsize=8192)
def _shape(tool):
    return corners(tool.xy, TOOL_HALF, tool.yaw)


@lru_cache(maxsize=65536)
def _tool_gap(tool, other):
    return gap(_shape(tool), _shape(other))


def _axes(yaw):
    return np.array((np.cos(yaw), np.sin(yaw))), np.array((-np.sin(yaw), np.cos(yaw)))


def attempt(tool, neighbors, policy, cell, noise, fill, ideal=()):
    """One tool: look, grasp, place, check. Returns the Step.

    neighbors  the other tools on the tray now
    fill       tools in the box now
    ideal      stages that cannot fail in this call. The lesson uses it to ask
               "what if this stage had been perfect?" with the same random numbers.
    """
    true_xy = tool.xy
    along, across = _axes(tool.yaw)
    shapes = {n.name: _shape(n) for n in neighbors}
    nearest = min(neighbors, key=lambda n: _tool_gap(tool, n), default=None)
    p_confuse = 0.0
    if nearest is not None:
        p_confuse = cell.confusion * max(0.0, 1.0 - _tool_gap(tool, nearest) / cell.occlusion_range)
    step = Step(tool=tool.name, s=(tool.x, tool.y, tool.yaw), fill=fill)

    grasped = False
    for g in range(min(policy.regrasp, MAX_GRASPS - 1) + 1):
        step.grasps = g + 1
        # o -> s_hat: the looks and the estimate
        looks = []
        for k in range(min(policy.looks, MAX_LOOKS)):
            look = true_xy + cell.look_sigma * noise["look"][g, k]
            if nearest is not None and noise["confuse"][g, k] < p_confuse:
                look = look + 0.5 * (nearest.xy - true_xy)  # the detector mixes the two tools
            looks.append(look)
            step.time_s += cell.t_look
        estimate = true_xy.copy() if "perception" in ideal else np.median(np.array(looks), axis=0)
        step.o = [tuple(map(float, look)) for look in looks]
        step.s_hat = tuple(map(float, estimate))
        step.err_across = float(np.dot(estimate - true_xy, across))
        step.err_along = float(np.dot(estimate - true_xy, along))
        # s_hat -> a: the grasp point
        offsets = cell.grasp_offsets if policy.check_clearance else cell.grasp_offsets[:1]
        if policy.check_clearance:
            step.time_s += cell.t_check
        best, best_free = None, -1.0
        for offset in offsets:
            point = estimate + offset * along
            jaws = corners(point, cell.jaw_half, tool.yaw)
            free = min((gap(jaws, shape) for shape in shapes.values()), default=np.inf)
            if free > best_free:
                best, best_free = point, free
            if free >= cell.margin:
                break
        step.a = tuple(map(float, best))
        # a -> (s', C): the grasp
        step.time_s += cell.t_grasp
        jaws = corners(best, cell.jaw_half, tool.yaw)
        step.contacts = [name for name, shape in shapes.items() if overlap(jaws, shape)]
        on_tool = abs(step.err_across) <= cell.jaw_tol and abs(step.err_along) <= cell.along_tol
        grasped = "grasp" in ideal or (on_tool and not step.contacts and noise["slip"][g] >= cell.slip)
        if "grasp" in ideal:
            step.contacts = []
        if grasped:
            break
    if not grasped:
        step.event = "grasp_failed"
        return step

    # the placement
    sigma = cell.place_sigma_slow if policy.slow_place else cell.place_sigma
    step.time_s += cell.t_place + (cell.t_slow if policy.slow_place else 0.0)
    step.place_error = 0.0 if "motion" in ideal else float(sigma * noise["place"])
    if abs(step.place_error) > cell.slot_tol:
        step.event = "place_failed"
        return step

    # the box: (s', C) -> e
    p_jam = 0.0 if "jam" in ideal else cell.jam[min(fill, len(cell.jam) - 1)]
    if noise["jam"] < p_jam:
        if policy.unjam:
            step.time_s += cell.t_unjam
            if noise["unjam"] < cell.unjam:
                step.event = "posted"
                return step
        step.event = "blocked"
        return step
    step.event = "posted"
    return step


def true_cause(tool, neighbors, policy, cell, noise, fill):
    """The earliest stage that, made perfect, turns this failed attempt into a success.

    The same random numbers run again with one stage made perfect. The first stage for
    which the tool then reaches the box is the cause. "several" means that no single
    stage is enough.
    """
    for stage in STAGES:
        if attempt(tool, neighbors, policy, cell, noise, fill, ideal=(stage,)).posted:
            return stage
    return "several"


def run_episode(instance, policy, cell, rng, with_truth=False):
    """Runs the program on one instance. Returns {"done", "total", "time_s", "aborted", "steps", "causes"}."""
    on_tray = list(instance.tools)
    steps, causes, fill, aborted = [], [], 0, False
    for tool in instance.targets:
        if aborted:
            steps.append(Step(tool=tool.name, s=(tool.x, tool.y, tool.yaw), fill=fill, event="not_attempted"))
            causes.append("not_attempted")
            continue
        neighbors = [t for t in on_tray if t.name != tool.name]
        noise = draw_noise(rng)
        step = attempt(tool, neighbors, policy, cell, noise, fill)
        steps.append(step)
        if step.posted:
            causes.append("")
            fill += 1
            on_tray = neighbors  # the tool left the tray
        else:
            causes.append(true_cause(tool, neighbors, policy, cell, noise, fill) if with_truth else "")
            aborted = step.event == "blocked"  # a blocked slot stops the program
    return {
        "done": sum(s.posted for s in steps), "total": len(steps), "time_s": float(sum(s.time_s for s in steps)),
        "aborted": aborted, "steps": steps, "causes": causes,
    }


EVENT_TO_STAGE = {"grasp_failed": "grasp", "place_failed": "motion", "blocked": "jam"}


def diagnose_event(step, cell=None):
    """Attribution from the error message alone: the stage that reported the failure."""
    return EVENT_TO_STAGE.get(step.event, "")


def diagnose_record(step, cell):
    """Attribution from the record with the privileged state: the earliest mapping that left its tolerance."""
    if step.event != "grasp_failed":
        return EVENT_TO_STAGE.get(step.event, "")
    if abs(step.err_across) > cell.jaw_tol or abs(step.err_along) > cell.along_tol:
        return "perception"  # o -> s_hat failed first; the grasp then failed as a result
    return "grasp"


def with_edit(policy, stage):
    """The edit of the program that answers one failure source. None when no edit is left."""
    if stage == "perception" and policy.looks < 3:
        return replace(policy, looks=3)
    if stage == "grasp" and not policy.check_clearance:
        return replace(policy, check_clearance=True)
    if stage == "grasp" and policy.regrasp < 1:
        return replace(policy, regrasp=1)
    if stage == "motion" and not policy.slow_place:
        return replace(policy, slow_place=True)
    if stage == "jam" and not policy.unjam:
        return replace(policy, unjam=True)
    return None
