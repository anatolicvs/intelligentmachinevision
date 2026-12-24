"""Failure recovery for the OpenArm pick: try, name the failure, recover from the failed state, verify.

The idea comes from NVlabs/Recova (arXiv 2610.01178); the code is our own. The first try uses a stale plan: the arm
goes to the place where the object was scanned, but the object has moved. The state after the failed try is the
start of the recovery. Nothing is reset: the object lies where the failed try left it, and only the motors of the arm
move it (GuardedSim). Three recoveries start from the same failed state:

repeat   the same stale plan again, without a look. The control: does a second try alone help?
look     find the object, plan a new grasp, try again.
skill    look, then search more ways to grasp: across the long side of a fallen object, from other directions, with a
         flatter hand, and with the other arm.

A look returns the pose of the simulator plus an error of sigma metres on each horizontal axis, a stand-in for a camera.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..core import audit as A
from ..plugins import robot_openarm as P
from ..robots import openarm as O
from ..robots import tidybot as T

MOVED_M = 0.005          # a shorter horizontal way counts as "not moved"
TOPPLED_DEG = 45.0
TILTS_DEG = (0.0, 15.0, 30.0, 45.0, 60.0, 70.0)  # solve_pick stops at 45
TURNS_DEG = (0.0, 30.0, -30.0, 60.0, -60.0)      # approach directions around an upright object
NEIGHBOUR_M = 0.01       # a clean pick leaves every other object within this distance of its start
RECORD_HZ = 10.0
# The instruction z of the paper: one sentence for each failure name. It labels the recorded recovery.
INSTRUCTIONS = {"missed": "Pick up the {o} where it stands now.",
                "pushed": "Pick up the {o} where it was pushed to.",
                "toppled": "Pick up the fallen {o} across its long side.",
                "slipped": "Grasp the {o} again, it slipped out of the fingers.",
                "off_table": None, "unreachable": None}  # None: no skill of this arm can help, ask a person


class RecordedSim(A.GuardedSim):
    """GuardedSim that also keeps (time, qpos, ctrl) at RECORD_HZ. frames holds the current segment."""

    def __init__(self, m, d, names):
        super().__init__(m, d, names)
        self.frames, self._every, self._k = [], max(1, int(round(1 / RECORD_HZ / m.opt.timestep))), 0

    def step(self, ctrl):
        if self._k % self._every == 0:
            self.frames.append((float(self.d.time), self.d.qpos.copy(), np.array(ctrl, float)))
        self._k += 1
        super().step(ctrl)

    def cut(self) -> dict:
        f, self.frames = self.frames, []
        return {"time": np.array([x[0] for x in f]), "qpos": np.array([x[1] for x in f]), "ctrl": np.array([x[2] for x in f])}


@dataclass
class World:
    """One episode: the model, the arm that works and the numbers that the checks need."""
    task: dict
    m: object
    d: object
    iks: dict                                # side -> ArmIK
    side: str                                # the arm that works now
    ctrl: np.ndarray                         # current motor targets
    ready: np.ndarray                        # motor targets of the ready pose
    z0: float = 0.0
    start: dict = field(default_factory=dict)  # object -> position before the first try
    sim: RecordedSim = None

    @property
    def ik(self) -> O.ArmIK:
        return self.iks[self.side]

    @property
    def target(self):
        return self.task["target"]

    def fork(self) -> "World":
        """A copy of the world in its present state, so that each strategy meets the same failure."""
        import mujoco
        d = mujoco.MjData(self.m)
        mujoco.mj_copyData(d, self.m, self.d)
        w = replace(self, d=d, ctrl=self.ctrl.copy())
        w.sim = RecordedSim(self.m, d, self.task["movable"])
        return w

    def xy(self, n: str) -> np.ndarray:
        return self.d.body(n).xipos.copy()


def tilt_deg(w: World) -> float:
    """Angle between the vertical and the axis of the object that stood upright at the start."""
    up = w.d.body(w.target).xmat.reshape(3, 3) @ w.start["up"]
    return float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))


def neighbours_touching(m, d, task) -> bool:
    """True if the target touches anything except its support."""
    return any(b != task["support"] for b in P.touching(m, d, m.body(task["target"]).id))


def begin(robot_dir: Path, seed: int, shift_m: float, tries: int = 50):
    """Start an episode with the target moved by exactly shift_m in a random direction.

    Returns (world, stale footprint, moves that were rejected). A move that puts the target into another object or
    off the table is drawn again, before the first physics step.
    """
    import mujoco
    seen = {}

    def layout(m, d):
        task = P.json.loads((Path(robot_dir) / "task.json").read_text())
        mujoco.mj_forward(m, d)
        seen["stale"] = T.footprint(m, d, m.body(task["target"]).id)
        top, rng = T.TableTop.from_json(task["table_top"]), np.random.default_rng([seed, int(round(shift_m * 1e4))])
        adr = m.jnt_qposadr[m.body(task["target"]).jntadr[0]]
        home = d.qpos[adr:adr + 2].copy()
        for k in range(tries):
            a = rng.uniform(0, 2 * np.pi)
            d.qpos[adr:adr + 2] = home + shift_m * np.array([np.cos(a), np.sin(a)])
            mujoco.mj_forward(m, d)
            if top.contains(T.footprint(m, d, m.body(task["target"]).id).center) and not neighbours_touching(m, d, task):
                seen["rejected"] = k
                return
        raise RuntimeError(f"no free place at {shift_m} m for seed {seed}")

    task, m, d, iks, ctrl = P.start_episode(robot_dir, seed, layout=layout)
    w = World(task, m, d, iks, task["arm"], ctrl.copy(), ctrl.copy())
    w.sim = RecordedSim(m, d, task["movable"])
    P._ramp(w.sim, ctrl, ctrl, 0.5)
    w.z0 = float(w.xy(w.target)[2])
    w.start = {n: w.xy(n) for n in task["movable"]}
    w.start["up"] = d.body(w.target).xmat.reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])
    return w, seen["stale"], seen["rejected"]


def look(w: World, sigma: float, rng) -> T.Footprint:
    fp = T.footprint(w.m, w.d, w.m.body(w.target).id)
    return replace(fp, center=np.asarray(fp.center) + rng.normal(0.0, sigma, 2)) if sigma else fp


def plan_pick(w: World, fp):
    """The plan of demos.openarm_pick at footprint fp: (tilt, [q_pre, q_grasp, q_lift]) or None."""
    return O.solve_pick(w.ik, fp.center, P.grasp_z(fp), np.asarray(fp.center) - O.shoulder_xy(w.m, w.d, w.side))


def plan_skill(w: World, fp):
    """Search approach directions, hand tilts and both arms. Returns (side, (tilt, [q_pre, q_grasp, q_lift])) or None.

    The fingers close at a right angle to the approach direction. So a fallen object is approached along its long side.
    """
    sides = (w.side, *(s for s in O.SIDES if s != w.side))
    lying = tilt_deg(w) > TOPPLED_DEG
    at = np.r_[np.asarray(fp.center)[:2], P.grasp_z(fp)]
    for side in sides:
        ik, out = w.iks[side], np.asarray(fp.center) - O.shoulder_xy(w.m, w.d, side)
        if np.linalg.norm(out) > O.MAX_REACH_M:
            continue
        if lying:
            long = fp.axes[int(np.argmax(fp.half))]
            ways = [long, -long] if long @ out >= 0 else [-long, long]
        else:
            ways = []
        ways += [T.rot_z(np.radians(a))[:2, :2] @ out for a in TURNS_DEG]
        for way in ways:
            for tilt in TILTS_DEG:
                R = O.grasp_frame(way, np.radians(tilt))
                for q0 in O.SEEDS:
                    q, ok = ik.solve(at, R, q0, rest=O.REST, iters=60)  # the grasp first: it fails most often
                    if not ok:
                        continue
                    for back in (0.10, 0.06):
                        pre, ok1 = ik.solve(at - back * R[:, 2], R, q, rest=O.REST, iters=60)
                        up, ok2 = ik.solve(at + [0, 0, 0.10], R, q, rest=O.REST, iters=60)
                        if ok1 and ok2:
                            return side, (tilt, [pre, q, up])
    return None


def _to(w: World, q=None, finger=None, secs: float = 1.0, payload: float = 0.0) -> None:
    c = w.ctrl.copy()
    if q is not None:
        c[w.ik.act] = w.ik.ctrl(q, payload_kg=payload)
    if finger is not None:
        c[w.m.actuator(O.name(O.FINGER_ACTUATOR[w.side])).id] = finger
    P._ramp(w.sim, w.ctrl, c, secs)
    w.ctrl = c


def grasp(w: World, plan) -> None:
    """The motion of demos.openarm_pick: above, down, close, lift, hold."""
    _, (q_pre, q_grasp, q_lift) = plan
    _to(w, q_pre, secs=1.5)
    _to(w, q_grasp, secs=1.0)
    _to(w, secs=0.3)
    _to(w, finger=O.FINGER_SQUEEZE[w.side], secs=0.8)
    _to(w, q_lift, secs=1.5, payload=float(w.m.body_subtreemass[w.m.body(w.target).id]))
    _to(w, secs=1.0)


def retreat(w: World) -> None:
    """Open the fingers, go back to the ready pose and let the scene come to rest."""
    _to(w, finger=O.FINGER_OPEN[w.side], secs=0.5)
    P._ramp(w.sim, w.ctrl, w.ready, 1.5)
    w.ctrl = w.ready.copy()
    _to(w, secs=0.5)


def verify(w: World) -> dict:
    """The success rule of demos.openarm_pick, a name for the failure, and what happened to the other objects."""
    r = P.judge(w.m, w.d, w.side, w.target, w.z0)
    moved = max((float(np.linalg.norm(w.xy(n) - w.start[n])) for n in w.task["movable"] if n != w.target), default=0.0)
    tilt, way = tilt_deg(w), float(np.linalg.norm((w.xy(w.target) - w.start[w.target])[:2]))
    if r["success"]:
        name = "success"
    elif w.xy(w.target)[2] < w.z0 - 0.15:
        name = "off_table"
    elif tilt > TOPPLED_DEG:
        name = "toppled"
    elif r["lift_m"] >= P.LIFT_OK_M:
        name = "slipped"
    else:
        name = "pushed" if way > MOVED_M else "missed"
    return {"success": r["success"], "failure": name, "lift_m": r["lift_m"], "tilt_deg": tilt, "moved_m": way,
            "neighbour_moved_m": moved, "clean": bool(r["success"] and moved <= NEIGHBOUR_M)}


def recover(w: World, strategy: str, failure: str, stale_plan, sigma: float = 0.0, rng=None, tries: int = 2) -> list[dict]:
    """Up to `tries` recoveries from the failed state in w. Returns one verdict for each try."""
    rng = rng or np.random.default_rng(0)
    rows = []
    for _ in range(tries):
        if strategy != "repeat" and INSTRUCTIONS.get(failure) is None:
            break  # the honest answer: ask a person
        w.sim.cut()
        retreat(w)
        if strategy == "repeat":
            plan = stale_plan
        else:
            fp = look(w, sigma, rng)
            if strategy == "look":
                plan = plan_pick(w, fp)
            else:
                found = plan_skill(w, fp)
                w.side, plan = found or (w.side, None)
        if plan is None:
            rows.append({"success": False, "failure": "unreachable", "clean": False})
            break
        z = None if strategy == "repeat" else INSTRUCTIONS[failure].format(o=w.target.replace("_", " "))
        grasp(w, plan)
        v = verify(w)
        rows.append({**v, "instruction": z, "after": failure, "arm": w.side, "record": w.sim.cut()})
        if v["success"]:
            break
        failure = v["failure"]
    return rows
