"""Remove and hold: the robot takes the target off its support and holds it in the air by finger friction.

This task type is an option of robots/tidybot.py and robots/g1.py; the default task stays pick and place.
The instruction reads "pick up the X and hold it". One control tick counts as "held" when all of these hold:

1. lifted     the lowest point of the object is at least `min_height_m` above the support top
2. free       the object touches nothing but the hand: not the support, not the floor, not another object,
              not an arm link or the robot base (so no hidden second support)
3. two sides  the hand touches the object from two sides (TidyBot: left and right pad; G1: thumb and a finger)
4. removed    the object centre is outside the support top rectangle, or it moved `carry_m` horizontally
              from its start

Success: `hold_s` seconds of held ticks in a row, and within that window the object centre moves less than
`max_slip_m` in the frame of the hand. A slip above the limit starts the window again from that tick.

Force balance. While the object hangs still, the hand forces carry its weight: the contact forces of the
fingers on the object sum to m g upward. A finger presses with normal force N and can hold a tangential force
up to mu N (Coulomb). With two fingers, a still hold needs 2 mu N >= m g; while the robot accelerates the
object by a, the fingers must also give m a. The monitor logs, at each held tick, the summed normal force,
the hand force on the object against the weight, and the friction use: the tangential force of the hand
over the most it could give, sum |f_t| / sum mu f_n (1.0 means the grasp is at the edge of its friction
cones and starts to slide), plus the largest use of one contact that carries at least 5 % of the normal force.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

TASK_PICK_PLACE = "pick_and_place"
TASK_HOLD = "remove_and_hold"
TASK_TYPES = (TASK_PICK_PLACE, TASK_HOLD)


@dataclass(frozen=True)
class HoldSpec:
    min_height_m: float = 0.10   # object bottom above the support top
    carry_m: float = 0.15        # horizontal carry from the start that also counts as removed
    hold_s: float = 3.0          # seconds of held ticks in a row
    max_slip_m: float = 0.010    # in-hand motion of the object centre inside the window

    def to_json(self) -> dict:
        return {**asdict(self), "rule": "lifted, free of every non-hand contact, touched from two sides, removed "
                                        "(outside the support top or carried); hold_s in a row with slip below max_slip_m"}

    @staticmethod
    def from_json(d: dict | None) -> "HoldSpec":
        d = d or {}
        return HoldSpec(**{k: float(d[k]) for k in ("min_height_m", "carry_m", "hold_s", "max_slip_m") if k in d})

    @staticmethod
    def from_params(params: dict) -> "HoldSpec":
        """Plugin parameters hold_min_height_m, hold_carry_m, hold_s, hold_max_slip_m."""
        keys = {"hold_min_height_m": "min_height_m", "hold_carry_m": "carry_m", "hold_s": "hold_s",
                "hold_max_slip_m": "max_slip_m"}
        return HoldSpec(**{v: float(params[k]) for k, v in keys.items() if k in params})


def object_contacts(m, d, obj_geoms: set[int], hand_geoms: set[int]) -> dict:
    """Contacts of one object, split into hand and other, with the forces the hand puts on the object.

    mj_contactForce gives the force in the contact frame: row 0 of the frame is the normal from geom1 to
    geom2, and the force acts on geom2 along it (on geom1 with the opposite sign)."""
    import mujoco
    f6 = np.zeros(6)
    hand_force = np.zeros(3)
    normal_sum, tangent_sum, limit_sum, other, hand, per = 0.0, 0.0, 0.0, [], [], []
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in obj_geoms:
            peer, sign = g2, -1.0
        elif g2 in obj_geoms:
            peer, sign = g1, 1.0
        else:
            continue
        if peer in obj_geoms:
            continue
        if peer not in hand_geoms:
            other.append(peer)
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        frame = np.asarray(c.frame).reshape(3, 3)
        hand_force += sign * (frame.T @ f6[:3])
        fn, ft, mu = float(f6[0]), float(np.hypot(f6[1], f6[2])), float(c.friction[0])
        normal_sum += fn
        tangent_sum += ft
        limit_sum += mu * fn
        per.append((fn, ft / (mu * fn) if fn > 1e-9 and mu > 0 else 0.0))
        hand.append(peer)
    # Friction use: tangential force the hand gives over the most it could give (sum of mu f_n). The largest
    # single-contact use counts only contacts that carry at least 5 % of the normal force: a grazing contact
    # with almost no normal force sits on its cone edge and says nothing about the grasp.
    big = [u for fn, u in per if fn >= 0.05 * normal_sum]
    return {"hand_geoms": hand, "other_geoms": other, "hand_force": hand_force, "normal_N": normal_sum,
            "friction_use": tangent_sum / limit_sum if limit_sum > 0 else 0.0,
            "friction_use_max": max(big, default=0.0)}


class HoldMonitor:
    """Counts held control ticks in a row and keeps the force-balance numbers of the held ticks."""

    def __init__(self, spec: HoldSpec, control_hz: float):
        self.spec, self.hz = spec, float(control_hz)
        self.reset()

    def reset(self) -> None:
        self.streak = 0
        self.best = 0
        self.ref: np.ndarray | None = None
        self.slip = 0.0
        self.slip_restarts = 0
        self.last: dict = {}
        self.ticks = 0
        self.forces: list[tuple[float, float, float, float]] = []  # normal N, |hand force| / weight, use, max use

    @property
    def need(self) -> int:
        return int(np.ceil(self.spec.hold_s * self.hz - 1e-9))

    def update(self, s: dict) -> bool:
        """s: lifted, free, two_sides, removed (bools), in_grip (3,), normal_N, hand_force_over_weight,
        friction_use, friction_use_max (object_contacts)."""
        self.ticks += 1
        held = bool(s["lifted"] and s["free"] and s["two_sides"] and s["removed"])
        if held:
            p = np.asarray(s["in_grip"], float)
            if self.ref is None:
                self.ref, self.streak, self.slip = p, 0, 0.0
            d = float(np.linalg.norm(p - self.ref))
            if d > self.spec.max_slip_m:  # the object moved in the hand: the window starts again here
                self.ref, self.streak, self.slip = p, 0, 0.0
                self.slip_restarts += 1
                d = 0.0
            self.streak += 1
            self.slip = max(self.slip, d)
            self.forces.append((float(s["normal_N"]), float(s["hand_force_over_weight"]), float(s["friction_use"]),
                                float(s["friction_use_max"])))
        else:
            self.streak, self.ref, self.slip = 0, None, 0.0
        self.best = max(self.best, self.streak)
        self.last = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in s.items()
                     if k in ("lifted", "free", "two_sides", "removed", "support_contact", "height_m", "carry_m")}
        return held

    @property
    def success(self) -> bool:
        return self.streak >= self.need

    def report(self) -> dict:
        f = np.asarray(self.forces) if self.forces else np.zeros((0, 4))
        return {"success": self.success, "held_s": self.streak / self.hz, "held_s_best": self.best / self.hz,
                "slip_mm": 1000.0 * self.slip, "slip_restarts": self.slip_restarts, **self.last,
                "hold_normal_N_mean": float(f[:, 0].mean()) if len(f) else None,
                "hold_force_over_weight_mean": float(f[:, 1].mean()) if len(f) else None,
                "friction_use_mean": float(f[:, 2].mean()) if len(f) else None,
                "friction_use_peak": float(f[:, 2].max()) if len(f) else None,
                "friction_use_contact_max": float(f[:, 3].max()) if len(f) else None}


def hold_failure_mode(r: dict) -> str:
    """Failure label of a remove-and-hold episode (expert log keys first, then the last monitor state)."""
    if r["success"]:
        return "none"
    if r.get("fail"):
        return r["fail"]
    if r.get("fell"):
        return "fell"
    if r.get("both_pads") is False or r.get("thumb_and_finger") is False:
        return "grasp_missed"
    if r.get("lifted_after_grasp") is False:
        return "not_lifted"
    if r.get("knocked_off"):
        return "knocked_off"
    if not r.get("two_sides", True):
        return "dropped"
    if r.get("support_contact"):
        return "touches_support"
    if not r.get("free", True):
        return "other_contact"
    if not r.get("lifted", True):
        return "too_low"
    if not r.get("removed", True):
        return "not_removed"
    if r.get("held_s_best", 0.0) > r.get("held_s", 0.0):
        return "slipped_or_released"
    return "hold_too_short"
