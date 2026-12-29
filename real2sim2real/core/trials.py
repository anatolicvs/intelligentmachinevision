"""Score robot trials: a judge for one trial, then stages, intervals, pairs, things per hour and one record.

"The thing is in the circle" is a weak rule: a push or a throw also passes. So the judge watches the whole trial, and
a stage counts only after the one before it. One trial gives one row: {"robot": "eyes", "seed": 1000, **judge.row()}.
The seed names the start. Every number of the summary comes from the rows, so each reader can compute it again.

Ideas (the code is our own): Isaac Lab tutorial for the SO-101 arm, `utils/evaluation.py`. INTACT, arXiv 2607.26056 v2,
appendix L. VABAR, arXiv 2611.06881, section VII-B.
"""
import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

STAGES = ("nothing", "gripped", "lifted", "over the goal", "delivered")


@dataclass
class Judge:
    """Watches one trial and keeps the furthest stage. A force below a tenth of the weight is no grip and no support.
    - gripped: both fingers press on the thing.
    - lifted: gripped, and nothing outside the robot carries it.
    - over the goal: lifted, and inside the circle. The grip may leave the circle with it and come back.
    - delivered: let go inside the circle. Then, for `hold` seconds, it is upright, still and free of the robot. The
      table carries more than nine tenths of its weight. A drop from the grip into the circle also counts.
    If the thing is outside the circle and no longer gripped, the stages begin again. The furthest one stays noted.
    >>> judge = Judge(goal=(0.3, 0), radius=0.05, weight=5.0, steady=0)
    >>> judge.see(0.0, {"left": 9.0, "right": 8.0}, place=(0, 0, 0.2), tilt=0, speed=0.1), judge.row()["stage"]
    (False, 'lifted')
    """
    goal: tuple                         # x and y of the middle of the circle, metres
    radius: float                       # metres
    weight: float                       # newtons: 9.81 times the mass
    hold: float = 2.0                   # seconds of rest until "delivered": after 1 s the hand can still knock it over
    steady: float = 0.1                 # seconds in the air until "lifted": the thing can hop before the real lift
    fingers: tuple = ("left", "right")  # the two sides of the grip, as `touch` names them
    hand: tuple = ()                    # other bodies of the robot, for example the palm
    table: str = "table"                # the body that must carry the thing at the end
    table_top: float = 0.0              # height in metres: a thing 5 cm below it is lost
    max_tilt: float = 15.0              # degrees
    max_speed: float = 0.02             # metres per second

    def __post_init__(self):
        self.now, self.furthest, self.first, self.last, self.air, self.rest = 0, 0, None, -math.inf, math.inf, math.inf
        self.max_finger = self.max_other = 0.0
        self.over = self.stood = self.fell = self.lost = self.solved_at_start = False

    def see(self, t, touch, place, tilt, speed) -> bool:
        """Judges one moment, and returns True when the trial is over: delivered, or lost.
        Call it once before the robot moves, and then about 100 times per second. With 20 calls per second, a thing
        that was only pushed passed as delivered in our test. It hopped, and during the push no call saw it on the table.
        t: seconds. touch: {body: newtons on the thing}. place: its centre (x, y, z), metres. tilt: degrees.
        speed: metres per second."""
        if self.over:
            return True
        if t <= self.last:
            raise ValueError(f"the clock must go forward, but {t} comes after {self.last}")
        little, robot = 0.1 * self.weight, {*self.fingers, *self.hand}
        press = [touch.get(finger, 0.0) for finger in self.fingers]
        other = {body: force for body, force in touch.items() if body not in robot}
        inside, upright = math.dist(place[:2], self.goal) <= self.radius, tilt <= self.max_tilt
        gripped, in_air = min(press) > little, sum(other.values()) < little
        free = other.get(self.table, 0.0) > self.weight - little and not any(touch.get(body, 0.0) > 0 for body in robot)
        self.air = min(self.air, t) if gripped and in_air else math.inf  # in the air since when?
        best = 1 if t - self.air < self.steady - 1e-9 else (3 if inside else 2)
        self.now = max(self.now, best) if gripped else (self.now if inside else 0)
        self.rest = min(self.rest, t) if self.now == 3 and free and upright and speed <= self.max_speed else math.inf
        if t - self.rest >= self.hold - 1e-9:
            self.now, t = 4, self.rest  # the wait of the judge is not the time of the robot
        if self.first is None:
            self.first, self.solved_at_start = t, inside and upright
        self.last, self.furthest = t, max(self.furthest, self.now)
        self.max_finger, self.max_other = max([self.max_finger, *press]), max([self.max_other, *other.values()])
        self.stood, self.fell = self.stood or upright, self.fell or (self.stood and not gripped and tilt > 45)
        self.lost = not place[2] > self.table_top - 0.05  # also true for "not a number", when the simulation broke
        self.over = self.lost or self.now == 4
        return self.over

    def row(self) -> dict:
        """The result as plain values. `seconds` ends when the delivered thing came to rest, or else at the last look.
        `max_other_N`: the largest force of one other body. A table that carries the thing gives the weight. A blow is
        short. A drop in our test gave 27 N with 500 calls per second, but 14 N with 100. When the grip set the same box
        down, it gave 14 N and 11 N. So compare only equal rates, and use 500 calls to see a drop."""
        return {"stage": STAGES[self.furthest], "seconds": round(float(self.last - self.first), 3),
                "max_finger_N": round(float(self.max_finger), 3), "max_other_N": round(float(self.max_other), 3),
                "fell": bool(self.fell), "lost": bool(self.lost), "solved_at_start": bool(self.solved_at_start)}


def wilson(k, n, z=1.959963984540054) -> list:
    """95 % interval: where the true rate probably lies after k successes in n trials. Few trials say little:
    24 of 40 is 60 %, but the true rate can lie anywhere from 45 to 74 %.
    >>> [round(x, 3) for x in wilson(24, 40)]
    [0.446, 0.737]
    """
    if n == 0:
        return [0.0, 1.0]
    p, size = k / n, 1 + z * z / n
    middle, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [max(0.0, (middle - half) / size), min(1.0, (middle + half) / size)]


def funnel(rows) -> dict:
    """For each robot: how many trials reached each stage. The largest step down shows where the robot fails.
    >>> funnel([{"robot": "A", "stage": "lifted"}, {"robot": "A", "stage": "delivered"}])
    {'A': {'trials': 2, 'gripped': 2, 'lifted': 2, 'over the goal': 1, 'delivered': 1}}
    """
    reached = {row["robot"]: [] for row in rows}
    for row in rows:
        reached[row["robot"]].append(STAGES.index(row["stage"]))
    return {robot: {"trials": len(got), **{name: sum(g >= i for g in got) for i, name in enumerate(STAGES) if i}}
            for robot, got in reached.items()}


def compare(first, second) -> dict:
    """Two robots on the SAME starts, each as {start: delivered or not}.
    A hard start is hard for both robots. Two separate rates contain this luck, but a pair removes it. Only starts with
    two different results tell who is better. If the robots are equally good, each such start is a coin toss. The
    number p is the chance of tosses at least this uneven (exact McNemar test). Example: 80 and 90 of 100. The two
    intervals, 71 to 87 % and 83 to 94 %, overlap. But the second robot solves all starts of the first one and ten
    more: p = 0.002. The luck of the training stays. In our results one recipe, trained four times, gave 5, 15, 34 and
    10 of 100 on clean pictures (`results/r2s2r_pi05_main_seed0.json` to `_seed3.json`). So p compares two trained
    robots, not two recipes.
    >>> compare({s: s < 80 for s in range(100)}, {s: s < 90 for s in range(100)})
    {'starts': 100, 'both': 80, 'only_first': 0, 'only_second': 10, 'none': 10, 'p': 0.001953125}
    """
    if first.keys() != second.keys():
        raise ValueError("the two robots did not get the same starts")
    both, one, two, none = (sum((bool(first[s]), bool(second[s])) == case for s in first)
                            for case in product((True, False), repeat=2))
    tail = sum(math.comb(one + two, i) for i in range(min(one, two) + 1))
    return {"starts": len(first), "both": both, "only_first": one, "only_second": two, "none": none,
            "p": min(1.0, 2 * tail / 2 ** (one + two))}


def things_per_hour(rows) -> dict:
    """3600 * delivered / seconds of ALL trials, and the median seconds of the delivered things.
    If only the delivered trials are in the sum, a failure costs nothing. The example then gives 360 per hour, not 36.
    Two things stay hidden. A longer time limit makes a failure more expensive, and the setup of a trial costs nothing.
    >>> things_per_hour([{"stage": "delivered", "seconds": 10.0}] + [{"stage": "nothing", "seconds": 30.0}] * 3)
    {'per_hour': 36.0, 'median_s': 10.0}
    """
    done, total = [r["seconds"] for r in rows if r["stage"] == "delivered"], math.fsum(r["seconds"] for r in rows)
    return {"per_hour": round(3600 * len(done) / total, 3) if total else 0.0,
            "median_s": round(statistics.median(done), 3) if done else None}


def exam(rows, controls=("does nothing", "moves at random")) -> dict:
    """Tests the rule itself: how many trials are solved before the robot moves, and how many by robots without skill?
    In the INTACT paper 38.38 % of the cube tests began already solved. A random robot reached 49 %: a weak rule.
    `close_to_zero` is True when the whole 95 % interval lies below 5 %. That needs 73 trials or more."""
    won = {"at the start": {r["seed"]: r["solved_at_start"] for r in rows}}
    won.update({who: {r["seed"]: r["stage"] == "delivered" for r in rows if r["robot"] == who} for who in controls})
    count = {name: (sum(solved.values()), len(solved)) for name, solved in won.items()}
    return {name: {"solved": k, "trials": n, "wilson95": wilson(k, n), "close_to_zero": wilson(k, n)[1] < 0.05}
            for name, (k, n) in count.items()}


def summary(rows) -> dict:
    """All numbers that follow from the rows: each robot, each pair of robots with the same starts, and the exam.
    Do not hunt for a small p. Luck alone puts up to one of 20 pairs of equal robots below 0.05, on average."""
    if len({(row["robot"], row["seed"]) for row in rows}) < len(rows):
        raise ValueError("a robot has the same start twice, so this start would count twice")
    robots, done = {}, {}
    for name, line in funnel(rows).items():
        own = [row for row in rows if row["robot"] == name]
        done[name] = {row["seed"]: row["stage"] == "delivered" for row in own}
        robots[name] = {**line, "wilson95": wilson(line["delivered"], len(own)), **things_per_hour(own),
                        **{key: max(row[key] for row in own) for key in ("max_finger_N", "max_other_N")},
                        **{key: sum(row[key] for row in own) for key in ("fell", "lost")}}
    pairs = {f"{a} / {b}": compare(done[a], done[b])
             for a, b in combinations(done, 2) if done[a].keys() == done[b].keys()}
    return {"seeds": sorted({row["seed"] for row in rows}), "robots": robots, "pairs": pairs, "exam": exam(rows)}


def record(name, date, rows, settings, weights) -> dict:
    """One evaluation as one JSON object. The caller writes the date as text. Put the time limit into `settings`: a
    failure costs it. `weights`: {robot: checkpoint file, or bytes such as b"".join(a.tobytes() for a in arrays)}. The
    record keeps only their SHA-256. This is a fingerprint: other weights give another one. Example:
    record("bottle into the circle", "2026-12-25", rows, {"time limit": 25}, {"eyes": "eyes.pt"})"""
    rows, settings = json.loads(json.dumps([rows, settings], allow_nan=False, default=lambda x: x.tolist()))
    read = lambda w: w if isinstance(w, bytes) else Path(w).read_bytes()
    return {"name": name, "date": date, "settings": settings, "summary": summary(rows), "rows": rows,
            "weights_sha256": {robot: hashlib.sha256(read(w)).hexdigest() for robot, w in weights.items()}}


def check(rec) -> dict:
    """Computes the summary of a record again from its rows. Raises an error that names each different number."""
    def flat(x, path):
        return {path: x} if not isinstance(x, dict) else {
            k: v for key in x for k, v in flat(x[key], f"{path}/{key}").items()}
    old, new = flat(rec["summary"], "summary"), flat(summary(rec["rows"]), "summary")
    wrong = [f"{key}: the file says {old.get(key, 'nothing')}, the rows give {new.get(key, 'nothing')}"
             for key in {**old, **new} if old.get(key, "nothing") != new.get(key, "nothing")]
    if wrong:
        raise ValueError("; ".join(wrong))
    return rec["summary"]
