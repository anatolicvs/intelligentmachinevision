"""Stage 3, what the robot BELIEVES: an object-level map. One small Kalman filter for each object.

Plain words. The map is a list of object hypotheses ("tracks"). Each frame brings new detections. Then:
1. Gate: a detection can belong to a track only if it is near enough, measured in units of the uncertainty.
2. Associate: pair tracks and detections so that the sum of the distances is smallest. Each one is used one time.
3. Update: a paired track moves toward its detection. Its uncertainty shrinks. Its class belief gets one more vote.
4. Manage: a new hypothesis is "tentative". Enough hits make it "confirmed". A confirmed object that the camera
   should see, but does not see, becomes "lost". A stale hypothesis is deleted.

The method is the standard one: Kalman filter, chi-square gate, Global Nearest Neighbor, M-of-N track management.
Sources (digests of "Principles of Robot Autonomy", porabook.com):
- Kalman filter, Algorithm 1 with the Joseph form: third_party/_digests/pora/approximate-filters.md:72-80
- gate: third_party/_digests/pora/sensor-fusion.md:145-147
- Global Nearest Neighbor, Algorithm 2 (gate, cost, Hungarian algorithm, update, initiation "M hits in the last N
  frames"): third_party/_digests/pora/sensor-fusion.md:149-156
- reference book named there: Blackman and Popoli (1999), sensor-fusion.md:259
Ours: the visibility test, the class belief, the size filter, the state "lost" and all numbers in `TrackerConfig`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from perception.object_map.detector import Detection, position_sigma
from perception.object_map.scene import CLASS_NAMES, WORKSPACE, Observation, project

CLASS_IDS = sorted(CLASS_NAMES)  # the order of the entries of a class belief


class TrackState(IntEnum):
    TENTATIVE = 1  # seen, but not often enough: it can be a ghost
    CONFIRMED = 2  # the robot believes that this object exists
    LOST = 3  # believed before, but not seen where the camera should see it


STATE_NAMES = {TrackState.TENTATIVE: "tentative", TrackState.CONFIRMED: "confirmed", TrackState.LOST: "lost"}


@dataclass
class TrackerConfig:
    gate_probability: float = 0.99  # a correct pair passes the gate with this probability
    sigma_at_1m: float = 0.020  # assumed position noise of the detector at 1 m [m], grows with depth squared
    sigma_floor: float = 0.010  # assumed error that does not depend on the depth: the partial view [m]
    process_sigma: float = 0.001  # a resting object can move this far in one frame [m]
    size_sigma: float = 0.008  # assumed noise of one size measurement [m]
    class_error: float = 0.15  # assumed probability that a class label is wrong
    min_confidence: float = 0.25  # the map ignores a detection below this score
    workspace: tuple = WORKSPACE  # the map ignores a detection outside this box (lower corner, upper corner) [m]
    confirm_hits: int = 3  # M: hits that confirm a tentative track
    confirm_window: int = 5  # N: the M hits must come in the first N chances
    lost_after: int = 3  # misses in a row, in view, that make a confirmed track "lost"
    delete_after: int = 8  # misses in a row, in view, that delete a confirmed or lost track
    tentative_max_age: int = 20  # a tentative track with no hit for this many frames is stale: delete it
    border: float = 0.02  # part of the image at each border that the object must not touch
    occlusion_margin: float = 0.06  # a surface this much nearer than the track hides it [m]
    min_range: float = 0.15  # nearer than this the camera does not detect [m]
    max_range: float = 2.0  # farther than this the camera does not detect [m]


@dataclass
class Track:
    """One object hypothesis."""

    id: int
    position: np.ndarray  # (3,) estimated center in map coordinates [m]
    covariance: np.ndarray  # (3, 3) uncertainty of the position [m^2]
    size: np.ndarray  # (3,) estimated edge lengths of the bounding box [m]
    size_variance: np.ndarray  # (3,) uncertainty of each edge length [m^2]
    class_belief: np.ndarray  # probability of each class of CLASS_IDS
    born: int  # frame of the first detection
    state: TrackState = TrackState.TENTATIVE
    hits: int = 1  # detections that updated this track
    chances: int = 1  # frames in which a detection was possible (in view), with the first one
    misses: int = 0  # misses in a row while in view
    confirmed_at: int | None = None
    last_hit: int = 0  # frame of the newest detection that updated this track
    in_view: bool = True  # in this frame: could the camera see the object?
    updated: bool = True  # in this frame: did a detection update the track?

    @property
    def class_id(self) -> int:
        return CLASS_IDS[int(np.argmax(self.class_belief))]

    @property
    def class_confidence(self) -> float:
        return float(np.max(self.class_belief))

    @property
    def sigma(self) -> float:
        """One number for the position uncertainty: the root of the mean variance of the three axes [m]."""
        return float(np.sqrt(np.trace(self.covariance) / 3.0))


@dataclass
class Event:
    frame: int
    kind: str  # born, confirmed, lost, recovered, deleted
    track_id: int
    text: str


@dataclass
class StepReport:
    """What happened in one call of `ObjectMap.step`."""

    events: list[Event] = field(default_factory=list)
    matches: list[tuple[int, int]] = field(default_factory=list)  # (track id, index of the detection)
    deleted: list[Track] = field(default_factory=list)
    ignored: list[int] = field(default_factory=list)  # detections that the map did not use


# --------------------------------------------------------------------------- the four small tools


def kalman_predict(covariance: np.ndarray, process_sigma: float) -> np.ndarray:
    """Time moves one frame. The object rests (A = I), thus the mean stays and the uncertainty grows by Q."""
    return covariance + process_sigma**2 * np.eye(3)


def kalman_update(mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray, noise: np.ndarray):
    """One position measurement arrives (C = I). Returns the new mean and covariance (Joseph form)."""
    gain = covariance @ np.linalg.inv(covariance + noise)  # K = P S^-1 with S = P + R
    mean = mean + gain @ (measurement - mean)
    keep = np.eye(3) - gain
    covariance = keep @ covariance @ keep.T + gain @ noise @ gain.T
    return mean, 0.5 * (covariance + covariance.T)


def mahalanobis_squared(mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray, noise: np.ndarray) -> float:
    """The squared distance between a track and a detection, in units of the uncertainty S = P + R."""
    difference = measurement - mean
    return float(difference @ np.linalg.solve(covariance + noise, difference))


def gate_threshold(probability: float, dimension: int = 3) -> float:
    """For a correct pair the squared distance follows a chi-square law. 0.99 and 3 dimensions give 11.34."""
    return float(chi2.ppf(probability, dimension))


def associate(cost: np.ndarray, gate: float):
    """Global Nearest Neighbor. `cost[i, j]` is the squared distance of track i and detection j.

    Returns (pairs, tracks with no detection, detections with no track). A pair above the gate is not allowed.
    """
    n_tracks, n_detections = cost.shape
    pairs = []
    if n_tracks and n_detections:
        forbidden = 1e6
        padded = np.where(cost <= gate, cost, forbidden)
        rows, cols = linear_sum_assignment(padded)  # the Hungarian algorithm (SciPy: a Jonker-Volgenant variant)
        pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if padded[r, c] < forbidden]
    free_tracks = sorted(set(range(n_tracks)) - {r for r, _ in pairs})
    free_detections = sorted(set(range(n_detections)) - {c for _, c in pairs})
    return pairs, free_tracks, free_detections


def update_class_belief(belief: np.ndarray, reported_class: int, class_error: float) -> np.ndarray:
    """Bayes rule for the class. The label is right with probability 1 - class_error."""
    likelihood = np.full(len(CLASS_IDS), class_error / (len(CLASS_IDS) - 1))
    likelihood[CLASS_IDS.index(reported_class)] = 1.0 - class_error
    posterior = belief * likelihood
    return posterior / posterior.sum()


def measurement_noise(depth: float, config: TrackerConfig) -> np.ndarray:
    """R: the covariance that the map assumes for one detection at this depth."""
    return (position_sigma(depth, config.sigma_at_1m) ** 2 + config.sigma_floor**2) * np.eye(3)


def expected_visible(position: np.ndarray, size: np.ndarray, obs: Observation, config: TrackerConfig) -> bool:
    """Should the camera see the whole object at `position` in this frame?

    No: a part of it is outside the image, or it is out of range, or a nearer surface hides its center.
    Without this test a moving camera deletes each object that leaves the image.
    """
    u, v, depth = (float(x[0]) for x in project(position, obs.intrinsic, obs.rotation, obs.position))
    height, width = obs.depth.shape
    if not config.min_range < depth < config.max_range:
        return False
    reach = 0.5 * float(np.linalg.norm(size)) * obs.intrinsic[0] / depth  # half of the box diagonal, in pixels
    if not (config.border * width + reach <= u < (1.0 - config.border) * width - reach
            and config.border * height + reach <= v < (1.0 - config.border) * height - reach):
        return False
    seen = float(obs.depth[int(v), int(u)])
    return not (0.0 < seen < depth - config.occlusion_margin)


# --------------------------------------------------------------------------- the map


class ObjectMap:
    """The object-level map. Call `step` one time for each frame."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self.gate = gate_threshold(self.config.gate_probability)
        self.tracks: list[Track] = []
        self._next_id = 1

    def step(self, frame: int, detections: list[Detection], obs: Observation) -> StepReport:
        c, report = self.config, StepReport()
        # The map ignores a weak detection, one that the image border cuts (its center is wrong),
        # and one outside the workspace.
        lower, upper = np.asarray(c.workspace[0]), np.asarray(c.workspace[1])
        usable = [j for j, d in enumerate(detections) if d.confidence >= c.min_confidence and not d.truncated
                  and bool(np.all(d.position >= lower) and np.all(d.position <= upper))]
        report.ignored = [j for j in range(len(detections)) if j not in usable]

        # 1. Predict.
        for track in self.tracks:
            track.covariance = kalman_predict(track.covariance, c.process_sigma)
            track.updated = False

        # 2. Gate and associate.
        noises = [measurement_noise(detections[j].depth, c) for j in usable]
        cost = np.array([[mahalanobis_squared(t.position, t.covariance, detections[j].position, r)
                          for j, r in zip(usable, noises)] for t in self.tracks]).reshape(len(self.tracks), len(usable))
        pairs, free_tracks, free_detections = associate(cost, self.gate)

        # 3. Update each paired track.
        for i, k in pairs:
            track, det = self.tracks[i], detections[usable[k]]
            track.position, track.covariance = kalman_update(track.position, track.covariance, det.position, noises[k])
            gain = track.size_variance / (track.size_variance + c.size_sigma**2)  # one scalar filter for each edge
            track.size = track.size + gain * (det.size - track.size)
            track.size_variance = (1.0 - gain) * track.size_variance
            track.class_belief = update_class_belief(track.class_belief, det.class_id, c.class_error)
            track.hits += 1
            track.chances += 1
            track.misses = 0
            track.last_hit = frame
            track.in_view = track.updated = True
            report.matches.append((track.id, usable[k]))
            if track.state == TrackState.LOST:
                track.state = TrackState.CONFIRMED
                report.events.append(Event(frame, "recovered", track.id, f"track {track.id} seen again"))
            self._confirm_if_ready(track, frame, report)

        # 4. A track with no detection: count the miss only if the camera should see the object.
        for i in free_tracks:
            track = self.tracks[i]
            track.in_view = expected_visible(track.position, track.size, obs, c)
            if track.in_view:
                track.chances += 1
                track.misses += 1
            if track.state == TrackState.TENTATIVE and track.chances - track.hits > c.confirm_window - c.confirm_hits:
                self._delete(track, frame, report, f"{track.hits} hits in {track.chances} chances")
            elif track.state == TrackState.TENTATIVE and frame - track.last_hit >= c.tentative_max_age:
                self._delete(track, frame, report, f"stale, no hit for {frame - track.last_hit} frames")
            elif track.state == TrackState.CONFIRMED and track.misses >= c.lost_after:
                track.state = TrackState.LOST
                report.events.append(Event(frame, "lost", track.id,
                                           f"track {track.id} lost: in view, {track.misses} misses in a row"))
            elif track.state == TrackState.LOST and track.misses >= c.delete_after:
                self._delete(track, frame, report, f"{track.misses} misses in a row")
        self.tracks = [t for t in self.tracks if t not in report.deleted]

        # 5. A detection with no track starts a new tentative track.
        for k in free_detections:
            det = detections[usable[k]]
            belief = update_class_belief(np.full(len(CLASS_IDS), 1.0 / len(CLASS_IDS)), det.class_id, c.class_error)
            track = Track(id=self._next_id, position=det.position.copy(), covariance=noises[k].copy(),
                          size=det.size.copy(), size_variance=np.full(3, (2.0 * c.size_sigma) ** 2),
                          class_belief=belief, born=frame, last_hit=frame)
            self._next_id += 1
            self.tracks.append(track)
            report.events.append(Event(frame, "born", track.id,
                                       f"track {track.id} born: {CLASS_NAMES[det.class_id]} {det.confidence:.2f}"))
            self._confirm_if_ready(track, frame, report)
        return report

    def _confirm_if_ready(self, track: Track, frame: int, report: StepReport) -> None:
        if track.state == TrackState.TENTATIVE and track.hits >= self.config.confirm_hits:
            track.state = TrackState.CONFIRMED
            track.confirmed_at = frame
            report.events.append(Event(frame, "confirmed", track.id,
                                       f"track {track.id} confirmed: {CLASS_NAMES[track.class_id]}, "
                                       f"{track.hits} hits in {track.chances} chances"))

    def _delete(self, track: Track, frame: int, report: StepReport, reason: str) -> None:
        report.deleted.append(track)
        report.events.append(Event(frame, "deleted", track.id,
                                   f"track {track.id} deleted ({STATE_NAMES[track.state]}): {reason}"))
