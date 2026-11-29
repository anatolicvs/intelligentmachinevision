"""Stage 4, show it: one Rerun recording with one entity tree for each kind of knowledge.

Plain words. The recording keeps four things apart:
    /seen     what the robot SAW in this frame: camera pose, depth, masks, raw detections. It changes each frame.
    /belief   what the robot BELIEVES: one entity for each object hypothesis, with shape, uncertainty and state.
    /truth    what is really there. Only the simulator knows it.
    /map      the 3D map of the surfaces (TSDF mesh).
Two more trees need the truth: /eval marks ghosts, /metrics holds the plots. /log holds the track events.

Each Rerun call here was run with rerun-sdk 0.44.0. The digest third_party/_digests/rerun.md gives the source lines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from perception.object_map.detector import Detection
from perception.object_map.evaluation import score_frame
from perception.object_map.scene import CLASS_NAMES, Observation, Scene, optical_rotation
from perception.object_map.tracker import STATE_NAMES, ObjectMap, StepReport, Track, TrackState

APPLICATION_ID = "object_map"  # one id for all runs: they share the blueprint
FRAME, SIM_TIME = "frame", "sim_time"  # the two timelines

# The class id table. An AnnotationContext gives each id a label and a color.
# The colors are checked for color-blind readers on a dark surface (same hues as the figures of query.py).
CLASS_COLORS = {1: (51, 140, 237), 2: (231, 102, 36), 3: (0, 168, 136)}  # box blue, ball orange, can aqua
STATE_CLASS_ID = {TrackState.TENTATIVE: 10, TrackState.CONFIRMED: 11, TrackState.LOST: 12}
STATE_COLORS = {10: (251, 179, 21), 11: (10, 172, 35), 12: (220, 60, 61)}  # yellow, green, red
GHOST_CLASS_ID, GHOST_COLOR = 20, (226, 77, 139)  # magenta
TRUTH_COLOR = (255, 255, 255)
UNCERTAINTY_PROBABILITY = 0.95  # the ellipsoid holds the true center with this probability

# name -> (legend label, color). Each metric is one entity below /metrics.
METRICS = {
    "tracks/tentative": ("tentative", STATE_COLORS[10]),
    "tracks/confirmed": ("confirmed", STATE_COLORS[11]),
    "tracks/lost": ("lost", STATE_COLORS[12]),
    "tracks/truth": ("true objects", TRUTH_COLOR),
    "error/position_mean_mm": ("mean error [mm]", (51, 140, 237)),
    "error/position_max_mm": ("max error [mm]", (231, 102, 36)),
    "ghosts/detections": ("ghost detections", (156, 156, 156)),
    "ghosts/tracks": ("tracks with no true object", GHOST_COLOR),
    "ghosts/confirmed": ("false positives (confirmed)", STATE_COLORS[12]),
}


@dataclass(frozen=True)
class Paths:
    """The entity naming scheme: /<layer>/<kind>/<instance>/<part>. `prefix` puts one run below e.g. /run_a."""

    prefix: str = ""

    def _p(self, tail: str) -> str:
        return f"{self.prefix}/{tail}"

    @property
    def root(self) -> str:
        return self.prefix or "/"

    @property
    def camera(self) -> str:
        return self._p("seen/camera")

    @property
    def depth(self) -> str:
        return self._p("seen/camera/depth")

    @property
    def segmentation(self) -> str:
        return self._p("seen/camera/segmentation")

    @property
    def boxes(self) -> str:
        return self._p("seen/camera/boxes")

    @property
    def detections(self) -> str:
        return self._p("seen/detections")

    @property
    def tracks(self) -> str:
        return self._p("belief/objects")

    def track(self, track_id: int) -> str:
        return self._p(f"belief/objects/{track_id:03d}")

    @property
    def associations(self) -> str:
        return self._p("belief/associations")

    @property
    def truth(self) -> str:
        return self._p("truth")

    def truth_object(self, name: str) -> str:
        return self._p(f"truth/objects/{name}")

    @property
    def mesh(self) -> str:
        return self._p("map/mesh")

    @property
    def ghosts(self) -> str:
        return self._p("eval/ghosts")

    def metric(self, name: str) -> str:
        return self._p(f"metrics/{name}")

    @property
    def events(self) -> str:
        return self._p("log/tracks")


def annotation_context(truth: bool = False) -> rr.AnnotationContext:
    """Class ids to labels and colors. The truth tree gets its own table: same labels, all white."""
    rows = [rr.AnnotationInfo(id=0, label="background", color=(40, 40, 40))]
    rows += [rr.AnnotationInfo(id=k, label=name, color=TRUTH_COLOR if truth else CLASS_COLORS[k])
             for k, name in CLASS_NAMES.items()]
    if not truth:
        rows += [rr.AnnotationInfo(id=STATE_CLASS_ID[s], label=STATE_NAMES[s], color=STATE_COLORS[STATE_CLASS_ID[s]])
                 for s in TrackState]
        rows.append(rr.AnnotationInfo(id=GHOST_CLASS_ID, label="ghost", color=GHOST_COLOR))
    return rr.AnnotationContext(rows)


def shape(class_id: int, half_size, **style):
    """The primitive that matches the class: a box, a ball (ellipsoid) or a can (cylinder along z)."""
    half_size = np.asarray(half_size, dtype=np.float32)
    if class_id == 1:
        return rr.Boxes3D(half_sizes=[half_size], **style)
    if class_id == 2:
        return rr.Ellipsoids3D(half_sizes=[half_size], **style)
    return rr.Cylinders3D(lengths=[2.0 * half_size[2]], radii=[0.5 * (half_size[0] + half_size[1])], **style)


def covariance_ellipsoid(covariance: np.ndarray, probability: float = UNCERTAINTY_PROBABILITY):
    """A 3 x 3 covariance as an ellipsoid: half axes [m] and a quaternion (x, y, z, w).

    The eigenvectors give the directions. The half axes are sqrt(eigenvalue * chi-square quantile).
    """
    values, vectors = np.linalg.eigh(covariance)
    if np.linalg.det(vectors) < 0.0:
        vectors[:, 0] *= -1.0  # make it a rotation, not a reflection
    half_axes = np.sqrt(np.maximum(values, 0.0) * chi2.ppf(probability, 3))
    return half_axes.astype(np.float32), Rotation.from_matrix(vectors).as_quat()


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """One normal for each vertex: the sum of the normals of its triangles, weighted by area."""
    triangles = vertices[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


class MapLogger:
    """Writes one run into a Rerun recording stream. Call `log_static` one time, then `log_frame` for each frame."""

    def __init__(self, recording: rr.RecordingStream, scene: Scene, prefix: str = "") -> None:
        self.rec, self.scene, self.paths = recording, scene, Paths(prefix)
        self._truth_shown: set[str] = set()
        self._shape_class: dict[int, int] = {}
        self._metric_rows: dict[str, list[tuple[int, float]]] = {name: [] for name in METRICS}

    # ----------------------------------------------------------------------- data that does not change

    def log_static(self) -> None:
        """Scene setting: logged one time with static=True, valid on each timeline."""
        rec, paths = self.rec, self.paths
        rec.log(paths.root, rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)  # the map frame: z is up
        rec.log(paths.root, annotation_context(), static=True)
        rec.log(paths.truth, annotation_context(truth=True), static=True)  # nearest ancestor wins
        fx, fy, cx, cy = self.scene.intrinsic
        width, height = self.scene.config.resolution
        rec.log(paths.camera, rr.Pinhole(focal_length=[fx, fy], principal_point=[cx, cy], width=width, height=height,
                                         image_plane_distance=0.15), static=True)
        for name, (label, color) in METRICS.items():
            rec.log(paths.metric(name), rr.SeriesLines(colors=[color], names=[label], widths=[2.0]), static=True)

    # ----------------------------------------------------------------------- one frame

    def log_frame(self, obs: Observation, detections: list[Detection], mask: np.ndarray, object_map: ObjectMap,
                  report: StepReport, mesh: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
        """Log all layers of one frame. Returns the score of the frame against the truth."""
        rec, paths = self.rec, self.paths
        rec.set_time(FRAME, sequence=obs.frame)
        rec.set_time(SIM_TIME, duration=obs.time)
        truth = self.scene.present(obs.frame)
        tracks = object_map.tracks
        score = score_frame([t.position for t in tracks], [t.state == TrackState.CONFIRMED for t in tracks],
                            [t.class_id for t in tracks], [o.position for o in truth], [o.class_id for o in truth])
        self._log_seen(obs, detections, mask)
        self._log_belief(tracks, detections, report)
        self._log_truth(truth)
        if mesh is not None and len(mesh[1]):
            vertices, faces = mesh
            rec.log(paths.mesh, rr.Mesh3D(vertex_positions=vertices.astype(np.float32),
                                          triangle_indices=faces.astype(np.uint32),
                                          vertex_normals=vertex_normals(vertices, faces).astype(np.float32),
                                          albedo_factor=(150, 150, 160)))
        self._log_ghosts(tracks, score["match"])
        for event in report.events:
            level = rr.TextLogLevel.WARN if event.kind in ("lost", "deleted") else rr.TextLogLevel.INFO
            rec.log(paths.events, rr.TextLog(event.text, level=level))
        self._count(obs.frame, tracks, detections, truth, score)
        return score

    def _log_seen(self, obs: Observation, detections: list[Detection], mask: np.ndarray) -> None:
        rec, paths = self.rec, self.paths
        quaternion = Rotation.from_matrix(optical_rotation(obs.rotation)).as_quat()
        rec.log(paths.camera, rr.Transform3D(translation=obs.position, quaternion=rr.Quaternion(xyzw=quaternion)))
        # 16-bit millimeters: 2 bytes for each pixel. A float64 image needs 8.
        rec.log(paths.depth, rr.DepthImage(np.round(obs.depth * 1000.0).astype(np.uint16), meter=1000.0))
        rec.log(paths.segmentation, rr.SegmentationImage(mask, opacity=0.6))
        if not detections:  # nothing seen: clear, or the detections of the frame before stay visible
            rec.log(paths.boxes, rr.Clear(recursive=False))
            rec.log(paths.detections, rr.Clear(recursive=False))
            return
        class_ids = [d.class_id for d in detections]
        labels = [f"{CLASS_NAMES[d.class_id]} {d.confidence:.2f}" for d in detections]
        rec.log(paths.boxes, rr.Boxes2D(array=np.array([d.box2d for d in detections], dtype=np.float32),
                                        array_format=rr.Box2DFormat.XYXY, class_ids=class_ids, labels=labels))
        rec.log(paths.detections,
                rr.Points3D(np.array([d.position for d in detections], dtype=np.float32), radii=0.012,
                            class_ids=class_ids, labels=labels, show_labels=True),
                rr.AnyValues(confidence=np.array([d.confidence for d in detections], dtype=np.float32),
                             depth_m=np.array([d.depth for d in detections], dtype=np.float32)))

    def _log_belief(self, tracks: list[Track], detections: list[Detection], report: StepReport) -> None:
        rec, paths = self.rec, self.paths
        for track in report.deleted:  # the hypothesis died: end its state lane, then hide the entity and its children
            rec.log(paths.track(track.id), rr.StateChange(state=""))
            rec.log(paths.track(track.id), rr.Clear(recursive=True))
            self._shape_class.pop(track.id, None)
        for track in tracks:
            self._log_track(track)
        by_id = {t.id: t for t in tracks}
        lines = [[detections[j].position, by_id[i].position] for i, j in report.matches if i in by_id]
        if lines:  # which detection moved which object, in this frame
            rec.log(paths.associations, rr.LineStrips3D(np.array(lines, dtype=np.float32), radii=0.0015,
                                                        colors=[(200, 200, 200)]))
        else:
            rec.log(paths.associations, rr.Clear(recursive=False))

    def _log_track(self, track: Track) -> None:
        rec, path = self.rec, self.paths.track(track.id)
        state_id = STATE_CLASS_ID[track.state]
        # The numbers of the hypothesis, under stable column names. The query script reads these.
        rec.log(path,
                rr.Transform3D(translation=track.position),  # the children are drawn at the estimated center
                rr.DynamicArchetype(archetype="ObjectTrack", components={
                    "class_id": track.class_id, "class_confidence": track.class_confidence, "hits": track.hits,
                    "misses": track.misses, "sigma_mm": 1000.0 * track.sigma, "size_m": track.size}),
                rr.StateChange(state=STATE_NAMES[track.state]))
        # The shape: the primitive of the believed class, with the estimated size. Solid only when confirmed.
        if self._shape_class.get(track.id, track.class_id) != track.class_id:
            rec.log(f"{path}/shape", rr.Clear(recursive=False))  # the class changed: remove the old primitive
        self._shape_class[track.id] = track.class_id
        fill = rr.components.FillMode.Solid if track.state == TrackState.CONFIRMED else rr.components.FillMode.DenseWireframe
        rec.log(f"{path}/shape", shape(track.class_id, 0.5 * track.size, class_ids=[track.class_id], fill_mode=fill))
        # The uncertainty: the ellipsoid of the position covariance. Its color is the state.
        half_axes, quaternion = covariance_ellipsoid(track.covariance)
        rec.log(f"{path}/uncertainty", rr.Ellipsoids3D(
            half_sizes=[half_axes], quaternions=[rr.Quaternion(xyzw=quaternion)], class_ids=[state_id],
            fill_mode=rr.components.FillMode.MajorWireframe, show_labels=False))
        # The tag: a dot in the state color above the object, with id, class and class confidence.
        label = f"#{track.id} {CLASS_NAMES[track.class_id]} {track.class_confidence:.2f}"
        rec.log(f"{path}/tag", rr.Points3D([[0.0, 0.0, 0.5 * track.size[2] + 0.03]], radii=0.008,
                                           class_ids=[state_id], labels=[label], show_labels=True))

    def _log_truth(self, truth) -> None:
        """The truth changes rarely: log an object when it arrives, clear it when it leaves."""
        rec, paths = self.rec, self.paths
        present = {o.name: o for o in truth}
        for name in self._truth_shown - set(present):
            rec.log(paths.truth_object(name), rr.Clear(recursive=True))
        for name, obj in present.items():
            if name in self._truth_shown:
                continue
            rec.log(paths.truth_object(name), rr.Transform3D(translation=obj.position),
                    rr.DynamicArchetype(archetype="ObjectTruth", components={
                        "class_id": obj.class_id, "size_m": 2.0 * np.array(obj.half_size)}))
            rec.log(f"{paths.truth_object(name)}/shape", shape(
                obj.class_id, obj.half_size, class_ids=[obj.class_id], labels=[name], show_labels=False,
                fill_mode=rr.components.FillMode.MajorWireframe))
        self._truth_shown = set(present)

    def _log_ghosts(self, tracks: list[Track], match: np.ndarray) -> None:
        """Mark each track that has no true object. Only the evaluation can do this: the robot does not know."""
        ghosts = [t for t, m in zip(tracks, match) if m < 0]
        if not ghosts:
            self.rec.log(self.paths.ghosts, rr.Clear(recursive=False))
            return
        positions = np.array([t.position + [0.0, 0.0, 0.5 * t.size[2] + 0.07] for t in ghosts], dtype=np.float32)
        self.rec.log(self.paths.ghosts, rr.Points3D(positions, radii=0.012, class_ids=[GHOST_CLASS_ID] * len(ghosts),
                                                    labels=[f"ghost #{t.id}" for t in ghosts], show_labels=True))

    def _count(self, frame: int, tracks, detections, truth, score: dict) -> None:
        rows = self._metric_rows
        for state in TrackState:
            rows[f"tracks/{STATE_NAMES[state]}"].append((frame, sum(t.state == state for t in tracks)))
        rows["tracks/truth"].append((frame, len(truth)))
        if len(score["errors"]):
            rows["error/position_mean_mm"].append((frame, 1000.0 * float(score["errors"].mean())))
            rows["error/position_max_mm"].append((frame, 1000.0 * float(score["errors"].max())))
        rows["ghosts/detections"].append((frame, sum(d.truth_name is None for d in detections)))
        rows["ghosts/tracks"].append((frame, int((score["match"] < 0).sum())))
        rows["ghosts/confirmed"].append((frame, score["false_positives"]))

    # ----------------------------------------------------------------------- the end of the run

    def close(self) -> None:
        """Send each metric as one column: one call for a whole time series, not one call for each point."""
        dt = self.scene.config.dt
        for name, rows in self._metric_rows.items():
            if not rows:
                continue
            frames = [frame for frame, _ in rows]
            self.rec.send_columns(
                self.paths.metric(name),
                indexes=[rr.TimeColumn(FRAME, sequence=frames),
                         rr.TimeColumn(SIM_TIME, duration=[frame * dt for frame in frames])],
                columns=rr.Scalars.columns(scalars=[float(value) for _, value in rows]))


# --------------------------------------------------------------------------- the layout of the viewer


def _layers(paths: Paths, *names: str) -> list[str]:
    return [f"+ {paths._p(name)}/**" for name in names]


def run_views(paths: Paths, title: str = "") -> rrb.Vertical:
    """The 3D views and the plots of one run."""
    eye = rrb.EyeControls3D(position=(0.95, -0.95, 1.25), look_target=(0.0, 0.0, 0.42), eye_up=(0.0, 0.0, 1.0))

    def view3d(name: str, *layers: str, without: tuple[str, ...] = ()) -> rrb.Spatial3DView:
        return rrb.Spatial3DView(name=f"{title}{name}", origin=paths.root, eye_controls=eye,
                                 contents=_layers(paths, *layers) + [f"- {path}" for path in without])

    return rrb.Vertical(
        rrb.Tabs(
            # The map: belief, truth, surfaces and the camera. The raw detections and the depth cloud are in "1 Saw".
            view3d("Map", "belief", "truth", "map", "eval", "seen/camera", without=(paths.depth,)),
            view3d("1 Saw", "seen", "map"),  # here the depth image is a point cloud at the camera
            view3d("2 Believes", "belief", "map"),
            view3d("3 Truth and belief", "truth", "belief", "eval"),
        ),
        rrb.Horizontal(
            rrb.TimeSeriesView(name=f"{title}Tracks", origin=paths.metric("tracks")),
            rrb.TimeSeriesView(name=f"{title}Position error", origin=paths.metric("error")),
            rrb.TimeSeriesView(name=f"{title}Ghosts", origin=paths.metric("ghosts")),
        ),
        row_shares=[3, 1],
    )


def blueprint(prefix: str = "") -> rrb.Blueprint:
    """The layout: 3D map, camera image, plots, track states and the event log."""
    paths = Paths(prefix)
    camera = rrb.Tabs(
        rrb.Spatial2DView(name="Camera: depth, masks, boxes", origin=paths.camera),
        rrb.Spatial2DView(name="Camera: belief and truth in the image", origin=paths.camera,
                          contents=[f"+ {paths.depth}"] + _layers(paths, "belief", "truth")),
    )
    state_colors = rr.StateConfiguration(values=[STATE_NAMES[s] for s in TrackState],
                                         colors=[STATE_COLORS[STATE_CLASS_ID[s]] for s in TrackState])
    side = rrb.Vertical(
        camera,
        rrb.StateTimelineView(name="Track states", origin=paths.tracks, defaults=[state_colors]),
        rrb.TextLogView(name="Track events", origin=paths.events),
        row_shares=[3, 2, 2],
    )
    return rrb.Blueprint(
        rrb.Horizontal(run_views(paths), side, column_shares=[3, 2]),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed", timeline=FRAME),
    )


def comparison_blueprint(prefix_a: str, prefix_b: str) -> rrb.Blueprint:
    """Two runs side by side in one recording. Each run lives below its own prefix."""
    paths_a, paths_b = Paths(prefix_a), Paths(prefix_b)
    both = rrb.TimeSeriesView(
        name="Confirmed tracks and false positives, both runs",
        contents=[f"+ {p.metric(m)}" for p in (paths_a, paths_b) for m in ("tracks/confirmed", "ghosts/confirmed")])
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(run_views(paths_a, f"{prefix_a.strip('/')}: "), run_views(paths_b, f"{prefix_b.strip('/')}: ")),
            both,
            row_shares=[4, 1],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed", timeline=FRAME),
    )
