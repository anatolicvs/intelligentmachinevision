"""Tests of the object map lab. Each test checks one statement of the lesson (README.md in the folder above).

Run (from the repository root):
    /data/dust/group/it/crystalsfirst/aytac/rerun_env/venv/bin/python -m pytest -q perception/object_map
The tests need NumPy, SciPy, MuJoCo, scikit-image, rerun-sdk 0.44.0 and datafusion. They need no GPU and no display.
"""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("rerun", reason="use the Rerun venv, see README.md")
pytest.importorskip("datafusion", reason="the dataframe API needs the extra rerun-sdk[catalog]")

import rerun as rr  # noqa: E402
from rerun.chunk import RrdReader  # noqa: E402

from perception.object_map import query, rerun_log  # noqa: E402
from perception.object_map.compare import merge  # noqa: E402
from perception.object_map.detector import Detection, Detector, DetectorConfig, detection_mask, position_sigma  # noqa: E402
from perception.object_map.evaluation import match_to_truth, precision_recall, score_frame  # noqa: E402
from perception.object_map.run import run_scenario  # noqa: E402
from perception.object_map.scene import (CLASS_NAMES, TABLE_HEIGHT, Scene, SceneConfig, back_project,  # noqa: E402
                                         optical_rotation, project)
from perception.object_map.tracker import (ObjectMap, TrackerConfig, TrackState, associate, expected_visible,  # noqa: E402
                                           gate_threshold, kalman_predict, kalman_update, mahalanobis_squared,
                                           update_class_belief)

# A short run (about 3 s): the first half of the camera path of the lesson, with a smaller image.
SMALL = SceneConfig(frames=60, orbit_turns=0.625, resolution=(160, 120))


def detection(position, class_id=1, confidence=0.9, depth=0.8, truncated=False) -> Detection:
    return Detection(position=np.asarray(position, dtype=float), size=np.full(3, 0.06), class_id=class_id,
                     confidence=confidence, depth=depth, truncated=truncated, box2d=(0.0, 0.0, 1.0, 1.0))


@pytest.fixture(scope="module")
def scene() -> Scene:
    return Scene(SMALL)


@pytest.fixture(scope="module")
def view(scene):
    """One camera image, and a free point on the table that the camera sees in the image center."""
    obs = scene.observe(30)
    height, width = obs.depth.shape
    row, col = height // 2, width // 2
    assert obs.object_index[row, col] == -1, "the image center must show the table for these tests"
    spot = back_project(col + 0.5, row + 0.5, obs.depth[row, col], obs.intrinsic, obs.rotation, obs.position)
    return obs, spot + [0.0, 0.0, 0.03]


# --------------------------------------------------------------------------- stage 3: the filter


def test_an_update_moves_the_estimate_toward_the_measurement_and_shrinks_the_uncertainty():
    mean, covariance = np.zeros(3), 0.02**2 * np.eye(3)
    new_mean, new_covariance = kalman_update(mean, covariance, np.array([0.01, 0.0, 0.0]), 0.02**2 * np.eye(3))
    assert np.allclose(new_mean, [0.005, 0.0, 0.0])  # equal trust in both: the middle
    assert np.allclose(new_covariance, 0.5 * covariance)
    assert np.all(np.linalg.eigvalsh(kalman_predict(new_covariance, 0.001)) > np.linalg.eigvalsh(new_covariance))


def test_the_filter_of_a_resting_object_is_the_mean_of_its_measurements():
    rng = np.random.default_rng(0)
    noise = 0.01**2 * np.eye(3)
    measurements = rng.normal([0.3, 0.1, 0.45], 0.01, size=(20, 3))
    mean, covariance = measurements[0], noise  # a new track starts at its first detection
    for z in measurements[1:]:
        mean, covariance = kalman_update(mean, covariance, z, noise)  # no process noise in this test
    assert np.allclose(mean, measurements.mean(axis=0))
    assert np.allclose(covariance, noise / len(measurements))


def test_the_gate_is_a_chi_square_quantile():
    assert gate_threshold(0.99, 3) == pytest.approx(11.345, abs=1e-3)
    assert gate_threshold(0.99, 2) == pytest.approx(9.21, abs=1e-2)  # third_party/_digests/pora/sensor-fusion.md:85


def test_the_gate_distance_counts_in_units_of_the_uncertainty():
    covariance = noise = 0.5 * 0.01**2 * np.eye(3)  # S = P + R has a standard deviation of 1 cm for each axis
    assert mahalanobis_squared(np.zeros(3), covariance, np.array([0.03, 0.0, 0.0]), noise) == pytest.approx(9.0)
    assert mahalanobis_squared(np.zeros(3), 4.0 * covariance, np.array([0.03, 0.0, 0.0]), 4.0 * noise) == pytest.approx(2.25)


# --------------------------------------------------------------------------- stage 3: association


def test_the_association_minimizes_the_total_distance():
    # Track 0 is near both detections. A greedy choice gives it detection 0 (cost 1) and leaves track 1 with cost 9.
    cost = np.array([[1.0, 2.0], [1.5, 9.0]])
    pairs, free_tracks, free_detections = associate(cost, gate=11.3)
    assert pairs == [(0, 1), (1, 0)]  # total 3.5, not 10.0
    assert free_tracks == [] and free_detections == []


def test_a_pair_above_the_gate_is_not_allowed():
    cost = np.array([[2.0, 50.0], [60.0, 40.0]])
    pairs, free_tracks, free_detections = associate(cost, gate=11.3)
    assert pairs == [(0, 0)] and free_tracks == [1] and free_detections == [1]


def test_the_association_handles_no_tracks_and_no_detections():
    assert associate(np.zeros((0, 3)), 11.3) == ([], [], [0, 1, 2])
    assert associate(np.zeros((2, 0)), 11.3) == ([], [0, 1], [])


def test_one_wrong_label_does_not_flip_the_class_belief():
    belief = np.full(3, 1.0 / 3.0)
    for label in (2, 2, 2, 1, 2):  # four times "ball", one time "box"
        belief = update_class_belief(belief, label, class_error=0.15)
    assert belief.sum() == pytest.approx(1.0)
    assert int(np.argmax(belief)) == 1 and belief[1] > 0.99  # index 1 is class id 2, the ball


# --------------------------------------------------------------------------- stage 3: track management


def test_three_hits_confirm_a_track(view):
    obs, spot = view
    object_map = ObjectMap()
    states = []
    for frame in range(3):
        report = object_map.step(frame, [detection(spot)], obs)
        states.append(object_map.tracks[0].state)
    assert states == [TrackState.TENTATIVE, TrackState.TENTATIVE, TrackState.CONFIRMED]
    assert [e.kind for e in report.events] == ["confirmed"] and object_map.tracks[0].confirmed_at == 2


def test_a_ghost_that_is_seen_one_time_dies_while_it_is_in_view(view):
    obs, spot = view
    object_map = ObjectMap()
    object_map.step(0, [detection(spot)], obs)
    kinds = []
    for frame in range(1, 5):
        kinds += [e.kind for e in object_map.step(frame, [], obs).events]
    assert kinds == ["deleted"] and object_map.tracks == []  # 1 hit in 4 chances cannot become 3 of 5


def test_a_confirmed_object_out_of_view_stays_in_the_map(scene, view):
    obs, spot = view
    object_map = ObjectMap()
    for frame in range(3):
        object_map.step(frame, [detection(spot)], obs)
    away = replace(obs, rotation=obs.rotation @ np.diag([-1.0, 1.0, -1.0]))  # the camera turns around
    assert not expected_visible(spot, np.full(3, 0.06), away, object_map.config)
    for frame in range(3, 40):
        object_map.step(frame, [], away)
    assert [t.state for t in object_map.tracks] == [TrackState.CONFIRMED] and object_map.tracks[0].misses == 0


def test_a_confirmed_object_that_is_gone_becomes_lost_and_then_it_is_deleted(view):
    obs, spot = view
    object_map, config = ObjectMap(), TrackerConfig()
    for frame in range(3):
        object_map.step(frame, [detection(spot)], obs)
    history = []
    for frame in range(3, 3 + config.delete_after):
        history += [e.kind for e in object_map.step(frame, [], obs).events]
        if frame == 3 + config.lost_after - 1:
            assert object_map.tracks[0].state == TrackState.LOST
    assert history == ["lost", "deleted"] and object_map.tracks == []


def test_a_lost_object_that_is_seen_again_is_confirmed_again(view):
    obs, spot = view
    object_map = ObjectMap()
    for frame in range(3):
        object_map.step(frame, [detection(spot)], obs)
    for frame in range(3, 6):
        object_map.step(frame, [], obs)
    report = object_map.step(6, [detection(spot)], obs)
    assert [e.kind for e in report.events] == ["recovered"] and object_map.tracks[0].state == TrackState.CONFIRMED


def test_a_stale_tentative_track_is_deleted_also_out_of_view(view):
    obs, spot = view
    object_map = ObjectMap()
    object_map.step(0, [detection(spot)], obs)
    away = replace(obs, rotation=obs.rotation @ np.diag([-1.0, 1.0, -1.0]))
    for frame in range(1, object_map.config.tentative_max_age):
        assert object_map.step(frame, [], away).events == []
    report = object_map.step(object_map.config.tentative_max_age, [], away)
    assert [e.kind for e in report.events] == ["deleted"] and "stale" in report.events[0].text


def test_the_map_ignores_weak_cut_and_far_detections(view):
    obs, spot = view
    object_map = ObjectMap()
    report = object_map.step(0, [detection(spot, confidence=0.1), detection(spot, truncated=True),
                                 detection([0.0, 0.0, 0.05])], obs)  # the last one is on the floor: not in the workspace
    assert object_map.tracks == [] and report.ignored == [0, 1, 2]


def test_two_near_objects_get_two_tracks(view):
    obs, spot = view
    object_map = ObjectMap()
    other = spot + [0.14, 0.0, 0.0]  # the nearest pair of the scene is 0.14 m apart
    for frame in range(4):
        object_map.step(frame, [detection(other), detection(spot)], obs)
    assert len(object_map.tracks) == 2 and all(t.state == TrackState.CONFIRMED for t in object_map.tracks)
    assert np.allclose(sorted(t.position[0] for t in object_map.tracks), sorted([spot[0], other[0]]))


# --------------------------------------------------------------------------- stages 1 and 2: scene and detector


def test_the_segmentation_names_the_object_at_its_projected_center(scene):
    obs = scene.observe(0)
    checked = 0
    for index, obj in enumerate(scene.objects):
        u, v, depth = (float(x[0]) for x in project(np.array(obj.position), obs.intrinsic, obs.rotation, obs.position))
        if obj.present(0) and 5 <= u < 155 and 5 <= v < 115 and (obs.object_index == index).sum() > 150:
            assert obs.object_index[int(v), int(u)] == index
            assert obs.depth[int(v), int(u)] < depth  # the surface is nearer than the center
            checked += 1
    assert checked >= 3


def test_back_projection_inverts_projection(scene):
    obs = scene.observe(7)
    rows, cols = np.nonzero(obs.depth > 0.0)
    points = back_project(cols + 0.5, rows + 0.5, obs.depth[rows, cols], obs.intrinsic, obs.rotation, obs.position)
    u, v, depth = project(points, obs.intrinsic, obs.rotation, obs.position)
    assert np.allclose(u, cols + 0.5) and np.allclose(v, rows + 0.5) and np.allclose(depth, obs.depth[rows, cols])
    table = points[obs.object_index[rows, cols] == -1]
    assert np.median(table[:, 2]) == pytest.approx(TABLE_HEIGHT, abs=1e-6)


def test_the_optical_frame_looks_along_plus_z_with_y_down(scene):
    obs = scene.observe(3)
    rdf = optical_rotation(obs.rotation)
    assert np.linalg.det(rdf) == pytest.approx(1.0)
    target = obs.position + 0.5 * rdf[:, 2]  # half a meter along the optical axis
    u, v, depth = project(target, obs.intrinsic, obs.rotation, obs.position)
    assert (u[0], v[0], depth[0]) == pytest.approx((obs.intrinsic[2], obs.intrinsic[3], 0.5))
    below = project(target + 0.05 * rdf[:, 1], obs.intrinsic, obs.rotation, obs.position)
    assert below[1][0] > v[0]  # +y of the optical frame is down in the image


def test_an_object_arrives_and_an_object_leaves(scene):
    names = lambda frame: {o.name for o in scene.present(frame)}  # noqa: E731
    assert "can_b" not in names(39) and "can_b" in names(40)
    assert "box_c" in names(54) and "box_c" not in names(55)
    index = [o.name for o in scene.objects].index("can_b")
    assert (scene.observe(39).object_index == index).sum() == 0 and (scene.observe(41).object_index == index).sum() > 0


def test_the_position_noise_grows_with_the_square_of_the_depth():
    assert position_sigma(1.0, 0.02) == pytest.approx(0.02)
    assert position_sigma(0.5, 0.02) == pytest.approx(0.005)


def test_the_detector_makes_the_errors_of_its_configuration(scene):
    config = DetectorConfig(miss_at_1m=0.3, wrong_class=0.2, ghost_rate=0.3)
    perfect = Detector(DetectorConfig(miss_at_1m=0.0, wrong_class=0.0, ghost_rate=0.0, sigma_at_1m=0.0, size_sigma=0.0))
    noisy = Detector(config, seed=1)
    visible = seen = wrong = ghosts = 0
    for frame in range(0, 60):
        obs = scene.observe(frame)
        visible += len(perfect.detect(obs, scene.objects))
        detections = noisy.detect(obs, scene.objects)
        seen += sum(d.truth_name is not None for d in detections)
        wrong += sum(d.truth_name is not None and d.class_id != d.truth_class for d in detections)
        ghosts += sum(d.truth_name is None for d in detections)
    assert 0.05 < 1.0 - seen / visible < 0.30  # misses: 0.3 * depth^2 with depths from 0.5 m to 0.9 m
    assert 0.10 < wrong / seen < 0.30  # wrong class: 0.2
    assert ghosts > 5  # 0.3 new ghosts for each frame


def test_a_far_detection_is_noisier_than_a_near_one(scene):
    obs = scene.observe(0)
    truth = Detector(DetectorConfig(miss_at_1m=0.0, wrong_class=0.0, ghost_rate=0.0, sigma_at_1m=0.0, size_sigma=0.0))
    clean = {d.truth_name: d for d in truth.detect(obs, scene.objects)}
    near, far = min(clean.values(), key=lambda d: d.depth), max(clean.values(), key=lambda d: d.depth)
    assert far.depth > 1.2 * near.depth
    config = DetectorConfig(miss_at_1m=0.0, wrong_class=0.0, ghost_rate=0.0)
    errors = {near.truth_name: [], far.truth_name: []}
    for seed in range(200):
        for d in Detector(config, seed).detect(obs, scene.objects):
            if d.truth_name in errors:
                errors[d.truth_name].append(d.position - clean[d.truth_name].position)
    spread = {name: np.std(np.array(e)) for name, e in errors.items()}
    assert spread[near.truth_name] == pytest.approx(position_sigma(near.depth, config.sigma_at_1m), rel=0.15)
    assert spread[far.truth_name] == pytest.approx(position_sigma(far.depth, config.sigma_at_1m), rel=0.15)
    assert spread[far.truth_name] > spread[near.truth_name]


def test_the_same_seed_gives_the_same_detections(scene):
    obs = scene.observe(5)
    first, second = Detector(seed=3).detect(obs, scene.objects), Detector(seed=3).detect(obs, scene.objects)
    assert len(first) == len(second) and all(np.array_equal(a.position, b.position) for a, b in zip(first, second))


def test_the_reported_mask_shows_the_reported_class(scene):
    obs = scene.observe(5)
    detections = Detector(DetectorConfig(ghost_rate=0.0, miss_at_1m=0.0, wrong_class=1.0), seed=0).detect(obs, scene.objects)
    mask = detection_mask(obs, scene.objects, detections)
    names = [o.name for o in scene.objects]
    for d in detections:
        pixels = mask[obs.object_index == names.index(d.truth_name)]
        assert d.class_id != d.truth_class and np.all(pixels == d.class_id)
    assert set(np.unique(mask)) <= {0, *CLASS_NAMES}


# --------------------------------------------------------------------------- evaluation


def test_each_true_object_matches_one_track_and_a_confirmed_track_wins():
    truth = np.array([[0.0, 0.0, 0.4]])
    tracks = np.array([[0.01, 0.0, 0.4], [0.02, 0.0, 0.4], [0.5, 0.0, 0.4]])
    assert match_to_truth(tracks, np.array([False, True, True]), truth).tolist() == [-1, 0, -1]
    score = score_frame(tracks, [False, True, True], [1, 1, 1], truth, [1])
    assert (score["true_positives"], score["false_positives"], score["false_negatives"]) == (1, 1, 0)
    assert score["errors"] == pytest.approx([0.02])
    assert precision_recall(1, 1, 0) == (0.5, 1.0)


# --------------------------------------------------------------------------- stage 4: the Rerun recording


def test_the_uncertainty_ellipsoid_has_the_axes_of_the_covariance():
    covariance = np.diag([0.03**2, 0.01**2, 0.02**2])
    half_axes, quaternion = rerun_log.covariance_ellipsoid(covariance, probability=0.95)
    assert sorted(half_axes / np.sqrt(7.8147)) == pytest.approx([0.01, 0.02, 0.03], rel=1e-4)  # chi-square 0.95, 3 dof
    assert np.linalg.norm(quaternion) == pytest.approx(1.0)


def test_the_normals_of_a_flat_mesh_point_up():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])  # counter clockwise seen from above
    assert np.allclose(rerun_log.vertex_normals(vertices, faces), [0.0, 0.0, 1.0])


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    """One short run, written to a .rrd file. The tests below read it back with the dataframe API."""
    path = tmp_path_factory.mktemp("rrd") / "object_map_seed0.rrd"
    summary = run_scenario(seed=0, path=path, scene_config=SMALL, mesh_every=20)
    return path, summary, query.load(path), query.evaluate(path)


def test_the_file_holds_the_recording_and_its_blueprint(recording):
    path, summary, _, _ = recording
    reader = RrdReader(str(path))
    assert [(e.application_id, e.recording_id) for e in reader.recordings()] == [("object_map", "seed0")]
    assert len(reader.blueprints()) == 1
    assert rr.__version__ == "0.44.0"


def test_the_recording_has_one_tree_for_each_kind_of_knowledge(recording):
    _, _, store, _ = recording
    schema = store.schema()
    assert [c.name for c in schema.index_columns()] == ["frame", "sim_time"]  # no wall clock
    names = set(schema.column_names())
    for column in ("/seen/camera:Transform3D:translation", "/seen/camera:Pinhole:image_from_camera",
                   "/seen/camera/depth:DepthImage:buffer", "/seen/camera/segmentation:SegmentationImage:buffer",
                   "/seen/camera/boxes:Boxes2D:class_ids", "/seen/detections:Points3D:positions",
                   "/seen/detections:confidence", "/belief/objects/001:Transform3D:translation",
                   "/belief/objects/001:ObjectTrack:class_id", "/belief/objects/001:StateChange:state",
                   "/belief/objects/001/uncertainty:Ellipsoids3D:half_sizes", "/belief/objects/001/tag:Points3D:labels",
                   "/belief/associations:LineStrips3D:strips", "/truth/objects/box_a:ObjectTruth:class_id",
                   "/truth/objects/box_a/shape:Boxes3D:half_sizes", "/truth/objects/ball_a/shape:Ellipsoids3D:half_sizes",
                   "/truth/objects/can_a/shape:Cylinders3D:lengths", "/map/mesh:Mesh3D:vertex_positions",
                   "/eval/ghosts:Points3D:labels", "/log/tracks:TextLog:text", "/metrics/tracks/confirmed:Scalars:scalars",
                   "/:AnnotationContext:context", "/truth:AnnotationContext:context", "property:run:seed"):
        assert column in names, column
    static = {c.name for c in schema.component_columns() if c.is_static}
    assert {"/:AnnotationContext:context", "/seen/camera:Pinhole:image_from_camera",
            "/metrics/tracks/confirmed:SeriesLines:colors"} <= static
    assert "/seen/camera:Transform3D:translation" not in static


def test_the_class_table_and_the_truth_are_in_the_recording(recording, scene):
    _, _, store, _ = recording
    table = query.class_table(store)
    assert {k: table[k] for k in (1, 2, 3)} == CLASS_NAMES
    assert (table[10], table[11], table[12], table[20]) == ("tentative", "confirmed", "lost", "ghost")
    truth = {o["name"]: o for o in query.read_truth(store, rerun_log.Paths(), SMALL.frames)}
    assert set(truth) == {o.name for o in scene.objects}
    for obj in scene.objects:
        assert truth[obj.name]["class_id"] == obj.class_id
        assert np.allclose(truth[obj.name]["position"], obj.position, atol=1e-6)
    assert (truth["can_b"]["first_frame"], truth["box_c"]["end_frame"], truth["box_a"]["end_frame"]) == (40, 55, 60)
    assert query.run_properties(store)["seed"] == 0


def test_each_frame_has_one_row_and_each_track_has_its_columns(recording):
    _, summary, store, result = recording
    assert result["frames"] == SMALL.frames == summary["frames"]
    tracks = query.read_tracks(store, rerun_log.Paths())
    assert len(tracks) == summary["tracks_total"]
    assert result["detections"]["total"] == summary["detections"]
    for track in tracks:
        assert set(track["state"]) <= {"tentative", "confirmed", "lost"} and track["state"][0] == "tentative"
        assert set(track["class_id"]) <= set(CLASS_NAMES)
        assert np.array_equal(track["frames"], np.arange(track["frames"][0], track["frames"][-1] + 1))  # no gap


def test_a_deleted_track_is_cleared_in_the_frame_of_its_death(recording):
    _, _, store, _ = recording
    paths = rerun_log.Paths()
    deaths = store.reader(index="frame", contents="/log/tracks").to_pandas()
    deaths = deaths[deaths["/log/tracks:TextLog:text"].map(lambda cell: "deleted" in cell[0])]
    assert len(deaths) >= 1
    for frame, text in zip(deaths["frame"], deaths["/log/tracks:TextLog:text"]):
        entity = paths.track(int(text[0].split()[1]))
        table = store.reader(index="frame", contents=[entity], include_tombstone_columns=True).to_pandas().set_index("frame")
        assert table.loc[frame, f"{entity}:Clear:is_recursive"][0]  # a recursive Clear
        assert len(table.loc[frame, f"{entity}:Transform3D:translation"]) == 0  # the cell is empty: cleared
        assert query.has_value(table.loc[frame - 1, f"{entity}:Transform3D:translation"])
        assert frame == table.index.max()  # nothing was logged to the entity after its death


def test_the_numbers_of_the_query_equal_the_numbers_of_the_run(recording):
    """The logger counted with the objects in memory. The query counts from the columns of the file."""
    _, summary, _, result = recording
    count, logged = result["series"]["count"], result["series"]["logged"]
    assert result["all_frames"]["precision"] == pytest.approx(summary["precision_all_frames"], abs=1e-4)
    assert result["all_frames"]["recall"] == pytest.approx(summary["recall_all_frames"], abs=1e-4)
    for state in ("tentative", "confirmed", "lost", "truth"):
        assert np.array_equal(count[state], logged[f"tracks/{state}"])
    assert np.array_equal(count["fp"], logged["ghosts/confirmed"])
    assert np.allclose(result["series"]["error_mean_mm"], logged["error/position_mean_mm"], atol=1e-3, equal_nan=True)


def test_the_map_follows_the_scene_events(recording):
    _, _, _, result = recording
    assert result["frames_until_added_object_is_confirmed"] == {"can_b": 2}  # confirmed with the third hit
    assert result["frames_until_removed_object_is_dropped"] == {"box_c": 2}  # "lost" with the third miss
    assert result["truth_objects"] == {"total": 8, "at_end": 7}


def test_regression_of_the_evaluation_numbers_for_seed_0(recording):
    """Fixed seed, fixed scene: the numbers must not move. A change here means that the lab changed."""
    _, _, _, result = recording
    assert result["tracks"] == {"total": 12, "of_true_objects": 8, "ghosts": 4, "ghosts_confirmed": 3}
    assert result["detections"]["total"] == 354
    assert result["all_frames"]["precision"] == pytest.approx(0.9406, abs=2e-3)
    assert result["all_frames"]["recall"] == pytest.approx(0.9103, abs=2e-3)
    assert result["all_frames"]["position_error_mm"] == pytest.approx(10.54, abs=0.1)
    assert result["all_frames"]["position_error_mm_by_class"]["ball"] > result["all_frames"]["position_error_mm_by_class"]["box"]
    assert result["last_frame"]["true_positives"] == 7 and result["last_frame"]["false_negatives"] == 0


def test_two_recordings_fit_side_by_side_in_one_recording(recording, tmp_path):
    path, _, _, result = recording
    out = tmp_path / "compare.rrd"
    merge(path, path, out, "first", "second")
    reader = RrdReader(str(out))
    assert [e.application_id for e in reader.recordings()] == ["object_map_compare"] and len(reader.blueprints()) == 1
    for name in ("first", "second"):
        copy = query.evaluate(out, prefix=f"/{name}")
        assert copy["all_frames"] == result["all_frames"] and copy["tracks"] == result["tracks"]
