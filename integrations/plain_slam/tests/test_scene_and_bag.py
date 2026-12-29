"""Tests of the MuJoCo scene, the ray casting, the bag writer and the helpers of the replay driver.

The scene tests need `mujoco`. The bag tests need `rosbag2_py` (pixi environment `ros`); they are
skipped where it is missing.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib

import numpy as np
import pytest

from integrations.plain_slam import make_bag, replay, rig, scene

mujoco = pytest.importorskip("mujoco")
UPSTREAM = pathlib.Path(__file__).resolve().parents[3] / "third_party" / "plain_slam_ros2"
SMALL = dataclasses.replace(rig.LidarConfig(), rings=8, columns=64)


@pytest.fixture(scope="module")
def world():
    return scene.load_scene()


def test_scene_has_only_static_geoms(world):
    model, _ = world
    assert model.ngeom == len(scene.scene_primitives()) + 1          # + the floor plane
    assert model.nbody == 1 and model.nq == 0                        # the world body only, nothing moves
    names = {p.name for p in scene.scene_primitives()}
    assert len(names) == len(scene.scene_primitives())
    assert {"island", "ceiling", "outer_north", "part_n1_top", "pillar_0", "ramp_n", "beam_e"} <= names


def test_rays_hit_the_walls_the_floor_and_the_ceiling_at_the_known_distances(world):
    model, data = world
    origin = np.array([12.5, 2.0, 1.0])      # east corridor, no furniture on these four rays
    dirs = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 0, 1.0], [0, 0, -1.0]])
    dist, cos_inc, _ = scene.cast_rays(model, data, origin, dirs, 50.0)
    assert np.allclose(dist, [scene.OUTER_X - 12.5, 12.5 - scene.ISLAND_X, scene.CEILING - 1.0, 1.0], atol=1e-9)
    assert np.allclose(cos_inc, 1.0, atol=1e-9)                       # all four rays hit at a right angle
    slanted = np.array([[math.cos(0.5), 0.0, -math.sin(0.5)]])
    dist, cos_inc, _ = scene.cast_rays(model, data, origin, slanted, 50.0)
    assert math.isclose(dist[0], 1.0 / math.sin(0.5), rel_tol=1e-9)   # floor, 1 m below
    assert math.isclose(cos_inc[0], math.sin(0.5), rel_tol=1e-9)


def test_a_ray_that_leaves_the_building_gives_minus_one(world):
    model, data = world
    above = np.array([0.0, 0.0, 10.0])        # above the ceiling slab, looking up
    dist, cos_inc, _ = scene.cast_rays(model, data, above, np.array([[0.0, 0.0, 1.0]]), 50.0)
    assert dist[0] == -1.0 and cos_inc[0] == 0.0
    # The range limit is the task of points_from_ranges, not of the MuJoCo cutoff.
    ranges = np.full((SMALL.columns, SMALL.rings), SMALL.max_range + 1.0)
    assert len(rig.points_from_ranges(SMALL, ranges, np.ones_like(ranges), 0.0, 0.0, np.random.default_rng(0))) == 0


def test_the_path_stays_clear_of_all_geoms_and_each_ray_returns(world):
    model, data = world
    path = rig.PathConfig()
    starts = np.linspace(0.0025, path.duration - 0.2, 90)
    ranges, _ = scene.cast_scans(path, SMALL, starts, model, data)
    assert ranges.min() > 0.9             # nearest surface: more than 0.9 m from the LiDAR
    assert ranges.max() < SMALL.max_range  # the building is closed: no ray leaves it
    assert (ranges < 0).sum() == 0


def test_each_column_is_cast_from_the_pose_of_its_own_time(world):
    model, data = world
    path = rig.PathConfig()
    start = 30.0025                        # the rig moves at 2 m/s here
    ranges, _ = scene.cast_scans(path, SMALL, [start], model, data)
    col = 40
    t_col = rig.column_times(SMALL, start)[col]
    origin, rot = rig.lidar_poses(path, SMALL, t_col)
    dirs = rig.column_directions(SMALL)[col] @ rot.T
    direct, _, _ = scene.cast_rays(model, data, origin, dirs, SMALL.max_range * 1.05)
    assert np.allclose(ranges[0, col], direct, atol=1e-5)
    # The pose of the scan start gives other ranges: the scan is skewed by the motion (1 cm here).
    origin0, rot0 = rig.lidar_poses(path, SMALL, start)
    frozen, _, _ = scene.cast_rays(model, data, origin0, rig.column_directions(SMALL)[col] @ rot0.T, 50.0)
    assert np.abs(frozen - ranges[0, col]).max() > 0.005


def test_parallel_casting_equals_serial_casting():
    path = rig.PathConfig()
    starts = rig.scan_starts(path.duration, SMALL, 200.0)[100:108]
    serial = scene.cast_scans(path, SMALL, starts)
    parallel = scene.cast_scans_parallel(path, SMALL, starts, workers=2)
    assert np.array_equal(serial[0], parallel[0]) and np.array_equal(serial[1], parallel[1])


def test_the_configuration_hash_changes_with_the_lidar_but_not_with_the_noise():
    base = make_bag.RigConfig()
    assert base.key() == make_bag.RigConfig().key()
    assert base.key() != dataclasses.replace(base, lidar=SMALL).key()
    assert base.key() == dataclasses.replace(base, gravity=9.81).key()
    assert base.key() == dataclasses.replace(base, imu_noise=rig.ImuNoise(gyro_white=1.0)).key()


def test_the_node_source_still_has_the_facts_that_the_rig_relies_on():
    """A new commit of the submodule can change these lines. Then the rig and the lesson need a review."""
    ros_utils = (UPSTREAM / "src" / "ros_utils.cpp").read_text()
    assert 'field.name == "timestamp"' in ros_utils and 'field.name == "intensity"' in ros_utils
    assert "sizeof(double)" in ros_utils
    types = (UPSTREAM / "include" / "plain_slam" / "types.hpp").read_text()
    assert "gacc(Eigen::Vector3f(0.0f, 0.0f, 9.79f))" in types
    lio = (UPSTREAM / "src" / "lio_3d_interface.cpp").read_text()
    assert "const double start_stamp = scan_stamps.front();" in lio
    assert "const double end_stamp = scan_stamps.back();" in lio
    node = (UPSTREAM / "src" / "lio_3d_node.cpp").read_text()
    assert "ParsePSLAMCloud(msg, scan_cloud, scan_intensities, scan_stamps);" in node
    gravity = (UPSTREAM / "src" / "gravity_direc_estimator.cpp").read_text()
    assert "estimation_time_ = 1.0;" in gravity


def test_parameter_files_start_from_the_upstream_defaults(tmp_path):
    meta = {"t_bl": [0.1, 0.0, 0.15], "rpy_bl": [0.0, 0.0, 0.0]}
    params = replay.make_params(tmp_path, meta, {"scan_cloud_preprocess.filter_size": 0.2},
                                {"loop_closure.error_average_th": 0.2})
    lio = params["lio"]
    assert lio["extrinsics"]["imu_to_lidar"]["translation"] == [0.1, 0.0, 0.15]
    assert lio["imu_params"]["acc_scale"] == 1.0                      # upstream: 9.79 for a Livox IMU
    assert lio["scan_cloud_preprocess"]["filter_size"] == 0.2
    assert lio["estimator"]["use_loose_coupling"] is False            # untouched upstream default
    assert lio["normal_map"]["num_keyframes"] == 10
    assert params["slam"]["loop_closure"]["error_average_th"] == 0.2
    assert params["slam"]["loop_closure"]["loop_detection_distance_thresh"] == 30.0
    assert (tmp_path / "lio_3d_params.yaml").is_file() and (tmp_path / "slam_3d_params.yaml").is_file()
    with pytest.raises(KeyError):
        replay.make_params(tmp_path, meta, {"estimator.no_such_key": 1}, {})


def test_pcd_reader_reads_the_binary_format_of_the_node(tmp_path):
    pts = np.random.default_rng(0).normal(0.0, 3.0, (500, 4)).astype("<f4")
    header = ("VERSION .7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
              "WIDTH 500\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 500\nDATA binary\n")
    path = tmp_path / "map_cloud.pcd"
    path.write_bytes(header.encode() + pts.tobytes())
    assert np.array_equal(replay.read_pcd_xyz(path), pts[:, :3])


def test_bag_has_the_topics_fields_and_time_order_that_the_node_needs(tmp_path):
    rosbag2_py = pytest.importorskip("rosbag2_py")
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Imu, PointCloud2, PointField

    cfg = dataclasses.replace(make_bag.quick_config(), lidar=SMALL,
                              path=dataclasses.replace(rig.PathConfig(), laps=0.02, t_rest=1.0, t_ramp=1.0, t_tail=0.5))
    clean = make_bag.clean_scans(cfg, None, 1, log=lambda _text: None)
    meta = make_bag.write_bag(tmp_path / "bag_a", cfg, clean, seed=3, log=lambda _text: None)
    make_bag.write_bag(tmp_path / "bag_b", cfg, clean, seed=3, log=lambda _text: None)
    make_bag.write_bag(tmp_path / "bag_c", cfg, clean, seed=4, log=lambda _text: None)

    def read(name):
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=str(tmp_path / name), storage_id="mcap"),
                    rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))
        out = []
        while reader.has_next():
            out.append(reader.read_next())
        return out

    msgs = read("bag_a")
    assert [m[2] for m in msgs] == sorted(m[2] for m in msgs)                     # log time order
    counts = {topic: sum(1 for m in msgs if m[0] == topic) for topic in {m[0] for m in msgs}}
    assert counts == {make_bag.TOPIC_CLOUD: meta["scans"], make_bag.TOPIC_IMU: meta["imu_samples"],
                      make_bag.TOPIC_TRUTH: meta["imu_samples"]}
    clouds = [(deserialize_message(m[1], PointCloud2), m[2]) for m in msgs if m[0] == make_bag.TOPIC_CLOUD]
    imu_ns = np.array([m[2] for m in msgs if m[0] == make_bag.TOPIC_IMU])
    cloud, log_ns = clouds[5]
    assert [(f.name, f.offset, f.datatype) for f in cloud.fields] == [
        ("x", 0, PointField.FLOAT32), ("y", 4, PointField.FLOAT32), ("z", 8, PointField.FLOAT32),
        ("intensity", 12, PointField.FLOAT32), ("timestamp", 16, PointField.FLOAT64)]
    assert cloud.point_step == 24 and cloud.width * 24 == len(cloud.data) and cloud.height == 1
    pts = np.frombuffer(bytes(cloud.data), dtype=rig.POINT_DTYPE)
    head_ns = cloud.header.stamp.sec * 1_000_000_000 + cloud.header.stamp.nanosec
    assert head_ns >= 1_700_000_000 * 1_000_000_000                               # Unix time, not time from zero
    assert abs(pts["timestamp"][0] - head_ns * 1e-9) < 1e-6                       # header stamp = first point
    assert np.all(np.diff(pts["timestamp"]) >= 0.0)
    # The message leaves after the last point. All IMU samples of the scan are older than the message.
    assert log_ns * 1e-9 > pts["timestamp"][-1]
    inside = (imu_ns * 1e-9 >= pts["timestamp"][0]) & (imu_ns * 1e-9 <= pts["timestamp"][-1])
    assert inside.sum() == 20 and np.all(imu_ns[inside] < log_ns)
    first_imu = deserialize_message(next(m[1] for m in msgs if m[0] == make_bag.TOPIC_IMU), Imu)
    acc = first_imu.linear_acceleration
    assert abs(math.sqrt(acc.x**2 + acc.y**2 + acc.z**2) - rig.G_NODE) < 0.3      # at rest: gravity plus errors
    assert first_imu.orientation_covariance[0] == -1.0
    # The same seed gives the same sensor values. Another seed gives other values.
    # (The raw bytes can differ: CDR padding bytes are not set.)
    def values(messages):
        data = [bytes(deserialize_message(m[1], PointCloud2).data) for m in messages if m[0] == make_bag.TOPIC_CLOUD]
        for m in messages:
            if m[0] == make_bag.TOPIC_IMU:
                imu = deserialize_message(m[1], Imu)
                data.append((imu.angular_velocity.x, imu.angular_velocity.z, imu.linear_acceleration.y, m[2]))
        return data

    assert values(msgs) == values(read("bag_b"))
    assert values(msgs) != values(read("bag_c"))
    saved = json.loads((tmp_path / "bag_a" / "rig_meta.json").read_text())
    assert saved["seed"] == 3 and saved["topics"]["cloud"] == make_bag.TOPIC_CLOUD
    with pytest.raises(FileExistsError):
        make_bag.write_bag(tmp_path / "bag_a", cfg, clean, seed=3, log=lambda _text: None)


def test_each_ablation_changes_keys_that_exist_in_the_upstream_parameter_files(tmp_path):
    from integrations.plain_slam import experiments

    meta = {"t_bl": [0.1, 0.0, 0.15], "rpy_bl": [0.0, 0.0, 0.0]}
    todo = experiments.variants(quick=False)
    assert {"base", "imu_x25", "range_100mm", "voxel_0.2", "loose", "slam_default", "slam_noloop", "localize"} <= set(todo)
    for name, var in todo.items():
        params = replay.make_params(tmp_path, meta, dict(var.lio_set), dict(var.slam_set))     # KeyError on a typing error
        for key, value in var.lio_set:
            node = params["lio"]
            for part in key.split("."):
                node = node[part]
            assert node == value, name
    # "Loop closure off" means: no old keyframe is near enough to be a candidate.
    off = dict(todo["slam_noloop"].slam_set)
    assert off == {"loop_closure.loop_detection_distance_thresh": 0.0}
    assert set(experiments.variants(quick=True)) <= set(todo)


def test_sensor_tags_are_unique_for_each_bag_of_the_study():
    from integrations.plain_slam import experiments

    sensors = {v.sensor for v in experiments.variants(quick=False).values()}
    tags = [s.tag() for s in sensors]
    assert len(tags) == len(set(tags)) == 9          # base, 3 IMU levels, 3 range levels, gravity, one ring
