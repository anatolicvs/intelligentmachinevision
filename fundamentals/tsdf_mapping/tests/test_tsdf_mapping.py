"""Tests of the mapping lab. Each test checks one statement of the lesson.

Run (from the repository root):  pixi run -e gpusim gpu-test
These tests need NumPy, SciPy, MuJoCo and scikit-image. They need no GPU.
"""

import mujoco
import numpy as np
import pytest

pytest.importorskip("skimage", reason="the pixi environment `gpusim` has scikit-image")

from fundamentals.gpu_physics import so101  # noqa: E402
from fundamentals.tsdf_mapping import collision, esdf, mesh, scenes, so101_map, tsdf  # noqa: E402

VOXEL = 0.01
RESOLUTION = (160, 120)
INTRINSIC = so101.pinhole(60.0, RESOLUTION)
BOUNDS = ([-0.3, -0.3, -0.06], [0.3, 0.3, 0.4])


def ball_map(views: int, voxel: float = VOXEL, sigma: float = 0.0, max_weight: float = tsdf.MAX_WEIGHT, total: int = 8):
    model, data = scenes.ball_scene()
    poses = scenes.ring_poses([0, 0, 0.1], 0.6, 0.35, total)[:views]
    images = scenes.capture(model, data, poses, INTRINSIC, RESOLUTION, max_depth=3.0, sigma_at_1m=sigma)
    grid = tsdf.VoxelGrid.from_bounds(*BOUNDS, voxel)
    for (rotation, position), depth in zip(poses, images):
        tsdf.integrate(grid, depth, INTRINSIC, rotation, position, max_weight=max_weight)
    return grid


@pytest.fixture(scope="module")
def eight_views():
    return ball_map(8)


@pytest.fixture(scope="module")
def one_view():
    return ball_map(1)


@pytest.fixture(scope="module")
def table_map():
    return so101_map.build_map(VOXEL, 12)


# --- the depth camera ----------------------------------------------------------------------


def test_depth_is_the_distance_along_the_optical_axis():
    """A camera that looks straight down at a flat floor sees ONE depth value, also at the image border."""
    model, data = scenes.ball_scene()
    # Beside the ball. The 75 degree horizontal view spans x = 0.12..0.88 m, inside the 1 m floor half size.
    position = np.array([0.5, 0.5, 0.5])
    rotation = np.eye(3)  # camera x = world x, y = world y, view along -z: straight down
    depth = so101.ray_cast_depth(model, data, rotation, position, INTRINSIC, RESOLUTION)
    assert np.allclose(depth, 0.5, atol=1e-6)


def test_a_pixel_without_surface_has_depth_zero():
    model, data = scenes.ball_scene()
    rotation = so101.look_at_rotation([0.0, 0.0, 0.5], [0.0, 0.0, 5.0])  # looks up into the sky
    depth = so101.ray_cast_depth(model, data, rotation, np.array([0.0, 0.0, 0.5]), INTRINSIC, RESOLUTION)
    assert np.all(depth == 0.0)


# --- the TSDF update rule (nvblox projective_tsdf_integrator_impl.cuh:32-106) -----------------


def one_voxel_grid():
    """One voxel of 10 cm with its center at (0, 0, 0.05)."""
    return tsdf.VoxelGrid(origin=[-0.05, -0.05, 0.0], voxel_size=0.1, shape=(1, 1, 1))


def looking_down(height: float):
    return np.eye(3), np.array([0.0, 0.0, height])


def test_first_observation_writes_the_distance_and_the_weight():
    grid = one_voxel_grid()
    rotation, position = looking_down(1.05)  # the voxel center is 1.0 m below the camera
    depth = np.full((120, 160), 1.2)  # the surface is 0.2 m behind the voxel
    assert tsdf.integrate(grid, depth, INTRINSIC, rotation, position) == 1
    assert grid.distance[0, 0, 0] == pytest.approx(0.2)  # measured depth - voxel depth
    assert grid.weight[0, 0, 0] == pytest.approx(1.0)  # inverse square: 1 / (1.0 m)^2


def test_the_distance_is_truncated_at_four_voxels():
    grid = one_voxel_grid()
    rotation, position = looking_down(1.05)
    tsdf.integrate(grid, np.full((120, 160), 3.0), INTRINSIC, rotation, position)  # the surface is 2 m behind
    assert grid.distance[0, 0, 0] == pytest.approx(tsdf.TRUNCATION_VOXELS * 0.1)


def test_a_voxel_far_behind_the_surface_stays_unknown():
    grid = one_voxel_grid()
    rotation, position = looking_down(1.05)
    changed = tsdf.integrate(grid, np.full((120, 160), 0.5), INTRINSIC, rotation, position)  # the surface is 0.5 m in front
    assert changed == 0 and grid.weight[0, 0, 0] == 0.0


def test_a_pixel_without_depth_changes_nothing():
    grid = one_voxel_grid()
    rotation, position = looking_down(1.05)
    assert tsdf.integrate(grid, np.zeros((120, 160)), INTRINSIC, rotation, position) == 0


def test_two_observations_give_the_weighted_mean_and_the_weight_stops_at_five():
    grid = one_voxel_grid()
    rotation, position = looking_down(1.05)
    tsdf.integrate(grid, np.full((120, 160), 1.10), INTRINSIC, rotation, position, weighting="constant")
    tsdf.integrate(grid, np.full((120, 160), 1.20), INTRINSIC, rotation, position, weighting="constant")
    assert grid.distance[0, 0, 0] == pytest.approx(0.15)  # mean of 0.10 and 0.20
    for _ in range(10):
        tsdf.integrate(grid, np.full((120, 160), 1.20), INTRINSIC, rotation, position, weighting="constant")
    assert grid.weight[0, 0, 0] == pytest.approx(tsdf.MAX_WEIGHT)


# --- the map of the ball scene against the exact distance -----------------------------------------


def test_the_mesh_lies_on_the_true_surface(eight_views):
    vertices, faces = mesh.extract_mesh(eight_views)
    error = np.abs(scenes.ball_scene_distance(vertices))
    assert len(faces) > 1000
    assert error.mean() < 0.3 * VOXEL
    assert error.max() < 1.5 * VOXEL


def test_unseen_space_gives_no_false_wall(one_view):
    """One view leaves a shadow behind the ball. The mesh must stop at the shadow, not close it."""
    assert one_view.observed.mean() < 0.7
    vertices, _ = mesh.extract_mesh(one_view)
    assert np.abs(scenes.ball_scene_distance(vertices)).max() < 2.0 * VOXEL


def test_more_views_see_more(one_view, eight_views):
    assert eight_views.observed.mean() > one_view.observed.mean() + 0.15


def test_the_esdf_is_the_distance_to_the_nearest_surface(eight_views):
    field = esdf.esdf(eight_views)
    truth = scenes.ball_scene_distance(eight_views.centers())
    free = eight_views.observed & (truth > 0.5 * VOXEL) & (truth < 0.2)
    error = np.abs(field - truth)[free]
    assert error.mean() < 0.6 * VOXEL
    assert np.percentile(error, 95) < 1.0 * VOXEL


def test_the_esdf_reaches_beyond_the_truncation_band(eight_views):
    """The TSDF stops at 4 voxels. The ESDF knows 15 cm away from each surface too."""
    field = esdf.esdf(eight_views)
    truth = scenes.ball_scene_distance(eight_views.centers())
    far = eight_views.observed & (truth > 0.14) & (truth < 0.16)
    assert np.all(np.abs(eight_views.distance[far]) <= tsdf.TRUNCATION_VOXELS * VOXEL + 1e-6)
    assert np.abs(field[far] - truth[far]).mean() < VOXEL


def test_an_unseen_surface_makes_the_esdf_too_large(one_view, eight_views):
    """Unknown is not free: with one view the back of the ball is not in the map."""
    truth = scenes.ball_scene_distance(one_view.centers())
    free = one_view.observed & (truth > 0.5 * VOXEL) & (truth < 0.2)
    worst_one = (esdf.esdf(one_view) - truth)[free].max()
    free8 = eight_views.observed & (truth > 0.5 * VOXEL) & (truth < 0.2)
    worst_eight = (esdf.esdf(eight_views) - truth)[free8].max()
    assert worst_one > 5 * VOXEL  # the map promises more free space than exists
    assert worst_eight < worst_one


def test_fusion_averages_the_noise_away():
    """Depth noise of 5 mm at 1 m. Sixteen fused views give a better surface than one view."""
    def mesh_error(views: int) -> float:
        grid = ball_map(views, sigma=0.005, max_weight=100.0, total=16)
        vertices, _ = mesh.extract_mesh(grid)
        return float(np.abs(scenes.ball_scene_distance(vertices)).mean())

    assert mesh_error(16) < 0.75 * mesh_error(1)


def test_cost_map_levels():
    distance = np.array([[0.02, 0.05, 0.10, 0.30, 0.60]])
    cost = esdf.cost_map(distance, robot_radius=0.05, inflation_radius=0.5)
    assert cost[0, 0] == 254 and cost[0, 1] == 254  # inside the robot radius
    assert 0 < cost[0, 3] < cost[0, 2] < 254  # falls with the distance
    assert cost[0, 4] == 0  # beyond the inflation radius


def test_blocks_count_only_seen_space(one_view, eight_views):
    total_blocks = int(np.prod(np.ceil(np.array(one_view.shape) / tsdf.VOXELS_PER_BLOCK_SIDE)))
    assert 0 < one_view.block_count() < eight_views.block_count() <= total_blocks


# --- the SO-101 table ------------------------------------------------------------------------------


def test_balls_stay_inside_their_box():
    centers, radius = collision.box_spheres(np.array([0.07, 0.01, 0.03]))
    assert radius == pytest.approx(0.01)
    assert np.all(np.abs(centers) + radius <= np.array([0.07, 0.01, 0.03]) + 1e-9)
    assert len(centers) == 13 * 1 * 5  # along x: 13 balls, along z: 5 balls


def test_the_map_gives_the_clearance_of_the_arm(table_map):
    grid = table_map["grid"]
    check = so101_map.clearance_along_path(grid, esdf.esdf(grid), table_map["model"], so101_map.approach_path())
    assert check["exact"][0] > 0.05 and check["exact"][-1] < -0.05  # the path starts free and ends in collision
    assert abs(check["first_contact_map"] - check["first_contact_exact"]) <= 1
    near = (check["exact"] > -0.02) & (check["exact"] < 0.10)
    assert np.abs(check["from_map"] - check["exact"])[near].max() < 1.2 * VOXEL


def test_the_robot_must_not_be_in_its_own_map():
    """Without the robot mask the arm is an obstacle in the map, and the arm 'collides' at the start pose."""
    result = so101_map.build_map(VOXEL, 12, hide_arm=False)
    grid = result["grid"]
    check = so101_map.clearance_along_path(grid, esdf.esdf(grid), result["model"], so101_map.approach_path(5))
    assert check["exact"][0] > 0.05
    assert check["from_map"][0] < 0.0


def test_the_robot_mask_removes_only_the_arm(table_map):
    """The box and the floor are in the map: the mesh has vertices on the box top (z = 0.06) and on the floor."""
    vertices, _ = mesh.extract_mesh(table_map["grid"])
    box = so101_map.BOX_POSITION
    on_box_top = (np.abs(vertices[:, 2] - 0.06) < 0.01) & (np.abs(vertices[:, 0] - box[0]) < 0.02) & (np.abs(vertices[:, 1] - box[1]) < 0.02)
    on_floor = np.abs(vertices[:, 2]) < 0.01
    assert on_box_top.sum() > 5 and on_floor.sum() > 1000


def test_exact_clearance_uses_mujoco_geometry(table_map):
    model = table_map["model"]
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    data.qpos[6:9] = so101_map.BOX_POSITION
    mujoco.mj_forward(model, data)
    floor_and_box = [model.geom("floor").id, model.geom("box").id]
    assert collision.true_clearance(model, data, floor_and_box) == pytest.approx(0.106, abs=0.01)
