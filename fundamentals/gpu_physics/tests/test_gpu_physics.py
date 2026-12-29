"""Tests of the GPU physics labs 1 to 4. Each test checks one statement of the lesson.

Run (from the repository root):  pixi run -e gpusim gpu-test

The first run compiles the kernels of MuJoCo Warp. That takes some minutes.
Later runs read the kernel cache in ~/.cache/warp and take about one minute.
"""

import numpy as np
import pytest

wp = pytest.importorskip("warp", reason="the pixi environment `gpusim` has Warp")
pytest.importorskip("mujoco_warp", reason="the pixi environment `gpusim` has MuJoCo Warp")

from fundamentals.gpu_physics import mjwarp_lab, mjwarp_render, so101, warp_basics  # noqa: E402

DEVICE = mjwarp_lab.default_device()
HAS_GPU = DEVICE.startswith("cuda")


@pytest.fixture(scope="module")
def model():
    return so101.load()


# --- Lab 1: one Warp kernel --------------------------------------------------------------


def test_the_kernel_gives_the_numpy_result():
    theta0, omega0, length = warp_basics.initial_state(64)
    theta_np, omega_np = warp_basics.simulate_numpy(theta0, omega0, length, 200)
    theta_wp, omega_wp = warp_basics.simulate_warp(theta0, omega0, length, 200, device="cpu")
    assert np.allclose(theta_np, theta_wp, atol=1e-5)
    assert np.allclose(omega_np, omega_wp, atol=1e-5)


@pytest.mark.skipif(not HAS_GPU, reason="no CUDA device")
def test_the_same_kernel_runs_on_the_gpu():
    theta0, omega0, length = warp_basics.initial_state(1000)
    cpu, _ = warp_basics.simulate_warp(theta0, omega0, length, 100, device="cpu")
    gpu, _ = warp_basics.simulate_warp(theta0, omega0, length, 100, device=DEVICE)
    assert np.allclose(cpu, gpu, atol=1e-5)


def test_the_tape_gradient_equals_the_textbook_value():
    """A small swing: angle(t) = omega0 / w * sin(w t). The derivative to omega0 is sin(w t) / w."""
    _, gradient = warp_basics.final_angle_gradient(omega0=0.1, length=1.0, steps=50, dt=0.01)
    assert gradient == pytest.approx(warp_basics.small_angle_gradient(1.0, 0.5), rel=0.01)


def test_the_tape_gradient_equals_a_finite_difference():
    def final_angle(omega0):
        theta, _ = warp_basics.simulate_numpy([0.0], [omega0], [1.0], 80, dt=0.01, damping=0.3)
        return float(theta[0])

    _, gradient = warp_basics.final_angle_gradient(omega0=0.5, length=1.0, steps=80, dt=0.01, damping=0.3)
    finite_difference = (final_angle(0.55) - final_angle(0.45)) / 0.1
    assert gradient == pytest.approx(finite_difference, rel=0.02)


# --- Lab 2: one world, two engines -------------------------------------------------------


@pytest.mark.parametrize("scenario", mjwarp_lab.SCENARIOS)
def test_one_world_of_mujoco_warp_equals_mujoco_c(model, scenario):
    result = mjwarp_lab.agreement(model, steps=100, scenario=scenario, device=DEVICE)
    assert result["max_arm_error_rad"] < 1e-4  # float32 on the device, float64 in MuJoCo C
    assert result["max_box_error_m"] < 1e-5
    moved = np.abs(result["mujoco"][-1, :6] - result["mujoco"][0, :6]).max()
    assert moved > 0.1  # the comparison is not trivial: the arm moved


# --- Lab 3: many worlds ------------------------------------------------------------------


def test_each_world_follows_its_own_command(model):
    result = mjwarp_lab.world_independence(model, nworld=4, steps=100, device=DEVICE)
    assert max(result["max_error_per_world_rad"]) < 1e-4  # world i equals a MuJoCo C run with command i
    assert result["spread_between_worlds_rad"] > 0.1  # and the worlds are different


def test_a_small_buffer_breaks_exactly_the_worlds_that_need_more_rows(model):
    result = mjwarp_lab.buffer_experiment(model, nworld=4, steps=100, device=DEVICE)
    need_more = {i for i, rows in enumerate(result["rows_needed"]) if rows > result["default_njmax"]}
    wrong = {i for i, error in enumerate(result["error_with_default_rad"]) if error > 1e-3}
    assert need_more, "the experiment needs one world or more above the default buffer size"
    assert wrong == need_more
    assert max(result["error_with_large_rad"]) < 1e-4  # a large buffer repairs each world
    assert max(result["rows_needed"]) <= result["large_njmax"]


@pytest.mark.skipif(not HAS_GPU, reason="no CUDA device")
def test_many_worlds_on_the_gpu_beat_one_cpu_core(model):
    cpu = mjwarp_lab.throughput_mujoco(model, steps=1000)
    gpu = mjwarp_lab.throughput(model, nworld=4096, steps=50, device=DEVICE)
    one = mjwarp_lab.throughput(model, nworld=1, steps=50, device=DEVICE)
    assert gpu["steps_per_second"] > 5 * cpu["steps_per_second"]
    assert one["steps_per_second"] < cpu["steps_per_second"]  # one world on a GPU is slower than MuJoCo C


# --- Lab 4: rendering --------------------------------------------------------------------


@pytest.mark.parametrize("camera", [so101.OVERVIEW_CAMERA, "wrist_cam"])
def test_gpu_depth_equals_cpu_ray_casting(model, camera):
    """Two independent depth sources agree. The wrist camera needs the rule "do not see your own mount"."""
    qpos, _ = so101.home(model)
    resolution = (64, 48)
    _, depth = mjwarp_render.render(model, qpos, camera, resolution, DEVICE)
    reference = mjwarp_render.depth_by_ray_casting(model, qpos, camera, resolution)
    difference = np.abs(depth[0] - reference)
    assert np.median(difference) < 1e-3
    assert (difference < 2e-3).mean() > 0.97  # pixels on an object edge can differ


def test_each_world_has_its_own_picture(model):
    qpos, _ = so101.home(model)
    other = qpos.copy()
    other[1] -= 0.8  # move the shoulder
    rgb, _ = mjwarp_render.render(model, np.stack([qpos, qpos, other]), so101.OVERVIEW_CAMERA, (64, 48), DEVICE)
    assert rgb.shape == (3, 48, 64, 3)
    assert np.abs(rgb[0] - rgb[1]).max() < 1e-6  # same state, same picture
    assert np.abs(rgb[0] - rgb[2]).mean() > 1e-3  # other state, other picture


def test_pinhole_numbers_come_from_the_field_of_view(model):
    fx, fy, cx, cy = mjwarp_render.intrinsics(model, "wrist_cam", (64, 48))
    assert fx == fy and (cx, cy) == (32.0, 24.0)
    assert fy == pytest.approx(24.0 / np.tan(np.deg2rad(61.0) / 2))  # fovy of the wrist camera: 61 degrees
