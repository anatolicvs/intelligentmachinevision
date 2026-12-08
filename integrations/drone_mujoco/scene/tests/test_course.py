"""Tests of the gate course (scene/course.py).

Run from the repository root:

    python -m pytest -q integrations/drone_mujoco/scene

The render test needs an OpenGL context (for example MUJOCO_GL=egl); it skips without one.
"""

import math

import mujoco
import numpy as np
import pytest

from integrations.drone_mujoco.scene import course as C

needs_menagerie = pytest.mark.skipif(
    not (C.menagerie_dir() / "x2.xml").is_file(), reason="Menagerie X2 not found"
)
pytestmark = needs_menagerie


def test_contract_api():
    model = C.build_course()
    assert isinstance(model, mujoco.MjModel)
    assert C.FRONT_CAMERA == "front"
    assert model.nu == 4
    assert [model.actuator(i).name for i in range(4)] == [
        "thrust1",
        "thrust2",
        "thrust3",
        "thrust4",
    ]
    np.testing.assert_allclose(model.actuator_ctrlrange, [[0.0, 13.0]] * 4)
    assert model.opt.timestep == pytest.approx(0.01)
    cam = model.camera(C.FRONT_CAMERA)
    assert model.cam_bodyid[cam.id] == model.body("x2").id
    assert float(model.cam_fovy[cam.id]) == pytest.approx(90.0)
    for key in (
        "post_y",
        "bar_z",
        "opening_width",
        "opening_height",
        "fixed_track",
        "random_y",
        "random_z",
    ):
        assert key in C.GATE_SPEC


def test_opening_from_frame_numbers():
    g = C.GATE_SPEC
    assert g["opening_width"] == pytest.approx(2 * (g["post_y"] - g["half_thickness"]))
    assert g["opening_height"] == pytest.approx(2 * (g["bar_z"] - g["half_thickness"]))


def test_start_pose_and_no_contact():
    model = C.build_course()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.body("x2").xpos, C.GATE_SPEC["start_pos"])
    assert data.ncon == 0
    assert float(model.body_subtreemass[model.body("x2").id]) == pytest.approx(1.325)


@pytest.mark.parametrize("rotated", [False, True])
def test_fixed_track(rotated):
    model = C.build_course("fixed", rotated=rotated)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pos, mats = C.gate_poses(model, data)
    for i, name in enumerate(C.GATE_NAMES):
        spec = C.GATE_SPEC["fixed_track"][name]
        np.testing.assert_allclose(pos[i], spec["pos"])
        yaw = math.degrees(math.atan2(mats[i][1, 0], mats[i][0, 0]))
        assert yaw == pytest.approx(spec["yaw_deg"] if rotated else 0.0, abs=1e-9)
        np.testing.assert_allclose(data.xpos[model.body(name).id], spec["pos"])


def test_random_track_ranges_and_seed():
    g = C.GATE_SPEC
    for seed in range(30):
        layout = C.gate_layout("random", rotated=True, seed=seed)
        for i, gate in enumerate(layout):
            assert gate["pos"][0] == g["gate_x"][i]
            assert g["random_y"][0] <= gate["pos"][1] <= g["random_y"][1]
            assert g["random_z"][0] <= gate["pos"][2] <= g["random_z"][1]
            assert g["random_yaw_deg"][0] <= gate["yaw_deg"] <= g["random_yaw_deg"][1]
    assert C.gate_layout("random", True, 7) == C.gate_layout("random", True, 7)
    assert C.gate_layout("random", True, 7) != C.gate_layout("random", True, 8)
    assert all(
        g_["yaw_deg"] == 0.0 for g_ in C.gate_layout("random", rotated=False, seed=3)
    )
    with pytest.raises(ValueError):
        C.gate_layout("loop")


def test_nose_is_minus_x_and_camera_looks_forward():
    model = C.build_course()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cam = model.camera(C.FRONT_CAMERA).id
    view_dir = -data.cam_xmat[cam].reshape(3, 3)[:, 2]
    np.testing.assert_allclose(view_dir, C.X2_NOSE_AXIS_BODY, atol=1e-12)
    # The camera sits ahead of the mesh nose, so the mesh does not block the view.
    gid = next(
        i
        for i in range(model.ngeom)
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
    )
    mid = model.geom_dataid[gid]
    verts = model.mesh_vert[
        model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]
    ]
    body = model.body("x2").id
    vb = (
        verts @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
    ) - data.xpos[body]
    centre = vb[np.abs(vb[:, 1]) < 0.04]
    assert data.cam_xpos[cam][0] - data.xpos[body][0] < centre[:, 0].min()
    # The flight frame F (forward-left-up) maps the nose to +x_F.
    np.testing.assert_allclose(
        C.R_BODY_FROM_FLIGHT @ np.array([1.0, 0.0, 0.0]), C.X2_NOSE_AXIS_BODY
    )


@pytest.mark.parametrize("seed", [None, *range(20)])
def test_front_camera_sees_first_gate(seed):
    """All four inner corners of the first gate project into a 640 x 480 front image from the start pose."""
    track = "fixed" if seed is None else "random"
    model = C.build_course(track, rotated=True, seed=seed)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    corners = C.gate_opening_corners(model, data)[0]
    uv, depth = C.project_points(model, data, C.FRONT_CAMERA, corners, 640, 480)
    assert np.all(depth > 1.0)
    assert np.all((uv[:, 0] > 0) & (uv[:, 0] < 640) & (uv[:, 1] > 0) & (uv[:, 1] < 480))


def test_projection_matches_render_centre():
    """A point on the optical axis projects to the image centre."""
    model = C.build_course()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cam = model.camera(C.FRONT_CAMERA).id
    point = data.cam_xpos[cam] + 3.0 * (-data.cam_xmat[cam].reshape(3, 3)[:, 2])
    uv, depth = C.project_points(model, data, C.FRONT_CAMERA, point[None], 640, 480)
    np.testing.assert_allclose(uv[0], [320.0, 240.0], atol=1e-9)
    assert depth[0] == pytest.approx(3.0)


def test_set_gate_layout_moves_gates_and_contact():
    model = C.build_course("fixed")
    data = mujoco.MjData(model)
    layout = C.gate_layout("random", rotated=True, seed=11)
    C.set_gate_layout(model, data, layout)
    mujoco.mj_forward(model, data)
    pos, _ = C.gate_poses(model, data)
    np.testing.assert_allclose(pos, [g["pos"] for g in layout])
    # Put the drone into the left post of the first gate: a contact with a gate geom must appear.
    post = model.geom(f"{C.GATE_NAMES[0]}_post_left").id
    data.qpos[0:3] = data.geom_xpos[post]
    mujoco.mj_forward(model, data)
    drone = set(C.x2_collision_geoms(model))
    obstacles = set(C.obstacle_geoms(model))
    hits = [
        (c.geom1, c.geom2)
        for c in data.contact[: data.ncon]
        if (c.geom1 in drone and c.geom2 in obstacles)
        or (c.geom2 in drone and c.geom1 in obstacles)
    ]
    assert hits


def test_timestep_override():
    assert C.build_course(timestep=0.002).opt.timestep == pytest.approx(0.002)


def _renderer(model):
    try:
        return mujoco.Renderer(model, 480, 640)
    except Exception as exc:  # noqa: BLE001 - any GL backend error means: no OpenGL context here
        pytest.skip(f"no OpenGL context: {exc}")


def test_render_front_camera_shows_red_gate():
    model = C.build_course("fixed", rotated=True)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = _renderer(model)
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=C.FRONT_CAMERA)
    seg = renderer.render()
    renderer.close()
    red = set(C.gate_ids(model)["red_gate"]["geoms"])
    is_geom = seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
    red_pixels = int((np.isin(seg[..., 0], list(red)) & is_geom).sum())
    assert red_pixels > 2000
