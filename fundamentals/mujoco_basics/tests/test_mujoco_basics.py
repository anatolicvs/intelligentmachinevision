"""Tests of the lesson "MuJoCo basics". Each test checks one statement of the tutorial notebook.

The models come from the pinned notebook itself (fundamentals/mujoco_basics/tutorial.ipynb, upstream commit
4fd02699), cell by cell. Each docstring names the cell. "Ours" marks a check that the notebook does not make.
The numbers in the comments come from runs on 2026-11-28 with mujoco 4.0.1 (login node and Slurm 26009078).

CPU only, no rendering, no OpenGL. Run from the repository root:
    third_party/mujoco_playground/.venv/bin/python -m pytest -q fundamentals/mujoco_basics/tests
    pixi run --frozen -e gpusim python -m pytest -q fundamentals/mujoco_basics/tests
"""

from __future__ import annotations

import ast
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "tutorial.ipynb"
CELLS = ["".join(cell["source"]) for cell in json.loads(NOTEBOOK.read_text())["cells"]]
G = 9.81


def notebook_xml(cell: int, name: str) -> str:
    """The MJCF string `name = \"\"\"...\"\"\"` of a notebook cell."""
    source = CELLS[cell]
    start = source.index(f'{name} = """') + len(name) + 6
    return source[start:source.index('"""', start)]


def notebook_functions(cell: int, namespace: dict) -> dict:
    """Execute only the function definitions of a notebook cell (no rendering code)."""
    tree = ast.parse(CELLS[cell])
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    exec(compile(tree, f"<cell {cell}>", "exec"), namespace)
    return namespace


def load(cell: int, name: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_string(notebook_xml(cell, name))
    return model, mujoco.MjData(model)


def run_until(model, data, seconds: float):
    while data.time < seconds - 1e-12:
        mujoco.mj_step(model, data)


class SceneOnly:
    """CPU stand-in for mujoco.Renderer: the same mjvScene and free camera, no OpenGL context.

    Renderer.update_scene with no camera uses mjv_defaultFreeCamera and mjv_updateScene (rendering/classic/renderer.py).
    The default image size of Renderer is 240 x 320.
    """

    def __init__(self, model, height=240, width=320):
        self.model, self.height, self.width = model, height, width
        self.scene = mujoco.MjvScene(model, maxgeom=10000)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        mujoco.mjv_defaultFreeCamera(model, self.camera)

    def update_scene(self, data):
        mujoco.mjv_updateScene(self.model, data, mujoco.MjvOption(), None, self.camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)


# --------------------------------------------------------------------------- MJCF, mjModel, named access


def test_mjcf_defaults_fill_the_missing_position_and_type():
    """Cells 4-5: red_box has no pos, green_sphere has no type. The defaults are 0 0 0 and sphere."""
    model, _ = load(4, "xml")
    assert model.ngeom == 2  # cell 7
    np.testing.assert_array_equal(model.geom("red_box").pos, [0, 0, 0])
    assert model.geom("green_sphere").type[0] == mujoco.mjtGeom.mjGEOM_SPHERE
    np.testing.assert_array_equal(model.geom_rgba, [[1, 0, 0, 1], [0, 1, 0, 1]])  # cell 8


def test_a_wrong_name_raises_keyerror_that_lists_the_valid_names():
    """Cell 10: model.geom() without a name tells the valid names."""
    model, _ = load(4, "xml")
    with pytest.raises(KeyError) as error:
        model.geom()
    assert "green_sphere" in str(error.value) and "red_box" in str(error.value)


def test_named_access_is_a_shortcut_for_mj_name2id():
    """Cells 12-18: model.geom('green_sphere') and mj_name2id give the same id; body 0 is the world."""
    model, _ = load(4, "xml")
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "green_sphere")
    assert index == model.geom("green_sphere").id == 1
    np.testing.assert_array_equal(model.geom_rgba[index], model.geom("green_sphere").rgba)
    assert model.geom(1).name == "green_sphere"
    assert model.body(0).name == "world"


# --------------------------------------------------------------------------- mjData: state and derived quantities


def test_derived_positions_stay_zero_until_mj_kinematics():
    """Cells 22-26: geom_xpos is zero in a new MjData. mj_kinematics computes it."""
    model, data = load(4, "xml")
    np.testing.assert_array_equal(data.geom_xpos, np.zeros((2, 3)))
    mujoco.mj_kinematics(model, data)
    np.testing.assert_allclose(data.geom("green_sphere").xpos, [0.2, 0.2, 0.2])


def test_mj_forward_computes_the_positions_too():
    """Cell 29: mj_forward runs the whole pipeline up to the accelerations, kinematics included."""
    model, data = load(4, "xml")
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.geom_xpos, [[0, 0, 0], [0.2, 0.2, 0.2]])


def test_mj_resetdata_sets_the_derived_positions_back_to_zero():
    """Ours, cells 69, 73, 77: after mj_resetData the first frame renders before any mj_forward.

    The first video frame of these cells is black (Slurm 26009078: mean brightness 0.0, next frame above 4).
    """
    model, data = load(67, "free_body_MJCF")
    mujoco.mj_forward(model, data)
    assert np.abs(data.geom_xpos).max() > 0.1
    mujoco.mj_resetData(model, data)
    np.testing.assert_array_equal(data.geom_xpos, 0.0)
    np.testing.assert_array_equal(data.cam_xpos, 0.0)


def test_a_model_without_joints_has_no_degree_of_freedom():
    """Cells 36-37: nothing moves. Time still advances by one timestep per mj_step."""
    model, data = load(4, "xml")
    assert model.nq == model.nv == 0
    for _ in range(10):
        mujoco.mj_step(model, data)
    assert data.time == pytest.approx(10 * 0.002)
    np.testing.assert_allclose(data.geom_xpos, [[0, 0, 0], [0.2, 0.2, 0.2]])


# --------------------------------------------------------------------------- simulation, degrees of freedom


def test_default_timestep_is_2_ms_gravity_points_down_integrator_is_euler():
    """Cells 35, 40, 42, 49: timestep 0.002 s, gravity (0, 0, -9.81), the default integrator is Euler."""
    model, _ = load(38, "xml")
    assert model.opt.timestep == 0.002
    np.testing.assert_array_equal(model.opt.gravity, [0, 0, -G])
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER


def test_a_hinge_adds_one_degree_of_freedom():
    """Cells 44-45: one hinge joint, one generalized position, one generalized velocity."""
    model, data = load(38, "xml")
    assert model.nq == model.nv == 1
    assert model.jnt_type[0] == mujoco.mjtJoint.mjJNT_HINGE
    assert data.qpos.shape == data.qvel.shape == (1,)


def test_flipping_the_sign_of_gravity_reverses_the_fall():
    """Cell 42: gravity (0, 0, 10) swings the body up instead of down.

    At rest only gravity acts, thus qacc scales with g: ratio -10 / 9.81. Measured: -17.59 and +17.94 rad/s^2.
    The center of mass falls from 0.012 m to -0.108 m in 0.2 s, or rises to +0.100 m.
    """
    model, data = load(38, "xml")
    result = {}
    for gravity in ((0, 0, -G), (0, 0, 10)):
        model.opt.gravity = gravity
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        qacc, com0 = data.qacc[0], data.subtree_com[1, 2]
        run_until(model, data, 0.2)
        result[gravity[2]] = (qacc, data.subtree_com[1, 2] - com0)
    assert result[10][0] / result[-G][0] == pytest.approx(-10 / G, rel=1e-9)
    assert result[-G][1] < -0.1 and result[10][1] > 0.08


# --------------------------------------------------------------------------- free joint: the tippe top


def test_a_free_joint_has_7_positions_and_6_velocities():
    """Cells 50-51: 3 numbers for the position, 4 for the unit quaternion; 3 + 3 velocities."""
    model, data = load(48, "tippe_top")
    assert (model.nq, model.nv) == (7, 6)
    np.testing.assert_array_equal(data.qpos, [0, 0, 0.02, 1, 0, 0, 0])
    np.testing.assert_array_equal(data.qvel, np.zeros(6))
    mujoco.mj_resetDataKeyframe(model, data, 0)
    np.testing.assert_array_equal(data.qvel, [0, 0, 0, 0, 1, 200])  # the keyframe "spinning"


def test_the_quaternion_stays_a_unit_quaternion():
    """Cell 51: the orientation is a unit quaternion. mj_step keeps its length 1."""
    model, data = load(48, "tippe_top")
    mujoco.mj_resetDataKeyframe(model, data, 0)
    run_until(model, data, 2.0)
    assert np.linalg.norm(data.qpos[3:7]) == pytest.approx(1.0, abs=1e-9)


def test_the_tippe_top_turns_upside_down():
    """Cells 52-54 (RK4): the top spins upright, then flips onto its stem.

    Measured: body z axis (z component) 0.999 at 2 s, first below 0 at 3.71 s, -0.981 at 5 s.
    Stem height 0.040 m at the start, 0.008 m after the flip.
    """
    model, data = load(48, "tippe_top")
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    assert data.geom("stem").xpos[2] == pytest.approx(0.04)
    run_until(model, data, 2.0)
    assert data.body("top").xmat[8] > 0.99
    run_until(model, data, 5.0)
    assert data.body("top").xmat[8] < -0.9
    assert data.geom("stem").xpos[2] < 0.01


# --------------------------------------------------------------------------- chaotic pendulum: chaos and the timestep


def pendulum_run(model, root_velocity: float, perturbation=None, seconds: float = 10.0):
    """Root angle and total energy at each step, like cells 61-63."""
    data = mujoco.MjData(model)
    data.qvel[0] = root_velocity
    if perturbation is not None:
        data.qvel[:] += perturbation
    steps = int(round(seconds / model.opt.timestep))
    angle, energy = np.zeros(steps), np.zeros(steps)
    for i in range(steps):
        mujoco.mj_step(model, data)
        angle[i] = data.joint("root").qpos.item()
        energy[i] = data.energy[0] + data.energy[1]
    return angle, energy


def test_the_same_start_gives_the_same_trajectory():
    """Ours: MuJoCo is deterministic. Chaos in cell 61 comes from the perturbation, not from noise."""
    model, _ = load(57, "chaotic_pendulum")
    first, _ = pendulum_run(model, 10.0, seconds=3.0)
    second, _ = pendulum_run(model, 10.0, seconds=3.0)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_perturbation_of_1e_7_grows_into_a_large_difference(seed):
    """Cell 61: chaos. qvel + 1e-7 * randn changes the root angle by less than 1e-6 rad at 1 s.

    Within 10 s the difference grows by about 7 orders of magnitude. Measured maximum: 0.98, 2.55, 2.55 rad.
    """
    model, _ = load(57, "chaotic_pendulum")
    base, _ = pendulum_run(model, 10.0)
    perturbation = 1e-7 * np.random.default_rng(seed).standard_normal(model.nv)
    other, _ = pendulum_run(model, 10.0, perturbation)
    difference = np.abs(other - base)
    assert difference[999] < 1e-6  # t = 1 s (timestep 1 ms)
    assert difference.max() > 0.5


def test_a_smaller_timestep_keeps_the_energy_closer_to_constant():
    """Cell 63: no friction, no damping, yet the energy varies: time is discrete.

    Measured range of the total energy over 10 s, timesteps 10, 3.2, 1, 0.32, 0.1 ms:
    1.174, 0.368, 0.183, 0.0217, 0.0185 J.
    """
    model, _ = load(57, "chaotic_pendulum")
    ranges = []
    for dt in np.power(10, np.linspace(-2, -4, 5)):
        model.opt.timestep = dt
        _, energy = pendulum_run(model, 9.0)
        ranges.append(energy.max() - energy.min())
    assert all(a > b for a, b in zip(ranges, ranges[1:]))
    assert ranges[0] / ranges[-1] > 30


def first_warning(model, root_velocity: float, seconds: float = 10.0):
    data = mujoco.MjData(model)
    data.qvel[0] = root_velocity
    for i in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if data.warning.number.any():
            return i, mujoco.mjtWarning(int(np.nonzero(data.warning.number)[0][0])).name
    return None


def test_a_large_timestep_diverges_with_a_badqacc_warning():
    """Cell 65: root velocity 11 rad/s. At 31.6 ms the run stops at step 45 (1.4 s), at 10 ms at step 385 (3.9 s).

    Ours: with 9 rad/s (cell 63) the 10 ms run reaches 10 s without a warning.
    """
    model, _ = load(57, "chaotic_pendulum")
    model.opt.timestep = 10**-1.5
    late = first_warning(model, 11.0)
    assert late is not None and late[1] == "mjWARN_BADQACC"
    time_large = late[0] * model.opt.timestep
    model.opt.timestep = 0.01
    early = first_warning(model, 11.0)
    assert early is not None and early[1] == "mjWARN_BADQACC"
    assert time_large < early[0] * model.opt.timestep
    assert first_warning(model, 9.0) is None


# --------------------------------------------------------------------------- contacts


def test_a_resting_box_has_4_contacts_and_carries_its_weight():
    """Cells 67-71: at rest the normal forces add up to m g. Measured: 87.356 N, mass 8.905 kg, 4 contacts.

    The floor is stiff (solref .001), thus the penetration is below 1 micrometer.
    """
    model, data = load(67, "free_body_MJCF")
    run_until(model, data, 3.0)
    weight = model.body("box_and_sphere").mass[0] * G
    force, total = np.zeros(6), 0.0
    for j in range(data.ncon):
        mujoco.mj_contactForce(model, data, j, force)
        total += force[0]
        np.testing.assert_allclose(data.contact[j].frame[:3], [0, 0, 1], atol=1e-9)  # contact normal
        assert abs(data.contact[j].dist) < 1e-6
    assert data.ncon == 4
    assert total == pytest.approx(weight, rel=1e-6)


def test_qfrc_constraint_of_the_free_joint_is_the_total_contact_force():
    """Cell 71, the question "do you see why?": the first 3 DoFs of a free joint are world translations.

    Thus qfrc_constraint[0:3] equals the sum of all contact forces in world coordinates, also while the box rolls.
    """
    model, data = load(67, "free_body_MJCF")
    data.qvel[3:6] = [2.0, -1.0, 1.5]
    checked = 0
    for _ in range(499):
        mujoco.mj_step(model, data)
        if data.ncon == 0:
            continue
        mujoco.mj_forward(model, data)
        world, force = np.zeros(3), np.zeros(6)
        for j in range(data.ncon):
            mujoco.mj_contactForce(model, data, j, force)
            world += data.contact[j].frame.reshape(3, 3).T @ force[:3]
        np.testing.assert_allclose(data.qfrc_constraint[0:3], world, rtol=1e-6, atol=1e-6)
        checked += 1
    assert checked > 100


def test_the_first_contact_comes_at_the_free_fall_time():
    """Ours, cells 67-69: the box bottom falls 0.4 m. Free fall: sqrt(2 * 0.4 / g) = 0.2856 s. Measured: 0.288 s."""
    model, data = load(67, "free_body_MJCF")
    while data.ncon == 0:
        mujoco.mj_step(model, data)
    assert data.time == pytest.approx(np.sqrt(2 * 0.4 / G), abs=2 * model.opt.timestep)


# --------------------------------------------------------------------------- friction


SLOPE = np.arctan(0.3)  # cell 73: floor zaxis "-.3 0 1"
DOWNHILL = np.array([-np.cos(SLOPE), 0.0, -np.sin(SLOPE)])


def slide(box_friction: float, seconds: float = 3.0):
    """Position and velocity along the slope of the second box of cell 73, at each step."""
    xml = notebook_xml(73, "MJCF").replace('<geom friction=".33"/>', f'<geom friction="{box_friction}"/>')
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    times, position, velocity = [], [], []
    while data.time < seconds - 1e-12:
        mujoco.mj_step(model, data)
        times.append(data.time)
        position.append(data.body(2).xpos @ DOWNHILL)
        velocity.append(data.qvel[6:9] @ DOWNHILL)
    return np.array(times), np.array(position), np.array(velocity)


@pytest.mark.parametrize("mu", [0.1, 0.2, 0.25])
def test_below_the_friction_cone_the_box_slides_with_the_coulomb_acceleration(mu):
    """Ours, cell 73: slope tan = 0.3. For mu < 0.3: a = g (sin - mu cos). Measured error below 0.8 %."""
    times, _, velocity = slide(mu)
    i1, i2 = np.searchsorted(times, [1.0, 2.0])
    acceleration = (velocity[i2] - velocity[i1]) / (times[i2] - times[i1])
    assert acceleration == pytest.approx(G * (np.sin(SLOPE) - mu * np.cos(SLOPE)), rel=0.02)


def test_inside_the_friction_cone_the_box_stops():
    """Cell 73: the box with friction .33 (above tan = 0.3) slides from the impact, then stops.

    Measured from 2 s to 3 s: 3.0 mm for friction .33, 1.5 mm for friction 1 (soft contacts creep).
    """
    for mu in (0.33, 1.0):
        times, position, velocity = slide(mu)
        i2 = np.searchsorted(times, 2.0)
        assert abs(velocity[i2]) < 0.01
        assert position[-1] - position[i2] < 0.005


def test_a_contact_uses_the_larger_friction_of_its_two_geoms():
    """Ours, cell 73: the floor has friction .1. A box with friction .02 or .05 slides exactly like .1."""
    _, reference, _ = slide(0.1, seconds=1.0)
    for mu in (0.02, 0.05):
        _, position, _ = slide(mu, seconds=1.0)
        np.testing.assert_array_equal(position, reference)


# --------------------------------------------------------------------------- tendons, actuators and sensors


def test_a_motor_force_is_gear_times_ctrl():
    """Cells 75-77: <motor gear="1"/>, ctrl 20. The joint gets 20 N m."""
    model, data = load(75, "MJCF")
    data.ctrl = 20
    mujoco.mj_forward(model, data)
    dof = model.jnt_dofadr[model.joint("swing").id]
    assert data.actuator_force[0] == pytest.approx(20.0)
    assert data.qfrc_actuator[dof] == pytest.approx(model.actuator_gear[0, 0] * 20.0)


def test_joint_damping_is_a_passive_force_against_the_velocity():
    """Cell 75: damping="1" on the bat joint. qfrc_passive = -damping * qvel."""
    model, data = load(75, "MJCF")
    data.ctrl = 20
    for _ in range(20):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    dof = model.jnt_dofadr[model.joint("swing").id]
    assert data.qvel[dof] > 1.0
    assert data.qfrc_passive[dof] == pytest.approx(-model.dof_damping[dof] * data.qvel[dof])


def test_the_tendon_limit_pulls_the_wire_back_to_its_range():
    """Cell 75: the wire starts at 0.424 m, its range ends at 0.35 m. After 1 s it is at most 0.354 m."""
    model, data = load(75, "MJCF")
    mujoco.mj_forward(model, data)
    assert data.ten_length[0] == pytest.approx(np.sqrt(0.18))
    assert model.tendon_range[0, 1] == 0.35
    data.ctrl = 20
    run_until(model, data, 1.0)
    longest = 0.0
    while data.time < 3.0:
        mujoco.mj_step(model, data)
        longest = max(longest, data.ten_length[0])
    assert longest < 0.36


def test_an_accelerometer_reads_zero_in_free_fall_and_plus_g_at_rest():
    """Ours, for cells 77-80: an accelerometer measures acceleration minus gravity."""
    fall = """<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom type="box" size=".1 .1 .1"/>
      <site name="imu"/></body></worldbody><sensor><accelerometer name="acc" site="imu"/></sensor></mujoco>"""
    model = mujoco.MjModel.from_xml_string(fall)
    data = mujoco.MjData(model)
    run_until(model, data, 0.1)
    np.testing.assert_allclose(data.sensor("acc").data, 0.0, atol=1e-9)
    rest = fall.replace("<worldbody>", '<worldbody><geom type="plane" size="1 1 .1"/>').replace('pos="0 0 1"',
                                                                                                'pos="0 0 .1"')
    model = mujoco.MjModel.from_xml_string(rest)
    data = mujoco.MjData(model)
    run_until(model, data, 2.0)
    np.testing.assert_allclose(data.sensor("acc").data, [0, 0, G], atol=1e-6)


def test_the_largest_accelerometer_spike_is_the_wire_not_the_bat():
    """Cells 77-80, our finding. Cell 80 says the bat hits are visible. They are, but the largest spike is not one.

    Measured: 200.9 m/s^2 at 0.290 s, the wire goes taut (tendon limit active), no bat contact.
    The bat hits the box first at 0.596 s (62.2 m/s^2) and again at 1.512 s (79.4 m/s^2).
    """
    model, data = load(75, "MJCF")
    data.ctrl = 20
    bat = model.geom("bat").id
    box = {model.geom("red_box").id, model.geom("green_sphere").id}
    rows = []
    while data.time < 3.0:
        mujoco.mj_step(model, data)
        hit = any(bat in (c.geom[0], c.geom[1]) and {c.geom[0], c.geom[1]} & box for c in data.contact[: data.ncon])
        wire = mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON in data.efc_type[: data.nefc]
        rows.append((data.time, np.linalg.norm(data.sensor("accelerometer").data), hit, wire))
    times, magnitude, hit, wire = (np.array(column) for column in zip(*rows))
    peak = int(np.argmax(magnitude * (times > 0.05)))  # skip t = 0: the wire starts too long
    assert times[peak] == pytest.approx(0.29, abs=0.01)
    assert wire[peak] and not hit[peak]
    first_hit = times[np.argmax(hit)]
    assert first_hit == pytest.approx(0.596, abs=0.01)
    assert magnitude[(times > first_hit - 0.005) & (times < first_hit + 0.05)].max() > 50


# --------------------------------------------------------------------------- advanced rendering, without OpenGL


def test_the_camera_matrix_maps_the_look_at_point_to_the_image_center():
    """Cells 87-88: compute_camera_matrix of the notebook, on the scene of cell 82 and our CPU stand-in.

    The free camera looks at model.stat.center. That point must land on pixel ((W-1)/2, (H-1)/2) = (159.5, 119.5).
    """
    model, data = load(82, "xml")
    mujoco.mj_forward(model, data)
    namespace = notebook_functions(87, {"np": np, "model": model})
    renderer = SceneOnly(model)
    matrix = namespace["compute_camera_matrix"](renderer, data)
    x, y, s = matrix @ np.append(renderer.camera.lookat, 1.0)
    assert (x / s, y / s) == pytest.approx((159.5, 119.5), abs=1e-3)
    # The 8 corners of the box of cell 88 land inside the image.
    index = model.geom("red_box").id
    offsets = np.array([-1, 1]) * model.geom_size[index][:, None]
    corners = data.geom_xpos[index][:, None] + data.geom_xmat[index].reshape(3, 3) @ np.stack(
        list(itertools.product(*offsets))).T
    xs, ys, s = matrix @ np.vstack([corners, np.ones(8)])
    assert np.all((xs / s > 0) & (xs / s < 320) & (ys / s > 0) & (ys / s < 240))


def test_a_visual_capsule_changes_the_scene_not_the_model():
    """Cells 89-90: add_visual_capsule of the notebook adds one mjvGeom to the scene. The model keeps its geoms."""
    model, data = load(82, "xml")
    mujoco.mj_forward(model, data)
    namespace = notebook_functions(90, {"np": np, "mujoco": mujoco})
    renderer = SceneOnly(model)
    renderer.update_scene(data)
    before = renderer.scene.ngeom
    namespace["add_visual_capsule"](renderer.scene, np.zeros(3), np.array([0, 0, 1.0]), 0.01, np.ones(4))
    assert renderer.scene.ngeom == before + 1
    assert model.ngeom == 2
    np.testing.assert_allclose(renderer.scene.geoms[before].size, [0.01, 0.01, 0.5])  # half length 0.5
    renderer.update_scene(data)
    assert renderer.scene.ngeom == before  # update_scene clears the scene (cell 91)


def test_get_geom_speed_is_the_norm_of_angular_and_linear_velocity_together():
    """Cell 90, our finding: mj_objectVelocity returns 6 numbers, 3 angular (rad/s) then 3 linear (m/s).

    get_geom_speed takes the norm of all 6, thus its "speed" mixes units. It only sets color and width of the trace.
    Measured after 0.4 s: 9.36 from get_geom_speed, 5.33 m/s linear, 5.35 m/s by finite difference.
    """
    model, data = load(82, "xml")
    namespace = notebook_functions(90, {"np": np, "mujoco": mujoco})
    run_until(model, data, 0.4)
    mujoco.mj_forward(model, data)
    velocity = np.zeros(6)
    index = model.geom("green_sphere").id
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, index, velocity, 0)
    assert namespace["get_geom_speed"](model, data, "green_sphere") == pytest.approx(np.linalg.norm(velocity))
    start = data.geom_xpos[index].copy()
    mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    finite_difference = np.linalg.norm(data.geom_xpos[index] - start) / model.opt.timestep
    assert np.linalg.norm(velocity[3:]) == pytest.approx(finite_difference, rel=0.01)
    assert np.linalg.norm(velocity) > 1.5 * finite_difference


def test_mjv_addgeoms_adds_only_the_dynamic_geoms():
    """Cells 91-92: mjv_addGeoms with mjCAT_DYNAMIC draws the moving body again, not the static floor."""
    model, data = load(67, "free_body_MJCF")
    mujoco.mj_forward(model, data)
    renderer = SceneOnly(model)
    renderer.update_scene(data)
    assert renderer.scene.ngeom == model.ngeom == 3
    mujoco.mjv_addGeoms(model, data, mujoco.MjvOption(), mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_DYNAMIC,
                        renderer.scene)
    assert renderer.scene.ngeom == 3 + 2  # red_box and green_sphere, no floor


# --------------------------------------------------------------------------- ours: the SO-101 exercises of the README


@pytest.fixture(scope="module")
def so101():
    module = pytest.importorskip("fundamentals.gpu_physics.so101")
    if not module.SCENE.exists():
        pytest.skip("third_party/mujoco_menagerie is missing")
    return module


def test_exercise_1_so101_state_sizes(so101):
    """6 hinges and the free joint of the box: nq = 6 + 7, nv = 6 + 6. Six position actuators. Timestep 5 ms."""
    model = so101.load(overview_camera=False)
    data = mujoco.MjData(model)
    assert (model.nq, model.nv, model.nu) == (13, 12, 6)
    assert model.opt.timestep == 0.005
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    np.testing.assert_array_equal(data.site_xpos, 0.0)  # derived: zero until mj_forward (cell 25)


def test_exercise_2_so101_position_servo_is_a_clipped_spring(so101):
    """force = kp (ctrl - q) - kv qvel, kp 998.22, kv 2.731, clipped to +-2.94 N m (so101.xml:38).

    Holding the keyframe, the servo stays off its target by gravity torque / kp. Measured: 3.94e-4 rad, shoulder lift.
    """
    model = so101.load(overview_camera=False)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("pickup").id)
    run_until(model, data, data.time + 1.0)
    mujoco.mj_forward(model, data)
    kp, kv = model.actuator_gainprm[1, 0], -model.actuator_biasprm[1, 2]
    expected = kp * (data.ctrl - data.qpos[:6]) - kv * data.qvel[:6]
    np.testing.assert_allclose(data.actuator_force, np.clip(expected, -2.94, 2.94), atol=1e-9)
    np.testing.assert_allclose(data.actuator_force, data.qfrc_bias[:6], atol=1e-6)  # it carries the gravity
    assert data.qpos[1] - data.ctrl[1] == pytest.approx(-data.qfrc_bias[1] / kp, rel=0.01)
    data.ctrl[1] += 0.1
    mujoco.mj_forward(model, data)
    assert data.actuator_force[1] == pytest.approx(2.94)  # 0.1 rad would ask for about 100 N m


def test_exercise_3_so101_euler_at_50_ms_loses_the_pose_implicitfast_keeps_it(so101):
    """Cells 49 and 63-65 on our arm: timestep 50 ms, hold the keyframe for 2 s.

    Measured: implicitfast 3.9e-4 rad from the target, Euler 0.28 rad.
    """
    error = {}
    for integrator in (mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtIntegrator.mjINT_EULER):
        model = so101.load(overview_camera=False)
        model.opt.timestep, model.opt.integrator = 0.05, integrator
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("pickup").id)
        run_until(model, data, data.time + 2.0)
        error[integrator] = np.abs(data.qpos[:6] - data.ctrl).max()
    assert error[mujoco.mjtIntegrator.mjINT_IMPLICITFAST] < 1e-3
    assert error[mujoco.mjtIntegrator.mjINT_EULER] > 0.1
