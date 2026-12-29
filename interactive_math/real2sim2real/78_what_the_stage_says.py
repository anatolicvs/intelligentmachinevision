# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import numpy as np
    # Scene 1, physical_ai/lesson01_usd_stage (helpers.py, run.py): a machine box in a file that writes centimetres and Y up
    MACHINE_M = np.array([0.4, 0.2, 1.2])  # width, depth, height in metres; the height lies along the up axis of the file
    PALLET = {"mpu": 0.01, "up": "Y", "numbers": np.array([40.0, 120.0, 20.0])}  # the numbers of the file along its X, Y, Z
    FACTORY = {"mpu": 0.001, "up": "Z"}  # the stage that references the file
    OPS = ["no op", "the scale", "the scale and the turn"]
    # Scene 2, physical_ai/lesson02_usd_assets (helpers.py): Machine.usda holds a dark housing color, your layer a light one
    DARK, LIGHT = 0.2, 0.9
    PLACES = {  # the place of your layer: (its name, the root layer, the sublayers that a layer lists)
        "a sublayer that the machine file lists": ("MaterialOverride.usda", "Machine.usda", {"Machine.usda": ["MaterialOverride.usda"]}),
        "a new root layer that lists the machine file": ("App.usda", "App.usda", {"App.usda": ["Machine.usda"]}),
        "the session layer": ("session layer", "Machine.usda", {}),
    }
    # Scene 3, physical_ai/lesson05_urdf_to_usd (helpers.py, run.py): the SimpleRobot of the Isaac Sim course, in metres
    CHASSIS = {"pos": np.array([0.0, 0.0, 1.0]), "scale": np.array([2.0, 1.0, 0.5]), "rot": np.eye(3)}
    WHEEL = {"pos": np.array([0.5, 0.75, 1.0]), "scale": np.array([0.75, 0.75, 0.25]),  # front left: a cylinder along its Z
             "rot": np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])}  # each wheel prim has a turn of 90 degrees about X


@app.function
def rot_x(deg):
    # from physical_ai/lesson01_usd_stage/helpers.py: the rotation about X by `deg` degrees
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


@app.function
def units_resolve(asset, stage):
    # from solution.py of that lesson (units_resolve_scale, up_axis_fix): the scale and the turn about X for a reference
    turn = 0.0 if asset["up"] == stage["up"] else (90.0 if (asset["up"], stage["up"]) == ("Y", "Z") else -90.0)
    return asset["mpu"] / stage["mpu"], turn


@app.function
def metric_size(numbers, scale, turn, mpu):
    # the same lesson (metric_size, run.py): the box of a referenced file along the stage axes X, Y, Z, in metres
    return np.abs(rot_x(turn) @ (scale * numbers)) * mpu


@app.function
def layer_order(subs, layers):
    # from physical_ai/lesson02_usd_assets/solution.py: each layer, then its sublayers, the first listed first
    return [name for layer in layers for name in [layer] + layer_order(subs, subs.get(layer, []))]


@app.function
def winner(order, holds):
    # the same file: the strongest layer that holds a value
    return next((name for name in order if name in holds), None)


@app.function
def local_rotations(body0, body1, joint_rot):
    # from physical_ai/lesson05_urdf_to_usd/solution.py (local_frames), rotations only: the joint frame in the space of each body
    return [body["rot"].T @ joint_rot for body in (body0, body1)]


@app.function
def frame_gap(body0, body1, rot0, rot1):
    # the same file, rotations only: the angle in degrees between the world frames that the two bodies give
    turn = (body0["rot"] @ rot0).T @ body1["rot"] @ rot1
    return np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1)))


@app.function
def drive_si(stiffness):
    # from physical_ai/lesson06_joint_drives/solution.py: the stiffness of an angular USD drive, per degree, as a value per radian
    return np.degrees(stiffness)


@app.function
def course_numbers():
    # numbers that the lessons measured: name -> (results file, key, value as the text shows it)
    f1, f2, f4, f5, f6 = (f"physical_ai/lesson{name}/figures/results.json" for name in (
        "01_usd_stage", "02_usd_assets", "04_drop_test", "05_urdf_to_usd", "06_joint_drives"))
    elbow = "units.GFR twin/02, elbow (USD table)"
    return {
        "fallback": (f1, "metrics.fresh_stage.meters_per_unit", 0.01), "cube_m": (f1, "metrics.cube_120.m.edge_m", 120),
        "cube_cm": (f1, "metrics.cube_120.unauthored.edge_m", 1.2), "cube_mm": (f1, "metrics.cube_120.mm.edge_m", 0.12),
        "bowl": (f1, "diagnosis.robolab_bowl.expected_m.0", 0.161), "bowl_read": (f1, "diagnosis.robolab_bowl.size_m.0", 0.00161),
        "fall_m": (f4, "units.stages.metre stage.fall_at_0_3s_m", 0.4445), "fall_cm": (f4, "units.stages.cm stage, no scene.fall_at_0_3s_m", 0.0044),
        "trees": (f2, "layers.random_trees.trials", 50), "trees_agree": (f2, "layers.random_trees.winner_agrees", 50),
        "rot1": (f5, "frames.after.local_rot1_xyz_deg.0", -90), "gap_before": (f5, "frames.before.gap_deg", 90),
        "elbow_usd": (f6, f"{elbow}.usd.stiffness", 0.698132), "elbow_si": (f6, f"{elbow}.newton.stiffness", 40.0),
    }


@app.function
def test_a_reference_keeps_its_metric_size_and_each_missing_op_shows():
    for a_mpu, a_up, s_mpu, s_up in [(a, b, c, d) for a in (1.0, 0.01, 0.001) for b in "YZ" for c in (1.0, 0.001) for d in "YZ"]:
        k, turn = units_resolve({"mpu": a_mpu, "up": a_up}, {"mpu": s_mpu, "up": s_up})  # the 24 references of run.py of lesson 01
        size = metric_size((MACHINE_M if a_up == "Z" else MACHINE_M[[0, 2, 1]]) / a_mpu, k, turn, s_mpu)
        assert np.allclose(size, MACHINE_M if s_up == "Z" else MACHINE_M[[0, 2, 1]])  # the height lies along the stage up axis
    k, turn = units_resolve(PALLET, FACTORY)
    heights = [metric_size(PALLET["numbers"], s, t, FACTORY["mpu"])[2] for s, t in ((1, 0), (k, 0), (k, turn))]
    assert np.allclose([k, turn, *heights], [10, 90, 0.02, 0.2, 1.2])  # units_resolve.page_case and the table of Ex 2 in the README


@app.function
def test_the_strongest_layer_wins_in_the_two_workflows_of_the_lesson():
    for place, layers, wins in (  # results.json of lesson 02, keys layers.page_workflow and layers.app_layer
            ("a sublayer that the machine file lists", ["session layer", "Machine.usda", "MaterialOverride.usda"], "Machine.usda"),
            ("a new root layer that lists the machine file", ["session layer", "App.usda", "Machine.usda"], "App.usda")):
        mine, root, subs = PLACES[place]
        assert layer_order(subs, ["session layer", root]) == layers and winner(layers, {"Machine.usda": DARK, mine: LIGHT}) == wins
    assert layer_order({"root": ["a", "c"], "a": ["b"]}, ["session", "root"]) == ["session", "root", "a", "b", "c"]


@app.function
def test_the_joint_frames_and_the_drive_values_equal_the_lessons():
    rot0, rot1 = local_rotations(CHASSIS, WHEEL, np.eye(3))
    assert np.allclose(rot0, np.eye(3)) and np.allclose(rot1, rot_x(-90))  # results.json of lesson 05, key frames.after
    for q1, gap, axis in ((np.eye(3), 90, [0, 0, 1]), (rot1, 0, [0, -1, 0])):  # gap_deg and newton_wheel_axis, before and after
        assert abs(frame_gap(CHASSIS, WHEEL, rot0, q1) - gap) < 1e-5 and np.allclose(CHASSIS["rot"] @ rot0 @ q1.T @ [0, 0, 1], axis)
    cn = {k: v[2] for k, v in course_numbers().items()}
    assert abs(drive_si(cn["elbow_usd"]) - cn["elbow_si"]) < 5e-5 and abs(frame_gap(CHASSIS, WHEEL, rot0, rot_x(90)) - 180) < 1e-5


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex
    cn = {k: v[2] for k, v in course_numbers().items()}
    ops = mo.ui.radio(OPS, value=OPS[0], label="The prim that references the file writes:")
    place = mo.ui.radio(list(PLACES), value=list(PLACES)[0], label="Your layer is:")
    twist = mo.ui.anywidget(TangleLatex(
        latex=r"R_J = R_0\,Q_0 = R_1\,Q_1, \qquad Q_1 = R_x\big(\note{a}{\tangle{a}}^\circ\big)",
        parameters={"a": {"value": 0, "min_value": -180, "max_value": 180, "step": 15, "digits": 0, "color": "#246bce"}},
        notes={"a": "turn of localRot1 about X"}, theme="light"))
    gain = mo.ui.slider(steps=[0.3, 0.5, 0.7, 1, 2, 5, 10, 20, 40], value=40, show_value=True, label="Stiffness in the USD file:")
    mo.md(rf"""
    # What the stage says
    A simulator loads a robot and its world from OpenUSD files. OpenUSD composes them into one scene, the stage.
    The files store bare numbers. A cube of size 120 can be {cn["cube_m"]} m, {cn["cube_cm"]} m or {cn["cube_mm"]} m.
    This chapter breaks four statements that give the numbers a meaning.
    They are the unit of length with the up axis, and the layer that wins. The other two are the frame of a joint and the unit of a drive gain.
    Each scene comes from a lesson of [`physical_ai/`](../../physical_ai/README.md).
    """)
    return ObservablePlot, cn, gain, mo, ops, place, twist


@app.cell(hide_code=True)
def _(ObservablePlot, cn, mo, ops):
    _n, (_k, _turn) = OPS.index(ops.value), units_resolve(PALLET, FACTORY)
    _sizes = [metric_size(PALLET["numbers"], s, t, FACTORY["mpu"]) for s, t in ((1, 0), (_k, 0), (_k, _turn))]
    _box = lambda size: np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * size[1:] / 2  # seen along X
    _plot = ObservablePlot("""Plot.plot({
        width, aspectRatio: 1, marginTop: 36, marginLeft: 60, marginBottom: 48, style: { fontSize: "15px" },
        x: { domain: [-0.7, 0.7], ticks: 5, label: "stage Y [m]" }, y: { domain: [-0.7, 0.7], ticks: 5, grid: true, label: "stage Z, up [m]" },
        marks: [
            Plot.line(shown, { fill: color, fillOpacity: 0.4, stroke: color, strokeWidth: 4 }),
            Plot.line(file, { stroke: "#444444", strokeWidth: 2.5, strokeDasharray: "6,5" }),
        ] })""", variables={"shown": _box(_sizes[_n]), "file": _box(MACHINE_M), "color": "#246bce" if _n == 2 else "#b45b1b"}, width=460, height=460)
    mo.vstack([mo.md(rf"""
    ## 1. The unit of length and the up axis
    `metersPerUnit` is the length of one unit in metres. `upAxis` names the axis that points up.
    A stage that writes neither still has both: OpenUSD then reads {cn["fallback"]} m for each unit, and Y up.

    [`lesson01_usd_stage`](../../physical_ai/lesson01_usd_stage/README.md) (Ex 2) references a machine box into a factory stage.
    The box is {MACHINE_M[0]} m wide, {MACHINE_M[1]} m deep and {MACHINE_M[2]} m high. Its file writes centimetres and Y up.
    The stage writes millimetres and Z up. The file keeps its own numbers and axes, so the prim that references it needs two ops.
    They are a scale $k$ and a turn about X by the angle $\theta$:

    $$k = \frac{{u_{{\mathrm{{file}}}}}}{{u_{{\mathrm{{stage}}}}}} = {_k:g}, \qquad
    R_x(\theta)\,\hat e_{{\mathrm{{file}}}} = \hat e_{{\mathrm{{stage}}}} \;\Rightarrow\; \theta = {_turn:g}^\circ$$

    Here $u$ is the length of one unit, and $\hat e$ is the up axis. Predict the height of the box for each choice. Then choose.
    """), ops, _plot, mo.md(rf"""
    Dashed: the box in its own file. Filled: the box as the stage shows it. It is **{_sizes[_n][2]:g} m** high.
    """), mo.accordion({"The answer": mo.md(rf"""
    With no op the box is {_sizes[0][2]:g} m high. The stage reads centimetre numbers as millimetres, and the height lies along Y.
    The scale gives the right unit, but the depth of the box points up: {_sizes[1][2]:g} m. Both ops give {_sizes[2][2]:g} m.

    One scene of the RoboLab benchmark writes no `metersPerUnit`. OpenUSD reads a bowl of {cn["bowl"]} m as {cn["bowl_read"]} m there.
    The simulator Newton takes every length as metres ([`lesson04_drop_test`](../../physical_ai/lesson04_drop_test/README.md), Ex 3).
    So gravity is 9.81 cm/s² in a centimetre stage without a physics scene.
    In 0.3 s a cube falls {cn["fall_cm"]} m there, and {cn["fall_m"]} m in a metre stage.
    """)})])
    return


@app.cell(hide_code=True)
def _(ObservablePlot, cn, mo, place):
    _mine, _root, _subs = PLACES[place.value]
    _order, _holds = layer_order(_subs, ["session layer", _root]), {"Machine.usda": DARK, _mine: LIGHT}
    _win = winner(_order, _holds)
    _color = lambda name: "rgb({0},{0},{0})".format(round(255 * _holds[name])) if name in _holds else "none"
    _rows = [[f"{i + 1}. {n}", _color(n), n == _win] for i, n in enumerate(_order)] + [["the housing in the stage", _color(_win), False]]
    _plot = ObservablePlot("""Plot.plot({
        width, height, marginLeft: 245, marginRight: 20, marginTop: 10, marginBottom: 10, style: { fontSize: "15px" },
        x: { axis: null, domain: [0, 1] }, y: { domain: rows.map((d) => d[0]), label: null, padding: 0.3, tickSize: 0 },
        marks: [Plot.barX(rows, { x: 1, y: "0", fill: (d) => d[1], stroke: (d) => (d[2] ? "#246bce" : "#777777"),
                                  strokeWidth: (d) => (d[2] ? 7 : 2) })] })""", variables={"rows": _rows}, width=620, height=70 * len(_rows))
    mo.vstack([mo.md(r"""
    ## 2. The layer that wins
    A stage composes many files, the layers. Several layers can hold a value for the same attribute.
    OpenUSD keeps the value of the strongest one ([`lesson02_usd_assets`](../../physical_ai/lesson02_usd_assets/README.md), Ex 1).
    The session layer is the strongest. The root layer comes next: the file that you open.
    A layer is stronger than each sublayer that it lists. The first sublayer of a list is the strongest.

    The lesson has a machine file with a dark housing. You want a light housing, and the machine file must keep its bytes.
    So your color goes into a layer of your own. Predict which place lets it win and keeps the machine file. Then choose.
    """), place, _plot, mo.md(rf"""
    The numbered bars are the layers, the strongest at the top. A filled bar holds a color for the housing, an empty bar holds none.
    The blue frame marks the layer that wins: **{_win}**. The last bar shows the housing of the stage.
    """), mo.accordion({"The answer": mo.md(rf"""
    Only the new root layer. It lists the machine file as its sublayer, so the light color wins and the machine file keeps its bytes.
    As a sublayer, your layer ranks below the machine file. It loses each value that the machine file holds itself.
    The machine file must also list it, so the save changes the file. The session layer wins too, but a save does not write it.
    The lesson compares the rule with OpenUSD on {cn["trees"]} random trees of sublayers. The winner agrees on {cn["trees_agree"]}.
    """)})])
    return


@app.cell(hide_code=True)
def _(ObservablePlot, cn, mo, twist):
    _q0, _q1 = local_rotations(CHASSIS, WHEEL, np.eye(3))[0], rot_x(twist.values["a"])
    _gap = frame_gap(CHASSIS, WHEEL, _q0, _q1)
    _axis = CHASSIS["rot"] @ _q0 @ _q1.T @ [0, 0, 1]  # the solver turns the wheel to R_1 = R_0 Q_0 Q_1^T

    def _wheels(axis):  # the outline and the axis of both front wheels, seen from the front: [y, z, name of the line]
        a = np.array([axis[1:], [-axis[2], axis[1]]])
        box = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1], [1, 1]]) * WHEEL["scale"][[2, 0]] / 2 @ a
        return [[y + p[0], WHEEL["pos"][2] + p[1], f"{name} {y}"] for y in (WHEEL["pos"][1], -WHEEL["pos"][1])
                for name, line in (("wheel", box), ("axis", [0 * a[0], 0.3 * a[0]])) for p in line]

    _plot = ObservablePlot("""Plot.plot({
        width, aspectRatio: 1, marginTop: 36, marginLeft: 60, marginBottom: 48, style: { fontSize: "15px" },
        x: { domain: [-1.3, 1.3], label: "Y [m]" }, y: { domain: [0.4, 1.6], ticks: 5, grid: true, label: "Z, up [m]" },
        marks: [
            Plot.rect([chassis], { x1: "0", x2: "1", y1: "2", y2: "3", fill: "#d9d9d9", stroke: "#666666", strokeWidth: 2 }),
            Plot.line(solver, { z: "2", fill: "#246bce", fillOpacity: 0.4, stroke: "#246bce", strokeWidth: 4 }),
            Plot.line(file, { z: "2", stroke: "#444444", strokeWidth: 2.5, strokeDasharray: "6,5" }),
        ] })""", variables={"solver": _wheels(_axis), "file": _wheels(WHEEL["rot"] @ [0, 0, 1]), "chassis": (
            CHASSIS["pos"][1:, None] + np.outer(CHASSIS["scale"][1:] / 2, [-1, 1])).ravel()}, width=640, height=340)
    mo.vstack([mo.md(r"""
    ## 3. The frame of a joint
    OpenUSD keeps the links of a robot as separate rigid bodies. A joint names two bodies and writes its frame twice.
    Each copy is in the local space of one body ([`lesson05_urdf_to_usd`](../../physical_ai/lesson05_urdf_to_usd/README.md), Ex 1).
    Both copies must give the same frame $R_J$ in the world:
    """), twist, mo.md(r"""
    $R_0$ and $R_1$ are the rotations of the two bodies. $Q_0$ and $Q_1$ are the two copies: `localRot0` and `localRot1`.
    When the copies disagree, the solver moves a body until they agree. The lesson builds the SimpleRobot of the Isaac Sim course.
    Body 0 is the chassis, and body 1 is a wheel. Each wheel prim has a turn of 90° about X. The joint frame keeps the axes
    of the chassis, so $Q_0$ is the identity. Predict the angle that keeps each wheel on its edge. Then drag it.
    """), _plot, mo.md(rf"""
    The view is from the front of the robot. Gray: the chassis. Dashed: the front wheels and their axes as the file places them.
    Blue: the wheels where the solver puts them. The two copies differ by **{_gap:.0f}°**.
    """), mo.accordion({"The answer": mo.md(rf"""
    {cn["rot1"]}°: the inverse of the turn of the wheel. Then $R_1 Q_1 = R_x(90°)\,R_x(-90°)$ is the identity, as $R_0 Q_0$.
    At 0° the copies differ by {cn["gap_before"]}°. The file loads without an error, and Newton lays the wheel flat.
    At 90° the wheel stands on its edge too. But its axis points the other way, and the copies differ by 180°.
    """)})])
    return


@app.cell(hide_code=True)
def _(ObservablePlot, cn, gain, mo):
    _k, _e = gain.value, np.arange(5.0, 31.0)
    _read = drive_si(_k)
    _plot = ObservablePlot("""Plot.plot({
        width, height, marginTop: 36, marginLeft: 70, marginBottom: 48, style: { fontSize: "15px" }, x: { label: "angle error [deg]" },
        y: { type: "log", domain: [1, 2000], ticks: [1, 10, 100, 1000], tickFormat: "d", grid: true, label: "torque [N m]" },
        marks: [
            Plot.line(read, { stroke: "#a23b78", strokeWidth: 4 }),
            Plot.line(config, { stroke: "#444444", strokeWidth: 2.5, strokeDasharray: "6,5" }),
        ] })""", variables={"read": np.c_[_e, _read * np.radians(_e)], "config": np.c_[_e, cn["elbow_si"] * np.radians(_e)]}, width=640, height=340)
    mo.vstack([mo.md(rf"""
    ## 4. The unit of a drive gain
    A drive pulls a joint to a target angle. Its stiffness is a torque for each unit of the angle error. USD counts the angle in degrees.
    Newton and Isaac Lab count it in radians ([`lesson06_joint_drives`](../../physical_ai/lesson06_joint_drives/README.md), Ex 1):

    $$k_{{\mathrm{{rad}}}} = k_{{\mathrm{{USD}}}} \cdot \frac{{180}}{{\pi}}$$

    A config of Isaac Lab gives a joint a stiffness of {cn["elbow_si"]:g}. You type {cn["elbow_si"]:g} into the USD drive of the same joint.
    Predict: is the joint stiffer or softer than the config, and by which factor? Then move the slider until the two lines meet.
    """), gain, _plot, mo.md(rf"""
    Dashed: the spring of the config, {cn["elbow_si"]:g} N m for each radian. Pink: the spring that the simulator reads from the file.
    The file value {_k:g} is **{_read:.1f}** N m for each radian. That is **{_read / cn["elbow_si"]:.1f}** times the config.
    """), mo.accordion({"The answer": mo.md(rf"""
    Stiffer, by the factor {np.degrees(1):.1f}: one radian is {np.degrees(1):.1f} degrees.
    The lines meet at ${cn["elbow_si"]:g} \cdot \pi / 180$ = {np.radians(cn["elbow_si"]):.3f}.
    The course table of an elbow writes {cn["elbow_usd"]}, and Newton reads {cn["elbow_si"]} from it.
    """)})])
    return


if __name__ == "__main__":
    app.run()
