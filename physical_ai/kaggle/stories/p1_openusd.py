"""Story of the Kaggle notebook p1_openusd: lessons 01, 02 and 03 (ours, Apache-2.0)."""

from physical_ai.kaggle.stories import helper, md, sim

TITLE = "Units, layers and quaternions: three quiet ways a USD scene goes wrong"

INTRO = """
A robot simulation starts long before the first physics step. Somebody writes a scene file with a table, a bowl, a
camera and a robot arm, and every one of those objects is just a handful of numbers in a USD file. The numbers only
mean something because of conventions that live somewhere else: which unit a number is in, which file wins when two
files disagree, and which slot of a quaternion holds the scalar. Get one of these conventions wrong and nothing
crashes. The scene loads, the simulator runs, and the bowl is a hundredth of its size or the gripper lies on its
side.

This notebook follows three of those conventions with real files and live code. First the units: we open a scene file
of NVIDIA's open RoboLab benchmark, find a bowl that measures under two millimetres, and fix it without touching the
file. Then composition: we watch the strongest layer win an edit, and see how payloads and instances keep a large
scene cheap. Finally rotations: we hand the same four numbers to two grippers, once in each quaternion order, and
watch them end up in very different poses.

Everything runs on a CPU. The 3D pictures come from the ray-traced camera of the Newton simulator, and every check
compares our code with OpenUSD, MuJoCo or SciPy.
"""

CELLS = [
    md("""
## 1. A number in a USD file has no unit

A USD file stores bare numbers. A cube of size 120 can be 120 metres, 1.2 metres or 12 centimetres, and the file
itself does not say which. Two values of the stage metadata turn the numbers into a scene: `metersPerUnit` gives the
metres in one unit, and `upAxis` names the axis that points up. When a file writes neither, OpenUSD falls back to
centimetres and Y up, while many tools quietly assume metres and Z up.

Let us look at a real file. `marble3.usda` is a kitchen scene of RoboLab, a benchmark of manipulation tasks. The next
cell prints the stage metadata at the top of the file and the block that places a bowl in the kitchen.
"""),
    sim("newton", """
import hashlib

import numpy as np
from pxr import Usd, UsdGeom

from physical_ai import course

units = course.load("01")                     # lesson 01: our solution
units_help = course.sibling("01", "helpers")
scene_name, bowl_path, bowl_asset = units_help.ROBOLAB_BOWL
scene_file = units_help.ROBOLAB_SCENES / scene_name
have_robolab = scene_file.is_file()

if have_robolab:
    lines = scene_file.read_text().splitlines()
    head = [line for line in lines[:60] if line.strip().startswith(("defaultPrim", "upAxis", "metersPerUnit"))]
    start = next(i for i, line in enumerate(lines) if line.strip() == 'def "bowl" (')
    print(f"{scene_name}, stage metadata:")
    print("\\n".join(head))
    print("\\nthe bowl:")
    print("\\n".join(lines[start:start + 11]))
else:
    print("The RoboLab files are not here (the quick mode skips them): run the notebook in the full mode.")
"""),
    md("""
Two things stand out. The file names its up axis but writes no `metersPerUnit`, so OpenUSD will read every number as
centimetres. And the bowl carries two scale operations, 0.01 and a `unitsResolve` scale of 100, which some tool wrote
to convert the bowl file from metres into what it thought were the units of the kitchen. The translation of minus 4.5
along Y looks like metres: a kitchen is a few metres across, not a few centimetres.

The method of lesson 01 fits in two functions. `read_metrics` reads `metersPerUnit` and `upAxis` together with a flag
that says whether the file authored them, and `metric_size` turns the world-space bounding box of a prim into metres:

$$\\text{size in metres} = \\text{size in stage units} \\times \\texttt{metersPerUnit}$$

To see why the flag matters, here is one cube of size 120, written once and read under four stage settings.
"""),
    sim("newton", """
for label, mpu in (("metersPerUnit 1", 1.0), ("metersPerUnit 0.01", 0.01), ("metersPerUnit 0.001", 0.001),
                   ("not written", None)):
    stage = units_help.new_stage(mpu, "Z")
    cube = UsdGeom.Cube.Define(stage, "/World/Cube")
    cube.GetSizeAttr().Set(120.0)
    metrics = units.read_metrics(stage)
    edge = units.metric_size(cube.GetPrim())[0]
    print(f"{label:20s} authored: {metrics['mpu_authored']!s:5s}  edge of the cube: {edge:g} m")
"""),
    md("""
The last line is the trap: a file without `metersPerUnit` is not an error, it is a file in centimetres. Now the same
two functions on the bowl. We also open the bowl file on its own, where it authors metres, to know the size it
should have, and ask the `diagnose` function of the lesson for the cause of the difference. The kitchen also
references files that this notebook does not download (its other objects and a layer that only exists inside NVIDIA
Omniverse); OpenUSD skips them with a warning that goes to a log file, and they do not touch the bowl.
"""),
    sim("newton", """
if have_robolab:
    kitchen = Usd.Stage.Open(str(scene_file))
    alone = Usd.Stage.Open(str(units_help.ROBOLAB / "assets" / bowl_asset))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    expected = np.array(cache.ComputeWorldBound(alone.GetDefaultPrim()).ComputeAlignedRange().GetSize())
    expected *= units.read_metrics(alone)["meters_per_unit"]
    size = units.metric_size(kitchen.GetPrimAtPath(bowl_path))
    print("kitchen metrics:   ", units.read_metrics(kitchen))
    print("bowl file metrics: ", units.read_metrics(alone))
    print(f"bowl in the kitchen: {1000 * size[0]:.2f} x {1000 * size[1]:.2f} x {1000 * size[2]:.2f} mm")
    print(f"bowl on its own:     {1000 * expected[0]:.1f} x {1000 * expected[1]:.1f} x {1000 * expected[2]:.1f} mm")
    print("cause found by diagnose():", units.diagnose(kitchen, bowl_path, expected))
"""),
    md("""
A soup bowl of 16 by 16 by 5.5 centimetres has become a speck of 1.6 millimetres, and `diagnose` names the cause:
`stage_units_unauthored`, the numbers were meant as metres but the stage never said so. Any tool that honours the
stage metadata, such as a physics importer that converts to SI units, would build a bowl a hundred times too
small.

The fix is one line of metadata, but we do not own the RoboLab file and should not edit it. Stage metadata may also
live in the session layer, a layer in memory that sits above the file (section 2 explains why the strongest layer
wins). The next cell writes `metersPerUnit = 1` there, measures the bowl again, and checks that the file on disk still
has the same bytes. Then it builds both versions of the bowl in Newton next to a 5 cm reference cube and renders them
with the same camera.
"""),
    helper("newton", """
import newton
import warp as wp
from physical_ai.kaggle import render


def bowl_mesh():
    \"\"\"The triangles of the RoboLab bowl in metres, centred on the origin and resting on z = 0.\"\"\"
    mesh = UsdGeom.Mesh(alone.GetPrimAtPath(str(alone.GetDefaultPrim().GetPath()) + "/obj_000013_Mesh"))
    to_world = np.array(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    points = np.array(mesh.GetPointsAttr().Get(), dtype=float)
    points = points @ to_world[:3, :3].T + to_world[:3, 3]
    points -= [points[:, 0].mean(), points[:, 1].mean(), points[:, 2].min()]
    return points, np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)


def bowl_scene(scale):
    \"\"\"A Newton model: a floor, the bowl scaled by `scale`, and a 5 cm cube as a ruler.\"\"\"
    points, triangles = bowl_mesh()
    builder = newton.ModelBuilder()
    builder.add_ground_plane(color=(0.85, 0.85, 0.82))
    builder.add_shape_mesh(-1, mesh=newton.Mesh(points * scale, triangles, compute_inertia=False),
                           color=(0.85, 0.25, 0.2))
    builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0.13, 0.0, 0.025), wp.quat_identity()),
                          hx=0.025, hy=0.025, hz=0.025, color=(0.2, 0.4, 0.8))
    return builder.finalize(device="cpu")


def ring(frame, point, eye, target, fov_deg=45.0, radius=11):
    \"\"\"Draw a circle around the pixel where a 3D point lands in the frame of render.NewtonCamera.\"\"\"
    from PIL import Image, ImageDraw
    rot = render.look_at(eye, target)
    x, y, z = rot.T @ (np.asarray(point, float) - np.asarray(eye, float))
    h, w = frame.shape[:2]
    half = np.tan(np.radians(fov_deg) / 2)
    u = (x / -z / half + 1) / 2 * w
    v = (1 - y / -z / (half * h / w)) / 2 * h
    image = Image.fromarray(frame)
    ImageDraw.Draw(image).ellipse((u - radius, v - radius, u + radius, v + radius), outline=(230, 40, 40), width=2)
    return np.asarray(image)
"""),
    sim("newton", """
if have_robolab:
    before = hashlib.sha256(scene_file.read_bytes()).hexdigest()
    kitchen.SetEditTarget(Usd.EditTarget(kitchen.GetSessionLayer()))
    UsdGeom.SetStageMetersPerUnit(kitchen, 1.0)                 # the fix, in a layer above the file
    fixed = units.metric_size(kitchen.GetPrimAtPath(bowl_path))
    print(f"bowl after the fix:  {100 * fixed[0]:.1f} x {100 * fixed[1]:.1f} x {100 * fixed[2]:.1f} cm")
    print("diagnose() now says:", units.diagnose(kitchen, bowl_path, expected))
    print("the file on disk has the same bytes:", hashlib.sha256(scene_file.read_bytes()).hexdigest() == before)

    eye, target = (0.28, -0.32, 0.22), (0.05, 0.0, 0.03)
    frames = []
    for scale, text in ((size[0] / expected[0], "as the scene file reads"), (fixed[0] / expected[0], "after the fix")):
        model = bowl_scene(scale)
        frame = render.NewtonCamera(model, 360, 260, checker_shapes=[0]).render(model.state(), eye, target)
        if scale < 0.5:
            frame = ring(frame, (0.0, 0.0, 0.0), eye, target)
        width = scale * expected[0]
        label = f"{1000 * width:.1f} mm" if width < 0.01 else f"{100 * width:.0f} cm"
        frames.append(render.caption(frame, f"{text}: bowl {label} wide"))
    show(render.side_by_side(*frames))
"""),
    md("""
On the left the bowl is the red speck inside the circle, next to a cube of 5 centimetres; on the right, after one
line of metadata in a layer we own, it is a soup bowl again. The RoboLab file did not change.

How common is a file without units? The lesson reads the metadata of all 70 scene files of RoboLab (the `.usda`
files that the setup downloaded). Seventy files are a small sample, so we report the share that authors
`metersPerUnit` with a 95 % Wilson interval: the range of shares that stays plausible after seeing these counts.
"""),
    sim("newton", """
import json
import math


def wilson(successes, n, z=1.96):
    \"\"\"The Wilson score interval of a binomial share.\"\"\"
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


if have_robolab:
    scan = units_help.robolab_scan()
    low, high = wilson(scan["mpu_authored"], scan["files"])
    print(f"{scan['files']} scene files: metersPerUnit authored in {scan['mpu_authored']}, upAxis in "
          f"{scan['up_authored']}")
    print(f"share with authored units: {scan['mpu_authored'] / scan['files']:.3f}, 95 % Wilson interval "
          f"{low:.3f} to {high:.3f}")
    print("files without metersPerUnit:", scan["mpu_unauthored"])
    committed = json.load(open("../reference/lesson01_usd_stage/results.json"))["open_scenes"]["robolab"]
    print(f"the repository's run found {committed['mpu_authored']} of {committed['files']} as well")
"""),
    md("""
Both files without units are marble kitchens, the same family as our bowl. The interval says that between roughly
one in ten and one in a hundred scene files of this kind may reach you without units, so a robot pipeline that
imports scenes should read `metersPerUnit` every time instead of trusting it. The count matches the run that the
repository committed for this lesson.

## 2. The strongest opinion wins

A digital twin is rarely one file. A factory stage pulls in machines from a vendor, materials from a library and edits
from several people, each in their own layer. When two layers hold a value for the same attribute, OpenUSD keeps the
value of the strongest layer: the session layer first, then the root layer, then its sublayers in the order they are
listed. So an edit belongs in a layer above the source, never below it.

Lesson 02 tries this with a machine file that binds its own dark material, and an override that should paint the
housing in polished steel. The first workflow adds an override sublayer to the machine file, the way a tutorial might
suggest; the second opens the machine file through a new layer that the application owns. The cell runs both and
asks our `winner` function which layer supplies the color.
"""),
    sim("newton", """
import pathlib
import tempfile

layers = course.load("02")                    # lesson 02: our solution
layers_help = course.sibling("02", "helpers")
work = pathlib.Path(tempfile.mkdtemp())
(work / "page").mkdir()
(work / "app").mkdir()
workflows = {"override sublayer below the machine": layers_help.course_workflow(work / "page", layers),
             "app-owned layer above the machine": layers_help.app_layer_workflow(work / "app", layers)}
for name, result in workflows.items():
    print(f"{name}:")
    print(f"    layers, strongest first: {result['layers']}")
    print(f"    color comes from {result['color_winner']}, override visible: {result['color_is_override']}, "
          f"machine file changed: {result['machine_changed']}")
layers_help.plot_layer_stack(workflows["override sublayer below the machine"],
                             workflows["app-owned layer above the machine"], work / "layer_stack.png")
show(work / "layer_stack.png")
"""),
    md("""
The sublayer workflow fails twice. Its override sits below the machine file, so the machine's own color still wins,
and to add the sublayer it had to rewrite the machine file, the one file we promised not to touch. The app-owned layer
sits on top, wins the color, and leaves the machine file byte for byte as it was. Here are the two housings as each
composed stage colors them.
"""),
    sim("newton", """
housing = newton.ModelBuilder()
housing.add_ground_plane(color=(0.85, 0.85, 0.82))
for y, result in zip((-0.45, 0.45), workflows.values()):
    color = tuple(layers_help.OVERRIDE_COLOR) if result["color_is_override"] else (0.2, 0.2, 0.2)
    housing.add_shape_box(-1, xform=wp.transform(wp.vec3(0.0, y, 0.25), wp.quat_identity()), hx=0.25, hy=0.25,
                          hz=0.25, color=color)
housing_model = housing.finalize(device="cpu")
frame = render.NewtonCamera(housing_model, 480, 240, fov_deg=40, checker_shapes=[0]).render(
    housing_model.state(), eye=(3.3, 0.0, 1.5), target=(0.0, 0.0, 0.2))
left, right = render.caption(frame[:, :240], "sublayer below"), render.caption(frame[:, 240:], "app layer above")
show(render.side_by_side(left, right))
"""),
    md("""
Our `winner` function walks the layer stack itself. To trust it, the lesson builds random trees of six sublayers,
writes the attribute into a random subset of them, and compares our answer with OpenUSD's own property stack. The
same strongest-first rule also explains why the session layer fix of section 1 worked.

Composition has a second job: keeping a large scene cheap. A payload is a reference that you can leave unloaded, and
an instanceable reference shares one prototype between all its copies. The next cell builds a line of five stations
as payloads, then places copies of a 51-prim prop on a stage, instanced and plain, and counts the prims that a
viewer or a simulator would have to visit. Each count is checked against `UsdUtils.ComputeUsdStageStats` of OpenUSD.
"""),
    sim("newton", """
import time

from pxr import UsdUtils

line = layers_help.build_line(work, layers, 5, payload=True)
for load, label in ((Usd.Stage.LoadAll, "everything loaded"), (Usd.Stage.LoadNone, "nothing loaded")):
    line_stage = Usd.Stage.Open(str(line), load)
    print(f"line of 5 stations, {label}: {len(list(line_stage.Traverse()))} prims")
unloaded = Usd.Stage.Open(str(line), Usd.Stage.LoadNone)
print("station ids found while nothing is loaded:", sorted(layers.inventory(unloaded, layers_help.STATION_ATTR).values()))

prop = layers_help.write_prop(work / "prop.usda")
rows = []
for n in (1, 2, 5, 10, 25, 50, 100, 250, 500, 1000):
    row = {"copies": n}
    for instanced, key in ((True, "instanced"), (False, "plain")):
        stage = units_help.new_stage(1.0, "Z")
        layers.make_copies(stage, prop, n, instanced)
        start = time.perf_counter()
        ours = layers.prim_budget(stage)
        row[f"{key}_seconds"] = time.perf_counter() - start
        stats = UsdUtils.ComputeUsdStageStats(stage)
        row[key] = ours["total"]
        row[f"{key}_agrees"] = ours["total"] == stats["totalPrimCount"]
    rows.append(row)
print("our prim counts agree with UsdUtils at every size:", all(r["instanced_agrees"] and r["plain_agrees"] for r in rows))
for r in (row for row in rows if row["copies"] in (25, 250, 1000)):
    print(f"{r['copies']:5d} copies: {r['plain']:6d} prims plain, {r['instanced']:5d} instanced "
          f"(counted in {1000 * r['plain_seconds']:.1f} ms and {1000 * r['instanced_seconds']:.1f} ms)")
layers_help.plot_instancing(rows, work / "instancing.png")
show(work / "instancing.png", width=620)
committed = json.load(open("../reference/lesson02_usd_assets/results.json"))["instancing"]["at_25"]
print(f"repository run at 25 copies: {committed['plain']} plain, {committed['instanced']} instanced")
"""),
    md("""
With nothing loaded, the line of stations costs two prims, yet our `inventory` function still finds all five station
ids, because the tags live outside the payloads. Plain copies grow by 51 prims each; instanced copies grow by one,
and the single prototype is paid once. At 1000 copies that is the difference between about fifty thousand prims and
about a thousand. The counts at 25 copies are the same as in the repository's run. The timings in milliseconds depend
on this machine and are only there to show the trend.

## 3. Four numbers of a rotation mean nothing without their order

A quaternion is four numbers, and two orders are common: `w, x, y, z` with the scalar first (OpenUSD's `Gf` and
MuJoCo) and `x, y, z, w` with the scalar last (Isaac Lab 3.0, SciPy by default, the ROS message). An Isaac Lab
configuration of the SO-101 arm writes the tuple `(0, 0, 0.7071068, 0.7071068)`, and only a comment says that the
order is `x, y, z, w`. What happens if a program reads it the other way? The next cell asks our `angle_axis`
function.
"""),
    sim("newton", """
frames_lesson = course.load("03")              # lesson 03: our solution
frames_help = course.sibling("03", "helpers")
numbers = frames_help.YAW_TUPLE
readings = {}
for order in ("xyzw", "wxyz"):
    q = frames_lesson.to_wxyz(numbers, order)
    angle, axis = frames_lesson.angle_axis(q)
    readings[order] = q
    print(f"read as {order}: a turn of {angle:.1f} degrees about the axis {np.round(axis, 3)}")
"""),
    md("""
The same four numbers are a quarter turn about the vertical axis in one order and a half turn about a diagonal axis
in the other. Both are valid unit quaternions, so no check of the form will ever complain. Watch two identical
grippers turn from the same start to the two readings. The colored rods are the gripper's own axes: red X, green
Y, blue Z.
"""),
    helper("newton", """
def add_gripper(builder, centre):
    \"\"\"A gripper as one free body: a palm, two fingers that point down, and three axis rods on the palm
    (x red, y green, z blue).\"\"\"
    body = builder.add_body(xform=wp.transform(wp.vec3(*centre), wp.quat_identity()), mass=1.0)
    grey = (0.35, 0.36, 0.40)
    builder.add_shape_box(body, hx=0.06, hy=0.015, hz=0.015, color=grey)
    for x in (-0.05, 0.05):
        builder.add_shape_box(body, xform=wp.transform(wp.vec3(x, 0.0, -0.05), wp.quat_identity()),
                              hx=0.01, hy=0.012, hz=0.04, color=grey)
    for offset, size, color in (((0.06, 0, 0.03), (0.06, 0.006, 0.006), (0.85, 0.15, 0.15)),
                                ((0, 0.06, 0.03), (0.006, 0.06, 0.006), (0.15, 0.7, 0.2)),
                                ((0, 0, 0.09), (0.006, 0.006, 0.06), (0.15, 0.3, 0.9))):
        builder.add_shape_box(body, xform=wp.transform(wp.vec3(*offset), wp.quat_identity()), hx=size[0],
                              hy=size[1], hz=size[2], color=color)
    return body


def partial_turn(q, share):
    \"\"\"The rotation of the unit quaternion q (w, x, y, z), cut to `share` of its angle (a slerp from identity).\"\"\"
    angle, axis = frames_lesson.angle_axis(q)
    half = np.radians(angle) * share / 2
    return np.r_[np.cos(half), np.sin(half) * axis]
"""),
    sim("newton", """
grippers = newton.ModelBuilder()
grippers.add_ground_plane(color=(0.85, 0.85, 0.82))
centres = [(0.0, -0.3, 0.28), (0.0, 0.3, 0.28)]
for centre in centres:
    add_gripper(grippers, centre)
gripper_model = grippers.finalize(device="cpu")
state = gripper_model.state()
camera = render.NewtonCamera(gripper_model, 560, 300, fov_deg=40, checker_shapes=[0])
movie = []
for k in range(36):
    share = min(1.0, k / 24)
    poses = np.zeros((2, 7), dtype=np.float32)
    for i, (centre, order) in enumerate(zip(centres, ("xyzw", "wxyz"))):
        w, x, y, z = partial_turn(readings[order], share)
        poses[i] = [*centre, x, y, z, w]                     # Newton stores a pose as position, then x, y, z, w
    state.body_q.assign(poses)
    frame = camera.render(state, eye=(1.2, 0.0, 0.66), target=(0.0, 0.0, 0.27))
    movie.append(render.side_by_side(render.caption(frame[:, :280], "read as x, y, z, w"),
                                     render.caption(frame[:, 280:], "read as w, x, y, z")))
show_gif(movie, fps=12)
"""),
    md("""
On the left the gripper makes the intended quarter turn about the vertical axis: it still points down, ready for a
grasp from above. On the right the same numbers lay it on its side: the fingers point sideways and its green Y axis
points up. In a pick-and-place task that is the difference between a grasp and a collision with the table.

The lesson's quaternion code is short. The Hamilton product of $a = (a_w, \\mathbf{a})$ and $b = (b_w, \\mathbf{b})$
is

$$a\\,b = \\big(a_w b_w - \\mathbf{a}\\cdot\\mathbf{b},\\; a_w \\mathbf{b} + b_w \\mathbf{a} + \\mathbf{a}\\times\\mathbf{b}\\big),$$

and a vector turns as $v' = v + w\\,t + \\mathbf{u} \\times t$ with $t = 2\\,\\mathbf{u} \\times v$. To trust our
implementation, the next cell multiplies 1000 random pairs of quaternions and turns 1000 random vectors, and compares
every result with MuJoCo, OpenUSD and SciPy, each told the order it expects. The random generator has the same seed
as the lesson's own run, so the largest differences should repeat exactly.
"""),
    sim("newton", """
import mujoco
from pxr import Gf
from scipy.spatial.transform import Rotation

rng = np.random.default_rng(course.seed("lesson03 run"))
a, b = frames_help.random_quats(rng, 1000), frames_help.random_quats(rng, 1000)
v = rng.normal(size=(1000, 3))
ours, turned = frames_lesson.quat_mul(a, b), frames_lesson.quat_rotate(a, v)
gap = {"MuJoCo": 0.0, "OpenUSD Gf": 0.0, "SciPy": 0.0}
for i in range(1000):
    mj = np.zeros(4)
    mujoco.mju_mulQuat(mj, a[i], b[i])
    gf = Gf.Quatd(a[i, 0], Gf.Vec3d(*a[i, 1:])) * Gf.Quatd(b[i, 0], Gf.Vec3d(*b[i, 1:]))
    sp = (Rotation.from_quat(a[i], scalar_first=True) * Rotation.from_quat(b[i], scalar_first=True)).as_quat(
        scalar_first=True)
    sv = Rotation.from_quat(a[i], scalar_first=True).apply(v[i])
    gap["MuJoCo"] = max(gap["MuJoCo"], np.max(np.abs(ours[i] - mj)))
    gap["OpenUSD Gf"] = max(gap["OpenUSD Gf"], np.max(np.abs(ours[i] - [gf.GetReal(), *gf.GetImaginary()])))
    gap["SciPy"] = max(gap["SciPy"], min(np.max(np.abs(ours[i] - sp)), np.max(np.abs(ours[i] + sp))),
                       np.max(np.abs(turned[i] - sv)))
committed = json.load(open("../reference/lesson03_frames/results.json"))["quaternions"]["library_agreement"]
for name, key in (("MuJoCo", "mujoco"), ("OpenUSD Gf", "openusd_gf"), ("SciPy", "scipy")):
    print(f"largest difference to {name:10s} over 1000 cases: {gap[name]:.2e}   (repository run: "
          f"{committed['max_abs_diff'][key]:.2e})")
"""),
    md("""
The largest difference to any of the three libraries is at the level of double-precision rounding, about 1e-15 at
most, so the four implementations agree, and the values match the repository's run exactly. Note how SciPy is
told `scalar_first=True`: without that flag it would read our arrays in the other order, exactly the mistake of the
grippers above.

The order of the four numbers is the first convention. The second is the side on which a move multiplies. A turn $D$
applied in the tool's own frame is $T\\,D$; the same turn applied in the world frame is $D\\,T$. The lesson's
`compose_local` and `compose_world` are exactly these two products. The next cell turns a tool by 12 degrees about X,
thirty times, once each way, and draws the path of the tool centre point.
"""),
    sim("newton", """
start = frames_lesson.pose(frames_lesson.to_wxyz(Rotation.from_euler("xyz", [0, 25, 0], degrees=True).as_quat(),
                                                 "xyzw"), [0.2, 0.55, 0.35])
info = frames_help.gif_local_world(frames_lesson, work / "local_world.gif", start, n_frames=30, step_deg=12.0)
print(f"largest step of the tool centre point: {info['tcp_step_local_m']:.3f} m in the tool frame, "
      f"{info['tcp_step_world_m']:.3f} m on average in the world frame")
show(work / "local_world.gif")
"""),
    md("""
Turned in its own frame, the tool spins in place: its centre point does not move at all. Turned in the world frame,
the same rotation swings the whole tool around the world X axis, and its centre point travels on a circle. Both are
correct; they answer different questions, and a program that mixes them moves the robot somewhere else.

Small turns do not make the difference disappear. A sim-to-real course for the SO-101 arm jitters the pose of an
external camera by up to 0.05 radians about each axis to make a policy robust. Does it matter whether that jitter
multiplies on the left or on the right? The cell draws 1000 random jitters for a camera tilted by 60 and 90 degrees,
applies each one both ways, and reports the angle between the two results with a 95 % range.
"""),
    sim("newton", """
rng = np.random.default_rng(course.seed("kaggle p1 camera jitter"))
base = frames_lesson.to_wxyz(Rotation.from_euler("xyz", [60, 0, 90], degrees=True).as_quat(), "xyzw")
jitter_deg, gap_deg = [], []
for _ in range(1000):
    delta = frames_lesson.to_wxyz(Rotation.from_euler("xyz", rng.uniform(-0.05, 0.05, 3)).as_quat(), "xyzw")
    local, world = frames_lesson.quat_mul(base, delta), frames_lesson.quat_mul(delta, base)
    gap_deg.append(frames_lesson.angle_axis(frames_lesson.quat_mul(local * [1, -1, -1, -1], world))[0])
    jitter_deg.append(frames_lesson.angle_axis(delta)[0])
gap_deg = np.array(gap_deg)
low, high = np.percentile(gap_deg, [2.5, 97.5])
jitter_deg = np.array(jitter_deg)
print(f"size of the jitter itself: mean {jitter_deg.mean():.2f}, at most {jitter_deg.max():.2f} degrees")
print(f"draws where the two ways differ by more than the jitter itself: {np.mean(gap_deg > jitter_deg):.0%}")
print(f"angle between local and world application: mean {gap_deg.mean():.2f} degrees, "
      f"95 % of the draws between {low:.2f} and {high:.2f}, largest {gap_deg.max():.2f}")
committed = json.load(open("../reference/lesson03_frames/results.json"))["frames"]["camera_delta"]
print(f"repository run (another 1000 draws): mean {committed['mean_gap_local_world_deg']:.2f}, "
      f"largest {committed['max_gap_local_world_deg']:.2f} degrees")

from physical_ai.common import plots

fig, ax = plots.figure(6.4, 3.0)
ax.hist(gap_deg, bins=40, color="#3078db")
ax.axvline(low, color="0.3", ls=":")
ax.axvline(high, color="0.3", ls=":", label="95 % of the draws")
ax.set_xlabel("angle between jitter applied locally and in the world [degrees]")
ax.set_ylabel("draws")
ax.legend(fontsize=8)
fig
"""),
    md("""
The two ways of applying the same jitter disagree by a few degrees on average, and in most draws by more than the
jitter itself, because the camera's own axes point elsewhere than the world's: a roll in one frame is partly a pitch and a yaw in the
other. So a randomization written on the wrong side shakes the camera about different axes than the recipe intends.
Our mean sits close to the repository's, which used another set of 1000 random offsets.

## What we saw

A missing `metersPerUnit` turned a real bowl into a speck, and a session layer fixed it without touching the file.
Layers compose strongest first, so overrides belong above the source, while payloads and instances keep a big stage
cheap. And four quaternion numbers, or one multiplication on the wrong side, can put a gripper somewhere else
entirely. To explore further, change the order string in the gripper cell, the jitter range of 0.05 in the last
cell, or the stage settings of the cube, and run the cells again.

The appendix below runs each lesson the way the repository runs it, with its tests, and compares every number with
the committed results.
"""),
]
