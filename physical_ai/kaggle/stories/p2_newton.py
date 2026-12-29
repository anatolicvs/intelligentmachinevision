"""Story of the Kaggle notebook p2_newton: lessons 04, 05 and 06 of physical_ai/ (ours, Apache-2.0)."""

from physical_ai.kaggle.stories import helper, md, sim

TITLE = "When a simulated robot misbehaves: a drop test, a URDF import and joint drives in Newton"

INTRO = """
A physics scene file is a contract between the person who writes it and the engine that runs it. The trouble is that
a broken contract rarely raises an error. A cube that should fall just hangs in the air. A wheel that should roll lies
flat on its side. A drive that should hold a joint at its target blows up within a few frames. Each of these failures
comes from one missing or misread line in the scene, and each one is easy to find once you know where to look.

This notebook walks through three such stories with [Newton](https://github.com/newton-physics/newton), the open
physics engine built on NVIDIA Warp, running on the CPU of this machine. For each one we first watch the failure
happen, then name its cause from the file alone, and then check the fix against a closed-form formula or a second
engine, MuJoCo:

1. A drop test: which parts of a USD stage make a cube fall, land and rest, and when exactly it touches the ground.
2. URDF to USD: why a joint is one frame written twice, and how to prove that a converted robot is the same robot.
3. Joint drives: why a position drive is a spring, a velocity drive is a damper, and a stiff drive needs a small time
   step.

Every picture and number below comes from a live run in this notebook. The appendix at the end reruns each lesson the
way the repository does and compares every number with the committed results.
"""

CELLS = [
    md("""
## 1. A cube that should fall

The drop test is the "hello world" of a physics scene: a cube with 0.5 m edges, its centre 1 m above a ground plane.
The lesson builds it in memory with OpenUSD, the scene format that Isaac Sim and Newton read. Let's print the whole
file before we simulate anything.
"""),
    sim("newton", '''
import json
import math

import numpy as np
from physical_ai import course
from physical_ai.common import plots

lesson04 = course.load("04")                  # the solution of lesson 04: diagnose(), impact_step(), ...
drop = course.sibling("04", "helpers")        # the stage builder and the Newton and MuJoCo loops of the lesson
stage = drop.drop_stage()                     # the complete drop test, in metres
print(drop.stage_text(stage))
'''),
    md("""
That is the entire scene. Three applied schemas carry the physics: a `PhysicsScene` prim that switches gravity on,
`PhysicsRigidBodyAPI` that lets the cube move, and `PhysicsCollisionAPI` on both the cube and the ground so that they
can touch. `metersPerUnit = 1` says that each number is in metres. No mass is written anywhere: the engine computes
it from the volume of the collider and a default density of 1000 kg/m³, so the cube weighs 125 kg.

The lesson's `diagnose()` reads only these schemas and never runs a simulation. It walks a fixed list and reports the
first missing part: no rigid body, a kinematic body, no mass, no collider, no ground, no physics scene, or units
that are not metres. Below we break the stage in three different ways, ask `diagnose()` for the cause, and then let
Newton (the XPBD solver at 60 frames per second with 8 substeps) show us the symptom.
"""),
    sim("newton", '''
cases = {
    "complete": {},
    "no collider": dict(collider=False, mass=125.0),     # the cube keeps its mass but loses its collision shape
    "kinematic": dict(kinematic=True),                    # a kinematic body moves only when you move it
    "units missing": dict(mpu=None),                      # metersPerUnit is not written at all
}
runs = {}
print("stage          diagnose()    gravity in Newton   centre reaches 0.25 m   centre after 1 s")
for name, change in cases.items():
    stage = drop.drop_stage(**change)
    cause = lesson04.diagnose(lesson04.stage_report(stage))
    run = runs[name] = dict(drop.newton_drop(stage, seconds=1.0), cause=cause)
    landed = np.flatnonzero(run["z"] <= drop.SIZE / 2 + 1e-3)
    when = f"after {run['t'][landed[0]]:.3f} s" if len(landed) else "never"
    print(f"{name:14s} {cause:12s} {run['gravity'][2]:9.2f} m/s^2   {when:>21s}   {run['z'][-1]:+13.3f} m")
'''),
    helper("newton", '''
# Drawing code: a render-only Newton model (a ground plane and one 0.5 m cube) that we pose from the height traces of
# the runs above, and a ray-traced CPU camera (physical_ai/kaggle/render.py). It changes no physics.
import warnings

import newton
import warp as wp
from physical_ai.kaggle import render

SAND, BLUE, ORANGE, GREY = (0.86, 0.85, 0.80), (0.19, 0.47, 0.86), (0.88, 0.45, 0.16), (0.55, 0.56, 0.58)


def cube_world():
    builder = newton.ModelBuilder()
    ground = builder.add_ground_plane(color=SAND)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
    cube = builder.add_shape_box(body, hx=0.25, hy=0.25, hz=0.25, color=BLUE)
    model = builder.finalize(device="cpu")
    return model, model.state(), ground, cube


def drop_movie(runs, seconds=1.0, fps=30, size=(320, 240)):
    """One 2 x 2 grid of camera frames for each 1/fps s of the runs; the cube is blue when diagnose() says ok."""
    model, state, ground, cube = cube_world()
    camera = render.NewtonCamera(model, *size, checker_shapes=[ground])
    colors = model.shape_color.numpy()
    pose = model.body_q.numpy().copy()
    frames = []
    for t in np.arange(0.0, seconds + 1e-9, 1.0 / fps):
        tiles = []
        for name, run in runs.items():
            k = int(round(t / run["dt"])) - 1
            pose[0, 2] = run["z"][min(k, len(run["z"]) - 1)] if k >= 0 else run["z_start"]
            state.body_q.assign(pose)
            colors[cube] = BLUE if run["cause"] == "ok" else ORANGE
            model.shape_color.assign(colors)
            image = camera.render(state, eye=(2.5, -2.5, 1.55), target=(0.0, 0.0, 0.45))
            tiles.append(render.caption(image, f"{name}: diagnose() = {run['cause']}, t = {t:.2f} s", size=12))
        gap = np.full((4, 2 * size[0] + 4, 3), 255, np.uint8)
        frames.append(np.concatenate([render.side_by_side(*tiles[:2]), gap, render.side_by_side(*tiles[2:])]))
    return frames + frames[-1:] * 10                       # hold the last frame for a moment


def newton_scene(source, *, urdf=False, floating=None):
    """Newton's importer on a USD stage or file (or a URDF file) plus a ground plane for the pictures, posed by FK."""
    builder = newton.ModelBuilder()
    ground = builder.add_ground_plane(color=SAND)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if urdf:
            builder.add_urdf(str(source), floating=floating)
        else:
            builder.add_usd(source)
    model = builder.finalize(device="cpu")
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    return model, state, ground


def paint(model, color_of):
    """Color each shape by the short name of its body: color_of(name) returns an RGB triple or None."""
    names = [label.split("/")[-1] for label in model.body_label]
    colors = model.shape_color.numpy()
    for shape, body in enumerate(model.shape_body.numpy()):
        if body >= 0 and color_of(names[body]) is not None:
            colors[shape] = color_of(names[body])
    model.shape_color.assign(colors)


def set_joints(model, state, q_by_name):
    """Forward kinematics with joint values given by the short joint name (1-DoF joints only)."""
    q = model.joint_q.numpy().copy()
    start = model.joint_q_start.numpy()
    for j, label in enumerate(model.joint_label):
        name = label.split("/")[-1]
        if name in q_by_name and start[j + 1] - start[j] == 1:
            q[start[j]] = q_by_name[name]
    newton.eval_fk(model, wp.array(q, dtype=float, device="cpu"), model.joint_qd, state)


print("drawing helpers ready")
'''),
    md("""
Now the same four runs as a movie, played at half speed. The cube is blue when `diagnose()` finds nothing wrong and
orange when it names a cause.
"""),
    sim("newton", '''
show_gif(drop_movie(runs), fps=15)
'''),
    md("""
Four stages that differ by one line each, and four completely different behaviours:

- The **complete** stage falls, lands and comes to rest with its centre at 0.25 m, half its edge, exactly where a
  cube resting on the floor belongs.
- With **no collider**, the cube still has a mass, so gravity pulls it, but nothing can stop it: it falls straight
  through the ground and keeps going. The table above shows it well below the floor after one second.
- The **kinematic** cube hangs in the air. A kinematic body is moved by your script, never by forces.
- With **units missing**, the stage forgets to say "metres". USD then falls back to centimetres, so the default earth
  gravity of the physics scene becomes 981 units/s². Newton reads every stage as metres and applies 981 m/s², as the
  table shows: the cube hits the ground after about 0.04 s instead of 0.39 s, a hundred times too hard. Nothing warns
  you; only the motion is wrong.

### The moment of impact

A simulator does not follow the exact parabola $z(t) = z_0 - g t^2 / 2$. Newton's integrator is semi-implicit Euler:
each step first updates the velocity, then the position. Starting from rest, after $k$ steps of length $\\Delta t$
the height is

$$z_k = z_0 - g\\,\\Delta t^2\\,\\frac{k (k+1)}{2},$$

slightly below the parabola, by $g\\,\\Delta t\\,t / 2$. The cube touches the floor when its centre reaches half the edge,
so the first contact step is the smallest $k$ with $k(k+1) \\ge 2 (z_0 - h) / (g\\,\\Delta t^2)$, where $h$ = 0.25 m.
That is `impact_step()` of the lesson. We run the complete stage again with a contact sensor on the cube, drop the same
cube in MuJoCo as a second opinion, and compare.
"""),
    sim("newton", '''
run = drop.newton_drop(drop.drop_stage(), seconds=1.5, sensor=True)     # with Newton's contact sensor on the cube
mj = drop.mujoco_drop(seconds=1.5)                                      # the same cube and step in MuJoCo
dt, half = run["dt"], drop.SIZE / 2
k_formula = lesson04.impact_step(drop.Z0, half, drop.G, dt)
k_newton = int(np.argmax(run["z"] <= half + 1e-4)) + 1                  # first step with the centre at the floor
rest = slice(-int(0.25 / dt), None)                                     # the last quarter second
mass = run["mass"][0]
print(f"step {dt * 1e3:.4f} ms; the exact parabola reaches the floor at {math.sqrt(2 * (drop.Z0 - half) / drop.G):.4f} s")
print(f"first contact step: impact_step() says {k_formula}, Newton touches at step {k_newton} ({k_newton * dt:.4f} s)")
print(f"rest height: Newton {run['z'][rest].mean():.6f} m, MuJoCo {mj['z'][-1]:.6f} m (half the edge: {half} m); "
      f"MuJoCo's lowest point {mj['z'].min():.4f} m")
print(f"ground force at rest: {run['force'][rest, 2].mean():.2f} N against m g = {mass * drop.G:.2f} N")

fig, (a, b) = plots.figure(10.0, 3.6, ncols=2)
t = run["t"]
a.plot(t, np.maximum(drop.Z0 - drop.G * t ** 2 / 2, half), "k:", lw=1.2, label="exact parabola, then the floor")
a.plot(t, run["z"], color=plots.COLORS["state"], lw=2.0, label="Newton (XPBD)")
a.plot(mj["t"], mj["z"], "--", color=plots.COLORS["data"], lw=1.4, label="MuJoCo")
a.axvline(k_formula * dt, color=plots.COLORS["weight"], lw=1.0, label=f"impact_step() = {k_formula}")
a.set(xlabel="time [s]", ylabel="height of the cube centre [m]", title="The fall")
a.legend(fontsize=8)
b.plot(t, run["force"][:, 2], color=plots.COLORS["data"], lw=1.2, label="contact sensor, vertical force")
b.axhline(mass * drop.G, color=plots.COLORS["model"], ls="--", lw=1.0, label="m g")
b.set_ylim(-0.1 * mass * drop.G, 3.0 * mass * drop.G)
b.set(xlabel="time [s]", ylabel="force of the ground on the cube [N]", title="Impact and rest")
b.legend(fontsize=8)
show(fig)

committed = json.load(open("../reference/lesson04_drop_test/results.json"))["fall"]
print(f"repository: impact_step {committed['impact']['impact_step']}, Newton first contact "
      f"{committed['impact']['newton_first_contact_step']}, rest height {committed['rest']['newton_height_m']:.6f} m")
'''),
    md("""
The formula and the simulator agree on the very step of the impact, and the cube settles about 5 micrometres below
0.25 m: the rigid contact lets it overlap the floor by that much. MuJoCo, whose contacts are slightly soft, lets the
cube sink about 3 cm for a moment (the cell prints its lowest point) and then pushes it back to almost the same rest
height. The force plot tells the rest of the story: zero during the fall, sharp spikes at the impact (the plot clips
them), then a flat line at the weight of the cube, $m g$. The last line reads the same quantities from the
`results.json` that the repository committed for this lesson; this run reproduces them.

One drop height could be a lucky case. The next cell repeats the check for six heights from 0.5 m to 3 m and reports
how often the predicted step matches Newton's, and the range of the rest heights.
"""),
    sim("newton", '''
heights, matches, gaps = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0), 0, []
print(" drop height   impact_step()   Newton first contact   rest height minus 0.25 m")
for z0 in heights:
    trace = drop.newton_drop(drop.drop_stage(z0=z0), seconds=math.sqrt(2 * z0 / drop.G) + 0.3)
    predicted = lesson04.impact_step(z0, half, drop.G, trace["dt"])
    touched = int(np.argmax(trace["z"] <= half + 1e-4)) + 1
    gap = float(trace["z"][-int(0.1 / trace["dt"]):].mean() - half)
    matches += predicted == touched
    gaps.append(gap)
    print(f"{z0:9.2f} m   {predicted:13d}   {touched:20d}   {gap * 1e6:+20.2f} um")
print(f"\\nthe formula names Newton's first contact step in {matches} of {len(heights)} drops; "
      f"rest heights lie between {min(gaps) * 1e6:+.2f} um and {max(gaps) * 1e6:+.2f} um of half the edge")
'''),
    md("""
So the impact step is not a fit to one run: it follows from the integrator, at every height we tried. The narrow
range of the rest heights is the second result worth remembering: whether the cube falls half a metre or three, the
contact leaves it the same few micrometres into the floor, far below anything a camera or a robot would notice.

## 2. URDF to USD: a joint is one frame, written twice

Robots usually arrive as URDF files, the format of ROS. Simulators like Isaac Sim and Newton prefer USD, so robots get
converted. One detail of that conversion trips up almost everyone. A URDF joint has one frame, given in the parent
link. A USD joint stores the same frame twice: once in the frame of each body it connects (`localPos0`, `localRot0`
in body 0 and `localPos1`, `localRot1` in body 1). If the two copies disagree, the engine does not complain. It moves
the bodies until the copies agree.

The SimpleRobot of the Isaac Sim tutorials shows the trap. Its wheels are cylinders turned 90° about the X axis. The
joint frame sits at the wheel centre with no rotation, so seen from the wheel, it is turned by -90°. If `localRot1`
keeps its default (no rotation), the two copies of the frame disagree by 90°. The lesson's `local_frames()` writes the
frame correctly in both bodies, and `frame_gap()` measures how far apart the two copies end up in the world.
"""),
    sim("newton", '''
lesson05 = course.load("05")                  # local_frames(), frame_gap(), usd_joint(), mass_spec(), audit()
urdf = course.sibling("05", "helpers")        # URDF parser, USD writer and Newton tables of lesson 05

chassis = {"pos": np.array([0.0, 0.0, 1.0]), "rot": np.array([1.0, 0, 0, 0]), "scale": np.array(urdf.CHASSIS_SCALE)}
turned = urdf.quat_from_axis_angle((1, 0, 0), math.pi / 2)            # each wheel: 90 degrees about X
wheels = {name: {"pos": np.array([x, y, 1.0]), "rot": turned, "scale": np.array(urdf.WHEEL_SCALE)}
          for name, (x, y) in urdf.WHEELS.items()}
right = {n: lesson05.local_frames(chassis, w, {"pos": w["pos"], "rot": np.array([1.0, 0, 0, 0])})
         for n, w in wheels.items()}
naive = {n: (f[0], f[1], f[2], np.array([1.0, 0, 0, 0])) for n, f in right.items()}   # localRot1 left at identity

pictures = []
for label, frames in (("localRot1 left at identity", naive), ("localRot1 from local_frames()", right)):
    angle, distance = lesson05.frame_gap(chassis, wheels["Front_Left"], frames["Front_Left"])
    model, state, ground = newton_scene(urdf.simple_robot_stage(frames))
    paint(model, lambda name: BLUE if name == "Cube" else GREY)
    print(f"{label:30s} the two copies differ by {angle:5.1f} deg and {distance:.3f} m")
    camera = render.NewtonCamera(model, 320, 240, checker_shapes=[ground])
    pictures.append(render.caption(camera.render(state, eye=(3.4, -4.2, 2.7), target=(0.0, 0.0, 0.9)), label, size=12))
show(render.side_by_side(*pictures))
'''),
    md("""
Same file, one quaternion apart. On the left Newton honoured the joint frames literally and laid every wheel flat,
its axle pointing up: a robot that could never drive. On the right the wheels stand upright with their axles along
the side of the chassis. `frame_gap()` predicted the 90° from the numbers alone, before any engine saw the file.

### A real robot, converted and checked

A toy robot is one thing; let's convert a real description. The TurtleBot3 Lime of the open
`an-robotics/turtlebot3-lime-isaac-sim` repository is a wheeled base with an arm and a two-finger gripper on top. The
lesson parses its URDF, writes a USD articulation with our `usd_joint()` and `mass_spec()`, and then loads both files
into Newton: the URDF through Newton's own URDF importer, our USD through its USD importer. If our conversion is right,
the two models must put every body in the same place for any joint values.
"""),
    sim("newton", '''
import collections
import pathlib
import tempfile

robot = urdf.parse_urdf(urdf.LIME_URDF)
kinds = collections.Counter(joint["type"] for joint in robot["joints"])
print(f"TurtleBot3 Lime: {len(robot['links'])} links, {len(robot['joints'])} joints {dict(kinds)}")

usd_file = pathlib.Path(tempfile.mkdtemp()) / "lime.usdc"
urdf.convert(robot, usd_file, lesson05.usd_joint, lesson05.mass_spec, floating=True)   # our converter
from_urdf = newton_scene(urdf.LIME_URDF, urdf=True, floating=True)                      # Newton's URDF importer
from_usd = newton_scene(str(usd_file))                                                  # Newton's USD importer
table_urdf, table_usd = urdf.model_table(from_urdf[0]), urdf.model_table(from_usd[0])
print(f"bodies {len(table_urdf['bodies'])} and {len(table_usd['bodies'])}, "
      f"degrees of freedom {table_urdf['dof']} and {table_usd['dof']}, "
      f"shapes {from_urdf[0].shape_count - 1} and {from_usd[0].shape_count - 1}")
'''),
    helper("newton", '''
def lime_movie(scenes, table, poses=4, steps=12, seed=7, size=(320, 240)):
    """Move both Lime models through the same random joint values; return the frames and the largest body gap."""
    rng = np.random.default_rng(seed)
    keys = [{name: 0.0 for name in urdf.random_q(table, rng)}] + [urdf.random_q(table, rng) for _ in range(poses)]
    cameras = [render.NewtonCamera(model, *size, checker_shapes=[ground]) for model, _, ground in scenes]
    names = [[label.split("/")[-1] for label in model.body_label] for model, _, _ in scenes]
    frames, worst = [], 0.0
    for a, b in zip(keys[:-1], keys[1:]):
        for s in np.linspace(0.0, 1.0, steps, endpoint=False):
            q = {name: (1 - s) * a[name] + s * b[name] for name in a}
            tiles = []
            for (model, state, _), camera, title in zip(scenes, cameras, ("URDF, Newton's importer", "our USD")):
                set_joints(model, state, q)
                tiles.append(render.caption(camera.render(state, eye=(1.0, -0.8, 0.62), target=(0.0, 0.0, 0.3)),
                                            title, size=12))
            pa, pb = (dict(zip(n, scene[1].body_q.numpy()[:, :3])) for n, scene in zip(names, scenes))
            worst = max(worst, max(float(np.linalg.norm(pa[n] - pb[n])) for n in pa))
            frames.append(render.side_by_side(*tiles))
    return frames, worst
'''),
    md("""
The movie drives every joint of both models through the same random poses, side by side. The left one comes from
Newton's URDF importer, which also loads the visual meshes; the right one is our USD, which holds the collision shapes
that the physics uses. While it renders, the cell measures the distance between each pair of matching bodies.
"""),
    sim("newton", '''
frames, worst = lime_movie([from_urdf, from_usd], table_urdf)
show_gif(frames, fps=12)
committed = json.load(open("../reference/lesson05_urdf_to_usd/results.json"))["conversions"]["lime"]
print(f"largest distance between matching bodies over {len(frames)} poses: {worst:.2e} m "
      f"(repository, 10 random poses: {committed['max_position_gap_m']:.2e} m)")
'''),
    md("""
The two robots move as one. The largest distance between matching bodies is around a micrometre, which is the
rounding of 32-bit floats over a chain of transforms, not a modelling error; the repository's own check over 10
random poses found the same order of magnitude.

### An audit that catches each fault

Watching a movie is not a test. The lesson's `audit()` compares two Newton models of one robot by name: bodies,
degrees of freedom, collision shapes, joint types, joint limits, masses, inertias, body positions and rotations at 20
random poses, and mimic joints. To see that it works, we feed it a small test arm converted correctly, four conversions
with one deliberate fault each, and one harmless variant, and check that every fault trips its own check and nothing
else.
"""),
    sim("newton", '''
arm_file = pathlib.Path(tempfile.mkdtemp()) / "arm.urdf"
arm_file.write_text(urdf.arm_urdf())
arm = urdf.parse_urdf(arm_file)
reference = urdf.model_table(urdf.newton_model(arm_file, urdf=True, floating=False))   # Newton reads the URDF
rng = np.random.default_rng(5)
poses = [urdf.random_q(reference, rng) for _ in range(20)]
expected = [urdf.newton_fk(urdf.newton_model(arm_file, urdf=True, floating=False), q) for q in poses]

def identity_rot1(joint):
    return dict(lesson05.usd_joint(joint), local_rot1=np.array([1.0, 0, 0, 0]))

def limits_in_radians(joint):                     # USD wants degrees for a revolute limit
    spec = lesson05.usd_joint(joint)
    if spec["type"] == "revolute" and spec["lower"] is not None:
        spec = dict(spec, lower=math.radians(spec["lower"]), upper=math.radians(spec["upper"]))
    return spec

def inertia_without_rpy(inertial):                 # forget the rotation of the inertia tensor
    return lesson05.mass_spec(dict(inertial, rpy=np.zeros(3)))

faults = {"correct": {}, "localRot1 left at identity": dict(joint=identity_rot1),
          "limits written in radians": dict(joint=limits_in_radians),
          "inertia without its rotation": dict(mass=inertia_without_rpy), "floating base": dict(floating=True),
          "root API on the link": dict(root_on="link")}
for name, fault in faults.items():
    stage = urdf.convert(arm, None, fault.get("joint", lesson05.usd_joint), fault.get("mass", lesson05.mass_spec),
                         floating=fault.get("floating", False), root_on=fault.get("root_on", "robot"))
    model = urdf.newton_model(stage, urdf=False)
    rows = lesson05.audit(reference, urdf.model_table(model), expected, [urdf.newton_fk(model, q) for q in poses])
    failed = [row["check"] for row in rows if not row["ok"]]
    print(f"{name:30s} {len(rows) - len(failed):2d} of {len(rows)} checks pass; failing: {', '.join(failed) or 'none'}")
'''),
    md("""
Each fault lights up exactly where it should. A missing `localRot1` moves and turns the bodies, limits in radians
break only the limits (USD wants degrees for a revolute joint), an unrotated inertia tensor breaks only the
inertias, and a floating base adds six degrees of freedom and a free joint. The last row is a useful negative result:
USD allows the articulation root on the robot prim or on its root link, and Newton reads both the same way, so the
audit rightly finds nothing.

## 3. Joint drives: a spring and a damper

A joint drive applies the torque

$$\\tau = k_p\\,(q^* - q) + k_d\\,(\\dot q^* - \\dot q).$$

With a position target $q^*$ this is a spring with stiffness $k_p$ and a damper $k_d$ on a body with inertia $I$: a
mass-spring-damper with natural frequency $\\omega_n = \\sqrt{k_p / I}$ and damping ratio
$\\zeta = k_d / (2\\sqrt{k_p I})$. The lesson's `pd_gains()` turns a wanted $\\omega_n$ and $\\zeta$ into gains, and
`usd_gains()` writes them the way USD stores an angular drive: per degree, not per radian, a factor of 57.3 that
silently changes the behaviour when you forget it. We put such a drive on one wheel of the SimpleRobot, whose chassis
is held 1 m above the ground, ask for a 30° step with $\\omega_n$ = 10 rad/s, and try three damping ratios.
"""),
    sim("newton", '''
lesson06 = course.load("06")                  # pd_gains(), usd_gains(), step_metrics(), explicit_pd_radius()
drives = course.sibling("06", "helpers")      # the drive rig, the Newton runs and the driving robot
inertia = drives.wheel_inertia()              # kg m^2 of one wheel about its axle
target, wn = math.radians(30.0), 10.0
print(f"wheel inertia {inertia:.4f} kg m^2")

fig, ax = plots.figure(7.6, 3.8)
for zeta, color in ((0.1, plots.COLORS["uncertainty"]), (0.2, plots.COLORS["state"]), (0.5, plots.COLORS["data"])):
    kp, kd = lesson06.pd_gains(inertia, wn, zeta)
    usd = lesson06.usd_gains(kp, kd, target, 0.0)                   # per degree and degrees, as USD stores them
    stage = drives.rig_stage("Front_Left_Joint", stiffness=usd["stiffness"], damping=usd["damping"],
                             target_pos=usd["target_pos"])
    run = drives.run_rig(stage, "Front_Left_Joint", "featherstone", 1.6, 2.5e-4)
    got = lesson06.step_metrics(run["t"], run["q"], target)
    wd = wn * math.sqrt(1 - zeta ** 2)
    t = run["t"]                                                   # the mass-spring-damper formula
    closed = target * (1 - np.exp(-zeta * wn * t) * (np.cos(wd * t) + zeta * wn / wd * np.sin(wd * t)))
    print(f"zeta {zeta}: kp {kp:7.2f}, kd {kd:6.2f} per rad; overshoot {got['overshoot']:.4f} "
          f"(formula {math.exp(-math.pi * zeta / math.sqrt(1 - zeta ** 2)):.4f}), measured wn {got['wn']:.3f}, "
          f"zeta {got['zeta']:.4f}")
    ax.plot(run["t"], np.degrees(run["q"]), color=color, lw=2.0, label=f"Newton, zeta = {zeta}")
    ax.plot(run["t"], np.degrees(closed), "k:", lw=1.0)
ax.plot([], [], "k:", lw=1.0, label="mass-spring-damper formula")
ax.axhline(30.0, color="0.5", lw=0.8)
ax.set(xlabel="time [s]", ylabel="wheel angle [deg]", title="A position drive is a spring: a 30 degree step")
ax.legend(fontsize=8)
show(fig)
'''),
    md("""
The simulated wheel (coloured) lies on top of the textbook curve (dotted) for all three damping ratios, and the
overshoot and natural frequency that `step_metrics()` reads back from the motion match the numbers we asked for to
three or four digits. That is what "a position drive is a spring" means in practice: you can choose its behaviour
with two numbers and predict it with a formula.

### A velocity drive moves the robot

Set the stiffness to zero and give a target velocity instead, and the drive becomes a pure damper that pulls the
wheel speed towards the target. The Isaac Sim tutorial drives the SimpleRobot this way: damping 10 000 per degree and
a target of 50 degrees per second on both rear wheels. We put the robot on the ground with exactly that drive and film
three seconds with MuJoCo's solver inside Newton.
"""),
    helper("newton", '''
def drive_and_film(seconds=3.0, dt=1.0 / 480.0, fps=15, size=(480, 270)):
    """The loop of drives.drive_robot() (the SimpleRobot on the ground, the course drive on both rear wheels, the
    MuJoCo solver at 480 Hz), plus a camera frame every 1/fps s. Returns the frames and the chassis x trace."""
    from pxr import UsdGeom, UsdPhysics
    stage = drives.simple_robot_stage(floating=True, height=urdf.WHEEL_RADIUS + 0.002)
    ground = UsdGeom.Plane.Define(stage, "/ground")
    ground.CreateAxisAttr("Z")
    ground.CreateWidthAttr(100.0)
    ground.CreateLengthAttr(100.0)
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    for joint in ("Rear_Left_Joint", "Rear_Right_Joint"):
        drives.add_drive(stage, joint, damping=10000.0, target_vel=50.0)      # USD units: per degree, deg/s
    model = drives.newton_model(stage)
    names = [label.split("/")[-1] for label in model.body_label]
    paint(model, lambda name: BLUE if name == "Cube" else GREY)
    floor = [s for s, b in enumerate(model.shape_body.numpy()) if b < 0]
    colors = model.shape_color.numpy()
    colors[floor] = SAND
    model.shape_color.assign(colors)
    camera = render.NewtonCamera(model, *size, checker_shapes=floor)
    state_0, state_1, control = model.state(), model.state(), model.control()
    solver = drives.make_solver(model, "mujoco")
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    steps, every = int(round(seconds / dt)), int(round(1.0 / (fps * dt)))
    x, frames = np.empty(steps), []
    for k in range(steps):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, dt)
        state_0, state_1 = state_1, state_0
        x[k] = state_0.body_q.numpy()[names.index("Cube"), 0]
        if k % every == every - 1:
            image = camera.render(state_0, eye=(1.4, -5.6, 2.1), target=(0.6, 0.0, 0.35))
            frames.append(render.caption(image, f"t = {(k + 1) * dt:.2f} s, chassis x = {x[k]:+.3f} m", size=13))
    return frames, dt * np.arange(1, steps + 1), x
'''),
    sim("newton", '''
frames, t, x = drive_and_film(3.0)
show_gif(frames, fps=15)
speed = np.gradient(x, t)
radius = urdf.WHEEL_RADIUS
print(f"speed over the last second: {speed[t > 2.0].mean():.4f} m/s; target wheel rate times radius: "
      f"{math.radians(50.0) * radius:.4f} m/s")
committed = json.load(open("../reference/lesson06_joint_drives/results.json"))["velocity"]["robot"]
print(f"distance in 3 s: {x[-1] - x[0]:.4f} m (repository: {committed['distance_3s_m']:.4f} m)")
'''),
    md("""
The robot rolls off at a steady pace. A velocity drive on a wheel that does not slip turns the target rate into a
ground speed of $\\omega r$: 50°/s on a 0.375 m wheel is 0.327 m/s, and that is the speed the chassis settles to. The
distance after three seconds matches the committed result of the lesson.

### A stiff drive needs a small step

The last trap is about the time step. An explicit integrator, such as Newton's Featherstone solver, computes the drive
torque from the state at the start of each step. If the drive is stiff compared with the step, each correction comes
too late and too strong, and the error grows from step to step. The lesson's `explicit_pd_radius()` gives the factor by
which one step multiplies the error; above 1, the motion explodes. A tutorial configuration of a UR10e arm sets a
"Natural Frequency" of 300 for every joint, which the importer formula $k_p = I\\,\\omega_n^2$ turns into 300 rad/s.
So we ask: up to which $\\omega_n$ is a damping ratio of 0.7 safe at a 60 Hz step? First by bisection on the formula,
then by running Featherstone on the wheel rig on both sides of the answer.
"""),
    sim("newton", '''
h_step, zeta = 1.0 / 60.0, 0.7
low, high = 0.01, 6.0                                            # bisection on wn h, where the radius crosses 1
for _ in range(60):
    mid = 0.5 * (low + high)
    low, high = (mid, high) if lesson06.explicit_pd_radius(mid / h_step, zeta, h_step) < 1.0 else (low, mid)
wn_limit = low / h_step
print(f"explicit step at 60 Hz, zeta {zeta}: the radius stays below 1 for wn < {wn_limit:.2f} rad/s (wn h < {low:.4f})")

fig, ax = plots.figure(7.6, 3.6)
stable, unstable = [], []
for factor in (0.6, 0.8, 0.9, 0.97, 1.03, 1.1, 1.2, 1.5):
    kp, kd = lesson06.pd_gains(inertia, factor * wn_limit, zeta)
    stage = drives.rig_stage("Front_Left_Joint", stiffness=math.radians(kp), damping=math.radians(kd), target_pos=10.0)
    run = drives.run_rig(stage, "Front_Left_Joint", "featherstone", 3.0, h_step)
    error = np.abs(run["q"] - math.radians(10.0))
    (stable if error[-1] < error[:5].max() else unstable).append(factor * wn_limit)
    ax.semilogy(run["t"], np.maximum(error, 1e-12), lw=1.6, label=f"wn = {factor:.2f} x limit",
                color=plots.COLORS["data"] if factor < 1 else plots.COLORS["uncertainty"], alpha=0.35 + 0.4 * abs(factor - 1))
ax.set(xlabel="time [s]", ylabel="|angle error| [rad]", title="Featherstone at 60 Hz, zeta = 0.7, step to 10 degrees")
ax.legend(fontsize=7, ncol=2)
show(fig)
print(f"Featherstone settles for wn up to {max(stable):.1f} rad/s and blows up from {min(unstable):.1f} rad/s; "
      f"the formula puts the edge at {wn_limit:.1f} rad/s")

print("\\nwn = 300 rad/s at 60 Hz (wn h = 5), zeta 0.7, target 10 degrees:")
kp, kd = lesson06.pd_gains(inertia, 300.0, zeta)
stage = drives.rig_stage("Front_Left_Joint", stiffness=math.radians(kp), damping=math.radians(kd), target_pos=10.0)
for solver in ("featherstone", "mujoco", "xpbd"):
    q_end = drives.run_rig(stage, "Front_Left_Joint", solver, 1.0, h_step)["q"][-1]
    print(f"  {solver:12s} angle after 1 s: {math.degrees(q_end):.4g} deg")
'''),
    md("""
The formula draws a sharp line, and the simulator respects it: below the limit the error decays (green), just above
it the error grows step after step (orange), and a few percent on either side is enough to change the outcome. The
safe interval for this drive at 60 Hz is $\\omega_n$ below the printed limit, a long way under 300 rad/s.

At $\\omega_n$ = 300 rad/s only one of the three solvers holds the target. Featherstone treats the whole drive
explicitly and diverges. MuJoCo's `implicitfast` integrator makes only the damper implicit, which at this damping
ratio is not enough. XPBD solves the drive as a constraint and lands exactly on 10°. A stiff drive is not wrong in
itself; it needs either a smaller step or a solver that treats it implicitly.

## What we saw

Three lessons, one pattern. A cube hung in the air, fell through the floor, or slammed down a hundred times too hard
because of one missing line, and `diagnose()` named each cause from the file before any simulation ran. A wheel lay
flat because a joint frame disagreed with itself, and an audit by name proved that a real robot survived our URDF to
USD conversion to within a micrometre. A drive behaved exactly like a spring or a damper until its stiffness outran
the time step, and a short formula predicted where.

Things to try: change `seconds` or the `cases` in the first cells and watch other broken stages, give the Lime movie
another `seed`, or move the damping ratio in the stability cell to 2.0 and see which solvers survive
$\\omega_n$ = 300 rad/s.
"""),
]
