"""Lesson 04 helpers (ours): stages, simulator runs and plots. Nothing here is a task.

Stages      drop_stage() builds the drop test of the Isaac Sim course in memory with pxr: a cube, a ground plane and
            a physics scene. Each keyword removes one part, so a test can break the stage on purpose.
            CASES lists the broken stages of this lesson with the cause that Ex 1 must find.
Runs        newton_drop() runs a stage in Newton 1.8 on the CPU (solver XPBD, 60 frames per second, 8 substeps,
            the loop of the Newton course). mujoco_drop() drops the same cube in MuJoCo, a second engine.
            graph_drop() runs the course loop with a CUDA graph (GPU part, extension).
Plots       plot_symptoms(), plot_fall(), plot_units(), drop_gif().

Newton and MuJoCo load inside the functions: a test that needs only pxr does not pay for them.
CPU runs pin the device "cpu". A GPU run names its device; nothing here picks "cuda if available".
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from physical_ai.common import plots

G = 9.81                 # m/s^2: one value of g for the whole lesson (pxr's earth gravity is 9.81, too)
FPS = 60                 # frames per second of the Newton course loop (NEW core-concepts)
SUBSTEPS = 8             # substeps per frame of the same loop
DT = 1.0 / FPS / SUBSTEPS
Z0 = 1.0                 # m: the cube starts with its center 1 m above the ground (SIM sil/04 script)
SIZE = 0.5               # m: edge of the cube of the same script
DENSITY = 1000.0         # kg/m^3: Newton's default shape density; the cube has 125 kg
ITERATIONS = 10          # XPBD iterations of each substep, as in the Newton course


# ----------------------------------------------------------------------------------------------- stages
def drop_stage(*, mpu: float | None = 1.0, up: str = "Z", scene: bool = True, gravity: float | None = None,
               rigid: bool = True, kinematic: bool = False, collider: bool = True, mass: float | None = None,
               ground: bool = True, mesh: bool = False, z0: float = Z0, size: float = SIZE) -> Usd.Stage:
    """The drop test as an in-memory stage. Lengths z0 and size are in metres; the stage stores them in its units.

    mpu       metersPerUnit; None leaves it unauthored (the USD fallback is 0.01, centimetres). The stage then
              keeps the lengths in metres: an author who thinks in metres and forgets the metadata
    up        upAxis "Z" or "Y"
    scene     a PhysicsScene prim; gravity authors its magnitude in stage units per s^2 (None: unauthored)
    rigid     UsdPhysics.RigidBodyAPI on the cube; kinematic sets physics:kinematicEnabled
    collider  UsdPhysics.CollisionAPI on the cube; mass authors UsdPhysics.MassAPI mass in kg
    ground    a plane with a collider at height 0
    mesh      the cube as a UsdGeom.Mesh (Isaac Sim: Create > Mesh > Cube) instead of a UsdGeom.Cube
    """
    unit = 1.0 if mpu is None else mpu
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z if up == "Z" else UsdGeom.Tokens.y)
    if mpu is not None:
        UsdGeom.SetStageMetersPerUnit(stage, mpu)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    if scene:
        physics = UsdPhysics.Scene.Define(stage, "/World/physics")
        if gravity is not None:
            physics.CreateGravityMagnitudeAttr(float(gravity))
    if ground:
        plane = UsdGeom.Plane.Define(stage, "/World/ground")
        plane.CreateAxisAttr(up)
        plane.CreateWidthAttr(10.0 / unit)
        plane.CreateLengthAttr(10.0 / unit)
        UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
    center = Gf.Vec3d(0.0, 0.0, z0 / unit) if up == "Z" else Gf.Vec3d(0.0, z0 / unit, 0.0)
    if mesh:
        cube = UsdGeom.Mesh.Define(stage, "/World/Cube")
        h = 0.5 * size / unit
        corners = [Gf.Vec3f(x, y, z) for x in (-h, h) for y in (-h, h) for z in (-h, h)]
        cube.CreatePointsAttr(corners)
        cube.CreateFaceVertexCountsAttr([4] * 6)
        cube.CreateFaceVertexIndicesAttr([0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3])
    else:
        cube = UsdGeom.Cube.Define(stage, "/World/Cube")
        cube.CreateSizeAttr(size / unit)
    cube.AddTranslateOp().Set(center)
    prim = cube.GetPrim()
    if rigid:
        api = UsdPhysics.RigidBodyAPI.Apply(prim)
        if kinematic:
            api.CreateKinematicEnabledAttr(True)
    if collider:
        UsdPhysics.CollisionAPI.Apply(prim)
    if mass is not None:
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))
    return stage


# The broken stages of Ex 1, in the order of SIM building/01 and the stages that follow from it. Each entry:
# keyword arguments of drop_stage, and the cause that diagnose() must report (CAUSES of exercise.py).
CASES: dict[str, tuple[dict[str, Any], str]] = {
    "visual_mesh": (dict(mesh=True, scene=False, rigid=False, collider=False, ground=False), "no_rigid_body"),
    "scene_only": (dict(mesh=True, rigid=False, collider=False, ground=False), "no_rigid_body"),
    "no_ground": (dict(ground=False), "no_ground"),
    "complete": (dict(), "ok"),
    "kinematic": (dict(kinematic=True), "kinematic"),
    "no_collider_no_mass": (dict(collider=False), "no_mass"),
    "no_collider": (dict(collider=False, mass=125.0), "no_collider"),
    "no_scene": (dict(scene=False), "no_scene"),
    "centimetres": (dict(mpu=0.01), "units"),
    "units_unauthored": (dict(mpu=None), "units"),
}


# ----------------------------------------------------------------------------------------------- Newton
def newton_import(stage: Usd.Stage, device: str = "cpu") -> tuple[Any, list[str]]:
    """Newton's USD importer on a stage: (finalized model, texts of the Newton warnings)."""
    import newton
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        builder = newton.ModelBuilder()
        builder.add_usd(stage)
    model = builder.finalize(device=device)
    return model, [str(w.message) for w in caught if w.category.__name__ == "NewtonWarning"]


def newton_drop(stage: Usd.Stage, seconds: float = 1.0, *, substeps: int = SUBSTEPS, device: str = "cpu",
                sensor: bool = False, iterations: int = ITERATIONS) -> dict[str, Any]:
    """Run the drop in Newton with the loop of the Newton course: clear forces, collide, step, swap.

    Returns t and z of body 0 after each substep (s, stage units), the contact force on body 0 (N, if `sensor`),
    the body and shape counts, the gravity vector of the model, the body masses and the warnings of the import.
    With no body the trace is empty.
    """
    import newton
    import warp as wp
    wp.config.quiet = True
    model, warns = newton_import(stage, device)
    out: dict[str, Any] = {"bodies": model.body_count, "shapes": model.shape_count,
                           "gravity": [float(v) for v in model.gravity.numpy()[0]],
                           "mass": [float(m) for m in model.body_mass.numpy()], "warnings": warns,
                           "t": np.zeros(0), "z": np.zeros(0), "force": None}
    if model.body_count == 0:
        return out
    dt = 1.0 / FPS / substeps
    axis = 2                                    # Newton rotates a Y-up stage to its Z-up world
    with wp.ScopedDevice(device):
        state_0, state_1, control = model.state(), model.state(), model.control()
        solver = newton.solvers.SolverXPBD(model, iterations=iterations)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        observables, contact_sensor = None, None
        if sensor:
            from newton.sensors import SensorContact
            contact_sensor = SensorContact(model, sensing_bodies=[0], request_contact_attributes=False)
            observables = solver.observables(kinds=contact_sensor.solver_observable_kinds, contacts=contacts)
        steps = int(round(seconds * FPS)) * substeps
        z = np.empty(steps)
        force = np.empty((steps, 3)) if sensor else None
        for k in range(steps):
            state_0.clear_forces()
            pipeline.collide(state_0, contacts)
            if observables is not None:
                solver.step(state_0, state_1, control, contacts, dt, observables=observables)
            else:
                solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0
            z[k] = state_0.body_q.numpy()[0, axis]
            if contact_sensor is not None:
                contact_sensor.update(state_0, contacts, observables=observables)
                force[k] = contact_sensor.total_force.numpy()[0]
        z_start = float(model.body_q.numpy()[0, axis])
    out.update(t=dt * np.arange(1, steps + 1), z=z, force=force, dt=dt, z_start=z_start)
    return out


def fall_distance(run: dict[str, Any], seconds: float) -> float:
    """How far body 0 fell after `seconds` (in the length unit of the stage)."""
    k = int(round(seconds / run["dt"])) - 1
    return float(run["z_start"] - run["z"][k])


# ----------------------------------------------------------------------------------------------- MuJoCo
def mujoco_drop(seconds: float = 1.0, dt: float = DT, z0: float = Z0, size: float = SIZE) -> dict[str, Any]:
    """The same cube in MuJoCo (a second engine): a free box on a plane, an accelerometer at its center.

    Returns t, z and the accelerometer reading (m/s^2, body frame) after each step, and the MuJoCo version.
    """
    import mujoco
    xml = f"""<mujoco><option timestep="{dt:.12g}" gravity="0 0 {-G}"/>
      <worldbody><geom type="plane" size="5 5 0.1"/>
        <body name="cube" pos="0 0 {z0}"><freejoint/>
          <geom type="box" size="{size / 2} {size / 2} {size / 2}" density="{DENSITY}"/><site name="imu"/>
        </body></worldbody>
      <sensor><accelerometer site="imu"/></sensor></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    steps = int(round(seconds / dt))
    z, acc = np.empty(steps), np.empty((steps, 3))
    for k in range(steps):
        mujoco.mj_step(model, data)
        z[k] = data.qpos[2]
        acc[k] = data.sensordata[:3]
    return {"t": dt * np.arange(1, steps + 1), "z": z, "acc": acc, "dt": dt, "mujoco": mujoco.__version__,
            "mass": float(model.body_mass[1])}


# ----------------------------------------------------------------------------------------------- GPU part
def graph_drop(substeps: int, frames: int, device: str, mode: str = "eager") -> dict[str, Any]:
    """The free fall of the cube (no ground) with the loop of the Newton course on a CUDA device.

    mode "eager"          run each frame directly
         "graph"          frame 0 runs directly (it loads every kernel), then one capture, then each later frame
                          replays the graph (NEW core-concepts captures after its eager frames)
         "capture_first"  frame 0 captures instead of stepping, then each later frame replays
                          (the loop of NEW robot-control)
    Returns z of the cube after each frame, z right after the capture, and the substep count.
    """
    import newton
    import warp as wp
    wp.config.quiet = True
    stage = drop_stage(ground=False)
    model, _ = newton_import(stage, device)
    dt = 1.0 / FPS / substeps
    out: dict[str, Any] = {"substeps": substeps, "frames": frames, "mode": mode, "device": device, "dt": dt}
    with wp.ScopedDevice(device):
        states = [model.state(), model.state()]
        control = model.control()
        solver = newton.solvers.SolverXPBD(model, iterations=ITERATIONS)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        names = {"s0": 0, "s1": 1}                     # the Python names state_0 and state_1 of the course

        def simulate() -> None:
            for _ in range(substeps):
                s0, s1 = states[names["s0"]], states[names["s1"]]
                s0.clear_forces()
                pipeline.collide(s0, contacts)
                solver.step(s0, s1, control, contacts, dt)
                names["s0"], names["s1"] = names["s1"], names["s0"]

        def z_now() -> float:
            wp.synchronize_device(device)
            return float(states[names["s0"]].body_q.numpy()[0, 2])

        graph, z = None, []
        for frame in range(frames):
            if mode == "eager" or (mode == "graph" and frame == 0):
                simulate()
            elif graph is None:
                before = z_now()
                with wp.ScopedCapture() as capture:
                    simulate()
                graph = capture.graph
                out["z_before_capture"] = before
                out["z_after_capture"] = z_now()
                if mode == "graph":
                    wp.capture_launch(graph)
            else:
                wp.capture_launch(graph)
            z.append(z_now())
    out["z"] = np.array(z)
    return out


# ----------------------------------------------------------------------------------------------- plots
def plot_symptoms(traces: dict[str, dict[str, Any]], path) -> None:
    """Ex 1: height of the cube over time, one small panel for each stage of CASES."""
    names = list(traces)
    fig, axes = plots.figure(11.0, 4.6, nrows=2, ncols=(len(names) + 1) // 2, sharex=True, sharey=True)
    for ax, name in zip(axes.flat, names):
        tr = traces[name]
        color = plots.COLORS["state"] if tr["cause"] == "ok" else plots.COLORS["uncertainty"]
        if len(tr["t"]):
            ax.plot(tr["t"], tr["z_m"], color=color, lw=2.0)
        else:
            ax.text(0.3, 0.4, "no body:\nnothing\nto step", ha="center", va="center", fontsize=8)
        ax.axhline(SIZE / 2, color="0.5", lw=0.8, ls=":")
        ax.axhline(0.0, color="0.3", lw=0.8)
        ax.set_title(f"{name}\n-> {tr['cause']}", fontsize=8)
        ax.set_ylim(-0.9, 1.1)
    for ax in axes[1]:
        ax.set_xlabel("time [s]", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("cube center [m]", fontsize=8)
    fig.suptitle("Ex 1: the cause from the schemas, the symptom in Newton (XPBD, CPU). Dotted: rest height 0.25 m",
                 fontsize=10)
    plots.save(fig, path)


def plot_fall(fall: dict[str, Any], path) -> None:
    """Ex 2: Euler bias against time for two step sizes, and the ground force against m g."""
    fig, (a, b) = plots.figure(9.0, 3.6, ncols=2)
    for key, color in (("dt", plots.COLORS["state"]), ("dt_half", plots.COLORS["data"])):
        tr = fall[key]
        a.plot(tr["t"], 1e3 * tr["bias_newton"], color=color, lw=2.0, label=f"Newton, dt = {tr['dt'] * 1e3:.3f} ms")
        a.plot(tr["t"], 1e3 * tr["bias_closed"], "k:", lw=1.0)
    a.plot([], [], "k:", lw=1.0, label="closed form g dt t / 2")
    a.set_xlabel("time [s]")
    a.set_ylabel("parabola minus Newton height [mm]")
    a.set_title("The fall before contact")
    a.legend(fontsize=7)
    tr = fall["contact"]
    b.plot(tr["t"], tr["force_z"], color=plots.COLORS["data"], lw=1.2, label="SensorContact, z force")
    b.axhline(tr["mg"], color=plots.COLORS["model"], ls="--", lw=1.0, label=f"m g = {tr['mg']:.2f} N")
    b.axvline(tr["impact_time_s"], color="0.5", ls=":", lw=0.8)
    b.set_xlabel("time [s]")
    b.set_ylabel("ground force on the cube [N]")
    b.set_ylim(-0.1 * tr["mg"], 3.0 * tr["mg"])
    b.set_title("Impact and rest")
    b.legend(fontsize=7)
    plots.save(fig, path)


def plot_units(units: dict[str, Any], path) -> None:
    """Ex 3: the fall of the same cube in four stages, in metres."""
    fig, ax = plots.figure(7.0, 3.8)
    styles = {"metre stage": ("-", plots.COLORS["state"]), "cm stage, no scene": ("-", plots.COLORS["uncertainty"]),
              "unauthored units": ("-", plots.COLORS["weight"]), "cm stage after to_si": ("--", plots.COLORS["data"])}
    for name, (ls, color) in styles.items():
        tr = units["traces"][name]
        ax.plot(tr["t"], tr["z_m"], ls, color=color, lw=2.0 if ls == "-" else 1.6, label=name)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("height of the cube center [m]")
    ax.set_title("Gravity in stage units (Newton, XPBD, CPU)")
    ax.legend(fontsize=8)
    plots.save(fig, path)


def drop_gif(newton_run: dict[str, Any], mujoco_run: dict[str, Any], path, frames: int = 45,
             until: float = 0.8) -> None:
    """Extension: the Newton drop (left) and the accelerometer reading of the MuJoCo drop (right), up to `until` s."""
    import matplotlib.patches as patches
    images = []
    t, z = newton_run["t"], newton_run["z"]
    for tk in np.linspace(t[0], min(until, t[-1]), frames):
        k = int(np.argmin(np.abs(t - tk)))
        fig, (a, b) = plots.figure(7.2, 3.2, ncols=2, gridspec_kw={"width_ratios": [1, 1.6]})
        a.add_patch(patches.Rectangle((-0.25, z[k] - 0.25), 0.5, 0.5, color=plots.COLORS["state"]))
        a.axhline(0.0, color="0.3", lw=2.0)
        a.set_xlim(-0.8, 0.8)
        a.set_ylim(-0.1, 1.3)
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_ylabel("height [m]")
        a.set_title(f"Newton, t = {t[k]:.2f} s", fontsize=9)
        km = int(np.argmin(np.abs(mujoco_run["t"] - t[k])))
        b.plot(mujoco_run["t"][: km + 1], mujoco_run["acc"][: km + 1, 2], color=plots.COLORS["data"], lw=1.6)
        b.axhline(G, color=plots.COLORS["model"], ls="--", lw=0.8, label="g = 9.81")
        b.set_xlim(0.0, until)
        b.set_ylim(-2.0, 40.0)
        b.set_xlabel("time [s]")
        b.set_ylabel("reading z [m/s^2]")
        b.set_title("MuJoCo accelerometer: 0 in the fall, g at rest", fontsize=9)
        b.legend(fontsize=7, loc="upper left")
        fig.tight_layout()
        images.append(plots.frame_of(fig))
    plots.gif(images, path, fps=12)


def stage_text(stage: Usd.Stage) -> str:
    """The root layer of a stage as usda text (for figures and debugging)."""
    return stage.GetRootLayer().ExportToString()
