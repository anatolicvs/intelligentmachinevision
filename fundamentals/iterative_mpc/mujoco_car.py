"""Stage 7: the same controller drives a simulated car in MuJoCo.

The car is the MuSHR model that ships with the upstream repository (BSD-3-Clause,
from prl-mushr/mushr_mujoco_ros). This file loads it from the submodule
third_party/mpc_python and copies none of it.

The upstream demo runs the controller in a thread against the wall clock. This
file runs physics and controller in one loop with a fixed order, so each run gives
the same numbers. Source of the interface: upstream mpc_demo_mujoco.py, `get_state`
(line 143), the delay compensation (lines 82-97) and the two holds (lines 459-475).
"""

from pathlib import Path as FilePath

import numpy as np

from . import scene
from .model import step
from .path import tracking_errors
from .simulate import Run, clearance_to, plan_gap, plan_in_world, plan_inputs

REPO_ROOT = FilePath(__file__).resolve().parents[2]
MUSHR_XML = REPO_ROOT / "third_party" / "mpc_python" / "mpc_python" / "models" / "mushr" / "mush_nano.xml"
REAR_AXLE_OFFSET = 0.158  # m, the rear axle lies this far behind the body origin (buddy.xml, wheel positions)
# The upstream MuJoCo demo uses a shorter horizon and other weights than config/mpc.yaml
# (mpc_demo_mujoco.py, lines 348-358). Use it as: MpcConfig(**UPSTREAM_MUJOCO_CONFIG).
UPSTREAM_MUJOCO_CONFIG = dict(horizon_time=4.0, state_cost=(1.0, 50.0, 10.0, 20.0),
                              final_state_cost=(1.0, 50.0, 10.0, 20.0))


def available():
    """True when the submodule with the car model is present."""
    return MUSHR_XML.exists()


class MushrCar:
    """The MuSHR car in MuJoCo with the two commands of the upstream demo."""

    def __init__(self, start_xy=(0.0, 0.3), xml=MUSHR_XML):
        import mujoco

        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self.body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "buddy")
        joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "buddy_steering_wheel")
        self._steer_adr = self.model.jnt_qposadr[joint]
        self.h = float(self.model.opt.timestep)
        # Free joint: position x, y, z and the quaternion w. The car starts with heading 0.
        self.data.qpos[:4] = [start_xy[0], start_xy[1], 0.1, 1.0]
        mujoco.mj_forward(self.model, self.data)

    @property
    def time(self):
        return float(self.data.time)

    def state(self, point="body"):
        """[x, y, v, heading] of the body origin, or of the middle of the rear axle."""
        rot = self.data.xmat[self.body].reshape(3, 3)
        heading = np.arctan2(rot[1, 0], rot[0, 0])
        x, y = self.data.xpos[self.body][:2]
        if point == "rear":
            x, y = x - REAR_AXLE_OFFSET * np.cos(heading), y - REAR_AXLE_OFFSET * np.sin(heading)
            # A point on the long axis of the car has the same forward speed as the origin.
            speed = self.data.qvel[0] * np.cos(heading) + self.data.qvel[1] * np.sin(heading)
        elif point == "body":
            speed = np.linalg.norm(self.data.qvel[:2])
        else:
            raise ValueError(f"unknown point: {point}")
        return np.array([x, y, speed, heading])

    def steering_angle(self):
        """The angle of the steering joint, rad."""
        return float(self.data.qpos[self._steer_adr])

    def command(self, steer, speed):
        """Steering target (rad) for the position actuator, speed target (m/s) for the wheels."""
        self.data.ctrl[0] = steer
        self.data.ctrl[1] = speed

    def physics_step(self):
        self._mj.mj_step(self.model, self.data)


def run_mujoco(mpc, track, start_xy=(0.0, 0.3), target_speed=scene.TARGET_SPEED, obstacles=(),
               delay=0.0, compensate=True, speed_hold="ramp", point="body", frame="ego",
               max_time=80.0, goal_threshold=scene.GOAL_THRESHOLD, keep_plans=False, recorder=None,
               **solve_options):
    """Drives the MuJoCo car along the track until the goal or `max_time`.

    delay       s, time between the measurement and the moment the new input acts.
                It stands for the solve time of a real controller.
    compensate  True: the controller plans from the state that the model predicts
                for the end of the delay.
    speed_hold  "ramp": the speed target grows by a * h in each physics step.
                "step": the speed target jumps by a * dt once for each cycle.
    point       "body" or "rear": the point of the car that the controller tracks.
    recorder    optional `viz.Recorder`; it gets one call for each cycle.
    """
    mpc.reset()
    car = MushrCar(start_xy)
    L, dt = mpc.vehicle.wheelbase, mpc.dt
    steps = int(round(dt / car.h))
    delay_steps = int(round(delay / car.h))
    if not 0 <= delay_steps < steps:
        raise ValueError("the delay must be shorter than one control cycle")
    applied = np.zeros(2)  # the input that acts on the car now
    speed_target = 0.0
    log = {k: [] for k in ("t", "inputs", "cte", "heading", "solve", "iters", "ok", "slack", "clear", "gap")}
    extra = {k: [] for k in ("cte_body", "cte_rear", "steer_joint", "speed_target", "drive_force", "one_step")}
    states, plans, corridors, seen = [car.state(point)], [], [], []
    s_hint, reached, t = None, False, 0.0
    while t < max_time - 1e-9:
        measured = car.state(point)
        if np.hypot(*(measured[:2] - track.end)) < goal_threshold:
            reached = True
            break
        obstacle = scene.detect(scene.obstacle_states(obstacles, track, t), measured)
        planning_state = measured
        if compensate and delay_steps > 0:
            planning_state = step(measured, applied, delay_steps * car.h, L)
        plan, ref, s_hint, x0 = plan_inputs(mpc, track, planning_state, target_speed, obstacle, frame,
                                            s_hint, **solve_options)
        u = plan.u[:, 0]
        predicted = step(planning_state, u, dt, L)  # where the model expects the car after this cycle
        force = 0.0
        if keep_plans or recorder is not None:
            xy, edges = plan_in_world(planning_state, plan, ref, frame)
            plans.append(xy)
            corridors.append(edges)
            seen.append(obstacle)
        if recorder is not None:
            recorder.capture(car, track, scene.obstacle_states(obstacles, track, t),
                             np.array(states).T[:2], plans[-1], t, mpc.track_inner)
        for i in range(steps):
            if i == delay_steps:
                applied = u.copy()
                if speed_hold == "step":
                    speed_target += applied[0] * dt
            if speed_hold == "ramp":
                speed_target += applied[0] * car.h
            car.command(applied[1], speed_target)
            car.physics_step()
            force = max(force, abs(float(car.data.actuator_force[1])))
        t += dt
        new_state = car.state(point)
        world_obstacles = scene.obstacle_states(obstacles, track, t)
        cte, heading_error = tracking_errors(track, new_state, s_hint)
        for key, value in zip(log, (t - dt, u.copy(), cte, heading_error, plan.solve_time,
                                    plan.iterations, plan.ok, float(np.max(plan.slack)),
                                    clearance_to(world_obstacles, car.state("body"),
                                                 mpc.vehicle.width / 2.0),
                                    plan_gap(mpc, x0, plan))):
            log[key].append(value)
        extra["cte_body"].append(tracking_errors(track, car.state("body"), s_hint)[0])
        extra["cte_rear"].append(tracking_errors(track, car.state("rear"), s_hint)[0])
        extra["steer_joint"].append(car.steering_angle())
        extra["speed_target"].append(speed_target)
        extra["drive_force"].append(force)
        extra["one_step"].append(float(np.hypot(*(new_state[:2] - predicted[:2]))))
        states.append(new_state)
    run = Run(
        dt=dt, t=np.array(log["t"]), states=np.array(states).T, inputs=np.array(log["inputs"]).T,
        cte=np.array(log["cte"]), heading_error=np.array(log["heading"]),
        solve_time=np.array(log["solve"]), iterations=np.array(log["iters"]),
        ok=np.array(log["ok"], dtype=bool), slack=np.array(log["slack"]),
        clearance=np.array(log["clear"]), gap=np.array(log["gap"]), reached=reached, plans=plans,
        corridors=corridors, seen=seen,
    )
    run.extra = {k: np.array(v) for k, v in extra.items()}
    return run


def open_loop_response(speed_target=1.0, steer=0.2, settle=3.0, hold=12.0):
    """Measures how the car answers a constant command. Returns a dict of numbers.

    The car first drives straight at `speed_target` for `settle` seconds. Then the
    steering target jumps to `steer` for `hold` seconds.
    """
    car = MushrCar(start_xy=(0.0, 0.0))
    for _ in range(100):  # the car drops 0.1 m onto the floor
        car.physics_step()
    speeds = []
    for _ in range(int(round(settle / car.h))):
        car.command(0.0, speed_target)
        car.physics_step()
        speeds.append(car.state("rear")[2])
    speeds = np.array(speeds)
    final_speed = float(speeds[-1])
    rise = float((np.argmax(speeds > 0.632 * final_speed) + 1) * car.h)
    headings, joint = [], []
    for _ in range(int(round(hold / car.h))):
        car.command(steer, speed_target)
        car.physics_step()
        headings.append(car.state("rear")[3])
        joint.append(car.steering_angle())
    headings = np.unwrap(np.array(headings))
    tail = int(round(4.0 / car.h))
    yaw_rate = float((headings[-1] - headings[-tail]) / ((tail - 1) * car.h))
    forward = float(car.state("rear")[2])
    heading = car.state("body")[3]
    side_speed_body = float(-car.data.qvel[0] * np.sin(heading) + car.data.qvel[1] * np.cos(heading))
    wheelbase = 0.2965
    return {
        "speed_target": speed_target,
        "steer_target": steer,
        "speed_after_settle": final_speed,
        "speed_time_constant_s": rise,
        "steer_joint": float(joint[-1]),
        "steer_time_constant_s": float((np.argmax(np.array(joint) > 0.632 * joint[-1]) + 1) * car.h),
        "forward_speed_in_turn": forward,
        "yaw_rate": yaw_rate,
        "yaw_rate_model": float(forward * np.tan(steer) / wheelbase),
        "side_speed_at_body_origin": side_speed_body,
        "yaw_rate_times_offset": float(yaw_rate * REAR_AXLE_OFFSET),
    }
