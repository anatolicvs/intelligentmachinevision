"""All measurements of the lesson. Each experiment writes one JSON file and its figures.

Run from the repository root:

    pixi run --frozen -e pora python -m integrations.turtlebot3_lime.experiments            # all, about 2 minutes
    pixi run --frozen -e pora python -m integrations.turtlebot3_lime.experiments tuning     # one

The pictures of the simulated camera need a GPU-free OpenGL: the code sets MUJOCO_GL=egl.
"""

import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from . import arm, diffdrive, mapping, mission, navigation, perception, room, sensors
from .model import ARM_HOME, AS_IMPORTED, TUNED
from .sim import GRIPPER_OPEN, LimeSim
from .skills import NAV_TICK, Recorder, Skills
from .urdf import load_facts

HERE = Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"
ROUTE = [(0.3, -0.9), (1.3, -1.9), (3.2, -1.8), (3.3, 0.2), (3.4, 1.9), (1.8, 1.95), (1.7, 0.7), (-0.8, 1.2),
         (-0.9, -1.2), (0.0, -0.4)]  # the tour of upstream isaac/14_slam.py:84
BLUE, ORANGE, GREEN, RED, GRAY = "#2b6cb0", "#c05621", "#2f855a", "#c53030", "#718096"


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (np.floating, float)):
        return round(float(value), 6)
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    return value


def save(name, data):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(plain(data), indent=1) + "\n")
    return data


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 110})
    FIGURES.mkdir(exist_ok=True)
    return plt


def draw_room(ax, objects=False, cone=False):
    for name, cx, cy, sx, sy, _ in room.boxes():
        color = "#a0aec0" if name.startswith("Wall") else "#dd6b20"
        ax.add_patch(__import__("matplotlib").patches.Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color=color, zorder=2))
    circles = []
    if objects:
        circles += [(room.MUG, "#c53030"), (room.BOTTLE, "#d69e2e"), (room.BOWL, "#9b2c2c")]
        ax.plot(room.BANANA["x"], room.BANANA["y"], marker=(2, 0, room.BANANA["yaw"] + 90), ms=9, color="#b7791f", zorder=3)
    if cone:
        circles.append((room.CONE, "#ed8936"))
    for spec, color in circles:
        ax.add_patch(__import__("matplotlib").patches.Circle((spec["x"], spec["y"]), spec["radius"], color=color, zorder=3))
    ax.set_aspect("equal")
    ax.set_xlim(room.ROOM_X[0] - 0.2, room.ROOM_X[1] + 0.2)
    ax.set_ylim(room.ROOM_Y[0] - 0.2, room.ROOM_Y[1] + 0.2)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


# ------------------------------------------------------------------------------------------- E1
def model():
    """Is the MuJoCo model the robot of the URDF? Masses, joint limits and frames, number by number."""
    facts, sim = load_facts(), LimeSim()
    m, d = sim.model, sim.data
    rng = np.random.default_rng(0)
    worst = {}
    for _ in range(50):
        q = [rng.uniform(lo, hi) for lo, hi in arm.LIMITS]
        d.qpos[sim.arm_q] = q
        mujoco.mj_forward(m, d)
        foot, rot = d.site_xpos[sim.foot_site], d.site_xmat[sim.foot_site].reshape(3, 3)
        for link in ("end_effector_link", "link5", "base_scan", "camera_color_optical_frame", "imu_link"):
            expected, _ = arm.forward(q, link)
            error = float(np.linalg.norm(rot.T @ (d.site(link).xpos - foot) - expected))
            worst[link] = max(worst.get(link, 0.0), error)
    limits = max(abs(m.joint(n).range[k] - facts["joints"][n]["limit"][key])
                 for n in facts["joints"] if facts["joints"][n]["type"] in ("revolute", "prismatic")
                 for k, key in enumerate(("lower", "upper")))
    moving = [n for n, j in facts["joints"].items() if j["type"] != "fixed"]
    result = save("model", {
        "urdf": {"links": len(facts["links"]), "joints": len(facts["joints"]), "moving_joints": len(moving),
                 "mass_kg": sum(link.get("mass", 0.0) for link in facts["links"].values())},
        "mujoco": {"bodies": m.nbody - 1, "joints": m.njnt, "actuators": m.nu, "geoms": m.ngeom,
                   "mass_kg": float(m.body_mass.sum()), "timestep_s": m.opt.timestep},
        "frame_error_max_m": worst, "joint_limit_error_max": limits,
        "wheel": {"radius_m": diffdrive.WHEEL_RADIUS, "base_m": diffdrive.WHEEL_BASE,
                  "max_wheel_speed": diffdrive.MAX_WHEEL_SPEED, "max_speed_m_s": diffdrive.MAX_SPEED,
                  "max_turn_rate": diffdrive.MAX_TURN_RATE},
        "arm": {"shoulder_x": arm.SHOULDER_X, "shoulder_z": arm.SHOULDER_Z, "l1": arm.L1, "l2": arm.L2, "l3": arm.L3,
                "upstream_typed": {"shoulder_x": -0.024, "shoulder_z": 0.2065, "l1": 0.124, "l2": 0.1045, "l3": 0.1625}},
    })
    scene = LimeSim(world=room.world_xml())
    scene.step(60)
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    axes[0].imshow(scene.render((-1.1, -1.5, 1.2), (0.6, 0.0, 0.1), 800, 600))
    axes[0].set_title("The robot in the room of the tutorials (MuJoCo)")
    axes[1].imshow(scene.camera()[0])
    axes[1].set_title("What its camera sees: mug, banana, bowl, bottle")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "01_robot.png")
    plt.close(fig)
    return result


# ------------------------------------------------------------------------------------------- E2
def drive_run(tuning, left, right, seconds=3.0):
    """Sets two wheel speeds at once and measures what the robot does."""
    sim = LimeSim(tuning=tuning)
    sim.step(60)
    start, z0 = sim.pose(), float(sim.data.qpos[2])
    sim.max_tilt = 0.0
    sim.set_wheel_speeds(left, right)
    rise, wheel, rates = 0.0, [], []
    for k in range(round(seconds * 60)):
        sim.step()
        rise = max(rise, float(sim.data.qpos[2]) - z0)
        wheel.append(sim.wheel_speeds()[0])
        if k >= 60:
            rates.append(sim.body_velocity()[1])
    end = sim.pose()
    return {"distance_m": math.hypot(end[0] - start[0], end[1] - start[1]),
            "heading_change_deg": math.degrees(diffdrive.wrap(end[2] - start[2])), "turn_rate": float(np.mean(rates)),
            "rise_mm": 1000.0 * rise, "max_tilt_deg": sim.max_tilt, "wheel_speed_min": min(wheel),
            "wheel_speed_max": max(wheel),
            "unstable": bool(sim.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0)}


def tuning():
    """Tutorial 03: what each tuning step does. Each run starts 5 rad/s on both wheels (0.30 m/s)."""
    change = dataclasses.replace
    turn = diffdrive.wheel_speeds(0.0, 0.5)
    drives = {
        "upstream numbers: gain 100, limit 3 N m": change(TUNED, wheel_damping=100.0, wheel_armature=0.0),
        "gain 100, no limit": change(TUNED, wheel_damping=100.0, wheel_max_torque=0.0, wheel_armature=0.0),
        "gain 2, limit 3 N m, no armature": change(TUNED, wheel_armature=0.0),
        "lesson: gain 2, limit 3 N m, armature 0.0035": TUNED,
    }
    casters = {
        "caster friction 1 (as imported)": change(TUNED, caster_friction=1.0, caster_wins=False),
        "caster friction 0, no priority": change(TUNED, caster_wins=False),
        "caster friction 0 with priority (tuned)": TUNED,
    }
    result = {"ideal": {"distance_m": 3.0 * 5.0 * diffdrive.WHEEL_RADIUS, "turn_rate": 0.5},
              "wheel_drive": {name: drive_run(t, 5.0, 5.0) for name, t in drives.items()},
              "caster": {name: {"straight": drive_run(t, 5.0, 5.0), "turn": drive_run(t, *turn)}
                         for name, t in casters.items()},
              "tyre": {shape: drive_run(change(TUNED, wheel_collider=shape), *turn) for shape in ("cylinder", "sphere")},
              "upstream_claims": {"caster": "0.67 m instead of 0.87 m (isaac/03_tune_robot.py:115)",
                                  "tyre": "0.44 -> 0.50 rad/s for a 0.5 rad/s command (isaac/03_tune_robot.py:136)"}}
    hold = {}
    for name, tune in (("as imported", AS_IMPORTED), ("tuned", TUNED)):
        sim = LimeSim(tuning=tune)
        start = sim.arm()
        sim.step(120)
        moved = float(np.max(np.abs(sim.arm() - start)))
        sim.gripper(GRIPPER_OPEN)
        sim.step(120)
        hold[name] = {"arm_moved_rad": moved, "finger_m": sim.fingers()[0], "straight": drive_run(tune, 5.0, 5.0)}
    result["before_after"] = hold
    save("tuning", result)
    plt = pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    names = list(result["wheel_drive"])
    rise = [min(result["wheel_drive"][n]["rise_mm"], 1e4) for n in names]
    axes[0].barh(range(4), rise, color=[RED, RED, ORANGE, GREEN])
    axes[0].set_xscale("log")
    axes[0].set_yticks(range(4), ["gain 100\nlimit 3", "gain 100\nno limit", "gain 2, limit 3\nno armature", "lesson"])
    axes[0].set_xlabel("how far the base lifts off (mm)")
    axes[0].set_title("Wheel drive: a gain that fits PhysX throws the robot")
    labels = ["friction 1", "friction 0\nno priority", "friction 0\nwith priority"]
    axes[1].bar(range(3), [v["straight"]["distance_m"] for v in result["caster"].values()], color=[RED, RED, GREEN])
    axes[1].axhline(0.9, color="k", ls="--", lw=0.8)
    axes[1].set_xticks(range(3), labels)
    axes[1].set_ylabel("distance in 3 s (m), ideal 0.90")
    axes[1].set_title("Caster friction")
    axes[2].bar(range(2), [result["tyre"][s]["turn_rate"] for s in ("cylinder", "sphere")], color=[ORANGE, GREEN])
    axes[2].axhline(0.5, color="k", ls="--", lw=0.8)
    axes[2].set_xticks(range(2), ["cylinder tyre", "sphere tyre"])
    axes[2].set_ylabel("turn rate (rad/s), command 0.5")
    axes[2].set_title("Tyre shape")
    fig.tight_layout()
    fig.savefig(FIGURES / "02_tuning.png")
    plt.close(fig)
    return result


# ------------------------------------------------------------------------------------------- E3
def arm_motion():
    """Tutorial 04: a jump of the arm target against a smooth motion. How far does the base tilt?"""
    result, series = {}, {}
    for mode in ("jump", "smooth 1.5 s"):
        sim = LimeSim()
        sim.step(60)
        sim.max_tilt = 0.0
        sim.set_arm(arm.REACH) if mode == "jump" else sim.move_arm(arm.REACH, 1.5)
        rows, speed = [], 0.0
        for _ in range(180):
            sim.step()
            speed = max(speed, float(np.max(np.abs(sim.data.qvel[[sim.model.joint(j).dofadr[0] for j in sim_arm_joints()]]))))
            rows.append((sim.time - 1.0, sim.tilt()))
        result[mode] = {"max_tilt_deg": sim.max_tilt, "max_joint_speed": speed,
                        "end_error_rad": float(np.max(np.abs(sim.arm() - np.array(arm.REACH))))}
        series[mode] = np.array(rows)
    result["upstream_claim"] = "a jump tips the robot by up to 47 deg; the check asks for less than 2 deg (isaac/04_hello_robot.py:92, 147)"
    save("arm_motion", result)
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    for (mode, rows), color in zip(series.items(), (RED, GREEN)):
        ax.plot(rows[:, 0], rows[:, 1], color=color, label=f"{mode}: max {result[mode]['max_tilt_deg']:.2f} deg")
    ax.set_xlabel("time after the command (s)")
    ax.set_ylabel("tilt of the base (deg)")
    ax.set_title("The arm moves from HOME to REACH")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "03_arm_tilt.png")
    plt.close(fig)
    return result


def sim_arm_joints():
    from .model import ARM_JOINTS

    return ARM_JOINTS


# ------------------------------------------------------------------------------------- E4 and E6
def route_run():
    """One tour of the room at 0.2 m/s. Takes a scan 5 times each second and builds three maps."""
    sim = LimeSim(world=room.world_xml(objects=False))
    lime, recorder = Skills(sim), Recorder(sim)
    maps = {name: mapping.ScanMap() for name in ("fixed scan, true pose", "raw scan, true pose", "fixed scan, odometry")}
    count = [0]

    def on_tick(sim):
        count[0] += 1
        if count[0] % 4:
            return
        scan, pose, (ox, oy, oyaw) = sim.scan(), sim.lidar_pose(), sim.odom()
        offset = sim.model.site("base_scan").pos[0] + 0.0  # the lidar is this far in front of base_link
        maps["fixed scan, true pose"].add_scan(sensors.scan_fix(scan), pose)
        maps["raw scan, true pose"].add_scan(scan, pose, naive=True)
        maps["fixed scan, odometry"].add_scan(sensors.scan_fix(scan), (ox + offset * math.cos(oyaw), oy + offset * math.sin(oyaw), oyaw))

    sim.step(30)
    lime.follow_route(ROUTE, on_tick)
    return sim, recorder.array(), maps, count[0] // 4


def odometry():
    """Tutorials 04 and 07: wheel angles to a pose, against the true pose."""
    result = {"upstream_check": "0.6 m within 0.06 m, 90 deg within 8 deg (isaac/04_hello_robot.py:143-144)"}
    for name, tune in (("tuned", TUNED), ("caster friction 1", dataclasses.replace(TUNED, caster_friction=1.0, caster_wins=False))):
        sim = LimeSim(tuning=tune)
        sim.step(60)
        start_true, start_odom = sim.pose(), sim.odom()
        sim.cmd_vel(0.2, 0.0)
        sim.step(180)
        sim.cmd_vel(0.0, 0.0)
        sim.step(30)
        mid_true, mid_odom = sim.pose(), sim.odom()
        sim.cmd_vel(0.0, math.pi / 4.0)
        sim.step(120)
        sim.cmd_vel(0.0, 0.0)
        sim.step(30)
        end_true, end_odom = sim.pose(), sim.odom()
        result[name] = {
            "drive_true_m": math.hypot(mid_true[0] - start_true[0], mid_true[1] - start_true[1]),
            "drive_odom_m": math.hypot(mid_odom[0] - start_odom[0], mid_odom[1] - start_odom[1]),
            "turn_true_deg": math.degrees(diffdrive.wrap(end_true[2] - mid_true[2])),
            "turn_odom_deg": math.degrees(diffdrive.wrap(end_odom[2] - mid_odom[2]))}
    sim, rows, _maps, _scans = route_run()
    driven = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(rows[:, 1:3], axis=0).T))])
    error = np.hypot(rows[:, 1] - rows[:, 4], rows[:, 2] - rows[:, 5])
    yaw_error = np.degrees(np.abs((rows[:, 3] - rows[:, 6] + np.pi) % (2 * np.pi) - np.pi))
    result["tour"] = {"driven_m": driven[-1], "time_s": rows[-1, 0], "position_error_end_m": error[-1],
                      "position_error_max_m": error.max(), "yaw_error_end_deg": yaw_error[-1],
                      "error_share_of_distance": error[-1] / driven[-1]}
    save("odometry", result)
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    draw_room(axes[0])
    axes[0].plot(rows[:, 1], rows[:, 2], color=BLUE, lw=2.0, label="true path")
    axes[0].plot(rows[:, 4], rows[:, 5], color=ORANGE, lw=1.0, ls="--", label="path from the wheel angles")
    axes[0].legend(loc="center")
    axes[0].set_title(f"A tour of {driven[-1]:.1f} m")
    axes[1].plot(driven, 100.0 * error, color=ORANGE)
    axes[1].set_xlabel("distance driven (m)")
    axes[1].set_ylabel("position error of the odometry (cm)")
    axes[1].set_title(f"Error at the end: {100 * error[-1]:.1f} cm, {yaw_error[-1]:.1f} deg")
    fig.tight_layout()
    fig.savefig(FIGURES / "04_odometry.png")
    plt.close(fig)
    return result


def lidar_map():
    """Tutorials 09, 11 and 14: one scan, the rule for beams without return, and a map from many scans."""
    sim = LimeSim(world=room.world_xml(objects=False))
    sim.step(30)
    scan, pose = sim.scan(), sim.lidar_pose()
    fixed = sensors.scan_fix(scan)
    truth = room.occupancy()
    result = {"one_scan": {"beams": len(scan), "no_return": int((scan < 0).sum()), "nearest_m": float(fixed.min()),
                           "farthest_m": float(fixed[np.isfinite(fixed)].max())}}
    if room.UPSTREAM_MAP.exists():
        up_occ, up_free = room.read_pgm()
        precision, recall = mapping.compare_maps(truth, up_occ, up_free)
        result["box_map_against_upstream_map"] = {
            "cells": truth.size, "equal_cells": int((truth == up_occ).sum()), "occupied_boxes": int(truth.sum()),
            "occupied_upstream": int(up_occ.sum()), "only_in_boxes": int((truth & ~up_occ).sum()),
            "only_in_upstream": int((~truth & up_occ).sum()), "precision": precision, "recall": recall}
    _sim, rows, maps, scans = route_run()
    result["scans"] = scans
    for name, built in maps.items():
        precision, recall = mapping.compare_maps(built.occupied(), truth, ~truth)
        result[name] = {"occupied_cells": int(built.occupied().sum()), "precision": precision, "recall": recall}
    save("lidar_map", result)
    plt = pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    draw_room(axes[0])
    good, ghost = sensors.scan_points(fixed, pose), sensors.scan_points(np.where(scan < 0, scan, np.inf), pose, naive=True)
    axes[0].scatter(*good.T, s=3, color=BLUE, label="beam with return", zorder=4)
    axes[0].scatter(*ghost.T, s=6, color=RED, label="-1 read as a distance", zorder=4)
    axes[0].plot(pose[0], pose[1], "k^", zorder=5)
    axes[0].legend(loc="upper left", fontsize=7)
    axes[0].set_title(f"One scan: {result['one_scan']['no_return']} of 360 beams have no return")
    extent = (room.MAP_ORIGIN[0], room.MAP_ORIGIN[0] + room.MAP_SHAPE[1] * room.MAP_RESOLUTION,
              room.MAP_ORIGIN[1], room.MAP_ORIGIN[1] + room.MAP_SHAPE[0] * room.MAP_RESOLUTION)
    for ax, name in zip(axes[1:], ("fixed scan, true pose", "raw scan, true pose")):
        image = np.full(truth.shape, 0.6)
        image[maps[name].free()] = 1.0
        image[maps[name].occupied()] = 0.0
        ax.imshow(image, origin="lower", extent=extent, cmap="gray", vmin=0, vmax=1)
        ax.plot(rows[:, 1], rows[:, 2], color=BLUE, lw=0.8)
        ax.set_title(f"{name}: precision {result[name]['precision']:.2f}, recall {result[name]['recall']:.2f}")
        ax.set_xlabel("x (m)")
        ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "06_lidar_map.png")
    plt.close(fig)
    return result


# ------------------------------------------------------------------------------------------- E5
def camera():
    """Tutorials 08 and 10: from a depth pixel to a place on the floor, and how the view angle changes it."""
    sim = LimeSim(world=room.world_xml())
    sim.step(60)
    rgb, depth, body = sim.camera()
    K = sensors.intrinsics()
    result = {"K": K, "focal_px": K[0, 0], "objects": {}}
    points = sensors.unproject(depth, K, depth < 3.0)
    result["roundtrip_px"] = float(np.abs(sensors.project(points, K) - np.argwhere(depth < 3.0)[:, ::-1]).max())
    for name, spec in (("mug", room.MUG), ("bottle", room.BOTTLE), ("bowl", room.BOWL)):
        found = perception.locate(sim, name)
        center, radius = perception.round_object(found["points"], found["camera"])
        result["objects"][name] = {"pixels": found["pixels"], "error_m": float(np.hypot(center[0] - spec["x"], center[1] - spec["y"])),
                                   "radius_m": radius, "true_radius_m": spec["radius"]}
    sweep = []
    world = room.banana_xml("banana", 0.0, 0.0, 0.0)
    for angle in range(0, 91, 10):
        one = LimeSim(world=world, xy=(-0.45 * math.cos(math.radians(angle)), -0.45 * math.sin(math.radians(angle))),
                      yaw=math.radians(angle))
        one.step(30)
        found = perception.locate(one, "banana")
        center, yaw = perception.long_object(found["points"])
        true = np.mean([one.data.geom(f"banana_{k}").xpos[:2] for k in range(3)], axis=0)
        yaw_error = abs((math.degrees(yaw) + 90.0) % 180.0 - 90.0)
        sweep.append({"view_angle_deg": angle, "pixels": found["pixels"], "center_error_m": float(np.linalg.norm(center - true)),
                      "axis_error_deg": yaw_error})
        one.close()
    result["banana_view_sweep"] = sweep
    save("camera", result)
    plt = pyplot()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.0))
    axes[0].imshow(rgb)
    axes[0].set_title("color image, 640 x 480")
    axes[1].imshow(np.clip(depth, 0, 3.0), cmap="viridis")
    axes[1].set_title("depth (m), cut at 3 m")
    for ax in axes[:2]:
        ax.axis("off")
    rotation, position = sim.camera_frame()
    for name, color in (("mug", "#c53030"), ("banana", "#b7791f"), ("bowl", "#9b2c2c"), ("bottle", "#d69e2e")):
        found = perception.locate(sim, name)
        axes[2].scatter(found["points"][::4, 0], found["points"][::4, 1], s=2, color=color, label=name)
        axes[2].plot(*sim.body_position(name)[:2], "k+", ms=8)
    axes[2].plot(position[0], position[1], "k^")
    axes[2].set_aspect("equal")
    axes[2].legend(fontsize=7)
    axes[2].set_title("the pixels of each object on the floor (+ true center)")
    axes[2].set_xlabel("x (m)")
    axes[2].set_ylabel("y (m)")
    angles = [s["view_angle_deg"] for s in sweep]
    axes[3].plot(angles, [100 * s["center_error_m"] for s in sweep], "o-", color=BLUE, label="center error (cm)")
    axes[3].plot(angles, [s["axis_error_deg"] for s in sweep], "s-", color=ORANGE, label="axis error (deg)")
    axes[3].set_xlabel("angle between the view line and the banana (deg)")
    axes[3].set_title("banana seen from 0.45 m")
    axes[3].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "05_camera.png")
    plt.close(fig)
    sim.close()
    return result


# ------------------------------------------------------------------------------------------- E7
def navigate():
    """Tutorial 11: drive to (3.2, -1.8). A cone that is not in the map stands in the way."""
    goal, trails = (3.2, -1.8), {}
    result = {"goal": goal, "upstream_check": "within 0.25 m of the goal, cone not touched (isaac/11_nav2.py:109-116)"}
    for name, cone, lidar in (("no cone", False, True), ("cone, map only", True, False), ("cone, map and lidar", True, True)):
        sim = LimeSim(world=room.world_xml(objects=False, cone=cone))
        sim.step(30)
        nav = navigation.Navigator(sim, use_lidar=lidar)
        nav.set_goal(goal, 0.0)
        status, trail = "running", []
        while status == "running" and sim.time < 90.0:
            status = nav.tick()
            sim.step(NAV_TICK)
            trail.append(sim.pose()[:2])
        trail = np.array(trail)
        x, y, yaw = sim.pose()
        moved = float(np.linalg.norm(sim.body_position("cone")[:2] - [room.CONE["x"], room.CONE["y"]])) if cone else 0.0
        result[name] = {"status": status, "time_s": sim.time, "goal_error_m": math.hypot(x - goal[0], y - goal[1]),
                        "yaw_error_rad": abs(yaw), "driven_m": float(np.sum(np.hypot(*np.diff(trail, axis=0).T))),
                        "closest_to_cone_spot_m": float(np.min(np.hypot(trail[:, 0] - room.CONE["x"], trail[:, 1] - room.CONE["y"]))),
                        "cone_moved_m": moved, "plans": nav.replans, "max_tilt_deg": sim.max_tilt}
        trails[name] = (trail, nav)
    save("navigation", result)
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    nav = trails["cone, map and lidar"][1]
    extent = (room.MAP_ORIGIN[0], room.MAP_ORIGIN[0] + room.MAP_SHAPE[1] * room.MAP_RESOLUTION,
              room.MAP_ORIGIN[1], room.MAP_ORIGIN[1] + room.MAP_SHAPE[0] * room.MAP_RESOLUTION)
    axes[0].imshow(nav.costmap.cost, origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=1.3)
    axes[0].plot(*nav.plans[-1].T, color=BLUE, lw=1.2, label="path of the planner")
    axes[0].plot(*trails["cone, map and lidar"][0].T, color=GREEN, lw=1.5, label="path that the robot drove")
    axes[0].set_title("Cost map with the lidar points: dark = too near for the robot center")
    axes[0].legend(fontsize=7, loc="upper left")
    axes[0].grid(False)
    draw_room(axes[1], cone=True)
    for (name, (trail, _)), color in zip(trails.items(), (GRAY, RED, GREEN)):
        axes[1].plot(*trail.T, color=color, lw=1.5, label=f"{name}: cone moved {100 * result[name]['cone_moved_m']:.0f} cm")
    axes[1].plot(*goal, "k*", ms=10)
    axes[1].legend(fontsize=7, loc="upper left")
    axes[1].set_title("Three drives to the same goal")
    fig.tight_layout()
    fig.savefig(FIGURES / "07_navigation.png")
    plt.close(fig)
    return result


# ------------------------------------------------------------------------------------------- E8
def pick_place():
    """Tutorials 12 and 13: the reach of the arm, and the whole mission."""
    errors, reached, total = [], 0, 0
    for x in np.arange(0.06, 0.24, 0.01):
        for y in (-0.06, 0.0, 0.06):
            for z in (0.03, 0.10, 0.13, 0.15):
                total += 1
                q = arm.top_down_ik(float(x), y, z, 0.4)
                if q is None:
                    continue
                reached += 1
                position, rotation = arm.forward(q)
                errors.append((np.linalg.norm(position - [x, y, z]), abs(rotation[2, 2] + 1.0)))
    tracking = []
    sim = LimeSim()
    lime = Skills(sim)
    for x, y, z in ((0.16, 0.0, 0.10), (0.16, 0.0, 0.03), (0.12, 0.05, 0.15), (0.18, -0.04, 0.10)):
        lime.move_arm(arm.top_down_ik(x, y, z))
        foot, rot = sim.data.site_xpos[sim.foot_site], sim.data.site_xmat[sim.foot_site].reshape(3, 3)
        tracking.append(float(np.linalg.norm(rot.T @ (sim.site_position("end_effector_link") - foot) - [x, y, z])))
    result = {"ik": {"targets": total, "reached": reached, "position_error_max_m": float(np.max([e[0] for e in errors])),
                     "down_axis_error_max": float(np.max([e[1] for e in errors])),
                     "reach_m": {str(z): arm.reach_limits(z) for z in (0.03, 0.10, 0.13, 0.15)},
                     "simulated_arm_error_max_m": max(tracking)}}
    sim = LimeSim(world=room.world_xml())
    recorder = Recorder(sim, view=((-0.5, -1.6, 1.15), (0.85, 0.05, 0.1)), frame_every=40, size=(384, 288))
    snapshots, log = {}, []

    def note(text):
        log.append(text)
        for key in ("second look", "lifted", "released", "parked"):
            if key in text:
                snapshots[key] = sim.render((-0.5, -1.6, 1.15), (0.85, 0.05, 0.1), 480, 360)
        if "released" in text:
            recorder.view = None

    others = {name: sim.body_position(name).copy() for name in ("mug", "bottle")}
    t0 = time.time()
    run = mission.pick_and_place(sim, log=note)
    result["mission"] = {k: v for k, v in run.items() if k != "steps"}
    result["mission"]["steps"] = run["steps"]
    result["mission"]["wall_time_s"] = time.time() - t0
    rows = recorder.array()
    result["mission"]["max_tilt_deg"] = float(rows[:, 7].max())
    result["mission"]["max_tilt_time_s"] = float(rows[int(rows[:, 7].argmax()), 0])
    bowl_xy = np.array([room.BOWL["x"], room.BOWL["y"]])
    result["mission"]["end"] = {
        "banana_to_bowl_center_m": float(np.linalg.norm(sim.body_position("banana")[:2] - bowl_xy)),
        "moved_m": {name: float(np.linalg.norm(sim.body_position(name) - start)) for name, start in others.items()},
        "upstream_check": "banana within 0.07 m of the bowl center, park within 0.3 m, other objects moved less than "
                          "0.01 m (isaac/13_all_together.py:121-128)"}
    save("pick_place", result)
    recorder.save_gif(FIGURES / "08_pick_place.gif")
    plt = pyplot()
    fig = plt.figure(figsize=(12.5, 4.8))
    ax = fig.add_subplot(1, 3, 1)
    draw_room(ax, objects=True)
    ax.plot(rows[:, 1], rows[:, 2], color=BLUE, lw=1.5)
    for step in run["steps"]:
        k = int(np.argmin(np.abs(rows[:, 0] - step["t"])))
        ax.annotate(step["step"], rows[k, 1:3], fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax.plot(rows[k, 1], rows[k, 2], "o", color=BLUE, ms=3)
    ax.set_xlim(-0.4, 3.4)
    ax.set_ylim(-2.3, 1.0)
    ax.set_title(f"The mission from above: {run['time_s']:.0f} s")
    for index, key in enumerate(("second look", "lifted", "released", "parked")):
        if key in snapshots:
            ax = fig.add_subplot(2, 3, (2, 3, 5, 6)[index])
            ax.imshow(snapshots[key])
            ax.set_title(key, fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "08_pick_place.png")
    plt.close(fig)
    sim.close()
    return result


# ------------------------------------------------------------------------------------------- E9
def patrol():
    """Tutorial 15: the patrol tree. The battery interrupts the patrol once."""
    t0 = time.time()
    run = mission.patrol(log=lambda text: None)
    ticks = run.pop("ticks")
    run["wall_time_s"] = time.time() - t0
    changes, last = [], None
    for t, battery, active, x, y in ticks:
        if active != last:
            changes.append({"t": t, "battery": battery, "action": active, "x": x, "y": y})
            last = active
    run["action_changes"] = changes
    run["driven_m"] = float(np.sum(np.hypot(*np.diff(np.array([[t[3], t[4]] for t in ticks]), axis=0).T)))
    save("patrol", run)
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    draw_room(axes[0])
    colors = {"Go to the lookout": BLUE, "Look around": GRAY, "Go to the charger": RED, "Charge": ORANGE, "Go home": GREEN}
    data = np.array([(t[0], t[1], t[3], t[4]) for t in ticks])
    names = [t[2] for t in ticks]
    for name, color in colors.items():
        mask = np.array([n == name for n in names])
        axes[0].scatter(data[mask, 2], data[mask, 3], s=2, color=color, label=name)
        axes[1].fill_between(data[:, 0], 0, 100, where=mask, color=color, alpha=0.25, lw=0)
    for x, y, _ in mission.LOOKOUTS:
        axes[0].plot(x, y, "k*", ms=9)
    axes[0].plot(*mission.CHARGER[:2], "s", color=ORANGE, ms=8)
    axes[0].legend(fontsize=7, loc="center", markerscale=4)
    axes[0].set_title("Patrol: 4 lookouts (stars), the charger (square)")
    axes[1].plot(data[:, 0], data[:, 1], color="k")
    axes[1].axhline(mission.LOW, color=RED, ls="--", lw=0.8)
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("battery (%)")
    axes[1].set_title("The battery falls below 30 %: the tree drops the patrol and charges")
    fig.tight_layout()
    fig.savefig(FIGURES / "09_patrol.png")
    plt.close(fig)
    return run


EXPERIMENTS = {"model": model, "tuning": tuning, "arm_motion": arm_motion, "odometry": odometry, "camera": camera,
               "lidar_map": lidar_map, "navigation": navigate, "pick_place": pick_place, "patrol": patrol}


def main(argv=None):
    names = (argv if argv is not None else sys.argv[1:]) or list(EXPERIMENTS)
    for name in names:
        t0 = time.time()
        EXPERIMENTS[name]()
        print(f"{name}: results/{name}.json written in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
