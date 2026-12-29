# SPDX-License-Identifier: Apache-2.0
"""Four measurements on a headless Project AirSim. Each one writes results/<name>.json.

    python -m integrations.project_airsim.experiments physics     # our NumPy step against the simulator
    python -m integrations.project_airsim.experiments clock       # simulated seconds per real second
    python -m integrations.project_airsim.experiments noise       # sensor noise against the configuration
    python -m integrations.project_airsim.experiments camera      # depth image against the known height (GPU)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from .physics import Drone as Twin
from .session import ROTORS, STEP_NS, Simulator, drone_config, look_down, step

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
HOME_ALTITUDE = 122.0            # m above sea level, home-geo-point of the upstream example scene
DT = STEP_NS * 1e-9


def save(name: str, data: dict) -> dict:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n")
    print(json.dumps({k: v for k, v in data.items() if not isinstance(v, (list, dict))}, indent=1))
    return data


# 1. physics ------------------------------------------------------------------------------------

def flight_plan(hover: float, seconds: float = 10.0) -> np.ndarray:
    """Open-loop rotor signals (steps x 4 rotors: front left, front right, rear left, rear right).

    Short pushes in roll, pitch and yaw, each followed by the opposite push, on top of a climb.
    No controller corrects anything, so every error of our physics stays visible until the end.
    """
    n = round(seconds / DT)
    t = np.arange(n) * DT
    push = lambda start, width: ((t >= start) & (t < start + width)) * 1.0 - ((t >= start + width) & (t < start + 2 * width))
    roll = 0.10 * push(1.0, 0.10) - 0.10 * push(3.0, 0.15)
    pitch = 0.10 * push(2.0, 0.12) - 0.08 * push(5.0, 0.20)
    yaw = 0.30 * push(4.0, 0.60)
    lift = 1.0 + 0.25 * (t < 1.0) - 0.15 * ((t > 6.0) & (t < 7.0)) + 0.10 * np.sin(2 * np.pi * 0.7 * t)
    signs = np.array([[1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]])     # roll, pitch, yaw per rotor
    mix = lift[:, None] + np.stack([roll, pitch, yaw], 1) @ signs.T
    return np.clip(hover * mix, 0, 1)


def fly_simulator(signals: np.ndarray, start, kind: str = "runtime", gpu: int = 0) -> dict:
    log = {"position": [], "orientation": [], "linear_velocity": [], "angular_velocity": []}
    with Simulator(kind, gpu) as sim:
        world, drone = sim.load(drone_config("manual"), xyz=start)
        for row in signals:
            drone.set_control_signals(dict(zip(ROTORS, map(float, row))))
            state = step(world, drone)
            parts = (state["pose"]["position"], state["pose"]["orientation"], state["twist"]["linear"], state["twist"]["angular"])
            for k, part in zip(log, parts):
                log[k].append([part[a] for a in ("wxyz" if k == "orientation" else "xyz")])
    return {k: np.array(v) for k, v in log.items()}


def fly_twin(signals: np.ndarray, start, **options) -> dict:
    config = drone_config("manual")
    twin = Twin(config, start, HOME_ALTITUDE, DT, **options)
    order = [ROTORS.index(n) for n in twin.names]
    log = {"position": [], "orientation": [], "linear_velocity": [], "angular_velocity": []}
    for row in signals:
        twin.step(row[order])
        for k, v in zip(log, (twin.position, twin.quat, twin.velocity, twin.rate)):
            log[k].append(v.copy())
    return {k: np.array(v) for k, v in log.items()}


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in degrees between two attitudes, row by row."""
    w1, v1, w2, v2 = a[:, :1], a[:, 1:], b[:, :1], b[:, 1:]
    vector = w1 * v2 - w2 * v1 - np.cross(v1, v2)        # arcsin of this part stays exact near zero
    return np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(vector, axis=1), 0, 1)))


def physics(seconds: float = 10.0) -> dict:
    start = (0.0, 0.0, -120.0)
    hover = Twin(drone_config("manual"), start, HOME_ALTITUDE + 120, DT).hover_signal()
    signals = flight_plan(hover, seconds)
    real = fly_simulator(signals, start)
    variants = {"full model": {}, "mass of the frame only (release 1.1.0)": {"mass_of": "frame"}, "attitude not one step old": {"stale_attitude": False}, "no drag": {"drag": False}}
    out = {"seconds": seconds, "steps": len(signals), "step_ms": DT * 1e3, "hover_signal": hover, "variants": {}}
    out["path_m"] = float(np.linalg.norm(np.diff(real["position"], axis=0), axis=1).sum())
    out["top_speed_m_s"] = float(np.linalg.norm(real["linear_velocity"], axis=1).max())
    curves = {}
    for name, options in variants.items():
        ours = fly_twin(signals, start, **options)
        error = np.linalg.norm(ours["position"] - real["position"], axis=1)
        turn = angle_between(ours["orientation"], real["orientation"])
        out["variants"][name] = {"position_error_end_m": float(error[-1]), "position_error_max_m": float(error.max()),
                                 "attitude_error_max_deg": float(turn.max())}
        curves[name] = [round(float(v), 6) for v in error[::20]]
    out["curve_time_s"] = [round(i * DT, 3) for i in range(0, len(signals), 20)]
    out["curves_position_error_m"] = curves
    out["path_xyz_m"] = np.round(real["position"][::20], 4).tolist()
    return save("physics", out)


# 2. clock --------------------------------------------------------------------------------------

def clock(seconds: float = 3.0) -> dict:
    """How fast simulated time runs, and how much simulated time one request from Python costs."""
    cases = [("steppable, 3 ms per step", dict(clock="steppable")),
             ("steppable, 0.3 ms per step", dict(clock="steppable", period_ns=300_000)),
             *((f"engine-driven, {n} drone{'s' * (n > 1)}", dict(clock="engine-driven", drones=n)) for n in (1, 2, 4, 8, 16))]
    rows = []
    with Simulator("runtime") as sim:
        for name, scene in cases:
            world, drone = sim.load(paused=False, **scene)
            time.sleep(0.5)
            real, simulated = time.perf_counter(), world.get_sim_time()
            time.sleep(seconds)
            speed = (world.get_sim_time() - simulated) * 1e-9 / (time.perf_counter() - real)
            trips = []
            for _ in range(300):
                began = time.perf_counter()
                drone.get_ground_truth_pose()
                trips.append(time.perf_counter() - began)
            trip = float(np.median(trips)) * 1e3
            rows.append({"case": name, "speed_x_real_time": speed, "request_ms": trip, "request_simulated_ms": trip * speed})
            print(f"  {name:30s} {speed:7.1f} x real time, one request {trip:.2f} ms = {trip * speed:.0f} simulated ms")
    return save("clock", {"real_seconds_per_case": seconds, "cases": rows})


# 3. noise --------------------------------------------------------------------------------------

def record(simulated_seconds: float, real_limit: float = 90.0) -> dict:
    """Drone at rest on the ground, engine-driven clock: every IMU and barometer sample by time stamp."""
    imu, baro = [], []
    axes = "xyz"
    with Simulator("runtime") as sim:
        world, drone = sim.load(xyz=(0, 0, 0), clock="engine-driven", paused=False)
        time.sleep(0.5)                                       # the drone settles on the ground
        sim.client.subscribe(drone.sensors["IMU1"]["imu_kinematics"], lambda _, m: imu.append(
            (m["time_stamp"], *(m["linear_acceleration"][a] for a in axes), *(m["angular_velocity"][a] for a in axes))))
        sim.client.subscribe(drone.sensors["Barometer"]["barometer"],
                             lambda _, m: baro.append((m["time_stamp"], m["pressure"], m["altitude"])))
        end = time.time() + real_limit
        while time.time() < end and (len(imu) < 2 or imu[-1][0] - imu[0][0] < simulated_seconds * 1e9):
            time.sleep(0.05)
    return {"imu": np.array(imu), "baro": np.array(baro)}


def on_grid(samples: np.ndarray) -> tuple[np.ndarray, int]:
    """One row per step. A lost sample repeats the row before it. Returns the rows and the number lost."""
    index = np.round((samples[:, 0] - samples[0, 0]) / STEP_NS).astype(int)
    source = np.full(index[-1] + 1, -1)
    source[index] = np.arange(len(index))
    lost = int((source < 0).sum())
    return samples[np.maximum.accumulate(source)][:, 1:], lost


def allan_deviation(x: np.ndarray, sizes) -> np.ndarray:
    """Spread between neighboring window means, for each window size (overlapping estimate).

    White noise falls with 1/sqrt(window). The value at a window of 1 s is the random-walk number
    of a data sheet, so a recorded sensor can be compared with its configuration directly.
    """
    total = np.concatenate([[0.0], np.cumsum(x - x.mean())])
    out = []
    for m in sizes:
        mean = (total[m:] - total[:-m]) / m
        out.append(np.sqrt(0.5 * np.mean((mean[m:] - mean[:-m]) ** 2)))
    return np.array(out)


def drift_spread(sigma: float, tau: float, seconds: float, factor: str) -> float:
    """Standard deviation of a first-order Gauss-Markov drift after `seconds`, started at zero.

    x <- a x + g sigma w, with a = exp(-dt/tau) and w a standard normal number. The textbook gain is
    g = sqrt(1 - a^2), which keeps the spread at sigma. The simulator uses g = 1 - a.
    """
    a = np.exp(-DT / tau)
    gain = np.sqrt(1 - a * a) if factor == "textbook" else 1 - a
    return float(sigma * gain * np.sqrt((1 - a ** (2 * seconds / DT)) / (1 - a * a)))


def noise(simulated_seconds: float = 3600.0) -> dict:
    sensors = {s["id"]: s for s in drone_config()["sensors"]}
    data, again = record(simulated_seconds), record(20.0)
    imu, lost = on_grid(data["imu"])
    baro, _ = on_grid(data["baro"])
    sizes = np.unique(np.round(np.logspace(0, np.log10(len(imu) / 9), 30)).astype(int))
    out = {"simulated_seconds": len(imu) * DT, "imu_samples": len(data["imu"]), "imu_samples_lost": lost}

    walks = {"accelerometer": (imu[:, 0], sensors["IMU1"]["accelerometer"]["velocity-random-walk"]),
             "gyroscope": (imu[:, 3], sensors["IMU1"]["gyroscope"]["angle-random-walk"])}
    second = round(1 / DT)
    for name, (x, configured) in walks.items():
        curve = allan_deviation(x, sizes)
        out[name] = {"configured_random_walk": configured, "sample_std": float(x[:second * 100].std()),
                     "expected_sample_std": configured / np.sqrt(DT),
                     "measured_random_walk": float(allan_deviation(x, [second])[0] * np.sqrt(second * DT)),
                     "allan_s": np.round(sizes * DT, 4).tolist(), "allan": [float(f"{v:.5g}") for v in curve]}

    sigma, tau = 0.0365 / 20, 3600.0                         # defaults in core_sim/sensors/barometer.hpp
    pressure, minute = baro[:, 0], round(60 / DT)
    means = pressure[: len(pressure) // minute * minute].reshape(-1, minute).mean(1)
    metres = 1 / (1.2126 * 9.80665)                           # m per Pa at 122 m
    level = float(pressure.mean())
    out["barometer"] = {
        "configured_noise_pa": 2.7, "measured_noise_pa": float(np.std(np.diff(pressure[:200_000])) / np.sqrt(2)),
        "noise_m": float(np.std(np.diff(pressure[:200_000])) / np.sqrt(2) * metres),
        "drift_measured_m": float(np.ptp(means) * metres),
        "drift_expected_textbook_m": drift_spread(sigma, tau, len(pressure) * DT, "textbook") * level * metres,
        "drift_expected_simulator_m": drift_spread(sigma, tau, len(pressure) * DT, "simulator") * level * metres,
        "minute_means_m": np.round((means[0] - means) * metres, 5).tolist()}

    # the same scene a second time: equal time stamps must carry equal noise if the seed is fixed
    _, i, j = np.intersect1d(data["imu"][:, 0], again["imu"][:, 0], return_indices=True)
    out["repeat_shared_samples"] = len(i)
    out["repeat_identical_samples"] = int(np.all(data["imu"][i] == again["imu"][j], axis=1).sum())
    return save("noise", out)


# 4. camera -------------------------------------------------------------------------------------

FLOOR_Z = -2.5                   # top of the box under the start point of Blocks (NED, so 2.5 m high)
HEIGHTS = (0.7, 1.9, 2.3, 5.3, 10.7, 21.3, 42.1, 63.7, 80.3, 99.7)   # uneven on purpose: round numbers hide rounding


def static_depth(sim) -> dict:
    """Hold the camera at known heights above a flat box and read planar depth and range."""
    from projectairsim.types import Pose
    from projectairsim.utils import unpack_image

    robot = look_down(images=(1, 2))
    robot["physics-type"] = "non-physics"                     # the pose is set, nothing falls
    world, drone = sim.load(robot, xyz=(0, 0, FLOOR_Z - 1), paused=False)
    newest = {}
    for name in ("depth_planar_camera", "depth_camera"):
        sim.client.subscribe(drone.sensors["DownCamera"][name], lambda _, m, name=name: newest.update({name: m}))
    rows = []
    for height in HEIGHTS:
        drone.set_pose(Pose({"translation": {"x": 0, "y": 0, "z": FLOOR_Z - height},
                             "rotation": {"w": 1, "x": 0, "y": 0, "z": 0}, "frame_id": "DEFAULT_ID"}))
        time.sleep(1.0)                                       # several frames, so no image from before the jump
        planar, ranged = (unpack_image(newest[n]).astype(float) for n in ("depth_planar_camera", "depth_camera"))
        h, w = planar.shape
        focal = w / 2                                         # 90 degrees across the width
        u, v = np.meshgrid((np.arange(w) + 0.5 - w / 2) / focal, (np.arange(h) + 0.5 - h / 2) / focal)
        known = np.isfinite(planar) & np.isfinite(ranged) & (ranged > 0)
        row = {"height_m": height, "planar_center_m": float(planar[h // 2, w // 2]),
               "range_zero_share": float(np.mean(ranged == 0)), "range_largest_m": float(ranged[np.isfinite(ranged)].max())}
        if known.any():                                       # range = planar depth * sqrt(1 + u^2 + v^2)
            ratio = ranged[known] / (planar[known] * np.sqrt(1 + u ** 2 + v ** 2)[known])
            row["range_over_geometry_p99_error"] = float(np.quantile(np.abs(ratio - 1), 0.99))
        rows.append(row)
        print(f"  height {height:5.1f} m, planar depth {rows[-1]['planar_center_m']:8.3f} m")
    return {"rows": rows}


def climbing_depth(sim, size, speed: float, seconds: float = 4.0) -> dict:
    """Climb at constant speed. Compare each depth image with the height that its own label states."""
    import asyncio

    from projectairsim.utils import unpack_image

    world, drone = sim.load(look_down(images=(1,), size=size), xyz=(0, 0, FLOOR_Z - 3), paused=False)
    frames = []

    def keep(_, m):
        depth = unpack_image(m)
        frames.append((m["time_stamp"] * 1e-9, FLOOR_Z - m["pos_z"], float(depth[depth.shape[0] // 2, depth.shape[1] // 2])))

    async def climb():
        drone.enable_api_control()
        drone.arm()
        await (await drone.move_by_velocity_async(0, 0, -speed, seconds))

    sim.client.subscribe(drone.sensors["DownCamera"]["depth_planar_camera"], keep)
    asyncio.run(climb())
    sim.client.unsubscribe(drone.sensors["DownCamera"]["depth_planar_camera"])
    stamp, label, depth = np.array(frames).T
    steady = np.arange(len(stamp)) > len(stamp) // 2          # the second half: the speed is constant
    steady[0] = False
    rate = np.polyfit(stamp[steady], label[steady], 1)[0]
    before = np.roll(label, 1)                                # label of the frame before
    return {"width": size[0], "height": size[1], "commanded_speed_m_s": speed, "climb_rate_m_s": float(rate),
            "frames": len(stamp), "frame_interval_ms": float(np.mean(np.diff(stamp)[steady[1:]]) * 1e3),
            "lag_ms": float(np.mean((label - depth)[steady]) / rate * 1e3),
            "error_own_label_m": float(np.sqrt(np.mean((label - depth)[steady] ** 2))),
            "error_label_before_m": float(np.sqrt(np.mean((before - depth)[steady] ** 2)))}


def camera(gpu: int = 0, load: str = "idle GPU") -> dict:
    """`load` names the state of the GPU. Runs with different names stay side by side in the result file."""
    with Simulator("blocks", gpu) as sim:
        still = static_depth(sim)
        moving = [climbing_depth(sim, size, speed) for size in ((400, 225), (1920, 1080), (3840, 2160)) for speed in (2.0, 5.0)]
    for row in moving:
        print(f"  {row['width']}x{row['height']} at {row['climb_rate_m_s']:.1f} m/s: a frame every {row['frame_interval_ms']:.0f} ms, "
              f"lag {row['lag_ms']:.0f} ms, error {row['error_own_label_m']:.3f} m, with the label before {row['error_label_before_m']:.3f} m")
    error = [abs(r["planar_center_m"] - r["height_m"]) / r["height_m"] for r in still["rows"]]
    path = RESULTS / "camera.json"
    older = json.loads(path.read_text())["climb"] if path.is_file() else {}
    limit = max(r["range_largest_m"] for r in still["rows"] if r["range_zero_share"] > 0)
    return save("camera", {"static_largest_error_percent": 100 * max(error), "range_image_zero_beyond_m": limit,
                           "static": still["rows"], "climb": {**older, load: moving}})


EXPERIMENTS = {"physics": physics, "clock": clock, "noise": noise, "camera": camera}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=[*EXPERIMENTS, "all"])
    parser.add_argument("--gpu", type=int, default=0, help="graphics adapter for the camera experiment")
    parser.add_argument("--load", default="idle GPU", help="name of the GPU state, for example 'busy GPU'")
    args = parser.parse_args()
    for name, run in EXPERIMENTS.items():
        if args.name in (name, "all"):
            print(f"== {name}")
            began = time.time()
            run(args.gpu, args.load) if name == "camera" else run()
            print(f"   {time.time() - began:.1f} s")


if __name__ == "__main__":
    main()
