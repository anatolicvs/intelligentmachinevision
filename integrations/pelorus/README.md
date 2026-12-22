# Lesson: Pelorus, LiDAR-Inertial Odometry in a Browser Tab (`integrations/pelorus/`)

Source: [`uos/pelorus`](https://github.com/uos/pelorus/tree/a660b4f8339bb250d244664a448e1722d6471a7f), commit `a660b4f` (2026-12-18), MIT or Apache-2.0, in the submodule `third_party/pelorus`.
Paper: Sieh and Porrmann, "Pelorus: Resource-Aware Lidar-Inertial Odometry", [arXiv 2611.22850](https://arxiv.org/abs/2611.22850).
The file [`results.json`](results.json) holds each measured number of this page.

## Overview

A laser scanner sees the walls around a robot ten times each second.
A motion sensor (IMU) feels each turn and each push, 200 times each second here.
Pelorus joins the two and answers one question: where is the robot now?
This is LiDAR-inertial odometry (LIO).

The authors wrote Pelorus in Rust. The same code runs on a robot computer and in a web page.
In the page nothing leaves your computer: the tab reads the recording and does the odometry itself.

| Question | Answer |
|---|---|
| What do you learn? | How a map with a fixed size gives a pose, and how to measure the error of that pose. |
| What do you need first? | The idea of a rotation. The lesson [`integrations/plain_slam/`](../plain_slam/README.md) helps. |
| How good is it on our 132 m loop? | 4.7 cm absolute error, mean of 5 noise seeds. |
| Is the browser less exact than the native run? | No. Both have 4.5 cm on the same 40 s. |

| Word | Meaning |
|---|---|
| Scan | All laser points of one turn of the scanner, 0.1 s here. |
| Deskew | Move each point to the end of its scan, because the robot moves during the turn. |
| Cell | One small cube of the map. It stores the mean and the spread of its points. |
| Capacity | The largest number of cells that the map keeps. |
| ATE | Absolute trajectory error: the typical distance to the true path after one alignment. |
| RPE | Relative pose error: the error of the motion over 1 s. It shows drift. |
| Bag | A recording of sensor messages. The file type is MCAP. |
| WebAssembly | A compact program format that a browser runs. |

![The Pelorus page after our simulated bag: numbers and log on the left, the map and the path on the right](assets/browser_sim_loop.png)

*Read the left side for the pose and the time for each scan. The thin line on the right is the path.*

## Core Architecture

<p align="center">
  <img src="assets/flow_int-pelorus-paths.png" width="770" alt="The simulated rig writes one bag with scans, IMU data and the true pose. The upper branch compiles Pelorus to WebAssembly and runs it in a browser tab. The lower branch runs the Python wheel and our own filter on the CPU. Both branches end in the same metrics, which write results.json.">
</p>

*Read from left to right: one bag feeds the browser branch and the native branch.*

One scan passes five steps:

| Step | What happens | What goes wrong without it |
|---|---|---|
| 1. Predict | The IMU moves the last pose to the end of the scan. | The match starts too far away in a fast turn. |
| 2. Deskew | Each point moves to the end of the scan. | Straight walls bend. |
| 3. Match | Each point looks for a flat patch in the map, first in small cells, then in larger ones. | A thin scan finds no plane in small cells. |
| 4. Correct | A filter moves the pose until the points lie on the patches. | The IMU error grows with time. |
| 5. Update | New points blend into the cells. If the map is full, the least useful cells go. | The memory grows with the distance. |

The score for step 5 is the age of a cell divided by its number of points. The highest score goes first.
A cell with many points is a well-known wall. It survives a short time out of view.

## Prerequisites

| Need | For |
|---|---|
| `git submodule update --init third_party/pelorus` | The source |
| `clang` with the wasm32 target | The browser build |
| Chrome, Edge or Firefox | The page |
| `uv` | The Python environment |
| About 7 GB in `$PELORUS_HOME` | Rust, build files, demo bags (438 MB), simulated bags (455 MB for each seed) |

`PELORUS_HOME` defaults to `$IMV_DATA/pelorus`. No step needs administrator rights.

## Quickstart

Run each command from the repository root.

1. Build the page, fetch the demo bags and serve the page.

```bash
integrations/pelorus/serve_web.sh 8000
```

The first build compiled in 2 min 15 s here. The last line of the output is `Pelorus demo: http://localhost:8000/`.

2. Open that address. On a remote computer, forward the port first: `ssh -L 8000:localhost:8000 HOST`.
3. Click `Run` next to `sbb1`. A map of a railway line grows on the right side.

To run our simulated loop in the page:

1. Make the bag. This needs the pixi environment `ros`.

```bash
export PELORUS_HOME="${PELORUS_HOME:-$IMV_DATA/pelorus}"
pixi run --frozen -e ros python -m integrations.plain_slam.make_bag --out "$PELORUS_HOME/bags/base_seed0" --seed 0
```

2. Load the `.mcap` file of that folder with `Choose an MCAP file`.
3. Paste the text of [`configs/sim_loop.rl`](configs/sim_loop.rl) into the field `Configuration`.
4. Click `Start the replay`.

To repeat the measurements:

1. Make the environment.

```bash
export PELORUS_HOME="${PELORUS_HOME:-$IMV_DATA/pelorus}"
uv venv --python 3.12 "$PELORUS_HOME/venv"
uv pip install --python "$PELORUS_HOME/venv/bin/python" "pelorus[all]==0.3.0" mcap-ros2-support matplotlib pytest
```

2. Make the bags `base_seed1` to `base_seed4` with the command above and `--seed 1` to `--seed 4`.
3. Run both methods on the 5 bags. This took 3 min 16 s on a busy computer.

```bash
export PELORUS_HOME="${PELORUS_HOME:-$IMV_DATA/pelorus}"
"$PELORUS_HOME/venv/bin/python" -m integrations.pelorus.benchmark all
```

The last two lines are:

```text
pelorus: ATE 0.0474 +- 0.0014 m, 34.3 ms
filter: ATE 0.0329 +- 0.0003 m, 149.0 ms
```

The times change with the load of your computer. The errors do not.

### Published files

| Repository | Content | Size |
|---|---|---|
| [`simulated-lidar-imu-loops`](https://huggingface.co/datasets/anatolicvs/simulated-lidar-imu-loops/tree/48f4e784bfd1a07ae7db8bf512013d7e5ccdc785) | The 5 bags of the benchmark, with the true path | 2.3 GB |

Each link points to one fixed commit. Download it, then check the SHA-256 of each file:

```bash
hf download anatolicvs/simulated-lidar-imu-loops --repo-type dataset --revision 48f4e784bfd1a07ae7db8bf512013d7e5ccdc785 \
  --local-dir simulated_lidar_imu_loops
pixi run --frozen -e publish python tools/hf_backup.py verify simulated_lidar_imu_loops
```

The check prints the number of files and `0 problems`.

## API/Interface

| File | Purpose |
|---|---|
| [`build_web.sh`](build_web.sh) | Builds the page into `$PELORUS_HOME/site`. It writes nothing into the submodule. |
| [`fetch_demo.sh`](fetch_demo.sh) | Downloads six public demo bags and checks their SHA-256. |
| [`serve_web.sh`](serve_web.sh), [`serve.py`](serve.py) | Serve the page on this computer only. |
| [`web_proof.py`](web_proof.py) | Runs a bag in headless Chrome. It writes a picture and all reported poses. |
| [`benchmark.py`](benchmark.py) | `all`, `run`, `report`, `web` (score of the browser run), `time` (one run at a time). |
| [`figures.py`](figures.py) | The error figure of this page. |
| [`configs/sim_loop.rl`](configs/sim_loop.rl) | Topics, gravity and sensor positions of the simulated rig. |

Three settings of the configuration decide most of the result:

| Setting | Effect |
|---|---|
| `lidar.vendor` | It fixes how Pelorus reads the time of each point. The simulated cloud has the `Hesai` layout. |
| `imu.from_lidar_transform` | The distance between the two sensors. Here: 10 cm forward and 15 cm up. |
| `imu.gravity` | The simulated IMU uses 9.79 m/s², not the default 9.81 m/s². |

The page needs no special server headers, so a static web host can serve the folder `$PELORUS_HOME/site`.
The demo bags have their own licenses (GrandTour MIT, Oxford Spires CC BY-NC-SA 4.0, HeLiPR not stated).
Check them before you copy the bags to a public host.

## Verification

### Error against the true path

All methods get the same 5 bags: 1127 scans on a 132 m path, 1 cm range noise.
The value after ± is the half width of the 95 % interval over the 5 seeds.

| Method | ATE | RPE over 1 s | Source |
|---|---|---|---|
| Pelorus 0.3.0, CPU | 4.7 ± 0.1 cm | 19.4 ± 0.3 mm | [`results.json`](results.json) |
| Our filter ([`fundamentals/lidar_inertial_odometry/`](../../fundamentals/lidar_inertial_odometry/README.md)) | 3.3 ± 0.1 cm | 12.2 ± 0.2 mm | [`results.json`](results.json) |
| plain_slam, odometry only | 5.2 ± 0.9 cm | 9.1 ± 0.5 mm | [`plain_slam_results.json`](../plain_slam/figures/plain_slam_results.json) |

![Left: the true path and both estimates lie on top of each other. Right: the error of Pelorus moves between 0 and 10 cm, the error of our filter between 0 and 7 cm](assets/paths_and_error.png)

*Read the right plot for the difference: the left plot is too coarse to show centimetres. Both show seed 0.*

What the numbers say:

- Pelorus and plain_slam have nearly the same absolute error here. Their intervals overlap.
- Our filter is the most exact by ATE. This world is one small hall with flat walls.
- plain_slam has the smallest error over 1 s.
- The loop is one simulated world. It does not rank the methods on real data. The paper does that on five public sequences.

### Time for each scan

| Run | Result | Condition |
|---|---|---|
| Pelorus, native, 3 threads | 6.2 to 7.2 ms | 3 repeats, one run at a time, other programs on the computer |
| Browser, our 40 s bag | 40 s of data in 15.0 s | One CPU thread, headless Chrome |
| Browser, demo `sbb1` | 30 s of data in 36.3 s | One CPU thread, headless Chrome |

A scan comes every 100 ms. So our bag runs faster than real time in the tab, and `sbb1` a little slower.
The `sbb1` scans hold more points. On a computer with a graphics card, the page can use WebGPU for the plane search. We did not measure that.

### The browser against the native run

| Run over the first 40 s of seed 0 | Poses | ATE | RPE over 1 s |
|---|---|---|---|
| Browser tab | 395 | 4.49 cm | 19.2 mm |
| Native run | 395 | 4.51 cm | 19.6 mm |

The browser bag stores the points at 1 mm precision, so the two results are close and not equal.

### Tests

```bash
export PELORUS_HOME="${PELORUS_HOME:-$IMV_DATA/pelorus}"
"$PELORUS_HOME/venv/bin/python" -m pytest -q integrations/pelorus
```

Expected: `11 passed`. Two tests skip without the wheel or without a browser run.

To repeat the browser check, start `serve_web.sh 8000`. Then run this in an environment with Playwright:

```bash
export PELORUS_HOME="${PELORUS_HOME:-$IMV_DATA/pelorus}"
python integrations/pelorus/web_proof.py http://localhost:8000/ "$PELORUS_HOME/proof" --demo sbb1
```

The line that it prints has `"errors": []` and `"console_errors": []`.

### Limits

- The demo bags hold no true path. We checked that `sbb1` runs to the end, not its error.
- We ran the CPU code only, not CUDA or WebGPU.
- Pelorus has no loop closure. On long drives its error grows (45 m after 14.6 km in Table I of the paper).

### Exercises

1. Set `imu.gravity` to 9.81 in a copy of the configuration. Predict first: does the height drift?
2. Set `registration.map.capacity` to 5000. Watch the map in the page while the robot starts its second lap.
3. Explain to a friend why a cell with many points may stay longer than a new one.
