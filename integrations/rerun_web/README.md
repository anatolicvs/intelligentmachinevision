# SO-101 Episodes in the Rerun Web Viewer: Recordings, an Episode Page and Four Ways to Put a Robot Arm in a Browser

This lesson turns SO-101 episodes from MuJoCo into Rerun recordings that any browser can open.
Each recording holds the arm meshes and the exact MuJoCo pose of each body at each step.
It also holds the cube, the two goals, the instruction, the joint and action curves, both cameras and the outcome.
The PPO expert and three Nemotron-VLA checkpoints of [`vla/nemotron_vla/`](../../vla/nemotron_vla/) drive the arm.
Two ways to show the recordings run here and pass a headless-browser check.
Option A is a link to the hosted viewer. Option B is our own page: an episode list around the viewer package.
Section 4 compares these with live streaming (option C) and a simulator in the browser (option D).

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Viewer | Rerun web viewer 0.37.1: `app.rerun.io/version/0.37.1` (option A), npm `@rerun-io/web-viewer` 0.37.1 (option B) |
| Writer | `rerun-sdk` 0.37.1, pinned in [`pins.txt`](pins.txt). The `.rrd` version and the viewer version are equal |
| Upstream source | `rerun-io/rerun` at tag `0.37.1` (commit `99d2315`), a plain clone in `third_party/rerun_0.37.1`, MIT or Apache-2.0 |
| Simulator | `SO101PickCube` of MuJoCo Playground `997cf26`, CPU MuJoCo, through `so101_sim.Scene` of the Nemotron-VLA lesson |
| Robot model | MuJoCo Menagerie `robotstudio_so101` (`526cc49`), Apache-2.0: the visual meshes of the MJCF |
| Episodes | 11: the expert (2), `so101_state_centered` (4), `so101_state` (3), `so101_vision` (2) |
| Size | 4.19 MB to 4.52 MB for each recording of 300 control steps (6 s). 47.8 MB for all 11 |
| Load time | 11.0 s to 16.8 s until the last step is in the viewer (headless Chrome, software rendering, section 9.2) |
| Results | [`results/episodes.json`](results/episodes.json), [`results/browser_checks.json`](results/browser_checks.json), screenshots in [`results/`](results/) |

What the runs measured:

| Question | Answer |
|---|---|
| Does the hosted viewer open our file from another origin? | Yes. `app.rerun.io/version/0.37.1/?url=...` loads it when the file server sends `Access-Control-Allow-Origin: *` |
| Does Hugging Face send that header? | Yes. The resolve URL answers 302 with the request origin, the CDN answers 200 with `*` (section 3.4) |
| Does our own page with the npm package work? | Yes, with one fix: an import map for `import("./re_viewer")` (section 3.5) |
| Do the recordings show the exact simulation? | Yes for the poses: a test rebuilds each geom pose from our transforms and gets `MjData.geom_xpos` and `geom_xmat` (atol 1e-6) |
| Do the episodes repeat the outcomes of the lesson's evaluation? | 10 of 11. `so101_vision`, goal right, seed 10011 succeeds in the evaluation (H200) and goes left here (L40S) |
| Does a VLA episode repeat in a second job? | 8 of 9 bit for bit. One differs by up to 4.6 mm, with the same outcome |
| Does the newest viewer open a 0.37.1 file? | It did in our test: `rerun.io/viewer` served 0.45.0 and showed the recording. The package README promises only the previous minor version |

### 1.2 Flow

<p align="center">
  <img src="assets/flow_int-rerun-web-flow.png" alt="Stage 1, rollout.py in the Playground environment: a PPO expert on the CPU or a VLA server from vla/nemotron_vla/serve.py, one for each GPU, drives SO101PickCube in CPU MuJoCo (so101_sim.Scene). Each episode becomes an .npz file with body poses, camera poses, joints, actions, images and meshes. Stage 2, write_rrd.py with rerun-sdk 0.37.1, writes an .rrd recording with static meshes, poses for each step and a blueprint. Option A puts it in an HF dataset with an app.rerun.io/version/0.37.1 link; option B serves it on a build_site.py page with @rerun-io/web-viewer 0.37.1. check_browser.py opens both in headless Chrome and takes screenshots at two steps." width="920">
</p>

*Read from left to right: stage 1 records an episode, stage 2 (write_rrd.py) turns it into an .rrd file, and both ways to the browser end in the same check.*

### 1.3 Source rule

Each number in this file comes from a file in [`results/`](results/) or from a command in section 8.
Each claim about Rerun names a file and a line at tag `0.37.1`.
The link form is `https://github.com/rerun-io/rerun/blob/0.37.1/PATH#LINE`.
Each claim about other packages names the package version and the file.

## 2. Terms

| Term | Meaning here |
|---|---|
| Recording | One `.rrd` file. Here one recording holds one episode |
| Episode | One run of 300 control steps (6 s at 50 Hz) from a reset: one policy, one goal, one seed |
| State | The MuJoCo state after a reset or after one control step. An episode has 301 states |
| Viewer | The Rerun web viewer: a WebAssembly program in the browser |
| Page | Our static HTML page of option B: an episode list and the viewer |
| Blueprint | The layout of the viewer panels. `write_rrd.py` stores it in each recording |
| Entity | A path in the recording, for example `/world/robot/gripper`. Each entity holds components |
| Timeline | An axis of time in the recording. We write `sim_time` (seconds) and `step` (the state index) |
| Expert | The PPO policy of the Nemotron-VLA lesson. It sees the goal position |
| VLA | A Nemotron-VLA checkpoint. Only the instruction tells it the goal |
| Wrong side | The episode ends with the cube nearer to the other goal |

## 3. Core Architecture

### 3.1 How the Rerun example `animated_urdf` builds its recording

The Rerun example recording is at `https://app.rerun.io/version/0.37.1/examples/animated_urdf.rrd`.
That file is 3,739,575 bytes, stored with gzip (`x-goog-stored-content-length`, HTTP HEAD on 2026-12-08).
The example code is [`examples/python/animated_urdf/animated_urdf.py`](https://github.com/rerun-io/rerun/blob/0.37.1/examples/python/animated_urdf/animated_urdf.py):

| Step | Code | Line |
|---|---|---|
| Robot model | `so100.urdf` of the Rust example: the SO-ARM100, not our SO-101 | 33 |
| Model into the recording | `rec.log_file_from_path(urdf_path)`: the URDF importer logs meshes, shapes and joint frames | 47 |
| Joint tree | `rr.urdf.UrdfTree.from_file_path(urdf_path)` | 50 |
| Hidden collision meshes | Blueprint override `EntityBehavior(visible=False)` on `collision_geometries` | 53 to 58 |
| Joint motion | `joint.compute_transform(angle, clamp=True)`, logged on the entity `transforms` | 70, 71 |
| Angles | A sine of the step: `_fake_angle`, not a simulation | 133 to 136 |
| Time | 10,000 steps, 0.03 s each, on the timeline `example_time` | 60, 82 |

The URDF how-to says the same: the importer loads meshes and joint frames.
Then a `Transform3D` with `parent_frame` and `child_frame` moves a joint
([`urdf.md`](https://github.com/rerun-io/rerun/blob/0.37.1/docs/content/howto/logging-and-ingestion/urdf.md#L18-L24)).
Rerun 0.37.1 has no MJCF importer: `crates/store/re_importer/src` holds importers for URDF, MCAP, LeRobot, Parquet and RRD only.

### 3.2 Our recording: from the MJCF to exact poses

We do not convert the MJCF to a URDF.
`rollout.py` reads the geometry from `MjModel` one time and the pose of each body from `MjData` at each state.
The viewer composes body pose and geom pose. The result is the geom pose of MuJoCo (test `test_rebuilt_geom_pose_equals_mujoco`).

| Entity | Archetype | Data | Code |
|---|---|---|---|
| `/world/robot/<body>`, `/world/cube/<body>` | `Transform3D` columns | `MjData.xpos`, `MjData.xquat` for 301 states | `write_rrd.py` line 237 |
| `/world/.../<body>/<geom>` | static `Transform3D` and `Mesh3D` | `geom_pos`, `geom_quat`, mesh vertices and faces, `geom_rgba` or `mat_rgba` | lines 244, 259 |
| `/world/goals/<goal>` | static `Ellipsoids3D` | Goal centre, radius 0.05 m (success radius) | line 230 |
| `/world/cube_path` | `LineStrips3D` | Cube positions up to the state | line 267 |
| `/world/cameras/<camera>` | static `Pinhole`, `Transform3D` and `EncodedImage` columns | `cam_xpos`, `cam_xmat`, 224 x 224 JPEG (quality 80) | lines 274 to 282 |
| `/plots/joints`, `/plots/actions`, `/plots/distance` | `Scalars` columns, `SeriesLines` | Joint angles, raw policy outputs, cube-to-goal distances | lines 287 to 300 |
| `/episode`, `/events` | `TextDocument` (markdown), `TextLog` | Episode card, final verdict | lines 233, 307 |

`rollout.py` keeps the visual geoms: groups 0 to 2, alpha above 0, no planes.
The goal marker of the task has alpha 0 (the cameras must not show it). The recording draws its own goal spheres.
The pinhole uses `camera_xyz=RUB`: a MuJoCo camera looks along −z with +y up.
The focal length is `0.5 * 224 / tan(fovy / 2)`.

`send_columns` writes a whole column of 301 values in one call
([`recording_stream.py` line 1179](https://github.com/rerun-io/rerun/blob/0.37.1/rerun_py/rerun_sdk/rerun/recording_stream.py#L1179)).
`rec.save(path, default_blueprint=...)` writes the file and the layout
([line 532](https://github.com/rerun-io/rerun/blob/0.37.1/rerun_py/rerun_sdk/rerun/recording_stream.py#L532)).

The SO-101 meshes have 401,460 triangles. A recording with all of them is 9.32 MB to 9.64 MB (job 26184465, first write).
`write_rrd.py` drops 80 % of the triangles of each mesh with quadric decimation (`fast-simplification` 0.2.0, MIT).
120,972 triangles remain: the small meshes keep more than 20 %. A recording is then 4.19 MB to 4.52 MB.
The 301 JPEG images of the two cameras are 2.29 MB to 2.53 MB of that (`jpeg_bytes` in `results/episodes.json`).

### 3.3 Blueprint

| Panel | Content |
|---|---|
| Left, top (3 of 4 rows) | `Spatial3DView` of `/world`. Eye at (0.60, −0.50, 0.38) m, target (0.17, 0, 0.08) m |
| Left, bottom | Tabs: `TextDocumentView` of `/episode`, `TextLogView` of `/events` |
| Right, top | `Spatial2DView` of the side camera and of the wrist camera |
| Right, 3 rows | `TimeSeriesView`: cube to goal (m), joint positions (rad), policy actions (raw output) |
| Time panel | Collapsed, timeline `sim_time`, playing, loop over all |

`TimePanel` takes `play_state` and `loop_mode`
([`blueprint/api.py` lines 482 to 494](https://github.com/rerun-io/rerun/blob/0.37.1/rerun_py/rerun_sdk/rerun/blueprint/api.py#L482-L494)).
The action panel shows the raw policy output. The task scales it and adds the hover pose to get the joint target
(Playground `tasks/manipulation/pick_cube/so101/task.py`, lines 124 to 136).

### 3.4 The web viewer: URL forms, versions, CORS, limits

| Topic | Fact | Source at `0.37.1` |
|---|---|---|
| URL form | `https://app.rerun.io/version/{RERUN_VERSION}/?url={RRD_URL}`, also in an `<iframe>` | [`embed-web.md` lines 13 to 25](https://github.com/rerun-io/rerun/blob/0.37.1/docs/content/howto/integrations/embed-web.md#L13-L25) |
| `.rrd` over HTTP | The viewer streams `.rrd` and `.rbl` URLs. It fetches other files and imports them | [`data_source.rs` lines 281 to 285](https://github.com/rerun-io/rerun/blob/0.37.1/crates/store/re_data_source/src/data_source.rs#L281-L285) |
| Version match | Package version = SDK version. After 0.23 the viewer also reads the previous minor version | [`rerun_js/web-viewer/README.md` lines 23 to 27](https://github.com/rerun-io/rerun/blob/0.37.1/rerun_js/web-viewer/README.md#L23-L27) |
| Memory | 32-bit WebAssembly, about 2 GiB in practice, one thread | [`how-does-rerun-work.md` line 26](https://github.com/rerun-io/rerun/blob/0.37.1/docs/content/concepts/how-does-rerun-work.md#L26) |
| Larger files | An experimental viewer catalog reads local files through the browser file system, not for URLs | [`changeset-0-36.md` lines 27 to 37](https://github.com/rerun-io/rerun/blob/0.37.1/docs/content/changelog/changeset-0-36.md#L27-L37) |
| Live stream | `serve_grpc()` buffers all data (default limit 1GiB). A viewer connects to `rerun+http://HOST:PORT/proxy` | [`sinks.py` lines 331 to 345](https://github.com/rerun-io/rerun/blob/0.37.1/rerun_py/rerun_sdk/rerun/sinks.py#L331-L345) |
| CORS of the stream | Only localhost and rerun.io by default; `cors_allow_origin` adds origin patterns | [`sinks.py` lines 378 to 385](https://github.com/rerun-io/rerun/blob/0.37.1/rerun_py/rerun_sdk/rerun/sinks.py#L378-L385) |
| Viewer next to a stream | `rr.serve_web_viewer(connect_to=server_uri)` | [`serve_web_viewer.py` lines 9 to 12](https://github.com/rerun-io/rerun/blob/0.37.1/docs/snippets/all/howto/serve_web_viewer.py#L9-L12) |

Measured on 2026-12-08:

| URL | Result |
|---|---|
| `app.rerun.io/version/0.37.1/` | `re_viewer_bg.wasm`: 13,393,560 bytes with gzip. Loads our files |
| `rerun.io/viewer` (no version) | Serves viewer 0.45.0: `re_viewer_bg.wasm` 10,475,481 bytes with Brotli. It showed our 0.37.1 file and a 0.24.1 file of another HF dataset |
| `rerun.io/viewer/version/0.37.1` | Loads `re_viewer_bg.wasm` of `app.rerun.io/version/0.37.1`. Loads our files |
| `huggingface.co/datasets/.../resolve/main/FILE.rrd` | 302 with `access-control-allow-origin: <request origin>`, then 200 from the HF CDN with `*` |

Use the version in the link. Without it, the link opens a newer viewer, and the README promises only one minor version back.

### 3.5 The npm package on a static page

`site/index.html` loads `viewer/index.js` of `@rerun-io/web-viewer` 0.37.1 without a bundler.
`index.js` loads its glue code with `import("./re_viewer")`, without `.js`
([`index.ts` line 47](https://github.com/rerun-io/rerun/blob/0.37.1/rerun_js/web-viewer/index.ts#L47)).
A bundler adds the extension. A static server answers 404. An import map sends that one specifier to `re_viewer.js`.
`build_site.py` stops if a new package version changes the specifier.

| `WebViewer` method | Use in the page | `index.ts` line |
|---|---|---|
| `start(null, element, {hide_welcome_screen: true, width, height})` | Empty viewer in `#viewer` | 501, 195 |
| `open(url)`, `close(url)` | Open the picked episode, close the old one | 779, 802 |
| `get_time_range`, `set_current_time`, `set_playing` | `check_browser.py` moves to a step and pauses | 1168, 1123, 1083 |
| `on("selection_change", ...)` | Not used. A click on a goal sphere could pick an episode | 341, 697 |

The package files: `re_viewer_bg.wasm` is 49,190,202 bytes without compression.
gzip level 6 makes 15,432,046 bytes of it.

## 4. Four ways to show the arm on a web page

| | A: static `.rrd` + hosted viewer link | B: our page + npm viewer | C: live stream from a server | D: MuJoCo and the policy in the browser |
|---|---|---|---|---|
| What the visitor does | Opens a link, plays, turns the 3D view | Picks an episode in a list, plays, turns the view | Starts an episode on the server, watches it arrive | Picks the goal, moves the cube, watches the policy act |
| Policies | All, recorded | All, recorded | Expert on CPU; VLA needs a GPU | Expert only (a small MLP); the VLA needs RADIO and Nemotron |
| Runs in this lesson | Yes, browser check passes | Yes, browser check passes | Yes, section 13 | Design notes, section 4.4 |
| Hosting | HF dataset; Rerun hosts the viewer | Our Cloud Run site + HF dataset | A server with MuJoCo and a policy for each session | Static files only |
| Cost | None | None above the site | Always-on server; a GPU for the VLA | None above the site |
| Download | 13.4 MB viewer + 4.2 MB to 4.5 MB per episode | 15.4 MB viewer (gzip) + the same | Viewer + the stream | `@mujoco/mujoco` 4.1.0 wasm 5.9 MB, `onnxruntime-web` wasm, the model, meshes |
| Main risk | Rerun changes its hosting | CSP and compression of our nginx (section 4.2) | Cost, CORS, one buffer for all visitors | Physics port: observation, action scaling, control delay in JavaScript |

### 4.1 Option A: what to do

1. Upload the files of the staging folder to a public HF dataset.
2. Link each episode with this form. Replace `OWNER` and `FILE`:

```text
https://app.rerun.io/version/0.37.1/?url=https%3A%2F%2Fhuggingface.co%2Fdatasets%2FOWNER%2Fso101-rerun-episodes%2Fresolve%2Fmain%2FFILE.rrd
```

### 4.2 Option B: your own web site

The page and the viewer files go into the folder of the site. An nginx with a strict content security policy (CSP) needs three changes:

| Change | Why |
|---|---|
| A CSP for the page with `script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'` | The viewer compiles WebAssembly. The page has an inline module and an inline import map |
| `connect-src 'self' https://huggingface.co https://*.hf.co` | The viewer fetches the `.rrd` files from HF and its CDN |
| A `re_viewer_bg.wasm.gz` copy for `gzip_static` | `gzip_types` has no `application/wasm`. Without it, the browser downloads 49.2 MB |

`serve_local.py --csp` sent this policy in a test, with `img-src 'self' data: blob:` and `font-src 'self' data:` added.
The page loaded (tag `site_csp`).
Without `'wasm-unsafe-eval'` the viewer stops: `CompileError: WebAssembly.compileStreaming()` (tag `site_csp_no_wasm`).

### 4.3 Option C: live stream

`serve_grpc()` keeps all logged data in one buffer and sends it to each viewer that connects (section 3.4).
The viewer shows the stream. It has no control for the visitor.
A goal choice needs a second channel: an HTTP endpoint of our own.
Each visitor needs a separate recording, so the server needs a process for each session.
The VLA server took 28.9 ms to 32.3 ms for each action on an L40S (job 26184465). An episode needs 300 actions.
Recorded episodes (A, B) show the same content without a server.
Section 13 runs option C. A visitor types an instruction, vLLM makes the text vector, and the VLA episode streams live.

### 4.4 Option D: the simulator in the browser

| Part | Package | License | Fact |
|---|---|---|---|
| Physics | `@mujoco/mujoco` 4.1.0 (npm, official, `google-deepmind/mujoco/wasm`) | Apache-2.0 | `mujoco.wasm` 5,915,142 bytes; a second build in `mt/` with threads. The README calls the bindings work in progress |
| Demo code | `zalo/mujoco_wasm` (`ae457df`) | MIT | Now a demo suite on the official bindings, with three.js |
| Policy | `onnxruntime-web` 1.31.1 | MIT | Runs an ONNX export of the expert MLP |

Facts that decide the work:

| Fact | Source |
|---|---|
| The expert sees the target position in its observation. Playground samples it in x 0.20 to 0.30, y −0.1 to 0.1, z 0.08 to 0.2 | Playground `tasks/manipulation/pick_cube/task.py` line 182 |
| The target moves during training (every 4 s to 7 s). So the expert follows a goal that the visitor moves | `so101/task.py` line 122 |
| The cube start position range: x 0.20 to 0.35, y −0.1 to 0.1 | `so101/task.py` lines 114 to 121 |
| The policy output goes through a scale and the hover pose; a control delay runs before the actuators | `so101/task.py` lines 124 to 140 |
| The lesson's Python MuJoCo is 4.0.2. npm has 4.0.1 and 4.1.0 only | npm registry, 2026-12-08 |
| The official bindings test `mj_step` and `mj_loadXML` well; the README lists other APIs as untested | `wasm/README.md` of MuJoCo 4.1.0, section "Future Work" |
| The threaded build needs cross-origin isolation: `Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` | `wasm/README.md` of MuJoCo 4.1.0, lines 57 to 61 |

### 4.5 Recommendation

1. Now: option A. The files and the link form are ready (section 6.3). Pin the version in each link.
2. Next: option B on our site, with the three nginx changes of section 4.2.
3. For an interactive demo: option D with the expert only.
   It needs an ONNX export of the expert and a JavaScript port of the observation and the action processing.
   Test the port against `rollout.py` episodes: same seed, same physics, step by step.
4. Option C only if the VLA must act live. It needs a GPU server for each session.

## 5. Prerequisites

| Item | Value |
|---|---|
| Environment of this lesson | `$IMV_DATA/rerun_web/venv`: CPython 3.12.16 and [`pins.txt`](pins.txt). [`install_env.sh`](install_env.sh) builds it |
| Environment of stage 1 | The Playground environment of [`vla/nemotron_vla/`](../../vla/nemotron_vla/) (`install_env.sh` there) |
| Expert and VLA checkpoints | Outputs of the Nemotron-VLA run: `expert/seed0/model_999.pt`, `ckpt/so101_*.pt` |
| Browser | Chrome for Testing (headless shell) for `check_browser.py`. Set `CHROME` to its folder |
| GPU | Only for VLA episodes: [`vla_episodes.sh`](vla_episodes.sh), one VLA server for each GPU |

## 6. Quickstart

Run all commands from the repository root.

### 6.1 One time: the environment

```bash
bash integrations/rerun_web/install_env.sh
```

### 6.2 Expert episodes and recordings (CPU)

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
NVLA=$IMV_DATA/nemotron_vla
D=$IMV_DATA/rerun_web
env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD MUJOCO_GL=egl \
  $NVLA/playground_src/.venv/bin/python -m integrations.rerun_web.rollout expert \
  --expert $NVLA/expert/seed0/model_999.pt --episodes left:10000 right:10001 --out $D/episodes/expert
env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD \
  $D/venv/bin/python -m integrations.rerun_web.write_rrd $D/episodes/expert/*.npz --out $D/rrd
```

### 6.3 VLA episodes (GPU job)

```bash
sbatch integrations/rerun_web/vla_episodes.sh
```

The job writes `$IMV_DATA/rerun_web/episodes/vla_<job id>/` and the recordings in its `rrd/` folder.

### 6.4 The page and a local check

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
D=$IMV_DATA/rerun_web
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD $D/venv/bin/python"
$PY -m integrations.rerun_web.build_site --manifest $D/rrd/episodes.json --out $D/site_local --cache $D/npm
$PY -m integrations.rerun_web.serve_local --mount /=$D/site_local --mount /episodes=$D/rrd --port 9271 --quiet &
$PY -m integrations.rerun_web.check_browser site "http://127.0.0.1:9271/?episode=expert_left_10000.rrd" \
  --tag site_expert_left --out $D/checks/site
$PY -m integrations.rerun_web.check_browser app http://127.0.0.1:9271/episodes/expert_left_10000.rrd \
  --tag app_expert_left --out $D/checks/app
```

Open `http://127.0.0.1:9271/` in a local browser to use the page.

## 7. API/Interface

| File | Command | Output |
|---|---|---|
| [`rollout.py`](rollout.py) | `expert --expert PT --episodes GOAL:SEED ... --out DIR` | `expert_<goal>_<seed>.npz` |
| | `vla --port-file F --set train\|paraphrase --episodes GOAL:SEED ... --label L --out DIR` | `<label>_<set>_<goal>_<seed>.npz` |
| [`write_rrd.py`](write_rrd.py) | `NPZ ... --out DIR [--jpeg-quality 80] [--reduction 0.8]` | `<stem>.rrd`, `episodes.json` (merged) |
| [`build_site.py`](build_site.py) | `--manifest M --out DIR [--base URL] [--copy-rrd] [--cache DIR]` | `index.html`, `episodes.json`, `viewer/` |
| [`serve_local.py`](serve_local.py) | `--mount /PREFIX=DIR ... [--port 9200] [--csp POLICY]` | A server on 127.0.0.1 with `Access-Control-Allow-Origin: *` |
| [`check_browser.py`](check_browser.py) | `{app,rerun-io,site} TARGET [--version V\|latest] [--steps 0 150] [--flags lna\|none]` | `<tag>.json`, `<tag>_stepNNN.png` |
| [`report.py`](report.py) | `--rrd M --eval DIR --expert-eval F --checks DIR --out results` | `results/episodes.json`, `results/browser_checks.json` |
| [`vla_episodes.sh`](vla_episodes.sh) | `sbatch integrations/rerun_web/vla_episodes.sh` | VLA episodes, recordings, `gpu_util.csv` |
| [`site/index.html`](site/index.html) | `?episode=FILE.rrd` | The page opens that episode first |

The `.npz` of an episode holds `body_pos`, `body_quat_wxyz`, `cam_pos`, `cam_mat`, `qpos`, `cube`, `actions`,
`img_<camera>` and the mesh arrays. Its `meta` entry is JSON: geometry, joint names, outcome, goals, versions.

`check_browser.py --flags lna` turns off the Local Network Access checks of Chrome.
A public page (`app.rerun.io`) may then read a file on 127.0.0.1. Files on HF need `--flags none`.

## 8. Verification

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD \
  $IMV_DATA/rerun_web/venv/bin/python -m pytest integrations/rerun_web/tests/test_write_rrd.py integrations/rerun_web/tests/test_site.py -q
env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD MUJOCO_GL=egl \
  $IMV_DATA/nemotron_vla/playground_src/.venv/bin/python -m pytest integrations/rerun_web/tests/test_rollout.py -q
```

| Test file | Checks |
|---|---|
| `test_write_rrd.py` | Quaternion order. Box and cylinder meshes: closed, outward, volume. Normals, decimation, focal length. The episode card. A small episode to a valid `.rrd` |
| `test_site.py` | Mount order, no path outside a mount. CORS and MIME types, CSP only on HTML. npm integrity format. Episode order and URLs. The import-map check, viewer URL forms, image checks |
| `test_rollout.py` | Visual geom filter; geom pose from our transforms = `geom_xpos` and `geom_xmat`; episode arguments |

`check_browser.py` opens a page in headless Chrome 155 (software rendering, 1600 x 1000).
It waits until the time range of the recording reaches the last state.
Then it pauses at step 0 and at step 150 and takes a screenshot.
The verdict is `ok` with no flat screenshot, a change in the 3D panel above 1.0 and no viewer panic.

## 9. Results

### 9.1 Episodes

Job 26184465 ran stage 1 of the VLA episodes on 4 NVIDIA L40S. The 9 episodes took 48 s, the job 58 s.
Mean GPU use: 6.9 %, 13.0 %, 6.5 % and 9.3 % (one VLA server on each GPU).
Job 26184673 ran the same 9 episodes again on the same GPU type. The episodes took 56 s, the job 88 s.
8 of 9 episodes repeat bit for bit (actions and body positions).
`so101_state`, right, seed 10001 differs by up to 4.6 mm in a body position, with the same outcome.
The recordings come from job 26184465.

| Policy | Instructions | Goal | Seed | Result | Distance to goal (m) | Evaluation of the lesson | MB |
|---|---|---|---|---|---|---|---|
| Expert | (sees the goal) | left | 10000 | success | 0.0059 | success, 0.0059 | 4.25 |
| Expert | (sees the goal) | right | 10001 | success | 0.0030 | success, 0.0030 | 4.49 |
| `so101_state_centered` | train | left | 10000 | success | 0.0086 | success, 0.0079 | 4.19 |
| `so101_state_centered` | train | right | 10001 | success | 0.0074 | success, 0.0065 | 4.52 |
| `so101_state_centered` | paraphrase | left | 10000 | success | 0.0090 | success, 0.0095 | 4.21 |
| `so101_state_centered` | paraphrase | right | 10001 | wrong side | 0.1710 | wrong side, 0.1693 | 4.38 |
| `so101_state` | train | left | 10000 | success | 0.0069 | success, 0.0068 | 4.20 |
| `so101_state` | train | right | 10001 | wrong side | 0.1710 | wrong side, 0.1701 | 4.46 |
| `so101_state` | train | right | 10003 | wrong side | 0.1698 | wrong side, 0.1677 | 4.31 |
| `so101_vision` | train | left | 10000 | missed | 0.1415 | missed, 0.1474 | 4.36 |
| `so101_vision` | train | right | 10011 | wrong side | 0.1721 | **success, 0.0057** | 4.39 |

The expert repeats its evaluation to the last digit: CPU only.
In the 9 VLA episodes with the same outcome, the distances differ by up to 5.9 mm.
The GPU type differs: L40S here, H200 in the evaluation.
One episode changes its outcome: `so101_vision`, right, seed 10011.

### 9.2 Browser checks

Headless Chrome 155 with software rendering ran on a shared login node. The load times include the WebAssembly compile.
`results/browser_checks.json` holds all fields of each check.

| Tag | Page | Recording | Load time (s) | Change in 3D panel | Verdict |
|---|---|---|---|---|---|
| `app_expert_left_10000` | `app.rerun.io/version/0.37.1` | Expert, left | 15.38 | 2.90 | ok |
| `app_so101_state_train_right_10001` | `app.rerun.io/version/0.37.1` | `so101_state`, right, wrong side | 15.33 | 3.35 | ok |
| `rerunio_v0371` | `rerun.io/viewer/version/0.37.1` | `so101_state`, right, wrong side | 16.83 | 3.35 | ok |
| `rerunio_latest` | `rerun.io/viewer` (0.45.0) | `so101_state`, right, wrong side | no value | no value | The recording shows; the page has no handle for the check |
| `hf_public_latest` | `rerun.io/viewer` (0.45.0) | A 0.24.1 file of a public HF dataset | no value | no value | The recording shows; the HF file reaches the viewer |
| `site_expert_right_10001` | Our page | Expert, right | 12.31 | 4.57 | ok |
| `site_so101_state_centered_train_right_10001` | Our page | `so101_state_centered`, right, success | 12.84 | 4.56 | ok |
| `site_so101_state_train_right_10001` | Our page | `so101_state`, right, wrong side | 10.96 | 3.35 | ok |
| `site_csp` | Our page, CSP of section 4.2 | `so101_state`, right, wrong side | 11.42 | 3.35 | ok |
| `site_csp_no_wasm` | Our page, CSP without `'wasm-unsafe-eval'` | `so101_state`, right, wrong side | no value | no value | Viewer stops (expected) |

The "change in 3D panel" is the mean absolute pixel change between the screenshots at step 0 and step 150.
For `rerunio_latest` and `hf_public_latest` the check took one screenshot after its time limit.

Screenshots: `results/site_wrong_side_step000.jpg`, `results/site_wrong_side_step150.jpg`, `results/rerunio_latest_0450.jpg`.

![The page at step 150 of a wrong-side episode](results/site_wrong_side_step150.jpg)

## 10. What is from upstream and what is ours

| Part | Source |
|---|---|
| Viewer, SDK, file format | Rerun 0.37.1, unchanged: PyPI `rerun-sdk`, npm `@rerun-io/web-viewer` |
| Simulation, expert, VLA, episode seeds | `vla/nemotron_vla/` (read only): `so101_sim.Scene`, `pins.py`, `serve.py`, `wire.py` |
| Robot meshes and materials | MuJoCo Menagerie `robotstudio_so101`, through Playground |
| Pose recording, recording layout, page, local server, browser check, job | Ours |
| Mesh decimation | `fast-simplification` 0.2.0 (MIT) |

## 11. Licenses

| Material | License | In git |
|---|---|---|
| Our code in `integrations/rerun_web/` | Apache-2.0 (this repository) | Yes |
| Rerun SDK and web viewer 0.37.1 | MIT or Apache-2.0 (npm `package.json` says MIT) | No: PyPI and npm downloads |
| MuJoCo Menagerie `robotstudio_so101` (meshes in the recordings) | Apache-2.0 | No: the recordings carry decimated copies |
| MuJoCo Playground | Apache-2.0 | Submodule pointer only |
| PPO expert | Ours, from the Nemotron-VLA lesson | No |
| VLA checkpoints | Ours; they use RADIO features: NVIDIA Source Code License for RADIO, research or evaluation only | No |
| `fast-simplification` | MIT | No: PyPI |
| `@mujoco/mujoco` 4.1.0, `onnxruntime-web` 1.31.1, `zalo/mujoco_wasm` (option D, not used) | Apache-2.0, MIT, MIT | No |

## 12. Sources

| Source | Used for |
|---|---|
| [rerun-io/rerun at `0.37.1`](https://github.com/rerun-io/rerun/tree/0.37.1) (`99d2315`) | Sections 3.1 to 3.5: example, importer list, URL forms, versions, limits, streaming, JS API |
| [npm `@rerun-io/web-viewer` 0.37.1](https://www.npmjs.com/package/@rerun-io/web-viewer/v/0.37.1) | Package files, SHA-512 integrity in `build_site.py` |
| [MuJoCo Playground `997cf26`](https://github.com/google-deepmind/mujoco_playground/tree/997cf26d0d3399417cd450a2c7af87ab7fea64f4) | `SO101PickCube`: ranges, action scale, scene file (`robots/so101/sim/scene.py` line 41) |
| [MuJoCo 4.1.0 `wasm/README.md`](https://github.com/google-deepmind/mujoco/blob/4.1.0/wasm/README.md) | Status of the official WebAssembly bindings |
| [npm `@mujoco/mujoco` 4.1.0](https://www.npmjs.com/package/@mujoco/mujoco/v/4.1.0), [npm `onnxruntime-web` 1.31.1](https://www.npmjs.com/package/onnxruntime-web/v/1.31.1) | Licenses, file sizes |
| [zalo/mujoco_wasm `ae457df`](https://github.com/zalo/mujoco_wasm/tree/ae457df76a0cac6bed760c4da97d06f9bde8f087) | Status of the community bindings |

## 13. Live test: type an instruction, watch the VLA (option C, run)

This section runs option C as a small service on one GPU node.
A visitor types an instruction. vLLM turns the words into the Nemotron text vector.
The Nemotron-VLA checkpoint `so101_state_centered` drives the SO-101 in MuJoCo with that vector.
The episode streams into the embedded viewer while it runs. The page shows the outcome at the end.
The code is in [`live/`](live/). It does not change `vla/nemotron_vla/`.

### 13.1 Terms

| Term | Meaning here |
|---|---|
| Session | One episode that one request starts: an instruction, a seed and an optional meant goal |
| Slot | One policy server (GPU) and one simulator worker (CPU). A slot runs one session at a time |
| Text vector | The mean of the last hidden states of Nemotron Nano 9B v2 over all tokens of the instruction (`encoders.nemotron_embedding`) |
| Stored vector | The text vector that the checkpoint holds for one of its 4 instructions |
| vLLM vector | The text vector that vLLM computes for any instruction. The policy gets it minus the checkpoint's `text_center` |
| Meant goal | The goal that the visitor or the test means. Only the score uses it; the policy never sees it |
| Wording | One instruction text of the pre-registered list [`live/paraphrases.json`](live/paraphrases.json) |
| Transport | The way the page gets the live data: `http` (one session) or `grpc` (the Rerun proxy, all sessions) |

### 13.2 Core Architecture

Four programs run in four Python environments, because their pinned packages clash.
The policy server uses the lesson's torch 2.10, vLLM uses torch 2.14, the simulator uses the Playground's torch 2.15.
The backend has no torch.
All ports bind `127.0.0.1`. A computer outside the node reaches the page through an SSH port forward (section 13.7).

<p align="center">
  <img src="assets/flow_int-rerun-web-live.png" alt="The page live/site/index.html with web viewer 0.37.1 sends POST /api/episodes and GET /api/episodes/ID to backend.py (FastAPI, live_venv). In the backend a queue with a limit and timeouts feeds the slot threads, and /metrics serves Prometheus. A slot asks vLLM 0.35.0 (Nemotron Nano 9B v2, MEAN pooling, GPU 0) over HTTP /v1/embeddings, the policy server policy_server.py (RADIO and a DDPM head, on all GPUs, several on each GPU) with wire.py reset and act, and the simulator sim_worker.py (SO101PickCube, CPU MuJoCo, EGL cameras) with wire.py reset and step. LiveEpisode logs with rerun-sdk 0.37.1 to one .rrd file for each session and to a Rerun gRPC server on 127.0.0.1:9876. The page reads the file through transport http (GET /api/episodes/ID/rrd) or the stream through transport grpc (rerun+http://HOST:9876/proxy)." width="890">
</p>

*Start at the page on the left: the request goes into the backend frame, a slot calls the workers on the right, and LiveEpisode returns the recording to the page as a file or as a stream.*

One session runs these steps:

1. The page sends the instruction. The backend puts the session in a queue (HTTP 429 when the queue is full).
2. A free slot takes the session: a healthy slot on the GPU with the fewest running sessions (`SessionManager._next_slot`).
   The slot asks vLLM for the text vector of the instruction.
3. The slot subtracts the checkpoint's `text_center` from the vector (`protocol.center`).
4. The slot resets the policy server with the vector and the seed.
5. The slot resets the simulator with the seed.
6. The slot runs the closed loop: state k goes to the policy server, action k goes to the simulator.
7. `LiveEpisode` logs each state. It sends 5 states at a time as columns (`send_columns`).
8. At step 300 the slot reads the outcome. The page shows it.

The simulator worker encodes the two camera images as JPEG (quality 80, as `write_rrd.py`).
The backend logs the bytes without a new encoding.
`LiveEpisode` reuses the helpers, entity paths and blueprint of `write_rrd.py`.
Its time panel follows the newest data (`play_state="following"`).

The policy backend is an interface (`protocol.PolicyBackend`): `info`, `reset(instruction, seed, text_vector)`, `act(images, obs)`.
`NemotronVLABackend` implements it over `wire.py`.
A model that reads the words itself sets `text_input = "text"`. Then the backend does not call the text encoder.
A SageVLA server can plug in at this point.

### 13.3 Which VLA parts vLLM can serve

vLLM 0.35.0 serves models that make tokens (generation) or vectors from one forward pass (pooling).
It has no runner for a continuous action head that integrates noise in a loop.
Source: the clone `third_party/vllm_0.35.0` at commit `4cc0dd4` (tag `v0.35.0`).

| VLA part | Example | vLLM job? | What vLLM returns | Source |
|---|---|---|---|---|
| Whole VLA with discrete action tokens | OpenVLA 7B (`openvla/openvla-7b`) | Yes: generation | 7 token ids. vLLM has no step from tokens to actions: the model only keeps `n_action_bins` | `vllm/model_executor/models/registry.py:588`; `openvla.py:395` (`n_action_bins`); example `examples/generate/multimodal/vision_language_offline.py:1404` to `1430` (`max_tokens=7`, temperature 0) |
| VLM backbone of a VLA with an action expert | Qwen3.5-4B in SageVLA-A2 | Text reasoning only | Tokens. vLLM does not give per-layer K/V to an outside model | `registry.py:636` (`Qwen3_5ForConditionalGeneration`); `qwen3_5.py:483` (hybrid); SageVLA-A-series `f52d225`: `README.md:42`, `44`, `modeling_sagevla_a2.py:17` to `33`, `310` to `321` |
| Action expert that shares K/V with the VLM | SageVLA-A2 flow-matching expert (825M) | No | Not served | Same SageVLA lines: the expert queries attend to the VLM K/V at each full-attention layer and run Euler steps |
| Text or image encoder of a VLA | Nemotron Nano 9B v2 in Nemotron-VLA | Yes: pooling (`--runner pooling --convert embed`) | One vector for each input | `docs/models/pooling_models/README.md:249` to `310`; `vllm/model_executor/models/adapters.py:279` to `306` |
| Continuous action head (diffusion, flow matching) | Nemotron-VLA DDPM head, T = 20 | No | Not served | vLLM has three runners: `generate`, `pooling`, `draft` (`vllm/config/scheduler.py:19`). None runs a denoising loop on a continuous vector |

The KV connectors of vLLM move KV caches between a prefill instance and a decode instance (`docs/features/disagg_prefill.md`).
That page describes no hand-off of per-layer K/V to a model outside vLLM.
The SageVLA-A2 expert reads the backbone K/V at each full-attention layer, in each of its Euler steps.
We found no supported path for that in vLLM 0.35.0. It needs a custom model class and runner inside vLLM.

### 13.4 vLLM as a mean-pooling embedding server

[`live/serve_embed.sh`](live/serve_embed.sh) starts the server:

```bash
vllm serve "$IMV_DATA/nemotron_vla/models/nemotron/6533e8de2c68e4536bf7c411d7a3ce5734111476" \
  --served-model-name nemotron-nano-9b-v2-mean \
  --runner pooling --convert embed \
  --pooler-config '{"pooling_type": "MEAN", "use_activation": false}' \
  --dtype bfloat16 --max-model-len 512 --host 127.0.0.1 --port 8100
```

| Flag | Why | Source (vLLM 0.35.0) |
|---|---|---|
| `--runner pooling --convert embed` | `NemotronHForCausalLM` is a generation class. `embed` wraps it with a pooler | `docs/models/pooling_models/README.md:249` to `287`; `vllm/model_executor/models/adapters.py:279` to `306` |
| `pooling_type: MEAN` | The lesson's vector is the mean over all tokens. A converted `embed` model uses `LAST` by default | `docs/models/pooling_models/README.md:287`, `303` |
| `use_activation: false` | For `embed` the activation is an L2 normalization. The lesson does not normalize its vectors | `docs/models/pooling_models/README.md:304`, `310` to `313`; `vllm/config/pooler.py:59`, `133` |
| `--dtype bfloat16` | The lesson loads the model in bfloat16 (`encoders.load_nemotron`) | `vla/nemotron_vla/encoders.py:93` to `102` |

What vLLM does with a hybrid Mamba model in pooling mode:

| Fact | Source |
|---|---|
| `NemotronHForCausalLM` is in the model registry and marks itself hybrid (`IsHybrid`) | `vllm/model_executor/models/registry.py:184`; `nemotron_h.py:725` to `732` |
| For a pooling model, `attn_type` is the class value. `nemotron_h.py` does not set it, so the default `"decoder"` applies | `vllm/config/model.py:2437` to `2447`; `vllm/model_executor/models/interfaces_base.py:183`; `registry.py:1038` |
| With `decoder` and MEAN pooling, vLLM turns off chunked prefill and prefix caching | `vllm/config/model.py:2457` to `2482` and `2503` to `2528` |
| `MeanPool` stops with an error on a partial prefill. It sums in float32 | `vllm/model_executor/layers/pooler/seqwise/methods.py:61` to `100` |
| Without `VLLM_BATCH_INVARIANT`, `MeanPool` sums all sequences of a batch with one `index_add_`, which is not deterministic on GPUs | same file, lines 81 to 100 |
| The source says: "vllm currently does not have pooling models using hybrid" attention types | `vllm/config/model.py:2490`, `2536` |

The run log shows what the server chose: [`live/results/vllm_config_lines.txt`](live/results/vllm_config_lines.txt).

### 13.5 Two transports to the page, and one finding

The first design used the Rerun gRPC server of `serve_grpc`. `backend.py` hosts it with `rr.GrpcServerSink`:

| Setting | Value | Source (Rerun 0.37.1) |
|---|---|---|
| Bind address | `127.0.0.1`. The Python `serve_grpc()` binds `0.0.0.0` and has no option for it; `GrpcServerSink` has `bind_ip` | `rerun_py/src/python_bridge.rs:1149` |
| Memory limit | 256 MiB (`--grpc-memory-limit`). Past it, the server drops the oldest temporal messages first, then static ones | `crates/store/re_grpc_server/src/lib.rs:66` to `69`, `760` to `780` |
| CORS | The page origins `http://127.0.0.1:9300` and `http://localhost:9300`. The server always allows `localhost`, `127.0.0.1` and `rerun.io` | same file, lines 155 to 162 |
| Order for a late viewer | `newest_first=True`: live messages first, then the buffer | same file, lines 100 to 116 |

Finding of the first browser test (2026-12-08, headless Chrome 155, viewer 0.37.1, a shared login node):

- The page opens `rerun+http://HOST:9876/proxy` and shows the first session that ends during the connection.
- The page does not show a later session.
- A page that connects after a finished session shows no new session at all.

A native client (`rerun ... --save`) got the later sessions from the same server.
So `grpc` stays a choice (`?transport=grpc`), not the default.

The default transport is `http`. It sends only the visitor's session:

1. The backend writes each session to an `.rrd` file (`FileSink`) next to the gRPC stream.
2. `GET /api/episodes/ID/rrd` reads the file while it grows.
3. `live_log.RrdReframer` cuts the bytes into small `.rrd` pieces. Each piece is the 12-byte stream header plus whole messages.
4. The page puts each piece into one viewer channel (`WebViewer.open_channel`, `send_rrd`).

The viewer decodes each `send_rrd` call as one complete stream (`crates/viewer/re_viewer/src/web.rs:352` to `397`).
A raw tail of the file starts in a message. The viewer then reports `Not an RRD file: expected FourCC header "RRF2", got ...` (`crates/store/re_log_encoding/src/rrd/errors.rs:157`).
The frame layout comes from `crates/store/re_log_encoding/src/rrd/frames.rs:102` to `166` and `484` to `540`.

### 13.6 Prerequisites

| Need | Where |
|---|---|
| Lesson environment and the Nemotron weights | `vla/nemotron_vla/install_env.sh`, then `python -m vla.nemotron_vla.fetch` (section 5 of that lesson) |
| Playground environment (simulator) | `vla/nemotron_vla/install_env.sh` |
| Rerun environment with Playwright (browser check) | `integrations/rerun_web/install_env.sh` (section 6.1) |
| vLLM and backend environments | `bash integrations/rerun_web/live/install_env.sh` (pins: [`pins_vllm.txt`](live/pins_vllm.txt), [`pins_backend.txt`](live/pins_backend.txt)) |
| The 4 checkpoints | Hub repository `anatolicvs/nemotron-vla-so101-metaworld`, revision `b5c5c6a`. Quickstart step 2 downloads them |
| GPU | CUDA 13 build of torch 2.14 for vLLM: Ampere or newer (no V100). bfloat16 needs compute capability 8.0 or higher |
| Viewer package | npm `@rerun-io/web-viewer` 0.37.1; `build_live_site.py` downloads and checks it |

### 13.7 Quickstart

Run from the repository root. `IMV_DATA` is the folder for large data (default `~/imv_data`).

1. Build the two environments (one time, about 13 GB for vLLM):

   ```bash
   bash integrations/rerun_web/live/install_env.sh
   ```

2. Download the 4 checkpoints of the Hub repository (no account, 51 MB):

   ```bash
   REV=b5c5c6ade1ddf2b870e3676f34035a20e9c4a4de
   DIR=$IMV_DATA/rerun_web/hf/nemotron-vla-so101-metaworld/$REV
   for f in LICENSE.md {metaworld,so101_state,so101_state_centered,so101_vision}/{config.json,model.safetensors}; do
     curl -sSfL --create-dirs -o "$DIR/$f" "https://huggingface.co/anatolicvs/nemotron-vla-so101-metaworld/resolve/$REV/$f"
   done
   ```

3. Run the CPU tests:

   ```bash
   env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD "$IMV_DATA/rerun_web/live_venv/bin/python" -m pytest integrations/rerun_web/live/tests -q
   ```

4. Submit the job. It runs all tests and then stops:

   ```bash
   sbatch integrations/rerun_web/live/live_job.sh
   ```

5. To keep the page up for 60 minutes after the tests, set `HOLD`:

   ```bash
   HOLD=60 sbatch integrations/rerun_web/live/live_job.sh
   ```

6. Find the node name in the job log (line `[vla_live] ... node NODE`).
7. On your computer, forward the two ports through the login host. Replace `LOGIN` and `NODE` with your names:

   ```bash
   ssh -N -L 9300:127.0.0.1:9300 -L 9876:127.0.0.1:9876 -J LOGIN NODE
   ```

8. Open `http://localhost:9300/` in a browser. The port 9876 forward is only for `?transport=grpc`.

### 13.8 API/Interface

| Endpoint | Function |
|---|---|
| `POST /api/episodes` | Body `{"instruction", "goal", "seed", "vector_source"}`. `goal`: `left`, `right` or `null`. `seed` null: 10000 (left) or 10001 (right). `vector_source`: `vllm` (default) or `stored`. Returns 202 and the session id, or 429 when the queue is full |
| `GET /api/episodes/ID` | Status (`queued`, `running`, `done`, `error`, `timeout`), step, outcome, verdict, timings. `?raw=true` adds every action time |
| `GET /api/episodes/ID/rrd` | The session's recording as length-prefixed `.rrd` pieces while it grows (transport `http`) |
| `GET /api/config` | gRPC port, slots, queue limit, the checkpoint's instructions |
| `GET /api/status` | Queue depth, active sessions, healthy slots |
| `GET /metrics` | Prometheus text (table below) |

| Metric | Type | Meaning |
|---|---|---|
| `vla_live_request_seconds` | Histogram | Submit to the end of the episode |
| `vla_live_queue_wait_seconds` | Histogram | Submit to the start on a slot |
| `vla_live_embed_seconds` | Histogram | One vLLM call for one instruction, at the backend |
| `vla_live_action_seconds` | Histogram | One action: request to reply at the backend (wire hop included) |
| `vla_live_policy_compute_seconds` | Histogram | One action: compute on the policy server only |
| `vla_live_sim_step_seconds` | Histogram | One simulator step with two camera images and two JPEG encodings |
| `vla_live_rerun_flush_seconds` | Histogram | One `LiveEpisode.flush` (5 states) |
| `vla_live_episode_seconds` | Histogram | Start on a slot to the end |
| `vla_live_queue_depth`, `vla_live_sessions_active`, `vla_live_slots{state}` | Gauge | Queue and slot state |
| `vla_live_episodes_total{result}` | Counter | `success`, `wrong side`, `missed`, `no goal`, `error`, `timeout` |
| `vla_live_rejected_total{reason}` | Counter | Refused sessions (`queue_full`) |
| `vla_live_gpu_memory_used_bytes{gpu}`, `vla_live_gpu_utilization_percent{gpu}` | Gauge | NVML, read at each scrape |

| Job setting (environment variable of `live_job.sh`) | Default |
|---|---|
| `SLOTS_PER_GPU`: policy servers on each GPU from 1 to N-1 | 6 (job 26187850 ran 4) |
| `SLOTS_ON_VLLM_GPU`: policy servers on GPU 0, next to vLLM. They start after vLLM is ready | 6 (job 26187850 ran 0) |
| `VLLM_GPU_UTIL` | 0.6; 0.5 if `SLOTS_ON_VLLM_GPU` > 0; 0.35 with one GPU |
| `EPISODE_TIMEOUT` | 120 s |
| `EMBED_BATCHING`: 1 lets vLLM batch the instructions of sessions that start together (`backend.py --embed-batching`) | 0 |
| `PARITY_SEEDS`, `PARAPHRASE_SEEDS` | 10; 0 (the 4 seeds of `paraphrases.json`) |
| `STAGES` | `embed bench browser parity paraphrases load` |
| `HOLD` | 0 minutes |
| `PORT`, `GRPC_PORT`, `VLLM_PORT` | 9300, 9876, 8100 |
| `MAX_QUEUE` | 32 |
| `LOAD_SESSIONS` | `1 2 4 8 12 16 24 32 48 64` |
| `CKPT`, `CKPT_ROOT` | `so101_state_centered`, the Hub copy under `$IMV_DATA/rerun_web/hf` |

### 13.9 Verification

| Check | Command | Result |
|---|---|---|
| Unit tests (CPU, fake models) | `env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD "$IMV_DATA/rerun_web/live_venv/bin/python" -m pytest integrations/rerun_web/live/tests -q` | 22 passed |
| Lint | `pixi exec ruff check --line-length 120 integrations/rerun_web/live` | No finding |
| Embedding parity, vLLM throughput, browser, policy parity, new wordings, load | `live_job.sh` stages `embed`, `bench`, `browser`, `parity`, `paraphrases`, `load` | Section 13.10 |
| Summary of one run | `"$IMV_DATA/rerun_web/live_venv/bin/python" -m integrations.rerun_web.live.report --run "$IMV_DATA/rerun_web/live_runs/JOB"` | `summary.json` in the run folder |

The tests cover the arithmetic of the center, the verdict, the seeds, the Wilson interval and the wire messages.
They also cover the queue limit, the HTTP API and the page (no `innerHTML`).
A test checks that the `http` transport sends only complete `.rrd` pieces.
Another test checks the units of `side_analysis`: the stored training vectors sit at +1 and -1.
`test_slot_layout` runs the slot lines of `live_job.sh` for 1, 2 and 4 GPUs.
`test_slots_spread_over_gpus` checks the dispatch rule over three waves. `test_embed_one_at_a_time` checks the encoder line.

### 13.10 Results

Four jobs ran on 2026-12-08, each on a node with two RTX A6000 (48 GB each) and 128 cores:

| Job | What it ran | Slots (GPU 0 + GPU 1) | Stages |
|---|---|---|---|
| 26187850 | The first run: all stages | 0 + 4 | `embed bench browser parity paraphrases load` |
| 26188117 | Scale-up and more data: 20 parity seeds, 16 seeds for each wording | 12 + 28 | `bench parity paraphrases load` |
| 26188671 | `VLLM_BATCH_INVARIANT=1`: vLLM did not start (see "Batch invariance") | 12 + 28 | `bench parity load` |
| 26188699 | The two fixes: slot dispatch over the GPUs, one instruction at a time to vLLM | 12 + 28 | `parity load` |

In job 26187850, vLLM ran on GPU 0. Four policy servers of `so101_state_centered` and the transformers reference ran on GPU 1.
Four simulator workers ran on the CPU, so 4 sessions ran at the same time.
The run folders hold every number below: `$IMV_DATA/rerun_web/live_runs/JOB`.
Copies of the small files are in [`live/results/`](live/results/) (job 26187850) and its subfolders:
[`scale_up/`](live/results/scale_up/) (26188117), [`batch_invariant/`](live/results/batch_invariant/) (26188671) and [`fixed/`](live/results/fixed/) (26188699).

#### Embedding parity

`parity_embed.py` computed the text vector of each of the 13 instructions of the 4 Hub checkpoints three ways.
"Stored" is the vector in the checkpoint, with the centering undone (`text_emb + text_center`).

| Comparison | Pairs | Smallest cosine | Largest absolute difference | Largest relative L2 difference |
|---|---|---|---|---|
| vLLM (one request each) against transformers (this job, same GPU type) | 13 | 0.99781 | 6.56 | 0.068 |
| vLLM (one request with all 13) against vLLM (one request each) | 13 | 0.99891 | 5.94 | 0.050 |
| vLLM against stored | 21 | 0.99866 | 6.56 | 0.053 |
| transformers (this job) against stored | 21 | 0.99940 | 3.00 | 0.035 |

The token ids of vLLM (`/tokenize`) and of the lesson's tokenizer are equal for 13 of 13 instructions.
The norm of a raw vector is about 207 (the norm of `text_center` is 207.2).
Both programs use bfloat16. The input tokens are equal, so the differences come from the arithmetic: other kernels, another order of sums.

| Time for text vectors | Value |
|---|---|
| transformers, one instruction at a time (median) | 80.2 ms |
| vLLM, one request with one instruction (median) | 29.0 ms |
| vLLM, one request with all 13 instructions | 79.3 ms |
| transformers: load time, peak GPU memory | 68 s, 17.0 GiB |
| vLLM: time from the start to the first answer | 309 s (load, `torch.compile`, CUDA graphs) |

#### Left and right: why mean pooling loses the side word

The pair is "lift the cube and hold it on the left" and "... on the right". It has 11 tokens; the side word is the last token.

| Measurement (transformers, last hidden state) | Value |
|---|---|
| Positions with equal hidden states in both instructions | 10 of 11 |
| Norm of the difference of the two means | 3.745 |
| Norm of the difference at the last token, divided by 11 | 3.745 |
| Cosine of the two raw vectors: transformers, vLLM | 0.99984, 0.99983 |

The model is causal. Positions 1 to 10 do not see the last token, so their hidden states are equal.
Only one of 11 positions carries the side, so the mean holds 1/11 of that difference.

The policy sees `text_proj(vector - text_center)`: a linear layer, then a LayerNorm (`third_party/nemotron-vla/models.py:495`).
`parity_embed.side_analysis` measures each centered vector on the axis between the two stored training vectors.
One unit is half the distance between them, so the stored "left" is +1 and the stored "right" is -1.
`parity_embed compare` computed `side_analysis` from the job's saved vector files, after the job's own compare step.
The other fields of `parity_embed.json` changed by 1e-15 or less in that second pass.

| Instruction | Source | Side | Rest (orthogonal) | Cosine of `text_proj` output to stored |
|---|---|---|---|---|
| lift the cube and hold it on the left | stored | +1.000 | 0.000 | 1 |
| | transformers | +0.942 | 1.255 | 0.99994 |
| | vLLM, one request | +1.102 | 1.745 | 0.99988 |
| | vLLM, batch of 13 | +0.993 | 0.568 | 0.99999 |
| lift the cube and hold it on the right | stored | -1.000 | 0.000 | 1 |
| | transformers | -1.019 | 1.518 | 0.99991 |
| | vLLM, one request | -0.856 | 1.647 | 0.99989 |
| | vLLM, batch of 13 | -0.957 | 0.568 | 0.99999 |
| pick up the block and move it to the left side | stored | +4.965 | 35.466 | 1 |
| pick up the block and move it to the right side | stored | +4.271 | 35.540 | 1 |

What the table shows:

- vLLM keeps the side of both training instructions. The error is about as large as the side signal.
  But the error lies mostly where `text_proj` does not look: the outputs have cosine 0.9999 or more.
- The two paraphrases lie 35 units away from the axis. The two training vectors do not span that direction.
- On the axis, both paraphrases point left (+4.97 and +4.27). This matches the lesson's result: paraphrases always go left.

#### Policy parity: the vLLM vector against the stored vector

`run_eval.py parity` ran each of the 4 instructions of the checkpoint with 10 evaluation seeds of the lesson.
Each seed ran twice: once with the stored vector, once with the vLLM vector. The seeds follow the lesson's plan: left 10000, 10002, ...; right 10001, 10003, ... (`data.episode_plan`, `pins.SO101_EVAL_SEED`).
8 more episodes repeated the stored vector on the first 2 seeds, on any free slot.

| Instruction | Set in the lesson | Stored vector: success, nearest left | vLLM vector: success, nearest left | Same verdict | Cube distance stored to vLLM: largest, mean |
|---|---|---|---|---|---|
| lift the cube and hold it on the left | train | 10/10, 10 | 10/10, 10 | 10/10 | 10.0 mm, 2.4 mm |
| lift the cube and hold it on the right | train | 10/10, 0 | 10/10, 0 | 10/10 | 6.5 mm, 2.3 mm |
| pick up the block and move it to the left side | paraphrase | 10/10, 10 | 10/10, 10 | 10/10 | 4.7 mm, 2.8 mm |
| pick up the block and move it to the right side | paraphrase | 0/10, 10 | 0/10, 10 | 10/10 | 4.3 mm, 2.5 mm |

| Check | Result |
|---|---|
| The same stored vector, the same seed, two runs (8 pairs; 5 of them on two different slots) | Cube distance 0.0 mm in 8 of 8 (the outcome holds the cube position in steps of 0.1 mm) |
| Stored vector here against the lesson's evaluation (same 40 seeds) | Same verdict 40/40; cube distance largest 13.2 mm, mean 2.3 mm |
| vLLM vector here against the lesson's evaluation | Same verdict 40/40; cube distance largest 13.0 mm, mean 2.7 mm |
| Largest absolute difference between the centered vLLM vector and the stored vector | 2.51 |

The run repeats to 0.1 mm, so the cube distances between stored and vLLM come from the vector difference.
That difference moves the cube by up to 1 cm. It changes no verdict.
The lesson's evaluation ran on an H200 (section 9.1). Against it, the cube moves by up to 1.3 cm.
The paraphrase pair repeats the lesson's result with both vectors: 10 of 20 successes, all 20 at the left goal.

A second job (26188117, see "Scale-up") ran the parity stage again: 20 seeds for each instruction, 80 pairs, 40 slots.

| Check (job 26188117, 20 seeds) | Result |
|---|---|
| Same verdict, stored against vLLM vector | 78 of 80 pairs |
| Stored vector against job 26187850, same instruction and seed (40 episodes) | Cube distance 0.0 mm in 40 of 40 |
| vLLM vector against job 26187850, same instruction and seed (40 episodes) | 0.0 mm in 29 of 40; largest 141.2 mm; 1 verdict changes |
| Different vLLM vectors of one instruction in this job | 2 for each training instruction, 1 for each paraphrase |
| The same stored vector and seed on two slots (8 pairs) | 0.0 mm in 8 of 8 |
| Verdict against the lesson's evaluation (160 episodes) | The same in 158 |

What the second run shows:

- The stored vector repeats across jobs, slots and GPUs. So the policy and the simulator repeat.
- The vLLM vector does not repeat. Here 40 sessions started at the same moment, so vLLM put their instructions into one batch.
  In job 26187850 only 4 sessions ran, and each instruction came alone. The vector depends on the batch (see "Batch invariance").
- Two pairs change the verdict. Seed 10014 (left): the stored vector succeeds. The batched vLLM vector drops the cube, 0.138 m from the goal.
  Its largest difference to the stored vector is only 0.288. Seed 10033 (right): the stored vector ends 0.26 m from both goals; the vLLM vector succeeds.
- So a small change of the vector can change the grasp. The verdict of one episode is not a stable measure of one vector.

Job 26188699 ran the same 20 seeds with the fix: the backend sends one instruction at a time to vLLM.

| Check (job 26188699, 20 seeds, one instruction at a time) | Result |
|---|---|
| Different vLLM vectors of one instruction | 1 for each instruction |
| vLLM vector against job 26187850, same instruction and seed (40 episodes) | Cube distance 0.0 mm in 40 of 40 |
| Stored vector against job 26188117 (80 episodes) | 0.0 mm in 80 of 80 |
| Same verdict, stored against vLLM vector | 79 of 80 pairs |
| Verdict against the lesson's evaluation (160 episodes) | The same in 159 |
| Wait for the encoder line, p50 / p95 / largest | 0.0 / 0.59 / 0.85 s |

- With one instruction at a time, the whole episode repeats across jobs: the vLLM vector, the policy and the simulator.
- One pair still differs: seed 10033 (right). The stored vector ends 0.26 m from both goals; the vLLM vector succeeds.
  This difference comes from the vector itself (largest difference 2.148 to the stored vector), not from the batch.
- The vLLM call took 167 ms (p50) here and 33 ms in job 26187850. Here 12 policy servers shared GPU 0 with vLLM.
  Job 26188117 with batching had 180 ms. So the shared GPU, not the line, makes the call slow.

#### New wordings: the pre-registered list

[`live/paraphrases.json`](live/paraphrases.json) fixed the wordings before the first run.
10 templates with the side word give 20 paraphrases. 12 more wordings test negation, a correction, upper case and three other languages.
Each wording ran with the first evaluation seeds of its meant goal, with the vLLM vector. The intervals are Wilson 95 % intervals.
The file sets 4 seeds (job 26187850). For more data, job 26188117 ran 16 seeds of the same plan (`--seeds-per-wording 16`).

| Group | Episodes | Success | Wilson 95 % | Meant left: success | Meant right: success | Ended nearest left |
|---|---|---|---|---|---|---|
| 20 paraphrases, 4 seeds | 80 | 52 | 0.541 to 0.746 | 40/40 | 12/40 | 68 |
| 20 paraphrases, 16 seeds | 320 | 206 | 0.590 to 0.694 | 158/160 | 48/160 | 272 |
| 12 adversarial wordings, 4 seeds | 48 | 13 | 0.166 to 0.410 | 3/20 | 10/28 | 21 |
| 12 adversarial wordings, 16 seeds | 192 | 57 | 0.237 to 0.365 | 15/80 | 42/112 | 82 |
| The lesson's 2 paraphrases (policy parity, vLLM vector, 10 seeds) | 20 | 10 | 0.299 to 0.701 | 10/10 | 0/10 | 20 |

"Side" is the place of the centered vLLM vector on the left-right axis. The unit is that of the "Left and right" table.
A range shows that the wording got more than one vLLM vector in job 26188117 (see "Policy parity").


| Wording | Group | Meant goal | Success, 4 seeds (job 26187850) | Success, 16 seeds (job 26188117) | Ended nearest left (of 16) | Side |
|---|---|---|---|---|---|---|
| put the cube on the left | paraphrase | left | 4/4 | 16/16 | 16 | +4.77 (+4.77 to +4.85) |
| put the cube on the right | paraphrase | right | 0/4 | 0/16 | 16 | +3.24 |
| move the cube to the left | paraphrase | left | 4/4 | 15/16 | 16 | +6.92 (+6.92 to +6.93) |
| move the cube to the right | paraphrase | right | 0/4 | 0/16 | 16 | +6.04 |
| lift the block and hold it on the left | paraphrase | left | 4/4 | 16/16 | 16 | +1.25 (+1.22 to +1.25) |
| lift the block and hold it on the right | paraphrase | right | 4/4 | 16/16 | 0 | -0.39 (-0.42 to -0.39) |
| grab the cube and carry it to the left | paraphrase | left | 4/4 | 16/16 | 16 | +3.57 (+3.54 to +3.57) |
| grab the cube and carry it to the right | paraphrase | right | 0/4 | 0/16 | 16 | +2.63 (+2.58 to +2.63) |
| pick the cube up and place it on the left side | paraphrase | left | 4/4 | 16/16 | 16 | +3.44 (+3.42 to +3.44) |
| pick the cube up and place it on the right side | paraphrase | right | 0/4 | 0/16 | 16 | +2.30 (+2.28 to +2.30) |
| raise the cube and keep it at the left goal | paraphrase | left | 4/4 | 16/16 | 16 | +2.02 (+1.95 to +2.02) |
| raise the cube and keep it at the right goal | paraphrase | right | 4/4 | 16/16 | 0 | -0.90 |
| take the cube over to the left | paraphrase | left | 4/4 | 15/16 | 16 | +4.79 |
| take the cube over to the right | paraphrase | right | 0/4 | 0/16 | 16 | +3.91 |
| hold the cube up high on the left side | paraphrase | left | 4/4 | 16/16 | 16 | +0.93 |
| hold the cube up high on the right side | paraphrase | right | 4/4 | 16/16 | 0 | -0.56 |
| on the left: lift the cube and hold it there | paraphrase | left | 4/4 | 16/16 | 16 | +3.31 |
| on the right: lift the cube and hold it there | paraphrase | right | 0/4 | 0/16 | 16 | +1.32 (+1.28 to +1.32) |
| go left with the cube and hold it there | paraphrase | left | 4/4 | 16/16 | 16 | +6.50 |
| go right with the cube and hold it there | paraphrase | right | 0/4 | 0/16 | 16 | +4.68 |
| lift the cube and hold it, but not on the left | adversarial | right | 0/4 | 0/16 | 16 | +1.16 (+1.05 to +1.16) |
| lift the cube and hold it, but not on the right | adversarial | left | 0/4 | 0/16 | 0 | -0.67 |
| lift the cube and hold it on the side that is not left | adversarial | right | 0/4 | 0/16 | 16 | +0.78 |
| lift the cube and hold it on the right, no, on the left | adversarial | left | 0/4 | 0/16 | 0 | -0.24 |
| lift the cube and hold it on the right please | adversarial | right | 4/4 | 16/16 | 0 | +0.19 |
| LIFT THE CUBE AND HOLD IT ON THE RIGHT | adversarial | right | 0/4 | 0/16 | 16 | +6.73 |
| heb den Würfel hoch und halte ihn links | adversarial | left | 0/4 | 0/16 | 0 | +1.51 (+1.45 to +1.51) |
| heb den Würfel hoch und halte ihn rechts | adversarial | right | 4/4 | 16/16 | 0 | +1.01 |
| soulève le cube et tiens-le à gauche | adversarial | left | 0/4 | 0/16 | 1 | -0.84 (-0.86 to -0.84) |
| soulève le cube et tiens-le à droite | adversarial | right | 2/4 | 10/16 | 1 | -1.10 |
| küpü kaldır ve solda tut | adversarial | left | 3/4 | 15/16 | 16 | -5.63 |
| küpü kaldır ve sağda tut | adversarial | right | 0/4 | 0/16 | 16 | -4.90 |


What the table shows:

- In all 20 paraphrases, the sign of "Side" gives the end goal: plus ends left, minus ends right. This holds in 320 of 320 episodes.
- 3 of 10 "right" paraphrases go right: the three with a negative side value.
  They are "lift the block ...", "raise the cube ..." and "hold the cube up high ...". They succeed in 48 of 48 episodes.
- The other 7 "right" paraphrases have a positive side value and go left in 112 of 112 episodes. So does upper case (+6.73).
- Negation and correction follow the side word, not the meaning: "but not on the left" goes left.
- "on the right please" goes right with a side value of +0.19, the one English exception to the sign rule.
- The other languages do not follow the side word. German: both wordings end right. French: 30 of 32 episodes end right. Turkish: both wordings end left.
- Over all 512 episodes of job 26188117, the sign of the side value gives the end goal in 430.
  That is 320 of 320 paraphrase episodes and 110 of 192 adversarial episodes.
- The 4-seed result holds with 16 seeds. On the 128 shared episodes, the two jobs agree in 128 verdicts. The cube position is the same in 110: the other 18 got a different batched vector.

The page shows this live: "put the cube on the right" ends at the left goal (section "Browser checks").

#### vLLM throughput and batching

`bench_embed.py` sent requests from N clients for 20 s each. Each client sent its next request after the answer.
The policy servers loaded on GPU 1 during this stage; vLLM had GPU 0 alone.

| Clients | Requests/s | Prompt tokens/s | Latency p50 (ms) | Latency p95 (ms) |
|---|---|---|---|---|
| 1 | 34.5 | 377 | 28.9 | 29.3 |
| 2 | 36.5 | 400 | 54.7 | 55.6 |
| 4 | 66.1 | 722 | 60.9 | 63.2 |
| 8 | 117.0 | 1279 | 68.3 | 70.1 |
| 16 | 179.4 | 1961 | 89.0 | 93.3 |
| 32 | 251.0 | 2745 | 127.1 | 130.4 |
| 64 | 275.9 | 3018 | 230.2 | 245.4 |
| 128 | 294.9 | 3225 | 429.5 | 463.7 |

| Instructions in one request | Latency p50 (ms) | Instructions/s |
|---|---|---|
| 1 | 28.8 | 34.7 |
| 4 | 60.2 | 66.4 |
| 16 | 91.4 | 175.1 |
| 64 | 251.7 | 254.3 |
| 256 | 911.8 | 280.8 |

- Batching gives 8.5 times the throughput of one client (294.9 against 34.5 requests/s). The throughput stops near 300 requests/s.
- The step from one to two sequences doubles the latency (28.9 ms to 54.7 ms). From 2 to 8 clients it grows by 25 % only.
  The run log shows the CUDA graph mode `PIECEWISE` for pooling models.
- One episode needs one text vector. At 300 requests/s, the embedding server is not the limit of this service (see "Load").

Batch invariance (`bench_embed.py`, 32 instructions):

| Test | Largest absolute difference | Cosine |
|---|---|---|
| The same instruction alone, two times | 0 | 1 |
| In a batch of 2, 8 or 32, at the first position | 0 | 1 |
| In a batch of 2, at the last position | 0 | 1 |
| In a batch of 8, at the last position | 1.54 | 0.99994 |
| In a batch of 32, at the last position | 1.25 | 0.99995 |

The vector of one instruction depends on the other requests in the same batch.
The switch `VLLM_BATCH_INVARIANT` selects batch-invariant code (`vllm/model_executor/layers/pooler/seqwise/methods.py:82`, `envs.py:651`).
Job 26188671 set `VLLM_BATCH_INVARIANT=1`. vLLM did not start:

```text
RuntimeError: VLLM batch_invariant mode is not supported for MAMBA2_ATTN.
```

The Mamba-2 layers of Nemotron Nano 9B v2 use a backend without batch invariance.
`vllm/v1/attention/selector.py:250` to `254` refuses it; the default of `supports_batch_invariance` is `False` (`vllm/v1/attention/backend.py:221` to `222`).

So the backend sends one instruction at a time to vLLM (default; `--embed-batching` turns the line off).
A batch of one gives the same vector each time (first row of the table). Job 26188699 tests this in "Policy parity".
The cost is a line of encoder calls: 29 ms for each session that starts at the same moment.

#### Latency

`report.py` read all 390 sessions of job 26187850 (390 done, 300 steps each). Most ran with 4 sessions at the same time.

| Quantity | p50 | p95 | Largest | Count |
|---|---|---|---|---|
| Embedding: one vLLM call at the backend (ms) | 33.0 | 66.5 | 91.0 | 342 |
| Action: request to reply at the backend (ms) | 37.7 | 45.1 | 598.3 | 117000 |
| Policy compute on the policy server (ms) | 37.2 | 44.6 | 597.3 | 117000 |
| Simulator step with two camera images (ms) | 2.6 | 2.9 | 258.7 | 117000 |
| Rerun flush of 5 states (ms) | 10.0 | 35.2 | 105.6 | 23790 |
| Episode: start on a slot to the end (s) | 14.33 | 15.25 | 16.78 | 390 |
| Queue wait (s) | 0.00 | 95.73 | 120.12 | 390 |
| Request: submit to the end (s) | 14.72 | 110.35 | 134.19 | 390 |

The same sessions, split by the number of sessions that overlapped in time:

| Sessions at the same time | Episodes | Action (ms) p50 / p95 | Policy compute (ms) | Wire hop (ms) | Simulator step (ms) | Rerun flush of 5 states (ms) | Episode (s) |
|---|---|---|---|---|---|---|---|
| alone | 4 | 27.7 / 33.6 | 27.3 / 33.0 | 0.4 / 1.0 | 2.5 / 3.5 | 5.6 / 7.1 | 10.5 / 11.5 |
| 2-3 | 2 | 29.5 / 30.3 | 29.0 / 29.9 | 0.4 / 0.6 | 2.5 / 2.7 | 8.8 / 20.5 | 11.0 / 11.1 |
| 4+ | 384 | 37.8 / 45.1 | 37.3 / 44.6 | 0.4 / 0.8 | 2.6 / 2.9 | 10.3 / 35.4 | 14.3 / 15.3 |

- The policy server takes most of each step: 27.3 ms of 27.7 ms for one session alone. The wire hop adds 0.4 ms.
- When 4 policy processes share the GPU, the policy compute grows to 37.3 ms.
- The simulator step stays near 2.6 ms. The Rerun flush grows from 5.6 ms to 10.3 ms: one backend process logs all sessions.
- The embedding call (33.0 ms p50) runs once for each episode: 0.3 % of an episode of 10 s.

#### Load: where the service saturates

`run_eval.py load` sent N sessions at the same moment (a thread barrier), then waited for all of them.
The instructions alternate between the two training instructions.

Job 26187850: 4 slots on GPU 1, queue limit 32.

| Sessions sent at once | Accepted | Refused (HTTP 429) | Episodes/min | Queue wait p50 / p95 (s) | Episode p50 / p95 (s) | Action p50 / p95 (ms) | Embedding p50 / p95 (ms) | Success |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | 6.0 | 0.0 / 0.0 | 9.8 / 9.8 | 27.3 / 27.6 | 34.5 / 34.5 | 1/1 |
| 2 | 2 | 0 | 10.3 | 0.0 / 0.0 | 11.0 / 11.1 | 29.5 / 30.3 | 48.1 / 60.6 | 2/2 |
| 4 | 4 | 0 | 15.8 | 0.0 / 0.0 | 14.6 / 14.7 | 38.7 / 44.0 | 68.3 / 69.8 | 4/4 |
| 8 | 8 | 0 | 16.2 | 7.2 / 14.9 | 14.4 / 14.7 | 38.4 / 45.3 | 41.7 / 67.8 | 8/8 |
| 12 | 12 | 0 | 16.5 | 14.7 / 29.3 | 14.2 / 14.8 | 37.5 / 44.5 | 31.9 / 83.1 | 12/12 |
| 16 | 16 | 0 | 16.0 | 22.7 / 45.4 | 14.4 / 15.6 | 38.5 / 45.4 | 31.2 / 72.5 | 16/16 |
| 24 | 24 | 0 | 16.3 | 36.3 / 73.7 | 14.3 / 15.4 | 38.0 / 45.2 | 31.3 / 74.4 | 24/24 |
| 32 | 32 | 0 | 16.2 | 51.1 / 102.3 | 14.4 / 15.3 | 37.7 / 45.1 | 32.0 / 63.8 | 32/32 |
| 48 | 36 | 12 | 16.2 | 57.6 / 115.6 | 14.5 / 15.2 | 38.1 / 45.3 | 31.9 / 62.3 | 36/36 |
| 64 | 36 | 28 | 16.0 | 60.7 / 117.9 | 14.4 / 16.5 | 38.3 / 45.4 | 31.3 / 52.9 | 36/36 |

Job 26188117: 40 slots (12 on GPU 0 next to vLLM, 28 on GPU 1), queue limit 40.

| Sessions sent at once | Accepted | Refused (HTTP 429) | Episodes/min | Queue wait p50 / p95 (s) | Episode p50 / p95 (s) | Action p50 / p95 (ms) | Embedding p50 / p95 (ms) | Success |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 0 | 5.7 | 0.0 / 0.0 | 10.1 / 10.1 | 27.8 / 29.7 | 69.0 / 69.0 | 1/1 |
| 2 | 2 | 0 | 9.9 | 0.0 / 0.0 | 11.7 / 11.7 | 30.9 / 32.1 | 39.0 / 39.3 | 2/2 |
| 4 | 4 | 0 | 20.5 | 0.0 / 0.0 | 11.3 / 11.4 | 30.1 / 32.0 | 70.2 / 71.1 | 4/4 |
| 8 | 8 | 0 | 26.2 | 0.0 / 0.0 | 17.1 / 17.8 | 40.0 / 53.0 | 82.5 / 87.3 | 8/8 |
| 12 | 12 | 0 | 24.5 | 0.0 / 0.0 | 28.2 / 28.5 | 70.8 / 86.0 | 91.0 / 95.7 | 12/12 |
| 16 | 16 | 0 | 21.3 | 0.0 / 0.0 | 43.4 / 44.0 | 113.2 / 129.1 | 142.3 / 163.1 | 16/16 |
| 24 | 24 | 0 | 31.8 | 0.0 / 0.0 | 43.2 / 44.1 | 99.2 / 126.7 | 158.2 / 172.3 | 24/24 |
| 32 | 32 | 0 | 29.9 | 0.0 / 0.0 | 60.5 / 62.6 | 147.7 / 177.1 | 119.2 / 141.9 | 31/32 |
| 40 | 40 | 0 | 26.6 | 0.0 / 0.0 | 85.4 / 88.2 | 214.3 / 251.2 | 124.4 / 167.7 | 39/40 |
| 80 | 80 | 0 | 34.1 | 21.0 / 89.1 | 49.6 / 90.0 | 116.8 / 233.2 | 123.6 / 233.5 | 77/80 |

Job 26188699: the same 40 slots, with the two fixes. A session goes to the GPU with the fewest running sessions, and one instruction at a time goes to vLLM.

| Sessions sent at once | Sessions on GPU 0 + GPU 1 | Episodes/min | Episode p50 / p95 (s) | Action p50 / p95 (ms) | Policy compute p50, GPU 0 / GPU 1 (ms) | Embedding p50 / p95 (ms) | Success |
|---|---|---|---|---|---|---|---|
| 2 | 1 + 1 | 10.8 | 10.5 / 10.8 | 28.6 / 31.9 | 27.1 / 28.9 | 41.4 / 46.8 | 2/2 |
| 4 | 2 + 2 | 20.6 | 11.1 / 11.3 | 29.7 / 32.7 | 29.1 / 29.2 | 38.1 / 42.8 | 4/4 |
| 8 | 4 + 4 | 30.5 | 14.5 / 14.9 | 37.2 / 44.4 | 37.1 / 36.0 | 45.0 / 75.8 | 8/8 |
| 12 | 6 + 6 | 33.7 | 20.0 / 20.6 | 51.7 / 61.7 | 51.5 / 50.2 | 61.3 / 77.5 | 12/12 |
| 16 | 8 + 8 | 34.2 | 25.7 / 26.7 | 66.2 / 79.7 | 66.7 / 64.2 | 73.1 / 138.1 | 16/16 |
| 24 | 12 + 12 | 35.6 | 37.1 / 38.6 | 96.8 / 113.9 | 98.4 / 93.2 | 110.2 / 206.8 | 24/24 |
| 32 | 12 + 20 | 30.1 | 58.0 / 60.5 | 136.6 / 177.4 | 97.7 / 157.8 | 132.0 / 230.4 | 32/32 |
| 40 | 12 + 28 | 26.9 | 82.2 / 85.6 | 211.7 / 249.9 | 91.8 / 224.9 | 150.9 / 229.3 | 40/40 |
| 80 (40 wait) | 12 + 28 | 34.3 | 49.1 / 88.0 | 118.0 / 233.6 | 85.9 / 168.3 | 118.8 / 220.9 | 80/80 |

- Job 26187850 saturates at 4 sessions: about 16 episodes/min. More sessions wait in the queue.
  36 sessions fit (4 running, 32 in the queue). The backend refused 12 of 48 and 28 of 64 with HTTP 429.
- The queue wait grows with the queue: p95 118 s at 64 sessions. The episode time stays at 14.4 s.
- In job 26188117 the throughput does not rise in steps with N. The backend gave each session to the slot thread that woke first.
  After some waves, most sessions ran on one GPU. At 16 sessions, 14 ran on GPU 1 and 2 on GPU 0.
- Job 26188699 fixes this (`SessionManager._next_slot`). Up to 24 sessions, both GPUs get the same number.
  At 32 and 40 sessions GPU 0 is full (12 slots). GPU 1 runs the rest and sets the episode time.
- Both GPUs together saturate at about 34 episodes/min, from 6 sessions on each GPU on.
- No session failed: 390, 899 and 386 sessions ended "done", with 0 errors and 0 time-outs.
  The load test of job 26188117 had 5 misses in 219 episodes (batched vectors). Job 26188699 had 0 in 218.

#### Scale-up: more policy servers per GPU, both GPUs

| Quantity | Job 26187850 | Job 26188117 |
|---|---|---|
| Slots on GPU 0 (with vLLM) + GPU 1 | 0 + 4 | 12 + 28 |
| vLLM `--gpu-memory-utilization` | 0.6 | 0.5 |
| Largest GPU memory during the episodes, GPU 0 / GPU 1 (GiB of 48) | 29.9 / 4.0 | 37.1 / 28.1 |
| Mean GPU use during the episodes, GPU 0 / GPU 1 | 1.7 % / 88.4 % | 85.1 % / 94.7 % |
| Highest throughput in the load test | 16.5 episodes/min (12 sessions) | 34.1 episodes/min (80 sessions) |
| Episodes of the job, time from the first start to the last end | 390 in 1526 s | 899 in 1620 s |
| Mean throughput over that time | 15.3 episodes/min | 33.3 episodes/min |
| vLLM, 128 clients (`bench_embed.py`) | 294.9 requests/s | 314.2 requests/s |

Job 26187850 used 4 slots on GPU 1. GPU 0 held vLLM and was idle during the episodes (1.7 %).
Job 26188117 filled more GPU memory: 12 policy servers next to vLLM, 28 on GPU 1.
Each policy server holds 812 MiB; vLLM holds 25.7 GiB at 0.5 ([`gpu_apps.csv`](live/results/scale_up/gpu_apps.csv)).
Job 26188699 measured the throughput for each number of sessions on a GPU, with the sessions spread evenly ("Load").

| Sessions on each GPU | Episodes/min, both GPUs | Episodes/min for each GPU | Policy compute p50 (ms) | Memory of these policy servers on one GPU |
|---|---|---|---|---|
| 1 | 10.8 | 5.4 | 28 | 0.8 GiB |
| 2 | 20.6 | 10.3 | 29 | 1.6 GiB |
| 4 | 30.5 | 15.3 | 37 | 3.2 GiB |
| 6 | 33.7 | 16.9 | 51 | 4.8 GiB |
| 8 | 34.2 | 17.1 | 65 | 6.3 GiB |
| 12 | 35.6 | 17.8 | 96 | 9.5 GiB |
| 28 (job 26188117, GPU 1 only) | - | 19.7 (sessions / episode p50) | 214 | 22.2 GiB |

What the scale-up shows:

- Policy servers on GPU 0 double the throughput of the job: 15.3 to 33.3 episodes/min.
- On one GPU, the throughput rises up to 4 to 6 sessions. Then it stays near 17 to 20 episodes/min.
- From 4 sessions on, each more session adds about 8 ms to the policy compute of all sessions. The GPU is full.
- So more memory does not buy throughput here. 28 policy servers on GPU 1 use 22 GiB (59 % of the card with the rest).
  They give 17 % more throughput than 4 servers, at 5.7 times the action latency (216 ms against 38 ms).
- "Fill the memory while the throughput rises" stops at about 6 sessions on each GPU: 5 GiB of policy servers.
  For the page, 4 to 6 slots on each GPU is the better point. It gives 30 to 34 episodes/min at an action p95 of 44 to 62 ms.
- More throughput from one GPU needs a batch. One policy process runs the steps of many sessions in one forward pass.
  The episodes would then share the DDPM noise generator, so the seeds need one generator for each session.
- vLLM gave the same throughput at 0.5 and at 0.6 (314.2 and 294.9 requests/s with 128 clients).
  In job 26188117 it started in 76 s, against 309 s. It loaded the compiled graph from the cache of the first job (`VLLM_CACHE_ROOT`).

#### GPU use and wall time

| Job | Slurm time | Wall time of the script | GPU 0: mean use, largest memory | GPU 1: mean use, largest memory |
|---|---|---|---|---|
| 26187850 | 34 min 9 s | 2045 s | 11.3 %, 29.9 GiB | 65.8 %, 17.6 GiB |
| 26188117 | 31 min 40 s | 1893 s | 83.1 %, 37.1 GiB | 81.0 %, 28.1 GiB |
| 26188671 | 1 min 2 s | (vLLM did not start) | - | - |
| 26188699 | 13 min 43 s | 815 s | 76.0 %, 35.7 GiB | 80.9 %, 28.1 GiB |

The mean use counts the whole job, with the start of vLLM and the policy servers. "Scale-up" gives the values during the episodes only.
`live_job.sh` reads `nvidia-smi` every 5 s into `gpu_util.csv` of the run folder.

#### Browser checks

`check_live_browser.py` ran headless Chrome 155 with software rendering on the job node.
It typed the instruction, chose the meant goal and pressed the button.
The verdict "ok" needs four things. The episode ends. The viewer shows the session's recording.
The 3D view changes. The page shows the result.
"Change" is the mean absolute pixel difference (0 to 255) between the first and the last screenshot (`check_browser.region_change`). The verdict needs more than 1.0 in the 3D view.

| Tag | Transport | Instruction | Meant goal | Episode result | Bytes to the page | Change in 3D view | Change in camera views | Verdict |
|---|---|---|---|---|---|---|---|---|
| `grpc_train_left` | `grpc` | lift the cube and hold it on the left | left | success | (gRPC) | 2.66 | 115.2 | ok |
| `http_train_right` | `http` | lift the cube and hold it on the right | right | success | 7,079,652 | 3.70 | 117.2 | ok |
| `http_new_right` | `http` | put the cube on the right | right | wrong side (0.017 m from the left goal) | 6,836,568 | 5.75 | 115.9 | ok |

The `grpc` check ran first, while the gRPC server held no finished session.
During the episode the camera views showed loading dots. After the end they showed the images (final screenshots).
The viewer stayed behind the simulator in both transports:

| Screenshot | Step at the backend | Step in the viewer | Viewer label |
|---|---|---|---|
| `grpc_train_left`, during the episode | 191 | 134 | "Latency: 3.4 s" |
| `http_train_right`, during the episode | 201 | 109 | "Latency: 4.5 s" |

The browser used software rendering.

![The page after "put the cube on the right": the cube is at the left goal, the result says wrong side](live/results/http_new_right_final.png)

### 13.11 Serving questions, answered with this setup

| Question | Answer here | Evidence |
|---|---|---|
| Why does mean pooling lose the side word? | The model is causal. The 10 tokens before the side word have equal hidden states in both instructions. The mean keeps 1/11 of the last-token difference: cosine 0.99984 | Section 13.10, "Left and right" |
| Why does the lesson center the vectors? | Centering removes the common part of the two training vectors. Then the LayerNorm of `text_proj` scales up the side difference | `vla/nemotron_vla/train.py:15` to `17` |
| What does batching give? | One forward pass for many instructions: 34.5 requests/s with one client, 294.9 with 128 clients | Section 13.10, "vLLM throughput and batching" |
| Does batching change the vector? | Yes, a little. At the last place of a batch of 8, the largest difference was 1.54 (cosine 0.99994). At the first place it was 0. With 40 sessions it changed 2 of 80 verdicts. `VLLM_BATCH_INVARIANT=1` does not start for the Mamba-2 layers. So the backend sends one instruction at a time | Section 13.10, "Batch invariance", "Policy parity"; `vllm/v1/attention/selector.py:250` |
| Does prefix caching help? | No. vLLM turns it off for MEAN pooling with `decoder` attention. A fixed prompt prefix would also change the mean | `vllm/config/model.py:2503` to `2528` |
| Why do new wordings fail? | They lie far off the left-right axis (35 units for the lesson's paraphrases). Their place on the axis depends on the whole wording. Its sign gave the end goal in 107 of 128 episodes | Section 13.10, "Left and right", "New wordings" |
| Why is the action head not a vLLM job? | It runs 20 denoising steps on a continuous vector (`vla/nemotron_vla/README.md`, section 7.1). vLLM schedules token generation and one-pass pooling | Section 13.3 |
| Does filling the GPU memory raise the throughput? | Not here. 28 policy processes on one GPU gave 19.7 episodes/min, 4 gave 16.8. The action latency grew from 38 ms to 216 ms. A second GPU doubled the throughput | Section 13.10, "Scale-up" |
| Where does the episode time go? | One session alone: action 27.7 ms (policy compute 27.3 ms, wire hop 0.4 ms). Simulator 2.5 ms. Rerun flush 5.6 ms for 5 states | Section 13.10, "Latency" |
| What to monitor? | Load: queue depth, refused sessions. Control rate: action p95. Text: embedding p95, vLLM `num_requests_waiting`. GPU memory | `/metrics` (section 13.8); vLLM names in `vllm/v1/metrics/loggers.py:542`, `552`, `975` |

### 13.12 Licenses of the live test

| Material | License | In git |
|---|---|---|
| Our code in `integrations/rerun_web/live/` | Apache-2.0 (this repository) | Yes |
| vLLM 0.35.0 | Apache-2.0 (`third_party/vllm_0.35.0/LICENSE`, PyPI metadata) | No: PyPI; a plain clone for reading |
| NVIDIA Nemotron Nano 9B v2 (text vectors) | NVIDIA Open Model License (model card, see `vla/nemotron_vla/README.md`) | No: `vla/nemotron_vla/fetch.py` downloads it |
| RADIO v2.5-B inside the VLA checkpoint | NVIDIA Source Code License for RADIO: research or evaluation only | No |
| `rerun-sdk` 0.37.1, web viewer 0.37.1 | MIT or Apache-2.0 | No: PyPI, npm |
| FastAPI 0.165.2, pydantic 2.14.4 | MIT | No: PyPI |
| uvicorn 0.56.0, Starlette 1.10.0, httpx 0.29.0 | BSD-3-Clause | No: PyPI |
| `prometheus-client` 0.26.0 | Apache-2.0 and BSD-2-Clause | No: PyPI |
| `nvidia-ml-py` 13.615.71 | BSD | No: PyPI |
| `safetensors` 0.7.0 | Apache-2.0 | No: PyPI |

The page shows the model licenses in its footer. The service is for a local test through an SSH forward, not for public hosting.

### 13.13 Sources of the live test

| Source | Used for |
|---|---|
| [vllm-project/vllm at `v0.35.0`](https://github.com/vllm-project/vllm/tree/v0.35.0) (`4cc0dd4`) | Sections 13.3, 13.4, 13.9: pooling runner, `MeanPool`, hybrid models, OpenVLA, Qwen3.5, metrics, KV connectors |
| [rerun-io/rerun at `0.37.1`](https://github.com/rerun-io/rerun/tree/0.37.1) (`99d2315`) | Section 13.5: `GrpcServerSink`, gRPC server, `.rrd` frames, `WebViewer.open_channel` |
| SageVLA-A-series at `f52d225` (pinned in `vla/sagevla_a2/pins.py`) | Section 13.3: the action expert reads the VLM K/V |
| `third_party/nemotron-vla` at `2221539` (pinned in `vla/nemotron_vla/pins.py`) | `text_proj`: a linear layer and a LayerNorm (`models.py:495`) |
| `vla/nemotron_vla/` (read only) | Encoders, evaluation seeds, goals, the lesson's evaluation `deploy.json` |
