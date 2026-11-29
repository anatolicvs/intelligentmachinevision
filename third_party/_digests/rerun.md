# Rerun 0.44.0

A path that starts with `docs/`, `examples/`, `crates/`, `rerun_js/` or `ARCHITECTURE.md` is below `third_party/rerun/`.
"Measured" means: we ran it on 2026-11-28 with rerun-sdk 0.44.0 on our cluster. "Ours" marks our own result.
`$IMV_DATA` is the folder for large data outside the repository ([`tools/env.sh`](../../tools/env.sh), default `~/imv_data`).
The lab that uses this digest is [`perception/object_map/`](../../perception/object_map/README.md).

## 1. Overview

| Item | Value |
|---|---|
| What | A data layer for robot data: log, store, view and query multimodal data over time. |
| Upstream | <https://github.com/rerun-io/rerun> |
| Tag and commit | `0.44.0`, commit `f346ba2` (2026-11-25, "Bump versions to 0.44.0"). |
| License | `LICENSE-MIT` and `LICENSE-APACHE` in the root of the checkout. |
| Checkout | `third_party/rerun`: a git submodule of this repository (entry in `.gitmodules`, gitlink `f346ba2`). Read only. |
| Old path | `$IMV_DATA/rerun` is a link back to `third_party/rerun` (measured with `readlink`). |
| LFS state | LFS files are pointers: `*.urdf`, `*.stl`, `*.mcap`, `*.mp4` and more (`.gitattributes`). |
| Installed | uv venv `$IMV_DATA/rerun_env/venv`: `rerun-sdk[catalog]==0.44.0`. |
| CLI | `rerun-cli 0.44.0`, built from `f346ba2`. It runs on glibc 2.34 (measured on a V100 node). |
| Older install | `third_party/mujoco_playground/.venv` has rerun-sdk 0.42.0. We did not change it. |

Three ideas carry the whole system:

- You log to an entity path. Each log call adds values of components at a time.
- The data goes to a file (`.rrd`) or over gRPC to a Viewer. The format is the same.
- A recording is a small database. You can read it back as a dataframe.

## 2. Core Architecture

```mermaid
flowchart LR
    C["Your code<br/>rr.log, rr.send_columns"] --> B["Micro-batcher<br/>rows to chunks"]
    B --> F[".rrd file<br/>rr.save"]
    B --> G["gRPC, port 9876<br/>rr.connect_grpc, rr.serve_grpc"]
    F --> NV["Native Viewer<br/>rerun FILE.rrd"]
    F --> WV["Web Viewer (Wasm)<br/>page plus .rrd over HTTP"]
    G --> NV
    G --> WV
    F --> R["RrdReader<br/>ChunkStore.reader"]
    F --> S["Catalog server<br/>rerun server, rr.server.Server"]
    R --> D["DataFusion dataframe<br/>pandas, Polars, Arrow"]
    S --> D
    BP["Blueprint<br/>layout, also in the .rrd"] --> NV
    BP --> WV
```

| Part | What it does | Source |
|---|---|---|
| Logging SDK | Runs in your program. Python, Rust and C++. It encodes the data with Apache Arrow. | `ARCHITECTURE.md:17-23` |
| Chunk | An Arrow table: time columns and component columns of one entity. All data is in chunks. | `docs/content/logging-and-ingestion/chunks-and-rrd/chunks.md:7-15` |
| Viewer | Shows the data. Native program, or Wasm in a browser. It holds a chunk store in memory. | `docs/content/getting-started/how-does-rerun-work.md:22-33` |
| Catalog server | Indexes `.rrd` files as datasets and segments. Local: `rerun server`. | `how-does-rerun-work.md:37-48` |
| Catalog SDK | Python library `rerun.catalog` for queries on a catalog server. | `how-does-rerun-work.md:50-52` |
| CLI `rerun` | One binary: Viewer, local server, `.rrd` tools, web Viewer. It comes with the Python package. | `how-does-rerun-work.md:176-194` |

## 3. Terms

| Term | Meaning | Source |
|---|---|---|
| Recording | One stream of logged data. Often one `.rrd` file. | `docs/content/logging-and-ingestion/data-model/recordings.md:10` |
| Application id | A name that you choose. Recordings with one application id share one blueprint. | `recordings.md:98-111` |
| Recording id | Identity of one recording. Random by default. Equal ids merge in the Viewer. | `recordings.md:18-24`, `recordings.md:123-126` |
| Entity | A "thing" that you log. It is like a folder. | `docs/content/logging-and-ingestion/data-model/entity-component.md:13-18` |
| Entity path | The name of an entity, with `/` between the parts. | `docs/content/logging-and-ingestion/data-model/entity-path.md:8-19` |
| Component | The data of an entity: a position, a color. It is like a file in the folder. | `entity-component.md:15-18` |
| Archetype | A named set of components, for example `Points3D`. The name selects the visualizer. | `docs/content/logging-and-ingestion/data-model/archetypes.md:7-9`, `archetypes.md:29-30` |
| Batch, instance | Each component value is a list. One element of the list is an instance. | `docs/content/logging-and-ingestion/data-model/batches.md:7`, `batches.md:33` |
| Timeline | An index for the data: a sequence, a timestamp or a duration. | `docs/content/logging-and-ingestion/data-model/timelines.md:23-26` |
| Static data | Data that is on all timelines. It hides temporal data of the same component. | `docs/content/logging-and-ingestion/data-model/static.md:8` |
| Blueprint | The layout of the Viewer: which views, where, with which settings. | `docs/content/viewer/blueprints.md:9`, `blueprints.md:19-20` |
| Sink | The place where the SDK sends the data: a file, a Viewer, a server. | `docs/content/logging-and-ingestion/sinks-and-modes/operating-modes.md:16-18` |

## 4. Data Model

| Concept | Meaning | Rule that matters | Source |
|---|---|---|---|
| Entity path | A path like `/belief/objects/007`. | An entity can be empty. A log call works like `mkdir -p`. | `entity-path.md:33-41` |
| Hierarchy | The path tree has meaning. | It drives transforms, the annotation context, view contents and recursive clears. | `entity-path.md:56-63` |
| Reserved paths | Paths that start with `__`. | Rerun keeps properties in `__properties`. Do not log there. | `entity-path.md:97-101` |
| Entity count | Each entity has a cost in the Viewer. | Batch instances in one entity. One entity for each tracked object is fine. | `entity-path.md:103-114` |
| Column name | Entity path, archetype, field. | `/lidar:Points3D:positions`. Two archetypes can share one entity. | `archetypes.md:24-25`, `archetypes.md:36-38` |
| Fields | Required, recommended, optional. | Nothing checks the groups at log time. | `archetypes.md:40-48` |
| Batch join | The nth color belongs to the nth position. | A shorter batch repeats its last value ("clamping"). | `batches.md:44-62` |
| Timelines | You set the time, then you log. | Index values are `i64`. The SDK adds `log_time` by default. | `timelines.md:9-15`, `timelines.md:45-49` |
| Static | "Scene setting" data. | A `.rrd` file keeps each static write. The Viewer keeps the newest. | `static.md:29-43`, `static.md:95-99` |
| Latest-at | The Viewer shows the newest value at or before the time cursor. | Components update one by one ("partial updates"). | `docs/content/logging-and-ingestion/data-model/latest-at.md:38-40`, `latest-at.md:58-60` |
| Range query | All values in a time window. | Plots use it. | `latest-at.md:50-53` |
| Clear | A tombstone. It hides older data from that time on. | The data stays in the recording. A range query still returns it. | `docs/content/logging-and-ingestion/send-data/clears.md:35-39`, `docs/content/reference/types/archetypes/clear.md:8-16` |
| Entity transform | `Transform3D` relates an entity to its parent path. | Identity transforms connect the entities when you log no transform. | `docs/content/logging-and-ingestion/data-model/transforms.md:16-19` |
| Named frames | Frames with names, as in ROS tf2. | `CoordinateFrame` binds an entity. A frame has one parent. | `transforms.md:31-43`, `transforms.md:61-66` |
| Implicit frames | Each entity path has a frame `tf#/path`. | Mixing named and implicit frames works. Upstream does not recommend it. | `transforms.md:84-92`, `transforms.md:111-114` |
| Reset rule | A new `Transform3D` replaces the full transform. | It is not a partial update. | `docs/content/reference/types/archetypes/transform3d.md:13-16` |
| Rotation | Quaternions are `xyzw`. | Transforms are 32-bit floats. Subtract a local origin from large coordinates. | `transforms.md:232-242` |
| Pinhole | A camera is a transform from 3D to 2D. | Default axes `RDF`: x right, y down, z forward. | `transforms.md:128-143`, `transforms.md:191-192` |
| Depth in 3D | A `DepthImage` below a pinhole becomes a point cloud in 3D views. | No code is necessary. | `transforms.md:159` |
| 3D in 2D | A 2D view can show 3D data. | The pinhole must be at the origin of the view. | `transforms.md:135-138` |
| Instance poses | Poses for the instances of one entity. | They do not go down the tree. | `transforms.md:198-209` |
| Annotation context | A table: class id to label and color. | An entity uses the context of its nearest ancestor. Log it as static. | `docs/content/viewer/view-concepts/annotation-context.md:47-52`, `annotation-context.md:63-66` |
| Labels | Many archetypes have `labels`. | Labels show for few instances only. `show_labels=True` forces them. | `docs/content/viewer/view-concepts/labels.md:41-49` |
| Custom data | Your own columns. | `AnyValues(x=...)` gives `x`. `DynamicArchetype` gives `Name:x`. | `archetypes.md:82-95` |

The reference marks some types as unstable. For this lab these are `AnnotationContext`, `ViewCoordinates` and `VoxelGridMap`.
Source: line 6 of `docs/content/reference/types/archetypes/annotation_context.md`, `view_coordinates.md` and `voxel_grid_map.md`.

## 5. Pipeline: From The Log Call To The Viewer

### 5.1 Sinks

| Mode | What it does | Source |
|---|---|---|
| `rr.spawn` | Starts a Viewer process and streams to it. | `operating-modes.md:25-36` |
| `rr.connect_grpc` | Streams to a Viewer that runs already. | `operating-modes.md:39-52` |
| `rr.serve_grpc` | Starts a gRPC server in your process. A Viewer connects later. | `operating-modes.md:55-61` |
| `rr.save` | Writes a `.rrd` file. | `operating-modes.md:83-91` |
| `rr.set_sinks` | Uses two sinks or more at the same time. | `operating-modes.md:125-127` |

One mode replaces the mode before it. With no mode, the SDK keeps the data in memory (`operating-modes.md:18-23`).

### 5.2 Views on a machine with no display

| Setup | The cluster runs | The laptop runs | Ports | Source |
|---|---|---|---|---|
| Serve from the job | `rr.serve_grpc()` | `rerun --connect rerun+http://localhost:9876/proxy` | 9876 | `docs/content/logging-and-ingestion/sinks-and-modes/remote-viewing.md:20-49` |
| Viewer on the laptop | `rr.connect_grpc()` | `rerun`, and `ssh -R 9876:localhost:9876` | 9876 | `remote-viewing.md:54-79` |
| Web Viewer of Rerun | `rerun --serve-web` | A browser | 9090 and 9876 | `remote-viewing.md:81-107` |
| File page of this repository | `tools/serve_recordings.py DIR` | A browser | 9100 | `tools/serve_recordings.py:1-19` |

Facts for the web route:

- The web Viewer is 32-bit Wasm. Its memory limit is 4 GiB, and browsers often allow less (`how-does-rerun-work.md:31-33`).
- The default data limit of the web Viewer is 2.5 GB (`docs/content/viewer/performance/limit-ram.md:13`).
- The gRPC server accepts browser pages from `localhost`, `127.0.0.1` and `rerun.io` only (`remote-viewing.md:102-105`).
- The CLI binds `0.0.0.0` by default. `--bind` changes it (`docs/content/reference/cli.md:57-62`).

Measured with `curl` on a V100 node: `rerun --serve-web --web-viewer-port 9190 --port 9877 FILE.rrd` served the page and the Wasm file.
The page had 63,147 bytes and the Wasm file 48,119,326 bytes. The log printed this line:
`connect at http://127.0.0.1:9190?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A9877%2Fproxy`.
On a second V100 node, the same command with `--bind 127.0.0.1` gave the same two sizes and the same line.

Measured in a browser engine (ours, 2026-11-28, two GPU nodes, each with one V100):

| Question | Result |
|---|---|
| Does a headless browser draw the web Viewer? | Yes: Chrome 155 and Firefox 159 drew the recording of the lab, for the two web setups. |
| Which Chrome flags give WebGL2 with no display? | None is necessary: SwiftShader. `--enable-unsafe-swiftshader --use-angle=swiftshader` states it. |
| Which Chrome flags use the GPU? | `--use-gl=angle --use-angle=gl-egl --ignore-gpu-blocklist`: the V100 through EGL. |
| Which Chrome flags give WebGPU? | `--use-gl=angle --use-angle=vulkan --enable-features=Vulkan --ignore-gpu-blocklist`. |
| Which backend does the Viewer take? | WebGPU if the browser has an adapter (`BrowserWebGpu`), else WebGL2 (`Gl`). From the log of the Viewer. |
| How long until the data is complete? | 12 s to 23 s with WebGL2 in Chrome. 2.5 s to 2.9 s with WebGPU. 6 s to 9 s in Firefox. |
| What does Firefox need? | An X display, also in headless mode: `xvfb-run -a`. With no display it has no WebGL context. |
| Does the data of `--serve-web` arrive? | Yes. The Viewer in the browser reported the recording with frames 0 to 119. |
| Who connects to the gRPC port? | The browser. A tunnel must forward port 9090 and port 9876 (here 9190 and 9877). |
| What names the gRPC port? | The query parameter `url` of the page. A tunnel with other local ports needs those ports in `url`. |
| Which hosts does the page of `--serve-web` ask? | `fonts.googleapis.com` and `app.rerun.io` (examples). The Viewer draws without them. |

Each row has its command, its numbers and the two screenshots in [`perception/object_map/README.md`](../../perception/object_map/README.md), sections 9.3 and 9.4.
The tool is [`perception/object_map/check_web_viewer.py`](../../perception/object_map/check_web_viewer.py).
Not measured: a browser with a display, and a laptop outside the cluster.

### 5.3 File format

- A file from Rerun 0.23 or newer loads in each newer version. The reverse has no guarantee (`docs/content/logging-and-ingestion/chunks-and-rrd/rrd-format.md:294-297`).
- Measured: SDK and CLI 0.44.0 read the 0.37.1 file `animated_urdf_0.37.1.rrd` (section 12).
- A `.rrd` file is a stream of messages. It keeps each static write (`static.md:95-99`).
- The SDK writes a footer when it closes the file. The Viewer needs it to load data on demand (`limit-ram.md:72-77`).

## 6. Blueprints

| Fact | Source |
|---|---|
| The recording is the data. The blueprint says how to show it. | `blueprints.md:17-20` |
| Recordings with the same application id use the same blueprint. | `blueprints.md:37-39` |
| Python sends one with `rr.send_blueprint()` or with the parameter `default_blueprint`. | `blueprints.md:102-105` |
| `default_blueprint` only sets the default. It is active only when no other blueprint is active. | `blueprints.md:124-126` |
| The native Viewer keeps your edits for each application id. A default does not replace them. | `blueprints.md:127-129` |
| The keys of `overrides` are full entity paths. `$origin` and `/**` do not work there. | `blueprints.md:130-131` |
| With no blueprint the Viewer makes views by rules. A pinhole starts a new 2D view. | `blueprints.md:135-142` |
| Containers: `Horizontal`, `Vertical`, `Grid`, `Tabs`. | `blueprints.md:148-151` |
| `origin` sets the subtree of a view. `contents` takes include and exclude rules with `/**`. | `docs/content/viewer/blueprints/build-a-blueprint-programmatically.md:70`, `build-a-blueprint-programmatically.md:108-124` |
| The most specific rule wins. For equal rules the last one wins. | `entity-path.md:77-81` |
| A view shows the newest value by default. A visible time range shows history. | `docs/content/viewer/view-concepts/visible-time-ranges.md:7-9` |
| A blueprint is data too. A `.rbl` file holds one. | `blueprints.md:158-160`, `recordings.md:93` |

Measured (ours): `rec.send_blueprint(blueprint)` after `rec.save(path)` puts the blueprint into the `.rrd` file.
`RrdReader(path).blueprints()` then lists one blueprint store. Code: `perception/object_map/run.py:56`.
Measured (ours): the headless native Viewer 0.44.0 opened the file with this layout. All 11 views reported no problem.

## 7. Read A Recording Back As A Dataframe

This code ran with rerun-sdk 0.44.0. It needs the extra `catalog`: `datafusion==54.0.0` and `pandas`.
Source of the pattern: `docs/content/query-and-transform/catalog/get-data-out.md:258-267` and `docs/snippets/all/howto/get_data_out.py:226-234`.

```python
from datafusion import col
from rerun.chunk import RrdReader

store = RrdReader("object_map_seed0.rrd").stream().collect()        # the whole recording in memory
print(store.schema().column_names())                                  # "/entity:Archetype:field"
frames = store.reader(index="frame", contents="/metrics/**")          # a lazy DataFusion dataframe
print(frames.filter(col("/metrics/tracks/confirmed:Scalars:scalars")[0] >= 7).to_pandas())
static = store.reader(index=None, contents="/__properties/**")        # static data only
```

| Rule | Source |
|---|---|
| One row for each index value that has data in the selected contents. | `docs/content/query-and-transform/dataframes/dataframe-queries.md:85-89` |
| Each component cell is a list, also for one value. | `dataframe-queries.md:92-95` |
| An empty list means: a `Clear` hit the entity. | `dataframe-queries.md:96` |
| Static data makes no rows. `index=None` returns it alone. | `dataframe-queries.md:132-150` |
| `fill_latest_at=True` fills empty cells with the newest older value. It has no age limit. | `dataframe-queries.md:168-172` |
| `contents` and `filter_contents()` take entity path filters. They select rows and columns. | `dataframe-queries.md:106-111`, `get-data-out.md:147` |
| `send_columns` adds no `log_time`. A query on `log_time` then has no rows. | `get-data-out.md:130-131` |
| `collect()` loads the whole recording. `RrdReader(path).store()` is lazy. | `get-data-out.md:265`, `docs/content/logging-and-ingestion/import/chunk-processing-api.md:53-54` |
| The same `reader()` exists on a dataset of a catalog server. | `dataframe-queries.md:21-25` |

Measured (ours): the module `rerun.dataframe` does not exist in rerun-sdk 0.42.0 and in 0.44.0.
An older tutorial that uses `rr.dataframe.load_recording` does not run with these versions.

## 8. Performance For Large Logs

| Lever | Rule | Source | Measured in the lab (ours) |
|---|---|---|---|
| Chunk count | The cost of each stage grows with the number of chunks. | `docs/content/logging-and-ingestion/chunks-and-rrd/optimize-chunks.md:13` | 1,434 and 1,384 chunks in two runs with the default flush. |
| Micro-batching | The SDK flushes each 0.2 s to a file, each 8 ms to a network, or at 2 MiB. | `docs/content/logging-and-ingestion/sinks-and-modes/micro-batching.md:20-26` | Flush period 5 s: 165 chunks, 4.70 MB in place of 7.1 MB to 7.2 MB. |
| `rerun rrd optimize` | Merges small chunks after the run. | `optimize-chunks.md:61-65`, `optimize-chunks.md:123` | 1,384 to 124 chunks, 6.7 MiB to 4.2 MiB. |
| `rerun rrd stats` | Shows chunk counts and sizes, and warns about small chunks. | `optimize-chunks.md:65`, `optimize-chunks.md:101-120` | Default flush: lower bound 94, effective 1,331 (14.2 times). With 5 s: 93 and 112 (1.2 times). |
| `send_columns` | One call for a whole time series. Use it for data that you have already. | `docs/content/logging-and-ingestion/send-data/send-columns.md:20-27` | 9 metrics, one call each (`rerun_log.py:328`). |
| Static | Log constants one time with `static=True`. | `send-columns.md:44-45`, `static.md:67-79` | Pinhole, annotation context, plot styles. |
| Entities | Thousands of entities make the Viewer slow. | `entity-path.md:105-114` | 90 entity paths for 13 tracks. |
| Images | Compress images, or log video. | `remote-viewing.md:149-153` | Depth as 16-bit: 10.4 MB of Arrow data. As float64: 41.5 MB (computed). |
| Backpressure | Log calls block when 100 MiB wait in the queues. | `micro-batching.md:44-50` | Not reached. |
| Viewer memory | Default limit: 75 % of the RAM, 2.5 GB in the web Viewer. | `limit-ram.md:11-13` | Not reached: 4.7 MB files. |
| Server buffer | A gRPC server keeps 1 GiB for late Viewers. | `remote-viewing.md:158-162` | Not used: we write files. |
| Static in files | A file keeps each static write. `rerun rrd optimize` drops the old ones. | `static.md:95-103` | The lab writes each static entity one time. |

The numbers are for seed 0 of the lab (120 frames), from `rerun rrd stats` and `rerun rrd optimize`.
The default flush follows the wall clock. Thus its chunk count changes from run to run.
We ran it two times, on two V100 nodes. The first run gave 1,434 chunks (7.17 MB), the second 1,384 chunks (7.07 MB).
The rows for `rerun rrd optimize` and `rerun rrd stats` are from the second run.
With the flush period of 5 s, two runs on two nodes gave 165 chunks each.
File compression is LZ4. With the flush period of 5 s, 19.7 MiB of Arrow data became 4.2 MiB in the file.
With the default flush the chunk schemas alone took 3.7 MiB. With 5 s they took 371 KiB.
Code: `perception/object_map/run.py:47-49`.

## 9. Measured Behavior Of rerun-sdk 0.44.0 (Ours)

These facts are not in the documentation in this form. We measured each one with a small script on 2026-11-28.

| No. | What we did | Result |
|---|---|---|
| 1 | Logged a `Clear` to an entity at frame 3. Read with `reader(index="frame")`. | Frame 3 holds empty lists. Later frames hold nulls. |
| 2 | The same read with `fill_latest_at=True`. | Frames 4 and later hold the value from before the `Clear`. The fill does not respect the tombstone. |
| 3 | Logged a box and then a `Clear` in the same frame. | The cell is empty. The `Clear` wins. |
| 4 | Logged a `Clear` and then an `Ellipsoids3D` in the same frame. | The new value is in the cell. The old `Boxes3D` columns are empty. |
| 5 | Logged `Points3D` with zero points. | The position cell is an empty list. Other components keep their old value in a filled read. |
| 6 | Called `rec.set_log_time_enabled(False)`. | The recording has no `log_time` column. |
| 7 | Logged `StateChange(state="")` and a recursive `Clear` at the death of a track. | The lane in the state timeline ends there (headless screenshot). |
| 8 | Gave `StateConfiguration` as a view default of `StateTimelineView`. | The lanes use our three state colors (headless screenshot). |
| 9 | Read a file with `RrdReader(path).recordings()` and `.blueprints()`. | One recording store and one blueprint store. |
| 10 | Copied chunks with `Chunk.with_entity_path` and `rec.send_chunks`. | Two recordings became one, below `/tracked` and `/naive`. |
| 11 | Started `rerun FILE.rrd --new --headless --screenshot-to X.png` on a V100 node. | A PNG after 2 s. The picture shows the layout with no data yet. |
| 12 | Used `ViewerClient.spawn(headless=True)`, `open`, `set_time`, `save_screenshot`. | A PNG with the data of frame 88. The API is experimental. |
| 13 | Opened the web page of `tools/serve_recordings.py` in headless Chrome 155, with no flag. | The Viewer drew the recording on both V100 nodes. An earlier session reported "webgl2 not available". That error did not occur again. |
| 14 | Called `getState`, `setTime` and `takeScreenshot` of the npm class `WebViewer` from the page. | The state held the recording, 2 timelines and 11 views. The cursor went to frame 88. The PNG held the view. |
| 15 | Sent protobuf bytes to `window._handle.viewer_control` on the page of `rerun --serve-web`. | The same three operations worked: `get_state`, `set_time_cursor`, `save_screenshot`. |
| 16 | Sent a request to a paused web Viewer and did nothing more. | No answer in 30 s. The answer came after a mouse event of the browser. An event from `dispatchEvent` did not help. |
| 17 | Counted the console lines of the web Viewer for one recording. | About 24,940 debug lines with WebGL2 (shader text). 200 with WebGPU. |
| 18 | Read the size of the canvas that `WebViewer.start` made with `width` and `height` of 100 %. | 1620 x 810 in a parent of 1620 x 1080: the class sets `position: relative` on the parent (`rerun_js/web-viewer/index.ts:1692`). Fixed in `tools/rerun_page/index.html` with `position: absolute !important`; the canvas is 1620 x 1080 now. |
| 19 | Sent `SIGTERM` to the script `venv/bin/rerun` alone. | The child process (the real `rerun`) stayed, with its two ports. A signal to the process group stops the two. |

Rule from rows 1 and 2: do not use `fill_latest_at=True` to ask "is this entity alive?".
Our query reads the cells of each frame, and treats an empty list as "cleared" (`perception/object_map/query.py:40-42`, `query.py:82-101`).

## 10. Versions 0.42 To 0.44: What Matters For Our Tools

| Change | Since | Source | Effect on this repository |
|---|---|---|---|
| The JavaScript Viewer API uses camelCase. The old names stay as aliases for now. | 0.43 | `docs/content/changelog/changeset-0-43.md:36-40` | `tools/rerun_page/index.html:90` passes both `hide_welcome_screen` and `hideWelcomeScreen`. It works with 0.44.0. |
| The npm package `@rerun-io/web-viewer` sends usage data by default. | 0.44 | `docs/content/changelog/changeset-0-44.md:186-203` | Proposal: add `analytics: "off"` to the options in `tools/rerun_page/index.html:90`. We did not edit the file. |
| `rerun viewer-mcp` is now `rerun mcp`. The tools have the prefix `viewer_`. | 0.44 | `changeset-0-44.md:158-184` | No effect: no tool of this repository uses it. |
| Upstream deprecates `UrdfTree.log_urdf_to_recording`. Use `log_to_recording`. | 0.44 | `changeset-0-44.md:148` | Matters for section 12 only. |
| Rerun opens MuJoCo MJCF files. `rerun.mjcf.MjcfTree` moves the bodies from `qpos`. | 0.44 | `changeset-0-44.md:109-118` | Candidate for the SO-101 MJCF model. Not run. |
| Memory limits follow the cgroup limit on Linux. | 0.43 | `changeset-0-43.md:32` | A Viewer or server in a Slurm job uses the memory limit of the job. |
| `DatasetSelection.read_arrow()` streams Arrow batches. | 0.44 | `changeset-0-44.md:120-124` | Not used. |
| A blueprint override path with a wildcard gives a warning. | 0.44 | `changeset-0-44.md:154` | Our blueprint uses no overrides. |
| New view: raw data view. | 0.42 | `docs/content/changelog/changeset-0-42.md:8-12` | Not used. |

More facts for the tools:

| Fact | Source |
|---|---|
| The 13 Rerun names in `tools/tb_to_rrd.py` and the two `rerun_logger.py` files exist in 0.44.0. | Measured: `getattr` on each name. |
| `tools/serve_recordings.py` takes the Viewer version from the installed SDK. | `tools/serve_recordings.py:35-37`, `tools/serve_recordings.py:134` |
| Run it with the python of the new venv: the page then loads Viewer 0.44.0. | Measured: the page holds `VIEWER_VERSION = "0.44.0"`. |
| A file from SDK 0.44.0 needs a Viewer of 0.44.0 or newer. | `rrd-format.md:296-297` |
| The docstring of `tools/serve_recordings.py:8-9` says "its own or the previous minor version". | Proposal: state the rule of `rrd-format.md:296-297`. We did not edit the file. |
| The existing venv with 0.42.0 can serve 0.42 files. A 0.44 file there has no guarantee. | `rrd-format.md:297`. Not tested. |
| The npm package layout is the same: `index.js`, `re_viewer_bg.wasm` in the package root. | Measured: `~/.cache/rerun-web-viewer/0.44.0/`. |

## 11. Robot Perception Concept To Rerun Archetype

The column "In the lab" gives the line in `perception/object_map/rerun_log.py`.

| Perception concept | Archetype | Why | Source | In the lab |
|---|---|---|---|---|
| Believed object, box shape | `Boxes3D` (`half_sizes`, `class_ids`, `fill_mode`) | The size is data. A solid box reads as "there is an object". | `docs/content/reference/types/archetypes/boxes3d.md:6-26` | `:133-140`, `:269` |
| Believed object, ball | `Ellipsoids3D` | The reference says: use it when the size is part of the data. | `docs/content/reference/types/archetypes/ellipsoids3d.md:8-10` | `:138-139` |
| Believed object, can | `Cylinders3D` (`lengths`, `radii`) | A cylinder along +z with a flat top. | `docs/content/reference/types/archetypes/cylinders3d.md:6-16` | `:140` |
| Position uncertainty | `Ellipsoids3D` with `quaternions`, wireframe | The covariance is an ellipsoid: axes from the eigenvalues. | `ellipsoids3d.md:17-30` | `:143-152`, `:271-274` |
| Pose of an object | `Transform3D` on the parent entity | The children (shape, uncertainty, tag) move with it. | `transforms.md:16-29` | `:259` |
| Class and state colors | `AnnotationContext` plus `class_ids` | One table for all entities below. A subtree can have its own table. | `annotation-context.md:63-66` | `:121-130`, `:180-181` |
| Track state over time | `StateChange` in a `StateTimelineView` | One colored lane for each entity. An empty state ends the lane. | `docs/content/viewer/view-types/state-timeline.md:12-16`, `state-timeline.md:36-40` | `:263`, `:241` |
| Track numbers for queries | `DynamicArchetype` | Stable column names that do not depend on the drawing. | `archetypes.md:82-95` | `:260-262` |
| Raw 3D detections of one frame | `Points3D` with `labels`, plus `AnyValues(confidence=...)` | A batch for each frame. The confidence sits next to the points. | `archetypes.md:102-104` | `:232-236` |
| Raw 2D detections | `Boxes2D` below the pinhole | The boxes sit on the image. | `docs/content/reference/types/archetypes/boxes2d.md:6-21` | `:230-231` |
| Death of a hypothesis | `Clear(recursive=True)` | It hides the entity and its children from that time on. | `clears.md:8-13`, `entity-path.md:63` | `:242` |
| Camera pose and model | `Transform3D` plus `Pinhole` on one entity | First the pose, then the projection. | `transforms.md:141-143` | `:184-185`, `:220` |
| Depth image | `DepthImage` with `meter` | The 3D view makes a point cloud from it. | `docs/content/reference/types/archetypes/depth_image.md:6-17`, `transforms.md:159` | `:222` |
| Instance or class mask | `SegmentationImage` | Each pixel is a class id. The annotation context gives the color. | `docs/content/reference/types/archetypes/segmentation_image.md:6-13` | `:223` |
| Surface map | `Mesh3D` | Front faces are counter clockwise. The reference recommends normals. | `docs/content/reference/types/archetypes/mesh3d.md:13-23` | `:206-209` |
| Occupancy map (3D) | `VoxelGridMap` | Sparse voxels with a size. The type is unstable. | `docs/content/reference/types/archetypes/voxel_grid_map.md:6-20` | Not used. |
| Cost map (2D) | `GridMap` | A raster with a cell size and a pose. | `docs/content/reference/types/archetypes/grid_map.md:6-17` | Not used. |
| Detection to track link | `LineStrips3D` | One line for each pair. | `docs/content/reference/types/archetypes/line_strips3d.md:6-19` | `:249-250` |
| Count, error, rate | `Scalars` plus `SeriesLines` (static style) | Each scalar entity is one plot line. | `docs/content/reference/types/archetypes/scalars.md:6-19`, `docs/content/reference/types/archetypes/series_lines.md:6-12` | `:187`, `:328-333` |
| Track events | `TextLog` with a level | A table of events on the timeline. | `docs/content/reference/types/archetypes/text_log.md:6-16` | `:211-213` |
| Robot model | URDF or MJCF import | Each link becomes a named frame. | `changeset-0-44.md:114` and section 12 | Not used. |

## 12. Example `animated_urdf`: A Robot Model That Moves

Sources: `examples/python/animated_urdf/animated_urdf.py` and `examples/python/animated_urdf/README.md`.
The robot is the SO-100 arm. The data note says: "`so100.urdf` from <https://github.com/TheRobotStudio/SO-ARM100/>".
Source of the note: `examples/rust/animated_urdf/data/README.md:1`. The file `data/LICENSE` is the Apache License 2.0.

### 12.1 What the script does

```mermaid
flowchart LR
    U["so100.urdf"] --> L["rec.log_file_from_path<br/>geometry and frames"]
    U --> T["UrdfTree.from_file_path<br/>joints in memory"]
    T --> J["joint.compute_transform(angle)<br/>Transform3D with frame names"]
    J --> E["entity: transforms<br/>one log call for each joint and step"]
    L --> V["Viewer: 3D view"]
    E --> V
    B["Blueprint<br/>hide collision_geometries"] --> V
```

| Step | Idea | Line | Checked by us with 0.44.0 |
|---|---|---|---|
| 1 | Set the time, then log the URDF file one time: `rec.log_file_from_path(urdf_path)`. | `animated_urdf.py:44-47` | The file gave 22 entity paths. 20 of them were temporal. |
| 2 | Load the joint tree: `rr.urdf.UrdfTree.from_file_path(urdf_path)`. | `animated_urdf.py:50` | 6 joints with the names "1" to "6". All are `revolute`. |
| 3 | For each revolute joint: `joint.compute_transform(dynamic_angle, clamp=True)`. | `animated_urdf.py:61-70` | The result is a `Transform3D`. |
| 4 | Log that transform to the entity `transforms`. | `animated_urdf.py:71` | Columns: translation, quaternion, `child_frame`, `parent_frame`. |
| 5 | Hide `so_arm100/collision_geometries` with a blueprint override. | `animated_urdf.py:53-58` | Entities below `/so_arm100/collision_geometries` exist in the result. |
| 6 | Color the jaw by the joint angle: `rr.Asset3D.from_fields(albedo_factor=rgba)`. | `animated_urdf.py:73-80` | Not checked. |
| 7 | Run 10,000 steps. Each step adds 0.03 s on the timeline `example_time`. | `animated_urdf.py:18`, `animated_urdf.py:60-83` | Not run: see 12.3. |

Four points that the short README text hides:

- The README snippet logs the file with `static=True` (`README.md:36`). The script has no `static` argument (`animated_urdf.py:47`).
- The transform of joint "1" has `parent_frame="base"` and `child_frame="shoulder"` (measured). The frames come from the URDF links.
- The URDF loads with parent and child frame relations. A joint moves when you log a new transform between its two frames (`animated_urdf.py:66-69`).
- Line 33 of the README snippet, `import rerun.urdf import UrdfTree`, is not valid Python.

The script has a second mode, `--dual` (`animated_urdf.py:88-130`).
It loads the URDF two times with `entity_path_prefix` and `frame_prefix` (`animated_urdf.py:95-96`).
It logs each robot with `log_to_recording()` (`animated_urdf.py:99-100`).
One static `Transform3D` on `left` and one on `right` move the arms apart (`animated_urdf.py:103-104`).

### 12.2 The recording of the example

A copy of the 0.37.1 recording is at `$IMV_DATA/rerun_env/animated_urdf/animated_urdf_0.37.1.rrd`.
We did not copy it into the repository.
The same folder holds a copy of the true `so100.urdf` (8,942 bytes). The 13 STL files are not there.

| Check with CLI and SDK 0.44.0 | Result |
|---|---|
| File size | 5,177,778 bytes |
| `rerun rrd stats` | 114 chunks, 27 entity paths (recording and blueprint), 70,067 rows, 2 static chunks |
| `RrdReader(...).recordings()` | 1 recording, application id `rerun_example_animated_urdf`, and 1 blueprint |
| Entity paths of the recording | 22. Top level: `/so_arm100`, `/tf_static`, `/transforms`, `/__properties` |
| Timelines | `example_time` and `log_time` |
| Columns of `/transforms` | `Transform3D:translation`, `:quaternion`, `:child_frame`, `:parent_frame` |

### 12.3 What does not run here as it is

- The clone used `GIT_LFS_SKIP_SMUDGE=1`. In `third_party/rerun` the file `so100.urdf` is a pointer of 129 bytes.
- The 13 STL files in `examples/rust/animated_urdf/data/assets/` are pointers of 131 bytes each.
- The script reads `so100.urdf` from that folder (`animated_urdf.py:33`). Thus it stops at step 1.
- State of `third_party/rerun`: not fetched. We did not change the checkout.

We give no fetch command for the checkout: we did not verify one from the pointer state.

| Test in a scratch directory (not in `third_party/`) | Result |
|---|---|
| Sparse clone of tag `0.44.0`, LFS filter active at the checkout of the example folder | Git wrote the true files: `so100.urdf` with 8,942 bytes and 13 STL files with 3.0 MB. |
| `git lfs pull --include "examples/rust/animated_urdf/data/**"` in that clone | Exit status 0. The files were there already, thus this is no proof. |
| The same pull in a clone with pointers only (`--filter=blob:none`, `GIT_LFS_SKIP_SMUDGE=1`) | Not finished after 9 minutes. We stopped it. |

Our own small script ran the steps 1 to 5 of the table in 12.1. It used the URDF file of the first clone.
We did not run `animated_urdf.py` itself.

### 12.4 Links to this repository

The image at the top of the repository README is [`assets/readme/so100_apple.jpg`](../../assets/readme/so100_apple.jpg).
It shows the same arm design, the SO-100. The gripper holds an apple above a wood block.
Rerun made no part of that image. The Rerun example gave the idea and the two colors of the arm.

| Item | Fact | Source |
|---|---|---|
| Kind of image | A rendered picture of the last frame of a physics simulation. It is not a photo. | `assets/readme/CREDITS.md:4-5` |
| Robot model | `trs_so_arm100` of MuJoCo Menagerie, an MJCF file. Its authors derived it from the URDF of The Robot Studio. | `tools/hero_arm_apple.py:9-10` |
| Stage 1: physics | MuJoCo moves the arm. The arm picks the apple off the block and holds it. No code poses a part. | `tools/hero_arm_apple.py:2-5` |
| Apple | A free body. Nothing attaches it to the gripper: friction holds it. | `assets/readme/CREDITS.md:27` |
| Stage 2: picture | Blender Cycles draws one frame, the last one by default. It changes no pose. | `tools/hero_render_blender.py:5-8` |
| Colors of the arm | Yellow and dark gray: the materials `3d_printed` and `sts3215` of `so100.urdf`. | `tools/hero_render_blender.py:29-30` |
| Slurm job | `slurms/hero_image.sh` runs both stages on CPU cores. | `slurms/hero_image.sh:11-13` |
| Credits and licenses | The table "Who made what" names each author, license and source. | `assets/readme/CREDITS.md:7` |
| Measured grasp | Forces, slip and the limits of the grasp. | `assets/readme/CREDITS.md:49`, `assets/readme/CREDITS.md:63` |

We checked the two colors in the true `so100.urdf`: `rgba="1.0 0.82 0.12 1.0"` and `rgba="0.1 0.1 0.1 1.0"`.
We did not run the two image scripts. We read them, and we looked at the image.

A robot model and the object map can share one recording. This is a plan. We did not run it.

- The robot gets its own root: load the URDF with `entity_path_prefix="robot"` (pattern: `animated_urdf.py:95`).
- The joint transforms go to one entity, for example `robot/joint_transforms` (pattern: `animated_urdf.py:123`).
- The object map keeps its trees `/seen`, `/belief`, `/truth` and `/map`. Their frame is the root frame.
- One static `Transform3D` on `robot` places the robot base in the map frame (pattern: `animated_urdf.py:103-104`).
- A wrist camera then takes its pose from a link frame. Today the lab logs the camera pose itself (`rerun_log.py:220`).
- All of it is one transform tree. The Viewer resolves it for one point in time (`transforms.md:73-74`).

## 13. What Did Not Run

| Item | State |
|---|---|
| `examples/python/animated_urdf/animated_urdf.py` | Not run. LFS pointers in the checkout. See 12.3. |
| The web Viewer in a browser with a display | Not run. Headless Chrome and Firefox drew it on the cluster (section 5.2). |
| An SSH tunnel from a laptop | Not run. We have no laptop in this session. A tunnel between two cluster nodes ran (lab README, section 9.4). |
| `rerun server` (catalog server) and `rr.server.Server` | Not run. The lab reads files with `RrdReader`. |
| Live streaming with `rr.serve_grpc` or `rr.connect_grpc` | Not run. The lab writes files. |
| MJCF import (`rerun.mjcf.MjcfTree`) | Not run. |
| A 0.44 file in the Viewer 0.42.0 | Not run. |

## 14. Sources

| Source | Use |
|---|---|
| `ARCHITECTURE.md` | Section 2. |
| `docs/content/getting-started/how-does-rerun-work.md` | Sections 2 and 5. |
| `docs/content/logging-and-ingestion/data-model/*.md` (9 files) | Sections 3 and 4. |
| `docs/content/logging-and-ingestion/send-data/{clears,send-columns}.md` | Sections 4 and 8. |
| `docs/content/logging-and-ingestion/sinks-and-modes/{operating-modes,remote-viewing,micro-batching}.md` | Sections 5 and 8. |
| `docs/content/logging-and-ingestion/chunks-and-rrd/{chunks,optimize-chunks,rrd-format}.md` | Sections 5 and 8. |
| `docs/content/logging-and-ingestion/import/chunk-processing-api.md` | Sections 7 and 9. |
| `docs/content/query-and-transform/{dataframes/dataframe-queries,catalog/get-data-out,catalog/oss-server}.md` | Section 7. |
| `docs/content/viewer/{blueprints.md,blueprints/*,view-concepts/*,view-types/state-timeline.md,performance/limit-ram.md,extend/export-screenshots.md}` | Sections 6, 8 and 9. |
| `docs/content/changelog/changeset-0-4{2,3,4}.md` | Section 10. |
| `docs/content/reference/types/archetypes/*.md` (the 17 files that this digest cites), `docs/content/reference/cli.md` | Sections 4, 5 and 11. |
| `docs/snippets/all/howto/{get_data_out,clears}.py`, `docs/snippets/all/concepts/chunk_processing_query.py` | Sections 7 and 9. |
| `examples/python/animated_urdf/`, `examples/rust/animated_urdf/data/` | Section 12. |
| `rerun_js/web-viewer/index.ts`, `crates/top/re_web_viewer_server/web_viewer/index.html`, `crates/top/re_viewer/src/web.rs` | Sections 5 and 9: the control of the web Viewer from a page. |
| `crates/store/re_protos/proto/rerun/v1alpha1/{viewer_control,common}.proto` | Section 9: the messages of rows 14 and 15. |
| The installed package `rerun-sdk` 0.44.0 (signatures and docstrings) | Each call in the lab. |
