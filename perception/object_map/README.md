# Lesson: An Object Map That You Can See And Query (`perception/object_map/`)

Sources: Rerun tag `0.44.0` ([`third_party/rerun`](https://github.com/rerun-io/rerun/tree/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd), digest `third_party/_digests/rerun.md`).
Tracking method: "Principles of Robot Autonomy", chapters 12 and 15 (digests in `third_party/_digests/pora/`).
"Ours" marks a statement, a number or a rule that no source gives.
"Measured" numbers are of 2026-11-28. They come from Slurm job 26014509 on a CPU node, or from the tests.
A number in a stage table comes from the "Do" command of that stage. Those commands ran in an interactive job.
The interactive jobs of this lesson ran on two GPU nodes with one Tesla V100 each. This lesson calls them GPU node 1 and GPU node 2.

---

## 1. Overview

### 1.1 One-page summary

| Question | Answer |
|---|---|
| What is it? | A robot camera looks at a table. The robot keeps a list of the objects that it believes are there. |
| What do you see? | Each believed object as a 3D shape in the 3D map, with its uncertainty, its class and its state. |
| What do you learn? | How to log robot perception to Rerun so that a person can see it and a program can query it. |
| Why three trees? | What the robot SAW, what it BELIEVES and the TRUTH are three different things. The lab keeps them apart. |
| What do you need first? | Python and NumPy. The lesson [`fundamentals/tsdf_mapping/`](../../fundamentals/tsdf_mapping/README.md) helps for the surface map. |
| How long does it take? | 10 s for one run. 2 minutes for the Slurm job. One hour to read and to do the five stages. |
| How do you know it is right? | 51 tests pass. The query script gets the same numbers from the file as the program counted in memory. |

**The one idea of the lesson.** A detection is not an object. A detection is a claim of one camera frame.
An object in the map is a belief. It needs several claims that agree, and it dies when the claims stop.

![The Rerun Viewer with the recording of seed 0 at frame 88](figures/05_viewer_frame088.png)

Figure: the Viewer at frame 88 of seed 0 (headless Viewer 0.44.0 on GPU node 2, tool [`screenshot.py`](screenshot.py)).
Left: the 3D map. Right: the camera image, the state of each track, the track events. Bottom: three plots.
The magenta label "ghost #12" marks a confirmed object that does not exist.

### 1.2 Quick reference

Run each command from the repository root.
`PY` is the python of the Rerun venv: `$IMV_DATA/rerun_env/venv/bin/python` (section 3).

| Stage | Idea | Code | Test |
|---|---|---|---|
| 1. World | A table, 8 objects, a camera that flies around. Depth and object ids by ray casting. | [`scene.py:144`](scene.py) `Scene`, [`scene.py:172`](scene.py) `observe` | `test_the_segmentation_names_the_object_at_its_projected_center` |
| 2. Saw | A detector that makes five kinds of error. | [`detector.py:76`](detector.py) `detect` | `test_a_far_detection_is_noisier_than_a_near_one` |
| 3. Believes | One Kalman filter for each object. Gate, associate, update, manage. | [`tracker.py:205`](tracker.py) `ObjectMap.step` | `test_three_hits_confirm_a_track` |
| 4. Show | One Rerun recording with a tree for each kind of knowledge, and a layout. | [`rerun_log.py:165`](rerun_log.py) `MapLogger`, [`rerun_log.py:367`](rerun_log.py) `blueprint` | `test_the_recording_has_one_tree_for_each_kind_of_knowledge` |
| 5. Ask | Read the file back as tables. Compute precision, recall and errors from the file. | [`query.py:142`](query.py) `evaluate` | `test_the_numbers_of_the_query_equal_the_numbers_of_the_run` |

| Task | Command |
|---|---|
| Run the 51 tests (8 s to 12 s) | `$PY -m pytest -q perception/object_map` |
| Make one recording (10 s) | `$PY -m perception.object_map.run --seed 0` |
| Evaluate recordings from the files | `$PY -m perception.object_map.query DIR --json OUT.json --figures FIGURES` |
| Put two recordings side by side | `$PY -m perception.object_map.compare A.rrd B.rrd --names tracked naive --out C.rrd` |
| Run all on a Slurm cluster | `tools/submit.sh slurms/object_map_rerun.sh` |
| Look at the recordings from a laptop | Section 9 |
| Check the web Viewer in a headless browser | `$PYW -m perception.object_map.check_web_viewer way-b FILE.rrd` (section 9.3) |

---

## 2. Core Architecture

### 2.1 Data flow

```mermaid
flowchart LR
    W["Stage 1: world<br/>scene.py<br/>truth, camera pose, depth, object ids"] --> D["Stage 2: detector<br/>detector.py<br/>noisy detections"]
    W --> M["Surface map<br/>fundamentals/tsdf_mapping<br/>TSDF, mesh"]
    D --> T["Stage 3: object map<br/>tracker.py<br/>tracks with state"]
    W --> L
    D --> L["Stage 4: logger<br/>rerun_log.py"]
    T --> L
    M --> L
    L --> F[".rrd file<br/>recording and blueprint"]
    F --> V["Viewer<br/>native or web"]
    F --> Q["Stage 5: query.py<br/>dataframes, JSON, figures"]
    F --> C["compare.py<br/>two runs in one recording"]
```

### 2.2 The entity tree of a recording

```mermaid
flowchart TD
    R["/ (map frame, z up)<br/>AnnotationContext, ViewCoordinates"] --> S["/seen"]
    R --> B["/belief"]
    R --> T["/truth<br/>own AnnotationContext: white"]
    R --> MP["/map/mesh<br/>Mesh3D"]
    R --> E["/eval/ghosts<br/>Points3D"]
    R --> ME["/metrics/...<br/>Scalars"]
    R --> LG["/log/tracks<br/>TextLog"]
    S --> CAM["/seen/camera<br/>Transform3D and Pinhole"]
    CAM --> DE["depth: DepthImage<br/>segmentation: SegmentationImage<br/>boxes: Boxes2D"]
    S --> DET["/seen/detections<br/>Points3D and confidence"]
    B --> OBJ["/belief/objects/007<br/>Transform3D, ObjectTrack, StateChange"]
    OBJ --> PARTS["shape: Boxes3D, Ellipsoids3D or Cylinders3D<br/>uncertainty: Ellipsoids3D<br/>tag: Points3D with the label"]
    B --> AS["/belief/associations<br/>LineStrips3D"]
    T --> TO["/truth/objects/box_a<br/>Transform3D, ObjectTruth"]
    TO --> TS["shape: wireframe"]
```

| Tree | Who knows it | Changes | Code |
|---|---|---|---|
| `/seen` | The robot, for one frame | Each frame. An empty frame gets a `Clear`. | [`rerun_log.py:217`](rerun_log.py) |
| `/belief` | The robot, over time | When a track changes. A dead track gets a recursive `Clear`. | [`rerun_log.py:238`](rerun_log.py), [`rerun_log.py:254`](rerun_log.py) |
| `/truth` | The simulator only | When an object arrives or leaves. | [`rerun_log.py:280`](rerun_log.py) |
| `/map` | The robot | Each 10 frames. | [`rerun_log.py:204-209`](rerun_log.py), [`run.py:65`](run.py) |
| `/eval`, `/metrics` | The evaluation: it needs the truth | Each frame. The metrics go out as columns at the end. | [`rerun_log.py:297`](rerun_log.py), [`rerun_log.py:321`](rerun_log.py) |
| `/log` | The robot | At each track event. | [`rerun_log.py:211-213`](rerun_log.py) |

### 2.3 Terms

| Term | Meaning |
|---|---|
| Detection | One reported object in one frame: position, size, class, confidence ([`detector.py:37`](detector.py)). |
| Ghost | A detection, or a track, with no true object. |
| Track | One object hypothesis in the map ([`tracker.py:66`](tracker.py)). |
| Tentative | A track with too few hits. It can be a ghost. |
| Confirmed | A track that the robot believes. It had M hits in its first N chances. |
| Lost | A confirmed track that the camera should see, but does not see. |
| Hit, miss | A frame in which a detection updated the track, or did not although the object is in view. |
| Chance | A frame in which a detection was possible: the whole object is in view and not hidden. |
| Gate | The largest distance, in units of the uncertainty, that a detection can have from its track. |
| Recording | One `.rrd` file of one run. It holds the data and the layout (blueprint). |

### 2.4 The class id table

One table gives each id a label and a color. Rerun reads it from the `AnnotationContext` of the nearest ancestor entity.
Source: [`annotation-context.md:63-66`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/viewer/view-concepts/annotation-context.md). Code: [`rerun_log.py:121-130`](rerun_log.py).

| Id | Label | Color at `/` | Color at `/truth` | Used by |
|---:|---|---|---|---|
| 0 | background | dark gray | dark gray | pixels of the mask image with no object |
| 1 | box | blue | white | detections, masks, shapes |
| 2 | ball | orange | white | detections, masks, shapes |
| 3 | can | aqua | white | detections, masks, shapes |
| 10 | tentative | yellow | not defined | uncertainty ellipsoid, tag |
| 11 | confirmed | green | not defined | uncertainty ellipsoid, tag |
| 12 | lost | red | not defined | uncertainty ellipsoid, tag |
| 20 | ghost | magenta | not defined | `/eval/ghosts` |

The shape of a believed object tells the class two times: by the primitive and by the color.
The state shows three times: solid or wireframe shape, color of the ellipsoid, color of the tag dot.

### 2.5 Default numbers

All numbers of the detector and of the tracker are ours.

| Constant | Value | Code |
|---|---|---|
| Frames, frame period | 120, 0.1 s | [`scene.py:64-75`](scene.py) |
| Image size, vertical field of view | 240 x 180 pixels, 45 degrees | [`scene.py:64-75`](scene.py) |
| Scene events | `can_b` arrives in frame 40. `box_c` leaves in frame 55. | [`scene.py:49`](scene.py) |
| Position noise of a detection | 20 mm at 1 m, grows with the square of the depth | [`detector.py:59`](detector.py) |
| Miss probability | 0.15 at 1 m, grows with the square of the depth | [`detector.py:64`](detector.py) |
| Wrong class probability | 0.08 | [`detector.py:25-34`](detector.py) |
| Ghosts | 0.08 new ghosts for each frame; mean life 2.5 frames | [`detector.py:107-114`](detector.py) |
| Gate | chi-square quantile 0.99 with 3 dimensions: 11.34 | [`tracker.py:140`](tracker.py) |
| Confirm rule | M = 3 hits in the first N = 5 chances | [`tracker.py:45-62`](tracker.py) |
| Lost, deleted | 3 and 8 misses in a row, in view | [`tracker.py:255-260`](tracker.py) |
| Stale tentative track | no hit for 20 frames | [`tracker.py:253`](tracker.py) |
| Match radius of the evaluation | 0.08 m | [`evaluation.py:12`](evaluation.py) |
| Uncertainty ellipsoid | holds the true center with probability 0.95 | [`rerun_log.py:38`](rerun_log.py) |
| Surface map | voxels of 15 mm, mesh each 10 frames | [`run.py:30-32`](run.py) |

---

## 3. Prerequisites

| Need | Value |
|---|---|
| Environment | uv venv `$IMV_DATA/rerun_env/venv`, Python 3.12. No GPU. |
| Packages | `rerun-sdk[catalog]` 0.44.0 (with `datafusion` 54.0.0, `pandas`), `mujoco` 4.0.1, `numpy`, `scipy`, `scikit-image`, `matplotlib`, `pytest`. |
| Other code of this repository | [`fundamentals/gpu_physics/so101.py`](../../fundamentals/gpu_physics/so101.py) (ray casting), [`fundamentals/tsdf_mapping/`](../../fundamentals/tsdf_mapping/) (TSDF, mesh). |
| Rerun source for reading | [`third_party/rerun`](https://github.com/rerun-io/rerun/tree/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd), tag `0.44.0`. The lab does not import it. |

Make the venv one time. The environments of the repository stay as they are.
`IMV_DATA` is the folder for large data. Its default is `~/imv_data` ([`tools/env.sh`](../../tools/env.sh)).

1. Install pixi (https://pixi.sh).
2. Make the venv.

   ```bash
   VENV=${IMV_DATA:-$HOME/imv_data}/rerun_env/venv
   pixi exec uv venv --python 3.12 "$VENV"
   ```

3. Install the packages.

   ```bash
   VENV=${IMV_DATA:-$HOME/imv_data}/rerun_env/venv
   pixi exec uv pip install --python "$VENV/bin/python" \
       "rerun-sdk[catalog]==0.44.0" numpy scipy mujoco scikit-image matplotlib pytest polars
   ```

The SDK alone cannot run stage 5. `ChunkStore.reader` imports `datafusion`, and that package comes with the extra `catalog` (measured).

---

## 4. Quickstart

Run each command from the repository root.

1. Run the tests.

   ```bash
   PY=${IMV_DATA:-$HOME/imv_data}/rerun_env/venv/bin/python
   $PY -m pytest -q -W ignore::DeprecationWarning perception/object_map
   ```

2. Make one recording.

   ```bash
   PY=${IMV_DATA:-$HOME/imv_data}/rerun_env/venv/bin/python
   OUT=${IMV_DATA:-$HOME/imv_data}/rerun_env/recordings/local
   $PY -m perception.object_map.run --seed 0 --out "$OUT"
   ```

3. Compute the numbers from the file.

   ```bash
   PY=${IMV_DATA:-$HOME/imv_data}/rerun_env/venv/bin/python
   OUT=${IMV_DATA:-$HOME/imv_data}/rerun_env/recordings/local
   $PY -m perception.object_map.query "$OUT"
   ```

4. Run the full job on a Slurm cluster: tests, 5 seeds, the study of the confirm rule, figures.

   ```bash
   tools/submit.sh slurms/object_map_rerun.sh
   ```

   [`tools/submit.sh`](../../tools/submit.sh) adds the partition and the log folder of your site file ([`tools/site.example.sh`](../../tools/site.example.sh)).
   Plain `sbatch` works too with your own options, for example `sbatch -p cpu slurms/object_map_rerun.sh`.

5. Look at the recordings. Section 9 gives the commands.

Output of step 2 (measured on GPU node 1 and on GPU node 2):
`seed=0, frames=120, megabytes=4.7, tracks_total=13, detections=708, confirmed_at_end=7, precision_all_frames=0.9761, recall_all_frames=0.9544`.

---

## 5. The Lesson In Five Stages

Each stage has the same parts: an explanation, an analogy, do, observe, a question, a gap check.

### 5.1 Stage 1: the world and the camera

The simulator holds the truth: 8 objects of 3 classes on a table.
A camera flies around the table and looks at a point that moves.
For each pixel one ray gives two numbers: the distance to the first surface, and the id of the object.

**Analogy.** You walk around a table with a flashlight in a dark room. You never see the whole table at one time.

**Do.** Print what the camera sees in each frame.

```bash
PY=${IMV_DATA:-$HOME/imv_data}/rerun_env/venv/bin/python
$PY -c "
from perception.object_map.scene import Scene
scene = Scene()
for frame in (0, 39, 41, 54, 56):
    obs = scene.observe(frame)
    seen = [o.name for i, o in enumerate(scene.objects) if (obs.object_index == i).sum() >= 25]
    print(frame, len(scene.present(frame)), 'present', len(seen), 'in view', seen)
"
```

**Observe.**

| Observation (measured) | Why |
|---|---|
| The camera sees 5 to 8 of the objects in a frame. | The field of view is 45 degrees. The view point sweeps over the table. |
| `can_b` is in the list from frame 40. `box_c` is gone from frame 55. | The scene has two events ([`scene.py:49`](scene.py)). |
| One frame takes 16 ms to 17 ms for 43,200 rays. | `mj_multiRay` of MuJoCo runs on the CPU ([`so101.py`](../../fundamentals/gpu_physics/so101.py)). |
| A detected object is 0.40 m to 1.16 m from the camera (seed 0). | The orbit has a radius of 0.70 m and a height of 0.45 m. |

**Question.** The camera of MuJoCo looks along its -z axis. Rerun expects +z forward. Where does the lab convert?
Answer: [`scene.py:118`](scene.py) `optical_rotation`. The test `test_the_optical_frame_looks_along_plus_z_with_y_down` checks it.
Source of the Rerun rule: [`transforms.md:191-192`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/data-model/transforms.md).

**Gap check.** The objects are mocap bodies: the code moves them, physics does not ([`scene.py:99`](scene.py)).
A real scene has objects that fall, roll and lean. This lab has none of that.

### 5.2 Stage 2: what the robot saw

The detector takes the perfect object ids of the simulator and makes them worse on purpose.
It puts a box around the visible 3D points of each object. Then it adds noise, drops objects, invents objects and mixes classes.

**Analogy.** A witness who saw a scene for one tenth of a second. He is mostly right. Sometimes he invents a person.

| Error | Model (ours) | Code |
|---|---|---|
| Position noise | Gaussian. Standard deviation 20 mm at 1 m, times the depth squared. | [`detector.py:99`](detector.py) |
| Miss | Probability 0.15 at 1 m, times the depth squared. | [`detector.py:85`](detector.py) |
| Ghost | Poisson births on a seen surface. The detector repeats a ghost for some frames. | [`detector.py:107`](detector.py) |
| Wrong class | Probability 0.08. The score drops by a factor of 0.7. | [`detector.py:86-102`](detector.py) |
| Confidence | High for a near true object. 0.30 to 0.70 for a ghost. | [`detector.py:88`](detector.py), [`detector.py:126`](detector.py) |
| Partial view | No model: the camera sees one side only. The box around that side is too small. | [`detector.py:95`](detector.py) |

**Do.** Count the errors of 120 frames.

```bash
PY=${IMV_DATA:-$HOME/imv_data}/rerun_env/venv/bin/python
$PY -c "
from perception.object_map.scene import Scene
from perception.object_map.detector import Detector
scene, detector = Scene(), Detector(seed=0)
all_d = [d for f in range(120) for d in detector.detect(scene.observe(f), scene.objects)]
print(len(all_d), 'detections,', sum(d.truth_name is None for d in all_d), 'ghosts,',
      sum(d.truth_name is not None and d.class_id != d.truth_class for d in all_d), 'wrong classes,',
      sum(d.truncated for d in all_d), 'cut by the image border')
"
```

**Observe.**

| Observation (measured) | Why |
|---|---|
| Seed 0 gives 708 detections in 120 frames: 5.9 for each frame. | The camera sees 5 to 8 objects. The detector misses some. |
| Of these, 28 are ghosts, 61 have a wrong class, and the image border cuts 129. | These are the errors of the model above. The map ignores a cut detection. |
| With all noise off, the mean center error of a box is 0.2 mm, of a can 1.3 mm. | The camera sees the top and one side. The box around them is full. |
| With all noise off, the mean center errors of the three balls are 10 mm, 13 mm and 16 mm. | The camera does not see the lower half of a ball. This is the partial view. |
| An object that the image border cuts has a center error of 23 mm on average, 64 mm at most. | The box holds only the visible part. |

**Question.** Why does the noise grow with the square of the depth?
Answer: it is the model of a stereo depth camera, the same law as `add_depth_noise` in [`fundamentals/tsdf_mapping/scenes.py`](../../fundamentals/tsdf_mapping/scenes.py). It is a model, not a measurement.

**Gap check.** A real detector makes errors that depend on the image: light, texture, clutter. Here the errors are random draws.
The ghosts here have a short life. A real false positive can stay as long as its cause stays, for example a reflection.

### 5.3 Stage 3: what the robot believes

The map is a list of tracks. Each frame runs five steps ([`tracker.py:205`](tracker.py)).

```mermaid
flowchart TD
    A["Detections of the frame"] --> I["Ignore: score below 0.25, cut by the image border, outside the workspace"]
    I --> P["1. Predict: each track gets a little more uncertain"]
    P --> G["2. Gate and associate: squared distance below 11.34, smallest total (Hungarian algorithm)"]
    G --> U["3. Update the paired tracks: position, size, class belief"]
    G --> M["4. Track with no detection: a miss counts only if the object is in view"]
    G --> N["5. Detection with no track: a new tentative track"]
    U --> S["State machine"]
    M --> S
    N --> S
```

```mermaid
stateDiagram-v2
    [*] --> tentative: detection with no track
    tentative --> confirmed: 3 hits in the first 5 chances
    tentative --> [*]: 3 misses, or no hit for 20 frames
    confirmed --> lost: 3 misses in a row, in view
    lost --> confirmed: one hit
    lost --> [*]: 8 misses in a row, in view
```

| Step | Standard method | Source | Code |
|---|---|---|---|
| Filter | Kalman filter with A = I and C = I (a resting object), Joseph form | `approximate-filters.md:72-80` | [`tracker.py:120-131`](tracker.py) |
| Gate | Squared Mahalanobis distance against a chi-square threshold | `sensor-fusion.md:145-147` | [`tracker.py:134-142`](tracker.py) |
| Association | Global Nearest Neighbor with the Hungarian algorithm | `sensor-fusion.md:149-156` | [`tracker.py:145`](tracker.py) |
| Initiation | "M hits in the last N frames" | `sensor-fusion.md:156` | [`tracker.py:251`](tracker.py), [`tracker.py:277`](tracker.py) |
| Class | Bayes rule with one assumed error rate (ours) | none | [`tracker.py:162`](tracker.py) |
| Size | One scalar filter for each edge (ours) | none | [`tracker.py:229-231`](tracker.py) |
| Visibility | In the image, in range, not hidden by a nearer surface (ours) | none | [`tracker.py:175`](tracker.py) |

**Analogy.** A guard keeps a list of the people in a building. One sighting gives a pencil entry.
Three sightings give an ink entry. He strikes a name only when he looks into the room and sees nobody.

**Do.** Change M of the confirm rule and compare. M = 1 means: trust each detection.

```bash
PY=${IMV_DATA:-$HOME/imv_data}/rerun_env/venv/bin/python
OUT=${IMV_DATA:-$HOME/imv_data}/rerun_env/recordings/local
$PY -m perception.object_map.run --seed 0 --out $OUT
$PY -m perception.object_map.run --seed 0 --confirm-hits 1 --confirm-window 3 --name seed0_m1 --out $OUT
$PY -m perception.object_map.compare $OUT/object_map_seed0.rrd $OUT/object_map_seed0_m1.rrd \
    --names tracked naive --out $OUT/compare_seed0.rrd
```

**Observe.** Mean of 5 seeds (measured, job 26014509, [`figures/object_map_eval.json`](figures/object_map_eval.json), key `sweep`).

| Rule | Precision | Recall | Frames to confirm | Confirmed ghosts in a run |
|---|---:|---:|---:|---:|
| M = 1 of N = 3 | 0.904 | 0.997 | 0.0 | 8.2 |
| M = 3 of N = 5 (default) | 0.953 | 0.954 | 4.6 | 4.4 |
| M = 5 of N = 7 | 0.995 | 0.910 | 9.3 | 0.6 |

A higher M keeps ghosts out and makes the map slow. No value is right for each robot.

![Life of each track of seed 0](figures/03_track_lifetimes.png)

Figure: each row is one track of seed 0. Track 3 is `box_c`: the camera did not see it from frame 2 to frame 20.
It became "lost" 2 frames after the box left. The map deleted it 5 frames later.
Track 9 is `can_b`: confirmed 2 frames after it arrived.

**Question.** A confirmed track leaves the image for 40 frames. What happens to it?
Answer: nothing. A miss counts only when the object is in view ([`tracker.py:244-250`](tracker.py)).
The test `test_a_confirmed_object_out_of_view_stays_in_the_map` checks it.

**Gap check.**

| Limit | What happens |
|---|---|
| A ghost that the camera never looks at again stays in the map. | The map cannot disprove what it cannot see. |
| The objects rest. The filter has no velocity. | A moving object needs the constant-velocity model (`sensor-fusion.md:141`). |
| One association hypothesis. | Near objects can swap tracks. JPDA or MHT handle that (`sensor-fusion.md:203-204`). |
| The noise of a detection is the same in each direction. | A depth camera is worse along the view ray. |
| No track merge. | Two tracks on one object stay two until one of them dies. |

### 5.4 Stage 4: show it in Rerun

Rerun stores what you log under entity paths, on timelines. The Viewer shows the newest value at the time cursor.
The lab logs each kind of knowledge to its own tree. Thus you can switch each one on and off.

**Analogy.** Three transparent sheets on one map. One sheet holds the sightings, one the beliefs, one the truth.

| What | How the lab logs it | Rerun rule | Code |
|---|---|---|---|
| Raw detections | One batch of `Points3D` for each frame, with labels like "ball 0.83" | A new batch replaces the old one. | [`rerun_log.py:232-236`](rerun_log.py) |
| Frame with no detection | `Clear` | Or the old detections stay visible ([`visible-time-ranges.md:56-65`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/viewer/view-concepts/visible-time-ranges.md)). | [`rerun_log.py:224-227`](rerun_log.py) |
| Believed object | `Transform3D` on the track entity; shape, uncertainty and tag below it | A transform acts on the entity and its children. | [`rerun_log.py:254-278`](rerun_log.py) |
| Shape | `Boxes3D`, `Ellipsoids3D` or `Cylinders3D` with the estimated size | Solid when confirmed, wireframe when not. | [`rerun_log.py:133-140`](rerun_log.py), [`rerun_log.py:268-269`](rerun_log.py) |
| Uncertainty | `Ellipsoids3D`: axes from the eigenvalues of the covariance | Half axis = square root of eigenvalue times 7.81. | [`rerun_log.py:143-152`](rerun_log.py) |
| Class change | `Clear` on the shape, then the new primitive, in the same frame | A `Clear` does not affect data that you log after it ([`clear.md:8-10`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/reference/types/archetypes/clear.md)). | [`rerun_log.py:265-266`](rerun_log.py) |
| Dead track | `StateChange(state="")`, then `Clear(recursive=True)` | The clear hides the entity and its children. | [`rerun_log.py:240-242`](rerun_log.py) |
| Truth | Wireframe shapes, logged when an object arrives | Latest-at: the value stays until a new one or a clear. | [`rerun_log.py:280-295`](rerun_log.py) |
| Ghost mark | `Points3D` with class id 20 above each track with no true object | Only the evaluation knows this. | [`rerun_log.py:297-305`](rerun_log.py) |
| Camera | `Pinhole` (static) and `Transform3D` (each frame) on one entity | First the pose, then the projection. | [`rerun_log.py:184-185`](rerun_log.py), [`rerun_log.py:220`](rerun_log.py) |
| Layout | Blueprint: 4 tabs with 3D views, 2 camera tabs, state lanes, event log, 3 plots | It travels in the file. | [`rerun_log.py:342-388`](rerun_log.py), [`run.py:56`](run.py) |

**Do.** Open the recording (section 9). Then do these four things in the Viewer.

1. Move the time cursor to frame 88 of seed 0. Find the magenta label "ghost #12".
2. Open the tab "1 Saw". See the depth image as a point cloud at the camera.
3. Open the tab "3 Truth and belief". Compare a white wireframe with the colored shape in it.
4. Move the time cursor to frame 57. Find the track with the red tag: the box that is gone.

**Observe.**

![The 3D view "Map" of seed 0 at frame 88](figures/06_map_frame088.png)

| Observation | Why |
|---|---|
| A ball does not sit exactly in its white wireframe: 11.5 mm on average. | Partial view: the camera sees one side of the ball (stage 2). |
| A confirmed object is solid. Its ellipsoid is inside the shape. | After many hits the uncertainty is some millimeters. |
| A new track is a wireframe with a large yellow ellipsoid. | One detection at 0.9 m has a standard deviation of 19 mm. |
| The lane of track 3 in "Track states" ends after the red part. | The logger ends the state and clears the entity. |
| The gray surface has bumps where objects stand. | The TSDF mesh comes from the depth images, with voxels of 15 mm. |

**Question.** The robot does not know which track is a ghost. Why does the recording show it?
Answer: the tree `/eval` uses the truth. It is a layer for the developer. Delete `/eval`, `/truth` and `/metrics`, and the rest is what a real robot can log.

**Gap check.** We saw the picture in the native Viewer 0.44.0 without a display, on a GPU node.
We saw the same picture in the web Viewer, in headless Chrome and headless Firefox on the cluster (section 9.3).
No person looked at it in a browser with a display: section 9.5 gives the steps for a laptop.

### 5.5 Stage 5: ask the recording

The file is a small database. Each component of each entity is a column. Each frame is a row.
[`query.py`](query.py) reads the columns and computes the evaluation. It does not import the simulator or the tracker.

**Analogy.** A flight recorder. After the flight you do not ask the pilot. You read the box.

```python
from rerun.chunk import RrdReader
store = RrdReader("object_map_seed0.rrd").stream().collect()
table = store.reader(index="frame", contents=["/belief/objects/003", "/truth/objects/box_c"]).to_pandas()
print(table[["frame", "/belief/objects/003:StateChange:state", "/truth/objects/box_c:Transform3D:translation"]].iloc[53:64])
```

**Do.** Run the lines above with `$PY` on a recording of seed 0.

**Observe (measured).**

| Frame | State of track 3 | Truth cell of `box_c` | Meaning |
|---:|---|---|---|
| 0 | `[tentative]` | `[[0.38, 0.18, 0.435]]` | The logger wrote the box one time. |
| 21 to 56 | `[confirmed]` | null, then `[]` in frame 55 | An empty list: a `Clear` hit the entity. The box left. |
| 57 to 61 | `[lost]` | null | In view, three misses in a row. |
| 62 | `[]` | null | The map deleted the track. The logger cleared it. This is the last row. |

| Number | How the query gets it | Code |
|---|---|---|
| Alive frames of a track | The frames in which its position cell holds a value | [`query.py:64-79`](query.py) |
| Presence of a true object | From its first value to its first empty cell | [`query.py:82-101`](query.py) |
| Precision, recall, position error | One-to-one match of confirmed tracks and true objects within 0.08 m, for each frame | [`evaluation.py:36`](evaluation.py), [`query.py:157-176`](query.py) |
| Ghost track | A track with a true object in less than half of its frames | [`query.py:180`](query.py) |
| Frames to confirm | First "confirmed" frame minus first frame, for tracks of true objects | [`query.py:182`](query.py) |
| Response to a scene event | Frames until a confirmed track is near the new object, or no longer near the old place | [`query.py:186-195`](query.py) |
| Detection counts | `array_length`, `unnest_columns` and `aggregate` in DataFusion | [`query.py:113-128`](query.py) |
| Run settings | Static properties, read with `index=None` | [`query.py:51-54`](query.py) |

**Question.** Why does the query not use `fill_latest_at=True` to know if an object is present?
Answer: in rerun-sdk 0.44.0 that option fills the frames after a `Clear` with the old value (measured, digest section 9).
The query reads each cell and treats an empty list as "cleared" ([`query.py:40-42`](query.py)).

**Gap check.** `collect()` loads the whole file into memory. That is fine for 5 MB.
For large files use the lazy store `RrdReader(path).store()` or a catalog server. We did not run these two.

---

## 6. Measured Results

Slurm job 26014509, 2026-11-28, a CPU node, 1 min 37 s for tests, 20 runs and the evaluation.
All numbers below come from the files, through [`query.py`](query.py). JSON: [`figures/object_map_eval.json`](figures/object_map_eval.json).

| Seed | Detections | Tracks | Ghost tracks (confirmed) | Precision | Recall | Position error | Precision, last frame |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 708 | 13 | 5 (4) | 0.976 | 0.954 | 7.3 mm | 1.000 |
| 1 | 706 | 15 | 7 (3) | 0.949 | 0.952 | 6.5 mm | 0.875 |
| 2 | 717 | 20 | 12 (9) | 0.901 | 0.953 | 7.9 mm | 1.000 |
| 3 | 712 | 18 | 10 (3) | 0.977 | 0.957 | 8.6 mm | 1.000 |
| 4 | 708 | 16 | 8 (3) | 0.961 | 0.956 | 7.6 mm | 1.000 |

| Number over 5 seeds | Mean | Standard deviation |
|---|---:|---:|
| Precision of confirmed objects, all frames | 0.953 | 0.028 |
| Recall of confirmed objects, all frames | 0.954 | 0.002 |
| Precision, last frame | 0.975 | 0.050 |
| Recall, last frame | 1.000 | 0.000 |
| Position error of confirmed objects | 7.6 mm | 0.7 mm |
| Position error: box, ball, can | 5.1 mm, 11.5 mm, 3.9 mm | 0.8 mm, 1.3 mm, 0.2 mm |
| Class accuracy of confirmed objects | 0.999 | 0.001 |
| Frames from the first detection to "confirmed" | 4.6 | 0.1 |
| Ghost tracks in a run | 8.4 | 2.4 |
| Confirmed ghost tracks in a run | 4.4 | 2.3 |
| Life of a ghost track | 13.8 frames | 3.6 frames |
| Size of one recording | 4.77 MB | 0.06 MB |

Scene events: the map confirmed `can_b` 2 frames after it arrived in 4 seeds, and 3 frames in one seed.
The map dropped `box_c` 0 to 2 frames after it left.

![Objects in the map over time](figures/01_tracks_over_time.png)

![Position error over time and by class](figures/02_position_error.png)

![Frames to confirm and life of ghosts](figures/04_confirm_and_ghost_life.png)

| Observation | Why |
|---|---|
| The recall is 0.95, not 1.0. | The first frames have no confirmed object. The camera sees `box_c` again only in frame 21. |
| The precision is below 1.0. | A ghost that lives 3 frames gets confirmed. It needs 3 misses in view to lose that state. |
| The error of the ball is 2 times the error of the box. | Partial view (stage 2). A filter averages random noise away. It cannot average a bias away. |
| The confirmed line is above the truth line for some frames. | Confirmed ghosts, and `box_c` for 2 frames after it left. |

---

## 7. How To Use This Professionally

Each row is a convention of this lab. The column "Proof" gives our code or the Rerun source.

| Topic | Convention | Proof |
|---|---|---|
| Entity names | `/<layer>/<kind>/<instance>/<part>`, lower case. Layers: `seen`, `belief`, `truth`, `map`, `eval`, `metrics`, `log`. | [`rerun_log.py:55-118`](rerun_log.py) |
| Entity names | One entity for each tracked object. One batch entity for the detections of a frame. | [`entity-path.md:108-114`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/data-model/entity-path.md), [`rerun_log.py:91`](rerun_log.py) |
| Entity names | Stable ids with leading zeros: `/belief/objects/007`. No time and no frame number in a path. | [`entity-path.md:113-114`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/data-model/entity-path.md), [`rerun_log.py:92`](rerun_log.py) |
| Frames | One world frame: the root `/` is the map frame, z up, meters. | [`rerun_log.py:179`](rerun_log.py) |
| Frames | Only the camera and the tracks have a `Transform3D`. All other entities are in the map frame. | [`transforms.md:18-19`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/data-model/transforms.md), [`rerun_log.py:220`](rerun_log.py), [`rerun_log.py:259`](rerun_log.py) |
| Frames | The camera entity has the optical frame: x right, y down, z forward. | [`transforms.md:191-192`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/data-model/transforms.md), [`scene.py:118-124`](scene.py) |
| Frames | Quaternions are `xyzw`. SciPy gives that order. | [`transforms.md:232-235`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/data-model/transforms.md), [`rerun_log.py:219-220`](rerun_log.py) |
| Frames | Use implicit frames or named frames, not both. This lab uses implicit frames. | [`transforms.md:111-114`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/data-model/transforms.md) |
| Class ids | One table at the root. A subtree can have its own table: `/truth` is white. | [`rerun_log.py:121-130`](rerun_log.py), [`rerun_log.py:180-181`](rerun_log.py) |
| Class ids | Log `class_ids`, not colors. Then one edit of the table changes each view. | [`annotation-context.md:9-11`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/viewer/view-concepts/annotation-context.md), [`rerun_log.py:269`](rerun_log.py) |
| Class ids | Keep object classes (1 to 3) and track states (10 to 12) in different id ranges. | [`rerun_log.py:33-36`](rerun_log.py) |
| Static | Static: annotation context, view coordinates, pinhole, plot styles. | [`static.md:36-43`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/data-model/static.md), [`rerun_log.py:176-187`](rerun_log.py) |
| Temporal | All that can change: poses, detections, tracks, the truth, the mesh. | [`rerun_log.py:191-215`](rerun_log.py) |
| Time | Two timelines: `frame` (sequence) and `sim_time` (duration). No wall clock in a simulation. | [`timelines.md:12`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/data-model/timelines.md), [`rerun_log.py:195-196`](rerun_log.py), [`run.py:50`](run.py) |
| Uncertainty | Log the covariance as an ellipsoid of a stated probability, here 0.95. | [`rerun_log.py:143-152`](rerun_log.py), test `test_the_uncertainty_ellipsoid_has_the_axes_of_the_covariance` |
| Uncertainty | Log one number too (`sigma_mm`), for plots and queries. | [`rerun_log.py:260-262`](rerun_log.py), [`tracker.py:94`](tracker.py) |
| Uncertainty | Put the confidence next to the geometry as its own column. | [`archetypes.md:102-104`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/data-model/archetypes.md), [`rerun_log.py:235-236`](rerun_log.py) |
| Stale data | Log a `Clear` when a thing ends. A value stays visible until then. | [`clears.md:6-9`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/send-data/clears.md), [`rerun_log.py:242`](rerun_log.py) |
| Stale data | A `Clear` does not delete data. It hides it from that time on. | [`clears.md:37-39`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/send-data/clears.md) |
| Queries | Give the numbers stable column names with `DynamicArchetype`. Do not parse labels. | [`archetypes.md:82-95`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/data-model/archetypes.md), [`rerun_log.py:260-262`](rerun_log.py) |
| Queries | Log the settings of the run as recording properties. | [`run.py:53-55`](run.py), [`query.py:51-54`](query.py) |
| Queries | Select entities with `contents`. It sets the rows and the columns. | [`dataframe-queries.md:106-111`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/query-and-transform/dataframes/dataframe-queries.md), [`query.py:67`](query.py) |
| Queries | Check the logger against the query in a test. | test `test_the_numbers_of_the_query_equal_the_numbers_of_the_run` |
| Size | Measure first: `rerun rrd stats FILE.rrd` and [`query.py:131`](query.py) `bytes_by_layer`. | [`optimize-chunks.md:65`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/chunks-and-rrd/optimize-chunks.md) |
| Size | Use small data types: depth as 16-bit millimeters, masks as 8-bit. | [`rerun_log.py:221-223`](rerun_log.py) |
| Size | Log a large thing only when it changed enough: the mesh each 10 frames. | [`run.py:65`](run.py) |
| Size | An offline run needs no low latency: a flush period of 5 s gives few, large chunks. | [`micro-batching.md:20`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/sinks-and-modes/micro-batching.md), [`run.py:47-49`](run.py) |
| Size | Send a finished time series with `send_columns`: one call, not one call for each point. | [`send-columns.md:22-27`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/send-data/send-columns.md), [`rerun_log.py:321-333`](rerun_log.py) |
| Layout | Send the blueprint into the file. Each person then sees the same views. | [`blueprints.md:102-105`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/viewer/blueprints.md), [`run.py:56`](run.py) |
| Layout | One application id for all runs of a kind: they share the blueprint. | [`blueprints.md:37-39`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/viewer/blueprints.md), [`rerun_log.py:28`](rerun_log.py) |
| Layout | Give each run a recording id that you can read: `seed0`. | [`recordings.md:123-128`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/data-model/recordings.md), [`run.py:41`](run.py), [`run.py:49`](run.py) |
| Two runs | The Viewer shows one recording at a time. Switch in the sources panel. | [`recordings.md:79-80`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/data-model/recordings.md) |
| Two runs | For one window, copy both runs into one recording below `/a` and `/b`. | [`compare.py:23-37`](compare.py), [`rerun_log.py:391-406`](rerun_log.py) |
| Two runs | For a yes or no answer use `rerun rrd compare A.rrd B.rrd`. Not run by us. | [`cli.md:639-645`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/reference/cli.md) |
| Honesty | Keep truth and evaluation in their own trees. A real robot logs the other trees only. | [`rerun_log.py:280`](rerun_log.py), [`rerun_log.py:297`](rerun_log.py) |

Where the bytes of one recording are (seed 0, Arrow bytes before compression, measured with `bytes_by_layer`):

| Layer | Bytes | Share |
|---|---:|---:|
| `/seen/camera/depth` (120 images, 16-bit) | 10,375,590 | 51.6 % |
| `/seen/camera/segmentation` (120 images, 8-bit) | 5,191,590 | 25.8 % |
| `/map/mesh` (13 meshes) | 4,033,936 | 20.1 % |
| `/belief/objects` (13 tracks) | 353,987 | 1.8 % |
| All other entities | 149,877 | 0.7 % |

The file has 4.70 MB: LZ4 brings 19.7 MiB down to 4.2 MiB (`rerun rrd stats`).
With the flush period of 5 s the run gives 165 chunks and 4.70 MB.
With the default flush period of 0.2 s the same run gives about 1,400 chunks and 7.1 MB.
Two runs gave 1,434 and 1,384 chunks: the default flush follows the wall clock.

---

## 8. API/Interface

| Function | Input | Output |
|---|---|---|
| `scene.Scene(config).observe(frame)` | Frame number | `Observation`: camera pose, intrinsics, depth image, object index image |
| `detector.Detector(config, seed).detect(obs, objects)` | Observation | List of `Detection` |
| `tracker.ObjectMap(config).step(frame, detections, obs)` | Detections of one frame | `StepReport`: events, pairs, deleted tracks. The tracks are in `.tracks`. |
| `tracker.kalman_update(mean, covariance, measurement, noise)` | One position measurement | New mean and covariance |
| `tracker.associate(cost, gate)` | Squared distances of tracks and detections | Pairs, free tracks, free detections |
| `evaluation.score_frame(...)` | Track and truth positions | True positives, false positives, false negatives, errors |
| `rerun_log.MapLogger(recording, scene).log_frame(...)` | All data of one frame | Writes to the recording. Returns the score. |
| `rerun_log.blueprint(prefix)` | Optional root prefix | The Viewer layout |
| `run.run_scenario(seed, path, ...)` | Seed and file path | Writes the `.rrd` file. Returns a summary dict. |
| `query.evaluate(path, prefix)` | A `.rrd` file | Dict with all numbers of section 6 |
| `compare.merge(a, b, out, name_a, name_b)` | Two `.rrd` files | One `.rrd` file with both runs |

| Program | Options |
|---|---|
| `python -m perception.object_map.run` | `--seed`, `--out DIR`, `--name`, `--frames`, `--confirm-hits`, `--confirm-window`, `--mesh-every`, `--voxel` |
| `python -m perception.object_map.query` | `RECORDINGS...`, `--json FILE`, `--figures DIR`, `--sweep DIR` |
| `python -m perception.object_map.compare` | `A.rrd B.rrd`, `--names A B`, `--out FILE` |
| `python -m perception.object_map.screenshot` | `FILE.rrd`, `--frame`, `--view NAME`, `--out FILE`. Needs a GPU or a software renderer. |
| `python -m perception.object_map.check_web_viewer` | `probe`, `way-a FILE.rrd`, `way-b FILE.rrd`. Options: `--browser`, `--flags`, `--frame`, `--attach`, `--web-port`, `--data-port`, `--shot FILE`, `--report FILE`, `--style CSS`, `--allow-network`. Needs the venv of section 9.3. |
| `perception/object_map/serve_job.sh` | Variables `ROOT`, `FILE`, `PORT_A`, `PORT_WEB`, `PORT_DATA`, `SECONDS_UP` (at most 540), `VENV` |
| `slurms/object_map_rerun.sh` | Variables `SEEDS`, `FRAMES`, `SWEEP`, `VENV`, `OUT_ROOT` |

---

## 9. View The Recordings From A Laptop

The Slurm job writes to `$IMV_DATA/rerun_env/recordings/`, into a folder with the job ID as its name.
The Viewer must be 0.44.0 or newer: a file from SDK 0.44.0 has no guarantee in an older Viewer.
Source: [`rrd-format.md:296-297`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/chunks-and-rrd/rrd-format.md).

```mermaid
flowchart LR
    B["Browser on the laptop<br/>http://127.0.0.1:PORT"] --> T["Tunnel<br/>ssh -N -L PORT:localhost:PORT"]
    T --> J["Jump host<br/>a login node"]
    J --> N["Server node<br/>sshd, only with your job"]
    N --> S["Server on 127.0.0.1:PORT<br/>way A or way B"]
```

| Term | Meaning |
|---|---|
| Way A | [`tools/serve_recordings.py`](../../tools/serve_recordings.py): a page with a file list and the npm web Viewer. One port. |
| Way B | `rerun --serve-web`: the page of the `rerun` program. A web port and a data port. |
| Web port | The port that serves the page and the Wasm file over HTTP. |
| Data port | The gRPC port of way B. The browser reads the recording from it. |
| Tunnel | One `ssh -N -L` process. It forwards a port of the laptop to the loopback address of the server node. |
| Server node | The compute node where the server runs. It accepts your SSH only while a job of yours runs there. |
| Browser host | The machine where the browser runs. In our tests it is a second cluster node. For you it is the laptop. |
| Check | [`check_web_viewer.py`](check_web_viewer.py): it opens the page in a headless browser and judges the result by program. |

State of the proof on 2026-11-28:

| Part | State | Section |
|---|---|---|
| The servers answer | Verified with `curl` on the cluster. | 9.1, 9.2 |
| A browser engine draws the recording | Verified on the cluster: headless Chrome 155 and Firefox 159, for way A and way B. | 9.3 |
| The tunnel carries the page and the data | Verified between two cluster nodes: direct, and through a login node. | 9.4 |
| Your laptop | Not tested. We had no laptop for these tests. | 9.5 |

### 9.1 Way A: the file page of this repository (one port)

[`tools/serve_recordings.py`](../../tools/serve_recordings.py) serves a page with a list of the `.rrd` files and the Rerun web Viewer.
It takes the Viewer version from the python that runs it ([`serve_recordings.py:35-37`](../../tools/serve_recordings.py)). Thus use the python of the Rerun venv.

1. On the cluster, start the server on the node where your shell runs. Run the command from the repository root.

   ```bash
   DATA=${IMV_DATA:-$HOME/imv_data}
   "$DATA/rerun_env/venv/bin/python" tools/serve_recordings.py \
       "$DATA/rerun_env/recordings/26014509" --port 9100
   ```

2. On the laptop, open the tunnel. Set `CLUSTER_USER` to your user name on the cluster.
   Set `NODE` to the name that `hostname -f` prints on the node. Set `JUMP` to a login node that your laptop can reach.
   The values below are examples. We did not test a login from outside the cluster network (9.4).

   ```bash
   CLUSTER_USER=alice
   NODE=gpu-node-1.example.org
   JUMP=login.example.org
   ssh -N -o ExitOnForwardFailure=yes -L 9100:localhost:9100 -J "$CLUSTER_USER@$JUMP" "$CLUSTER_USER@$NODE"
   ```

3. On the laptop, open `http://127.0.0.1:9100/?rrd=object_map_seed0.rrd` in a browser.
4. Stop the tunnel with Ctrl+C.
5. Stop the server with Ctrl+C.

We ran the server on GPU node 1 for 30 s. Each check ran on that node, with `curl` if the row names a URL.
An earlier run on GPU node 2 gave the same status codes and the same sizes.

| Check on the cluster | Result |
|---|---|
| `ss -ltn` while the server runs | One listener: `127.0.0.1:9100`. |
| `http://127.0.0.1:9100/` | HTTP 200. The page holds `VIEWER_VERSION = "0.44.0"`. |
| `http://127.0.0.1:9100/list.json` | 21 recordings: 5 seeds, 15 runs of the study, 1 comparison. |
| `http://127.0.0.1:9100/viewer/re_viewer_bg.wasm` | HTTP 200, 73,813,539 bytes. |
| `http://127.0.0.1:9100/rrd/object_map_seed0.rrd` | HTTP 200, 4,701,768 bytes: the size of the file. |
| A path outside the root (`/rrd/../../venv/pyvenv.cfg`) | HTTP 404. |
| `~/.cache/rerun-web-viewer/0.44.0/package.json` | `"version": "0.44.0"`: the same as the SDK that wrote the files. |
| After the stop | No process listens on port 9100. |

The first start loads the Viewer package (74 MB of Wasm) from `registry.npmjs.org` into `~/.cache/rerun-web-viewer/`.
The server binds `127.0.0.1` ([`serve_recordings.py:128`](../../tools/serve_recordings.py)).
The tunnel of step 2 ends on the server node itself. Thus `127.0.0.1` is enough, and no other node can reach the server.
The repository has a second pattern: `--bind 0.0.0.0`, and a tunnel that ends on the login node.
Pattern: [`slurms/isaac_lime_view.sh:65-69`](../../slurms/isaac_lime_view.sh). We did not run that pattern.

### 9.2 Way B: `rerun --serve-web` (two ports)

1. On the cluster, serve one file.

   ```bash
   DATA=${IMV_DATA:-$HOME/imv_data}
   "$DATA/rerun_env/venv/bin/rerun" --serve-web --bind 127.0.0.1 \
       --web-viewer-port 9190 --port 9877 \
       "$DATA/rerun_env/recordings/26014509/object_map_seed0.rrd"
   ```

2. On the laptop, open the tunnel for the web port and for the data port. Set the three variables as in 9.1 step 2.

   ```bash
   CLUSTER_USER=alice
   NODE=gpu-node-1.example.org
   JUMP=login.example.org
   ssh -N -o ExitOnForwardFailure=yes -L 9190:localhost:9190 -L 9877:localhost:9877 \
       -J "$CLUSTER_USER@$JUMP" "$CLUSTER_USER@$NODE"
   ```

3. On the laptop, open `http://127.0.0.1:9190?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A9877%2Fproxy`.
4. Stop the tunnel with Ctrl+C.
5. Stop the server with Ctrl+C.

The rule for the ports of way B (measured in 9.4):

| Question | Answer |
|---|---|
| Who opens the data port? | The Viewer in the browser. The page comes from the web port. Then the Viewer connects to the data port itself. |
| What tells the Viewer where the data is? | The query parameter `url` of the page: `rerun+http://localhost:9877/proxy`, URL-encoded. |
| Must the laptop forward the two ports? | Yes. With the web port alone the page shows the welcome screen and no recording. |
| Can the laptop use other port numbers? | Yes. Then put the laptop port of the data in `url`, and the laptop port of the page in the address. |

We ran the command of step 1 on GPU node 1 for 25 s. Each check ran on that node.
An earlier run on GPU node 2 gave the same listeners, the same sizes and the same URL.

| Check on the cluster | Result |
|---|---|
| The log of `rerun` | It loaded the file. It printed the URL of step 3. |
| `ss -ltn` while the program runs | Two listeners: `127.0.0.1:9190` and `127.0.0.1:9877`. |
| `curl` on `http://127.0.0.1:9190/` | HTTP 200, 63,147 bytes, title "Rerun Viewer". |
| `curl` on `http://127.0.0.1:9190/re_viewer_bg.wasm` | HTTP 200, 48,119,326 bytes. |
| `curl` on `http://127.0.0.1:9877/` (plain HTTP on the gRPC port) | HTTP 400. This shows only that the port answers. |
| `rerun --version` | `rerun-cli 0.44.0`: the same version as the SDK that wrote the file. |
| `ss -ltn` after the stop | No listener on the two ports. |

The browser test of 9.3 shows that the data arrives. The Viewer in the browser reported the recording with frames 0 to 119.
Without `--bind` the default is `0.0.0.0`: all interfaces. A run without `--bind` on GPU node 2 listened on `0.0.0.0`.
`venv/bin/rerun` is a Python script. It starts the real program as a child process.
Ctrl+C sends an interrupt to the process group. That stops the two processes (measured with `kill -INT` to the group).
A `kill` of the script alone leaves the child, and the child keeps the two ports (measured).
Source: [`remote-viewing.md:81-100`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/sinks-and-modes/remote-viewing.md), [`cli.md:57-62`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/reference/cli.md).

### 9.3 What a browser engine drew on the cluster

The check drives a real browser engine with no display. It needs its own venv, because the Rerun venv has no Playwright.

| Item | Value |
|---|---|
| Venv of the check | `$IMV_DATA/web_viewer_check/venv`: Python 3.12, `playwright` 1.65.2, `pillow`, `numpy`. |
| Chrome | Chrome for Testing 155.0.8059.39, headless shell: `~/.local/share/iris/chrome`, the browser of the iris screenshot tool. |
| Firefox | Firefox 159.0, the build of Playwright: `$IMV_DATA/web_viewer_check/browsers`. |
| Nodes | GPU node 1 (one Tesla V100, driver 580.178.04) and GPU node 2 (one Tesla V100). |

Make the venv one time.

1. Make the venv.

   ```bash
   CHECK=${IMV_DATA:-$HOME/imv_data}/web_viewer_check
   pixi exec uv venv --python 3.12 "$CHECK/venv"
   ```

2. Install the packages.

   ```bash
   CHECK=${IMV_DATA:-$HOME/imv_data}/web_viewer_check
   pixi exec uv pip install --python "$CHECK/venv/bin/python" playwright pillow numpy pytest
   ```

3. Load the Firefox of Playwright into the data folder.

   ```bash
   CHECK=${IMV_DATA:-$HOME/imv_data}/web_viewer_check
   PLAYWRIGHT_BROWSERS_PATH=$CHECK/browsers "$CHECK/venv/bin/python" -m playwright install firefox
   ```

Run the check from the repository root. Each command starts its server on `127.0.0.1`, and stops it at the end.

```bash
PYW=${IMV_DATA:-$HOME/imv_data}/web_viewer_check/venv/bin/python
REC=${IMV_DATA:-$HOME/imv_data}/rerun_env/recordings/26014509/object_map_seed0.rrd
$PYW -m perception.object_map.check_web_viewer probe --flags egl
$PYW -m perception.object_map.check_web_viewer way-a "$REC" --flags software
$PYW -m perception.object_map.check_web_viewer way-b "$REC" --flags egl
xvfb-run -a $PYW -m perception.object_map.check_web_viewer way-b "$REC" --browser firefox
```

**What the browser gives to a page.** The command `probe` makes a `webgl2` context and reads the renderer string.
Measured on GPU node 1. A bare `chrome --headless --no-sandbox --dump-dom` command gave the same strings for the four Chrome rows.
Playwright adds its own default flags. Thus the bare command is the proof for the row "no flag".
Job 26016921 gave the same strings for `none` and `egl` on GPU node 2.

| Browser | Flags or settings | Renderer string of WebGL2 | WebGPU |
|---|---|---|---|
| Chrome 155 | no flag (`--flags none`) | `ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)` | no |
| Chrome 155 | `--enable-unsafe-swiftshader --use-angle=swiftshader --ignore-gpu-blocklist` (`software`) | The same SwiftShader string: software. | no |
| Chrome 155 | `--use-gl=angle --use-angle=gl-egl --ignore-gpu-blocklist` (`egl`) | `ANGLE (NVIDIA Corporation, Tesla V100-PCIE-32GB/PCIe/SSE2, OpenGL ES 3.2)` | no |
| Chrome 155 | `--use-gl=angle --use-angle=vulkan --enable-features=Vulkan --ignore-gpu-blocklist` (`vulkan`) | `ANGLE (NVIDIA, Vulkan 1.4.312 (NVIDIA Tesla V100-PCIE-32GB (0x00001DB6)), NVIDIA)` | yes |
| Firefox 159 | headless, no display | None. See the errors below. | no |
| Firefox 159 | headless, with `xvfb-run -a` | `Tesla V100-PCIE-32GB/PCIe/SSE2` | no |
| Firefox 159 | `xvfb-run -a`, and the two Mesa variables below | `llvmpipe (LLVM 21.1.8, 256 bits)`: software. | no |
| Firefox 153.6.0esr of the node (`/usr/bin/firefox`) | The same three settings | The same three results. | not read |

The two Mesa variables: `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json` and `LIBGL_ALWAYS_SOFTWARE=1`.
With no flag, Chrome prints a line that starts with this text:
`Automatic fallback to software WebGL has been deprecated. Please use the --enable-unsafe-swiftshader flag`.

**What the check tests.** Seven checks, each by program ([`check_web_viewer.py`](check_web_viewer.py), function `judge`).

| No. | Check | How |
|---:|---|---|
| 1 | The browser gives WebGL2 or WebGPU. | The renderer string of the page. |
| 2 | The page is no error screen. | The text of the page and the console hold no known error text. |
| 3 | The canvas is not one flat color. | The screenshot of the browser window: 64 colors or more, and no color fills 97 %. |
| 4 | The Viewer holds the recording. | The Viewer reports its state: recording `object_map:seed0`, timeline `frame` from 0 to 119. |
| 5 | The time cursor is at frame 88, paused. | The check sets the time. Then it reads the state again. |
| 6 | Each view reports no problem. | The state lists 11 views. Each has 0 reports. |
| 7 | The 3D view matches the native screenshot. | The Viewer gives a picture of the view "Map". The check compares it with `06_map_frame088.png`. |

Check 7 has two parts. Part one: the two pictures correlate on a gray grid of 36 x 56 cells (limit 0.6).
Part two uses four lab colors: box blue, ball orange, can aqua, confirmed green.
Each color fills a third of its native area or more.

**Results.** Each row is one run on GPU node 1. Each run passed 7 of 7 checks.
"Similarity" is the correlation of check 7. "Time" is the time from the page load to the complete data.

| Way | Browser | Graphics | Backend of the Viewer | Time | Similarity | Console errors |
|---|---|---|---|---:|---:|---:|
| A | Chrome 155, `none` | SwiftShader | WebGL2 | 18.6 s | 0.925 | 0 |
| A | Chrome 155, `software` | SwiftShader | WebGL2 | 14.1 s | 0.925 | 0 |
| A | Chrome 155, `egl` | V100, OpenGL ES | WebGL2 | 15.7 s | 0.925 | 0 |
| A | Chrome 155, `vulkan` | V100, Vulkan | WebGPU | 2.5 s | 0.925 | 0 |
| A | Firefox 159, `xvfb-run` | V100 | WebGL2 | 7.3 s | 0.925 | 0 |
| A | Firefox 159, `xvfb-run`, Mesa | llvmpipe | WebGL2 | 7.1 s | 0.925 | 0 |
| B | Chrome 155, `none` | SwiftShader | WebGL2 | 23.3 s | 1.000 | 3 |
| B | Chrome 155, `software` | SwiftShader | WebGL2 | 12.7 s | 1.000 | 3 |
| B | Chrome 155, `egl` | V100, OpenGL ES | WebGL2 | 13.4 s | 1.000 | 3 |
| B | Chrome 155, `vulkan` | V100, Vulkan | WebGPU | 2.8 s | 1.000 | 3 |
| B | Firefox 159, `xvfb-run` | V100 | WebGL2 | 6.3 s | 1.000 | 3 |
| B | Firefox 159, `xvfb-run`, Mesa | llvmpipe | WebGL2 | 9.3 s | 1.000 | 3 |

Job 26016921 ran the check on GPU node 2 too: way A with `none` and way B with `egl`. Each passed 7 of 7.

| Fact of the runs | Value |
|---|---|
| State that the Viewer reported | Viewer 0.44.0, recording `Recording:object_map:seed0`, `frame` 0 to 119, cursor at 88, paused, 11 views. |
| Way B against the native window | The window has the size of `05_viewer_frame088.png`. Correlation of the two windows: 0.997. |
| Similarity of way A | 0.925 and not 1.0: the view "Map" has 966 x 525 pixels there, the native one 1145 x 726. |
| Canvas of way B | 1920 x 1080 pixels, 10,614 to 11,192 colors. The most frequent color fills 65.7 %. |
| The 3 console errors of way B | All from the check: it blocks each request to another host. With `--allow-network` the count is 0. |
| Requests of way B to other hosts | `fonts.googleapis.com` (a font) and `app.rerun.io` (the list of examples). The Viewer draws without them. |
| Requests of way A to other hosts | None. Each run took about 30 s. |
| Console of the Viewer with WebGL2 | About 24,940 debug lines, most of them shader text. With WebGPU: 200. |
| Warnings | "Software rasterizer detected" with SwiftShader and llvmpipe. `Timeline "frame" not found` one time in way A, before the data. |

*Way A in headless Chrome: the page of this repository with the web Viewer at frame 88*

Figure: way A at frame 88 of seed 0. Chrome 155 with SwiftShader on GPU node 1. The server ran on server node 1 (9.4).
The page came through the tunnel with the jump host (9.4). Left: the file list of the page. Right: the web Viewer.
We removed the folder path below the page title from the picture.
The Viewer shows the same objects as the native picture of section 1: the table, the labeled objects, "ghost #12".
The orange text "Software rasterizer" is the warning of the Viewer. The lower quarter of the page is empty: see the table below.

![Way B in headless Chrome: the page of the rerun program at frame 88](figures/08_web_viewer_way_b_frame088.png)

Figure: way B at frame 88 of seed 0. Chrome 155 with the V100 through EGL on GPU node 1, server on server node 1, direct tunnel.
The picture equals the native picture of section 1, but for the top bar. The camera view shows the same 7 detections with the same scores.

What we found on the way:

| Finding | Detail |
|---|---|
| The Viewer of way A filled a 2:1 box, not the page. Fixed on 2026-11-28. | Before the fix the canvas had 1620 x 810 pixels in a window of 1920 x 1080. |
| Cause | The npm package sets `position: relative` on the parent element ([`index.ts:1692`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/rerun_js/web-viewer/index.ts)). This overrode `#viewer` in [`index.html`](../../tools/rerun_page/index.html). |
| Change, applied in `tools/rerun_page/index.html` | `#viewer { position: absolute !important; inset: 0; }`. A new run of `check_web_viewer way-a` measured a canvas of 1620 x 1080 pixels and passed 7 of 7 checks. |
| Firefox with no display has no WebGL. | Default: `AllowWebgl2:false restricts context creation on this system`. |
| The same with `webgl.force-enabled` | `tryNativeGL ()`, then `Exhausted GL driver options. (FEATURE_FAILURE_WEBGL_EXHAUSTED_DRIVERS)`. |
| Playwright cannot start `/usr/bin/firefox`. | `BrowserType.launch: Failed to launch the browser process.` It needs its own Firefox build. |
| The earlier error "webgl2 not available" did not occur again. | An earlier session reported it for GPU node 2. On 2026-11-28 the same Chrome drew the Viewer there, with no flag. |
| The iris screenshot tool draws way A too. | `iris URL -o FILE.png --wait 20000 --scale 1` gave a picture of the Viewer with the recording, on the two nodes. |
| A paused Viewer answers a request only after an event. | The check moves the mouse on the top bar. Events from `dispatchEvent` did not help. |
| Way A keeps the `WebViewer` object inside a module. | The check adds one statement to `viewer/index.js` in the browser. It stores the object. No file changes. |

### 9.4 The tunnel between two cluster nodes

A laptop is not in the cluster. Thus the test uses a second node as the browser host.

| Role | Host | What ran there |
|---|---|---|
| Server node | Server node 1 (job 26016728) and server node 2 (job 26017042). CPU nodes, no GPU. | [`serve_job.sh`](serve_job.sh): way A and way B on `127.0.0.1`, for a fixed time. |
| Browser host | GPU node 1, our interactive job | The tunnel (`ssh -N -L`) and the check with `--attach`, through `127.0.0.1`. |
| Jump host | A login node of the cluster | Only the SSH hop of tests 3 and 4. |

The commands below use example names for these hosts.
`server-node-1.example.org` and `server-node-2.example.org` are the server nodes. `login.example.org` is the jump host.

The server job, from the repository root:

```bash
tools/submit.sh perception/object_map/serve_job.sh
```

The job prints the node name and the tunnel command to its log: `object_map_view_JOBID.out` in `$IMV_LOGS` (default `logs/`).
Job 26016728 ran for 480 s, with an earlier stop code of the script. It ended by itself: COMPLETED, exit 0, 8 min 3 s.
Job 26017042 ran for 170 s (`--export=ALL,SECONDS_UP=170`), with the final stop code.
It ended by itself too: COMPLETED, exit 0, 2 min 53 s.
The last line of each log: "Listeners left on the three ports: 0".

| No. | Test | Command on the browser host | Result |
|---:|---|---|---|
| 1 | No tunnel | `curl http://server-node-1.example.org:9100/`, and the same for 9190 and 9877 | `Connection refused` for each port: the servers listen on `127.0.0.1` only. |
| 2 | Direct tunnel, the same ports | `ssh -N -L 9100:localhost:9100 -L 9190:localhost:9190 -L 9877:localhost:9877 server-node-1.example.org` | Way A: 7 of 7. Way B: 7 of 7. Chrome with `egl`. |
| 3 | Tunnel through the jump host, other ports | `ssh -N -L 19100:localhost:9100 -L 19190:localhost:9190 -L 19877:localhost:9877 -J login.example.org server-node-1.example.org` | Way A: 7 of 7. Way B: 7 of 7. Chrome with `software`. |
| 4 | Tunnel through the jump host, the same ports: the laptop commands of 9.1 and 9.2 in one | `ssh -N -L 9100:localhost:9100 -L 9190:localhost:9190 -L 9877:localhost:9877 -J login.example.org server-node-2.example.org` | Way A: 7 of 7. Way B: 7 of 7. Chrome with `egl`. |
| 5 | Way B with the web port alone | `ssh -N -L 29190:localhost:9190 server-node-1.example.org` | The page: HTTP 200. The check: 2 of 7. No recording. |
| 6 | One host, second ports | The command of test 3 with no `-J`, from GPU node 1 to GPU node 1 | Way A: 7 of 7. Way B: 7 of 7. |

Each `ssh` command of the tests had three more options. They change no path.
The options: `-o BatchMode=yes -o ExitOnForwardFailure=yes -o StrictHostKeyChecking=accept-new`.
The address of way B in test 3: `http://127.0.0.1:19190?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A19877%2Fproxy`.
The browser of test 5 logged: `http://localhost:29877/rerun.sdk_comms.v1alpha1.MessageProxyService/ReadMessages net::ERR_CONNECTION_REFUSED`.
The Viewer of test 5 logged: `Data source failed: js api error: TypeError: Failed to fetch`. It showed the welcome screen.
After each test `ss -ltn` showed no listener on the ports of the tunnel.

Which SSH hop the cluster allows (measured from GPU node 1, with a Kerberos ticket and no password):

| From GPU node 1 to | Result |
|---|---|
| The jump host | Login. |
| A second login node | Login. |
| Server node 1 while job 26016728 ran there | Login. |
| Server node 1 after the job | `Access denied: user ... has no active jobs on this node.` |
| A node with no job of ours | The same "Access denied" line. |

What the tunnel test does not cover:

| Not covered | Why it can differ on the laptop |
|---|---|
| The login from the laptop | The cluster nodes used a Kerberos ticket. From a laptop, each hop asks for a login. |
| The network outside the cluster | The tunnel ran inside the cluster network. |
| A browser with a display and the GPU of the laptop | The check ran headless, on SwiftShader, llvmpipe or a V100. |
| The mouse and the keys | The check set the time by program. No test moved the 3D view or clicked an object. |
| Safari | The cluster has Chrome and Firefox only. |

### 9.5 Left for your laptop

Do these steps one time. Each row has the result that we expect. We tested no row on a laptop.

| No. | Step | Expected result |
|---:|---|---|
| 1 | On the cluster, start a server on the node of your job (9.1 step 1, or 9.2 step 1). | Way A prints `[serve] http://127.0.0.1:9100`. Way B prints the address of 9.2 step 3. |
| 2 | On the laptop, run the tunnel command of the same section. | SSH asks you to log in, one time for each hop. Then it prints nothing and stays open. |
| 3 | On the laptop, open the address of step 3 of that section. | Way A: the file list at the left, at once. Way B: a loading screen. |
| 4 | Wait for the Viewer. | The Wasm file has 74 MB (way A) or 48 MB (way B). On the cluster the data was complete after 3 s to 23 s. |
| 5 | Look at the top bar of the Viewer. | No orange text "Software rasterizer", if the browser uses the GPU of the laptop. |
| 6 | Drag the time cursor of the time bar until the field at its right shows `#88`. | The picture of figure 07 (way A) or figure 08 (way B): "ghost #12" in the view "Map". |
| 7 | Drag the 3D view with the mouse. Click one object. | The view turns. The Viewer selects the object. No test on the cluster covers this step. |
| 8 | Stop the tunnel and the server with Ctrl+C. | On the node, `ss -ltn` shows no listener on 9100, 9190 and 9877. |

If a step fails:

| What you see | Cause | Fix |
|---|---|---|
| `Access denied: user ... has no active jobs on this node.` | No job of yours runs on `NODE`. | Start a job there. Or run `tools/submit.sh perception/object_map/serve_job.sh` and use its node. |
| `bind [127.0.0.1]:9100: Address already in use`, then `Could not request local forwarding.` (measured) | A program on the laptop uses the port. | Use another laptop port: `-L 19100:localhost:9100`. Open `http://127.0.0.1:19100/`. |
| Way B shows "The data layer for physical AI" and no recording. | The tunnel does not forward the data port, or `url` names another port. | Forward the two ports. Put the laptop port of the data in `url` (9.2). |
| The browser cannot connect to `127.0.0.1`. | The tunnel or the server does not run. | Do steps 1 and 2 again. |
| Way A shows the Viewer in the upper three quarters of the page. | An old copy of the page from before the fix of 9.3. | Reload the page without the cache. |

With no interactive job, the server job of 9.4 gives you a node for 8 minutes. Its log holds the node name.
Put that name into `NODE` of the tunnel command of 9.1 or 9.2.

### 9.6 Notes

| Note | Source |
|---|---|
| The web Viewer is slower than the native one, and it has a memory limit. Our files have 5 MB. | [`how-does-rerun-work.md:31-33`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/getting-started/how-does-rerun-work.md) |
| The gRPC server of way B accepts pages from `localhost`, `127.0.0.1` and `rerun.io` only. A tunnel gives such a page. | [`remote-viewing.md:102-105`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/sinks-and-modes/remote-viewing.md) |
| The `rerun` program collects anonymous usage data. `rerun analytics disable` stops it. | [`re_analytics/README.md:10`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/crates/utils/re_analytics/README.md), [`cli.md:292-304`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/reference/cli.md) |
| The check starts `rerun` with `CI=1`. That variable switches the usage data off for the one process. | [`re_analytics/src/lib.rs:348`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/crates/utils/re_analytics/src/lib.rs) |
| Since 0.44 the npm web Viewer sends usage data too, if the page does not set `analytics: "off"`. | [`changeset-0-44.md:186-203`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/changelog/changeset-0-44.md) |
| A third way: copy a file to the laptop and run `rerun FILE.rrd` with rerun-sdk 0.44.0 there. Not run by us. | [`operating-modes.md:85-87`](https://github.com/rerun-io/rerun/blob/f346ba2728b9f55afdfd5afdb2b976fecb98dcdd/docs/content/logging-and-ingestion/sinks-and-modes/operating-modes.md) |

---

## 10. Verification

| Check | Command | Result on 2026-11-28 |
|---|---|---|
| Tests | `$PY -m pytest -q perception/object_map` | 51 passed in 8 s to 12 s on GPU node 1. 37 tests are of the lab, 14 of the check. |
| Tests on other nodes | The same command, before the check was there | 37 passed: in 9 s on GPU node 2, in 5 s on a CPU node. |
| Full job | `tools/submit.sh slurms/object_map_rerun.sh` | Job 26014509: COMPLETED, exit 0, 1 min 37 s. |
| Earlier job | The same script with an earlier layout | Job 26014413: COMPLETED, exit 0. The same evaluation numbers. |
| Files | `rerun rrd verify` in the job | "6 files verified without error." |
| Same numbers on two node types | Run seeds 0 to 4 on GPU node 1. Compare with the log of the job. | Equal for seeds 0 to 4: each run line and each query line. |
| Logger against query | Test `test_the_numbers_of_the_query_equal_the_numbers_of_the_run` | Counts equal. Position error equal to 0.001 mm. |
| Layout | [`screenshot.py`](screenshot.py) with the headless Viewer | 11 views, each with 0 reports of a problem. |
| Web server | `curl`, sections 9.1 and 9.2 | Page, Wasm and `.rrd` files served. Viewer package 0.44.0. |
| Web Viewer in a browser engine | [`check_web_viewer.py`](check_web_viewer.py), section 9.3 | 12 runs on GPU node 1, 2 runs on GPU node 2: each passed 7 of 7 checks. |
| Browser engines of these runs | The same | Chrome 155: SwiftShader, V100 through EGL, V100 through Vulkan (WebGPU). Firefox 159: V100, llvmpipe. |
| Picture against the native Viewer | Check 7, and the window of way B | View "Map": correlation 0.925 (way A) and 1.000 (way B). Window of way B: 0.997. |
| Tunnel | [`serve_job.sh`](serve_job.sh) on a second node, section 9.4 | Jobs 26016728 and 26017042. Direct and through a login node: way A and way B passed 7 of 7. |
| Way B with one port | Section 9.4, test 5 | The page loads. The Viewer shows no recording. The check passed 2 of 7. |
| Listeners at the end | `ss -ltn` on GPU node 1; the last log line of each server job | No listener on 9100, 9190, 9877 and the tunnel ports. |

The 37 tests of the lab cover five areas. Filter, gate and association: 8 tests. Track management: 8 tests. Scene and detector: 9 tests.
Evaluation: 1 test. Recording, query, comparison and the regression numbers of seed 0: 11 tests.
The 14 tests of the check cover its pure functions: addresses and ports, protobuf messages, picture checks, the verdict.
They start no browser. The browser runs of section 9.3 are not part of `pytest`.

What did not run, or did not work:

| Item | State |
|---|---|
| A browser with a display, on a laptop | Not run. We had no laptop for these tests. Section 9.5 gives the steps and the expected results. |
| SSH from outside the cluster network | Not run. The tunnel tests ran inside the cluster network, with a Kerberos ticket. |
| Mouse and key input in the web Viewer | Not run. The check sets the time by program. |
| Firefox with no display | Did not work: no WebGL context. With `xvfb-run -a` it works (section 9.3). |
| The error "webgl2 not available" of an earlier session | It did not occur again. The same Chrome drew the Viewer on GPU node 2 and on GPU node 1. |
| The page layout of way A | Fault found and fixed: the Viewer fills the page now (canvas 1620 x 1080). Section 9.3 has the cause and the change. |
| `screenshot.py` on a CPU node | Not run. It ran on GPU node 2 with a V100 GPU. The API is experimental. |
| Live streaming to a Viewer (`rr.serve_grpc`, `rr.connect_grpc`) | Not run. The lab writes files. |
| The catalog server (`rerun server`) and the lazy store | Not run. |
| A real detector on real images | Not part of the lab. The detector is a noise model on simulator data. |

---

## 11. Sources

| Source | Use |
|---|---|
| `third_party/_digests/rerun.md` | All Rerun facts, with the lines of the checkout. |
| `third_party/_digests/pora/approximate-filters.md` | Kalman filter, Algorithm 1. |
| `third_party/_digests/pora/sensor-fusion.md` | Gate, Global Nearest Neighbor, track management, tracking metrics. |
| [`fundamentals/tsdf_mapping/README.md`](../../fundamentals/tsdf_mapping/README.md) | The surface map: TSDF and mesh. |
| [`fundamentals/gpu_physics/so101.py`](../../fundamentals/gpu_physics/so101.py) | Depth and object ids by ray casting. |
| SciPy `linear_sum_assignment`, `chi2.ppf` | The assignment solver and the gate value. |
