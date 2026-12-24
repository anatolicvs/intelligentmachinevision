# From one video to a scene that holds still: the tricks of OpenReal2Sim

## 1. Overview

[OpenReal2Sim](https://github.com/PointsCoder/OpenReal2Sim) (MIT) turns a photo or a short video into a physics scene and robot demonstrations.
Its large networks do the visible work: masks, depth, meshes, hand poses.
Between the networks sit small geometric rules. They decide if the scene stands still or falls apart.

This lesson teaches those rules. Each one has a short function of our own and a test against a known answer.
The two rules that help this testbed most are now the plugin `assets.rest`. It repairs object poses for every later stage and every robot.

<p align="center">
  <img src="assets/tricks_chain.png" alt="Top row: video, masks (fill score, GPU), table slab (closed body), meshes (one per object, GPU), camera scale (depth and focal length). Bottom row from right to left: which way round (render and compare) and rest (flat, in contact), both inside the new plugin assets.rest; settle test (5 s of physics); trajectory (camera removed); hand goals (new start and end)." width="920">
</p>

*Read the top row from left to right, then the bottom row from right to left. The dashed frame marks the new plugin.*

| Question | Answer from the runs of this folder |
|---|---|
| Does a repaired scene stand still? | Yes. With disturbed object poses, 0 of 100 scenes pass the 5 s settle test. After `assets.rest`, 100 of 100 pass (Wilson 95 % from 0.963) |
| Can photos tell which way round an object is? | Mostly. 30 of 120 starts were right. The search gets 108 of 120 right, Wilson 95 % 0.833 to 0.942. The rules as published get 84 of 120 |
| Is a point-cloud fit enough for that? | No. ICP on the depth points leaves the count at 30 of 120 |
| Does the plugin harm a good scene? | No. A public kitchen scan and a carved synthetic table both stay stable. Objects settle by 0.5 mm, the clearance |

All numbers come from [`results/openreal2sim_tricks.json`](../results/openreal2sim_tricks.json), except the last row. Section 6 gives its commands.
The test objects are synthetic, so the truth is exact. The upstream networks did not run here.

### 1.1 Words used here

| Word | Meaning in everyday words |
|---|---|
| pose | Where something is and which way it points |
| mask | The set of pixels that belong to one object |
| depth | The distance from the camera, for each pixel |
| twin | A wrong pose that looks almost right, such as a remote control turned end to end |
| IoU | Overlap of two shapes divided by their union. 1 means equal, 0 means apart |
| ICP | A fit that moves one point cloud onto another, step by step, always to the nearest points |
| hull | The tightest closed shape around an object without dents |
| settle test | 5 s of physics with no robot. Nothing may move |
| trajectory | One pose for each frame of the video |

## 2. Core Architecture

### 2.1 All tricks on one page

Upstream paths are below [`openreal2sim/steps/`](https://github.com/PointsCoder/OpenReal2Sim/tree/main/openreal2sim/steps). The line numbers belong to the version of the submodule. "Here" names our code.

| # | Trick | Problem it solves | Upstream | Here |
|---|---|---|---|---|
| 1 | Fill score for masks | The segmenter offers three masks for each box | `reconstruction/steps/segmentation_auto.py:98` | `plugins/segment_florence_sam2.py` |
| 2 | Closed table slab | A table seen from above has no thickness | `reconstruction/utils/table_slab.py:439` | support prism of `assets.hull` |
| 3 | Camera scale factors | The mesh network assumes another camera | `reconstruction/steps/scenario_construction.py:231` | `motion.place_from_layout` |
| 4 | Twin search | A fit by shape cannot see a half turn | `reconstruction/steps/pose_candidate_search.py:152` | `placement.choose_twin` |
| 5 | Capped refinement | A free fit can walk away from a good pose | same file, `:374` | `placement.refine` |
| 6 | Still frames | One photo can mislead | same file, `:183` | `placement.still_frames` |
| 7 | Rest on the plane | Tilted or floating objects fall | same file, `:549` | `placement.rest_on_plane` |
| 8 | Collision push | Object and table overlap | `reconstruction/steps/scenario_collision_optimization.py:97`, `:137` | clearance of `assets.rest` |
| 9 | Three trajectories | A pose tracker drifts | `reconstruction/steps/scenario_fdpose_optimization.py:252` | `motion.hybrid_trajectory` |
| 10 | Camera compensation | A moving camera looks like a moving object | `motion/steps/demo_motion_process.py:14` | `motion.compensate_camera` |
| 11 | Still objects as a noise meter | You do not know how far to trust the tracker | same file, `:244` | `motion.choose_trajectory` |
| 12 | Keyframes | Too many goals make the robot stutter | same file, `:133` | `motion.keyframes` |
| 13 | Contact pixel | Fingertips land beside the object | `motion/steps/grasp_point_extraction.py:219` | `motion.contact_pixel` |
| 14 | Object goals to hand goals | A human hand is not a gripper | `simulation/isaaclab/sim_heuristic_manip.py:181` | `motion.hand_goals` |
| 15 | Lift check | A closed gripper is not a grasp | same file, `:342` | `motion.lift_check` |
| 16 | Retargeting | One video gives one demonstration | `simulation/isaaclab/envs/randomizer.py:301` | `motion.retarget` |
| 17 | Base ring | The robot blocks the camera | `simulation/mujoco/utils/robot_placement.py:5` | `motion.base_ring` |
| 18 | Real photo behind the robot | Simulated pictures look simulated | `simulation/isaaclab/sim_base.py:1522` | `motion.compose` |

`placement` is [`core/placement.py`](../core/placement.py). `motion` is [`motion.py`](motion.py).

### 2.2 Masks and table (tricks 1 and 2)

A segmenter returns three masks for one box: a part, the object, and the object with its surroundings.
The fill score picks one. It rewards a full box and punishes spill outside the box:

```text
score = (mask pixels inside the box) / (box area) - 0.5 * (mask pixels outside the box) / (mask area)
```

The table needs a different idea. A camera sees only its top, and a simulator needs a closed body.
Upstream builds one in five steps:

1. Fit a plane to the table pixels and drop the outliers.
2. Send a ray through each corner of the mask outline and intersect it with the plane.
3. Push out only the edges that the picture border cuts off. The other edges are real table edges.
4. Cut the outline into small triangles of similar size. Large ones bend the photo texture.
5. Extrude the outline 3 cm down.

### 2.3 Two cameras, one object (trick 3)

A mesh network reports the object for the camera that it assumed. Your camera has another focal length and another depth.
The picture is the same in both. So the size must change until the object fills the same pixels:

```text
size factor = (our depth / their depth) * (their focal length / our focal length)
```

The centre stays on the ray of its own pixel. Upstream takes one factor for the whole scene, the median over the objects.
One bad depth value then moves all objects together, and their relative sizes survive.

### 2.4 Which way round (tricks 4 to 6)

Turn a remote control end to end. Its outline stays the same, and only the red button moves.
A fit on 3D points sees the same box twice. The photo knows better.

<p align="center">
  <img src="assets/twins.png" alt="Three rows: a remote control, a mug and a stapler. Left the photo, in the middle the start pose half a turn wrong, on the right the repaired pose with the button, the handle and the label where the photo shows them. The cost falls from 0.96 to 0.38, from 0.63 to 0.24 and from 0.62 to 0.17." width="760">
</p>

*Compare each middle picture with the photo on its left. The outline nearly fits, but the details sit on the wrong end. The right column shows the repaired pose.*

The search has three steps:

1. List the twins: the start, a half turn, two flips, and quarter turns if the footprint is nearly square.
2. Render each twin without light and give it a cost.
3. Refine the best ones with small moves. Keep a move only if the cost falls.

```text
cost = (1 - IoU of the outlines) + (1 - colour correlation) / 2 + median depth error / (diagonal / 4)
```

Each term lies between 0 and 1. A cap of 45 degrees keeps the refinement near its start. A larger turn would be a new guess.
A video with a fixed camera adds free evidence. Upstream scores up to five frames in which the object still rests.

We changed two rules and kept the originals as options:

| Rule | Upstream | Here | Right way round |
|---|---|---|---|
| Order | Choose a twin, then refine it | Refine the three best a little, then choose | 91 of 120 against 108 of 120 |
| Colour | Remove the mean of each colour channel | Keep the hue: one mean for all channels | 107 of 120 against 108 of 120: no clear difference |
| Turning point | Mean of the vertices | Centre of the bounding box | Measured only together: all upstream rules get 84 of 120 |

The order matters because a small start error can cost more than a wrong twin.
The hue rule matters for a face of one plain colour. Without it, red and blue get the same cost (`test_per_channel_colour_is_blind_to_the_hue_of_a_plain_face`).

More results of the same 120 starts:

| Method | Right way round | Wilson 95 % | Median shift error | Median time on one core |
|---|---|---|---|---|
| Start pose | 30 of 120 | 0.181 to 0.334 | 14.4 mm | |
| ICP on depth points | 30 of 120 | 0.181 to 0.334 | 13.6 mm | 0.06 s |
| Outline only, 5 photos | 70 of 120 | 0.494 to 0.668 | 4.8 mm | 4.7 s |
| Full cost, 1 photo | 103 of 120 | 0.785 to 0.910 | 9.5 mm | 0.9 s |
| Full cost, 5 photos | 108 of 120 | 0.833 to 0.942 | 8.1 mm | 4.6 s |
| Upstream rules, 5 photos | 84 of 120 | 0.613 to 0.775 | 8.7 mm | 2.4 s |

The depth of this test is 2 % too long, as from an imperfect depth network. The depth term follows that error.
So the outline alone finds the better position, and the full cost finds the better direction. If your depth has a scale error, correct it first.

The stapler is the hardest object: 30 of 40. It is long, and both ends look alike.

### 2.5 Rest (tricks 7 and 8)

Put a mug on a table with a tilt of ten degrees. In a photo you hardly see it. In a simulator the mug falls over.
`rest_on_plane` repairs this in a fixed order:

1. Measure the gap between the lowest point and the table.
2. Decide if the object belongs on this table. A book on a box does not.
3. Turn the face that looks down until it is flat.
4. Move the object to contact, plus a small clearance.

The decision comes first because the turn in step 3 changes the lowest point.
An object below the table is always lifted. Nothing rests inside a table.

| Repair | Stable scenes | Stable objects |
|---|---|---|
| None | 0 of 100 | 12 of 400 |
| Lift out of the table, no turn | 0 of 100 | 54 of 400 |
| Turn and drop, upstream gap rule | 86 of 100 | 386 of 400 |
| Turn and drop, neighbour rule | 100 of 100 | 400 of 400 |

Each scene has four objects with a tilt up to 15 degrees and a height error up to 20 mm.

The upstream gap rule leaves an object alone if it floats by more than a fifth of its height. For a flat object that is only a few millimetres.
The plugin knows the neighbours. If nothing lies under the object, it drops up to 5 cm. If something does, the upstream rule holds.

The face also needs care. Upstream takes a face of the bounding box. A wedge does not stand on a face of its box.
We take a face of the hull that can carry the centre of mass (`test_the_box_rule_fails_on_a_wedge_and_the_hull_rule_does_not`).
On the four objects of the table above, both choices give the same counts.

### 2.6 Motion from the video (tricks 9 to 13)

A pose tracker reports turns well, and its distance can drift. Mask and depth give a position without drift, and no turn.
Upstream computes three trajectories and picks one:

| Name | Turn from | Position from |
|---|---|---|
| tracked | tracker | tracker |
| simple | none | mask and depth |
| hybrid | tracker | mask and depth |

Median position error over 40 simulated tracks for each row:

| Tracker drift for each frame | Turn of the object | tracked | simple | hybrid |
|---|---|---|---|---|
| 6 mm | 0 degrees | 14.4 mm | 1.6 mm | 1.7 mm |
| 6 mm | 120 degrees | 14.4 mm | 16.7 mm | 20.6 mm |
| 20 mm | 0 degrees | 48.0 mm | 1.6 mm | 1.7 mm |
| 20 mm | 120 degrees | 48.0 mm | 16.7 mm | 20.6 mm |

The hybrid is no free win. The camera sees only the front of an object. So the centre of the mask misses the centre of the object.
When the object turns, that offset turns too. With small drift the tracker is better, with large drift the hybrid is.

How do you measure drift without the truth? Upstream has a neat answer: watch the objects that nobody touched.
They stand still, so every motion that the tracker reports for them is error. Above 5 cm it takes the hybrid, above 20 degrees the simple trajectory.

A moving camera needs one more step. The tracker measures against the camera, so a still cup seems to walk.
`compensate_camera` multiplies the camera motion back in. In the test, an apparent motion above 5 cm falls below 1e-9 m.

The contact pixel says where to grasp. Take the mean of the fingertips that lie on the object.
If none does, take the nearest pixel inside the mask, two pixels away from the edge. Depth on an edge often belongs to the background.

### 2.7 From one video to many demonstrations (tricks 14 to 18)

The object's path is the goal, not the path of the human hand. Once the gripper holds the object, both move as one rigid body:

```text
hand goal = object goal * inverse(object now) * (hand now)
```

Upstream computes this again at each step, so a small slip in the gripper does not add up.

Retargeting gives the same motion a new start and a new end. Upstream scales each axis by its own progress.
That works on a straight path. It fails when an axis goes out and comes back, because the scale divides by a small number:

| Sideways net motion of the demonstration | Sideways goal | Largest value, per axis | Largest value, by path length |
|---|---|---|---|
| 100 mm | 200 mm | 200 mm | 200 mm |
| 30 mm | 130 mm | 202 mm | 130 mm |
| 10 mm | 110 mm | 387 mm | 110 mm |
| 1 mm | 101 mm | 3080 mm | 101 mm |

`motion.retarget` shifts each pose by a mix of the start and end correction. The mix follows the share of the path that is done.
On a straight path both rules agree to 1e-6 m (`test_upstream_retarget_equals_ours_on_a_straight_path_and_blows_up_on_a_return`).

Three short rules complete the set:

- `lift_check` closes the gripper, lifts 12 cm and asks four questions. Did both rise, together, without a slip, without a turn?
- `base_ring` puts the robot 0.30 to 0.65 m from the object. It stays on the camera side and outside the line of sight.
- `compose` keeps the real photo and pastes only the robot and the moved objects over it.

One upstream choice we do not copy. It sets the friction between finger and object to 200, which glues the object to the hand.
The audit of this testbed rejects any value above 2 ([`core/audit.py`](../core/audit.py)).

## 3. Prerequisites

| Item | Value |
|---|---|
| Computer | Linux, CPU only. The full measurement uses up to 48 cores |
| Environment | `core` of this testbed: `bash real2sim2real/envs/core.sh` |
| Data folder | `IMV_DATA`, set by `tools/env.sh` |
| Upstream code (for the comparison tests) | `git submodule update --init third_party/OpenReal2Sim`. Without it, those tests skip |

## 4. Quickstart

Run all commands from the repository root.

1. Install the environment.

   ```bash
   bash real2sim2real/envs/core.sh
   ```

2. Run the tests of this lesson.

   ```bash
   source tools/env.sh
   MUJOCO_GL=egl $IMV_DATA/real2sim2real/envs/core/bin/python -m pytest -q real2sim2real/tests/test_openreal2sim.py
   ```

3. Repeat the measurements. They take about two minutes on 48 cores.

   ```bash
   source tools/env.sh
   MUJOCO_GL=egl $IMV_DATA/real2sim2real/envs/core/bin/python -m real2sim2real.openreal2sim.experiments
   ```

4. Draw the figures.

   ```bash
   source tools/env.sh
   MUJOCO_GL=egl $IMV_DATA/real2sim2real/envs/core/bin/python -m real2sim2real.openreal2sim.figures
   ```

## 5. API/Interface

### 5.1 The plugin in your chain

Run `assets.rest` after any other assets plugin and before the physics stage. The later stages need no change.

```python
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle

scene = SceneBundle("my_scene")  # a scene that already has assets.hull
dispatch.run(scene, "assets.rest", {"base": "assets.hull"})
for plugin in ("physics.table", "curate.geometric", "export.mujoco_urdf"):
    dispatch.run(scene, plugin)
```

| Your meshes come from | Setting | Reason |
|---|---|---|
| Carving (`assets.hull`, `assets.hull_visible`) | Not needed | These plugins build a flat bottom at the table height. The plugin changes nothing but the clearance |
| A mesh network or a CAD library with a guessed pose | `twins: true` | The direction is a guess, and the photos can check it |
| A pose estimator with a small error | default | Only tilt and gap need a repair |

To bring your own meshes, write a plugin that saves `instances.json` in the layout of [`plugins/oracle.py`](../plugins/oracle.py). Then name it as `base`.

| Parameter | Default | Meaning |
|---|---|---|
| `base` | `assets.hull` | The assets plugin to repair |
| `twins` | `false` | Search which way round. Needs photos, metric depth and masks |
| `n_views` | 5 | Photos for the search, spread over the camera path |
| `supports` | none | Ids of the tables. Without it: objects of kind `support`, else objects wider than `support_min_width_m` |
| `clearance_m` | 0.0005 | Gap between object and table |
| `max_turn_deg` | 45 | Largest turn to make the face flat |
| `max_gap_fraction` | 0.2 | Largest gap, as a share of the height, when another object lies below |
| `free_drop_m` | 0.05 | Largest gap when nothing lies below. 0 is the upstream rule |
| `support_face` | `hull` | `hull` or `box` (upstream) |

The plugin writes `rest_report.json` with the gap, the turn and the action for each object. Read it when an object is `left`.

### 5.2 Limits

- Surfaces are flat and level: the top of a support or the floor. A bowl or a sloped shelf is not a surface here.
- An object on another object keeps its pose. The plugin does not level stacks.
- The colour term needs a mesh with colours. A grey mesh leaves outline and depth.
- The search skips an object that fills fewer than 50 mask pixels in every photo.
- `motion.py` is teaching code with tests. No robot stage of this testbed reads it yet.

## 6. Verification

| Check | Command or test | Expected |
|---|---|---|
| Tests of this lesson | Quickstart step 2 | `28 passed` |
| Cost and resting equal the upstream functions | `test_scores_and_resting_agree_with_upstream` | Difference below 1e-9 and 1e-6 m |
| Disturbed scene becomes stable | `test_plugin_makes_a_disturbed_scene_stable` | Unstable before, stable after |
| A stack stays, a free object drops | `test_plugin_drops_a_free_object_and_keeps_a_stack` | `left` and `rested` |
| A good scene stays good | Section 5.1 on a scene that already passes the settle test, then read `sim_report.json` | `all_stable` is true. Shifts stay near 0.5 mm |

Three tests run upstream functions of the submodule version. If you use that version of OpenReal2Sim, know these points:

| Upstream code | What the test shows | Test |
|---|---|---|
| `demo_motion_process.py:316` | Object ids from JSON are text, and the code skips all ids that are not integers. A cup that ends on a plate gets the task `simple_pick_place` | `test_upstream_task_type_never_finds_the_target` |
| `demo_motion_process.py:244` | The total turn is in radians, and the limit is 180. A turn of 270 degrees does not trigger the rule | `test_upstream_turn_limit_compares_radians_with_180` |
| `scenario_construction.py:560` | A plane normal that points exactly down is taken as aligned, so the scene stays upside down | `test_upstream_gravity_alignment_misses_the_opposite_direction` |
