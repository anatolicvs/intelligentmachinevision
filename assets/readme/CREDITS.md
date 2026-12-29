# Credits for the README image

Image: [`so100_apple.jpg`](so100_apple.jpg). A robot arm holds an apple in its gripper.
The image is a rendered picture of the last moment of a physics simulation.
In that simulation the arm picks the apple off a wood block and holds it. We pose no part by hand.

## Who made what

| Part | Author | License | Source |
|---|---|---|---|
| Robot arm design: Standard Open Arm 100 (SO-ARM100, SO-100) | The Robot Studio | Apache-2.0 | <https://github.com/TheRobotStudio/SO-ARM100> |
| Robot model for MuJoCo: `trs_so_arm100` (MJCF and meshes) | The MuJoCo Menagerie authors. They derived it from the URDF of The Robot Studio. | Apache-2.0 | <https://github.com/google-deepmind/mujoco_menagerie/tree/main/trs_so_arm100>. Local copy: `third_party/mujoco_menagerie/trs_so_arm100/`, commit `79a68d4`, with `LICENSE`. |
| Idea: this arm as a 3D example | Rerun, example "URDF" (`animated_urdf`). The example loads `so100.urdf` of The Robot Studio. | Rerun: MIT or Apache-2.0. The URDF: Apache-2.0. | [Recording in the Rerun viewer](https://rerun.io/viewer?url=https%3A%2F%2Fapp.rerun.io%2Fversion%2F0.37.1%2Fexamples%2Fanimated_urdf.rrd). Code: `third_party/rerun/examples/python/animated_urdf/`. |
| Colors of the arm | The same `so100.urdf`: material `3d_printed` (rgba 1.0 0.82 0.12), material `sts3215` (rgba 0.1 0.1 0.1). | Apache-2.0 | `third_party/rerun/examples/rust/animated_urdf/data/so100.urdf` (a git LFS file) |
| Physics | MuJoCo 4.0.1 | Apache-2.0 | <https://github.com/google-deepmind/mujoco> |
| Renderer | Blender 5.0.1 as the Python module `bpy`, engine Cycles (path tracing, CPU) | GNU GPL | <https://www.blender.org> |
| Apple, wood block, work mat, desk, walls, lights, camera, pick motion | This repository | Same as this repository | Made for this picture |

## What we changed

- We do not change the files of the robot model. The script loads `so_arm100.xml` as it is.
- At load time the script sets the sliding friction of all collision parts to one value: 0.6. The model has 1.0.
- The script adds a table plane, a block of 70 x 70 x 60 mm, and one free apple. Nothing attaches the apple to the gripper.
- The Menagerie model is white and black. The picture uses the yellow and the dark gray of `so100.urdf`.
  The yellow has 85 % of the URDF brightness: a lit surface with the full value clips to white.
- All materials are procedural. No image file and no third-party 3D asset is in the picture.

## How the picture is made

1. The arm starts in the `home` pose of the model. The apple lies on the block.
2. Inverse kinematics gives joint angles for a level gripper: the fingers and the closing direction are parallel to the table.
3. Position actuators of the model move the arm. The script adds the gravity torque to each target, so the arm does not sag.
4. The open gripper moves 90 mm in a straight line to the apple. The fixed finger passes the apple with 8 mm of clearance.
5. The jaw closes with a constant torque of 1 N m. The arm lifts the apple 140 mm in 2.4 s.
6. The arm holds the apple for 3 s. The script measures the slip and the contact forces in this time.
7. Blender draws the last simulation frame with 384 light paths for each pixel.

## The measured grasp

Source: [`so100_apple_grasp.json`](so100_apple_grasp.json), Slurm job 26014805 on 2026-11-28.

| Quantity | Value |
|---|---|
| Apple: widest ring, mass, weight | 52.1 mm, 51.2 g, 0.50 N |
| Sliding friction of jaws, apple and block | 0.6 (assumed value) |
| Error of the inverse kinematics | 0.0 mm, 0.0 degrees |
| The apple moves before the jaw closes | 0.0 mm: the gripper does not hit it |
| Force of each jaw on the apple in the hold | 15.8 N and 15.9 N |
| Lift of the apple | 137.7 mm |
| Slip of the apple in the gripper in 3 s | 0.011 mm |

## Limits that the simulation found

Source: [`so100_apple_sweep.json`](so100_apple_sweep.json).

| Change | Result |
|---|---|
| Friction 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0 with the 52 mm apple | The grasp holds in all 7 runs. Slip 0.003 mm to 0.012 mm. |
| Apple of 45.8 mm, 50.0 mm, 54.1 mm (friction 0.6) | The grasp holds. |
| Apple of 56.2 mm, 58.3 mm, 62.5 mm (friction 0.6) | The grasp fails. The apple leaves the gripper during the lift. |

This sets the size of the apple in the picture.
The likely cause is the jaw geometry: the two jaws meet at an angle. A wide ball opens the angle and slides out.

The motion is a script with fixed waypoints. Contact in MuJoCo is a soft model.
The apple shape and its skin are our own approximations.

## The book cover

[`interactive_math/assets/cover.jpg`](../../interactive_math/assets/cover.jpg) shows this picture on a book.
The same scene fills the format of the cover: the arm stands in the center, and the light is a little brighter.
The scripts are in [`interactive_math/assets/cover/`](../../interactive_math/assets/cover/).
The letters are Barlow and Barlow Condensed by The Barlow Project Authors, with the SIL Open Font License 1.1.
