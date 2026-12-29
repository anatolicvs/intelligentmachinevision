# Your own photos

Paths such as `results/...` start in the folder `real2sim2real/`. [Back to the start](../README.md)

You need a computer with an NVIDIA GPU. In the folder `real2sim2real`:

```bash
./start photos ~/my_photos "wooden table" "red mug" "green box"
```

The first words name the table. The next words name the thing that the robot takes. Name the other things after it.
A video works too: `./start photos ~/my_table.mp4 "wooden table" "red mug"`.

The result lies next to your photos, in `my_photos_result`. Open `result.png` first.

## Take good photos

| Do this | Why |
|---|---|
| Take 17 photos or more, from all sides of the table | With 9 photos of a real kitchen counter, only one of three tries gave a stable scene (table below) |
| Show the floor in some photos | The floor tells which way is down and how high the table stands |
| Hold the phone the same way for all photos: always upright, or always sideways | All photos need the same size |
| Leave a hand's width between the things | The fingers of the robot need room |
| Choose a table and a cloth with a pattern | The program finds the camera by details that it sees in several photos |

If no photo shows the floor, measure the height of the table and add `--no-floor --table-height 0.75`.

## What the command chooses for you

| Input | How it finds the camera places |
|---|---|
| Up to 24 photos | `poses.vggt`, a network, looks at them twice. If the two answers differ, `poses.colmap` tries too. COLMAP wins if it places every photo |
| More photos, or a video | `poses.colmap` |

VGGT helps where few corners repeat, as on a real kitchen counter. COLMAP is more exact when it places every photo.
The program warns you at the end if neither one is sure. It also warns you if COLMAP loses more than a tenth of the pictures. Then compare the scene in `result.png` with your table.

The weights of VGGT allow no commercial use (CC BY-NC 4.0).
Phones often store an upright photo turned. The program turns such photos itself, in copies. Your files stay as they are.

The first call installs the packages and downloads the networks into `$IMV_DATA`, which is `~/imv_data` unless you set it.
`python -m real2sim2real.openarm.run --help` lists more settings. Run it in `./start shell`, from the root of the repository.

## How many photos does a scene need?

`experiments/photos_to_pick.py` sends small photo sets through all stages, with three sets for each row.
The rendered table has exact truth, and the kitchen counter has real photos (Mip-NeRF 360).
"Cameras" counts the sets in which every photo got a camera. For the rendered table, the path must also be within 5 cm of the truth.
"Settles" counts the scenes that pass the 5 s test. "Picks" gives the successes of 10 tries in each set.

<!-- table:photo_sets -->
| Photo set | Photos | COLMAP: cameras | settles | picks | VGGT: cameras | settles | picks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Real counter, all around | 5 | 0 of 3 | 0 of 3 | none | 3 of 3 | 0 of 3 | none |
| Real counter, all around | 9 | 0 of 3 | 0 of 3 | none | 3 of 3 | 1 of 3 | 10, 0, 0 |
| Real counter, all around | 17 | 0 of 3 | 0 of 3 | none | 3 of 3 | 3 of 3 | 6, 6, 10 |
| Rendered table, one side | 5 | 3 of 3 | 3 of 3 | 10, 2, 2 | 2 of 3 | 3 of 3 | 0, 2, 3 |
| Rendered table, one side | 9 | 3 of 3 | 3 of 3 | 10, 2, 6 | 2 of 3 | 3 of 3 | 0, 3, 9 |
| Rendered table, one side | 17 | 3 of 3 | 3 of 3 | 10, 5, 7 | 2 of 3 | 3 of 3 | 9, 5, 6 |
| Rendered table, walk of 220° | 5 | 0 of 3 | 0 of 3 | none | 0 of 3 | 0 of 3 | none |
| Rendered table, walk of 220° | 9 | 0 of 3 | 3 of 3 | 10, 0, 4 | 0 of 3 | 0 of 3 | none |
| Rendered table, walk of 220° | 17 | 3 of 3 | 3 of 3 | 10, 8, 8 | 0 of 3 | 0 of 3 | none |
<!-- end:photo_sets -->

Numbers from [`results/photos_to_pick.json`](../results/photos_to_pick.json). The rows with a rendered table use one measured length (`ruler`).
These runs used depth maps that lie half a pixel beside the photos. I did not measure the effect on this table.
The program corrects this now. [The pipeline, stage by stage](pipeline.md) shows the effect on another scene.

1. On the real counter VGGT places every photo, and COLMAP at most 5 of 17. All three VGGT scenes with 17 photos settle and allow picks.
2. Right cameras are not enough. With 5 photos too little of the counter is visible, so its shape stays incomplete.
3. On the rendered table COLMAP is the better choice. One of the three VGGT paths is 0.3 to 0.45 m wrong at every size. The second look did not stop it.
   Its `agreement` was 0.58 to 0.63. Look at the splat before you trust a scene with a value under 0.7.
4. A pick proves only that the robot can act in the scene, not that the scene is right. With 17 photos the wrong VGGT path still gave 9 of 10 picks.

The rendered table also shows the accuracy. In the 15 one-sided sets with a right path, the median errors are:

<!-- table:photo_errors -->
| Quantity, 15 photo sets | Median error | Largest error |
| --- | --- | --- |
| Up direction | 3.9° | 5.6° |
| Distance between two objects | 1.1 cm | 2.5 cm |
| Size of the tin | 1.3 cm | 8.6 cm |
| Table height over the floor | 7.5 cm | 15.0 cm |
| Size of the camera path, with one measured length | 2.2 % | 10.5 % |
| Size of the camera path, from the network alone | 8.6 % | 21.6 % |
<!-- end:photo_errors -->

The objects stand well relative to each other, but the height over the floor is weak.
Only 1 of the 18 one-sided scenes meets all three limits of the script.
Measure one length for every scene that needs true metres.

## Start from the finished scenes

The dataset [`r2s-photos-to-pick-scenes`](https://huggingface.co/datasets/anatolicvs/r2s-photos-to-pick-scenes) holds the 36 scenes of the rendered table.
Each one has the photos, the output of each stage that ran, and the truth. So you can start at any stage.
This example fetches one scene and repeats the picks without a GPU. Open the shell of the project first:

```bash
./start shell
```

Then, in that shell:

```bash
cd ..                                            # the root of the repository
CASE=side_17_0_poses.colmap                      # rendered table, one side, 17 photos, photo set 0, cameras from COLMAP
S=photos_to_pick/work/$CASE                      # its photos and its finished scene
uvx --from huggingface_hub hf download anatolicvs/r2s-photos-to-pick-scenes --repo-type dataset \
  --include "cases/*" --include "work/$CASE/*" --local-dir photos_to_pick
python -m real2sim2real.openarm.run --photos $S/photos --scene $S/scene --out photos_to_pick/picks.json \
  --labels "wooden table" "red tin" "blue mug" "green box" "yellow block" \
  --target tin --from-stage demos.openarm_pick
```

`--labels` names the things in the photos, and `--target` names the one that the robot takes.
`--from-stage` skips all stages before the pick, because their files are already in the scene folder.
The robot picks up the tin in 10 of 10 tries, the same as in `cases/side_17_0_poses.colmap.json`.
The folder `cases/` holds the numbers of all 54 cases. This command builds the table above from them:

```bash
python -m real2sim2real.experiments.photos_to_pick report --root photos_to_pick --out photos_to_pick/table.json
```

The dataset has no scene of the real counter, because Mip-NeRF 360 states no license.
Build those scenes from the original download with `photos_to_pick run --root my_run --kinds counter --keep`.
