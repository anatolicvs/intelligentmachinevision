# Objects from a scan

Paths such as `results/...` start in the folder `real2sim2real/`. [Back to the start](../README.md)

## From one scan to separate things

A splat is one set of 3D Gaussians. A robot needs separate things that it can push, lift and drop.
[`scan_assets.py`](../scan_assets.py) makes them. You do not tell it what to look for.

| Step | What happens | Why |
|---|---|---|
| `look` | A camera walks through the splat and takes pictures. | The models for finding things read pictures, not Gaussians. |
| `cut` | SAM 2.1 cuts each picture into pieces. | It needs no list of names. |
| `join` | Pieces that cover the same Gaussians in many pictures become one thing. | One picture can be wrong. Twenty pictures seldom make the same mistake. |
| `name` | Qwen3-VL sees two close-ups and gives a name, a material, a mass and how the thing is held. | A lamp hangs, so it must not fall. |
| `settle` | Each thing becomes a body in MuJoCo and has to stand still for 5 s. | A thing that overlaps its neighbour would jump away. It stays part of the room. |
| `show` | A sheet of all things, and a film that lifts and drops them. | You see at once what was cut badly. |

## Try it on a small room

The example is a public splat of a room with a table and four objects.
You need [pixi](https://pixi.sh), an NVIDIA GPU with 24 GB, and 30 GB of free disk space. On a V100, the first run took 15 minutes for the six steps. That includes 9 GB of downloads and the compile of gsplat.

```bash
cd real2sim2real                                                      # from the root of the repository
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
SPLAT=$IMV_DATA/table_splat/recon_gsplat_dw0_seed0_26391583/splat.ply # the input: 471,176 Gaussians
OUT=$IMV_DATA/table_things                                            # the folder for all results

pixi run --frozen -e demo hf download anatolicvs/r2s-synthetic-tabletop-splat --include "*26391583/splat.ply" --local-dir $IMV_DATA/table_splat
for step in look cut join name settle show; do
  pixi run --frozen -e demo python -m real2sim2real.scan_assets $step $SPLAT --out $OUT
done
```

`pixi run -e demo` runs a command in the environment `demo` of [`pixi.toml`](../pixi.toml). The first call installs the packages.
`--frozen` takes exactly the versions of `pixi.lock`.

Each step reads the files of the steps before it:

| Step | Prints | Writes into `$OUT` |
|---|---|---|
| `look` | `17 places, 136 pictures` | `views.npz`: the pictures and their cameras |
| `cut` | `3108 pieces` | `cut_0.npz`: the pieces of each picture |
| `join` | `1503 pieces, 66 things` | `things.npz`: which part of the room belongs to which thing. `closeups.npz` |
| `name` | `66 things asked` | `names_0.json`: the answers of the network |
| `settle` | `"movable": 7` and why the others stay | `scene.xml` for MuJoCo, `assets.json`, `meshes/` |
| `show` | `sheet.png and film_41.mp4` | a sheet of the movable things, and the film |

![Three pictures of the film: the room with the table, the table and its objects in the air, and the room after the drop.](../assets/table_things.png)

*Read from left to right: the room at the start, everything lifted, and the room after the drop. The table and the four objects move as separate bodies. The tall ones fall over.*

`assets.json` holds one entry for each thing. This is the red tin, without some fields:

```json
{"id": 53, "name": "red cylindrical object", "size_m": [0.062, 0.064, 0.12], "material": "hard plastic",
 "guess_kg": 0.5, "mass_kg": 0.448, "drift_mm": 1.7, "turn_deg": 0.0, "role": "movable", "why": ""}
```

`guess_kg` is the answer of the network. `mass_kg` is the mass in the simulation, after a check against the volume and the material.
`drift_mm` and `turn_deg` tell how far the thing moved in the 5 s. A thing with the role `fixed` has its reason in `why`.

## Is the result right?

This room comes from a simulator, so the exact objects are known. The scan has its own directions. So the comparison first turns and shifts it onto the exact room:

<!-- table:table_things -->
| Real object | Name from the network | Real size in mm | Size in the scan in mm | Place is off by | Real mass | Guessed mass |
| --- | --- | --- | --- | --- | --- | --- |
| tea tin | red cylindrical object | 70 x 70 x 120 | 65 x 63 x 120 | 1.5 mm | 0.25 kg | 0.45 kg |
| mug | blue cylindrical object | 80 x 80 x 100 | 69 x 66 x 101 | 4.3 mm | 0.3 kg | 0.40 kg |
| box | green cube | 100 x 70 x 60 | 99 x 66 x 70 | 4.0 mm | 0.2 kg | 0.20 kg |
| block | yellow block | 50 x 50 x 50 | 52 x 50 x 54 | 0.5 mm | 0.08 kg | 0.29 kg |
<!-- end:table_things -->

The places are right within 5 mm, and the sizes within 14 mm. The masses are not: the network cannot weigh a thing in a picture.
The small block gets more than three times its mass. The box is no cube either.
The tool also makes mistakes on the walls. Two of the seven movable things are patches of the wall pattern.

The numbers come from [`results/table_things.json`](../results/table_things.json). The exact objects are in the scene folder of `./start`.
To repeat the table, compare your own run with the exact objects:

```bash
cd real2sim2real
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
./start                                                               # makes the room and its exact objects
pixi run --frozen -e demo python -m real2sim2real.experiments.tutorial_results --things $IMV_DATA/table_things my_first_run/scene/truth/truth.json
python3 experiments/tables.py                                         # writes the table of this page
```

## Your own scan

Set `SPLAT` to your file. If the scan reaches beyond the room, give `look` the room as `--area X0,Y0,X1,Y1` in metres.
If the y axis of your splat points down, add `--up=-y` to every step.

Weigh the things that matter for your task, because names, materials and masses are estimates.
Undersides that no camera saw are missing. Clear glass is hard to scan. Table tops and table legs can end up as two things.

[`tidy_up.py`](../tidy_up.py) gives a robot work in such a room. TidyBot carries glasses from a scanned table to a shelf.
The glasses and the shelf are added models, and the robot reads the place of each glass from the simulator.

