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

The mass is a guess from a picture. So the volume checks it: a cup of 0.3 litres cannot weigh 90 kg.
`assets.json` lists each thing with its role and the reason for it.

```bash
SPLAT=$IMV_DATA/my_room/splat.ply
OUT=$IMV_DATA/my_room/assets
python -m real2sim2real.scan_assets look $SPLAT --out $OUT      # environment demo
python -m real2sim2real.scan_assets cut $SPLAT --out $OUT       # environment seg
python -m real2sim2real.scan_assets join $SPLAT --out $OUT      # environment demo
python -m real2sim2real.scan_assets name $SPLAT --out $OUT      # environment seg
python -m real2sim2real.scan_assets settle $SPLAT --out $OUT    # environment demo
python -m real2sim2real.scan_assets show $SPLAT --out $OUT --view 0
```

[`tidy_up.py`](../tidy_up.py) gives a robot work in such a room. TidyBot carries glasses from a scanned table to a shelf.
The glasses and the shelf are added models, and the robot reads the place of each glass from the simulator.

Limits: names, materials and masses are estimates, so weigh the things that matter for your task.
Undersides that no camera saw are missing. Clear glass is hard to scan. Table tops and table legs can end up as two things.

