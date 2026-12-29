# Look at a splat, take the scene to Isaac Sim

Paths such as `results/...` start in the folder `real2sim2real/`. [Back to the start](../README.md)

<p align="center">
  <img src="../assets/isaac_usd.png" alt="Tiles: the splat feeds the viewer (viser and gsplat, GPU) and a browser over ssh. The splat and the bodies feed export.isaac_usd, which writes scene.usda in simulation_isaac_usd; CPU tests check it. Isaac Sim 6.2 (GPU) renders it and lets the bodies settle; a report holds PSNR and settle numbers." width="920">
</p>

Read the top row for viewing and the middle row for the export. The dark tile stands for the CPU tests of the export code.

You can look at a splat, watch it learn, and take it to Isaac Sim.
Run every command from the root of the repository.

## Look at a splat

You need an NVIDIA GPU. The first two commands install the viewer and download a splat of a table (120 MB). The third one starts the viewer:

```bash
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
bash real2sim2real/envs/viewer.sh
pixi global install huggingface_hub    # only once: the command hf
hf download anatolicvs/r2s-synthetic-tabletop-splat --include "*26391583/splat.ply" --local-dir $IMV_DATA/table_splat
PYTHONPATH=$PWD $IMV_DATA/real2sim2real/envs/viewer/bin/python -m real2sim2real.tools.view_splat \
  $IMV_DATA/table_splat/recon_gsplat_dw0_seed0_26391583/splat.ply --port 8080
```

The last line that it prints shows what it loaded:

```text
[view_splat] .../splat.ply (471176 Gaussians, SH degree 3) on port 8080
```

Open <http://localhost:8080> and drag with the mouse. The GPU draws each picture anew from the place of your view.
You can also give the viewer a scene folder of the pipeline. Then it finds the splat itself, and shows the cameras of the photos too.
A checkpoint of 3DGRUT (`ckpt_last.pt`) opens in the same way. Add `--backend 3dgrut` in the environment of 3DGRUT.

The viewer runs on another computer? Open a tunnel from your laptop. Then the same address works:

```bash
NODE=gpu-node-1                 # the computer that runs the viewer
LOGIN=you@login.example.org     # the computer that you log in to
ssh -N -L 8080:$NODE:8080 $LOGIN
```

## Watch a splat learn

[`train_3dgrut_live.py`](../tools/train_3dgrut_live.py) trains with 3DGRUT and sends the model to the same viewer between two steps.
It needs the container of `real2sim2real/envs/artifixer.sh`, the viewer package of `real2sim2real/envs/viser_py312.sh`, and photos with camera poses from COLMAP.
This example uses the garden of [Mip-NeRF 360](https://jonbarron.info/mipnerf360/).

```bash
export IMV_DATA=$(realpath "${IMV_DATA:-$HOME/imv_data}")
R=$IMV_DATA/real2sim2real
export PYTHONPATH=$PWD:$R/envs/viser_py312 TENSORBOARD_ROOT=$IMV_DATA/tensorboard TORCH_HOME=$R/torch_home
VIEWER=(--run garden_live --port 8080 --up=-y)                          # name of the run, address, and which axis points up
PHOTOS=(path=$R/mipnerf360/360_v2/garden dataset.downsample_factor=8)   # the photos, at one eighth of their size
TRAINING=(--config-name apps/colmap_3dgut.yaml n_iterations=4000 out_dir=$R/3dgrut_runs experiment_name=garden_live)
UNUSED=(export_ingp.enabled=false +novel_path=null +selected_indices_file=null +train_test_split_file=null
        +image_path_override=null +num_selected_indices=1000000)        # the loader asks for these keys; they change nothing here
$R/envs/artifixer/bin/python -m real2sim2real.tools.train_3dgrut_live "${VIEWER[@]}" -- "${TRAINING[@]}" "${PHOTOS[@]}" "${UNUSED[@]}"
```

The training and the viewer share the GPU. The table shows how long one picture takes:

<!-- table:viewer -->
| Program | Scene | Gaussians | Time for one picture, median | GPU |
| --- | --- | --- | --- | --- |
| `view_splat.py` | kitchen, 779 x 520 pixels | 481,308 | 4.2 ms | NVIDIA A100-PCIE-40GB |
| `train_3dgrut_live.py` | garden, during the training | 825,485 | 12.5 ms | NVIDIA A100-PCIE-40GB (shared with another job) |
<!-- end:viewer -->

Numbers from [`results/view_splat_kitchen.json`](../results/view_splat_kitchen.json) and [`results/live_3dgrut_garden.json`](../results/live_3dgrut_garden.json).

3DGRUT has a window of its own (`with_gui=True`). It needs a screen on the same computer, and it waits for a click on "Train". The viewer here needs neither.

## Take a scene to Isaac Sim

The plugin `export.isaac_usd` writes a scene of the pipeline as files that Isaac Sim opens. It needs no GPU:

```bash
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
export SCENE=$IMV_DATA/real2sim2real/scenes/kitchen_vggt       # a scene folder with a splat and its objects
$IMV_DATA/real2sim2real/envs/core/bin/python - <<'PYTHON'
import os
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle

scene = SceneBundle(os.environ["SCENE"])
settings = {"pixel_centre": 0.5}                               # where the camera of this splat puts its first pixel
print(dispatch.run(scene, "export.isaac_usd", settings, select=False))
PYTHON
```

It prints what it wrote. For the kitchen that is:

```text
{'gaussians': 481308, 'sh_degree': 3, 'formats': ['particle_field', 'nurec'], 'cameras': 3, 'objects': 3, 'movable': 1, ...}
```

The files are in `$SCENE/export/export.isaac_usd/simulation_isaac_usd/`:

| File | Content |
|---|---|
| `scene.usda` | The scene that you open in Isaac Sim, in metres with z up. It loads the other files and holds the ground and the hidden cameras. |
| `objects.usdc` | The table and the things as rigid bodies |
| `splat_nurec.usdz`, `splat_particle_field.usdc` | The splat in the two formats of Isaac Sim |

- A splat that you train with `recon.gsplat` needs no `pixel_centre`: its default is 0. The kitchen splat needs 0.5.
- `select=False` keeps the MuJoCo export as the one that the robot stage reads.
- The splat does not move. When a thing moves under PhysX, you see only its mesh (`show_meshes`).

## Does Isaac Sim show the same picture?

Isaac Sim and gsplat draw the same splat from three hidden cameras. PSNR compares the two pictures ([how to read PSNR](comparisons.md#how-to-read-psnr-and-lpips)).
The number in bold is the mean. The numbers in brackets belong to the single cameras.

<!-- table:isaac_sim -->
| Format of the splat | File | Size | NVIDIA L40S: mean (each camera) | NVIDIA A100-PCIE-40GB: mean (each camera) |
| --- | --- | --- | --- | --- |
| NuRec volume | `splat_nurec.usdz` | 57 MB | **23.1 dB** (no picture, 23.7, 22.5) | **24.9 dB** (28.1, 23.8, 22.7) |
| ParticleField | `splat_particle_field.usdc` | 114 MB | **17.4 dB** (no picture, 19.5, 15.2) | **9.0 dB** (8.1, 9.9, 9.0) |
<!-- end:isaac_sim -->

Numbers from [`results/isaac_usd_kitchen.json`](../results/isaac_usd_kitchen.json) and [`results/isaac_usd_kitchen_a100.json`](../results/isaac_usd_kitchen_a100.json).

Use the NuRec volume. It comes closer to gsplat on both GPUs. The ParticleField differs much more, above all on the A100, which has no ray tracing cores.
On the L40S, Isaac Sim gave no picture for the first camera, so that mean has two cameras.
The physics agrees: nothing moved by itself in 5 s. I also dropped the toy bulldozer from 5 cm, and it came to rest again.

To repeat the check, accept the [license of Isaac Sim](https://www.nvidia.com/en-us/agreements/enterprise-software/isaac-sim-additional-software-and-materials-license/) with `ACCEPT_EULA=Y`:

```bash
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
SCENE=$IMV_DATA/real2sim2real/scenes/kitchen_vggt
RESULT=real2sim2real/results/isaac_usd_kitchen.json            # the job writes its numbers here
sbatch --export=ALL,ACCEPT_EULA=Y,SCENE=$SCENE,RESULT=$RESULT real2sim2real/slurms/r2s_isaac_usd.sh
python3 real2sim2real/experiments/tables.py                    # after the job: the numbers -> the tables of this page
```
