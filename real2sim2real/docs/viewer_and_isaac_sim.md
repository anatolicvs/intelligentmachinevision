# Look at a splat, take the scene to Isaac Sim

Paths such as `results/...` start in the folder `real2sim2real/`. [Back to the start](../README.md)

<p align="center">
  <img src="../assets/isaac_usd.png" alt="Tiles: the splat feeds the viewer (viser and gsplat, GPU) and a browser over ssh. The splat and the bodies feed export.isaac_usd, which writes scene.usda in simulation_isaac_usd; CPU tests check it. Isaac Sim 6.2 (GPU) renders it and lets the bodies settle; a report holds PSNR and settle numbers." width="920">
</p>

Read the top row for viewing and the middle row for the export. The dark tile stands for the CPU tests of the export code.

| Item | What it does | Measured |
|---|---|---|
| `tools/view_splat.py` | viser web viewer; renders a gsplat PLY or a 3DGRUT checkpoint at the browser camera | Kitchen splat, 481,308 Gaussians, 779 x 520: median 4.2 ms per frame on an A100 (`results/view_splat_kitchen.json`) |
| `tools/train_3dgrut_live.py` | Trains 3DGRUT and sends the live model to the browser between steps; TensorBoard to `$TENSORBOARD_ROOT/real2sim2real/<run>` | Garden, 4000 steps in 192 s with the browser open, frame 12 ms. A second run with a test pass: 27.14 dB PSNR in 117 s (`results/live_3dgrut_garden.json`) |
| `export.isaac_usd` | Writes `simulation_isaac_usd/`. `scene.usda`: metres, +Z up, physics scene, ground, held-out cameras. `objects.usdc`: rigid bodies. The splat as NuRec USDZ and as `ParticleField3DGaussianSplat` | Kitchen: 56.8 MB NuRec, 113.6 MB ParticleField; float16 position error at most 1.95 mm (`results/isaac_usd_export_kitchen.json`) |
| ParticleField writer | Activated values, float32 | Matches the Isaac Sim converter `usd_convert_gsplat` 0.1.26: orientations differ by at most 1.2e-7, all other arrays are equal (`results/isaac_usd_converter_oracle_kitchen.json`) |
| `tools/isaac_usd_check.py` | Runs in the Isaac Sim 6.2 image. Renders the held-out cameras, settles the bodies 5 s, then drops one body from 5 cm | L40S: both formats render. Against gsplat: NuRec 23.09 dB, ParticleField 17.39 dB (2 of 3 cameras; the renderer returned no first frame). A100: NuRec 24.87 dB, 3 cameras. PhysX: the bulldozer moves 15 nm in 5 s. After the 5 cm drop it rests again (`results/isaac_usd_kitchen.json`; `results/isaac_usd_kitchen_a100.json`) |

The splat in the stage is static: a body that moves under PhysX shows only its mesh (`show_meshes`).
The training GUI of 3DGRUT (`with_gui=True`) needs a display, and it waits for a click on "Train". The viewers above need neither.

View a scene on a GPU node, then open the page from your laptop through an SSH tunnel:

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
bash real2sim2real/envs/viewer.sh
PYTHONPATH=$PWD "$IMV_DATA/real2sim2real/envs/viewer/bin/python" -m real2sim2real.tools.view_splat \
  "$IMV_DATA/real2sim2real/scenes/kitchen_vggt" --port 8080
```

```bash
NODE=gpu-node-1                 # the GPU node that runs the viewer
LOGIN=you@login.example.org     # your login host
ssh -N -L 8080:$NODE:8080 $LOGIN
```

Then open <http://localhost:8080>. A 3DGRUT checkpoint opens the same way (`.../ckpt_last.pt`); add `--backend 3dgrut` in the 3DGRUT environment.

Train 3DGRUT and watch it learn (3DGRUT container of `real2sim2real/envs/artifixer.sh`, viser from `real2sim2real/envs/viser_py312.sh`):

```bash
IMV_DATA=$(realpath ${IMV_DATA:-$HOME/imv_data})
PYTHONPATH=$PWD:$IMV_DATA/real2sim2real/envs/viser_py312 TENSORBOARD_ROOT=$IMV_DATA/tensorboard \
  TORCH_HOME=$IMV_DATA/real2sim2real/torch_home "$IMV_DATA/real2sim2real/envs/artifixer/bin/python" \
  -m real2sim2real.tools.train_3dgrut_live --run garden_live --port 8080 --up=-y -- \
  --config-name apps/colmap_3dgut.yaml path=$IMV_DATA/real2sim2real/mipnerf360/360_v2/garden \
  out_dir=$IMV_DATA/real2sim2real/3dgrut_runs experiment_name=garden_live dataset.downsample_factor=8 n_iterations=4000 \
  export_ingp.enabled=false +novel_path=null +selected_indices_file=null +train_test_split_file=null \
  +image_path_override=null +num_selected_indices=1000000
```

The COLMAP loader of this fork reads the five `+...` keys (`threedgrut/datasets/__init__.py`, lines 42 to 55). Only its sparse configs set them.

Export a scene and check it in Isaac Sim (the check accepts the Isaac Sim license through `ACCEPT_EULA=Y`):

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
SCENE=$IMV_DATA/real2sim2real/scenes/kitchen_vggt
"$IMV_DATA/real2sim2real/envs/core/bin/python" -c "
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle
print(dispatch.run(SceneBundle('$SCENE'), 'export.isaac_usd', {'pixel_centre': 0.5}, select=False))"
sbatch --export=ALL,ACCEPT_EULA=Y,SCENE=$SCENE,RESULT=real2sim2real/results/isaac_usd_kitchen.json real2sim2real/slurms/r2s_isaac_usd.sh
```

`select=False` keeps `export.mujoco_urdf` as the export that the robot stage reads.
`pixel_centre` tells where the camera matrix of the splat puts the first pixel. This kitchen splat needs 0.5. A splat that you train with `recon.gsplat` needs the default, 0.
