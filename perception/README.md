# 3D Spatial & Geometric Perception Testbed (`perception/`)

This package turns four frontier spatial vision research stacks into **runnable, hypothesis-driven robotics experiments**. They feed our **Seeed Studio `reBot-Arm B601-DM`** and **`TurtleBot3 Lime`** manipulation and navigation pipelines.

<p align="center">
  <img src="assets/flow_per-perception-four-stacks.png" alt="1. MetricTrail (metrictrail_lab.py) runs streaming local bundle adjustment with soft metric depth and a zero-init DINOv3 fusion. 3. Click3R takes 1 to 8 sparse clicks and corrects specular and symmetric 3D errors in a single pass. Both feed 2. Isaac ROS Nvblox (nvblox_lab.py): a 1/z^2 weighted TSDF with dynamic and people decay, and a 3D ESDF for arm collision optimization. Nvblox and 4. the selective G-Bispectrum (SO2onDisk wrist-roll invariance, CnonCn 360 degree LiDAR invariance) feed the collision-free and roll-equivariant B601-DM policy execution." width="630">
</p>

*Read from left to right: MetricTrail and Click3R feed the Nvblox map; the map and the G-Bispectrum feed the arm policy.*

## Scientific Modules & Verified Hypotheses

| Module | Upstream Paper & Code | Scientific Hypothesis Tested | Visual & JSON Proof |
|---|---|---|---|
| [`metrictrail_lab.py`](metrictrail_lab.py) | `research/metrictrail_2611.07555.pdf` | **Soft metric depth priors inside bounded sliding-window BA** (`W=8`) eliminate monocular scale drift. They do so *without* the pose jitter of rigid per-frame depth pinning. **Zero-init DINOv3 adapters** preserve step-0 DPVO parity while resolving repetitive textures. | [`figures/01_metrictrail_streaming_slam_ablation.png`](figures/01_metrictrail_streaming_slam_ablation.png) · [`figures/metrictrail_summary.json`](figures/metrictrail_summary.json) |
| [`nvblox_lab.py`](nvblox_lab.py) | `research/nvblox_2211.00714.pdf` | **(H1)** $`1/z^2`$ weighting beats constant weighting under $`\sigma_z \propto z^2`$ noise: surface RMSE 13.84 → 2.70 mm, −81.0 ± 1.4 % over 10 seeds. **(H2)** Same depth frames, three `mapping_type`s, upstream decay and freespace rules. Camera watching: `static_tsdf` clears the intruder in 0.4 s, `dynamic`/`human_with_static_tsdf` in 1.1 s. Camera turned away: `static_tsdf` needs 33.3 s (TSDF decay, predicted 33.4 s). Intruder still for 3 s: `dynamic` needs 33.4 s too, people mode 1.1 s. **(H3)** ESDF sphere gradients move a colliding B601-DM twin path from −72.5 mm to +42.9 mm clearance. | [`figures/02_nvblox_modes_and_b601_collision_free_planning.png`](figures/02_nvblox_modes_and_b601_collision_free_planning.png) · [`figures/nvblox_summary.json`](figures/nvblox_summary.json) |
| [`click3r_and_bispectrum_lab.py`](click3r_and_bispectrum_lab.py) | `research/click3r_2611.12875.pdf` · `research/bispectrum_2605.07270.pdf` | **Click3R:** $`K \in \{1..8\}`$ cross-view clicks correct specular/symmetric 3D pointmap errors in `< 2 ms` without optimization (`K=0` exact identity). **Bispectrum:** Upstream `SO2onDisk` generalizes across $`360^\circ`$ wrist-camera roll when trained *only* on $`[-15^\circ, +15^\circ]`$. | [`figures/03_click3r_and_bispectrum_geometric_vision.png`](figures/03_click3r_and_bispectrum_geometric_vision.png) · [`figures/click3r_bispectrum_summary.json`](figures/click3r_bispectrum_summary.json) |
| [`object_map/`](object_map/README.md) | | **M-of-N confirmation trades ghost objects against recall.** M = 1, 3, 5 give precision 0.904, 0.953, 0.995. The recall is 0.997, 0.954, 0.910 (5 seeds). | [`object_map/figures/01_tracks_over_time.png`](object_map/figures/01_tracks_over_time.png) · [`object_map/figures/object_map_eval.json`](object_map/figures/object_map_eval.json) |
| [`recosplat/`](recosplat/README.md) | [arXiv 2603.09968](https://arxiv.org/abs/2603.09968) | **Render-and-compare shows the heads a pose error; a compressed key/value cache keeps the stream fast.** RealEstate10K (1,648 videos): all 12 picture scores within the upstream limit. A wrong pose fades the new points (at 8 degrees 7 % instead of 27 % stay visible); the heads undo at most 7 % of a turn. The cache count equals the running model in 40 of 40 cases: 4,926 MB become 334 MB at 256 views. | [`recosplat/figures/probe.png`](recosplat/figures/probe.png) · [`recosplat/results/re10k.json`](recosplat/results/re10k.json) |
| [`rememsplat/`](rememsplat/README.md) | [arXiv 2612.17335](https://arxiv.org/abs/2612.17335) | **A streaming Gaussian map needs a memory and a repair step.** The released ReMemSplat gives four published TartanAir rows within the 95 % intervals. Its memories halve the map at the same PSNR (2.34 M to 1.21 M Gaussians); the refiner adds 3.33 dB on 48 of 48 trajectories. | [`rememsplat/figures/tartanair.png`](rememsplat/figures/tartanair.png) · [`rememsplat/results/tartanair.json`](rememsplat/results/tartanair.json) |

## Quick Run (CPU / GPU Reproducible)

```bash
PY=third_party/mujoco_playground/.venv/bin/python
$PY perception/metrictrail_lab.py
$PY perception/nvblox_lab.py
$PY perception/click3r_and_bispectrum_lab.py
```

Real nvblox check (GPU node, compute capability 7.5+): `sbatch slurms/nvblox_torch_check.sh`.
It runs 21 upstream `nvblox_torch` tests and compares the real nvblox TSDF with `fundamentals/tsdf_mapping`.
Result (Slurm 26008457, H200): the same 138,756 voxels, TSDF difference 0.000 mm. JSON: [`figures/nvblox_torch_check.json`](figures/nvblox_torch_check.json).

Foundational step-by-step voxel lessons remain in [`fundamentals/tsdf_mapping/`](../fundamentals/tsdf_mapping/). Students can read the 100-line math there first. Then they run the full robot experiments here.
