# Lesson: 3D Mapping the nvblox Way (`fundamentals/tsdf_mapping/`)

## Overview

Plain words: a robot must know where the obstacles are before it moves.
A depth camera gives one picture of distances. This lesson fuses many pictures into one 3D map.
Then it asks the map one question: "how far is the arm from the nearest obstacle?"

The rules are those of nvblox v0.0.10 ([`third_party/nvblox`](../../third_party/nvblox)).
nvblox runs them in CUDA. This lesson runs them in NumPy, so each step is readable and testable.
The robot experiments that use this lesson are in [`perception/nvblox_lab.py`](../../perception/nvblox_lab.py).
The digest of the upstream stack is [`third_party/_digests/isaac_ros_nvblox.md`](../../third_party/_digests/isaac_ros_nvblox.md).

| Step | Plain words | File | nvblox source |
|---|---|---|---|
| 1. TSDF | Each voxel keeps a distance to the surface along the view ray and a weight. | [`tsdf.py:100`](tsdf.py) `integrate` | `integrators/internal/cuda/impl/projective_tsdf_integrator_impl.cuh:32-106` |
| 2. ESDF | The distance to the nearest surface, everywhere, not only near surfaces. | [`esdf.py:31`](esdf.py) `esdf` | `integrators/esdf_integrator_params.h` |
| 2b. Cost map | A horizontal band of the ESDF becomes a 2D Nav2 cost map. | [`esdf.py:53`](esdf.py), [`esdf.py:63`](esdf.py) | `esdf_slice_min_height`, `esdf_slice_max_height` |
| 3. Mesh | Marching cubes on the zero level of the TSDF. | [`mesh.py:18`](mesh.py) `extract_mesh` | nvblox mesh integrator |
| 4. Clearance | Balls on the arm links. ESDF at the center minus the radius. | [`collision.py:74`](collision.py) `clearance` | cuMotion and nvblox_torch use the same query |

## Core Architecture

```mermaid
flowchart LR
  D["Depth images + camera poses<br/>(scenes.py: MuJoCo ray casting)"] --> T["Step 1: TSDF<br/>tsdf.integrate"]
  T --> E["Step 2: ESDF<br/>esdf.esdf"]
  T --> M["Step 3: mesh<br/>mesh.extract_mesh"]
  E --> C2["2D cost map<br/>esdf.obstacle_slice + cost_map"]
  E --> CL["Step 4: arm clearance<br/>collision.clearance"]
  R["Robot mask<br/>(so101_map.build_map hide_arm=True)"] --> T
```

### Words

| Word | Meaning |
|---|---|
| Voxel | A small cube of space. Default here: 1 cm. nvblox default: 5 cm. |
| Block | 8 x 8 x 8 voxels. nvblox allocates a block when a ray of a depth image reaches it. |
| TSDF | Truncated signed distance: positive in front of a surface, negative behind it, cut at 4 voxels. |
| Weight | How sure the voxel is. It grows with each view and stops at 5. |
| ESDF | Euclidean signed distance field: the exact distance to the nearest surface voxel. |
| Site | A voxel with abs(TSDF) of one voxel or less: a surface voxel for the ESDF. |
| Clearance | Smallest ESDF value at a ball center minus the ball radius. Below zero means collision. |

### Default numbers

| Constant | Value | File | nvblox source |
|---|---|---|---|
| Truncation | 4 voxels | [`tsdf.py:20`](tsdf.py) | `projective_integrator_params.h:38` |
| Maximum weight | 5.0 | [`tsdf.py:21`](tsdf.py) | `projective_integrator_params.h:51` |
| Maximum integration distance | 7.0 m | [`tsdf.py:22`](tsdf.py) | `projective_integrator_params.h:26` |
| Weighting | inverse square, `1 / z^2` | [`tsdf.py:23`](tsdf.py) | `projective_integrator_params.h:45` (`kInverseSquareWeight`) |
| Voxels per block side | 8 | [`tsdf.py:24`](tsdf.py) | `map/blox.h:36` |
| ESDF maximum distance | 2.0 m | [`esdf.py:19`](esdf.py) | `esdf_integrator_params.h:47` |
| Site distance | 1 voxel | [`esdf.py:21`](esdf.py) | `esdf_integrator_params.h:53` |

## Prerequisites

| Need | Value |
|---|---|
| Environment | pixi environment `gpusim` (NumPy, SciPy, MuJoCo, scikit-image, Matplotlib). No GPU. |
| Load pixi on Maxwell | `module load maxwell pixi` |
| Lesson before this one | [`fundamentals/gpu_physics/`](../gpu_physics/) gives the SO-101 model and the pinhole camera. |

## Quickstart

Run each command from `repository root`.

1. Load pixi.

   ```bash
   module load maxwell pixi
   ```

2. Run the demo. It prints the numbers of steps 1 to 4 and saves `figures/tsdf_mapping_demo.png`.

   ```bash
   cd repository root && pixi run --frozen -e gpusim map-demo
   ```

3. Run the 21 tests. Each test checks one statement of this lesson.

   ```bash
   cd repository root && pixi run --frozen -e gpusim python -m pytest -q fundamentals/tsdf_mapping
   ```

4. Run the robot experiments that build on this lesson.

   ```bash
   cd repository root && pixi run --frozen -e gpusim python perception/nvblox_lab.py
   ```

Demo output on 2026-11-28 (ball scene, 1 cm voxels, ring of 8 cameras):

| Views | Seen % | Blocks (dense: 384) | ESDF error | Mesh error | Triangles |
|---:|---:|---:|---:|---:|---:|
| 1 | 60.8 | 305 | 7.70 mm | 1.14 mm | 7,274 |
| 2 | 69.0 | 334 | 6.13 mm | 1.08 mm | 8,261 |
| 4 | 76.7 | 355 | 3.90 mm | 0.93 mm | 8,933 |
| 8 | 83.8 | 375 | 3.62 mm | 0.88 mm | 9,240 |

SO-101 table, step 4: 1,292 balls on the arm. First contact on the path: pose 17 from the map, pose 18 exact.
Clearance error near contact: mean 6.3 mm, max 8.6 mm, below one voxel (10 mm).

What the numbers teach:

| Observation | Why |
|---|---|
| More views lower the ESDF error. | One view leaves a shadow behind the ball. The map does not know the back side. |
| Unknown is not free. | With one view the ESDF promises more free space than exists (test `test_an_unseen_surface_makes_the_esdf_too_large`). |
| Blocks save little memory here. | Rays allocate blocks in free space too. Only space that no ray reaches stays empty. |
| The robot must not map itself. | Without the robot mask the arm "collides" with its own image at the start pose. |

## API/Interface

| Function | Input | Output |
|---|---|---|
| `tsdf.VoxelGrid.from_bounds(lower, upper, voxel_size)` | Box corners in meters | Empty grid |
| `tsdf.integrate(grid, depth, intrinsic, rotation, position)` | Depth image in meters, `(fx, fy, cx, cy)`, camera pose (MuJoCo convention: view along -z) | Count of updated voxels |
| `esdf.esdf(grid)` | Grid | Signed distance field, meters |
| `esdf.obstacle_slice(grid, field, min_height, max_height)` | Height band | 2D distance map |
| `esdf.cost_map(slice, robot_radius, inflation_radius)` | 2D distance map | Costs 0 to 254 (254: lethal) |
| `mesh.extract_mesh(grid)` | Grid | Vertices and triangles |
| `collision.clearance(grid, field, centers, radii)` | Ball centers and radii | Clearance in meters |

## Verification

| Check | Command | Result on 2026-11-28 |
|---|---|---|
| Tests | `pixi run --frozen -e gpusim python -m pytest -q fundamentals/tsdf_mapping` | 21 passed in 4 s. `pixi run --frozen -e gpusim gpu-test`: 34 passed. |
| Demo | `pixi run --frozen -e gpusim map-demo` | Numbers above, 3.7 s. |
| Robot lab | `pixi run --frozen -e gpusim python perception/nvblox_lab.py` | See [`perception/README.md`](../../perception/README.md). |
| Same map as real nvblox | `sbatch slurms/nvblox_torch_check.sh` (GPU node) | Slurm 26008457, H200: the same 138,756 observed voxels, TSDF difference 0.000 mm, same weights. |

History: the earlier session wrote the 21 tests on 2026-11-17 but did not save them to the repository.
On 2026-11-28 we restored them from the session log and fixed two of them.
The camera of `test_depth_is_the_distance_along_the_optical_axis` saw past the 1 m floor edge.
`box_spheres` now spaces balls at one radius, which keeps the box face covered to within 0.13 radius.
