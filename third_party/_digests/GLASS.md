# GLASS

## Overview

GLASS is a header-only CUDA C++ library of `__device__` primitives for small, block-local linear algebra and robotics math.
The Accessible and Accelerated Robotics Lab (A2R Lab) maintains it.
Upstream URL: `https://github.com/A2R-Lab/GLASS.git` (clone at commit `faf2c7a`, 2026-11-10).
License: MIT (`LICENSE`).
Paper: "GLASS: Architecture-Tuned, Composable, Device-Side Linear Algebra for Edge Robotics and Beyond", Brian Plancher, arXiv:2609.28179v1.
`README.md` names GLASS as the linear-algebra layer below GRiD, MPCGPU, GATO and HJCD-IK.

## Core Architecture

```mermaid
flowchart TD
    A["Caller kernel (__global__)<br/>one CUDA block per problem"] --> B{"Execution scope"}
    B -->|block| C["glass::block::<br/>all block threads, one problem"]
    B -->|warp| D["glass::warp::<br/>one problem per 32-lane warp"]
    B -->|thread| E["glass::thread::<br/>one problem per thread"]
    A --> F["Bare glass::op<br/>constexpr dispatch_body()<br/>(glass-dispatch.cuh)"]
    F --> C
    F --> D
    F --> E
    A --> G["glass::nvidia::block/warp/thread<br/>CUB, cuBLASDx, cuSOLVERDx"]
    C --> H["L1 / L2 / L3 primitives<br/>axpy, dot, gemv, gemm, potrf, ldlt, inv"]
    H --> I["Solvers: bdmv, bdsv, pcg, riccati_gain"]
    H --> J["Robotics math: spatial, lie, geom, proj, est"]
    K["glass::recommend()<br/>(glass-defaults.cuh)"] -.->|"host-side launch plan"| A
```

| Directory or file | Role |
|---|---|
| `glass.cuh` | Umbrella header for the pure-SIMT block, warp and thread code. |
| `glass-nvidia.cuh` | Wrappers for CUB, cuBLASDx and cuSOLVERDx. |
| `glass-defaults.cuh`, `glass-dispatch.cuh` | Measured tables: launch plan (`recommend()`) and compile-time body dispatch. |
| `glass-cgrps.cuh` | Cooperative-groups spelling of the block algorithms. |
| `src/base/L1`, `L2`, `L3` | BLAS levels 1 to 3, factorizations (`potrf`, `ldlt`, `getrf`, `inv`), `riccati`, `gn_step`. |
| `src/base/banded`, `src/base/pcg` | Block-tridiagonal matvec (`bdmv`), direct solve (`bdsv`), single-block PCG. |
| `src/base/spatial`, `lie`, `geom`, `proj`, `est` | Spatial algebra, SO(3)/SE(3), spheres and frames, cone and interval projection, 3x3 SVD. |
| `src/nvidia`, `src/cgrps`, `src/internal` | Vendor back ends, cooperative-groups adapter, internal `box_qp` (not public). |
| `examples/` | 19 self-checking `.cu` programs, `Makefile`, `CMakeLists.txt`. |
| `test/` | pytest suite that compiles `test/cuda/*.cu`; signed GPU receipts. |
| `bench/` | Benchmarks, tuner (`tune.py`), `INSTALL.md` for MathDx, Jetson scripts. |
| `docs/` | Sphinx and Doxygen sources for the hosted documentation. |

## Key Facts

| Item | Value |
|---|---|
| Problem solved | Small dense linear algebra inside one CUDA block, where vendor launch overhead dominates. |
| Algorithm | No single solver. Primitives compose inside a caller kernel. |
| `glass::pcg` steps | `bdmv` gives `Ap = S p`. `dot_fast` gives alpha. `axpy` updates `x` and `r`. `bdmv` gives `z = Pinv r`. Stop when `\|rho\| < abs_tol + rel_tol * \|rho_init\|`. `axpby` updates `p`. |
| `glass::bdsv` steps | Block-Cholesky (block-Thomas) sweep on the same `[L\|D\|R]` layout. |
| Language | CUDA C++17, header-only (`.cuh`). Python for tests and tuning. |
| Build system | None required. CMake 3.23+ gives the `glass::glass` INTERFACE target. `examples/Makefile` builds the examples. |
| Dependencies (core) | `nvcc -std=c++17`. No other dependency. |
| Dependencies (optional) | CUB (bundled with CUDA 11+). NVIDIA MathDx 25.12+ for cuBLASDx and cuSOLVERDx. MathDx 26.03+ for `glass::nvidia::thread::`. |
| Dependencies (tests) | `numpy>=1.17`, `pytest>=7.0`, `scipy>=1.7`, `matplotlib>=3.5`, `pytest-gpu-proof==0.5.1`, `pin>=4.0` (`test/requirements.txt`). |
| GPU need | NVIDIA GPU is mandatory. Attested devices: RTX 5090 (`sm_120`), Jetson AGX Orin (`sm_87`), Jetson AGX Xavier (`sm_72`). |
| Robots or example systems | No robot model. Examples cover LQR gain, RNEA cross products, SE(3) retraction, MPPI weights, friction cone, collision spheres, Kabsch rotation. |
| Submodules | None. No `.gitmodules` file. |

## Quickstart

Source: `examples/README.md` and `examples/Makefile`. The Makefile reads the architecture from `nvidia-smi`.
The Makefile writes binaries into `examples/`. The `.gitignore` in `examples/` hides them.

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/GLASS/examples
make -j
make run
```

Output: each example prints its result. An example returns a non-zero status on a numeric mismatch.

Out-of-tree build of one example (flags from the header comment of `examples/07_pcg_solve.cu`).
This digest ran the same compile line on a Tesla V100 (`sm_70`) node, with a different `OUT` directory.

```bash
GLASS=/data/dust/user/oezkanay/src/ethz-course-2026/third_party/GLASS
CUDA=/software/cuda/cuda-12.8
OUT=$HOME/glass-build
mkdir -p $OUT
$CUDA/bin/nvcc -std=c++17 -arch=sm_70 -I$GLASS $GLASS/examples/07_pcg_solve.cu -o $OUT/07_pcg_solve
LD_LIBRARY_PATH=$CUDA/lib64 $OUT/07_pcg_solve
```

Output measured here: `PCG converged in 2 iters; x = 0.1962 0.1962 0.1922 0.1922 0.1962 0.1962`.
Examples `11_riccati_gain` and `16_mppi_weights` printed `PASS` with the same flags.

Test suite (source: `README.md`, section "Build & test"):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/GLASS
pip install -r test/requirements.txt
pytest test/
```

Output: pytest compiles `test/cuda/*.cu` one time and caches the binaries by source hash.

CMake consumer (source: `README.md`, section "Installation"):

```cmake
include(FetchContent)
FetchContent_Declare(glass GIT_REPOSITORY https://github.com/A2R-Lab/GLASS.git)
FetchContent_MakeAvailable(glass)
target_link_libraries(your_target PRIVATE glass::glass)
```

## How It Connects to Robot Practice

| Layer of the autonomy stack | GLASS part | Use |
|---|---|---|
| Trajectory optimization | `bdmv`, `bdsv`, `pcg`, `potrf`, `ldlt` | Solve the block-tridiagonal SPD Schur system of a KKT step. |
| LQR and iLQR backward pass | `riccati_gain` (`examples/11_riccati_gain.cu`) | Compute `K = (R + B'PB)^-1 (B'PA)` per knot point. |
| Sampling-based MPC | `softmax`, `argmin` (`examples/16_mppi_weights.cu`) | Compute MPPI weights for one controller per block. |
| Rigid-body dynamics | `src/base/spatial` (`examples/14_spatial_dynamics.cu`) | Featherstone cross products for RNEA. `README.md` names GRiD as a GLASS user. |
| Constraints | `soc_project`, `al_soc_value` (`examples/17_cone_projection.cu`) | Friction-cone projection for augmented-Lagrangian or ADMM solvers. |
| Collision and estimation | `sphere_box_dist`, `closest_rotation`, `se3_retract` | Batched collision cost, Kabsch alignment, floating-base integration. |
| Embedded MPC | Measured tables for `sm_87` and `sm_72` | Jetson Orin and Xavier have tuned launch plans in-tree. |
| Reinforcement learning | not found in repo | GLASS has no Python or tensor binding. The README benchmarks compare against PyTorch and JAX only. |

MPCGPU pins GLASS at commit `9e57178`. That commit is an ancestor of this clone (`faf2c7a`).

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| The cluster GPUs (`sm_70`, others) have no measured table. | Run `bench/tune.py --sm auto`. `README.md` states that this command adds a measured table for your GPU. |
| CUDA 13 targets `sm_75` and newer (`bench/TUNING.md`). | Use a CUDA 12 toolkit for V100 nodes. `/software/cuda/cuda-12.8` worked here. |
| `/usr/local/cuda-12.9` on this node has `nvcc` but no `cuda_runtime.h`. | Use the toolkits below `/software/cuda/`. |
| `nvcc` is not on the default `PATH`. | Give the full path to `nvcc`, or set `NVCC=` for `make`. |
| MathDx is a manual download with an NVIDIA developer account. | Skip `05_nvidia_gemm.cu`. The Makefile skips it when `MATHDX_ROOT` is unset. |
| Bare `glass::op` can select a warp or thread body. Results match to tolerance, not bit-exactly. | Call `glass::block::` when you need determinism. |
| `dot`, `nrm2` and `reduce` write the result to `x[0]` and can destroy the input. | Copy the input first, or use the `glass::warp::` forms that return the value. |
| Matrices are column-major. | Use `TRANSPOSE_A`, `TRANSPOSE_B` and `ROW_MAJOR_C` flags for row-major data. |
| `potrf` fills only the lower triangle. | Do not read the upper triangle after the call. |
| `pcg` results change with the thread count of the block. | Keep `blockDim` fixed between runs that you compare. |
| A block primitive needs every thread of the block to enter it. | Do not call a block primitive inside a branch that only some threads take. |
| A too-small launch for `glass::nvidia::block::*` can deadlock. | Compile without `-DNDEBUG` to get an assertion. |
| Slurm job script | not found in repo. Compile on a GPU node, because the Makefile calls `nvidia-smi`. |
