# MPCGPU

## Overview

MPCGPU is a CUDA/C++ nonlinear model predictive control (NMPC) solver that solves the KKT linear system with a GPU-wide PCG.
The A2R Lab maintains it as the ICRA 2024 artifact and as a header-only library.
Upstream URL: `https://github.com/A2R-Lab/MPCGPU.git` (clone at commit `3a55f78`, 2026-10-12).
License: MIT (`LICENSE`). `NOTICE` lists the dependency licenses.
Paper: "MPCGPU: Real-Time Nonlinear Model Predictive Control through Preconditioned Conjugate Gradient on the GPU" (ICRA 2024, arXiv:2309.08079).
Authors: Emre Adabag, Miloni Atal, William Gerard, Brian Plancher.
`README.md` states that new solver features go to GATO, not to this repository.

## Core Architecture

```mermaid
flowchart TD
    A["Reference files<br/>prefix_eepos.traj + prefix_traj.csv"] --> B["simulateMPC (mpcsim.cuh)<br/>simulate plant, shift horizon, warm start"]
    B --> C["KKT kernel (common/kkt.cuh)<br/>GRiD dynamics and derivatives per knot point<br/>G, C, g, c"]
    C --> D["Schur formation (backend)<br/>S, gamma (pcg: also Pinv)"]
    D --> E{"Backend"}
    E -->|pcg| F["GBD-PCG cooperative kernel on GPU<br/>solves S lambda = gamma"]
    E -->|qdldl| G["QDLDL factor + solve on CPU<br/>Schur system as CSC matrix"]
    F --> H["compute_dz (common/dz.cuh)"]
    G --> H
    H --> I["8 merit kernels in parallel streams<br/>alpha = -2^-p, p = 0..7"]
    I --> J{"Merit below the initial merit?"}
    J -->|yes| K["cuBLAS axpy: xu += alpha dz<br/>decrease rho"]
    J -->|no| L["Keep iterate<br/>increase rho"]
    K --> M{"SQP_MAX_ITER, time budget, or rho > RHO_MAX?"}
    L --> M
    M -->|continue| C
    M -->|stop| B
```

| Directory or file | Role |
|---|---|
| `include/common/sqp.cuh` | Shared SQP driver. Holds the loop above one time for both back ends. |
| `include/common/kkt.cuh`, `dz.cuh`, `merit.cuh`, `integrator.cuh` | KKT submatrices, step recovery, merit function, prediction integrators. |
| `include/common/settings.cuh` | All `-D` defaults: horizon, cost weights, PCG and SQP limits, rho schedule. |
| `include/common/workspace.cuh` | `SqpWorkspace`: device slots, nine streams, cuBLAS handle, CUDA graphs. |
| `include/pcg/`, `include/qdldl/` | The two linear-system back ends (`sqpSolvePcg`, `sqpSolveQdldl`). |
| `include/dynamics/iiwa/` | Generated GRiD header (`grid.cuh`, 13 409 lines) and the iiwa14 plant. |
| `include/mpcsim.cuh` | Closed-loop simulation, horizon shift, tracking-error log. |
| `examples/` | `icra_pick_place.cu`, `track_iiwa_pcg.cu`, `track_iiwa_qdldl.cu`, reference trajectories. |
| `tools/` | `build.py` (the builder), `tools/validate_track.cu` (source of `pcg.exe` and `qdldl.exe`), timing, URDF, code generation. |
| `test/` | pytest gates. `test_host.py` needs no GPU. |
| `docs/` | API contracts, development, ICRA replication, speedup attribution, website. |
| `GBD-PCG/`, `GLASS/`, `GRiD/`, `qdldl/` | Submodules. All four directories are empty in this clone. |

## Key Facts

| Item | Value |
|---|---|
| Problem solved | Real-time NMPC for one long-horizon trajectory problem. The linear solve runs across the full GPU. |
| Algorithm | SQP with a Schur-complement KKT solve, a parallel line search and adaptive regularization. |
| Solver step 1 | Build KKT blocks `G`, `C`, `g`, `c` per knot point with GRiD dynamics gradients. |
| Solver step 2 | Form the block-tridiagonal Schur system `S`, `gamma` and the preconditioner `Pinv`. |
| Solver step 3 | Solve for `lambda`: cooperative PCG (GBD-PCG) on the GPU, or QDLDL on the CPU. |
| Solver step 4 | Recover the primal step `dz`. |
| Solver step 5 | Evaluate 8 step sizes in parallel on a merit function (`mu = 10`). |
| Solver step 6 | Scale `rho` by `RHO_FACTOR = 1.2` inside `[RHO_MIN, RHO_MAX] = [1e-3, 10]`. |
| Language | CUDA C++17. Python 3.11+ for the builder, code generation and tests. |
| Build system | GNU Make calls `tools/build.py`. CMake builds QDLDL. Builds are sequential (`.NOTPARALLEL`). |
| Dependencies (submodules) | GRiD `8dccbfa`, GLASS `9e57178`, GBD-PCG `f702a1a`, QDLDL `df48100` (`tools/dependencies.json`). |
| Dependencies (system) | Linux, CUDA toolkit with C++17, cuBLAS, CMake, Python 3.11+. Versions for CUDA and CMake: not found in repo. |
| Dependencies (Python) | `pytest>=8`, `pytest-gpu-proof==0.4.0`, `pyyaml>=6`, `numpy>=1.26`, `matplotlib>=3.8`, `sympy>=1.12`, `beautifulsoup4>=4.12`, `lxml>=5`, `pin==3.8.0`. |
| GPU need | NVIDIA GPU with cooperative-launch support is mandatory. The Makefile default is `ARCH=sm_120` (RTX 5090). |
| Precision | MPC builds use `float`. GBD-PCG supports `float` and `double`. |
| Robot | Fixed-base KUKA iiwa14: 14 states, 7 controls (`tools/iiwa14.urdf`). |
| Example tasks | Figure-eight end-effector tracking. ICRA 2024 five-goal pick-and-place circuit, horizons 32 to 512. |
| Default build profile | Horizon 64, one SQP step, PCG cap 200, relative tolerance 1e-4, rho 0.01. |

## Quickstart

Source: `README.md`, section "Quickstart". Run all commands from the repository root.
Step 1 changes the clone, because it fills the four submodule directories.
Replace `sm_120` with the compute capability of your GPU.

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/MPCGPU
git submodule update --init --recursive
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
make build_qdldl
make ARCH=sm_120 examples
mkdir -p tmp/results
LD_LIBRARY_PATH="$PWD/qdldl/build/out:${LD_LIBRARY_PATH:-}" ./examples/pcg.exe
LD_LIBRARY_PATH="$PWD/qdldl/build/out:${LD_LIBRARY_PATH:-}" ./examples/qdldl.exe
```

Output: each demo prints one line `RESULT offsets=... mean=... max=... final=...` (source: `tools/validate_track.cu`).
The values are L2 end-effector position errors in meters.

ICRA 2024 pick-and-place task (source: `README.md` and `docs/icra-replication.md`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/MPCGPU
make icra ARCH=sm_120 BACKEND=pcg KNOT_POINTS=64
```

Output: `tmp/icra/pcg-N64/` holds `summary.json`, `samples.csv`, `updates.csv`, `report.json` and `trajectory.svg`.

Validation (source: `README.md`, section "Validation and configuration"):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/MPCGPU
.venv/bin/python -m pytest test/test_host.py -q
tools/run_gates.sh
make check-codegen
```

Output: the first command runs host tests without a GPU. The second command runs the GPU correctness gates.
This digest did not build MPCGPU, because the submodules are empty and the build changes the clone.

## How It Connects to Robot Practice

| Layer of the autonomy stack | MPCGPU part | Use |
|---|---|---|
| Trajectory optimization | `include/common/sqp.cuh` | SQP over states and controls at each knot point. One KKT block per knot point. |
| Rigid-body dynamics | `include/dynamics/iiwa/grid.cuh` | GRiD generates the dynamics, the derivatives and the end-effector kinematics from the URDF. |
| Linear solver | GBD-PCG, `include/pcg/linsys_setup.cuh` | Block-tridiagonal Schur system. The PCG kernel launches one CUDA block per knot point. |
| CPU baseline | `include/qdldl/` | Sparse LDL solve of the same Schur system for comparison. |
| Real-time iteration | `-DSQP_MAX_ITER=1`, `just_shift` in `mpcsim.cuh` | One SQP step per control tick, with a shifted warm start. |
| MPC on embedded hardware | not found in repo | The docs name the RTX 5090 host only. GLASS holds the Jetson tables. |
| Link to reinforcement learning | not found in repo | No Python solver binding and no batching. `README.md` points to GATO for batched solves. |
| Hardware deployment | not found in repo | The examples simulate the robot with 500 Hz control. No robot driver exists. |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| All four submodules are empty in this clone. | Run `git submodule update --init --recursive` before any build. |
| The system `python3` on this node is 3.9.25. The README requires 3.11+. | Create `.venv` with a 3.11+ interpreter, for example from pixi. |
| `ARCH` defaults to `sm_120`. | Read the value with `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`. A V100 gives `7.0`, thus `sm_70`. |
| `nvcc` is not on the default `PATH` of this node. | Pass `NVCC=/software/cuda/cuda-12.8/bin/nvcc` to `make`. |
| A build on `sm_70`, `sm_89` or `sm_90` has no evidence in the repo. | Run `tools/run_gates.sh` first on each GPU type. |
| The PCG kernel needs all blocks resident at the same time (cooperative launch). | Use one GPU per job with no other process. `docs/api.md` states that GBD-PCG rejects insufficient cooperative capacity. |
| The PCG exit test uses `eta`, a preconditioned recurrence norm. It is not the true residual. | Compute the true residual before you accept a solution on a new problem. |
| The EE-position cost alone gives a rank-deficient state Hessian (`settings.cuh`). PCG can break down. | Keep the builder flags, or set a small `Q_COST`. |
| The ICRA protocol disables joint limits. Trials exceed URDF velocity limits by factors of 4.18 to 6.67. | Do not send these trajectories to hardware. Add limit costs first. |
| The correctness profile disables all timers. | Use `tools/timing.py` with `MPCGPU_QUIET_WINDOW=1` on an idle node for timing. |
| The SQP time budget is soft. Pending GPU work still finishes. | Add your own deadline policy and fallback controller. |
| `SqpWorkspace` is not thread-safe. | Use one workspace per caller, back end, dimension set and CUDA device. |
| Horizon and state size are compile-time constants. | Rebuild with `KNOT_POINTS=` for each horizon. |
| Only iiwa14 has support. | For a new robot, regenerate `grid.cuh` with `make regen` and write a new plant. The repo gives no guide for this. |
| `docs/development.md` uses `systemd-run` with a 36 GiB cap for builds. | On Slurm, request up to 36 GB of memory for the compile job. Lower values have no evidence here. |
