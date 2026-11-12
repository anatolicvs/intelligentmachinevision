# TinySDP

## Overview

TinySDP is a C++ ADMM solver for MPC problems with small semidefinite (PSD) relaxations for obstacle avoidance.
It extends TinyMPC. The A2R Lab maintains it, with authors from Columbia, MIT, Dartmouth and EPFL.
Upstream URL: `https://github.com/A2R-Lab/TinySDP.git` (clone at commit `3acf0f9`, 2026-09-09).
License: MIT (`LICENSE`). `THIRD_PARTY_NOTICES.md` holds the MIT notice of the imported TinyMPC code.
Paper: Mahajan et al., "TinySDP: Real Time Semidefinite Optimization for Certifiable and Agile Edge Robotics", RSS 2026, arXiv:2605.13748.
`README.md` reports 25 Hz onboard operation on a Crazyflie 2.1 Brushless.

## Core Architecture

```mermaid
flowchart TD
    A["Base model: Ad, Bd<br/>nx0 states, nu0 inputs"] --> B["tiny_build_lifted_from_base<br/>lifted state = [x; vec(x x')]"]
    B --> C["tiny_setup<br/>cache Kinf, Pinf (infinite-horizon Riccati)"]
    C --> D["tiny_enable_psd(nx0, nu0, rho_psd)"]
    D --> E["update_linear_cost"]
    E --> F["backward_pass_grad<br/>(Riccati with cached gains)"]
    F --> G["forward_pass (rollout)"]
    G --> H["update_slack<br/>project on bounds, cones, half-spaces"]
    H --> I["update_psd_slack<br/>per stage: eigendecomposition,<br/>clip eigenvalues, PSD projection"]
    I --> J["update_dual + update_psd_dual"]
    J --> K{"termination_condition<br/>or max_iter?"}
    K -->|no| E
    K -->|yes| L["Solution x, u"]
    L --> M["Demo: rank-1 certificate check<br/>(trace_gap, eta_min)"]
    M --> N["Apply first input, replan"]
    N --> E
```

| Directory | Role |
|---|---|
| `include/solver/` | Public headers: `tiny_api.hpp` (setup and setters), `admm.hpp`, `types.hpp` (structs), `psd_support.hpp` (lifting, `svec`/`smat`, PSD and per-stage constraint helpers). |
| `src/solver/` | `admm.cpp` (739 lines, the ADMM loop) and `tiny_api.cpp` (542 lines, setup and cache). |
| `examples/` | `ushape_demo.cpp` (2D) and `dynamic_3d_demo.cpp` (3D, compiled two times with a different scenario). |
| `scripts/` | `plot_examples.py`: reads the CSV outputs and writes PNG plots. |
| `assets/` | README animation. |

## Key Facts

| Item | Value |
|---|---|
| Problem solved | Obstacle-aware linear MPC with a per-stage PSD relaxation, small enough for a microcontroller. |
| Algorithm | ADMM on a lifted LQR problem (TinyMPC structure) with a PSD cone projection per stage. |
| Solver step 1 | `update_linear_cost`: add references, slack variables and dual variables to the linear cost. |
| Solver step 2 | `backward_pass_grad`: Riccati recursion for the linear terms with cached `Kinf`, `Pinf`. |
| Solver step 3 | `forward_pass`: roll out the lifted dynamics. |
| Solver step 4 | `update_slack`: project on box bounds, second-order cones and linear half-spaces. |
| Solver step 5 | `update_psd_slack`: build the moment block of size `1 + nx0 + nu0`, then clip the eigenvalues at `1e-12`. |
| Solver step 6 | `update_dual`, `update_psd_dual` (PSD dual gain `gamma_psd = 0.2`). |
| Solver step 7 | Optional OSQP-style adaptive `rho` each 25 iterations (the demos set `adaptive_rho = 0`). Then the residual test. |
| Lifted dimensions | State: `nx0 + nx0^2`. Input: `nu0 + 2*nx0*nu0 + nu0^2`. |
| Language | C++17. `tinytype` is `double`. Python for plots. |
| Build system | CMake 3.15+. Target `solver` is a static library. |
| Dependencies | Eigen 3 (system install, not vendored). Matplotlib for `scripts/plot_examples.py`. Versions: not found in repo. |
| GPU need | None. The code is CPU-only. |
| Example systems | 2D double integrator (`NX0=4`, `NU0=2`, `N=45`) with a U-shape obstacle made of disks. 3D double integrator (`NX0=6`, `NU0=3`, `N=10`) with sphere obstacles. |
| Robots | Crazyflie 2.1 Brushless in the README. Firmware and onboard code: not found in repo. |
| Tests and CI | not found in repo. |
| Submodules | None. No `.gitmodules` file. |

## Quickstart

Source: `README.md`, section "Quick Start". The commands below use an out-of-tree build directory.
This digest ran the build and `ushape_demo` on this node: GCC 11.5.0, CMake 3.31.8, Eigen 3.4.0 from `/usr/include/eigen3`.

```bash
SRC=/data/dust/user/oezkanay/src/ethz-course-2026/third_party/TinySDP
BUILD=$HOME/tinysdp-build
export TINYSDP_OUTPUT_DIR=$HOME/tinysdp-outputs
cmake -S $SRC -B $BUILD
cmake --build $BUILD
$BUILD/examples/ushape_demo
$BUILD/examples/sweeping_gate_3d_demo
$BUILD/examples/rising_gate_3d_demo
```

Output of `ushape_demo`, measured here (run time 41 s, exit status 0):

- Three CSV files: `tinysdp_ushape_plan_log_inside.csv`, `tinysdp_ushape_tracking_inside.csv`, `tinysdp_ushape_certificate_inside.csv`.
- Console summary: `Goal reached at step 13`, `Closed-loop min signed distance: 0.16648`, `All steps certified: YES`.

This digest did not run the two 3D demos.
Their source writes `*_tracking.csv`, `*_spheres.csv`, `*_plan_log.csv`, `*_certificate.csv` and `summary.csv`.

Other start positions (source: `README.md`):

```bash
BUILD=$HOME/tinysdp-build
$BUILD/examples/ushape_demo --start edge_up
$BUILD/examples/ushape_demo --start outside_center
```

Plots (source: `README.md`, options from the same section):

```bash
SRC=/data/dust/user/oezkanay/src/ethz-course-2026/third_party/TinySDP
python3 $SRC/scripts/plot_examples.py --input-dir $HOME/tinysdp-outputs --output-dir $HOME/tinysdp-outputs/plots
```

Output: one trajectory PNG per CSV set. This digest did not run the plot script.

## How It Connects to Robot Practice

| Layer of the autonomy stack | TinySDP part | Use |
|---|---|---|
| Trajectory optimization | Lifted LQR + ADMM | The lifted state holds `vec(x x')`. The non-convex condition `\|p - o\|^2 >= r^2` becomes linear in that state. |
| Safety certificate | `trace_gap`, `eta_min` in the demos | The demo logs both values per step and marks the step as certified. It stops on a non-rank-1 tracker result. |
| MPC on embedded hardware | `tiny_precompute_and_set_cache` | The setup caches `Kinf`, `Pinf`, `Quu_inv`. The backward and forward passes use matrix-vector products only. |
| Planner and tracker split | `solver_psd` and `solver_track` in both demos | The PSD solver plans. A second solver tracks the plan between replans. |
| Obstacle model | `tiny_set_lifted_disks`, `tiny_set_lifted_spheres`, `tiny_set_lifted_spheres_per_stage` | A disk or sphere exclusion becomes one linear row in the lifted state. The per-stage form moves the obstacle along the horizon. |
| Comparison baselines | README table | TinyMPC-LIN, TinyMPC-HOCBF and RPCBF. Their code: not found in repo. |
| Link to reinforcement learning | not found in repo | A possible use is a safety filter below a learned policy. The repo has no such example. |
| Link to GPU solvers | not found in repo | TinySDP does not use GLASS or CUDA. |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| README names "static-memory embedded implementation". This code uses dynamic Eigen matrices (`tinyMatrix`). | Treat this repo as the desktop reference. Port to fixed-size types before you use it on a microcontroller. |
| `update_psd_slack` allocates matrices and runs `SelfAdjointEigenSolver` for each stage in each iteration. | Expect the eigendecomposition to dominate the run time. Keep `nx0 + nu0` small. |
| The lifted dimensions grow with the square of `nx0`. `NX0=6`, `NU0=3` gives 42 states and 48 inputs. | Use reduced models (point mass, double integrator). A full quadrotor state is expensive. |
| Each start preset in `ushape_demo.cpp` has its own `rho_psd` value (0.96 to 2.09). | Sweep `rho_psd` for a new scenario. Check the certificate CSV. |
| The solver prints to `std::cout` in each solve (`Solver converged in ...`). | Redirect the output to a file in batch jobs. |
| The eigensolver failure path halves `rho_psd` and continues. | Search the log for `eigensolve FAILED` after each run. |
| Default CSV directory is `outputs/` in the current directory. | Set `TINYSDP_OUTPUT_DIR` to an absolute path. |
| `CMakeLists.txt` sets no build type. | Add `-DCMAKE_BUILD_TYPE=Release` to the configure step for speed tests. This digest used the default. |
| The demos model a double integrator, not the Crazyflie attitude dynamics. | Add your own low-level controller below the planned accelerations. |
| The README names three demos. Two of them come from one source file with `TINYSDP_SCENARIO_SLUG`. | Read `examples/CMakeLists.txt` to find the scenario of each binary. |
