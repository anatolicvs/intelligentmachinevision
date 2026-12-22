# Stretch item S2: the official Isaac Sim image as a Singularity image

## Overview

This folder prepares the official Isaac Sim 6.2 container image of NVIDIA for a Slurm cluster without Docker.
Singularity pulls the image from NGC (`nvcr.io/nvidia/isaac-sim`). A pull needs no build and no fakeroot.
A headless smoke test then creates a stage, drops a cube, steps the physics and saves one camera image.
The 16 lessons of [`physical_ai/`](../../README.md) do not need this item.

The image comes under the [NVIDIA Isaac Sim Additional Software and Materials License](https://www.nvidia.com/en-us/agreements/enterprise-software/isaac-sim-additional-software-and-materials-license/).
The NGC page of the image says that pulling and using the container accepts it.
So both Slurm jobs stop before the pull or the start of Isaac Sim unless you give `ACCEPT_EULA=Y` yourself.
No file of this item sets it.

| Part | State | Evidence |
|---|---|---|
| Image facts from the registry, without a pull | done | `results/image_meta.json` |
| OS and glibc of the image base, measured in the identical public Ubuntu layer | done | `results/image_meta.json`, key `base` |
| Scene, pass rules and PNG writer, tested against OpenUSD, Pillow and closed forms | done | `tests/`, 13 passed |
| The same USD scene in a second physics engine (Newton) | done | `results/newton_drop.json` |
| Network access to `nvcr.io` from a CPU node | done | Slurm job 26041589 |
| GPU, driver and driver libraries in a container on an RTX node | done | Slurm job 26041718 |
| Pull of the image | done: 10.6 GB SIF, `/isaac-sim` made readable without root | `slurms/physical_ai_isaacsim_pull.sh`, Slurm 26192190 |
| Smoke test in Isaac Sim | passed: 6 of 6 rules, 31 s | `slurms/physical_ai_isaacsim_smoke.sh`, Slurm 26192562 |

<p align="center">
  <img src="assets/flow_pai-s2-isaac-image.png" alt="inspect_meta.py reads the registry facts without a pull. Then you read the license and decide. If you do not accept it, stop: nothing is pulled and nothing runs. If you accept, the pull job with ACCEPT_EULA=Y writes image.sif and an inspection log, and the smoke job with ACCEPT_EULA=Y runs license.sh, then python.sh smoke.py on a GPU. It writes results/smoke.json and smoke_rgb.png. newton_drop.py runs the same USD scene in Newton, and the two drop curves are compared." width="920">
</p>

*Read the top row from left to right; a no at the license gate stops everything, and the Newton drop joins at the comparison.*

### What the license covers

Summary in our words of the license text (version of June 9, 2025, read on 2026-11-30). Read the full text.

| Topic | Content |
|---|---|
| Scope | NVIDIA Omniverse Kit and the other NVIDIA software and materials in the image. |
| Acceptance | Use of the software accepts the license. The NGC page names pulling and using the container. |
| Grant | Install and use copies on systems with NVIDIA GPUs. Limited, revocable, not transferable. |
| Kit | Use of Kit apart from Isaac Sim or Isaac Lab is outside the license. |
| Distribution | No selling, renting, sublicensing or distribution. Never publish or share the `.sif` file. |
| Binaries | No reverse engineering, no decompiling, no modification, no derivative works. |
| Users | Employees, contractors and, at educational institutions, enrolled students may use it internally. |
| Updates | NVIDIA can change the software. Continued use accepts the changes. |
| Feedback | Feedback gives NVIDIA a perpetual, free license to use it. |
| End | Either party can end the license with 30 days notice. Then you delete the software. |
| Liability | No warranty. The liability of NVIDIA has a cap of 5 US dollars. You indemnify NVIDIA for your products. |
| Critical use | Not for mission-critical systems; the text names medical and automotive examples. |
| Law | Laws of the United States and Delaware; courts in Santa Clara County, California. |
| Data collection | A separate opt-in: `PRIVACY_CONSENT=Y`. The smoke job never sets it and writes a privacy file with every consent false. |

## Core Architecture

| File | Role |
|---|---|
| `scene.py` | The scene in pure OpenUSD: a 0.1 m cube 1 m above a ground box, a dome light, one camera. |
| `checks.py` | The pass rules (free fall, rest, image) and a PNG writer. NumPy and the standard library only. |
| `smoke.py` | The smoke test. It runs only inside the image, through `/isaac-sim/python.sh`. |
| `newton_drop.py` | The same USD scene in Newton on the CPU. It writes `results/newton_drop.json`. |
| `inspect_meta.py` | Registry facts without a pull. It writes `results/image_meta.json`. |
| `tests/test_s2_isaac_sim_image.py` | Tests of the scene, the rules, the PNG writer and the Newton drop. |
| `../../../slurms/physical_ai_isaacsim_pull.sh` | CPU job: network check, or pull and inspection of the image. |
| `../../../slurms/physical_ai_isaacsim_smoke.sh` | GPU job (class `rtx`): preflight, or the smoke test. |

### The image

Facts from `results/image_meta.json` (registry metadata, read on 2026-11-30).

| Fact | Tag 6.2.0 | Key |
|---|---|---|
| amd64 manifest digest | `sha256:bcb96e0b87c2...` | `tags.6.2.0.amd64_manifest_digest` |
| Build date | 2026-10-08 | `tags.6.2.0.created` |
| Layers, compressed size | 19 layers, 10.65 GB | `tags.6.2.0.layers`, `compressed_bytes` |
| Largest layer (the Isaac Sim tree) | 10.53 GB | `tags.6.2.0.largest_layer_bytes` |
| Base layer | identical to `ubuntu:noble-20251013` on Docker Hub | `base.same_layer_digest` |
| OS of the base | Ubuntu 24.04.3 LTS | `base.inside.os` |
| glibc of the base | 2.39 (the cluster nodes have 2.34) | `base.inside.glibc`, `host_glibc` |
| User, working folder | `isaac-sim`, `/isaac-sim` | `tags.6.2.0.user`, `workdir` |
| Entry point | `/isaac-sim/runheadless.sh` | `tags.6.2.0.entrypoint` |
| Lowest driver | 570.169 | `tags.6.2.0.env.MIN_DRIVER_VERSION` |
| Vulkan driver file | `/etc/vulkan/icd.d/nvidia_icd.json` | `tags.6.2.0.env.VK_DRIVER_FILES` |
| EULA variable in the image environment | none | `tags.6.2.0.env_names_with_eula` |

Tag 6.2.0.1 is newer (built 2026-10-14). Its Isaac Sim layer differs from 6.2.0. Its base layer is the same.
The apt layer of the image can update the glibc package revision. The pull job prints the glibc of the image itself.

### How the image starts

The Apache-2.0 source of Isaac Sim (tag `v6.2.0`, [github.com/isaac-sim/IsaacSim](https://github.com/isaac-sim/IsaacSim)) holds the image recipe.
Its `tools/docker/Dockerfile` gives the same build steps as the image history (compared on 2026-11-30).

| Step | File in the source | Behavior |
|---|---|---|
| Entry point | `tools/docker/data/runheadless.sh` | Runs `license.sh`, then `privacy.sh`, then the WebRTC streaming app. |
| License gate | `tools/docker/data/license.sh` | Stops with exit status 1 when `ACCEPT_EULA` is empty. Any other value passes. |
| Privacy notice | `tools/docker/data/privacy.sh` | Prints the data collection notice. Collection needs `PRIVACY_CONSENT`. |
| Python launcher | `source/scripts/python/linux-x86_64/python.sh` | Sets the Kit paths and runs `kit/python/bin/python3`. It has no license gate. |

`singularity exec` skips the entry point, so `python.sh` alone would start Isaac Sim without the gate.
The smoke job closes that gap. It stops without `ACCEPT_EULA=Y`, and it runs `license.sh` before `python.sh`.

### The smoke test

| Step | Code | Detail |
|---|---|---|
| Start | `SimulationApp` | No window, `RaytracedLighting`, one GPU, no crash reporter. |
| Kit folders | `--portable-root` | Kit writes data, logs and caches below `$IMV_DATA/physical_ai/isaacsim`. |
| Scene | `scene.build` | Z up, meters, gravity 9.81 m/s². PhysX on the CPU, step 1/60 s. |
| Drop | timeline play, `app.update()` | One sample (simulation time, cube height) after each update, until 2 s. |
| Image | Replicator | One render product on the scene camera, the `rgb` annotator, 640 x 480 pixels. |
| Rules | `checks.evaluate` | Six rules. `smoke.json` records each value and each rule. |

The free-fall rule tests the acceleration of the cube, step by step, before the contact.
Explicit and semi-implicit Euler steps both give a second difference of exactly -g h² for samples h apart.
The rule does not depend on the start of the fall, and that matters in Isaac Sim.
The cube can move 3 steps while `smoke.py` sets up its pose reader. The physics view then resets its velocity, and the fall starts again from 0.981 m.
A closed form from 1 m rejects this correct physics. The second difference accepts it.

```math
\left|\,\textcolor{#168874}{\frac{z_{k-1} - 2\,z_k + z_{k+1}}{h^2}} + \textcolor{#3078db}{g}\,\right| \;\le\; \textcolor{#bd601c}{0.02\,g}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{z_k} &\quad \textcolor{#168874}{\textbf{sample}\text{: cube center height, samples } h \text{ apart}}
\\ \textcolor{#3078db}{g} &\quad \textcolor{#3078db}{\textbf{gravity}\text{: } 9.81\text{ m/s}^2}
\\ \textcolor{#bd601c}{0.02\,g} &\quad \textcolor{#bd601c}{\textbf{bound}\text{: 2 \\% of } g\text{ for each triple of samples}}
\end{aligned}
```

| Rule | Passes when |
|---|---|
| `free_fall` | The formula above holds for each sample before 0.8 of the contact time. |
| `fell` | The final height is below the middle of the drop. |
| `above_ground` | The final height is above 0, the ground top. |
| `near_rest` | The final height is within half a cube edge of 0.05 m. |
| `image_not_uniform` | The image has more than one brightness value. |
| `cube_red` | At the cube pixel, R - max(G, B) exceeds the ground value by 32 levels. |

Measured in Slurm 26192562 (RTX PRO 6000 Blackwell, `results/smoke.json`): 20 triples, mean acceleration -9.8100 m/s², largest deviation 0.0002 m/s².
App start 28.4 s, drop 0.45 s, image capture 0.29 s. The cube rests at 0.0500 m.

## Prerequisites

| Item | Value | Source |
|---|---|---|
| Container tool | singularity-ce 4.5.1 | Slurm job 26041589 |
| Pull without fakeroot | `singularity pull docker://` made the Ubuntu base image without fakeroot | `results/image_meta.json`, key `base.inside` |
| Registry access | A CPU node reaches `nvcr.io` (HTTP 200 for the manifest) | Slurm job 26041589 |
| GPU node | RT cores and a driver of 570.169 or newer | `MIN_DRIVER_VERSION` |
| pixi environments | `pora` (pull job), `newton` (tests, Newton drop) | `pixi.toml` |
| Data folder | `$IMV_DATA` (default `~/imv_data`) | `tools/env.sh` |
| License decision | Yours. Read the license first. | NGC page of the image |

## Quickstart

Run these commands from the repository root. They need no license, and they start no Isaac Sim.

```bash
pixi run --frozen -e newton python -m pytest -q -p no:cacheprovider physical_ai/stretch/s2_isaac_sim_image/tests
pixi run --frozen -e newton python physical_ai/stretch/s2_isaac_sim_image/newton_drop.py
pixi run --frozen -e pora python physical_ai/stretch/s2_isaac_sim_image/inspect_meta.py
tools/submit.sh --export=ALL,CHECK=1 slurms/physical_ai_isaacsim_pull.sh
tools/submit.sh --export=ALL,PREFLIGHT=1 slurms/physical_ai_isaacsim_smoke.sh
```

The preflight needs the public Ubuntu base image. Pull it once (no NVIDIA software in it):

```bash
source tools/env.sh
singularity pull "$IMV_DATA/containers/ubuntu_noble-20251013.sif" \
    docker://ubuntu@sha256:4fdf0125919d24aec972544669dcd7d6a26a8ad7e6561c73d5549bd6db258ac2
```

After you read and accept the license, pull the image and run the smoke test in one chain:

```bash
pull=$(tools/submit.sh --parsable --export=ALL,ACCEPT_EULA=Y slurms/physical_ai_isaacsim_pull.sh)
tools/submit.sh --dependency=afterok:"$pull" --export=ALL,ACCEPT_EULA=Y slurms/physical_ai_isaacsim_smoke.sh
```

## API/Interface

### `scene.py`

| Name | Meaning |
|---|---|
| `Spec` | Frozen parameters: cube edge 0.1 m, start height 1 m, gravity 9.81, camera, image size, colors. |
| `PATHS` | Prim paths: `/World/Cube`, `/World/Ground`, `/World/Camera` and others. |
| `build(stage, spec)` | Authors the scene on an empty stage. |
| `look_at(eye, target, up)` | Camera-to-world matrix of a USD camera (local -Z looks forward). |
| `pixel(point, cam_to_world, spec)` | Pinhole projection to (column, row). Row 0 is the top row. |
| `free_fall_height(t, spec)`, `contact_time(spec)` | Closed forms of the drop. |

### `checks.py`

| Name | Meaning |
|---|---|
| `free_fall(samples, spec, dt)` | Rule `free_fall` with its largest error and its bound. |
| `rest(final_z, spec)` | Rules `fell`, `above_ground` and `near_rest`. |
| `image(img, cube_px, ground_px)` | Rules `image_not_uniform` and `cube_red`, with the patch colors. |
| `evaluate(...)` | All rules; `passed` is true only when each rule holds. |
| `write_png(path, image)` | 8-bit RGB or RGBA PNG writer (standard library `zlib`). |

### Slurm variables

| Job | Variable | Default | Meaning |
|---|---|---|---|
| pull | `ACCEPT_EULA` | unset | `Y`: you accept the license. Without it, only `CHECK=1` runs. |
| pull | `CHECK` | 0 | 1: registry access and free space only, then stop. |
| pull | `TAG`, `DIGEST` | 6.2.0, from `results/image_meta.json` | The image to pull, pinned by digest. |
| pull | `OUT`, `KEEP_CACHE` | `$IMV_DATA/containers/isaac-sim_6.2.0.sif`, 0 | Image file; keep the layer cache. |
| smoke | `ACCEPT_EULA` | unset | `Y`: you accept the license. Without it, only `PREFLIGHT=1` runs. |
| smoke | `PREFLIGHT` | 0 | 1: GPU, driver and driver libraries in the Ubuntu base image, then stop. |
| smoke | `SIF`, `BASE_SIF` | `$IMV_DATA/containers/...` | The Isaac Sim image and the Ubuntu base image. |
| smoke | `RUN_ROOT`, `SMOKE_TIMEOUT` | `$IMV_DATA/physical_ai/isaacsim`, 45m | Kit folders and outputs; time limit. |

The smoke job copies `smoke.json` and `smoke_rgb.png` to `results/`. Review both files before a commit.

## Verification

| Check | Command or job | Result |
|---|---|---|
| Tests | `pixi run --frozen -e newton python -m pytest -q physical_ai/stretch/s2_isaac_sim_image/tests` | 13 passed (2026-12-09) |
| Newton free fall | `newton_drop.py`, key `free_fall` | Largest error 2.86 mm, bound 8.68 mm |
| Newton rest height | `newton_drop.py`, key `rest.z_m` | 0.049997 m, target 0.05 m |
| Newton against the exact discrete free fall | `newton_drop.py`, key `discrete_free_fall.max_dev_m` | 7.9e-7 m |
| The same bound as a test | `test_newton_drop_of_the_same_usd_scene_passes_the_rules` | Below 1e-5 m: passed |
| Registry access from a CPU node | Slurm job 26041589 (`CHECK=1`) | HTTP 200 |
| Job chain of the Quickstart (`--parsable`, `--dependency=afterok`) | Slurm jobs 26041869 and 26041870 (`CHECK=1`) | Both HTTP 200, the second after the first |
| Preflight on an RTX node | Slurm job 26041718 (`PREFLIGHT=1`) | `preflight ok 1`; see the next table |

| Preflight fact | Value |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition, compute capability 12.0 |
| Driver | 595.91.07, newer than 570.169 |
| Driver libraries on the host and in the container | All 7 present: GLX, EGL, GL core, Vulkan SPIR-V, RT core, OptiX, GPU compiler |
| GPU in the container | `nvidia-smi -L` lists the GPU with `--nv --cleanenv` |
| OS and glibc in the Ubuntu base image | Ubuntu 24.04.3 LTS, glibc 2.39 |

The pull and smoke jobs above accepted the Isaac Sim license on 2026-12-09 with `ACCEPT_EULA=Y` on the submit line.
