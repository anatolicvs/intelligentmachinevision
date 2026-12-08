#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
# imv-gpu: rtx  # the RTX renderer of Isaac Sim needs RT cores (L40S, RTX 6000, A6000)
#SBATCH --job-name=physical_ai_isaacsim_smoke
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Headless smoke test of the official Isaac Sim image (stretch item S2 of physical_ai/): start Isaac Sim without a
# window, drop a cube with PhysX, save one camera image. README: physical_ai/stretch/s2_isaac_sim_image/README.md.
#
# Isaac Sim starts only after YOU accept the NVIDIA Isaac Sim Additional Software and Materials License. This script
# never accepts it for you: without ACCEPT_EULA=Y from your command line it runs at most the preflight check.
# Submit from the repository root:
#
#   tools/submit.sh --export=ALL,PREFLIGHT=1 slurms/physical_ai_isaacsim_smoke.sh    # GPU node check, no Isaac Sim
#   tools/submit.sh --export=ALL,ACCEPT_EULA=Y slurms/physical_ai_isaacsim_smoke.sh  # the smoke test
#
# Variables:
#   ACCEPT_EULA   Y: you accept the license above. The image entry point asks for the same variable.
#   PREFLIGHT     1: check the GPU, the driver and the driver libraries in a container, then stop. No Isaac Sim.
#   SIF           the Isaac Sim image. Default: $IMV_DATA/containers/isaac-sim_6.2.0.sif
#   BASE_SIF      the Ubuntu base image for PREFLIGHT. Default: $IMV_DATA/containers/ubuntu_noble-20251013.sif
#   RUN_ROOT      caches, Kit data and outputs. Default: $IMV_DATA/physical_ai/isaacsim
#   MIN_DRIVER    lowest driver version. Default 570.169, the MIN_DRIVER_VERSION of the 6.2.0 image.
#   SMOKE_TIMEOUT time limit of the Isaac Sim process. Default 45m.
# Output: $RUN_ROOT/run_<job>/out/{smoke.json,smoke_rgb.png}, copied to physical_ai/stretch/s2_isaac_sim_image/results/.
# Data collection: the job writes privacy.toml with every consent set to false, and it never sets PRIVACY_CONSENT.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
HERE=$REPO/physical_ai/stretch/s2_isaac_sim_image
PREFLIGHT=${PREFLIGHT:-0}
SIF=${SIF:-$IMV_DATA/containers/isaac-sim_6.2.0.sif}
BASE_SIF=${BASE_SIF:-$IMV_DATA/containers/ubuntu_noble-20251013.sif}
RUN_ROOT=${RUN_ROOT:-$IMV_DATA/physical_ai/isaacsim}
MIN_DRIVER=${MIN_DRIVER:-570.169}
LICENSE_URL=https://www.nvidia.com/en-us/agreements/enterprise-software/
LICENSE_URL+=isaac-sim-additional-software-and-materials-license/
# Driver libraries of the RTX renderer (Vulkan, ray tracing, OptiX). singularity --nv binds them from the host.
LIBS=(libGLX_nvidia.so.0 libEGL_nvidia.so.0 libnvidia-glcore.so libnvidia-glvkspirv.so libnvidia-rtcore.so
      libnvoptix.so.1 libnvidia-gpucomp.so)
tag="[isaacsim_smoke]"

if [[ "$PREFLIGHT" != "1" && "${ACCEPT_EULA:-}" != "Y" ]]; then
    echo "$tag Isaac Sim starts only after you accept the NVIDIA Isaac Sim license (Additional Software" >&2
    echo "$tag and Materials License):" >&2
    echo "$tag $LICENSE_URL" >&2
    echo "$tag Read it. To accept it, submit again with --export=ALL,ACCEPT_EULA=Y. This script never sets it." >&2
    exit 3
fi

echo "$tag job ${SLURM_JOB_ID:-local}, preflight $PREFLIGHT, $(singularity --version)"
mkdir -p "$RUN_ROOT/home"
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv || exit 5
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | tr -d ' ')
driver_ok=0
[[ $(printf '%s\n%s\n' "$MIN_DRIVER" "$driver" | sort -V | head -n 1) == "$MIN_DRIVER" ]] && driver_ok=1
echo "$tag gpu '$gpu', driver $driver, image minimum $MIN_DRIVER, driver_ok $driver_ok"

ok=$driver_ok
host_libs=$(ldconfig -p)   # read once: "ldconfig -p | grep -q" fails under pipefail when grep stops early
for lib in "${LIBS[@]}"; do
    if grep -q "$lib" <<<"$host_libs"; then echo "$tag host has $lib"; else echo "$tag host MISSING $lib"; ok=0; fi
done

# The container sees the GPU and the driver libraries with the flags of the smoke run.
probe_sif=$BASE_SIF
[[ "$PREFLIGHT" != "1" ]] && probe_sif=$SIF
if [[ ! -f "$probe_sif" ]]; then
    echo "$tag no image $probe_sif" >&2
    exit 4
fi
probe='nvidia-smi -L >&2; ls /.singularity.d/libs; head -n 2 /etc/os-release >&2; ldd --version | head -n 1 >&2'
bound=$(singularity exec --nv --cleanenv --home "$RUN_ROOT/home" "$probe_sif" sh -c "$probe")
[[ $? -eq 0 ]] || ok=0
for lib in "${LIBS[@]}"; do
    if grep -q "^${lib}" <<<"$bound"; then echo "$tag container has $lib"
    else echo "$tag container MISSING $lib"; ok=0; fi
done
echo "$tag preflight ok $ok"
if [[ "$PREFLIGHT" == "1" ]]; then
    [[ $ok -eq 1 ]] && exit 0
    exit 6
fi
[[ $ok -eq 1 ]] || { echo "$tag preflight failed: the smoke test does not start" >&2; exit 6; }

# The smoke test. Kit writes data, logs and caches below RUN_ROOT; the image stays read-only.
RUN=$RUN_ROOT/run_${SLURM_JOB_ID:-local}
mkdir -p "$RUN/out" "$RUN_ROOT/home/.nvidia-omniverse/config" "$RUN_ROOT/portable" "$RUN_ROOT/kitcache"
printf '[privacy]\nperformance = false\npersonalization = false\nusage = false\n' \
    > "$RUN_ROOT/home/.nvidia-omniverse/config/privacy.toml"
cd "$RUN" || exit 7
start=$(date +%s)
timeout --kill-after=60 "${SMOKE_TIMEOUT:-45m}" singularity exec --nv --cleanenv --writable-tmpfs \
    --home "$RUN_ROOT/home" \
    --bind "$RUN_ROOT/kitcache:/isaac-sim/kit/cache" --bind "$RUN_ROOT/portable" --bind "$RUN" \
    --bind "$REPO:$REPO:ro" \
    --env "ACCEPT_EULA=$ACCEPT_EULA" --env PYTHONDONTWRITEBYTECODE=1 \
    --env "SLURM_JOB_ID=${SLURM_JOB_ID:-}" --env "SMOKE_GPU=$gpu" --env "SMOKE_DRIVER=$driver" \
    --env "SMOKE_IMAGE=$(basename "$SIF")" \
    ${CUDA_VISIBLE_DEVICES:+--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"} \
    "$SIF" bash -c '/isaac-sim/license.sh && /isaac-sim/privacy.sh && exec /isaac-sim/python.sh "$@"' smoke \
    "$HERE/smoke.py" --out "$RUN/out" --portable-root "$RUN_ROOT/portable"
status=$?
echo "$tag Isaac Sim process: exit status $status after $(( $(date +%s) - start )) s"

if [[ -f "$RUN/out/smoke.json" ]]; then
    mkdir -p "$HERE/results"
    cp "$RUN/out/smoke.json" "$HERE/results/smoke.json"
    [[ -f "$RUN/out/smoke_rgb.png" ]] && cp "$RUN/out/smoke_rgb.png" "$HERE/results/smoke_rgb.png"
    echo "$tag results copied to physical_ai/stretch/s2_isaac_sim_image/results/"
fi
if [[ $status -ne 0 ]]; then
    log=$(find "$RUN_ROOT/portable" -name 'kit_*.log' -newer "$RUN/out" 2>/dev/null | sort | tail -n 1)
    [[ -n "$log" ]] && { echo "$tag last lines of the Kit log:"; tail -n 60 "$log"; }
fi
exit $status
