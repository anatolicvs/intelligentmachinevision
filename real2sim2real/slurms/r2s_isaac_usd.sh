#!/bin/bash
#SBATCH --time=0-01:30:00
#SBATCH --nodes=1
# GPU: the RTX renderer of Isaac Sim needs RT cores (L40S, RTX 6000, A6000)
#SBATCH --job-name=r2s_isaac_usd
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Isaac Sim check of the export.isaac_usd stage of one scene (real2sim2real/README.md, "Export to Isaac Sim").
# 1. Isaac Sim 6.2 loads simulation_isaac_usd/scene.usda headless, once for each splat variant (ParticleField,
#    NuRec volume), each on its own GPU, renders the held-out recon cameras and lets the rigid bodies settle.
# 2. gsplat renders the same cameras from the same splat; the PSNR goes to real2sim2real/results/.
#
# Isaac Sim starts only after YOU accept the NVIDIA Isaac Sim Additional Software and Materials License:
#   https://www.nvidia.com/en-us/agreements/enterprise-software/isaac-sim-additional-software-and-materials-license/
# This script never accepts it for you. Run the export first (CPU), then submit from the repository root:
#
#   IMV_DATA=${IMV_DATA:-$HOME/imv_data}
#   SCENE=$IMV_DATA/real2sim2real/scenes/kitchen_vggt
#   sbatch --export=ALL,ACCEPT_EULA=Y,SCENE=$SCENE,RESULT=real2sim2real/results/isaac_usd_kitchen.json real2sim2real/slurms/r2s_isaac_usd.sh
#
# Variables: SCENE (scene folder with export/export.isaac_usd), RESULT (results file), VARIANTS (default
# "particle_field nurec"), WARMUP (RTX ticks per frame, default 800), SIF (default the Isaac Sim 6.2 image),
# RUN_ROOT (Kit caches and outputs, default $IMV_DATA/real2sim2real/isaac).
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
tag="[r2s_isaac_usd]"
if [[ "${ACCEPT_EULA:-}" != "Y" ]]; then
    echo "$tag Isaac Sim starts only after you accept its license (see the head of this script)." >&2
    echo "$tag Submit again with --export=ALL,ACCEPT_EULA=Y. This script never sets it." >&2
    exit 3
fi
SCENE=${SCENE:?set SCENE to a scene folder}
RESULT=${RESULT:-real2sim2real/results/isaac_usd_$(basename "$SCENE").json}
VARIANTS=${VARIANTS:-"particle_field nurec"}
WARMUP=${WARMUP:-800}
SIF=${SIF:-$IMV_DATA/containers/isaac-sim_6.2.0.sif}
RUN_ROOT=${RUN_ROOT:-$IMV_DATA/real2sim2real/isaac}
USD_DIR=$SCENE/export/export.isaac_usd/simulation_isaac_usd
GSPLAT_PY=$IMV_DATA/real2sim2real/envs/gsplat/bin/python
[[ -f "$USD_DIR/scene.usda" ]] || { echo "$tag no $USD_DIR/scene.usda: run the plugin export.isaac_usd first" >&2; exit 4; }

RUN=$RUN_ROOT/run_${SLURM_JOB_ID:-local}
mkdir -p "$RUN" "$RUN_ROOT/home/.nvidia-omniverse/config" "$RUN_ROOT/portable"
printf '[privacy]\nperformance = false\npersonalization = false\nusage = false\n' \
    > "$RUN_ROOT/home/.nvidia-omniverse/config/privacy.toml"
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv | tee "$RUN/gpus.csv"
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | tr -d ' ')
ngpu=$(nvidia-smi -L | wc -l)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 10 > "$RUN/nvidia_smi.csv" &
smi=$!

# One Isaac Sim process for each variant, each on its own GPU (round robin), each with its own Kit cache.
i=0
pids=()
for v in $VARIANTS; do
    dev=$(( i % ngpu ))
    mkdir -p "$RUN_ROOT/kitcache_$dev"
    timeout --kill-after=60 60m singularity exec --nv --cleanenv --writable-tmpfs \
        --home "$RUN_ROOT/home" \
        --bind "$RUN_ROOT/kitcache_$dev:/isaac-sim/kit/cache" --bind "$RUN_ROOT/portable" --bind "$RUN" \
        --bind "$REPO:$REPO:ro" --bind "$SCENE:$SCENE:ro" \
        --env "ACCEPT_EULA=$ACCEPT_EULA" --env PYTHONDONTWRITEBYTECODE=1 --env "CUDA_VISIBLE_DEVICES=$dev" \
        --env "SLURM_JOB_ID=${SLURM_JOB_ID:-}" --env "CHECK_GPU=$gpu" --env "CHECK_DRIVER=$driver" \
        --env "CHECK_IMAGE=$(basename "$SIF")" \
        "$SIF" bash -c '/isaac-sim/license.sh && /isaac-sim/privacy.sh && exec /isaac-sim/python.sh "$@"' check \
        "$REPO/real2sim2real/tools/isaac_usd_check.py" --usd-dir "$USD_DIR" --out "$RUN" --variant "$v" \
        --warmup "$WARMUP" > "$RUN/isaac_$v.log" 2>&1 &
    pids+=($!)
    i=$(( i + 1 ))
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=$?; done
echo "$tag Isaac Sim processes done, last non-zero status $status"
for v in $VARIANTS; do tail -n 5 "$RUN/isaac_$v.log"; done

cd "$REPO" || exit 7
CHECK_IMAGE=$(basename "$SIF") PYTHONPATH="$REPO" "$GSPLAT_PY" -m real2sim2real.tools.isaac_usd_compare \
    --scene "$SCENE" --isaac-out "$RUN" --result "$RESULT" || status=$?
kill "$smi" 2>/dev/null
echo "$tag result $RESULT, run folder $RUN, exit $status"
exit $status
