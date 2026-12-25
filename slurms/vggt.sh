#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
# imv-gpu: default  # uses all GPUs of the node
#SBATCH --job-name=vggt
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Experiments of the VGGT lesson (integrations/vggt/README.md). Once, on a machine with internet:
#   bash real2sim2real/envs/vggt.sh && python -m integrations.vggt.eth3d fetch
# Submit from the repository root:
#   tools/submit.sh slurms/vggt.sh
#   tools/submit.sh --export=ALL,RUN=$RUN,STAGES="few chain report" slurms/vggt.sh   # continue a run folder
# Variables: STAGES, RUN (default $IMV_DATA/vggt/runs/<job id>), PER_GPU (processes for each GPU, default 3).
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
cd "$REPO"
STAGES=${STAGES:-"tests runtime points inside few trust chain report"}
RUN=${RUN:-$IMV_DATA/vggt/runs/${SLURM_JOB_ID:-local}}
PER_GPU=${PER_GPU:-3}
ENVS=$IMV_DATA/real2sim2real/envs
export HF_HOME=${HF_HOME:-$IMV_DATA/hf_home} TORCH_HOME=${TORCH_HOME:-$IMV_DATA/real2sim2real/torch_home}
export PYTHONPATH=$REPO MUJOCO_GL=egl HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
mkdir -p "$RUN"
ngpu=$(nvidia-smi -L | wc -l)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 15 > "$RUN/nvidia_smi_${SLURM_JOB_ID:-local}.csv" &
smi=$!
trap 'kill "$smi" 2>/dev/null' EXIT
rc=0
for stage in $STAGES; do
    echo "[vggt] $stage $(date -Is)"
    PY=$ENVS/vggt/bin/python
    case $stage in
        tests)
            suites=(integrations/vggt/tests)
            "$PY" -m pytest -q -p no:cacheprovider "${suites[@]}" || rc=1 ;;
        runtime) "$PY" -m integrations.vggt.lab runtime --out "$RUN" || rc=1 ;;  # alone on the node: it measures time
        report) "$PY" -m integrations.vggt.lab report --out "$RUN" || rc=1 ;;
        *)
            [[ $stage == chain ]] && PY=$ENVS/core/bin/python
            n=$((ngpu * PER_GPU)) pids=()
            for ((i = 0; i < n; i++)); do
                CUDA_VISIBLE_DEVICES=$((i % ngpu)) MUJOCO_EGL_DEVICE_ID=$((i % ngpu)) "$PY" -m integrations.vggt.lab "$stage" \
                    --out "$RUN" --shard "$i/$n" > "$RUN/${stage}_$i.log" 2>&1 &
                pids+=($!)
            done
            for p in "${pids[@]}"; do wait "$p" || rc=1; done ;;
    esac
    echo "[vggt] $stage done rc=$rc $(date -Is)"
done
exit $rc
