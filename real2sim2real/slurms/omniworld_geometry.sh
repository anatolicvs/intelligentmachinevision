#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=omniworld_geometry
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# OmniWorld-Game geometry benchmark of the testbed (real2sim2real/benchmarks/omniworld/README.md).
# 1. models: VGGT-1B and DA3METRIC-LARGE, one process for each GPU, sequences split across the GPUs.
# 2. metric: metric.mono_depth of the testbed on the COLMAP cameras of real2sim2real/slurms/omniworld_colmap.sh (run it first),
#    two sequences for each GPU at once, then all errors against the ground truth.
# 3. report: real2sim2real/results/omniworld_geometry.json.
# The data must be unpacked first (CPU, once):
#   python -m real2sim2real.benchmarks.omniworld.fetch download && python -m real2sim2real.benchmarks.omniworld.fetch extract
# Submit from the repository root, after the COLMAP job:
#   sbatch --export=ALL,RUN=$RUN real2sim2real/slurms/omniworld_geometry.sh
# Variables: STAGES (default "models metric report"), RUN (default $IMV_DATA/omniworld/runs/<job id>),
# METRIC_WORKERS (default: two for each GPU). A finished sequence is skipped, so a second submit continues.
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO"
tag="[omniworld_geometry]"
STAGES=${STAGES:-"models metric report"}
RUN=${RUN:-$IMV_DATA/omniworld/runs/${SLURM_JOB_ID:-local}}
PY=$IMV_DATA/real2sim2real/envs/gsplat/bin/python
mkdir -p "$RUN"
ngpu=$(nvidia-smi -L | wc -l)
nvidia-smi --query-gpu=index,name,memory.total --format=csv | tee "$RUN/gpus.csv"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 15 > "$RUN/nvidia_smi.csv" &
smi=$!
trap 'kill "$smi" 2>/dev/null' EXIT
printf '{"job": "%s", "gpus": %s, "gpu": "%s", "cpus": %s}\n' "${SLURM_JOB_ID:-local}" "$ngpu" \
    "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)" "${SLURM_CPUS_PER_TASK:-0}" > "$RUN/run_info.json"
rc=0
for stage in $STAGES; do
    echo "$tag stage $stage $(date -Is)"
    case $stage in
        models)
            pids=()
            for ((g = 0; g < ngpu; g++)); do
                CUDA_VISIBLE_DEVICES=$g env -u PYTHONPATH "$PY" -m real2sim2real.benchmarks.omniworld.run models \
                    --out "$RUN" --shard "$g/$ngpu" > "$RUN/models_gpu$g.log" 2>&1 &
                pids+=($!)
            done
            for p in "${pids[@]}"; do wait "$p" || rc=1; done ;;
        metric)
            env -u PYTHONPATH "$PY" -m real2sim2real.benchmarks.omniworld.run metric \
                --out "$RUN" --workers "${METRIC_WORKERS:-$((2 * ngpu))}" --gpus "$ngpu" > "$RUN/metric.log" 2>&1 || rc=1 ;;
        report)
            env -u PYTHONPATH "$PY" -m real2sim2real.benchmarks.omniworld.run report --out "$RUN" || rc=1 ;;
    esac
    echo "$tag stage $stage done rc=$rc $(date -Is)"
done
exit $rc
