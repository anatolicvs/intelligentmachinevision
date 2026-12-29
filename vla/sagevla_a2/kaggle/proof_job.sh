#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=svla_kaggle_proof
#SBATCH --ntasks-per-node=1
#
# Local proof of the Kaggle notebook of vla/sagevla_a2/kaggle/ (ours). Submit from the repository root. A V100
# (sm_70, no bf16 tensor cores) stands in for the T4 of Kaggle (sm_75, no bf16 tensor cores):
#
#   sbatch --partition=GPU_PARTITION --constraint=V100 vla/sagevla_a2/kaggle/proof_job.sh
#
# Each run executes the notebook with `jupyter nbconvert --execute` in its own empty folder: it installs both
# environments and runs the episodes, as on Kaggle. All runs run at the same time and share one package cache.
# SVLA_NB_MODEL_DIR points the notebook at the staged folder, so it does not download the checkpoint. The SHA-256
# checks of the notebook still run on the copied files.
#
#   gpu_user   the default plan (2 episodes for each goal, training instructions) on one GPU
#   gpu_root   the same with USER=root LOGNAME=root (Kaggle runs as root)
#   cpu_user   no GPU visible: 1 episode for each goal in float32, all cores of the node
#   cpu4_user  the same on 4 cores (taskset), as a Kaggle CPU session. float32 (the node has 40 GB of RAM or more)
#   cpu4_bf16_user  the same in bfloat16, the choice of the notebook below 40 GB of RAM
#
# Settings:
#   RUNS        default "gpu_user gpu_root cpu4_user cpu4_bf16_user"
#   PROOF       output folder. Default $IMV_DATA/sagevla_a2/kaggle_proof/job_<job id>
#   MODEL_DIR   default $IMV_DATA/hf_staging/sagevla-a2-so101-mujoco
#   KERNEL_PY   Python with jupyter nbconvert and ipykernel. Default $IMV_DATA/kaggle_rl/venv_py313/bin/python

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
SVLA=${SAGEVLA_A2_ROOT:-$IMV_DATA/sagevla_a2}
NOTEBOOK=$REPO/vla/sagevla_a2/kaggle/notebooks/sagevla-a2-so101-reproduce.ipynb
RUNS=${RUNS:-gpu_user gpu_root cpu4_user cpu4_bf16_user}
PROOF=${PROOF:-$SVLA/kaggle_proof/job_${SLURM_JOB_ID:-local}}
MODEL_DIR=${MODEL_DIR:-$IMV_DATA/hf_staging/sagevla-a2-so101-mujoco}
KERNEL_PY=${KERNEL_PY:-$IMV_DATA/kaggle_rl/venv_py313/bin/python}
mkdir -p "$PROOF" || exit 1
unset PYTHONPATH VIRTUAL_ENV
export PYTHONNOUSERSITE=1 UV_CACHE_DIR=$PROOF/uv_cache

echo "[proof] job ${SLURM_JOB_ID:-local}, $(nproc) cores, runs: $RUNS, model: $MODEL_DIR -> $PROOF"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader 2> /dev/null || echo "[proof] no GPU"
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader 2> /dev/null | wc -l)
if (( NGPU > 0 )); then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 30 \
        > "$PROOF/gpu_util.csv" 2>&1 &
    SMI=$!
    trap 'kill $SMI 2> /dev/null' EXIT
fi

one_run() {  # name gpu first-core: one empty folder, one nbconvert
    local name=$1 gpu=$2 core=$3 dir=$PROOF/$1 start status
    mkdir -p "$dir" && cp "$NOTEBOOK" "$dir/" || return 1
    local extra=(SVLA_NB_MODEL_DIR="$MODEL_DIR" SVLA_NB_HF_HOME="$SVLA/hf_home" SVLA_NB_WORK="$dir/work"
                 SVLA_NB_OUT="$dir/svla_out" CUDA_VISIBLE_DEVICES="$gpu")
    case $name in *_root) extra+=(USER=root LOGNAME=root) ;; esac
    local pin=()
    case $name in cpu*) extra+=(SVLA_NB_DEVICE=cpu) ;; esac
    case $name in cpu4_*) pin=(taskset -c "$core-$((core + 3))"); extra+=(OMP_NUM_THREADS=4 MKL_NUM_THREADS=4) ;; esac
    case $name in *_bf16_*) extra+=(SVLA_NB_DTYPE=bfloat16) ;; esac
    start=$(date +%s)
    (cd "$dir" && env "${extra[@]}" "${pin[@]}" "$KERNEL_PY" -m jupyter nbconvert --to notebook --execute \
        --ExecutePreprocessor.timeout=-1 --output run.ipynb "$(basename "$NOTEBOOK")" > nbconvert.log 2>&1)
    status=$?
    printf '{"name": "%s", "slurm_job": "%s", "status": %d, "wall_s": %d, "gpu_index": "%s"}\n' \
        "$name" "${SLURM_JOB_ID:-local}" "$status" "$(( $(date +%s) - start ))" "$gpu" > "$dir/run_meta.json"
    echo "[proof] $name: exit $status after $(( $(date +%s) - start )) s"
    [[ $status == 0 ]] || tail -30 "$dir/nbconvert.log"
}

i=0
core=16   # the 4-core runs take cores 16-19, 20-23, ...; the other runs share the rest
pids=()
for name in $RUNS; do
    case $name in
        gpu_*) gpu=$(( i % (NGPU > 0 ? NGPU : 1) )); i=$((i + 1)) ;;
        *) gpu="" ;;
    esac
    one_run "$name" "$gpu" "$core" &
    case $name in cpu4_*) core=$((core + 4)) ;; esac
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "[proof] collect: python vla/sagevla_a2/kaggle/build_kaggle.py --collect $PROOF/<run> ..."
