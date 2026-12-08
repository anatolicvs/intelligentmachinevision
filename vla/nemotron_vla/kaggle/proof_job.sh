#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
# imv-gpu: default  # CUDA 12.8 wheels: no V100. One notebook run for each GPU of the node, all at the same time
#SBATCH --job-name=nvla_kaggle_proof
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Local proof of the Kaggle notebook of vla/nemotron_vla/kaggle/ (ours). Submit from the repository root:
#
#   tools/submit.sh vla/nemotron_vla/kaggle/proof_job.sh
#   sbatch -p CPU_PARTITION --output=$IMV_LOGS/%x_%j.out --error=$IMV_LOGS/%x_%j.err \
#       --export=ALL,RUNS="cpu_user cpu_root" vla/nemotron_vla/kaggle/proof_job.sh          # a CPU node
#
# Each run executes the notebook with `jupyter nbconvert --execute` in its own empty folder: it installs both
# environments, downloads the model files and runs the episodes, as on Kaggle. All runs share one package cache.
#
#   gpu_user     GPU plan: 5 episodes for each goal with the training instructions, 1 with new wordings
#   gpu_root     the GPU plan with USER=root LOGNAME=root (Kaggle runs as root)
#   gpu_full     the full plan of the lesson: 20 + 20 episodes for each goal, for each seed of the cluster run
#   gpu_repeat   the GPU plan again: does a run repeat bit for bit on one GPU type?
#   cpu_user     CPU plan (no GPU visible): 1 + 1 episode for each goal
#   cpu_root     the CPU plan with USER=root LOGNAME=root
#
# The GPU runs take one GPU each (CUDA_VISIBLE_DEVICES=i). The CPU runs share the cores of the node.
# $PROOF/gpu_util.csv records the use of each GPU every 30 s.
# Settings:
#   RUNS        default "gpu_user gpu_root gpu_full gpu_repeat cpu_user"
#   PROOF       output folder. Default $IMV_DATA/nemotron_vla/kaggle_proof/job_<job id>
#   KERNEL_PY   Python with jupyter nbconvert and ipykernel. Default $IMV_DATA/kaggle_rl/venv_py313/bin/python

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
NOTEBOOK=$REPO/vla/nemotron_vla/kaggle/notebooks/nemotron-vla-so101-reproduce.ipynb
RUNS=${RUNS:-gpu_user gpu_root gpu_full gpu_repeat cpu_user}
PROOF=${PROOF:-$IMV_DATA/nemotron_vla/kaggle_proof/job_${SLURM_JOB_ID:-local}}
KERNEL_PY=${KERNEL_PY:-$IMV_DATA/kaggle_rl/venv_py313/bin/python}
mkdir -p "$PROOF" || exit 1
unset PYTHONPATH VIRTUAL_ENV
export PYTHONNOUSERSITE=1 UV_CACHE_DIR=$PROOF/uv_cache

echo "[proof] job ${SLURM_JOB_ID:-local}, $(nproc) cores, runs: $RUNS -> $PROOF"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "[proof] no GPU"
for url in https://pypi.org/simple/ https://huggingface.co https://github.com; do
    curl -s -o /dev/null -m 20 -w "[proof] internet: $url %{http_code}\n" "$url" || echo "[proof] internet: $url FAILED"
done
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
if (( NGPU > 0 )); then
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv -l 30 > "$PROOF/gpu_util.csv" 2>&1 &
    SMI=$!
fi

one_run() {  # name gpu: one empty folder, one nbconvert
    local name=$1 gpu=$2 dir=$PROOF/$1 start status
    mkdir -p "$dir" && cp "$NOTEBOOK" "$dir/" || return 1
    local extra=()
    case $name in
        *_root) extra+=(USER=root LOGNAME=root) ;;
    esac
    case $name in
        gpu_full) extra+=(NVLA_TRAIN_PER_GOAL=20 NVLA_PARAPHRASE_PER_GOAL=20) ;;
        cpu_*) extra+=(NVLA_DEVICE=cpu) ;;
    esac
    start=$(date +%s)
    (cd "$dir" && env CUDA_VISIBLE_DEVICES="$gpu" NVLA_WORK="$dir/work" NVLA_OUT="$dir/nvla_out" "${extra[@]}" \
        "$KERNEL_PY" -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
        nemotron-vla-so101-reproduce.ipynb --output run.ipynb > nbconvert.log 2>&1)
    status=$?
    printf '{"name": "%s", "slurm_job": "%s", "status": %d, "wall_s": %d, "gpu_index": "%s"}\n' \
        "$name" "${SLURM_JOB_ID:-local}" "$status" "$(( $(date +%s) - start ))" "$gpu" > "$dir/run_meta.json"
    echo "[proof] $name: exit $status after $(( $(date +%s) - start )) s"
}

i=0
pids=()
for name in $RUNS; do
    case $name in
        gpu_*) gpu=$(( i % (NGPU > 0 ? NGPU : 1) )); i=$((i + 1)) ;;
        *) gpu="" ;;
    esac
    one_run "$name" "$gpu" &
    pids+=($!)
    sleep 20   # the first run fills the package cache; the others follow it
done
for pid in "${pids[@]}"; do wait "$pid"; done
[[ -n ${SMI:-} ]] && kill "$SMI" 2>/dev/null

if [[ -s $PROOF/gpu_util.csv ]]; then
    awk -F', ' 'NR > 1 && $1 ~ /^[0-9]+$/ {sum[$1] += $2 + 0; n[$1]++}
        END {for (g in sum) printf "[proof] GPU %s: mean utilization %.1f %% over %d samples\n", g, sum[g] / n[g], n[g]}' \
        "$PROOF/gpu_util.csv"
fi
for name in $RUNS; do
    [[ -f $PROOF/$name/nvla_out/run_summary.json ]] && grep -E '"(device|gpu|renderer|total_s|episodes_s)"' "$PROOF/$name/nvla_out/run_summary.json" | tr -d '\n' && echo " <- $name"
done
echo "[proof] done"
