#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --job-name=rllib_kaggle_proof
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Local proof of the Kaggle notebook of reinforcement_learning/rllib/kaggle/ (ours). A CPU node is enough.
# Submit from the repository root:
#
#   sbatch --export=ALL,POLICY=DIR reinforcement_learning/rllib/kaggle/proof_job.sh
#
# Each run executes the notebook with `jupyter nbconvert --execute` in its own empty folder: it clones the MuJoCo
# Playground, installs the environment from pins.txt, trains APPO for a few minutes and evaluates the policy.
#   cpu_user   the notebook as a normal user
#   cpu_root   the same with USER=root LOGNAME=root (Kaggle runs as root)
# Both runs at the same time; they share the package cache. Each run gets half of the cores.
# Settings:
#   POLICY     folder with policy.onnx, policy.safetensors, policy_config.json, export.json (the Hub files)
#   RUNS       default "cpu_user cpu_root"
#   EPISODES   episodes for each goal (default 20, the lesson protocol)
#   PROOF      output folder. Default $IMV_DATA/rllib/kaggle_proof/job_<job id>
#   KERNEL_PY  Python with jupyter nbconvert and ipykernel. Default $IMV_DATA/rllib/kaggle_kernel/bin/python

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
NOTEBOOK=$REPO/reinforcement_learning/rllib/kaggle/rllib_appo_so101.ipynb
RUNS=${RUNS:-cpu_user cpu_root}
EPISODES=${EPISODES:-20}
PROOF=${PROOF:-$IMV_DATA/rllib/kaggle_proof/job_${SLURM_JOB_ID:-local}}
KERNEL_PY=${KERNEL_PY:-$IMV_DATA/rllib/kaggle_kernel/bin/python}
[[ -d ${POLICY:-} ]] || { echo "[proof] POLICY must name the policy folder" >&2; exit 1; }
[[ -x $KERNEL_PY ]] || { echo "[proof] no kernel Python at $KERNEL_PY" >&2; exit 1; }
mkdir -p "$PROOF" || exit 1
unset PYTHONPATH VIRTUAL_ENV
export PYTHONNOUSERSITE=1 UV_CACHE_DIR=$PROOF/uv_cache
NCPU=$(env -u OMP_NUM_THREADS nproc)
read -ra names <<< "$RUNS"
SHARE=$(( NCPU / ${#names[@]} ))
echo "[proof] job ${SLURM_JOB_ID:-local}, $NCPU cores ($SHARE per run), runs: $RUNS -> $PROOF"

one_run() {  # NAME FIRST_CORE
    local name=$1 first=$2 dir=$PROOF/$1
    rm -rf "$dir"
    mkdir -p "$dir"
    cp "$NOTEBOOK" "$dir/"
    local extra=()
    [[ $name == *_root ]] && extra+=(USER=root LOGNAME=root)
    local start
    start=$(date +%s)
    (cd "$dir" && env "${extra[@]}" RLLIB_SO101_SOURCE="$POLICY" RLLIB_SO101_EPISODES="$EPISODES" \
        taskset -c "$first-$((first + SHARE - 1))" "$KERNEL_PY" -m jupyter nbconvert --to notebook --execute \
        --ExecutePreprocessor.timeout=-1 rllib_appo_so101.ipynb --output run.ipynb > nbconvert.log 2>&1)
    local status=$?
    printf '{"name": "%s", "slurm_job": "%s", "status": %d, "wall_s": %d, "cores": %d}\n' \
        "$name" "${SLURM_JOB_ID:-local}" "$status" "$(( $(date +%s) - start ))" "$SHARE" > "$dir/run_meta.json"
    echo "[proof] $name: exit $status after $(( $(date +%s) - start )) s"
}

i=0
pids=()
for name in "${names[@]}"; do
    one_run "$name" $(( i * SHARE )) &
    pids+=($!)
    i=$((i + 1))
    sleep 30   # the first run fills the package cache; the others follow it
done
for pid in "${pids[@]}"; do wait "$pid"; done
for name in "${names[@]}"; do
    f=$PROOF/$name/rllib_out/notebook_results.json
    [[ -f $f ]] && python3 -c "import json; d = json.load(open('$f')); print('[proof] $name', json.dumps({'appo': \
d['appo']['last'], 'appo_eval': d['appo'].get('eval_mean_action'), 'so101': d['so101']['summary']['all'], \
'total_s': d['total_seconds']}))"
done
echo "[proof] done"
