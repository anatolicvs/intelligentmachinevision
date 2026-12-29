#!/bin/bash
#SBATCH --time=0-01:30:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=policy_api_flux_gpus
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Policy API project: latency and action error of FLUX 3 Action on the GPU type of this job.
# Each released package runs two times through the flux-action loader: eager, and with the compiled DiT and VAE
# encoder (the serving path of flux-action). One package runs on one GPU at a time, so a timed call has its GPU alone.
# The table goes to integrations/policy_api/results/flux_gpus/<gpu>.json. Guide: integrations/policy_api/README.md.
# Submit from the repository root, one job for each GPU type:
#
#   sbatch slurms/policy_api_flux_gpus.sh                                     # site default (H200)
#   sbatch --constraint=L40S slurms/policy_api_flux_gpus.sh
#   bash slurms/policy_api_flux_gpus.sh                                                 # inside a GPU session
#
# Variables:
#   VARIANTS  packages of vla/flux3_action/pins.py. Default "sd gd root fp8r"
#   TIMED     timed single calls for each run. Default 10
#   OBS       DROID windows of vla.flux3_action.infer_droid prepare. Default: the windows of the FLUX lesson
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO" || exit 1
F3=${FLUX3_ACTION_ROOT:-$IMV_DATA/flux3_action}
NPY=$F3/native/.venv/bin/python                              # the uv environment of the flux-action code
UV=$(env -u PYTHONPATH pixi exec --spec uv which uv) || { echo "no uv: \"pixi exec uv\" must work on this node" >&2; exit 1; }
py() { "$UV" run --no-project --python "$NPY" python "$@"; }    # every Python process starts through "uv run"
VARIANTS=${VARIANTS:-sd gd root fp8r}
TIMED=${TIMED:-10}
OBS=${OBS:-$F3/runs/smoke/droid/obs.npz}
[[ -x $NPY ]] || { echo "no flux-action environment at $NPY: run vla/flux3_action/install_env.sh" >&2; exit 1; }
[[ -f $OBS ]] || { echo "no windows at $OBS: run vla.flux3_action.infer_droid prepare" >&2; exit 1; }
export FLUX3_ACTION_ROOT=$F3 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME=$F3/hf_home PYTHONPATH=$REPO OMP_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
GPUS=(${GPU_IDS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')})
NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | tr 'A-Z ' 'a-z_')
D=${POLICY_API_ROOT:-$IMV_DATA/policy_api}/runs/flux_gpus/${NAME}_${SLURM_JOB_ID:-manual}
mkdir -p "$D/logs" integrations/policy_api/results/flux_gpus || exit 1
step() { echo "[policy_api_flux_gpus] $(date +%H:%M:%S) $*"; }
step "job ${SLURM_JOB_ID:-manual} gpu $NAME x ${#GPUS[@]} variants: $VARIANTS run: $D"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader > "$D/gpus.txt"

# one(GPU, VARIANT): the eager run, then the compiled run of one package.
one() {
    local g=$1 v=$2
    [[ -f $D/${v}_eager.json ]] || CUDA_VISIBLE_DEVICES=$g py -m vla.flux3_action.infer_droid run --obs "$OBS" \
        --variant "$v" --loader native --timed "$TIMED" --warmup 2 --out "$D/${v}_eager.json" \
        >> "$D/logs/$v.log" 2>&1 || echo "$v eager failed on $NAME" >&2
    [[ -f $D/${v}_compiled.json ]] || CUDA_VISIBLE_DEVICES=$g py -m vla.flux3_action.infer_droid run --obs "$OBS" \
        --variant "$v" --loader native --compile-dit --timed "$TIMED" --warmup 4 --out "$D/${v}_compiled.json" \
        >> "$D/logs/$v.log" 2>&1 || echo "$v compiled failed on $NAME" >&2
}
k=0
pids=()
for g in "${GPUS[@]}"; do
    ( i=0; for v in $VARIANTS; do (( i % ${#GPUS[@]} == k )) && one "$g" "$v"; i=$((i + 1)); done ) & pids+=($!)
    k=$((k + 1))
done
wait "${pids[@]}"
py -m vla.flux3_action.infer_droid report --run "$D" --out "integrations/policy_api/results/flux_gpus/$NAME.json" \
    || { echo "report failed" >&2; exit 1; }
step "done: integrations/policy_api/results/flux_gpus/$NAME.json"
