#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --job-name=rl_hub_proof
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Proof of the released policies of three lessons and of their Kaggle notebooks, before an upload:
#   reinforcement_learning/llm_agent_rl, offline_actor_critic and offline_to_online
#   (reinforcement_learning/kaggle/build_hub_notebooks.py). From the repository root:
#
#   tools/submit.sh --partition=GPU_PARTITION --constraint=A100 \
#       --export=ALL,STEPS="llm_eval notebooks",NOTEBOOKS=grid_agent_ppo_grpo_hub slurms/rl_hub_proof.sh
#   tools/submit.sh --cpus-per-task=4 --export=ALL,NOTEBOOKS=offline_rl_ogbench_hub slurms/rl_hub_proof.sh
#
# Steps (variable STEPS, in this order):
#   llm_eval   hub.py evaluate of llm_agent_rl on its model folder: in bfloat16 (writes evaluation.json of the folder
#              and results/hub_evaluation.json of the lesson), then in float32 (results/hub_evaluation_float32.json)
#   notebooks  builds each notebook of NOTEBOOKS and runs it top to bottom in an empty folder, once as the user and
#              once with USER=root and LOGNAME=root, as on Kaggle. Output: OUT/NAME_user/ and OUT/NAME_root/
#              (executed.ipynb, nbconvert.log, time.json, results/)
#
# Variables:
#   STEPS      default "notebooks"
#   NOTEBOOKS  default "offline_rl_ogbench_hub offline_to_online_ogbench_hub grid_agent_ppo_grpo_hub"
#   STAGING    folder with the model folders. Default $IMV_DATA/hf_staging
#   NB_PY      Python of a clean environment with nbconvert and ipykernel. The first cell of each notebook installs
#              the packages that it lacks. The step notebooks needs NB_PY or NB_VENVS.
#   NB_VENVS   folder with one fresh environment for each run, NAME_user/ and NAME_root/: each run installs into its own
#   SOURCE     local (default): the local model folders, base model and OGBench data. hub: the notebooks download all
#              of it, as on Kaggle
#   EMULATE_T4 1: an IPython startup file caps the GPU memory at 14.5 GiB and reports compute capability 7.5, so the
#              notebook takes the float32 path of a Kaggle T4
#   NB_CORES   cores for each notebook run (taskset), for example 4 as on a Kaggle CPU machine. Default: all cores
#   PARALLEL   1: all notebook runs at the same time, each on its own NB_CORES cores. Default 0: one after the other
#   OUT        results folder. Default $IMV_DATA/rl_hub_proof/<job id>
# With SOURCE=local the notebooks read the local folders through the same code path as a download (variables
# RL_HUB_SOURCE, RL_HUB_BASE_MODEL, OGBENCH_DATA_DIR). The job uploads nothing.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-local}
STEPS=${STEPS:-notebooks}
NOTEBOOKS=${NOTEBOOKS:-offline_rl_ogbench_hub offline_to_online_ogbench_hub grid_agent_ppo_grpo_hub}
STAGING=${STAGING:-$IMV_DATA/hf_staging}
OUT=${OUT:-$IMV_DATA/rl_hub_proof/$JOB}
LAR=$IMV_DATA/llm_agent_rl
BASE_MODEL=$LAR/hf_home/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775
LLM_FOLDER=$STAGING/qwen2.5-0.5b-grid-agent-rl
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$OUT" || exit 1
{ echo "job $JOB, steps: $STEPS"; lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1
  echo "cores $(nproc)"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null
} | tee "$OUT/node.txt"
CODE=0

declare -A FOLDER=([offline_rl_ogbench_hub]=ogbench-offline-actor-critic
                   [offline_to_online_ogbench_hub]=ogbench-offline-to-online
                   [grid_agent_ppo_grpo_hub]=qwen2.5-0.5b-grid-agent-rl)

T4_STARTUP='import torch
if torch.cuda.is_available():  # a Kaggle T4: about 14.5 GiB for PyTorch and no bfloat16 units
    torch.cuda.set_per_process_memory_fraction(min(1.0, 14.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.get_device_capability = lambda device=None: (7, 5)
    torch.cuda.is_bf16_supported = lambda *args, **kwargs: False
'
PIN=()
prove() {  # prove NAME TAG [VAR=VALUE...]: one notebook top to bottom in an empty folder with an empty home, on PIN
    local NAME=$1 TAG=$2 DIR T0 RC PY LOCAL=()
    shift 2
    DIR=$OUT/${NAME}_$TAG
    PY=${NB_PY:-${NB_VENVS:-}/${NAME}_$TAG/bin/python}
    rm -rf "$DIR" && mkdir -p "$DIR/run" "$DIR/home" && cp "$REPO/reinforcement_learning/kaggle/$NAME.ipynb" "$DIR/run/" || return 1
    if [[ ${EMULATE_T4:-0} == 1 ]]; then
        mkdir -p "$DIR/home/.ipython/profile_default/startup" && echo "$T4_STARTUP" >"$DIR/home/.ipython/profile_default/startup/00-t4.py"
    fi
    [[ ${SOURCE:-local} == local ]] && LOCAL=(HF_HUB_OFFLINE=1 RL_HUB_SOURCE="$STAGING/${FOLDER[$NAME]}" \
        RL_HUB_BASE_MODEL="$BASE_MODEL" OGBENCH_DATA_DIR="$IMV_DATA/offline_to_online/ogbench_data")
    { "$PY" --version; "$PY" -m pip freeze; } >"$DIR/packages_before.txt" 2>&1
    T0=$(date +%s)
    (cd "$DIR/run" && "${PIN[@]}" env -i PATH="$(dirname "$PY"):/usr/bin:/bin" HOME="$DIR/home" LANG=C.UTF-8 \
        USER="$USER" LOGNAME="$USER" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
        ${CUDA_VISIBLE_DEVICES:+CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES} "${LOCAL[@]}" "$@" \
        "$PY" -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=7200 \
        --output executed.ipynb "$NAME.ipynb" >"$DIR/nbconvert.log" 2>&1)
    RC=$?
    echo "{\"notebook\": \"$NAME\", \"tag\": \"$TAG\", \"exit\": $RC, \"seconds\": $(($(date +%s) - T0)), \"cores\": $("${PIN[@]}" nproc), \"source\": \"${SOURCE:-local}\", \"emulate_t4\": ${EMULATE_T4:-0}}" |
        tee "$DIR/time.json"
    return $RC
}

for STEP in $STEPS; do
    case $STEP in
    llm_eval)
        (cd reinforcement_learning/llm_agent_rl &&
            "$LAR/venv/bin/python" hub.py evaluate --folder "$LLM_FOLDER" --base "$BASE_MODEL" &&
            "$LAR/venv/bin/python" hub.py evaluate --folder "$LLM_FOLDER" --dtype float32 --out "$OUT/llm_float32.json" &&
            cp "$OUT/llm_float32.json" results/hub_evaluation_float32.json) || CODE=1
        ;;
    notebooks)
        [[ -x ${NB_PY:-} || -d ${NB_VENVS:-} ]] || { echo "set NB_PY or NB_VENVS: Python with nbconvert and ipykernel" >&2; exit 2; }
        # shellcheck disable=SC2086  # NOTEBOOKS is a list of names
        python3 reinforcement_learning/kaggle/build_hub_notebooks.py --only $NOTEBOOKS || CODE=1
        I=0 PIDS=()
        for NB in $NOTEBOOKS; do
            for TAG in user root; do
                PIN=()
                [[ -n ${NB_CORES:-} ]] && PIN=(taskset -c "$((I * NB_CORES))-$((I * NB_CORES + NB_CORES - 1))")
                VARS=()
                [[ $TAG == root ]] && VARS=(USER=root LOGNAME=root)
                if [[ ${PARALLEL:-0} == 1 ]]; then
                    prove "$NB" "$TAG" "${VARS[@]}" &
                    PIDS+=($!)
                    I=$((I + 1))
                else
                    prove "$NB" "$TAG" "${VARS[@]}" || CODE=1
                fi
            done
        done
        for P in "${PIDS[@]}"; do wait "$P" || CODE=1; done
        ;;
    *) echo "unknown step $STEP" >&2; CODE=1 ;;
    esac
done
exit $CODE
