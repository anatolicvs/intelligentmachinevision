#!/bin/bash
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
# imv-gpu: default  # GPUs with 24 GB of memory or more (Nemotron Nano 9B v2 in bfloat16 needs about 18 GB); no V100. Uses all GPUs of the node
#SBATCH --job-name=nemotron_vla
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The Nemotron-VLA lesson (vla/nemotron_vla/README.md), end to end. Submit from the repository root:
#
#   tools/submit.sh slurms/nemotron_vla.sh
#   tools/submit.sh --export=ALL,STAGES="train eval report" slurms/nemotron_vla.sh
#
# Install one time, on a machine with internet (the job itself runs offline):
#   bash vla/nemotron_vla/install_env.sh
#   $NVLA/venv/bin/python -m vla.nemotron_vla.fetch
#
# Stages (each one skips work whose output exists; delete the output to run it again):
#   check     pinned files, environments and the GPU
#   expert    PPO expert for SO101PickCube (MuJoCo Playground, GPU), then its success in CPU MuJoCo
#   collect   MetaWorld demonstrations (scripted experts) and SO-101 demonstrations (the PPO expert), CPU
#   features  RADIO features of every frame, Nemotron vectors of every instruction, GPU
#   train     metaworld, so101_vision, so101_state and so101_state_centered, each trained two times to check
#             that the weights repeat
#   eval      MetaWorld closed loop; SO-101 closed loop in CPU MuJoCo with the VLA as a server
#   report    tables, figures and videos into vla/nemotron_vla/results
#
# The job gets the whole node: independent steps run at the same time, one process for each GPU, and
# $R/gpu_util_JOB.csv records the use of each GPU every 30 s.
#
# Settings:
#   STAGES          Default "check expert collect features train eval report"
#   NEMOTRON_VLA_ROOT  Default $IMV_DATA/nemotron_vla
#   RUN             run folder under $NVLA/runs. Default "main"
#   EXPERT          an existing SO101PickCube checkpoint (model_N.pt) instead of the expert stage
#   SMOKE=1         a small run to test the pipeline: 2 episodes, 2 epochs, 1 evaluation episode

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
NVLA=${NEMOTRON_VLA_ROOT:-$IMV_DATA/nemotron_vla}
export NEMOTRON_VLA_ROOT=$NVLA
STAGES=${STAGES:-check expert collect features train eval report}
RUN=${RUN:-main}
SMOKE=${SMOKE:-0}
R=$NVLA/runs/$RUN
PY=$NVLA/venv/bin/python
PG=$NVLA/playground_src
PGPY=$PG/.venv/bin/python
OUT=$REPO/vla/nemotron_vla/results
[[ $SMOKE == 1 ]] && OUT=$R/results
mkdir -p "$R" "$OUT" || exit 1

if [[ $SMOKE == 1 ]]; then
    MW_EP=2; SO_EP=2; EPOCHS=2; MW_EVAL=1; SO_EVAL=1
else
    MW_EP=""; SO_EP=""; EPOCHS=""; MW_EVAL=""; SO_EVAL=""
fi
opt() { [[ -n $2 ]] && echo "$1 $2"; }

# Both environments: no user site packages, no PYTHONPATH from modules, offline Hugging Face, EGL rendering.
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# The SO-101 expert and the Playground step run torch on the CPU. Without these two settings the result depends
# on the CPU type: MKL and the vectorized ATen kernels pick a code path for each instruction set, and the
# trajectory diverges after a few steps (see "Reproducibility" in the README).
export MKL_CBWR=COMPATIBLE ATEN_CPU_CAPABILITY=default
unset PYTHONPATH
export PYTHONPATH=$REPO

has() { [[ " $STAGES " == *" $1 "* ]]; }
step() { echo "[nemotron_vla] $(date +%H:%M:%S) $*"; }
fail() { echo "[nemotron_vla] FAILED: $*" >&2; exit 1; }
step "job ${SLURM_JOB_ID:-manual} node $(hostname) stages: $STAGES run: $R smoke: $SMOKE"

if has check; then
    step "check"
    [[ -x $PY && -x $PGPY ]] || fail "run vla/nemotron_vla/install_env.sh first"
    $PY -m vla.nemotron_vla.fetch --verify || fail "pinned model files"
    $PY - <<'PY' || fail "GPU check"
import json, torch
from vla.nemotron_vla import pins, upstream
upstream.models()
assert torch.cuda.is_available(), "no CUDA device"
cap = torch.cuda.get_device_capability(0)
assert cap >= (8, 0), f"compute capability {cap}: use an Ampere GPU or newer"
print(f"[check] {torch.cuda.get_device_name(0)} capability {cap} torch {torch.__version__}")
print("[check]", json.loads((pins.ROOT / "ENV_MANIFEST.json").read_text()))
PY
fi

EXPERT_DIR=$NVLA/expert/seed0
# The expert stage writes COMPLETE after the last iteration. Without it, checkpoints of a stopped run are partial.
if [[ -z ${EXPERT:-} && -f $EXPERT_DIR/COMPLETE ]]; then
    EXPERT=$(ls -1v "$EXPERT_DIR"/model_*.pt | tail -n 1)
fi
# The cluster gives a job the whole node. Independent work runs at the same time, one process for each GPU:
# MetaWorld collection next to the expert training, the three feature jobs, the four trainings, and the four
# evaluations. With one GPU the same steps run one after the other.
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU")
(( NGPU > 0 )) || NGPU=1
declare -A BG=()
run_bg() {  # name gpu command ...
    local name=$1 gpu=$2
    shift 2
    if (( NGPU > 1 )); then
        CUDA_VISIBLE_DEVICES=$((gpu % NGPU)) "$@" &
        BG[$name]=$!
    else
        "$@" || fail "$name"
    fi
}
wait_bg() {
    local name rc=0
    for name in "${!BG[@]}"; do
        wait "${BG[$name]}" || { echo "[nemotron_vla] FAILED: $name" >&2; rc=1; }
    done
    BG=()
    (( rc == 0 )) || exit 1
}
if command -v nvidia-smi > /dev/null; then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 30 \
        >> "$R/gpu_util_${SLURM_JOB_ID:-manual}.csv" 2> /dev/null &
    GPU_LOG=$!
    trap 'kill $GPU_LOG 2> /dev/null' EXIT
fi
step "$NGPU GPU(s) on this node"

collect_metaworld() {
    if [[ ! -f $R/data/metaworld/demos.json ]]; then
        step "collect: MetaWorld"
        $PY -m vla.nemotron_vla.metaworld_stage collect --out "$R/data/metaworld" $(opt --episodes "$MW_EP") \
            > "$R/collect_metaworld.log" 2>&1 || { tail -30 "$R/collect_metaworld.log" >&2; fail "MetaWorld collection"; }
    fi
    tail -1 "$R/collect_metaworld.log"
}
# MetaWorld needs no expert: it runs on the CPU while the expert trains on the GPU.
has collect && run_bg collect_metaworld 1 collect_metaworld

if has expert; then
    if [[ -z $EXPERT ]]; then
        step "expert: PPO on SO101PickCube, seed 0, in $EXPERT_DIR"
        rm -rf "$EXPERT_DIR"
        mkdir -p "$EXPERT_DIR" "$NVLA/wp_cache" || exit 1
        (cd "$PG" && CUDA_VISIBLE_DEVICES=0 "$PGPY" -m vla.nemotron_vla.train_expert --env=SO101PickCube --seed=0 \
            --logdir="$EXPERT_DIR" --wp_kernel_cache_dir="$NVLA/wp_cache") > "$R/expert_train.log" 2>&1 \
            || { tail -30 "$R/expert_train.log" >&2; fail "expert training"; }
        EXPERT=$(ls -1v "$EXPERT_DIR"/model_*.pt | tail -n 1)
        sha256sum "$EXPERT" > "$EXPERT_DIR/COMPLETE"
    fi
    step "expert checkpoint $EXPERT sha256 $(sha256sum "$EXPERT" | cut -c1-16)"
    if [[ ! -f $R/expert/expert_eval.json ]]; then
        "$PGPY" -m vla.nemotron_vla.so101_sim expert --expert "$EXPERT" --out "$R/expert" $(opt --episodes "$SO_EVAL") \
            > "$R/expert_eval.log" 2>&1 || { tail -30 "$R/expert_eval.log" >&2; fail "expert evaluation"; }
    fi
    tail -1 "$R/expert_eval.log"
fi

collect_so101() {
    if [[ ! -f $R/data/so101/demos.json ]]; then
        step "collect: SO-101 with $EXPERT"
        "$PGPY" -m vla.nemotron_vla.so101_sim collect --expert "$EXPERT" --out "$R/data/so101" $(opt --episodes "$SO_EP") \
            > "$R/collect_so101.log" 2>&1 || { tail -30 "$R/collect_so101.log" >&2; fail "SO-101 collection"; }
    fi
    tail -1 "$R/collect_so101.log"
}
repeat_metaworld() {  # a new process collects the first episode of each task again
    [[ -f $R/repeat_metaworld.json ]] && return 0
    $PY -m vla.nemotron_vla.metaworld_stage collect --out "$R/data/metaworld_repeat" --episodes 1 \
        > "$R/collect_metaworld_repeat.log" 2>&1 || fail "MetaWorld repeat collection"
    $PY -m vla.nemotron_vla.repeat --main "$R/data/metaworld" --again "$R/data/metaworld_repeat" \
        --out "$R/repeat_metaworld.json"
}
repeat_so101() {  # a new process collects the first episode of each goal again
    [[ -f $R/repeat_so101.json ]] && return 0
    "$PGPY" -m vla.nemotron_vla.so101_sim collect --expert "$EXPERT" --out "$R/data/so101_repeat" --episodes 1 \
        > "$R/collect_so101_repeat.log" 2>&1 || fail "SO-101 repeat collection"
    $PY -m vla.nemotron_vla.repeat --main "$R/data/so101" --again "$R/data/so101_repeat" --out "$R/repeat_so101.json"
}
if has collect; then
    [[ -n $EXPERT ]] || fail "no SO-101 expert: run the expert stage or set EXPERT"
    wait_bg                                   # MetaWorld collection
    step "collect: repeat check (new processes, first episodes) next to the SO-101 collection"
    run_bg repeat_metaworld 1 repeat_metaworld
    run_bg collect_so101 0 collect_so101
    wait_bg
    run_bg repeat_so101 0 repeat_so101
    wait_bg
fi

features_metaworld() {
    if [[ ! -f $R/features/metaworld.npz ]]; then
        step "features: MetaWorld"
        $PY -m vla.nemotron_vla.features --demos "$R/data/metaworld" --out "$R/features/metaworld.npz" \
            --extra-text "move the red block forward" > "$R/features_metaworld.log" 2>&1 \
            || { tail -30 "$R/features_metaworld.log" >&2; fail "MetaWorld features"; }
    fi
    tail -1 "$R/features_metaworld.log"
}
features_so101() {
    if [[ ! -f $R/features/so101.npz ]]; then
        step "features: SO-101"
        $PY -m vla.nemotron_vla.features --demos "$R/data/so101" --out "$R/features/so101.npz" \
            --extra-text "pick up the block and move it to the left side" \
                         "pick up the block and move it to the right side" > "$R/features_so101.log" 2>&1 \
            || { tail -30 "$R/features_so101.log" >&2; fail "SO-101 features"; }
    fi
    tail -1 "$R/features_so101.log"
}
encoder_checks() {
    if [[ ! -f $R/encoder_checks.json ]]; then
        step "features: RADIO with one and with two input normalizations (upstream applies two)"
        $PY -m vla.nemotron_vla.encoder_checks --demos "$R/data/metaworld" --out "$R/encoder_checks.json" \
            --device cuda || fail "encoder checks"
    fi
}
if has features; then
    run_bg features_metaworld 0 features_metaworld
    run_bg features_so101 1 features_so101
    run_bg encoder_checks 2 encoder_checks
    wait_bg
fi

train() {  # name features slices [flags ...]
    local name=$1 feats=$2 slices=$3
    shift 3
    [[ -f $R/ckpt/$name.pt ]] && { tail -1 "$R/train_$name.log"; return 0; }
    step "train: $name"
    $PY -m vla.nemotron_vla.train --features "$feats" --out "$R/ckpt" --name "$name" --repeat 2 \
        $(opt --state-slices "$slices") "$@" $(opt --epochs "$EPOCHS") > "$R/train_$name.log" 2>&1 \
        || { tail -30 "$R/train_$name.log" >&2; fail "training $name"; }
    tail -1 "$R/train_$name.log"
}
if has train; then
    run_bg metaworld 0 train metaworld "$R/features/metaworld.npz" ""
    run_bg so101_vision 1 train so101_vision "$R/features/so101.npz" "0:12,18:24" --normalize
    run_bg so101_state 2 train so101_state "$R/features/so101.npz" "0:15,18:24" --normalize
    # The same as so101_state, with the mean of the training instruction vectors subtracted (README, section 10)
    run_bg so101_state_centered 3 train so101_state_centered "$R/features/so101.npz" "0:15,18:24" --normalize --text-center
    wait_bg
fi

eval_metaworld() {
    if [[ ! -f $R/eval/metaworld/metaworld_eval.json ]]; then
        step "eval: MetaWorld"
        $PY -m vla.nemotron_vla.metaworld_stage eval --checkpoint "$R/ckpt/metaworld.pt" --out "$R/eval/metaworld" \
            $(opt --episodes "$MW_EVAL") > "$R/eval_metaworld.log" 2>&1 \
            || { tail -30 "$R/eval_metaworld.log" >&2; fail "MetaWorld evaluation"; }
    fi
}
deploy() {  # variant: the VLA server on this process's GPU, CPU MuJoCo as its client
    local v=$1 port_file=$R/eval/$1.port server status server_status
    [[ -f $R/eval/$v/deploy.json ]] && return 0
    step "eval: $v in CPU MuJoCo, VLA server on the GPU"
    mkdir -p "$R/eval/$v" && rm -f "$port_file"
    $PY -m vla.nemotron_vla.serve --checkpoint "$R/ckpt/$v.pt" --port-file "$port_file" > "$R/serve_$v.log" 2>&1 &
    server=$!
    "$PGPY" -m vla.nemotron_vla.so101_sim deploy --port-file "$port_file" --out "$R/eval/$v" \
        $(opt --episodes "$SO_EVAL") > "$R/deploy_$v.log" 2>&1
    status=$?
    wait $server
    server_status=$?
    [[ $status == 0 && $server_status == 0 ]] || {
        tail -20 "$R/deploy_$v.log" "$R/serve_$v.log" >&2; fail "deployment $v"; }
}
if has eval; then
    run_bg eval_metaworld 0 eval_metaworld
    run_bg so101_vision 1 deploy so101_vision
    run_bg so101_state 2 deploy so101_state
    run_bg so101_state_centered 3 deploy so101_state_centered
    wait_bg
    grep "^\[eval\] [a-z]*:" "$R/eval_metaworld.log"
    for v in so101_vision so101_state so101_state_centered; do
        echo "[nemotron_vla] $v:"
        grep "^\[deploy\] [a-z]*:" "$R/deploy_$v.log"
        tail -1 "$R/serve_$v.log"
    done
fi

if has report; then
    step "report -> $OUT"
    $PY -m vla.nemotron_vla.report --run "$R" --out "$OUT" --expert "${EXPERT:-}" || fail "report"
fi
step "done"
