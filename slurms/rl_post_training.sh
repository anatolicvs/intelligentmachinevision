#!/bin/bash
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
# GPU: GPUs with graphics units: the env actors render 2 cameras for each step (README, section 6.4)
#SBATCH --job-name=rl_post_training
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# RL post-training of the Nemotron-VLA head in the SO-101 scene (vla/rl_post_training/README.md). From the
# repository root:
#
#   sbatch slurms/rl_post_training.sh
#   sbatch --export=ALL,SMOKE=1,RUN=smoke slurms/rl_post_training.sh
#   sbatch --export=ALL,STAGES="eval report" slurms/rl_post_training.sh
#
# Needs, one time: vla/nemotron_vla/install_env.sh, its fetch, its pipeline run (checkpoints in $NVLA/runs/main),
# and vla/rl_post_training/install_env.sh (the two Ray overlays).
#
# The job uses the whole node. Each RL run gets one GPU (its inference actor and its learner share it) and an
# equal share of the cores for its env actors; the runs of a stage run in parallel, one for each GPU.
#
# Stages (each one skips work whose output exists; a stopped RL run continues from its state.pt):
#   check   overlays, pins, GPUs, the unit tests of both lessons
#   bench   in parallel: sync, sync again (repeat digest), async, async with a killed env actor (fault test)
#   repeat  in parallel: the sync mode twice with RADIO in FP32 and twice in TF32, with a hash of each step
#           (RL_TRACE=1); repeat.py finds the first step where two runs differ and what differs there
#   batching in parallel: async with a 30 ms batch wait, sync and async with 32 env actors (batch size and speed)
#   scale   in parallel: sync with 32, 64 and 96 env actors for each GPU (8 rollouts for each 8 actors in an
#           update) and async with 64; GPU memory and env steps/s for each run
#   more    GRPO and GDPO, seed 0, with 64 env actors and 64 rollouts for each update (twice the batch of train),
#           each with the learning rate of pins.py (3e-5) and with 10 times that rate; MORE_ITER updates, in the
#           faster mode of the scale stage
#   train   GRPO and GDPO from so101_state, seeds 0 and 1, async, in parallel; policies every EXPORT_EVERY updates
#   eval    the deploy protocol of vla/nemotron_vla (serve.py + so101_sim.py deploy) for the start checkpoint and
#           every exported policy, all in parallel over the GPUs and cores
#   report  results/summary.json, figures, videos, GPU utilization
#
# Settings:
#   STAGES        Default "check bench repeat batching train scale more eval report" (a stopped job continues
#                 when you submit it again)
#   RUN           run folder under $RL/runs. Default "main"
#   SEEDS         Default "0 1"
#   ITERATIONS    updates of each training run. Default: pins.RL["iterations"]
#   EXPORT_EVERY  Default 50 (smoke: 1)
#   MORE_ITER     updates of each run of the more stage. Default 150
#   SMOKE=1       a small run of every stage: 4 env actors, short episodes, 2 updates, 1 evaluation episode

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO" || exit 1
NVLA=${NEMOTRON_VLA_ROOT:-$IMV_DATA/nemotron_vla}
export NEMOTRON_VLA_ROOT=$NVLA
RL=${RL_POST_TRAINING_ROOT:-$NVLA/rl_post_training}
export RL_POST_TRAINING_ROOT=$RL
STAGES=${STAGES:-check bench repeat batching train scale more eval report}
BENCH_ACTORS=${BENCH_ACTORS:-16}          # a divisor of the 32 episodes of one update: the sync mode runs 2 full waves
RUN=${RUN:-main}
SEEDS=${SEEDS:-0 1}
SMOKE=${SMOKE:-0}
R=$RL/runs/$RUN
PY=$RL/venv_policy/bin/python             # policy overlay: driver, inference actor, learner
SIMPY=$RL/venv_sim/bin/python             # simulator overlay: env actors (Ray py_executable)
NVPY=$NVLA/venv/bin/python                # the deploy protocol: serve.py
PGPY=$NVLA/playground_src/.venv/bin/python   # the deploy protocol: so101_sim.py deploy
START=${START:-$NVLA/runs/main/ckpt/so101_state.pt}
OUT=$REPO/vla/rl_post_training/results
[[ $SMOKE == 1 ]] && OUT=$R/results
mkdir -p "$R" "$OUT" || exit 1

export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH
export PYTHONPATH=$REPO

NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
(( NGPU >= 1 )) || { echo "[rl_post_training] no GPU" >&2; exit 1; }
NCPU=${SLURM_CPUS_ON_NODE:-$(nproc)}
(( $(nproc) > NCPU )) && NCPU=$(nproc)        # the job gets the whole node
if [[ $SMOKE == 1 ]]; then
    SMALL=(--group-size 2 --groups-per-batch 2 --episode-steps 20 --save-every 1)
    ITER=${ITERATIONS:-2}; BENCH_ITER=2; FAULT_AT=1; EVAL_EP=1; SEEDS=${SEEDS% *}; EXPORT_EVERY=${EXPORT_EVERY:-1}
else
    SMALL=()
    ITER=${ITERATIONS:-}; BENCH_ITER=3; FAULT_AT=1; EVAL_EP=""; EXPORT_EVERY=${EXPORT_EVERY:-50}
fi
opt() { [[ -n $2 ]] && echo "$1 $2"; }

has() { [[ " $STAGES " == *" $1 "* ]]; }
step() { echo "[rl_post_training] $(date +%H:%M:%S) $*"; echo "$(date +%s) ${SLURM_JOB_ID:-manual} $*" >> "$R/stages.txt"; }
fail() { echo "[rl_post_training] FAILED: $*" >&2; exit 1; }
step "job ${SLURM_JOB_ID:-manual} node $(hostname) gpus $NGPU cores $NCPU stages: $STAGES run: $R smoke: $SMOKE"

# GPU utilization of the whole job, every 30 s, into the run folder.
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 \
    >> "$R/gpu_util_${SLURM_JOB_ID:-manual}.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

# One RL run: rlrun NAME GPU ENV_ACTORS [run.py options]. Skips a finished run; continues a stopped one.
rlrun() {
    local name=$1 gpu=$2 actors=$3
    shift 3
    [[ -f $R/$name/run.json ]] && { tail -1 "$R/$name.log"; return 0; }
    local -a args=("$@")
    local k shown=$actors
    for (( k = 0; k + 1 < ${#args[@]}; k++ )); do [[ ${args[k]} == --env-actors ]] && shown=${args[k+1]}; done
    echo "[rl_post_training] $(date +%H:%M:%S) rl: $name on GPU $gpu with $shown env actors"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" -m vla.rl_post_training.run --out "$R/$name" --checkpoint "$START" \
        --sim-python "$SIMPY" --env-actors "$actors" --resume "${SMALL[@]}" "$@" >> "$R/$name.log" 2>&1 \
        || { tail -30 "$R/$name.log" >&2; return 1; }
    tail -1 "$R/$name.log"
}

# Run "name|options" specs in waves of NGPU runs, one GPU each; the env actors share the cores of a wave.
wave() {
    local -a specs=("$@")
    local i=0 n=${#specs[@]}
    while (( i < n )); do
        local par=$(( n - i < NGPU ? n - i : NGPU ))
        local actors=$(( NCPU / par - 4 ))
        [[ -n ${WAVE_ACTORS:-} ]] && actors=$WAVE_ACTORS
        [[ $SMOKE == 1 ]] && actors=4
        local -a pids=()
        for (( g = 0; g < par; g++ )); do
            local spec=${specs[$((i + g))]}
            # shellcheck disable=SC2086
            rlrun "${spec%%|*}" "$g" "$actors" ${spec#*|} &
            pids+=($!)
        done
        for p in "${pids[@]}"; do wait "$p" || return 1; done
        i=$(( i + par ))
    done
}

if has check; then
    step "check"
    [[ -x $PY && -x $SIMPY ]] || fail "run vla/rl_post_training/install_env.sh first"
    [[ -f $START ]] || fail "no start checkpoint $START: run slurms/nemotron_vla.sh first"
    "$NVPY" -m vla.nemotron_vla.fetch --verify || fail "pinned model files"
    "$PY" - <<'PY' || fail "GPU check"
import torch, ray, prometheus_client
from vla.rl_post_training import pins
assert torch.cuda.is_available(), "no CUDA device"
caps = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
assert min(caps) >= (8, 0), f"compute capability {caps}: use an Ampere GPU or newer"
assert ray.__version__ == pins.RAY_VERSION, ray.__version__
print(f"[check] {torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}, torch {torch.__version__}, "
      f"ray {ray.__version__}")
PY
    "$PY" -m pytest -q -p no:cacheprovider vla/rl_post_training/tests vla/nemotron_vla/tests > "$R/tests.log" 2>&1 \
        || { tail -30 "$R/tests.log" >&2; fail "unit tests"; }
    tail -1 "$R/tests.log"
fi

if has bench; then
    step "bench: sync, sync again, async, async with a fault; in parallel, $BENCH_ACTORS env actors each"
    "$PY" -m vla.rl_post_training.precision --out "$R/precision.json" || fail "RADIO precision check"
    WAVE_ACTORS=$BENCH_ACTORS wave "bench_sync_a|--algo grpo --mode sync --seed 0 --iterations $BENCH_ITER" \
         "bench_sync_b|--algo grpo --mode sync --seed 0 --iterations $BENCH_ITER" \
         "bench_async|--algo grpo --mode async --seed 0 --iterations $BENCH_ITER" \
         "bench_fault|--algo grpo --mode async --seed 0 --iterations $((BENCH_ITER + 1)) --fault-at $FAULT_AT" \
        || fail "bench (see $R/bench_*.log)"
    "$PY" - "$R" <<'PY'
import json, sys, pathlib
r = pathlib.Path(sys.argv[1])
a, b = (json.loads((r / f"bench_sync_{x}" / "run.json").read_text()) for x in "ab")
same = a["run_digest"] == b["run_digest"] and a["policy_weights_digest"] == b["policy_weights_digest"]
print(f"[bench] sync repeat: run digest {a['run_digest'][:16]} / {b['run_digest'][:16]} identical = {same}")
PY
fi

if has repeat; then
    step "repeat: sync twice with RADIO FP32, twice with TF32; a hash of each step; in parallel"
    export RL_TRACE=1
    specs=()
    for p in fp32 tf32; do
        for x in a b; do
            specs+=("repeat_${p}_$x|--algo grpo --mode sync --seed 0 --iterations $BENCH_ITER --radio-precision $p")
        done
    done
    WAVE_ACTORS=$BENCH_ACTORS wave "${specs[@]}" || fail "repeat (see $R/repeat_*.log)"
    unset RL_TRACE
    for p in fp32 tf32; do
        "$PY" -m vla.rl_post_training.repeat --a "$R/repeat_${p}_a" --b "$R/repeat_${p}_b" --out "$R/repeat_$p.json" \
            || fail "repeat comparison"
    done
fi

if has batching; then
    step "batching: async with a 30 ms wait; sync and async with 32 env actors; in parallel"
    WAVE_ACTORS=$BENCH_ACTORS wave \
        "bench_async_wait30|--algo grpo --mode async --seed 0 --iterations $BENCH_ITER --max-wait-ms 30" \
        "bench_sync_32|--algo grpo --mode sync --seed 0 --iterations $BENCH_ITER --env-actors 32" \
        "bench_async_32|--algo grpo --mode async --seed 0 --iterations $BENCH_ITER --env-actors 32" \
        "bench_async_32_wait30|--algo grpo --mode async --seed 0 --iterations $BENCH_ITER --env-actors 32 --max-wait-ms 30" \
        || fail "batching (see $R/bench_*.log)"
fi

if has scale; then
    step "scale: sync with 32, 64, 96 env actors for each GPU, async with 64; in parallel"
    WAVE_ACTORS=$BENCH_ACTORS wave \
        "scale_sync_32|--algo grpo --mode sync --seed 0 --iterations $BENCH_ITER --env-actors 32 --groups-per-batch 4" \
        "scale_sync_64|--algo grpo --mode sync --seed 0 --iterations $BENCH_ITER --env-actors 64 --groups-per-batch 8" \
        "scale_sync_96|--algo grpo --mode sync --seed 0 --iterations $BENCH_ITER --env-actors 96 --groups-per-batch 12" \
        "scale_async_64|--algo grpo --mode async --seed 0 --iterations $BENCH_ITER --env-actors 64 --groups-per-batch 8 --max-wait-ms 30" \
        || fail "scale (see $R/scale_*.log)"
fi

if has train; then
    step "train: GRPO and GDPO, seeds $SEEDS, in parallel"
    specs=()
    for s in $SEEDS; do
        for a in grpo gdpo; do
            specs+=("${a}_s$s|--algo $a --mode async --seed $s --export-every $EXPORT_EVERY $(opt --iterations "$ITER")")
        done
    done
    wave "${specs[@]}" || fail "a training run failed (see $R/*.log)"
fi

if has more; then
    MORE_MODE=$("$PY" - "$R" <<'PY'
import json, pathlib, sys
r = pathlib.Path(sys.argv[1])
speed = {m: json.loads((r / f"scale_{m}_64" / "run.json").read_text())["env_steps_per_second"]
         for m in ("sync", "async") if (r / f"scale_{m}_64" / "run.json").is_file()}
print(max(speed, key=speed.get) if speed else "async")
PY
)
    step "more: GRPO and GDPO, seed 0, 64 env actors, 64 rollouts for each update, learning rate 3e-5 and 3e-4, ${MORE_ITER:-150} updates, $MORE_MODE"
    WAIT=(); [[ $MORE_MODE == async ]] && WAIT=(--max-wait-ms 30)
    specs=()
    for a in grpo gdpo; do
        common="--algo $a --mode $MORE_MODE --seed 0 --env-actors 64 --groups-per-batch 8 ${WAIT[*]} --export-every $EXPORT_EVERY --iterations ${MORE_ITER:-150}"
        specs+=("${a}_b64_s0|$common" "${a}_b64lr10_s0|$common --lr 3e-4")
    done
    WAVE_ACTORS=64 wave "${specs[@]}" || fail "a run of the more stage failed (see $R/*_b64_*.log)"
fi

# The deploy protocol of vla/nemotron_vla, unchanged: serve.py (lesson env) + so101_sim.py deploy (Playground env).
deploy() {  # name checkpoint gpu
    local name=$1 ckpt=$2 gpu=$3 port=$R/eval/$1.port
    [[ -f $R/eval/$name/deploy.json ]] && return 0
    mkdir -p "$R/eval/$name" && rm -f "$port"
    CUDA_VISIBLE_DEVICES=$gpu "$NVPY" -m vla.nemotron_vla.serve --checkpoint "$ckpt" --port-file "$port" \
        > "$R/eval/serve_$name.log" 2>&1 &
    local server=$!
    MUJOCO_EGL_DEVICE_ID=$gpu MKL_CBWR=COMPATIBLE ATEN_CPU_CAPABILITY=default "$PGPY" -m vla.nemotron_vla.so101_sim \
        deploy --port-file "$port" --out "$R/eval/$name" $(opt --episodes "$EVAL_EP") > "$R/eval/deploy_$name.log" 2>&1
    local status=$?
    wait $server
    local sstatus=$?
    [[ $status == 0 && $sstatus == 0 ]] || { tail -20 "$R/eval/deploy_$name.log" "$R/eval/serve_$name.log" >&2; return 1; }
}
if has eval; then
    step "eval: deploy protocol for the start checkpoint and every exported policy, in parallel"
    mkdir -p "$R/eval"
    jobs_=("start_so101_state|$START")
    for d in "$R"/grpo_* "$R"/gdpo_*; do                  # every training run (train and more stages)
        [[ -d $d && -f $d/policy.pt ]] || continue
        n=$(basename "$d")
        for f in "$d"/policy_it*.pt; do
            [[ -f $f ]] && { b=$(basename "$f" .pt); jobs_+=("${n}_${b#policy_}|$f"); }
        done
        jobs_+=("$n|$d/policy.pt")
    done
    pids=()
    g=0
    for j in "${jobs_[@]}"; do
        gpu=$(( g % NGPU ))            # count in this shell: an expansion after "&" runs in the child
        g=$(( g + 1 ))
        deploy "${j%%|*}" "${j#*|}" "$gpu" &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || fail "a deployment failed (see $R/eval/*.log)"; done
    grep -H "^\[deploy\] [a-z]*:" "$R"/eval/deploy_*.log
fi

if has report; then
    step "report -> $OUT"
    "$PY" -m vla.rl_post_training.report --run "$R" --out "$OUT" || fail "report"
fi
step "done"
