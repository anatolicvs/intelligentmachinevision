#!/bin/bash
#SBATCH --time=0-14:00:00
#SBATCH --nodes=1
# GPU: 4 GPUs with 80 GB or more for the ZeRO-2 fine-tuning of a 5.4B model; the run used 4 x H200 NVL
#SBATCH --job-name=sagevla_a2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The SageVLA-A2 lesson (vla/sagevla_a2/README.md), end to end. Submit from the repository root:
#
#   sbatch slurms/sagevla_a2.sh
#   sbatch --export=ALL,SMOKE=1,RUN=smoke slurms/sagevla_a2.sh
#   sbatch --export=ALL,STAGES="eval report",RUN=main slurms/sagevla_a2.sh
#
# Install one time, on a machine with internet (the job itself runs offline):
#   bash vla/sagevla_a2/install_env.sh
#   $IMV_DATA/sagevla_a2/venv/bin/python -m vla.sagevla_a2.fetch
# The SO-101 scene and its Playground environment come from vla/nemotron_vla (install_env.sh there).
# The expert and the reference demonstrations come from a finished run of slurms/nemotron_vla.sh.
#
# Stages (check and report always run; the others skip work whose output exists, delete it to run them again):
#   check     pinned files, environments, GPUs
#   collect   expert demonstrations in parallel over the cores (Playground env): DEMOS_PER_GOAL of pins.py for
#             each goal, plus 10 held-out episodes
#   convert   LeRobot v3.0 data set with language segments; delta statistics (upstream util script)
#   openloop  upstream tests/openloop_sagevla_a2.py on the held-out episodes: the base model, 2 GPUs at once
#   probe     a few training steps with the batch sizes of TRAIN["batch_probe"] in turn, until one is over
#             TRAIN["memory_cap"]: GPU memory and samples/s (vla/sagevla_a2/probe.py). It keeps the fastest
#             batch size at or under the cap
#   train     upstream lerobot_train.py through accelerate + DeepSpeed ZeRO-2, all GPUs, with the probe batch
#             size and TRAIN["samples"] / (batch size x GPUs) steps
#   eval      closed loop in CPU MuJoCo: EVAL_SERVERS_PER_GPU policy servers of each model on each GPU, each
#             with its own client; next to it, the open-loop check of the fine-tuned model
#   bench     latency of one chunk with one model alone on a GPU (fine-tuned bfloat16 on GPU 0, float16 on
#             GPU 1, base bfloat16 on GPU 2), both reasoning modes, and the float16 - bfloat16 action difference
#   report    vla/sagevla_a2/results: summary.json, tables, figures
#
# The job gets the whole node. $R/gpu_util_JOB.csv records the use of each GPU every 30 s.
#
# Settings:
#   STAGES   default "check collect convert openloop probe train eval bench report"
#   RUN      run folder under $SVLA/runs. Default "main"
#   STEPS    training steps. Default: TRAIN["samples"] / (batch size x GPUs) of vla/sagevla_a2/pins.py
#   BATCH    batch size per GPU. Default: the choice of the probe stage, else TRAIN["batch_size"]
#   PROBE_BATCHES  batch sizes of the probe stage. Default: TRAIN["batch_probe"]
#   SMOKE=1  a small run of every stage: 6 demonstrations, 2 held-out, 8 steps, 1 episode for each condition,
#            one server of each model on each GPU; no probe unless PROBE_BATCHES is set

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO" || exit 1
SVLA=${SAGEVLA_A2_ROOT:-$IMV_DATA/sagevla_a2}
NVLA=${NEMOTRON_VLA_ROOT:-$IMV_DATA/nemotron_vla}
export SAGEVLA_A2_ROOT=$SVLA NEMOTRON_VLA_ROOT=$NVLA
STAGES=${STAGES:-check collect convert openloop probe train eval bench report}
RUN=${RUN:-main}
SMOKE=${SMOKE:-0}
R=$SVLA/runs/$RUN
PY=$SVLA/venv/bin/python
SRC=$SVLA/src
PGPY=$NVLA/playground_src/.venv/bin/python
EXPERT=$NVLA/expert/seed0/model_999.pt
OUT=$REPO/vla/sagevla_a2/results
mkdir -p "$R/logs" || exit 1
pin() { env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH="$REPO" "$PY" -c "from vla.sagevla_a2 import pins; print($1)"; }
STEPS=${STEPS:-}
BATCH=${BATCH:-}
DATASET=$(pin 'pins.DATASET_REPO_ID')
HELDOUT=${DATASET}_heldout
if [[ $SMOKE == 1 ]]; then
    PER_GOAL=3; HELD_FIRST=6; HELD_PER_GOAL=4; STEPS=8; EVAL_PER_GOAL=1; EVAL_PER_GPU=${EVAL_PER_GPU:-1}; OUT=$R/results
    DATASET=${DATASET}_smoke; HELDOUT=${HELDOUT}_smoke
else
    PER_GOAL=$(pin 'pins.DEMOS_PER_GOAL'); HELD_FIRST=$((2 * PER_GOAL))
    HELD_PER_GOAL=$((PER_GOAL + $(pin 'pins.HELDOUT_PER_GOAL'))); EVAL_PER_GOAL=20
    EVAL_PER_GPU=${EVAL_PER_GPU:-$(pin "pins.EVAL_SERVERS_PER_GPU")}
fi

# Offline Hugging Face, no user site packages, EGL rendering, the CPU settings of vla/nemotron_vla (section 11).
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
export HF_HOME=$SVLA/hf_home HF_LEROBOT_HOME=$SVLA/lerobot
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MKL_CBWR=COMPATIBLE ATEN_CPU_CAPABILITY=default
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
unset PYTHONPATH
export PYTHONPATH=$REPO
# FFmpeg 7.1 libraries for torchcodec (install_env.sh step 4): only for the lesson commands that read the data set.
FFMPEG_LIB=$SVLA/ffmpeg/.pixi/envs/default/lib
lpy() { LD_LIBRARY_PATH=$FFMPEG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} "$@"; }
# tilelang (the backward pass of the gated delta rule on Hopper GPUs, env/requirements.in) compiles its kernels
# with nvcc and needs the CUDA runtime headers. Default: the newest complete CUDA 12 toolkit under /usr/local
# (torch is a CUDA 12.8 build), else the newest complete toolkit there.
if [[ -z ${CUDA_HOME:-} ]]; then
    for d in $(ls -d /usr/local/cuda-12.* 2> /dev/null | sort -rV) $(ls -d /usr/local/cuda-* 2> /dev/null | sort -rV); do
        [[ -x $d/bin/nvcc && -f $d/include/cuda_runtime.h ]] && { export CUDA_HOME=$d; break; }
    done
fi
NGPU=$(nvidia-smi -L 2> /dev/null | grep -c "^GPU")
NCPU=${SLURM_CPUS_ON_NODE:-$(nproc)}
step() { echo "[sagevla_a2] $(date +%H:%M:%S) $*"; }
fail() { echo "[sagevla_a2] FAILED: $*" >&2; exit 1; }
has() { [[ " $STAGES " == *" $1 "* ]]; }
step "job ${SLURM_JOB_ID:-manual} node $(hostname) gpus $NGPU cpus $NCPU stages: $STAGES run: $R smoke: $SMOKE demos per goal: $PER_GOAL steps: ${STEPS:-from samples} batch: ${BATCH:-from probe}"

if command -v nvidia-smi > /dev/null; then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 30 \
        >> "$R/gpu_util_${SLURM_JOB_ID:-manual}.csv" 2> /dev/null &
    GPU_LOG=$!
    trap 'kill $GPU_LOG 2> /dev/null' EXIT
fi

if has check; then
    step "check"
    [[ -x $PY && -x $PGPY && -f $EXPERT && -d $FFMPEG_LIB ]] || fail "environments or expert missing (install_env.sh here and in vla/nemotron_vla; the expert comes from slurms/nemotron_vla.sh)"
    lpy "$PY" -c "import torchcodec.decoders" || fail "torchcodec does not load with $FFMPEG_LIB"
    [[ "$(cat "$SRC/.commit")" == "$(pin 'pins.UPSTREAM_COMMIT')" ]] || fail "$SRC is not the pinned upstream commit"
    "$PY" -m vla.sagevla_a2.fetch --verify || fail "fetch --verify"
    "$PY" -c "import torch; print('[check] torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count(), 'x', torch.cuda.get_device_name(0))" || fail "torch"
    # The gated delta rule of fla on this GPU: forward and backward against the float32 reference (check_fla.py).
    CUDA_VISIBLE_DEVICES=0 "$PY" -m vla.sagevla_a2.check_fla --out "$R/check_fla.json" > "$R/logs/check_fla.log" 2>&1 \
        || { tail -20 "$R/logs/check_fla.log"; fail "check_fla (CUDA_HOME=${CUDA_HOME:-unset})"; }
    echo "[check] CUDA_HOME ${CUDA_HOME:-unset}; $(tail -1 "$R/logs/check_fla.log")"
fi

if has collect; then
    W=$(( NCPU > 8 ? NCPU - 4 : NCPU ))
    if [[ ! -f $R/demos/demos.json ]]; then
        step "collect: $((2 * PER_GOAL)) expert episodes, $W workers"
        "$PGPY" -m vla.sagevla_a2.collect --expert "$EXPERT" --out "$R/demos" --per-goal $PER_GOAL --workers $W \
            --gpus "$NGPU" --compare "$NVLA/runs/main/data/so101/demos.json" > "$R/logs/collect.log" 2>&1 \
            || { tail -30 "$R/logs/collect.log"; fail collect; }
        tail -2 "$R/logs/collect.log"
    fi
    if [[ ! -f $R/heldout/demos.json ]]; then
        step "collect: held-out episodes from index $HELD_FIRST"
        "$PGPY" -m vla.sagevla_a2.collect --expert "$EXPERT" --out "$R/heldout" --per-goal $HELD_PER_GOAL \
            --first $HELD_FIRST --workers 16 --gpus "$NGPU" > "$R/logs/collect_heldout.log" 2>&1 \
            || { tail -30 "$R/logs/collect_heldout.log"; fail "collect heldout"; }
        tail -1 "$R/logs/collect_heldout.log"
    fi
fi

STATS=$HF_LEROBOT_HOME/stats/delta/$DATASET/stats.json
if has convert; then
    if [[ ! -f $HF_LEROBOT_HOME/$DATASET/meta/conversion.json ]]; then
        step "convert -> $HF_LEROBOT_HOME/$DATASET"
        lpy "$PY" -m vla.sagevla_a2.convert --demos "$R/demos" --repo-id "$DATASET" --threads 32 > "$R/logs/convert.log" 2>&1 \
            || { tail -30 "$R/logs/convert.log"; fail convert; }
        lpy "$PY" -m vla.sagevla_a2.convert --demos "$R/heldout" --repo-id "$HELDOUT" --threads 16 > "$R/logs/convert_heldout.log" 2>&1 \
            || { tail -30 "$R/logs/convert_heldout.log"; fail "convert heldout"; }
        tail -1 "$R/logs/convert.log"
    fi
    if [[ ! -f $STATS ]]; then
        step "stats (upstream util_scripts/compute_norm_stats_single.py, delta, chunk 50)"
        (cd "$SRC" && lpy "$PY" util_scripts/compute_norm_stats_single.py --action_mode delta --chunk_size 50 \
            --repo_id "$DATASET") > "$R/logs/stats.log" 2>&1 || { tail -30 "$R/logs/stats.log"; fail stats; }
    fi
fi

BASE=$SVLA/hf_home/hub/models--InternRobotics--SageVLA-A2-base/snapshots/$(pin 'pins.HF["base"]["revision"]')
openloop() {  # name checkpoint stats gpu [generate fields]
    local name=$1 ckpt=$2 stats=$3 gpu=$4; shift 4
    [[ -f $R/openloop/$name/metrics.json ]] && return 0
    (cd "$SRC" && CUDA_VISIBLE_DEVICES=$gpu lpy "$PY" tests/openloop_sagevla_a2.py --ckpt-path "$ckpt" \
        --dataset-root "$HF_LEROBOT_HOME/$HELDOUT" --stats-path "$stats" --action-mode delta \
        --out-dir "$R/openloop/$name" --num-episodes 10 --max-samples-per-episode 0 ${1:+--generate "$@"}) \
        > "$R/logs/openloop_$name.log" 2>&1
}
if has openloop; then
    step "open loop, base model (zero-shot) on the held-out episodes: action only on GPU 0, text on GPU 1"
    openloop base_none "$BASE" "$STATS" 0 & P0=$!
    openloop base_text "$BASE" "$STATS" $((1 % NGPU)) Memory Scene Subtask & P1=$!
    wait $P0 || { tail -30 "$R/logs/openloop_base_none.log"; fail "openloop base_none"; }
    wait $P1 || { tail -30 "$R/logs/openloop_base_text.log"; fail "openloop base_text"; }
    grep -h "Average MSE" "$R"/logs/openloop_base_*.log
fi

FT=$R/train/checkpoints/last/pretrained_model
PROBE=$R/probe
tp() { pin "pins.TRAIN['$1']"; }
choice() { pin "__import__('json').load(open('$PROBE/probe.json'))['choice']['batch_per_gpu']"; }
TIMEOUT=()
train_cmd() {  # output-dir batch steps warmup log-freq save(true|false); run it from $SRC
    # The arguments of upstream launch/sagevla_a2_finetune.sh (lines 68 to 120); our changes: batch size and steps
    # (probe stage), warmup, save and log frequency, SDPA attention (no flash-attn), local checkpoint, wandb off,
    # 16 loader workers.
    local port=$((20000 + RANDOM % 20000))
    LD_LIBRARY_PATH=$FFMPEG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} "${TIMEOUT[@]}" "$SVLA/venv/bin/accelerate" launch \
        --use_deepspeed --deepspeed_config_file=configs/deepspeed/zero2.json --deepspeed_multinode_launcher=standard \
        --zero3_init_flag=false --num_processes="$NGPU" --num_machines=1 --machine_rank=0 \
        --main_process_ip=127.0.0.1 --main_process_port=$port \
        src/lerobot/scripts/lerobot_train.py \
        --output_dir="$1" --num_workers=16 --job_name="sagevla_a2_so101_$RUN" \
        --policy.type=sagevla_a2 --policy.repo_id=lerobot_lab/sagevla_a2 --policy.pretrained_path="$BASE" \
        --policy.push_to_hub=false --policy.vlm_model_name_or_path=Qwen/Qwen3.5-4B --policy.dtype=bfloat16 \
        --policy.attn_implementation="$(tp attn_implementation)" \
        --policy.gradient_checkpointing=true --policy.gradient_checkpointing_decoder_uncheckpointed_full_layers=8 \
        --policy.optimizer_type=muon --policy.optimizer_lr="$(tp lr)" \
        --policy.scheduler_warmup_steps="$4" --policy.scheduler_decay_steps="$3" \
        --policy.scheduler_decay_lr="$(tp decay_lr)" \
        --dataset.type=sagevla_a2 --dataset.repo_id="$DATASET" --dataset.action_mode=delta \
        --dataset.use_external_stats=true --dataset.external_stats_path="$STATS" \
        --seed="$(tp seed)" --batch_size="$2" --steps="$3" --save_freq="$3" --save_checkpoint="$6" \
        --log_freq="$5" --wandb.enable=false
}

if has probe && [[ -z $BATCH && ! -f $FT/model.safetensors && ! -f $PROBE/probe.json ]] \
        && [[ $SMOKE != 1 || -n ${PROBE_BATCHES:-} ]]; then
    CAP=$(tp memory_cap)
    PSTEPS=$(tp probe_steps)
    BATCHES=${PROBE_BATCHES:-$(pin "' '.join(map(str, pins.TRAIN['batch_probe']))")}
    step "probe: $PSTEPS steps with each batch size per GPU of: $BATCHES (memory cap $CAP)"
    for b in $BATCHES; do
        d=${PROBE:?}/b$b
        rm -rf "${d:?}" && mkdir -p "$d"
        nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits \
            -lms 1000 > "$d/gpu.csv" 2> /dev/null &
        SMI=$!
        (cd "$SRC" && TIMEOUT=(timeout -k 60 1800) && train_cmd "$d/out" "$b" "$PSTEPS" 2 1 false) > "$d/train.log" 2>&1
        rc=$?
        kill $SMI 2> /dev/null; wait $SMI 2> /dev/null
        pkill -f -- "--output_dir=$d/out" 2> /dev/null; sleep 10
        rm -rf "${d:?}/out"
        "$PY" -m vla.sagevla_a2.probe --summarize "$d" --batch "$b" --gpus "$NGPU" --status $rc
        kind=$("$PY" -m vla.sagevla_a2.probe --kind "$d")
        [[ $kind == oom ]] && break
        [[ $kind == ok ]] || { sed 's/\x1b\[[0-9;]*m//g' "$d/train.log" | grep -E "Error|error" | tail -5
                               fail "probe: batch $b failed, not out of memory (see $d/train.log)"; }
        "$PY" -m vla.sagevla_a2.probe --over-cap "$d" --cap "$CAP" && break
    done
    "$PY" -m vla.sagevla_a2.probe --pick "$PROBE" --cap "$CAP" > /dev/null || fail "probe: no run ended well (see $PROBE/b*/train.log)"
    step "probe: batch $(choice) per GPU"
fi

if has train && [[ ! -f $FT/model.safetensors ]]; then
    if [[ -z $BATCH && -f $PROBE/probe.json ]]; then BATCH=$(choice); fi
    BATCH=${BATCH:-$(tp batch_size)}
    GB=$((BATCH * NGPU))
    STEPS=${STEPS:-$(( ($(tp samples) + GB - 1) / GB ))}
    WARMUP=$([[ $SMOKE == 1 ]] && echo 2 || pin "round($STEPS * pins.TRAIN['warmup_fraction'])")
    LOG_FREQ=$([[ $SMOKE == 1 ]] && echo 1 || tp log_freq)
    step "train: $STEPS steps, batch $BATCH per GPU on $NGPU GPUs ($GB samples per step), warmup $WARMUP, ZeRO-2 + Muon"
    rm -rf "${R:?}/train"
    printf '{"batch_per_gpu": %s, "gpus": %s, "global_batch": %s, "steps": %s, "warmup": %s, "log_freq": %s}\n' \
        "$BATCH" "$NGPU" "$GB" "$STEPS" "$WARMUP" "$LOG_FREQ" > "$R/train_plan.json"
    (cd "$SRC" && train_cmd "$R/train" "$BATCH" "$STEPS" "$WARMUP" "$LOG_FREQ" true) > "$R/logs/train.log" 2>&1 \
        || { tail -60 "$R/logs/train.log"; fail train; }
    grep -E "step:|loss" "$R/logs/train.log" | tail -3
fi

# EVAL_PER_GPU policy servers of each model on each GPU (11 GB each), each with its own MuJoCo client: shard s
# runs on GPU s mod NGPU. The first shard on each GPU records 2 videos.
#   eval       fine-tuned checkpoint (the training statistics), reasoning none and text, both instruction sets
#   eval_base  base checkpoint zero-shot (our SO-101 statistics), reasoning none, both instruction sets
eval_set() {  # folder checkpoint stats|"" reasoning...
    local dir=$1 ckpt=$2 stats=$3 shards=$((NGPU * EVAL_PER_GPU)) s g; shift 3
    mkdir -p "$R/$dir"
    for s in $(seq 0 $((shards - 1))); do
        g=$((s % NGPU))
        [[ -f $R/$dir/shard_$s.json ]] && continue
        rm -f "${R:?}/$dir/port_$s"
        CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 "$PY" -m vla.sagevla_a2.serve --checkpoint "$ckpt" \
            --port-file "$R/$dir/port_$s" ${stats:+--stats-path "$stats"} > "$R/logs/serve_${dir}_$s.log" 2>&1 &
        MUJOCO_EGL_DEVICE_ID=$g OMP_NUM_THREADS=2 "$PGPY" -m vla.sagevla_a2.evaluate --port-file "$R/$dir/port_$s" \
            --out "$R/$dir/shard_$s.json" --shard $s --shards $shards --reasoning "$@" \
            --videos $((s < NGPU ? 2 : 0)) --per-goal $EVAL_PER_GOAL > "$R/logs/${dir}_$s.log" 2>&1 &
        EVAL_PIDS+=($!)
    done
}
if has eval; then
    [[ -f $FT/model.safetensors ]] || fail "no fine-tuned checkpoint at $FT"
    step "eval: closed loop (fine-tuned and zero-shot base, $((2 * NGPU * EVAL_PER_GPU)) servers), open loop of the fine-tuned model"
    EVAL_PIDS=()
    eval_set eval "$FT" "$STATS" none text
    eval_set eval_base "$BASE" "$STATS" none
    openloop ft_none "$FT" "$STATS" 0 & OL0=$!
    openloop ft_text "$FT" "$STATS" $((1 % NGPU)) Memory Scene Subtask & OL1=$!
    rc=0
    for p in "${EVAL_PIDS[@]}"; do wait "$p" || rc=1; done
    wait $OL0 || echo "[sagevla_a2] openloop ft_none failed (see $R/logs/openloop_ft_none.log)"
    wait $OL1 || echo "[sagevla_a2] openloop ft_text failed (see $R/logs/openloop_ft_text.log)"
    [[ $rc == 0 ]] || { tail -5 "$R"/logs/eval*_[0-9]*.log; fail eval; }
    grep -h -- "->" "$R"/logs/eval*_[0-9]*.log
fi

if has bench; then
    step "bench: one model alone on each GPU, both reasoning modes"
    mkdir -p "$R/bench"
    EP=$(ls "$R"/heldout/episodes/ep_*.npz | head -1)
    bench() {  # name checkpoint dtype gpu
        [[ -f $R/bench/$1.json ]] && return 0
        CUDA_VISIBLE_DEVICES=$4 "$PY" -m vla.sagevla_a2.bench --checkpoint "$2" --stats-path "$STATS" --episode "$EP" \
            --dtype "$3" --out "$R/bench/$1.json" > "$R/logs/bench_$1.log" 2>&1
    }
    bench ft_bf16 "$FT" bfloat16 0 & B0=$!
    bench ft_fp16 "$FT" float16 $((1 % NGPU)) & B1=$!
    bench base_bf16 "$BASE" bfloat16 $((2 % NGPU)) & B2=$!
    wait $B0 && wait $B1 && wait $B2 || { tail -20 "$R"/logs/bench_*.log; fail bench; }
    "$PY" -m vla.sagevla_a2.bench --compare "$R/bench/ft_bf16.json" "$R/bench/ft_fp16.json" \
        --out "$R/bench/fp16_vs_bf16.json" | tail -20
fi

if has report; then
    step "report -> $OUT"
    "$PY" -m vla.sagevla_a2.report --run "$R" --out "$OUT" > "$R/logs/report.log" 2>&1 \
        || { tail -30 "$R/logs/report.log"; fail report; }
    tail -20 "$R/logs/report.log"
fi
step "done"
