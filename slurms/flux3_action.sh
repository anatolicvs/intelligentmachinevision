#!/bin/bash
#SBATCH --time=0-16:00:00
#SBATCH --nodes=1
# imv-gpu: default  # 4 GPUs with 80 GB or more (one BF16 policy with its encoders needs about 32 GB); no V100. Uses all GPUs of the node
#SBATCH --job-name=flux3_action
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The FLUX 3 Action lesson (vla/flux3_action/README.md), end to end. Submit from the repository root:
#
#   tools/submit.sh --time=02:00:00 --export=ALL,SMOKE=1,RUN=smoke,WPG=1 slurms/flux3_action.sh   # pilot
#   tools/submit.sh slurms/flux3_action.sh
#   tools/submit.sh --export=ALL,STAGES="train2 eval2 report" slurms/flux3_action.sh
#
# Install and download one time, on a machine with internet (the job itself runs offline):
#   bash vla/flux3_action/install_env.sh
#   set -a; source ~/.config/hf/token.env; set +a   # HF_TOKEN; both model repositories are gated
#   $F3/venv/bin/python -m vla.flux3_action.preflight && $F3/venv/bin/python -m vla.flux3_action.fetch
#
# Stages (each one skips work whose output exists; delete the output to run it again):
#   check     local files, environments, GPUs
#   droid     recorded DROID windows: action error, latency and memory of root, gd, sd, fp8r; sampler sweeps
#   collect1  round-1 expert demonstrations in the MuJoCo task (CPU, parallel to droid and zeroshot)
#   zeroshot  the released policy in the MuJoCo task
#   probe     the largest LoRA batch per GPU that fits: 3 optimizer steps for each size of PROBE_BATCHES
#   train1    LoRA on round 1 (torchrun, one rank per GPU)
#   eval1     round-1 adapter on the test seeds and on the mining seeds
#   collect2  round 2 = round 1 + expert demonstrations on the mining seeds that failed (balanced across tasks)
#   control   round 2 with the same number of new demonstrations on random seeds, trained and evaluated
#   train2    LoRA on round 2
#   eval2     round-2 adapter on the test seeds
#   serve     round-2 adapter behind the gateway; the simulation runs on during inference, delay 0/50/150 ms
#   report    JSON tables into vla/flux3_action/results
#
# Settings:
#   STAGES   Default: all stages above, in this order
#   RUN      run folder under $F3/runs. Default "main"
#   SMOKE=1  tiny sizes to test the pipeline and to measure memory and step time
#   WPG         evaluation workers per GPU (each holds one policy, ~39-41 GiB). Default "auto" (3 on >=130 GiB, 2 on >=90 GiB, 1 otherwise)
#   EVAL_BATCH  episodes in lockstep per evaluation worker (one policy call for all). Default 16
#   DROID_BATCH windows per call in the batched DROID run. Default 16
#   BATCH       LoRA batch per GPU. Default "auto": the probe stage picks it
#   SAMPLES     training windows per LoRA run; STEPS = SAMPLES / (BATCH x GPUs). STEPS overrides it

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
F3=${FLUX3_ACTION_ROOT:-$IMV_DATA/flux3_action}
export FLUX3_ACTION_ROOT=$F3
STAGES=${STAGES:-check droid collect1 zeroshot probe train1 eval1 collect2 control train2 eval2 serve report}
RUN=${RUN:-main}
SMOKE=${SMOKE:-0}
R=$F3/runs/$RUN
PY=$F3/venv/bin/python
NPY=$F3/native/.venv/bin/python
OUT=$REPO/vla/flux3_action/results
[[ $SMOKE == 1 ]] && OUT=$R/results
mkdir -p "$R" "$OUT" || exit 1
NGPU=$(nvidia-smi -L | wc -l)
GPU_MEM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
NCPU=${SLURM_CPUS_ON_NODE:-$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)}
WPG=${WPG:-auto}
if [[ $WPG == auto ]]; then
    if (( GPU_MEM_MIB >= 133120 )); then WPG=3
    elif (( GPU_MEM_MIB >= 92160 )); then WPG=2
    else WPG=1
    fi
fi
EVAL_BATCH=${EVAL_BATCH:-16}
DROID_BATCH=${DROID_BATCH:-16}
BATCH=${BATCH:-auto}
PROBE_BATCHES=${PROBE_BATCHES:-8 16 24 32 40 48}
DATALOADER_WORKERS=${DATALOADER_WORKERS:-8}
COLLECT_WORKERS=${COLLECT_WORKERS:-32}

if [[ $SMOKE == 1 ]]; then
    PER_EP=1; TIMED=5; DEMO_SEEDS=0:4; TEST_SEEDS=10000:10004; MINE_SEEDS=20000:20004
    SAMPLES=${SAMPLES:-2560}; LOG_FREQ=5; SERVE_SEEDS=10000:10001; MAX_NEW=4
else
    PER_EP=4; TIMED=20; DEMO_SEEDS=0:50; TEST_SEEDS=10000:10200; MINE_SEEDS=20000:20200
    SAMPLES=${SAMPLES:-40000}; LOG_FREQ=5; SERVE_SEEDS=10000:10025; MAX_NEW=100
fi

export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export HF_HOME=$F3/hf_home MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=4
unset PYTHONPATH
export PYTHONPATH=$REPO

has() { [[ " $STAGES " == *" $1 "* ]]; }
step() { echo "[flux3_action] $(date +%H:%M:%S) $*"; }
fail() { echo "[flux3_action] FAILED: $*" >&2; exit 1; }
mark() { echo -e "$(date +%s)\t$1\t$2" >> "$R/stages_${SLURM_JOB_ID:-manual}.tsv"; }
step "job ${SLURM_JOB_ID:-manual} node $(hostname) gpus $NGPU cpus $NCPU stages: $STAGES run: $R smoke: $SMOKE"

# GPU use every 15 s and CPU use (vmstat) every 15 s, for the whole job.
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
    --format=csv,noheader -l 15 > "$R/gpu_util_${SLURM_JOB_ID:-manual}.csv" &
vmstat -t -n 15 > "$R/cpu_${SLURM_JOB_ID:-manual}.log" &
# Every process on the GPUs every 15 s (time, GPU index, pid, MiB, command). report.py marks a stage in which a
# process that is not part of this lesson shared a GPU: its latency and throughput numbers are then not clean.
nvidia-smi --query-gpu=index,uuid --format=csv,noheader > "$R/gpu_index_${SLURM_JOB_ID:-manual}.csv"
while true; do
    t=$(date +%s)
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
        | while IFS=', ' read -r u p m; do
            echo -e "$t\t$u\t$p\t$m\t$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | cut -c1-200)"
        done
    sleep 15
done > "$R/gpu_procs_${SLURM_JOB_ID:-manual}.tsv" &

# The weights go to node memory once: many processes then load them at the same time without the network
# file system. pins.py reads FLUX3_HUB_DIR and FLUX3_BASE_DIR.
SHM=/dev/shm/flux3_action
trap 'kill $(jobs -p) 2>/dev/null; rm -rf "$SHM"' EXIT
t0=$(date +%s)
rm -rf "$SHM" && mkdir -p "$SHM/droid" "$SHM/base" \
    && cp "$F3"/hub/droid/*.json "$F3/hub/droid/model.safetensors" "$SHM/droid/" \
    && cp -r "$F3/hub/base/video_vae.safetensors" "$F3/hub/base/text_encoder" "$SHM/base/" \
    || fail "copy of the weights to $SHM"
if has droid; then cp -r "$F3/hub/droid/variants" "$SHM/droid/" || fail "copy of the variants"; fi
export FLUX3_HUB_DIR=$SHM/droid FLUX3_BASE_DIR=$SHM/base
step "weights in node memory after $(($(date +%s) - t0)) s: $(du -sh "$SHM" | cut -f1)"

# pool LABEL ARGS...: one closed-loop evaluation on NGPU x WPG workers, each with one policy.
pool() {
    local label=$1; shift
    local n=$((NGPU * WPG)) pids=() k
    for ((k = 0; k < n; k++)); do
        CUDA_VISIBLE_DEVICES=$((k % NGPU)) $PY -m vla.flux3_action.sim_eval run --label "$label" --batch "$EVAL_BATCH" \
            --shard "$k/$n" --out "$R/eval/$label/part$k.jsonl" "$@" > "$R/logs/eval_${label}_$k.log" 2>&1 &
        pids+=($!)
    done
    local bad=0
    for k in "${pids[@]}"; do wait "$k" || bad=1; done
    $PY -m vla.flux3_action.sim_eval summarize --runs "$R/eval/$label" --out "$R/eval/$label.json" || bad=1
    return $bad
}

# lora OUT_DIR DATASET BATCH STEPS ARGS...: lerobot-train with the recipe of the package (lora.json), one rank per
# GPU, with TensorBoard event files (vla/flux3_action/train.py). The recipe copy has an EMA block that LeRobot 0.7
# parses (train.write_recipe).
lora() {
    local out=$1 data=$2 b=$3 n=$4; shift 4
    mkdir -p "$R/configs"
    local conf=$R/configs/lora_$(basename "$out").json
    $PY -c 'import sys; from vla.flux3_action.train import write_recipe; write_recipe(*sys.argv[1:3], int(sys.argv[3]))' \
        "$FLUX3_HUB_DIR/lora.json" "$conf" "$n" || return 1
    local dl_workers=$(((NCPU - 4) / NGPU))
    (( dl_workers > DATALOADER_WORKERS )) && dl_workers=$DATALOADER_WORKERS
    (( dl_workers < 2 )) && dl_workers=2
    $F3/venv/bin/torchrun --standalone --nproc-per-node="$NGPU" -m vla.flux3_action.train \
        --config_path="$conf" \
        --policy.path="$FLUX3_HUB_DIR" \
        --policy.video_vae_id="$FLUX3_BASE_DIR/video_vae.safetensors" \
        --policy.text_encoder_id="$FLUX3_BASE_DIR/text_encoder" \
        --dataset.repo_id="local/flux3_sim_$(basename "$data")" --dataset.root="$data" \
        --batch_size="$b" --accelerator.gradient_accumulation.steps=1 --steps="$n" \
        --num_workers="$dl_workers" --output_dir="$out" "$@"
}

# train NAME DATASET: one LoRA run of the loop.
train() {
    local name=$1 data=$2
    [[ -d $R/train/$name/checkpoints/last ]] && { step "train $name exists"; return 0; }
    rm -rf "$R/train/$name"
    local t0=$(date +%s)
    TB_RUN=${RUN}_$name lora "$R/train/$name" "$data" "$BATCH" "$STEPS" --dataset.eval_split=0.1 \
        --save_freq="$STEPS" --eval_steps=$((STEPS / 4)) --log_freq="$LOG_FREQ" \
        > "$R/logs/train_$name.log" 2>&1 || return 1
    echo -e "$name\t$NGPU\t$BATCH\t$STEPS\t$(( $(date +%s) - t0 ))" >> "$R/train_cost.tsv"
}

# tb_eval LABEL NAME: the success rates of evaluation LABEL into the TensorBoard run of training NAME.
tb_eval() {
    $PY -m vla.flux3_action.sim_eval summarize --runs "$R/eval/$1" --out "$R/eval/$1.json" \
        --tb-run "${RUN}_$2" --tb-step "$STEPS" --tb-output-dir "$R/train/$2" > /dev/null
}

# steps_for BATCH: optimizer steps for SAMPLES training windows.
steps_for() { echo $(( ${STEPS_OVERRIDE:-0} > 0 ? STEPS_OVERRIDE : (SAMPLES + $1 * NGPU - 1) / ($1 * NGPU) )); }
STEPS_OVERRIDE=${STEPS:-0}

adapter() { echo "$R/train/$1/checkpoints/last/pretrained_model_ema"; }
mkdir -p "$R/logs" "$R/eval" "$R/train" "$R/data"

if has check; then
    mark check start
    $PY -m vla.flux3_action.preflight --offline || fail "local files"
    $PY -c "import torch, lerobot, natten, mujoco; print('lerobot env', torch.__version__, torch.cuda.device_count())" || fail "lerobot env"
    $NPY -c "import flux_action, torch; print('native env', torch.__version__)" || fail "native env"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
    mark check end
fi

# collect ROUND SEEDS_ARGS...: expert demonstrations as a LeRobot dataset, on the CPU cores.
collect() {
    local name=$1; shift
    [[ -f $R/data/$name/meta/info.json ]] && { step "data $name exists"; return 0; }
    local cw=$((NCPU - 8))
    (( cw > COLLECT_WORKERS )) && cw=$COLLECT_WORKERS
    (( cw < 1 )) && cw=1
    $PY -m vla.flux3_action.collect --out "$R/data/$name" --repo-id "local/flux3_sim_$name" \
        --workers "$cw" "$@" > "$R/logs/collect_$name.log" 2>&1
}

if has collect1; then
    mark collect1 start
    step "collect1 in the background"
    collect round1 --task both --seeds "$DEMO_SEEDS" &
    COLLECT1=$!
fi

if has droid; then
    mark droid start
    D=$R/droid
    mkdir -p "$D"
    [[ -f $D/obs.npz ]] || $PY -m vla.flux3_action.infer_droid prepare --out "$D/obs.npz" --per-episode "$PER_EP" \
        || fail "droid prepare"
    # One queue per GPU, so each timed chunk has its GPU alone.
    q() { local g=$1; shift; local spec
        for spec in "$@"; do
            set -- $spec; local name=$1 py=$2; shift 2
            [[ -f $D/$name.json ]] && continue
            CUDA_VISIBLE_DEVICES=$g ${!py} -m vla.flux3_action.infer_droid run --obs "$D/obs.npz" --timed "$TIMED" \
                --out "$D/$name.json" "$@" >> "$R/logs/droid_gpu$g.log" 2>&1 || echo "droid $name failed" >&2
            [[ $SMOKE == 1 ]] && break  # the pilot checks one run per queue
        done; }
    qp=()
    q 0 "root PY --variant root" "root_steps1 PY --variant root --steps 1" \
        "root_steps2 PY --variant root --steps 2" "root_steps8 PY --variant root --steps 8" & qp+=($!)
    q 1 "gd PY --variant gd" "sd PY --variant sd" "root_g1a1 PY --variant root --guidance 1 --guidance-action 1" & qp+=($!)
    q 2 "fp8r NPY --variant fp8r" "root_native NPY --variant root --loader native" \
        "fp8r_offload NPY --variant fp8r --offload-text-encoder" & qp+=($!)
    q 3 "root_b$DROID_BATCH PY --variant root --batch $DROID_BATCH" \
        "root_g2a1 PY --variant root --guidance 2" "root_g6a1 PY --variant root --guidance 6" \
        "root_g4a4 PY --variant root --guidance-action 4" & qp+=($!)
    wait "${qp[@]}"
    $PY -m vla.flux3_action.infer_droid report --run "$D" --out "$R/droid_report.json" || fail "droid report"
    mark droid end
fi

if has zeroshot; then
    mark zeroshot start
    [[ -f $R/eval/zero_shot.json ]] || pool zero_shot --policy root --seeds "$TEST_SEEDS" --videos 1 \
        || fail "zero-shot evaluation"
    mark zeroshot end
fi

if [[ -n ${COLLECT1:-} ]]; then
    wait "$COLLECT1" || fail "collect1"
    mark collect1 end
fi

if has probe && [[ $BATCH == auto ]]; then
    mark probe start
    mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    : > "$R/probe.tsv"
    for b in $PROBE_BATCHES; do
        rm -rf "$R/probe/b$b"
        lora "$R/probe/b$b" "$R/data/round1" "$b" 3 --log_freq=1 --save_checkpoint=false --eval_steps=0 \
            > "$R/logs/probe_b$b.log" 2>&1
        rc=$?
        gb=$(grep -o "mem_gb:[0-9.]*" "$R/logs/probe_b$b.log" | cut -d: -f2 | sort -g | tail -1)
        st=$(grep -o "updt_s:[0-9.]*" "$R/logs/probe_b$b.log" | cut -d: -f2 | tail -1)
        echo -e "$b\t$rc\t${gb:-nan}\t${st:-nan}\t$mem" >> "$R/probe.tsv"
        step "probe batch $b: exit $rc, peak ${gb:-?} GiB allocated, update ${st:-?} s"
        [[ $rc == 0 ]] || break  # larger sizes need more memory
    done
    rm -rf "$R/probe"
    mark probe end
fi
if [[ $BATCH == auto ]]; then
    # The largest probed size that fits within 78 % of GPU memory in probe (measured train+eval adds ~8.2 GiB
    # allocated and ~10 GiB caching/CUDA overhead above probe mem_gb -> ~88-91 % real VRAM at 78 % probe cap).
    # probe.tsv: batch, exit code, peak GiB, update s, GPU MiB
    BATCH=$(awk -F'\t' '$2 == 0 && $3 != "nan" && $3 * 1024 <= 0.78 * $5 {b = $1} END {print b + 0}' "$R/probe.tsv" 2>/dev/null)
    [[ ${BATCH:-0} -gt 0 ]] || BATCH=8
fi
STEPS=$(steps_for "$BATCH")
step "LoRA batch $BATCH per GPU, $STEPS steps ($((BATCH * NGPU * STEPS)) windows)"

# cpu_eval LABEL ARGS...: a GPU-free evaluation on the CPU cores (scripted expert, hold policy).
cpu_eval() {
    local label=$1; shift
    [[ -f $R/eval/$label.json ]] && return 0
    local n=$(( NCPU > 18 ? (NCPU - 16) / 2 : 1 )) pids=() k
    for ((k = 0; k < n; k++)); do
        OMP_NUM_THREADS=1 $PY -m vla.flux3_action.sim_eval run --label "$label" --shard "$k/$n" \
            --out "$R/eval/$label/part$k.jsonl" "$@" > "$R/logs/eval_${label}_$k.log" 2>&1 &
        pids+=($!)
    done
    for k in "${pids[@]}"; do wait "$k" || return 1; done
    $PY -m vla.flux3_action.sim_eval summarize --runs "$R/eval/$label" --out "$R/eval/$label.json" > /dev/null
}

if has train1; then
    mark train1 start
    # the cores are free while the GPUs train: reference rows on the test seeds (expert upper bound, hold)
    ( cpu_eval expert --policy expert --seeds "$TEST_SEEDS" && cpu_eval hold --policy hold --seeds "$TEST_SEEDS" ) &
    BASELINES=$!
    train round1 "$R/data/round1" || fail "train1"
    wait "$BASELINES" || echo "baselines failed" >&2
    mark train1 end
fi

if has eval1; then
    mark eval1 start
    [[ -f $R/eval/mine_1.json ]] || pool mine_1 --adapter "$(adapter round1)" --seeds "$MINE_SEEDS" \
        || fail "mining evaluation"
    [[ -f $R/eval/round1.json ]] || pool round1 --adapter "$(adapter round1)" --seeds "$TEST_SEEDS" --videos 1 \
        || fail "round-1 evaluation"
    tb_eval mine_1 round1 && tb_eval round1 round1
    mark eval1 end
fi

if has collect2; then
    mark collect2 start
    $PY -m vla.flux3_action.sim_eval failures --runs "$R/eval/mine_1" --out "$R/failed_seeds.txt" || fail "failures"
    # Select up to MAX_NEW failed seeds round-robin across tasks so neither task starves the other.
    $PY - "$R/failed_seeds.txt" "$R/new_seeds.txt" "$MAX_NEW" <<'EOF' || fail "select new seeds"
import sys
from collections import defaultdict
buckets = defaultdict(list)
for line in open(sys.argv[1]):
    parts = line.split()
    if len(parts) == 2:
        buckets[parts[0]].append(line.strip())
limit = int(sys.argv[3])
out, keys = [], sorted(buckets)
while len(out) < limit and any(buckets[k] for k in keys):
    for k in keys:
        if buckets[k] and len(out) < limit:
            out.append(buckets[k].pop(0))
open(sys.argv[2], "w").write("".join(f"{x}\n" for x in out))
EOF
    collect round2 --task both --seeds "$DEMO_SEEDS" --extra-seeds-file "$R/new_seeds.txt" || fail "collect2"
    mark collect2 end
fi

if has control; then
    mark control start
    # The same number of new demonstrations per task, on seeds that no policy has seen.
    $PY - "$R/new_seeds.txt" "$R/random_seeds.txt" <<'EOF' || fail "control seeds"
import sys
from collections import Counter
n = Counter(line.split()[0] for line in open(sys.argv[1]) if line.strip())
with open(sys.argv[2], "w") as f:
    for task, k in sorted(n.items()):
        f.writelines(f"{task} {30000 + i}\n" for i in range(k))
EOF
    collect round2_random --task both --seeds "$DEMO_SEEDS" --extra-seeds-file "$R/random_seeds.txt" || fail "collect control"
    train round2_random "$R/data/round2_random" || fail "train control"
    [[ -f $R/eval/round2_random.json ]] || pool round2_random --adapter "$(adapter round2_random)" \
        --seeds "$TEST_SEEDS" || fail "control evaluation"
    tb_eval round2_random round2_random
    mark control end
fi

if has train2; then
    mark train2 start
    train round2 "$R/data/round2" || fail "train2"
    mark train2 end
fi

if has eval2; then
    mark eval2 start
    [[ -f $R/eval/round2.json ]] || pool round2 --adapter "$(adapter round2)" --seeds "$TEST_SEEDS" --videos 1 \
        || fail "round-2 evaluation"
    tb_eval round2 round2
    mark eval2 end
fi

if has serve; then
    mark serve start
    # One gateway per GPU; one client each, so the latency is that of one robot. Conditions: synchronous
    # (the simulation waits) and real time with 0, 50 and 150 ms of added network delay.
    conds=("sync 0" "rt 0" "rt 50" "rt 150")
    spids=()
    for ((g = 0; g < NGPU && g < ${#conds[@]}; g++)); do
        CUDA_VISIBLE_DEVICES=$g $PY -m vla.flux3_action.gateway --adapter "$(adapter round2)" --port $((8765 + g)) \
            > "$R/logs/gateway_$g.log" 2>&1 &
        spids+=($!)
    done
    cpids=()
    for ((g = 0; g < NGPU && g < ${#conds[@]}; g++)); do
        set -- ${conds[$g]}
        rt=(); [[ $1 == rt ]] && rt=(--realtime)
        $PY -m vla.flux3_action.sim_eval run --gateway "ws://127.0.0.1:$((8765 + g))" --delay-ms "$2" "${rt[@]}" \
            --seeds "$SERVE_SEEDS" --label "serve_$1_$2ms" --out "$R/eval/serve/$1_$2ms.jsonl" \
            > "$R/logs/serve_client_$g.log" 2>&1 &
        cpids+=($!)
    done
    for p in "${cpids[@]}"; do wait "$p" || echo "a gateway client failed" >&2; done
    kill "${spids[@]}" 2>/dev/null
    wait "${spids[@]}" 2>/dev/null || true
    $PY -m vla.flux3_action.sim_eval summarize --runs "$R/eval/serve" --out "$R/eval/serve.json" || fail "serve summary"
    mark serve end
fi

if has report; then
    mark report start
    $PY -m vla.flux3_action.report --run "$R" --out "$OUT" || fail "report"
    mark report end
fi
step "done"
