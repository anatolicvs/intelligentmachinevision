#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
# GPU: one node with 4 GPUs of compute capability 8.0 or newer (flash-attn 2); the run used 4 x H200 NVL
#SBATCH --job-name=gr00t_n1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The GR00T N1 lesson (vla/gr00t_n1/README.md), end to end. Submit from the repository root:
#
#   sbatch slurms/gr00t_n1.sh
#   sbatch --export=ALL,STAGES="evalft report" slurms/gr00t_n1.sh
#   sbatch --time=0-01:00:00 --export=ALL,SMOKE=1,RUN=smoke slurms/gr00t_n1.sh
#
# Install one time, on a machine with internet (the job itself runs offline):
#   bash vla/gr00t_n1/install_env.sh
#
# Stages (latency, base, finetune and evalft skip work whose output exists, delete it to run them again; the others always run):
#   check     pins, environment, model and data hashes, GPU type
#   tests     pytest of vla/gr00t_n1/tests (GPU 1); at the same time on GPU 2, if the results do not exist: module
#             sizes and the tensors of one call, and our Euler sampler against the upstream head
#   latency   time of each part of a call for K = 1, 2, 4, 8, 16 and batched throughput: alone on the node,
#             so that no other process changes the time (about 2 minutes)
#   base      GR00T-N1-2B, open loop: demo data (K sweep, instruction modes, first 150 steps), CanSort held-out
#             (instruction modes; and with the statistics of the train split), CanSort train (first 25 episodes),
#             and upstream scripts/eval_policy.py (4 runs). On the CPU: the policy that keeps the joint state.
#             Each evaluation is split by episode into shards; all shards run at the same time on the 4 GPUs.
#   probe     post-training memory and speed for the batch sizes of PROBE_BATCHES, one size for each GPU;
#             sets FT_BATCH to the largest size under PROBE_MAX_PCT % of the GPU memory
#   finetune  post-training with upstream scripts/gr00t_finetune.py on the CanSort train split, one seed for each GPU
#   evalft    each post-trained seed on its own GPU, in shards: CanSort held-out (instruction modes), CanSort train
#   report    summary.json, node_usage.json and figures into vla/gr00t_n1/results
#
# The job gets the whole node. $R/gpu_util_JOB.csv records the use and memory of each GPU and $R/cpu_load_JOB.txt
# the CPU load, every 15 s; the report gives both for each stage. Post-training writes TensorBoard events to
# $TENSORBOARD_ROOT/gr00t_n1/ (default TENSORBOARD_ROOT=$IMV_DATA/tensorboard):
#   tensorboard --logdir "$TENSORBOARD_ROOT/gr00t_n1"
#
# Settings:
#   STAGES          Default "check tests latency base probe finetune evalft report"
#   GR00T_N1_ROOT   Default $IMV_DATA/gr00t_n1
#   RUN             run folder under $G/runs. Default "main"
#   SAMPLES         noise samples for each observation, one batched call. Default 8 (16 for the demo modes)
#   EVAL_SHARDS     shards of the base CanSort held-out evaluation. Default 10
#   FT_SEEDS        Default "0 1 2 3": one post-training run for each GPU
#   FT_STEPS        Default 3000: gradient steps of each post-training run
#   FT_BATCH        Default: the choice of the probe stage
#   FT_WORKERS      Default 30: data loader processes of each post-training run
#   PROBE_BATCHES   Default from the memory of GPU 0: "128 160 192 224" (130 GiB or more), "64 80 96 112"
#                   (75 GiB or more), else "16 24 32 40". Peak memory grows by about 0.47 GiB for each sample
#   PROBE_STEPS     Default 60
#   PROBE_MAX_PCT   Default 90: memory limit of the batch choice, peak reserved memory in % of the GPU
#   SMOKE=1         a small run to test the pipeline: few episodes and samples, 20 post-training steps;
#                   results go to the run folder

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
cd "$REPO" || exit 1
G=${GR00T_N1_ROOT:-$IMV_DATA/gr00t_n1}
export GR00T_N1_ROOT=$G
STAGES=${STAGES:-check tests latency base probe finetune evalft report}
RUN=${RUN:-main}
SMOKE=${SMOKE:-0}
SAMPLES=${SAMPLES:-8}
EVAL_SHARDS=${EVAL_SHARDS:-10}
FT_SEEDS=${FT_SEEDS:-0 1 2 3}
FT_STEPS=${FT_STEPS:-3000}
FT_BATCH=${FT_BATCH:-}
FT_WORKERS=${FT_WORKERS:-30}
PROBE_BATCHES=${PROBE_BATCHES:-}
PROBE_STEPS=${PROBE_STEPS:-60}
PROBE_MAX_PCT=${PROBE_MAX_PCT:-90}
R=$G/runs/$RUN
PY=$G/venv/bin/python
SRC=$G/Isaac-GR00T
MODEL=$G/models/GR00T-N1-2B
OUT=$REPO/vla/gr00t_n1/results
DEMO_SHARDS=5; TR_EPISODES=25; TR_SHARDS=5; FT_EVAL_SHARDS=8; FT_TR_SHARDS=4; CS_EP=(); LAT=()
if [[ $SMOKE == 1 ]]; then
    OUT=$R/results; FT_STEPS=20; PROBE_BATCHES=${PROBE_BATCHES:-8 16}; SAMPLES=2; EVAL_SHARDS=2
    DEMO_SHARDS=2; TR_EPISODES=2; TR_SHARDS=1; FT_EVAL_SHARDS=2; FT_TR_SHARDS=1; CS_EP=(--episodes 4)
    LAT=(--repeats 10 --warmup 2 --batches 1 8)
fi
if [[ -z $PROBE_BATCHES ]]; then
    GPU_GIB=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0) / 1024 ))
    if (( GPU_GIB >= 130 )); then PROBE_BATCHES="128 160 192 224"
    elif (( GPU_GIB >= 75 )); then PROBE_BATCHES="64 80 96 112"
    else PROBE_BATCHES="16 24 32 40"; fi
fi
mkdir -p "$R/logs" "$R/parts" "$OUT" || exit 1

export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_DISABLED=true
export TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg NO_ALBUMENTATIONS_UPDATE=1
unset PYTHONPATH
export PYTHONPATH=$REPO

has() { [[ " $STAGES " == *" $1 "* ]]; }
step() { echo "[gr00t_n1] $(date +%H:%M:%S) $*"; }
fail() { echo "[gr00t_n1] FAILED: $*" >&2; exit 1; }
mark() { echo -e "$1\t$2\t$(date +%s)" >> "$R/stages_${SLURM_JOB_ID:-manual}.tsv"; }
step "job ${SLURM_JOB_ID:-manual} stages: $STAGES run: $R smoke: $SMOKE"

NGPU=$(nvidia-smi -L 2>/dev/null | grep -c "^GPU")
(( NGPU > 0 )) || fail "no GPU"
CORES=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader \
    -l 15 >> "$R/gpu_util_${SLURM_JOB_ID:-manual}.csv" 2> /dev/null &
LOGGERS=($!)
while :; do echo "$(date +%s) $(cut -d' ' -f1-3 /proc/loadavg) $(head -1 /proc/stat)"; sleep 15; done \
    >> "$R/cpu_load_${SLURM_JOB_ID:-manual}.txt" &
LOGGERS+=($!)
trap 'kill "${LOGGERS[@]}" 2> /dev/null' EXIT
step "$NGPU GPUs, $CORES cores"

declare -A BG=()
THREADS=$(( CORES / NGPU ))
run_bg() {  # name gpu log command ...
    local name=$1 gpu=$2 log=$3
    shift 3
    CUDA_VISIBLE_DEVICES=$((gpu % NGPU)) OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS "$@" > "$log" 2>&1 &
    BG[$name]=$!
}
wait_bg() {
    local name rc=0
    for name in "${!BG[@]}"; do
        wait "${BG[$name]}" || { echo "[gr00t_n1] FAILED: $name (log in $R/logs)" >&2; rc=1; }
    done
    BG=()
    (( rc == 0 )) || exit 1
}

# One evaluation, split by episode into shards. OL_GPU empty: shards go round-robin over the GPUs.
GPU_NEXT=0; OL_GPU=""; MERGE=()
ol_launch() {  # name shards out openloop-args ...
    local name=$1 n=$2 out=$3 j gpu
    shift 3
    [[ -f $out ]] && return 0
    for ((j = 0; j < n; j++)); do
        if [[ -n $OL_GPU ]]; then gpu=$OL_GPU; else gpu=$GPU_NEXT; GPU_NEXT=$((GPU_NEXT + 1)); fi
        run_bg "$name.$j" "$gpu" "$R/logs/$name.$j.log" $PY -m vla.gr00t_n1.openloop "$@" --shard "$j" "$n" \
            --tag "$name" --out "$R/parts/$name.$j.json"
    done
    MERGE+=("$name|$n|$out")
}
ol_merge() {
    local item name n out j parts
    for item in "${MERGE[@]}"; do
        IFS='|' read -r name n out <<< "$item"
        parts=()
        for ((j = 0; j < n; j++)); do parts+=("$R/parts/$name.$j.json"); done
        $PY -m vla.gr00t_n1.openloop --out "$out" --merge "${parts[@]}" > /dev/null || fail "merge $name"
    done
    MERGE=()
}

if has check; then
    step "check"; mark check start
    [[ -x $PY ]] || fail "run vla/gr00t_n1/install_env.sh first"
    PIN=$(sed -n 's/^UPSTREAM_COMMIT = "\([0-9a-f]*\)"/\1/p' vla/gr00t_n1/pins.py)
    [[ "$(git -C "$SRC" rev-parse HEAD)" == "$PIN" ]] || fail "upstream clone is not at $PIN"
    [[ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ]] || fail "upstream clone has local changes"
    $PY -m vla.gr00t_n1.fetch --verify || fail "hashes of model and data"
    $PY - <<'PY' || fail "GPU check"
import torch, flash_attn
cap = torch.cuda.get_device_capability(0)
assert cap >= (8, 0), f"compute capability {cap}: flash-attn 2 needs 8.0 or newer"
print(f"[check] {torch.cuda.device_count()} x {torch.cuda.get_device_name(0)} capability {cap} "
      f"torch {torch.__version__} flash-attn {flash_attn.__version__}")
PY
    mark check end
fi

if has tests; then
    step "tests and inspect"; mark tests start
    run_bg pytest 1 "$R/logs/pytest.log" $PY -m pytest -q -p no:cacheprovider -W ignore vla/gr00t_n1/tests
    [[ -f $OUT/inspect.json && -f $OUT/flow_euler_check.json ]] || run_bg inspect 2 "$R/logs/inspect.log" bash -c "
        $PY -m vla.gr00t_n1.inspect_model --out $OUT/inspect.json &&
        $PY -m vla.gr00t_n1.flow_euler --out $OUT/flow_euler_check.json"
    wait_bg
    tail -1 "$R/logs/pytest.log"; tail -1 "$R/logs/inspect.log"
    mark tests end
fi

if has latency; then
    step "latency"; mark latency start
    [[ -f $OUT/latency.json ]] || CUDA_VISIBLE_DEVICES=0 $PY -m vla.gr00t_n1.latency --out "$OUT/latency.json" \
        "${LAT[@]}" > "$R/logs/latency.log" 2>&1 || fail "latency"
    mark latency end
fi

if has base; then
    step "base"; mark base start
    THREADS=4
    ol_launch demo_ksweep "$DEMO_SHARDS" "$OUT/openloop_demo_ksweep.json" --dataset demo --steps 1 2 4 8 16 \
        --samples "$SAMPLES"
    ol_launch demo_language "$DEMO_SHARDS" "$OUT/openloop_demo_language.json" --dataset demo \
        --modes correct empty wrong --samples $((2 * SAMPLES))
    ol_launch demo_150 "$DEMO_SHARDS" "$OUT/openloop_demo_150.json" --dataset demo --max-steps 150 --samples "$SAMPLES"
    ol_launch cansort_heldout_base "$EVAL_SHARDS" "$OUT/openloop_cansort_heldout_base.json" \
        --dataset cansort_heldout --modes correct empty wrong --samples "$SAMPLES" "${CS_EP[@]}"
    ol_launch cansort_train_base "$TR_SHARDS" "$OUT/openloop_cansort_train_base.json" --dataset cansort_train \
        --episodes "$TR_EPISODES" --samples "$SAMPLES"
    # The base weights with the action statistics of the train split: the part of post-training without a gradient.
    ol_launch cansort_heldout_base_trainstats "$EVAL_SHARDS" "$OUT/openloop_cansort_heldout_base_trainstats.json" \
        --dataset cansort_heldout --stats cansort_train --samples "$SAMPLES" "${CS_EP[@]}"
    # The policy that keeps the current joint state, on the CPU: the scale for every MSE of CanSort.
    [[ -f $OUT/baseline_hold_cansort_heldout.json ]] || run_bg hold_heldout 0 "$R/logs/baseline_hold_heldout.log" \
        env CUDA_VISIBLE_DEVICES= $PY -m vla.gr00t_n1.baseline --dataset cansort_heldout "${CS_EP[@]}" \
        --out "$OUT/baseline_hold_cansort_heldout.json"
    [[ -f $OUT/baseline_hold_cansort_train.json ]] || run_bg hold_train 0 "$R/logs/baseline_hold_train.log" \
        env CUDA_VISIBLE_DEVICES= $PY -m vla.gr00t_n1.baseline --dataset cansort_train \
        --out "$OUT/baseline_hold_cansort_train.json"
    if [[ ! -f $OUT/upstream_eval_policy.json ]]; then
        # The unchanged upstream evaluation script with its defaults, except 5 trajectories, as the anchor of our
        # protocol. It sets no seed, so four runs show how much its number moves.
        for j in 0 1 2 3; do
            run_bg "upstream.$j" $GPU_NEXT "$R/logs/upstream_eval_policy.$j.log" bash -c "cd $SRC &&
                $PY scripts/eval_policy.py --model_path $MODEL --trajs 5 --steps 150"
            GPU_NEXT=$((GPU_NEXT + 1))
        done
    fi
    wait_bg
    ol_merge
    if [[ ! -f $OUT/upstream_eval_policy.json ]]; then
        $PY - "$OUT/upstream_eval_policy.json" "$R"/logs/upstream_eval_policy.?.log <<'PY' || fail "upstream log"
import json, re, sys
runs = []
for log in sys.argv[2:]:
    text = open(log).read()
    runs.append({"mse_per_trajectory": [float(x) for x in re.findall(r"^MSE: ([0-9.eE+-]+)$", text, re.M)],
                 "average_mse": float(re.search(r"Average MSE across all trajs: ([0-9.eE+-]+)", text).group(1))})
avg = [r["average_mse"] for r in runs]
json.dump({"source": "scripts/eval_policy.py of Isaac-GR00T n1-release, unchanged, no seed",
           "command": "python scripts/eval_policy.py --model_path MODEL --trajs 5 --steps 150",
           "defaults": {"data_config": "gr1_arms_only", "modality_keys": ["right_arm", "right_hand"],
                        "denoising_steps": 4, "action_horizon": 16, "embodiment_tag": "gr1"},
           "runs": runs, "average_mse": sum(avg) / len(avg)}, open(sys.argv[1], "w"), indent=1)
print(f"[upstream eval_policy] average MSE of {len(avg)} runs: " + ", ".join(f"{a:.4f}" for a in avg))
PY
    fi
    THREADS=$(( CORES / NGPU ))
    mark base end
fi

ft_args() {  # batch steps outdir
    echo --dataset-path "$G/data/cansort_train" --output-dir "$3" --data-config gr1_arms_only \
        --embodiment-tag gr1 --base-model-path "$MODEL" --batch-size "$1" --max-steps "$2" \
        --save-steps $(( $2 + 1 )) --num-gpus 1 --dataloader-num-workers "$FT_WORKERS" --report-to none \
        --video-backend decord
}

if has probe; then
    # Short runs with the batch sizes of PROBE_BATCHES, one on each GPU. A size that does not fit fails alone.
    step "probe: batch sizes $PROBE_BATCHES, $PROBE_STEPS steps each"; mark probe start
    i=0; PIDS=()
    for b in $PROBE_BATCHES; do
        d=$R/probe/batch$b
        rm -rf "$d"; mkdir -p "$d"
        CUDA_VISIBLE_DEVICES=$((i % NGPU)) OMP_NUM_THREADS=$THREADS $PY -m vla.gr00t_n1.finetune --seed 0 \
            --tb-name "probe_cansort_b${b}_seed0" -- \
            $(ft_args "$b" "$PROBE_STEPS" "$d") > "$d/train.log" 2>&1 &
        PIDS+=($!)
        i=$((i + 1))
    done
    for p in "${PIDS[@]}"; do wait "$p"; done
    # The trainer also saves checkpoint-N with the optimizer state at the last step (18 GB); no stage reads it.
    for b in $PROBE_BATCHES; do rm -rf "$R/probe/batch$b/"*.safetensors* "$R/probe/batch$b/checkpoint-"*; done
    CHOICE=$($PY - "$R/probe" "$OUT/probe.json" "$PROBE_MAX_PCT" $PROBE_BATCHES <<'PY'
import json, sys
from pathlib import Path
probe, out, limit, sizes = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), [int(b) for b in sys.argv[4:]]
rows = []
for b in sizes:
    f = probe / f"batch{b}" / "lesson_finetune.json"
    log = (probe / f"batch{b}" / "train.log").read_text(errors="replace")
    row = {"batch": b, "ok": f.exists(), "out_of_memory": "OutOfMemoryError" in log}
    if f.exists():
        r = json.loads(f.read_text())
        st = json.loads((probe / f"batch{b}" / "trainer_state.json").read_text())
        end = [h for h in st["log_history"] if "train_runtime" in h][-1]
        row.update({k: r[k] for k in ("max_memory_allocated_gib", "max_memory_reserved_gib", "gpu_memory_gib")},
                   steps=st["global_step"], s_per_step=round(end["train_runtime"] / st["global_step"], 3),
                   samples_per_s=end["train_samples_per_second"])
        row["reserved_pct"] = round(100 * row["max_memory_reserved_gib"] / row["gpu_memory_gib"], 1)
    rows.append(row)
fit = [r for r in rows if r["ok"] and r["reserved_pct"] <= limit]
choice = max(fit, key=lambda r: r["batch"])["batch"] if fit else None
json.dump({"rows": rows, "rule": f"largest batch with peak reserved memory <= {limit:g} % of the GPU", "choice": choice},
          open(out, "w"), indent=1)
print(choice if choice else "")
PY
)
    [[ -n $CHOICE ]] || fail "no probe batch size fits (see $OUT/probe.json)"
    FT_BATCH=${FT_BATCH:-$CHOICE}
    step "probe: batch $CHOICE fits; post-training uses batch $FT_BATCH"
    mark probe end
fi

if has finetune; then
    if [[ -z $FT_BATCH && -f $OUT/probe.json ]]; then
        FT_BATCH=$($PY -c "import json, sys; print(json.load(open(sys.argv[1]))['choice'])" "$OUT/probe.json")
    fi
    [[ -n $FT_BATCH ]] || fail "set FT_BATCH or run the probe stage"
    step "finetune: seeds $FT_SEEDS, $FT_STEPS steps, batch $FT_BATCH"; mark finetune start
    i=0
    for s in $FT_SEEDS; do
        d=$R/ft/seed$s
        if [[ ! -f $d/lesson_finetune.json ]]; then
            rm -rf "$d"; mkdir -p "$d"
            run_bg "ft$s" $i "$d/train.log" $PY -m vla.gr00t_n1.finetune --seed "$s" \
                --tb-name "posttrain_cansort_b${FT_BATCH}_seed$s" -- \
                $(ft_args "$FT_BATCH" "$FT_STEPS" "$d")
        fi
        i=$((i + 1))
    done
    wait_bg
    for s in $FT_SEEDS; do rm -rf "$R/ft/seed$s/checkpoint-"*; done    # optimizer state; the model is in seed$s/
    mark finetune end
fi

if has evalft; then
    step "evalft"; mark evalft start
    THREADS=2
    i=0
    for s in $FT_SEEDS; do
        d=$R/ft/seed$s
        [[ -f $d/lesson_finetune.json ]] || fail "post-training seed $s is missing"
        OL_GPU=$i
        ol_launch "cansort_heldout_ft_seed$s" "$FT_EVAL_SHARDS" "$OUT/openloop_cansort_heldout_ft_seed$s.json" \
            --dataset cansort_heldout --model "$d" --modes correct empty wrong --samples "$SAMPLES" "${CS_EP[@]}"
        ol_launch "cansort_train_ft_seed$s" "$FT_TR_SHARDS" "$OUT/openloop_cansort_train_ft_seed$s.json" \
            --dataset cansort_train --model "$d" --episodes "$TR_EPISODES" --samples "$SAMPLES"
        cp "$d/trainer_state.json" "$OUT/trainer_state_seed$s.json"
        cp "$d/lesson_finetune.json" "$OUT/finetune_seed$s.json"
        i=$((i + 1))
    done
    OL_GPU=""
    wait_bg
    ol_merge
    for s in $FT_SEEDS; do       # the open-loop MSE next to the training curves in TensorBoard
        for split in heldout train; do
            $PY -m vla.gr00t_n1.finetune --log-eval "$R/ft/seed$s" "$OUT/openloop_cansort_${split}_ft_seed$s.json" \
                || fail "TensorBoard eval log of seed $s, $split"
        done
    done
    THREADS=$(( CORES / NGPU ))
    mark evalft end
fi

if has report; then
    step "report"; mark report start
    $PY -m vla.gr00t_n1.report --results "$OUT" --run "$R" > "$R/logs/report.log" 2>&1 \
        || { tail -20 "$R/logs/report.log"; fail "report"; }
    tail -3 "$R/logs/report.log"
    mark report end
fi
step "done"
