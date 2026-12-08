#!/bin/bash
#SBATCH --time=0-10:00:00
#SBATCH --nodes=1
# imv-gpu: default  # 4 GPUs with 40 GB or more (H200 preferred); every stage uses all GPUs of the node
#SBATCH --job-name=openrlhf_pipeline
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The RLHF pipeline of the OpenRLHF lesson (reinforcement_learning/openrlhf/README.md), on one node with 4 GPUs.
# OpenRLHF 0.12.0 (commit 83b31ec) from $OPENRLHF_ROOT/venv; base policy Qwen/Qwen2.5-0.5B-Instruct; preference data
# HuggingFaceH4/ultrafeedback_binarized (MIT). Submit from the repository root:
#
#   tools/submit.sh --export=ALL,SMOKE=1,RUN=smoke slurms/openrlhf_pipeline.sh
#   tools/submit.sh slurms/openrlhf_pipeline.sh
#   tools/submit.sh --export=ALL,STAGES="eval report" slurms/openrlhf_pipeline.sh
#
# Install one time, on a machine with internet: bash reinforcement_learning/openrlhf/install_env.sh
#
# Stages (each one skips work whose output exists; delete the output folder to run it again):
#   check          imports, GPUs, data files
#   prefs          reward model (Bradley-Terry, GPUs 0-1) and DPO (GPUs 2-3) at the same time, DeepSpeed ZeRO-3
#   rl_reinforce   REINFORCE++ with Ray: actor, reference and reward model plus 4 vLLM engines on all 4 GPUs
#                  (hybrid engine: --train.colocate_all, sleep mode, weight sync by CUDA IPC)
#   rl_ppo         PPO with a critic (GAE), same placement
#   rl_async       REINFORCE++ with --train.async_enable: DeepSpeed models on GPUs 0-1, 2 vLLM engines on GPUs 2-3,
#                  weight sync by NCCL, rollouts one step off-policy
#   sweep          not in the default list: REINFORCE++ throughput at rollout batch 1,024, 2,048 and 4,096, 4 steps
#   eval           held-out prompts: 6 policies sample on 4 GPUs at the same time (vLLM), then 7 scoring shards
#                  (3 reward models, KL to the base model, length; held-out pairs)
#   report         result files into reinforcement_learning/openrlhf/results
#
# Settings:
#   STAGES         Default "check prefs rl_reinforce rl_ppo rl_async eval report"
#   OPENRLHF_ROOT  Default $IMV_DATA/openrlhf (venv/, toolenv/, hf_home/, data/, runs/)
#   RUN            run folder $OPENRLHF_ROOT/runs/$RUN. Default main
#   SMOKE=1        a small run of every stage: 256 pairs, 2 RL steps, 16 evaluation prompts

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
JOB=${SLURM_JOB_ID:-manual$(date +%s)}
ROOT=${OPENRLHF_ROOT:-$IMV_DATA/openrlhf}
STAGES=${STAGES:-check prefs rl_reinforce rl_ppo rl_async eval report}
RUN=${RUN:-main}
SMOKE=${SMOKE:-0}
R=$ROOT/runs/$RUN
V=$ROOT/venv
PY=$V/bin/python
T=$ROOT/toolenv/.pixi/envs/default
LESSON=$REPO/reinforcement_learning/openrlhf
DATA=$ROOT/data
OUT=$LESSON/results
[[ $SMOKE == 1 ]] && OUT=$R/results
HUB=$ROOT/hf_home/hub
BASE=$HUB/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775
SKYWORK=$HUB/models--Skywork--Skywork-Reward-V2-Qwen3-1.7B/snapshots/e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc
DEBERTA=$HUB/models--OpenAssistant--reward-model-deberta-v3-large-v2/snapshots/c355404efa9ad2ad069f3a197cae0523c14244fc
COMMIT=83b31eca3a5cf17afb46263cb33d518f519cffb9
mkdir -p "$R" "$OUT" || exit 1

# The venv and its tools. CUDA_HOME is the CUDA 13.0 compiler of the pixi tool environment: DeepSpeed builds its
# FusedAdam op just in time; install_env.sh built it once into TORCH_EXTENSIONS_DIR.
unset PYTHONPATH
export PATH=$V/bin:$T/bin:$PATH
export CUDA_HOME=$T CPATH=$T/targets/x86_64-linux/include TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0"
export TORCH_EXTENSIONS_DIR=$ROOT/torch_extensions
# Models and data come from local folders. HF_HOME also holds the FlashAttention 2 kernel; transformers asks the Hub
# which commit is kernel version 4, so the job needs internet (HF_HUB_OFFLINE=1 fails, see the README).
export HF_HOME=$ROOT/hf_home HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export VLLM_CACHE_ROOT=$ROOT/vllm_cache
# vLLM samples top-p/top-k with FlashInfer by default. FlashInfer then JIT-builds a kernel and its link step looks for
# libcudart in $CUDA_HOME/lib64, which the pixi tool environment does not have ("cannot find -lcudart"). The PyTorch
# sampler gives the same distribution; our runs use top_p = 1 and no top-k.
export VLLM_USE_FLASHINFER_SAMPLER=0
export TRITON_CACHE_DIR=/tmp/triton_orlhf_$JOB TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_orlhf_$JOB
RAY_TMP=/tmp/ray_$JOB
RAY_PORT=$((20000 + JOB % 20000))
# Ray 2.59 turns on token authentication when it finds a token file. The client finds the file only through these two
# variables, so each job writes its own token (never printed) and both sides read it.
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH=$RAY_TMP/auth_token
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
NCPU=$(nproc)

ALIAS=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname -s)" 2>/dev/null | awk 'END {print $NF}') || true
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
step() { echo "[openrlhf] $(date +%H:%M:%S) $*"; }
step "job $JOB on ${ALIAS:-node-unknown}: $NGPU x $GPU_NAME, $NCPU cores; stages: $STAGES; run: $R; smoke: $SMOKE"
cat >"$R/run_info_$JOB.json" <<EOF
{"job": "$JOB", "node": "${ALIAS:-node-unknown}", "gpu": "$GPU_NAME", "num_gpus": $NGPU, "cores": $NCPU,
 "stages": "$STAGES", "smoke": $SMOKE, "upstream_commit": "$COMMIT", "started": "$(date -Is)"}
EOF
[[ $NGPU -eq 4 ]] || { echo "[openrlhf] this pipeline needs 4 GPUs, found $NGPU" >&2; exit 2; }

# GPU use of the whole job, one row for each GPU every 10 s. report.py splits it by stage. Append: after a preemption
# Slurm starts the same job id again.
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 \
    >>"$R/gpu_monitor_$JOB.csv" 2>/dev/null &
MON=$!
cleanup() { kill "$MON" 2>/dev/null; ray stop --force >/dev/null 2>&1; rm -rf "$RAY_TMP"; }
trap cleanup EXIT

STATUS=0
run() {  # run NAME COMMAND...: one stage; the stage log goes to $R/logs; a failure does not stop the next stage
    local NAME=$1 T0 CODE
    shift
    T0=$(date +%s)
    step "stage $NAME: start"
    "$@"
    CODE=$?
    step "stage $NAME: exit code $CODE after $(($(date +%s) - T0)) s"
    echo "{\"job\": \"$JOB\", \"stage\": \"$NAME\", \"start\": $T0, \"end\": $(date +%s), \"exit\": $CODE}" \
        >>"$R/stages.jsonl"
    [[ $CODE -eq 0 ]] || STATUS=1
    return $CODE
}
has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p "$R/logs"

check() {
    [[ $(cat "$ROOT/src/.commit" 2>/dev/null) == "$COMMIT" ]] || { echo "src is not commit $COMMIT" >&2; return 2; }
    for f in pairs_train pairs_test prompts_train prompts_eval; do
        [[ -s $DATA/$f.jsonl ]] || { echo "missing $DATA/$f.jsonl: run prepare_data.py" >&2; return 2; }
    done
    "$PY" - <<'EOF'
import torch, vllm, deepspeed, transformers, ray, openrlhf
print("torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__, "deepspeed", deepspeed.__version__,
      "transformers", transformers.__version__, "ray", ray.__version__)
print("gpus", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
from deepspeed.ops.op_builder import FusedAdamBuilder
FusedAdamBuilder().load(verbose=False)
print("FusedAdam op: loaded")
EOF
}

# Reward model and DPO: one DeepSpeed launch each, on two GPUs each, at the same time. When one of the two models
# exists (a restart after a preemption), the other one gets all four GPUs.
prefs() {
    local N_PAIRS="" BS=128 MBS=8
    [[ $SMOKE == 1 ]] && { N_PAIRS="--data.max_samples 256"; BS=32; MBS=4; }
    local COMMON=(--ds.param_dtype bf16 --ds.zero_stage 3 --ds.packing_samples --model.gradient_checkpointing_enable
        --data.dataset "$DATA/pairs_train.jsonl" --eval.dataset "$DATA/pairs_test.jsonl" --data.apply_chat_template
        --data.chosen_key chosen --data.rejected_key rejected --data.max_len 1024 --train.max_epochs 1
        --train.batch_size $BS --train.micro_batch_size $MBS --logger.logging_steps 1 --eval.steps -1
        --ckpt.save_steps -1 --train.seed 42 --model.model_name_or_path "$BASE" $N_PAIRS)
    local P1=$((29500 + JOB % 1000)) P2=$((30500 + JOB % 1000)) A=0 B=0 G_RM=0,1 G_DPO=2,3
    [[ -f $R/dpo/model/config.json ]] && G_RM=0,1,2,3
    [[ -f $R/rm/model/config.json ]] && G_DPO=0,1,2,3
    if [[ ! -f $R/rm/model/config.json ]]; then
        rm -rf "$R/rm" && mkdir -p "$R/rm"
        deepspeed --include localhost:$G_RM --master_port $P1 --module openrlhf.cli.train_rm "${COMMON[@]}" \
            --adam.lr 9e-6 --ds.value_head_prefix score --ckpt.output_dir "$R/rm/model" --ckpt.path "$R/rm/ckpt" \
            --logger.tensorboard_dir "$R/rm/tb" >"$R/logs/rm.log" 2>&1 &
        A=$!
    fi
    if [[ ! -f $R/dpo/model/config.json ]]; then
        rm -rf "$R/dpo" && mkdir -p "$R/dpo"
        deepspeed --include localhost:$G_DPO --master_port $P2 --module openrlhf.cli.train_dpo "${COMMON[@]}" \
            --adam.lr 5e-7 --model.beta 0.1 --ckpt.output_dir "$R/dpo/model" --ckpt.path "$R/dpo/ckpt" \
            --logger.tensorboard_dir "$R/dpo/tb" >"$R/logs/dpo.log" 2>&1 &
        B=$!
    fi
    local CA=0 CB=0
    [[ $A -ne 0 ]] && { wait $A; CA=$?; tail -3 "$R/logs/rm.log"; }
    [[ $B -ne 0 ]] && { wait $B; CB=$?; tail -3 "$R/logs/dpo.log"; }
    [[ -f $R/rm/model/config.json && -f $R/dpo/model/config.json && $CA -eq 0 && $CB -eq 0 ]]
}

ray_up() {
    ray stop --force >/dev/null 2>&1
    mkdir -p "$RAY_TMP" && chmod 700 "$RAY_TMP" || return 1
    (umask 077 && "$PY" -c "import secrets; print(secrets.token_hex(32), end='')" >"$RAY_AUTH_TOKEN_PATH") || return 1
    ray start --head --port=$RAY_PORT --num-gpus="$NGPU" --num-cpus="$NCPU" --temp-dir="$RAY_TMP" \
        --include-dashboard=false --disable-usage-stats >"$R/logs/ray_start_$1.log" 2>&1
}

# One RL run with Ray. Arguments after NAME go to train_ppo_ray after the shared ones.
rl() {
    local NAME=$1
    shift
    [[ -f $R/$NAME/model/config.json ]] && { step "$NAME: model exists, skip"; return 0; }
    [[ -f $R/rm/model/config.json ]] || { echo "no reward model in $R/rm/model" >&2; return 2; }
    # Resume from the last checkpoint after a preemption or a time limit; else start clean.
    local RESUME=()
    if [[ -d $R/$NAME/ckpt/_actor ]]; then
        RESUME=(--ckpt.load_enable)
        step "$NAME: resume from $R/$NAME/ckpt"
        mv "$R/logs/$NAME.log" "$R/logs/$NAME.before_resume_$(date +%s).log" 2>/dev/null
    else
        rm -rf "${R:?}/$NAME" && mkdir -p "$R/$NAME"
    fi
    # 1,024 answers per step: each of the 4 vLLM engines then decodes 256 answers at once. The first full run used
    # 256 answers per step (64 per engine) and filled about half of the H200 memory at 31 % GPU use (README, section
    # 10). DeepSpeed needs train.batch_size >= train.micro_batch_size x GPUs of the model group.
    local SIZE=(--rollout.batch_size 1024 --train.batch_size 128 --rollout.micro_batch_size 64
        --train.micro_batch_size 16 --train.max_tokens_per_gpu 32768 --train.num_episodes 2 --ckpt.save_steps 8)
    [[ $SMOKE == 1 ]] && SIZE=(--rollout.batch_size 32 --train.batch_size 32 --rollout.micro_batch_size 4
        --train.micro_batch_size 8 --train.max_tokens_per_gpu 16384 --train.num_episodes 1 --data.max_samples 64
        --ckpt.save_steps 16)
    ray_up "$NAME" || { cat "$R/logs/ray_start_$NAME.log"; return 1; }
    RAY_ADDRESS=127.0.0.1:$RAY_PORT "$PY" -m openrlhf.cli.train_ppo_ray \
        --actor.model_name_or_path "$BASE" --reward.model_name_or_path "$R/rm/model" \
        --data.prompt_dataset "$DATA/prompts_train.jsonl" --data.input_key prompt --data.apply_chat_template \
        --data.max_len 1024 --rollout.max_new_tokens 512 --rollout.n_samples_per_prompt 1 \
        --rollout.temperature 1.0 --train.max_epochs 1 "${SIZE[@]}" \
        --ds.zero_stage 3 --ds.param_dtype bf16 --ds.packing_samples --train.dynamic_batch_enable \
        --actor.gradient_checkpointing_enable \
        --actor.adam.lr 1e-6 --critic.adam.lr 9e-6 --algo.kl.init_coef 0.01 --algo.kl.estimator k1 \
        --reward.normalize_enable --algo.advantage.is_correction_level token --algo.advantage.is_correction_mode clip \
        --vllm.enforce_eager --train.seed 42 \
        --ckpt.output_dir "$R/$NAME/model" --ckpt.path "$R/$NAME/ckpt" --ckpt.max_num 1 \
        --logger.tensorboard_dir "$R/$NAME/tb" --logger.logging_steps 1 --eval.steps -1 \
        "${RESUME[@]}" "$@" >"$R/logs/$NAME.log" 2>&1
    local CODE=$?
    ray stop --force >/dev/null 2>&1
    grep -a "Global step" "$R/logs/$NAME.log" | tail -1 | cut -c1-400
    [[ $CODE -eq 0 && -f $R/$NAME/model/config.json ]]
}
FOUR=(--actor.num_nodes 1 --actor.num_gpus_per_node 4 --ref.num_nodes 1 --ref.num_gpus_per_node 4
    --reward.num_nodes 1 --reward.num_gpus_per_node 4 --critic.num_nodes 1 --critic.num_gpus_per_node 4)
HYBRID=(--train.colocate_all --vllm.num_engines 4 --vllm.tensor_parallel_size 1 --vllm.gpu_memory_utilization 0.5
    --vllm.enable_sleep --ds.enable_sleep)

# Held-out evaluation: sampling, then scoring. Each process gets one GPU; 6 or 7 processes share 4 GPUs.
evaluate() {
    local E=$R/eval LIMIT=0 PIDS=() i=0 CODE=0 NAME M
    [[ $SMOKE == 1 ]] && LIMIT=16
    mkdir -p "$E"
    declare -A POL=([base]=$BASE [dpo]=$R/dpo/model [reinforce]=$R/rl_reinforce/model [ppo]=$R/rl_ppo/model
        [reinforce_async]=$R/rl_async/model [reinforce_b256]=$R/rl_reinforce_b256/model)
    local ORDER=(base dpo reinforce ppo reinforce_async reinforce_b256)
    cd "$LESSON" || return 1
    for NAME in "${ORDER[@]}"; do
        M=${POL[$NAME]}
        [[ -f $M/config.json ]] || { step "eval: no model for $NAME, skip"; continue; }
        if [[ ! -s $E/gen_$NAME.jsonl ]]; then
            CUDA_VISIBLE_DEVICES=$((i % NGPU)) "$PY" generate.py --model "$M" --label "$NAME" \
                --prompts "$DATA/prompts_eval.jsonl" --out "$E/gen_$NAME.jsonl" --limit $LIMIT \
                >"$R/logs/gen_$NAME.log" 2>&1 &
            PIDS+=($!)
        fi
        i=$((i + 1))
    done
    for p in "${PIDS[@]}"; do wait "$p" || CODE=1; done
    PIDS=()
    i=0
    for NAME in "${ORDER[@]}"; do
        [[ -s $E/gen_$NAME.jsonl && ! -s $E/score_$NAME.jsonl ]] || { i=$((i + 1)); continue; }
        CUDA_VISIBLE_DEVICES=$((i % NGPU)) "$PY" score.py responses --gen "$E/gen_$NAME.jsonl" --base "$BASE" \
            --policy "${POL[$NAME]}" --rm "$R/rm/model" --skywork "$SKYWORK" --deberta "$DEBERTA" \
            --out "$E/score_$NAME.jsonl" >"$R/logs/score_$NAME.log" 2>&1 &
        PIDS+=($!)
        i=$((i + 1))
    done
    if [[ ! -s $E/pairs_test_scores.jsonl ]]; then
        local PL=0
        [[ $SMOKE == 1 ]] && PL=64
        CUDA_VISIBLE_DEVICES=$((i % NGPU)) "$PY" score.py pairs --pairs "$DATA/pairs_test.jsonl" --limit $PL \
            --rm "$R/rm/model" --skywork "$SKYWORK" --deberta "$DEBERTA" --out "$E/pairs_test_scores.jsonl" \
            >"$R/logs/score_pairs.log" 2>&1 &
        PIDS+=($!)
    fi
    for p in "${PIDS[@]}"; do wait "$p" || CODE=1; done
    cd "$REPO" || return 1
    tail -qn1 "$R"/logs/gen_*.log "$R"/logs/score_*.log
    return $CODE
}

has check && { run check check || exit 1; }
has prefs && run prefs prefs
has rl_reinforce && run rl_reinforce rl rl_reinforce "${FOUR[@]}" "${HYBRID[@]}" --algo.advantage.estimator reinforce
has rl_ppo && run rl_ppo rl rl_ppo "${FOUR[@]}" "${HYBRID[@]}" --algo.advantage.estimator gae \
    --critic.model_name_or_path "$R/rm/model"
has rl_async && run rl_async rl rl_async --actor.num_nodes 1 --actor.num_gpus_per_node 2 --ref.num_nodes 1 \
    --ref.num_gpus_per_node 2 --reward.num_nodes 1 --reward.num_gpus_per_node 2 --train.colocate_all \
    --vllm.num_engines 2 --vllm.tensor_parallel_size 1 --vllm.gpu_memory_utilization 0.8 \
    --train.async_enable --train.async_queue_size 1 --algo.advantage.estimator reinforce
# Throughput sweep (README, section 10.3), only with STAGES=sweep: REINFORCE++ on the hybrid engine, 4 steps at each
# rollout batch size. Each size is one stage, so report.py gets its GPU use. The policies are not kept.
for B in 1024 2048 4096; do
    has sweep || break
    run sweep_b$B rl sweep_b$B "${FOUR[@]}" "${HYBRID[@]}" --algo.advantage.estimator reinforce \
        --rollout.batch_size $B --data.max_samples $((4 * B)) --train.num_episodes 1 --ckpt.save_steps -1
    rm -rf "${R:?}/sweep_b$B/model"
done
has eval && run eval evaluate
has report && run report "$PY" "$LESSON/report.py" --run "$R" --out "$OUT" --smoke "$SMOKE"
step "exit code $STATUS; run folder $R; results in $OUT"
exit $STATUS
