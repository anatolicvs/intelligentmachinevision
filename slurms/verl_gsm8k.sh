#!/bin/bash
#SBATCH --time=0-14:00:00
#SBATCH --nodes=1
# GPU: 4 GPUs with 80 GB or more on each node (H200 or A100 80 GB); no V100
#SBATCH --job-name=verl_gsm8k
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The verl lesson (reinforcement_learning/verl/README.md): GRPO post-training of Qwen2.5-1.5B-Instruct on GSM8K
# with verl, on every GPU of the node. Submit from the repository root:
#
#   sbatch slurms/verl_gsm8k.sh                                     # all stages
#   sbatch --export=ALL,STAGES="check eval_base grpo" slurms/verl_gsm8k.sh
#   sbatch --export=ALL,SMOKE=1,SET=smoke slurms/verl_gsm8k.sh      # 4 steps of each run
#   sbatch --nodes=2 --export=ALL,STAGES="check grpo" slurms/verl_gsm8k.sh   # 8 GPUs on 2 nodes
#
# Install one time, on a machine with internet (the job runs offline):
#   bash reinforcement_learning/verl/install_env.sh
#
# Stages (a stage skips a training run whose final checkpoint exists):
#   check       environment, data, GPUs
#   eval_base   GSM8K test score of the base model: verl protocol (3 GPUs) and the GDPO-lesson protocol (1 GPU)
#   grpo        GRPO, verl's GSM8K reward, trainer mode sync, all GPUs of all nodes. With KILL_AT_STEP > 0 the
#               stage kills the driver and every Ray process at that step, starts Ray again and resumes
#   pair        GRPO and GDPO side by side, 2 + 2 GPUs (two Ray clusters), the two rewards of gsm8k_rewards.py.
#               GDPO runs with our fix env/gdpo_v1_reward_keys.patch (copy $VERL_ROOT/src_gdpo_fix)
#   gdpo_upstream  GDPO with the unpatched upstream code, all GPUs: the evidence for the fix (expect a failure)
#   async       the grpo run with trainer mode colocate_async (partial rollout, off-policy samples), all GPUs
#   async_sep   trainer mode separate_async: 2 trainer GPUs + 2 rollout GPUs, NCCL weight sync
#   merge       FSDP checkpoints -> Hugging Face folders (safetensors), verl.model_merger
#   eval_final  the merged models, one GPU each; the GDPO-lesson protocol for the grpo model
#   serve       vLLM OpenAI server load test of the grpo model: prefix caching on (GPU 0), off (GPU 1),
#               data parallel 2 (GPUs 2-3); concurrency 1, 8, 32, 128; Prometheus /metrics
#
# Scale-out: the job starts the Ray head on its first node and one Ray worker on each other node (srun), then
# runs the driver on the head node. trainer.nnodes follows SLURM_JOB_NUM_NODES. The stages pair and async_sep
# split one node and need a single node.
#
# Settings:
#   STAGES        default "check eval_base grpo pair async merge eval_final serve"
#   SET           run folder $VERL_ROOT/runs/$SET, default "main"
#   SMOKE=1       4 training steps (crash at step 3), 64 test questions, short load test
#   KILL_AT_STEP  default 25 (grpo stage only; 0 = no kill). save_freq is 10, so the run resumes from step 20
#   MODELS        runs for merge and eval_final, default "grpo grpo2 gdpo async async_sep"
#   VERL_ROOT     default $IMV_DATA/verl

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO" || exit 1

VERL_ROOT=${VERL_ROOT:-$IMV_DATA/verl}
STAGES=${STAGES:-check eval_base grpo pair async merge eval_final serve}
SET=${SET:-main}
SMOKE=${SMOKE:-0}
KILL_AT_STEP=${KILL_AT_STEP:-25}
MODELS=${MODELS:-grpo grpo2 gdpo async async_sep}
JOB=${SLURM_JOB_ID:-manual$$}
VENV=$VERL_ROOT/venv
PY=$VENV/bin/python
R=$VERL_ROOT/runs/$SET
DATA=$VERL_ROOT/data/gsm8k
GDPO_ROOT=${GDPO_ROOT:-$IMV_DATA/gdpo}
MODEL_SHA=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
MODEL=$VERL_ROOT/hf_home/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/$MODEL_SHA
mkdir -p "$R"/{logs,metrics,ckpt,hf,eval,serve,fault} || exit 1

export PYTHONNOUSERSITE=1 HF_HOME=$VERL_ROOT/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0 TOKENIZERS_PARALLELISM=false
export VLLM_CACHE_ROOT=$VERL_ROOT/vllm_cache TRITON_CACHE_DIR=$VERL_ROOT/triton_cache
unset PYTHONPATH
export PYTHONPATH=$REPO
export PATH=$VENV/bin:$PATH

# Ray 2.55 checks no token by default, and the Ray head listens on the network address of the node: any user who
# reaches the port could run code as you. So each job makes its own random token. The Ray processes, the driver and
# the workers on other nodes (srun) inherit it from the environment. No file holds it.
RAY_AUTH_TOKEN=$(od -An -tx1 -N32 /dev/urandom | tr -d ' \n')
[[ ${#RAY_AUTH_TOKEN} == 64 ]] || { echo "[verl] FAILED: no Ray token" >&2; exit 1; }
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN

NNODES=${SLURM_JOB_NUM_NODES:-1}
NGPU=$(nvidia-smi -L | wc -l)
NCPU=$(nproc)
has() { [[ " $STAGES " == *" $1 "* ]]; }
step() { echo "[verl] $(date +%H:%M:%S) $*"; }
fail() { echo "[verl] FAILED: $*" >&2; }
stamp() { echo -e "$1\t$2\t$(date +%s)" >>"$R/stages_$JOB.tsv"; }
step "job $JOB nodes $NNODES gpus/node $NGPU cpus $NCPU stages: $STAGES set: $SET smoke: $SMOKE"

# GPU utilization and memory of every GPU, every 10 s, for the whole job.
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 \
    >>"$R/gpu_util_$JOB.csv" &
SAMPLER=$!
cleanup() { kill "$SAMPLER" 2>/dev/null; ray stop --force >/dev/null 2>&1; }
trap cleanup EXIT

if [[ $SMOKE == 1 ]]; then
    RUN_LEN=(trainer.total_training_steps=4 trainer.test_freq=4 trainer.save_freq=2 trainer.val_before_train=False
             data.val_max_samples=64)
    EVAL_LIMIT=64; LEVELS=1,8; KILL_AT_STEP=3
else
    RUN_LEN=(trainer.total_epochs=1 trainer.test_freq=10 trainer.save_freq=10 trainer.val_before_train=True)
    EVAL_LIMIT=0; LEVELS=1,8,32,128
fi
STALL_S=${STALL_S:-1200}      # stop a training run after this many seconds without a new step
STARTUP_S=${STARTUP_S:-2400}  # ... or without a first step after its start (validation runs before step 1)

# The settings that every training run shares (Hydra overrides of verl/trainer/config/ppo_trainer.yaml).
COMMON=(
    data.train_files=$DATA/train.parquet data.val_files=$DATA/test.parquet
    data.train_batch_size=128 data.max_prompt_length=512 data.max_response_length=1024
    data.filter_overlong_prompts=True data.truncation=error data.seed=42
    actor_rollout_ref.model.path=$MODEL
    actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_mini_batch_size=64
    actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576
    actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.fsdp_config.param_offload=False actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 actor_rollout_ref.rollout.n=8
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=49152
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=49152
    algorithm.use_kl_in_reward=False
    algorithm.rollout_correction.rollout_is=token algorithm.rollout_correction.rollout_is_threshold=2.0
    trainer.critic_warmup=0 trainer.logger='["console","file"]' trainer.project_name=verl_gsm8k
    trainer.max_actor_ckpt_to_keep=2 trainer.resume_mode=auto
    ray_kwargs.ray_init.runtime_env.py_executable=null
    # The fused log-prob kernel of verl picks TileLang on NVIDIA GPUs (impl_backend auto). TileLang compiles with the
    # nvcc wheel of the lock (13.2) against the CUDA runtime headers of the lock (13.0), and CCCL stops this mix
    # ("CUDA compiler and CUDA toolkit headers are incompatible"). The Triton kernel of verl needs no nvcc.
    actor_rollout_ref.model.fused_kernel_options.impl_backend=triton
)
TWO_REWARDS=(
    reward.custom_reward_function.path=$REPO/reinforcement_learning/verl/gsm8k_rewards.py
    reward.custom_reward_function.name=compute_score
)

# --- Ray inside the job -------------------------------------------------------------------------------------
# ray_up NAME GPU_LIST PORT [WORKER_PORT_LOW]: a Ray head on this node with the given GPUs; one worker on each
# other node of the job (all their GPUs). Every port is explicit, so two clusters can share one node.
ray_up() {
    local name=$1 gpus=$2 port=$3 wlo=${4:-20000}
    local n=$(( $(tr -cd ',' <<<"$gpus" | wc -c) + 1 ))
    local tmp=/tmp/ray_${JOB}_$name
    local head_ip
    head_ip=$(hostname --ip-address | awk '{print $1}')
    CUDA_VISIBLE_DEVICES=$gpus ray start --head --node-ip-address="$head_ip" --port="$port" \
        --num-gpus="$n" --num-cpus=$(( NCPU / (NGPU / n) )) --temp-dir="$tmp" --disable-usage-stats \
        --dashboard-host=127.0.0.1 --dashboard-port=$((port + 1)) --ray-client-server-port=$((port + 2)) \
        --dashboard-agent-listen-port=$((port + 3)) --dashboard-agent-grpc-port=$((port + 4)) \
        --metrics-export-port=$((port + 5)) --runtime-env-agent-port=$((port + 6)) \
        --node-manager-port=$((port + 7)) --object-manager-port=$((port + 8)) \
        --min-worker-port="$wlo" --max-worker-port=$((wlo + 9999)) \
        --object-store-memory=$((64 * 1024 ** 3)) >"$R/logs/ray_${name}_$JOB.log" 2>&1 || return 1
    if (( NNODES > 1 )); then
        local node
        for node in $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tail -n +2); do
            srun --overlap --nodes=1 --ntasks=1 -w "$node" "$VENV/bin/ray" start --address="$head_ip:$port" \
                --num-gpus="$NGPU" --num-cpus="$NCPU" --disable-usage-stats --block \
                >>"$R/logs/ray_${name}_$JOB.log" 2>&1 &
        done
        local want=$(( n + (NNODES - 1) * NGPU )) have=0 t
        for t in $(seq 60); do
            have=$(RAY_ADDRESS=$head_ip:$port "$PY" -c "import ray; ray.init(); print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null | tail -1)
            [[ $have == "$want" ]] && break
            sleep 5
        done
        [[ $have == "$want" ]] || { fail "Ray cluster $name has $have GPUs, not $want"; return 1; }
    fi
    echo "$head_ip:$port"
}
ray_down_all() {  # stops every Ray process of this user on the head node, then waits until the GPUs are free
    ray stop --force >/dev/null 2>&1
    local t
    for t in $(seq 60); do
        [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]] && return 0
        sleep 2
    done
    fail "GPU processes left after ray stop"
}

# train NAME GPU_LIST PORT WORKER_PORT_LOW KILL_AT [overrides...]: one training run; with KILL_AT > 0 a crash test.
train() {
    local name=$1 gpus=$2 port=$3 wlo=$4 kill_at=$5; shift 5
    local ck=$R/ckpt/$name n=$(( $(tr -cd ',' <<<"$gpus" | wc -c) + 1 ))
    # RUN_PYTHONPATH puts a patched verl copy first, for the Ray cluster and the driver of this run only.
    local -x PYTHONPATH=${RUN_PYTHONPATH:-$PYTHONPATH}
    local nn=$NNODES
    (( n < NGPU )) && nn=1
    if [[ -f $R/ckpt/$name/DONE ]]; then step "$name: done before, skip"; return 0; fi
    # The trainer GPUs of each node: all GPUs of the Ray cluster, unless the run names its own split.
    local split=(trainer.n_gpus_per_node="$n")
    [[ " $* " == *" trainer.n_gpus_per_node="* ]] && split=()
    set -- "${split[@]}" trainer.nnodes="$nn" "$@"
    printf '%s\n' "${COMMON[@]}" "${RUN_LEN[@]}" "$@" >"$R/${name}_overrides.txt"
    local part=1 addr pid rc
    while :; do
        addr=$(ray_up "$name" "$gpus" "$port" "$wlo" | tail -1) || { fail "ray_up $name"; return 1; }
        step "$name part $part on GPUs $gpus x $nn nodes, Ray $addr"
        echo -e "start\t$part\t$(date +%s.%N)" >>"$R/fault/$name.tsv"
        RAY_ADDRESS=$addr VERL_FILE_LOGGER_PATH=$R/metrics/${name}_part$part.jsonl \
            setsid "$PY" -m verl.trainer.main_ppo "${COMMON[@]}" "${RUN_LEN[@]}" \
            trainer.experiment_name="$name" trainer.default_local_dir="$ck" "$@" \
            >"$R/logs/${name}_part$part.log" 2>&1 &
        pid=$!
        if (( kill_at > 0 && part == 1 )); then
            local last=0
            while kill -0 "$pid" 2>/dev/null; do
                last=$(tail -n 1 "$R/metrics/${name}_part1.jsonl" 2>/dev/null | grep -o '^{"step":[0-9]*' | grep -o '[0-9]*$')
                [[ -n $last && $last -ge $kill_at ]] && break
                sleep 3
            done
            if kill -0 "$pid" 2>/dev/null; then
                step "$name: crash test, SIGKILL to the driver and every Ray process at step $last"
                echo -e "kill\t$last\t$(date +%s.%N)" >>"$R/fault/$name.tsv"
                kill -9 -- -"$pid" 2>/dev/null
                ray_down_all
                echo -e "down\t$last\t$(date +%s.%N)" >>"$R/fault/$name.tsv"
                part=2
                continue
            fi
        fi
        # Stall watchdog: a hung weight sync (actor_rollout_ref_update_weights) once held 4 GPUs at 0 % for hours
        # (Slurm 26185146). Stop the run when its metrics file gets no new step for STALL_S seconds, or no first
        # step within STARTUP_S seconds, so the job ends and frees the node.
        local t0=$SECONDS mfile=$R/metrics/${name}_part$part.jsonl stalled=0
        while kill -0 "$pid" 2>/dev/null; do
            sleep 30
            if [[ -f $mfile ]]; then
                (( $(date +%s) - $(stat -c %Y "$mfile") > STALL_S )) && stalled=1
            else
                (( SECONDS - t0 > STARTUP_S )) && stalled=1
            fi
            if (( stalled )); then
                fail "$name: no new training step for $STALL_S s (or no first step in $STARTUP_S s): stop the run"
                echo -e "stall\t$part\t$(date +%s.%N)" >>"$R/fault/$name.tsv"
                kill -9 -- -"$pid" 2>/dev/null
                ray_down_all
                break
            fi
        done
        wait "$pid"; rc=$?
        (( stalled )) && rc=124
        echo -e "end\t$rc\t$(date +%s.%N)" >>"$R/fault/$name.tsv"
        [[ $rc == 0 ]] && touch "$ck/DONE"
        return $rc
    done
}

eval_verl() {  # eval_verl MODEL_DIR LABEL GPU_LIST
    "$PY" -m reinforcement_learning.verl.gsm8k_eval --model "$1" --label "$2" --data "$DATA/test.parquet" \
        --out "$R/eval/verl_$2.json" --gpus "$3" --limit "$EVAL_LIMIT" >"$R/logs/eval_verl_$2.log" 2>&1
}
eval_gdpo_protocol() {  # eval_gdpo_protocol MODEL LABEL GPU: the evaluation script of the GDPO lesson, unchanged
    [[ -x $GDPO_ROOT/venv/bin/python ]] || { fail "no GDPO environment: skip the GDPO-lesson protocol"; return 0; }
    local lim=()
    [[ $EVAL_LIMIT != 0 ]] && lim=(--limit "$EVAL_LIMIT")
    CUDA_VISIBLE_DEVICES=$3 HF_HOME=$GDPO_ROOT/hf_home PYTHONPATH= \
        "$GDPO_ROOT/venv/bin/python" reinforcement_learning/gdpo/gsm8k_eval.py --model "$1" --label "$2" \
        --out "$R/eval/gdpo_protocol_$2.json" "${lim[@]}" >"$R/logs/eval_gdpo_protocol_$2.log" 2>&1
}
last_step_dir() {  # the checkpoint folder with the highest step number
    ls -d "$R/ckpt/$1"/global_step_* 2>/dev/null | awk -F'global_step_' '{print $NF, $0}' | sort -n | tail -1 | cut -d' ' -f2-
}

# --- stages -------------------------------------------------------------------------------------------------
if has check; then
    step "check"; stamp check start
    [[ -x $PY && -f $DATA/train.parquet && -d $MODEL ]] || { fail "run reinforcement_learning/verl/install_env.sh"; exit 1; }
    "$PY" -c "
import torch, vllm, verl, ray
print('torch', torch.__version__, 'vllm', vllm.__version__, 'verl', verl.__version__, 'ray', ray.__version__)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(i, p.name, round(p.total_memory / 2**30), 'GiB', f'sm_{p.major}{p.minor}')
" || { fail "GPU check"; exit 1; }
    stamp check end
fi

if has eval_base; then
    step "eval_base"; stamp eval_base start
    eval_verl "$MODEL" base 0,1,2 & p1=$!
    eval_gdpo_protocol Qwen/Qwen2.5-1.5B-Instruct base 3 & p2=$!
    wait $p1 || fail "eval_verl base"
    wait $p2 || fail "eval_gdpo_protocol base"
    stamp eval_base end
fi

ALL_GPUS=$(seq -s, 0 $((NGPU - 1)))
if has grpo; then
    step "grpo"; stamp grpo start
    train grpo "$ALL_GPUS" 6379 20000 "$KILL_AT_STEP" algorithm.adv_estimator=grpo || fail "grpo"
    ray_down_all; stamp grpo end
fi

if has pair; then
    step "pair: GRPO and GDPO with two rewards, 2 + 2 GPUs"; stamp pair start
    train grpo2 0,1 6379 20000 0 algorithm.adv_estimator=grpo "${TWO_REWARDS[@]}" & p1=$!
    sleep 20  # the two Ray heads start one after the other
    RUN_PYTHONPATH=$VERL_ROOT/src_gdpo_fix:$REPO train gdpo 2,3 6479 30000 0 algorithm.adv_estimator=gdpo "${TWO_REWARDS[@]}" \
        reward.reward_manager.name=gdpo '+algorithm.gdpo_reward_keys=["accuracy_reward","format_reward"]' & p2=$!
    wait $p1 || fail "grpo2"
    wait $p2 || fail "gdpo"
    ray_down_all; stamp pair end
fi

if has gdpo_upstream; then
    step "gdpo_upstream: GDPO with the unpatched upstream code"; stamp gdpo_upstream start
    train gdpo_upstream "$ALL_GPUS" 6379 20000 0 algorithm.adv_estimator=gdpo "${TWO_REWARDS[@]}" \
        reward.reward_manager.name=gdpo '+algorithm.gdpo_reward_keys=["accuracy_reward","format_reward"]' \
        trainer.val_before_train=False || fail "gdpo_upstream (expected)"
    ray_down_all; stamp gdpo_upstream end
fi

if has async; then
    step "async: colocate_async"; stamp async start
    train async "$ALL_GPUS" 6379 20000 0 algorithm.adv_estimator=grpo trainer.v1.trainer_mode=colocate_async \
        || fail "async"
    ray_down_all; stamp async end
fi

if has async_sep; then
    step "async_sep: separate_async, 2 trainer GPUs + 2 rollout GPUs"; stamp async_sep start
    train async_sep "$ALL_GPUS" 6379 20000 0 algorithm.adv_estimator=grpo trainer.v1.trainer_mode=separate_async \
        trainer.n_gpus_per_node=2 actor_rollout_ref.rollout.nnodes=1 actor_rollout_ref.rollout.n_gpus_per_node=2 \
        actor_rollout_ref.rollout.checkpoint_engine.backend=nccl trainer.v1.separate_async.parameter_sync_step=2 \
        || fail "async_sep"
    ray_down_all; stamp async_sep end
fi

if has merge; then
    step "merge"; stamp merge start
    pids=()  # wait for these only: a bare `wait` would also wait for the GPU sampler, which never ends
    for name in $MODELS; do
        d=$(last_step_dir "$name")
        [[ -n $d && ! -f $R/hf/$name/config.json ]] || continue
        ( "$PY" -m verl.model_merger merge --backend fsdp --local_dir "$d/actor" --target_dir "$R/hf/$name" \
            >"$R/logs/merge_$name.log" 2>&1 && echo "${d##*/}" >"$R/hf/$name/SOURCE_STEP" ) || fail "merge $name" &
        pids+=($!)
    done
    (( ${#pids[@]} )) && wait "${pids[@]}"
    stamp merge end
fi

if has eval_final; then
    step "eval_final"; stamp eval_final start
    names=()
    for name in $MODELS; do
        [[ -f $R/hf/$name/config.json && ! -f $R/eval/verl_$name.json ]] && names+=("$name")
    done
    # One model on each GPU; with more models than GPUs, the rest waits for a free round.
    for ((k = 0; k < ${#names[@]}; k += NGPU)); do
        pids=()
        for ((g = 0; g < NGPU && k + g < ${#names[@]}; g++)); do
            eval_verl "$R/hf/${names[k + g]}" "${names[k + g]}" "$g" || fail "eval ${names[k + g]}" &
            pids+=($!)
        done
        wait "${pids[@]}"
    done
    if [[ " $MODELS " == *" grpo "* && -f $R/hf/grpo/config.json && ! -f $R/eval/gdpo_protocol_grpo.json ]]; then
        eval_gdpo_protocol "$R/hf/grpo" grpo 0 || fail "gdpo protocol grpo"
    fi
    stamp eval_final end
fi

if has serve && [[ ! -f $R/hf/grpo/config.json ]]; then
    fail "serve: no merged grpo model, skip"
elif has serve; then
    step "serve"; stamp serve start
    SERVED=qwen2.5-gsm8k-grpo-verl
    serve_up() {  # serve_up GPUS PORT NAME [vllm options...]
        local gpus=$1 port=$2 name=$3; shift 3
        CUDA_VISIBLE_DEVICES=$gpus setsid vllm serve "$R/hf/grpo" --host 127.0.0.1 --port "$port" \
            --served-model-name "$SERVED" --max-model-len 4096 --seed 0 --gpu-memory-utilization 0.85 "$@" \
            >"$R/logs/serve_$name.log" 2>&1 &
        echo $!
    }
    s1=$(serve_up 0 8100 pc_on --enable-prefix-caching)
    s2=$(serve_up 1 8101 pc_off --disable-prefix-caching)
    s3=$(serve_up 2,3 8102 dp2_pc_on --enable-prefix-caching --data-parallel-size 2)
    for sp in "8100 $s1" "8101 $s2" "8102 $s3"; do
        read -r port spid <<<"$sp"
        for t in $(seq 120); do
            curl -sf "http://127.0.0.1:$port/health" >/dev/null && break
            kill -0 "$spid" 2>/dev/null || { fail "vllm serve on port $port exited"; break; }
            sleep 5
        done
    done
    bench() {  # bench PORT NAME
        local w
        for w in zero_shot few_shot; do
            "$PY" -m reinforcement_learning.verl.serve_bench --url "http://127.0.0.1:$1" --model "$SERVED" \
                --data "$DATA/test.parquet" --train "$DATA/train.parquet" --workload "$w" --levels "$LEVELS" \
                --label "$2" --out "$R/serve/${2}_$w.json" --metrics-out "$R/serve/${2}_${w}_metrics.prom" \
                >>"$R/logs/bench_$2.log" 2>&1 || fail "bench $2 $w"
        done
    }
    bench 8100 pc_on & b1=$!
    bench 8101 pc_off & b2=$!
    bench 8102 dp2_pc_on & b3=$!
    wait $b1 $b2 $b3
    kill -- -"$s1" -"$s2" -"$s3" 2>/dev/null
    stamp serve end
fi

step "done"
