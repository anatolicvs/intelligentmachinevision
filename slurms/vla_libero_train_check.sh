#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxgpu
#SBATCH --constraint="A100-PCIE-80GB|A100-SXM4-80GB|H100|H200"
#SBATCH --job-name=vla_libero_train_check
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# Lesson E (vla/libero_eval/README.md), training path check: a short LoRA fine-tune of pi0 on the LIBERO data with
# openpi's own scripts. It checks the path, it does not make a policy: 1,000 steps are 3 % of the 30,000 steps of the config.
#   1. normalization statistics: openpi scripts/compute_norm_stats.py (CPU),
#   2. training: openpi scripts/train.py, config pi0_libero_low_mem_finetune (LoRA, batch size 32),
#   3. load the saved checkpoint and run one inference,
#   4. vla/tools/openpi_train_log.py: loss at start and end, steps for each second, GPU memory, checkpoint size.
# Submit from the repository root:
#
#   sbatch slurms/vla_libero_train_check.sh
#   sbatch --export=ALL,STEPS=2000 slurms/vla_libero_train_check.sh
#
# GPU: an A100 with 80 GB, an H100 or an H200. openpi states more than 22.5 GB for LoRA fine-tuning
# (third_party/openpi/README.md:29).
#
# Install one time (node with internet), all in the group data directory. See slurms/vla_libero_eval.sh for openpi.
#   module load maxwell pixi
#   D=/data/dust/group/it/crystalsfirst/aytac/openpi
#   pixi run --frozen python -I vla/tools/openpi_fetch_checkpoint.py pi0_base --list      # 12.01 GB
#   pixi run --frozen python -I vla/tools/openpi_fetch_checkpoint.py pi0_base
#   # LIBERO demonstrations in LeRobot format: 1,693 files, 34.94 GB, CC-BY-4.0. Check the size first; stop above 60 GB.
#   # HF_HUB_DISABLE_XET=1 and 3 workers: with the defaults the hub stopped the anonymous download after 496 files
#   # (HTTP 429). If it stops, wait 5 minutes and run the command again; it continues.
#   HF_HOME=$D/hf_home HF_HUB_DISABLE_XET=1 $D/venv/bin/python -c "from huggingface_hub import snapshot_download as f; \
#     f('physical-intelligence/libero', repo_type='dataset', revision='v2.0', max_workers=3, \
#       local_dir='$D/hf_home/lerobot/physical-intelligence/libero')"
#   # The first load writes an Arrow copy of the data to $D/hf_home/datasets (33 GiB more).
#
# Variables:
#   CONFIG       openpi training config. Default pi0_libero_low_mem_finetune
#   STEPS        training steps. Default 1000
#   EXP          experiment name. Default maxwell_check (the script overwrites this experiment)
#   MAX_FRAMES   frames for the normalization statistics. Default 20000 (a random sample). Empty: all frames
#   BASE_PARAMS  base weights. Default $OPENPI_ROOT/checkpoints/pi0_base/params
#   OUT          result file. Default vla/figures/libero/train_check.json
#   OPENPI_ROOT  Default /data/dust/group/it/crystalsfirst/aytac/openpi
# Outputs: $OUT; $OPENPI_ROOT/train/checkpoints/$CONFIG/$EXP/<last step>/{params,train_state,assets};
#          $OPENPI_ROOT/train/logs/train_<job>.log (a time in front of each line), gpu_<job>.csv
#
# openpi writes ./assets and ./checkpoints below the working directory (src/openpi/training/config.py:499-501):
# the working directory is $OPENPI_ROOT/train. openpi sets the JAX compile cache to ~/.cache/jax (scripts/train.py:203):
# HOME points to $OPENPI_ROOT/train/home for the openpi processes, so that cache is in the group directory too.

set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
OPENPI_ROOT=${OPENPI_ROOT:-/data/dust/group/it/crystalsfirst/aytac/openpi}
CONFIG=${CONFIG:-pi0_libero_low_mem_finetune}
STEPS=${STEPS:-1000}
EXP=${EXP:-maxwell_check}
MAX_FRAMES=${MAX_FRAMES-20000}
BASE_PARAMS=${BASE_PARAMS:-$OPENPI_ROOT/checkpoints/pi0_base/params}
OUT=${OUT:-$REPO/vla/figures/libero/train_check.json}
PY=$OPENPI_ROOT/venv/bin/python
JOB=${SLURM_JOB_ID:-local}
TRAIN=$OPENPI_ROOT/train
LOG=$TRAIN/logs/train_$JOB.log
GPU_LOG=$TRAIN/logs/gpu_$JOB.csv
DATASET=physical-intelligence/libero

mkdir -p "$OPENPI_ROOT/cache" "$TRAIN/logs" "$TRAIN/home"
chmod 750 "$OPENPI_ROOT/cache"
export OPENPI_DATA_HOME=$OPENPI_ROOT/cache/openpi_data
export HF_HOME=$OPENPI_ROOT/hf_home
export HF_LEROBOT_HOME=$OPENPI_ROOT/hf_home/lerobot
export XDG_CACHE_HOME=$OPENPI_ROOT/cache/xdg
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_openpi
export WANDB_MODE=disabled                   # no run data leaves the cluster
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # JAX takes GPU memory as needed, so the reported memory is the real use
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1         # the dataset is on disk: no request to the hub (anonymous requests have a rate limit)
export CUDA_VISIBLE_DEVICES=0   # one GPU also on a node with 4 GPUs: openpi would use all of them (scripts/train.py:198)

echo "[vla_libero_train_check] host $(hostname), job $JOB, config $CONFIG, $STEPS steps, experiment $EXP"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
for NEED in "$BASE_PARAMS" "$HF_LEROBOT_HOME/$DATASET/meta/info.json"; do
    if [[ ! -e "$NEED" ]]; then
        echo "[vla_libero_train_check] missing: $NEED. Run the install commands in the header of this script."
        exit 1
    fi
done
cd "$TRAIN" || exit 1

stamp() { while IFS= read -r LINE; do printf '%s %s\n' "$(date +%s.%N)" "$LINE"; done; }

# 1. Normalization statistics of state and actions (CPU). openpi needs them before a training run.
STATS=$TRAIN/assets/$CONFIG/$DATASET/norm_stats.json
T0=$(date +%s)
if [[ ! -f "$STATS" ]]; then
    # shellcheck disable=SC2086
    HOME=$TRAIN/home JAX_PLATFORMS=cpu "$PY" "$OPENPI_ROOT/repo/scripts/compute_norm_stats.py" --config-name "$CONFIG" \
        ${MAX_FRAMES:+--max-frames $MAX_FRAMES} 2>&1 | stamp > "$TRAIN/logs/norm_stats_$JOB.log"
    echo "[vla_libero_train_check] compute_norm_stats exit code ${PIPESTATUS[0]}, log $TRAIN/logs/norm_stats_$JOB.log"
    tail -3 "$TRAIN/logs/norm_stats_$JOB.log" | cut -c1-300
fi
T1=$(date +%s)
if [[ ! -f "$STATS" ]]; then
    echo "[vla_libero_train_check] no $STATS: stop"
    exit 1
fi
echo "[vla_libero_train_check] normalization statistics: $STATS ($((T1 - T0)) s)"

# 2. Training. GPU memory log: seconds since start, MiB in use on the GPU, MiB of the training process.
RC_FILE=$TRAIN/logs/train_$JOB.rc
rm -f "$RC_FILE"
(
    HOME=$TRAIN/home "$PY" "$OPENPI_ROOT/repo/scripts/train.py" "$CONFIG" --exp-name "$EXP" --overwrite \
        --num-train-steps "$STEPS" --log-interval 50 --save-interval "$STEPS" --no-wandb-enabled \
        --weight-loader.params-path "$BASE_PARAMS" 2>&1
    echo $? > "$RC_FILE"
) | stamp > "$LOG" &
TRAIN_PIPE=$!
(
    while [[ ! -f "$RC_FILE" ]]; do   # the job has the GPU alone: the largest process on it is the training process
        TOTAL=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        MINE=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tail -1)
        echo "$(( $(date +%s) - T1 )),${TOTAL:-},${MINE:-0}"
        sleep 15
    done
) > "$GPU_LOG" &
wait "$TRAIN_PIPE"
TRAIN_RC=$(cat "$RC_FILE" 2>/dev/null || echo 1)
T2=$(date +%s)
echo "[vla_libero_train_check] train.py exit code $TRAIN_RC after $((T2 - T1)) s, log $LOG"
grep -E "Step [0-9]+: " "$LOG" | cut -d' ' -f2- | sed -n '1p;$p'

# 3. Load the saved checkpoint as a policy and run one inference on the LIBERO example input of openpi.
CKPT=$TRAIN/checkpoints/$CONFIG/$EXP
LAST=$(find "$CKPT" -mindepth 1 -maxdepth 1 -type d -regex '.*/[0-9]+' 2>/dev/null | sort -V | tail -1)
LOAD_RC=1
if [[ -n "$LAST" ]]; then
    HOME=$TRAIN/home "$PY" - "$CONFIG" "$LAST" <<'EOF'
import sys
import numpy as np
from openpi.policies import libero_policy, policy_config
from openpi.training import config as openpi_config

policy = policy_config.create_trained_policy(openpi_config.get_config(sys.argv[1]), sys.argv[2])
actions = np.asarray(policy.infer(libero_policy.make_libero_example())["actions"])
assert np.isfinite(actions).all(), "actions are not finite"
print(f"[vla_libero_train_check] checkpoint {sys.argv[2]} loads; one inference gives actions of shape {actions.shape}")
EOF
    LOAD_RC=$?
fi
echo "[vla_libero_train_check] checkpoint load and inference exit code $LOAD_RC"

# 4. The facts as JSON.
cd "$REPO" || exit 1
"$PY" vla/tools/openpi_train_log.py --log "$LOG" --gpu "$GPU_LOG" --checkpoints "$CKPT" --out "$OUT" --extra "{
 \"job\": \"$JOB\", \"host\": \"$(hostname)\", \"gpu\": \"$GPU_NAME\", \"gpu_memory_total_mib\": $GPU_TOTAL,
 \"config\": \"$CONFIG\", \"steps\": $STEPS, \"experiment\": \"$EXP\", \"dataset\": \"$DATASET\",
 \"base_params\": \"$BASE_PARAMS\", \"norm_stats_max_frames\": \"${MAX_FRAMES:-all}\", \"norm_stats_seconds\": $((T1 - T0)),
 \"train_seconds\": $((T2 - T1)), \"train_exit_code\": $TRAIN_RC, \"checkpoint_load_exit_code\": $LOAD_RC,
 \"openpi_commit\": \"$(git -C "$OPENPI_ROOT/repo" rev-parse HEAD)\", \"train_log\": \"$LOG\"}"
REPORT_RC=$?
echo "[vla_libero_train_check] done"
[[ "$TRAIN_RC" == "0" && "$LOAD_RC" == "0" && "$REPORT_RC" == "0" ]]
