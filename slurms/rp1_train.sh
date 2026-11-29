#!/bin/bash
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxgpu
#SBATCH --constraint="A100|L40S|H100|H200"
#SBATCH --job-name=rp1_train
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# RoboParty RP1: run the upstream locomotion training (robolab task RP1-Flat, Isaac Lab 3.0.0,
# Newton MJWarp physics, RSL-RL PPO) on one GPU node, without a container.
# Guide: integrations/rp1/README.md. Digest: third_party/_digests/rp1.md.
# Submit from the repository root:
#
#   sbatch slurms/rp1_train.sh                                             # proof run: 4096 worlds, 600 iterations
#   sbatch --partition=allgpu slurms/rp1_train.sh                          # if maxgpu is at its 9-job limit
#   sbatch --export=ALL,NUM_ENVS=1024,MAX_ITERATIONS=20,REPORT_DIR=/data/dust/group/it/crystalsfirst/aytac/rp1/quick \
#       slurms/rp1_train.sh                                                # smoke test, 3 minutes
#   sbatch --export=ALL,MAX_ITERATIONS=9001 slurms/rp1_train.sh            # the upstream length (agent config)
#
# Variables:
#   TASK            upstream task id. Default RP1-Flat. Others: RP1-Rough, RP1-AMP, RP1-BeyondMimic, RP1-Parkour
#   NUM_ENVS        parallel worlds. Default 4096 (the value in the roboparty_train README)
#   MAX_ITERATIONS  PPO iterations. Default 600 (a proof run). Upstream default: 9001
#   SEED            random seed. Default 1
#   EXPORT          1 (default): call the upstream play script to write exported/policy.onnx
#   SIM2SIM         1 (default): run our MuJoCo evaluation on the exported file (RP1-Flat and RP1-Rough only)
#   REPORT          1 (default): write results/train_proof.json, figures/rp1_train_reward.png and
#                   results/train_proof_sim2sim.json below REPORT_DIR. 0: write no report.
#   REPORT_DIR      target of the report files. Default integrations/rp1.
#                   Give another directory for a smoke test, so the proof files in the repository stay.
#   RP1_ROOT        workspace root. Default /data/dust/group/it/crystalsfirst/aytac/rp1
#   LOG_ROOT        working directory of the run. Default $RP1_ROOT/runs.
#                   The trainer writes logs/rsl_rl/<experiment>/<timestamp>/ below it.
#   EXTRA_ARGS      more train options, added last
#
# Steps: 1 GPU check, 2 train, 3 ONNX export, 4 reward report, 5 sim-to-sim evaluation in plain MuJoCo.
# The result of a short run is "training path verified". It is not a trained policy.
#
# Install one time on a node with internet (login node or max-wng*):
#   bash integrations/rp1/install_upstream_train.sh     # Isaac Lab 3.0.0 + roboparty_train, 14 GB
#   bash integrations/rp1/install_env.sh                # MuJoCo + ONNX Runtime + Rerun for step 5, 0.7 GB

set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
RP1_ROOT=${RP1_ROOT:-/data/dust/group/it/crystalsfirst/aytac/rp1}
WS=$RP1_ROOT/train_ws/roboparty_train
PY=$WS/.venv/bin/python
TASK=${TASK:-RP1-Flat}
NUM_ENVS=${NUM_ENVS:-4096}
MAX_ITERATIONS=${MAX_ITERATIONS:-600}
SEED=${SEED:-1}
EXPORT=${EXPORT:-1}
SIM2SIM=${SIM2SIM:-1}
REPORT=${REPORT:-1}
REPORT_DIR=${REPORT_DIR:-$REPO/integrations/rp1}
LOG_ROOT=${LOG_ROOT:-$RP1_ROOT/runs}
EXTRA_ARGS=${EXTRA_ARGS:-}
read -r -a EXTRA <<< "$EXTRA_ARGS"

[[ -x $PY ]] || { echo "[rp1_train] $PY is missing. Run: bash integrations/rp1/install_upstream_train.sh" >&2; exit 2; }
[[ -f $REPO/integrations/rp1/train_report.py ]] || { echo "[rp1_train] submit from the repository root" >&2; exit 2; }

export PYTHONDONTWRITEBYTECODE=1          # keep the clones clean
export WANDB_MODE=disabled                # the upstream default logger is wandb; it asks for a login
export WARP_CACHE_PATH=$RP1_ROOT/warp_cache
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_rp1
mkdir -p "$LOG_ROOT" "$WARP_CACHE_PATH"

echo "[rp1_train] step 1/5: GPU check"
"$PY" - <<'PREFLIGHT_PY' || exit 2
import sys, torch
try:
    torch.ones(4, device="cuda").sum().item()
except Exception as exc:
    sys.stderr.write(f"[rp1_train] this node cannot run torch {torch.__version__}: {type(exc).__name__}: {exc}\n")
    raise SystemExit(1)
print(f"[rp1_train] torch {torch.__version__}  gpu {torch.cuda.get_device_name(0)}")
PREFLIGHT_PY
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "[rp1_train] host $(hostname), job ${SLURM_JOB_ID:-local}, glibc $(ldd --version | head -1 | awk '{print $NF}'), gpu $GPU"
echo "[rp1_train] task $TASK, worlds $NUM_ENVS, iterations $MAX_ITERATIONS, seed $SEED, logs $LOG_ROOT/logs/rsl_rl"

echo "[rp1_train] step 2/5: train (upstream robolab/scripts/rsl_rl/train.py)"
cd "$LOG_ROOT" || exit 1
START=$(date +%s)
"$PY" "$WS/robolab/scripts/rsl_rl/train.py" --task="$TASK" --viz=none --logger=tensorboard \
    --num_envs="$NUM_ENVS" --max_iterations="$MAX_ITERATIONS" --seed "$SEED" "${EXTRA[@]}" \
    | grep -v -E '^\s*(Episode_Reward|Curriculum|Episode_Termination)/|^[|+]'
STATUS=${PIPESTATUS[0]}
SECONDS_TRAIN=$(( $(date +%s) - START ))
RUN=$(ls -dt "$LOG_ROOT"/logs/rsl_rl/*/* 2>/dev/null | head -1)
LAST=$(ls -t "$RUN"/model_*.pt 2>/dev/null | head -1)
[[ $STATUS -eq 0 && -f $LAST ]] || { echo "[rp1_train] training failed (exit $STATUS), run directory '$RUN'" >&2; exit 1; }
echo "[rp1_train] run directory: $RUN  last checkpoint: $(basename "$LAST")  train time: ${SECONDS_TRAIN} s"

if [[ $EXPORT == 1 ]]; then
    echo "[rp1_train] step 3/5: ONNX export (upstream robolab/scripts/rsl_rl/play.py, stopped after the export)"
    # The play script exports first and then plays without an end. We stop it when the file exists.
    "$PY" "$WS/robolab/scripts/rsl_rl/play.py" --task="$TASK" --num_envs=1 --viz=none --checkpoint="$LAST" \
        > "$RUN/play_export.log" 2>&1 &
    PLAY_PID=$!
    for _ in $(seq 1 120); do
        [[ -f $RUN/exported/policy.onnx ]] && break
        kill -0 "$PLAY_PID" 2>/dev/null || break
        sleep 5
    done
    sleep 5
    kill -INT "$PLAY_PID" 2>/dev/null; sleep 10; kill -KILL "$PLAY_PID" 2>/dev/null
    wait "$PLAY_PID" 2>/dev/null
    if [[ -f $RUN/exported/policy.onnx ]]; then
        echo "[rp1_train] exported: $(ls "$RUN/exported" | tr '\n' ' ')"
    else
        echo "[rp1_train] no exported/policy.onnx. See $RUN/play_export.log" >&2
        tail -5 "$RUN/play_export.log" >&2
    fi
fi

cd "$REPO" || exit 1
if [[ $REPORT == 1 ]]; then
    echo "[rp1_train] step 4/5: reward report"
    "$PY" integrations/rp1/train_report.py --run "$RUN" --job "${SLURM_JOB_ID:-local}" --task "$TASK" \
        --num-envs "$NUM_ENVS" --seed "$SEED" --gpu "$GPU" --train-seconds "$SECONDS_TRAIN" \
        --out "$REPORT_DIR/results/train_proof.json" --figure "$REPORT_DIR/figures/rp1_train_reward.png"
    REPORT_STATUS=$?
else
    REPORT_STATUS=0
fi

EVAL_PY=$RP1_ROOT/venv/bin/python
if [[ $SIM2SIM == 1 && -f $RUN/exported/policy.onnx && -x $EVAL_PY && ( $TASK == RP1-Flat || $TASK == RP1-Rough ) ]]; then
    echo "[rp1_train] step 5/5: sim-to-sim evaluation of the exported file in plain MuJoCo (CPU)"
    "$EVAL_PY" integrations/rp1/eval_policy.py --robot rp1_24dof --config default \
        --policy "$RUN/exported/policy.onnx" --episodes 20 --seconds 10 \
        --out "$RUN/sim2sim_eval.json" || echo "[rp1_train] sim-to-sim evaluation failed" >&2
    if [[ $REPORT == 1 && -f $RUN/sim2sim_eval.json ]]; then
        cp "$RUN/sim2sim_eval.json" "$REPORT_DIR/results/train_proof_sim2sim.json"
    fi
fi
exit $REPORT_STATUS
