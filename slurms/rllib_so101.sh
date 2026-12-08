#!/bin/bash
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
# imv-gpu: default  # the whole node: APPO with 2 learners (GPUs 0, 1) and PPO with 2 learners (GPUs 2, 3)
#SBATCH --job-name=rllib_so101
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# RLlib lesson, experiment (c) and the production stage (reinforcement_learning/rllib/README.md, section 10):
#   train   APPO and PPO on the SO-101 word-goal task (reinforcement_learning/rllib/so101_env.py), at the same
#           time on one Ray cluster; each one gets half of the env runners and two learners on two GPUs
#   eval    the deploy protocol of vla/nemotron_vla (20 episodes for each goal) for both policies and for the
#           rsl_rl PPO expert, episodes in parallel processes
#   pick    for each run, the kept checkpoint with the highest training success, evaluated with the same protocol
#   export  the policy with the most successes to ONNX: ONNX Runtime against torch, latency on one CPU core, ONNX
#           policy evaluated
# Submit from the repository root:
#   tools/submit.sh slurms/rllib_so101.sh
#   tools/submit.sh --export=ALL,STAGES="eval pick export",RUN=... slurms/rllib_so101.sh
# Settings: STAGES ("train eval pick export"), TRAIN_MIN (270), CKPT_MIN (5), SEED (0), ALGOS ("APPO PPO"),
#           EXPERT (default $IMV_DATA/nemotron_vla/expert/seed0/model_999.pt), RUN ($RLLIB_ROOT/runs/so101_JOBID).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
source reinforcement_learning/rllib/ray_cluster.sh
RUN=${RUN:-$RLLIB_ROOT/runs/so101_${SLURM_JOB_ID:-manual}}
export RLLIB_RUN=$RUN
STAGES=${STAGES:-train eval pick export}
TRAIN_MIN=${TRAIN_MIN:-270}
CKPT_MIN=${CKPT_MIN:-5}   # a preemptible partition can requeue the job: a resume loses at most this time
SEED=${SEED:-0}
ALGOS=${ALGOS:-APPO PPO}
EXPERT=${EXPERT:-${NEMOTRON_VLA_ROOT:-$IMV_DATA/nemotron_vla}/expert/seed0/model_999.pt}
has() { [[ " $STAGES " == *" $1 "* ]]; }

rllib_setup "$RUN" || exit 1
rllib_monitor "$RUN"
NCPU=$(rllib_ncpu)
NGPU=$(nvidia-smi -L | wc -l)
read -ra algos <<< "$ALGOS"
NA=${#algos[@]}
LEARNERS=$(( NGPU / NA ))
(( LEARNERS >= 1 )) || LEARNERS=1
NRUN=$(( (NCPU - NA * LEARNERS - 6) / NA ))

if has train; then
    rllib_log "train ${algos[*]}: $NRUN env runners and $LEARNERS learners (1 GPU each) for each, $TRAIN_MIN min"
    pids=()
    for a in "${algos[@]}"; do
        [[ -f $RUN/${a}_s$SEED/summary.json ]] && continue     # done before a requeue
        "$RLLIB_PY" -m reinforcement_learning.rllib.train --algo "$a" --env SO101WordGoal-v0 --seed "$SEED" \
            --max-env-steps 1e12 --max-minutes "$TRAIN_MIN" --env-runners "$NRUN" --learners "$LEARNERS" \
            --gpus-per-learner 1 --eval-episodes 0 --checkpoint-every-min "$CKPT_MIN" --keep-checkpoints \
            --out "$RUN/${a}_s$SEED" --ray-address auto --auto-resume >> "$RUN/${a}_s$SEED.log" 2>&1 &
        pids+=($!)
    done
    status=0
    for p in "${pids[@]}"; do wait "$p" || status=1; done
    rllib_log "training ended, status $status"
    for a in "${algos[@]}"; do tail -1 "$RUN/${a}_s$SEED.log" | cut -c1-300; done
fi

# Evaluation and export need no Ray cluster: the CPU cores go to the episode processes.
if has eval || has pick || has export; then rllib_teardown; trap - EXIT; rllib_monitor "$RUN"; fi

if has eval; then
    mkdir -p "$RUN/eval"
    for a in "${algos[@]}"; do
        [[ -d $RUN/${a}_s$SEED/checkpoint ]] || { rllib_log "no checkpoint for $a"; continue; }
        "$RLLIB_PY" -m reinforcement_learning.rllib.so101_eval --checkpoint "$RUN/${a}_s$SEED/checkpoint" \
            --out "$RUN/eval/$a" --workers 40 2>&1 | grep "^\[so101_eval\]"
    done
    if [[ -f $EXPERT ]]; then
        "$RLLIB_PY" -m reinforcement_learning.rllib.so101_eval --expert "$EXPERT" --out "$RUN/eval/expert" \
            --workers 40 2>&1 | grep "^\[so101_eval\]"
    fi
fi

# The kept checkpoint with the highest training success (pick_checkpoint.py), evaluated with the same protocol.
if has pick; then
    for a in "${algos[@]}"; do
        d=$RUN/${a}_s$SEED
        [[ -d $d/checkpoints ]] || { rllib_log "no kept checkpoints for $a"; continue; }
        mkdir -p "$RUN/eval/${a}_picked"
        "$RLLIB_PY" -m reinforcement_learning.rllib.pick_checkpoint "$d" > "$RUN/eval/${a}_picked/pick.json" || continue
        ck=$("$RLLIB_PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['chosen']['path'])" \
            "$RUN/eval/${a}_picked/pick.json")
        rllib_log "pick $a: $ck"
        "$RLLIB_PY" -m reinforcement_learning.rllib.so101_eval --checkpoint "$ck" --out "$RUN/eval/${a}_picked" \
            --workers 40 2>&1 | grep "^\[so101_eval\]"
    done
fi

if has export; then
    # The policy with the most successes of all evaluated checkpoints (final and picked), on a tie the final one.
    read -r BEST EVAL_DIR CKPT <<< "$("$RLLIB_PY" - "$RUN" "$SEED" $ALGOS <<'PY'
import json, pathlib, sys
run, seed = pathlib.Path(sys.argv[1]), sys.argv[2]
best = None
for a in sys.argv[3:]:
    for name in (a, f"{a}_picked"):
        f = run / "eval" / name / "so101_eval_checkpoint.json"
        if not f.is_file():
            continue
        score = json.loads(f.read_text())["summary"]["all"]["success"]
        ckpt = run / f"{a}_s{seed}" / "checkpoint"
        if name.endswith("_picked"):
            ckpt = json.loads((f.parent / "pick.json").read_text())["chosen"]["path"]
        if best is None or score > best[0]:
            best = (score, a, name, str(ckpt))
print(" ".join(best[1:]) if best else "")
PY
)"
    [[ -n ${BEST:-} ]] || { rllib_log "no evaluated policy to export"; exit 1; }
    rllib_log "export $BEST from $CKPT"
    "$RLLIB_PY" -m reinforcement_learning.rllib.export_onnx --checkpoint "$CKPT" \
        --out "$RUN/export" 2>&1 | grep "^\[export\]"
    echo "$BEST" > "$RUN/export/ALGO"
    echo "$EVAL_DIR" > "$RUN/export/EVAL_DIR"
    "$RLLIB_PY" -m reinforcement_learning.rllib.so101_eval --onnx "$RUN/export/policy.onnx" --out "$RUN/export" \
        --workers 40 2>&1 | grep "^\[so101_eval\]"
fi
rllib_log "done"
