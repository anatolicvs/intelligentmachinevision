#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
# imv-gpu: default  # the whole node: the learner series uses 1, 2 and 4 GPUs
#SBATCH --job-name=rllib_scaling
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# RLlib lesson, experiments (b), (d) and (e) (reinforcement_learning/rllib/README.md, sections 9, 11 and 12):
#   scaling  APPO on HalfCheetah-v5 with 4, 16, 64 and all-core env runners (1 learner, 1 GPU), then all-core env
#            runners with 2 and 4 learners (1 GPU each) and with aggregator actors. Each point runs alone on the
#            node for MINUTES minutes, so the throughput numbers do not share the node with another run.
#   fault    APPO with 32 env runners: SIGKILL of 8 env runners, two times; checkpoint; a new driver restores it.
#   metrics  during "fault": Prometheus scrapes Ray's metrics agent; the run also scrapes the endpoint itself.
# Submit from the repository root:
#   tools/submit.sh slurms/rllib_scaling.sh
#   tools/submit.sh --export=ALL,PHASES="fault metrics" slurms/rllib_scaling.sh
# Settings: PHASES ("scaling fault metrics"), MINUTES (5, each scaling point), FAULT_MIN (4, each fault phase),
#           RESTORE_MIN (3), RUN (default $RLLIB_ROOT/runs/scaling_JOBID).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
source reinforcement_learning/rllib/ray_cluster.sh
RUN=${RUN:-$RLLIB_ROOT/runs/scaling_${SLURM_JOB_ID:-manual}}
export RLLIB_RUN=$RUN
PHASES=${PHASES:-scaling fault metrics}
MINUTES=${MINUTES:-5}
FAULT_MIN=${FAULT_MIN:-4}
RESTORE_MIN=${RESTORE_MIN:-3}
has() { [[ " $PHASES " == *" $1 "* ]]; }

rllib_setup "$RUN" || exit 1
rllib_monitor "$RUN"
NCPU=$(rllib_ncpu)
NGPU=$(nvidia-smi -L | wc -l)

point() {  # NAME ENV_RUNNERS LEARNERS AGGREGATORS
    local name=$1 n=$2 l=$3 a=$4
    [[ -f $RUN/scaling/$name/summary.json ]] && return 0     # done before a requeue
    rm -rf "${RUN:?}/scaling/$name"
    rllib_log "scaling point $name: $n env runners, $l learners, $a aggregators per learner"
    "$RLLIB_PY" -m reinforcement_learning.rllib.train --algo APPO --env HalfCheetah-v5 --seed 0 \
        --max-env-steps 1e12 --max-minutes "$MINUTES" --eval-episodes 0 --checkpoint-every-min 1e9 \
        --env-runners "$n" --learners "$l" --gpus-per-learner 1 --aggregators "$a" \
        --out "$RUN/scaling/$name" --ray-address auto > "$RUN/scaling/$name.log" 2>&1 \
        || { tail -20 "$RUN/scaling/$name.log" >&2; return 1; }
    tail -1 "$RUN/scaling/$name.log" | cut -c1-200
}

if has scaling; then
    mkdir -p "$RUN/scaling"
    # All cores: 1 CPU for each learner and aggregator, 6 cores for the driver and Ray.
    MAXN=$((NCPU - NGPU - 2 * NGPU - 6))
    for n in 4 16 64 "$MAXN"; do point "n${n}_l1" "$n" 1 0; done
    for l in 2 "$NGPU"; do point "n${MAXN}_l$l" "$MAXN" "$l" 0; done
    point "n${MAXN}_l${NGPU}_a2" "$MAXN" "$NGPU" 2
fi

if has fault && [[ ! -f $RUN/fault/restore_summary.json ]]; then
    rm -rf "${RUN:?}/fault"
    mkdir -p "$RUN/fault"
    PROM_PID=""
    if has metrics; then
        PROM=$(ls -d "$RLLIB_ROOT"/prometheus/prometheus-*.linux-amd64 | tail -1)/prometheus
        CONF=$RAY_TMP/session_latest/metrics/prometheus/prometheus.yml
        [[ -f $CONF ]] || rllib_log "no Ray Prometheus config at $CONF"
        cp -r "$RAY_TMP/session_latest/metrics/grafana/dashboards" "$RUN/fault/ray_grafana_dashboards" 2>/dev/null
        # Ray's config plus the Bearer token of the cluster (token authentication is on by default in Ray 2.61;
        # install_and_start_prometheus.py:25-29 appends the same block). The file names the token file only.
        cp "$CONF" "$RUN/fault/prometheus.yml"
        TOKEN_FILE=${RAY_AUTH_TOKEN_PATH:-$HOME/.ray/auth_token}
        [[ -f $TOKEN_FILE ]] && printf '  authorization:\n    type: Bearer\n    credentials_file: %s\n' \
            "$TOKEN_FILE" >> "$RUN/fault/prometheus.yml"
        "$PROM" --config.file="$RUN/fault/prometheus.yml" --storage.tsdb.path="$RUN/fault/prom_data" \
            --web.listen-address=127.0.0.1:9090 > "$RUN/fault/prometheus.log" 2>&1 &
        PROM_PID=$!
        _RLLIB_PIDS+=("$PROM_PID")
        rllib_log "Prometheus $("$PROM" --version 2>&1 | head -1) pid $PROM_PID"
    fi
    FAULT_START=$(date +%s)
    "$RLLIB_PY" -m reinforcement_learning.rllib.fault kill --out "$RUN/fault" --env-runners 32 --kills 8 \
        --kill-rounds 2 --baseline-min "$FAULT_MIN" --recover-min "$FAULT_MIN" --gpus-per-learner 1 \
        $(has metrics && echo "--scrape-port $RAY_METRICS_PORT --scrape-every 10") \
        > "$RUN/fault/kill.log" 2>&1 || { tail -30 "$RUN/fault/kill.log" >&2; exit 1; }
    grep "^\[fault\] killed" "$RUN/fault/kill.log"
    "$RLLIB_PY" -m reinforcement_learning.rllib.fault restore --out "$RUN/fault" \
        --checkpoint "$RUN/fault/checkpoint" --minutes "$RESTORE_MIN" > "$RUN/fault/restore.log" 2>&1 \
        || { tail -30 "$RUN/fault/restore.log" >&2; exit 1; }
    tail -1 "$RUN/fault/restore.log" | cut -c1-400
    if [[ -n $PROM_PID ]]; then
        "$RLLIB_PY" -m reinforcement_learning.rllib.metrics_query --prometheus http://127.0.0.1:9090 \
            --start "$FAULT_START" --end "$(date +%s)" --out "$RUN/fault/prometheus_series.json" \
            || rllib_log "Prometheus query failed"
    fi
fi
rllib_log "done"
