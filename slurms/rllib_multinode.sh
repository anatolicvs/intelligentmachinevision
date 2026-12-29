#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --job-name=rllib_multinode
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# RLlib lesson: one Ray cluster over two CPU nodes (reinforcement_learning/rllib/README.md, section 7).
# The first node runs the Ray head, the second node a Ray worker (ray_cluster.sh). APPO on HalfCheetah-v5 with a
# CPU learner and env runners on all cores of both nodes. config.json of the run lists the env runners of each node.
# Submit from the repository root (a CPU partition; no GPU):
#   sbatch slurms/rllib_multinode.sh
# Settings: MINUTES (8), RUN (default $RLLIB_ROOT/runs/multinode_JOBID).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO" || exit 1
source reinforcement_learning/rllib/ray_cluster.sh
RUN=${RUN:-$RLLIB_ROOT/runs/multinode_${SLURM_JOB_ID:-manual}}
export RLLIB_RUN=$RUN
MINUTES=${MINUTES:-8}

rllib_setup "$RUN" || exit 1
rllib_monitor "$RUN"
TOTAL=$("$RLLIB_PY" -c "import ray; ray.init(address='auto', logging_level='ERROR'); \
print(int(ray.cluster_resources()['CPU']))" 2>/dev/null | tail -1)
# 4 cores for the learner, 6 for the driver and Ray on the head node.
N=$(( TOTAL - 4 - 6 ))
rllib_log "cluster: $TOTAL cores on ${SLURM_JOB_NUM_NODES:-1} nodes; APPO with $N env runners and a CPU learner"
"$RLLIB_PY" -m reinforcement_learning.rllib.train --algo APPO --env HalfCheetah-v5 --seed 0 --max-env-steps 1e12 \
    --max-minutes "$MINUTES" --env-runners "$N" --learners 1 --gpus-per-learner 0 --cpus-per-learner 4 \
    --eval-episodes 0 --checkpoint-every-min 1e9 --out "$RUN/appo" --ray-address auto > "$RUN/appo.log" 2>&1 \
    || { tail -30 "$RUN/appo.log" >&2; exit 1; }
grep "^\[train\] done" "$RUN/appo.log" | cut -c1-400
"$RLLIB_PY" -c "import json; c = json.load(open('$RUN/appo/config.json')); print('[rllib] nodes', c['nodes'], \
'env runners per node', c['env_runners_per_node'])"
rllib_log "done"
