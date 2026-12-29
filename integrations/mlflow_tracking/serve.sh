#!/usr/bin/env bash
# Starts the MLflow server and a loop that sends new TensorBoard points to it. Ctrl+C stops both.
#
#   bash integrations/mlflow_tracking/serve.sh                          # all lessons, new points each 60 s
#   MATCH=real2sim2real/ bash integrations/mlflow_tracking/serve.sh     # one lesson
#
# MLFLOW_PORT (default 5050: macOS uses port 5000 for AirPlay), SYNC_SECONDS (default 60), MATCH (default: all), IMV_MLFLOW (default $IMV_DATA/mlflow).
# The server listens on 127.0.0.1 only and has no password: each user of the same machine can open the port.
set -euo pipefail
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO"
export IMV_MLFLOW=${IMV_MLFLOW:-$IMV_DATA/mlflow} MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=1 MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false
PORT=${MLFLOW_PORT:-5050}
export MLFLOW_TRACKING_URI=http://127.0.0.1:$PORT
BIN=$IMV_MLFLOW/venv/bin
[[ -x $BIN/mlflow ]] || { echo "No environment. Run: bash integrations/mlflow_tracking/install_env.sh" >&2; exit 1; }
if (echo > "/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
  echo "Port $PORT is in use. Set another one: MLFLOW_PORT=$((PORT + 1)) bash integrations/mlflow_tracking/serve.sh" >&2
  exit 1
fi
mkdir -p "$IMV_MLFLOW/artifacts" "$IMV_MLFLOW/logs"
"$BIN/mlflow" server --host 127.0.0.1 --port "$PORT" --workers 2 \
  --backend-store-uri "sqlite:///$IMV_MLFLOW/mlflow.db" --artifacts-destination "$IMV_MLFLOW/artifacts" \
  > "$IMV_MLFLOW/logs/server_$PORT.log" 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
  curl -fs -o /dev/null "$MLFLOW_TRACKING_URI/health" && break
  kill -0 "$SERVER" 2>/dev/null || { tail -20 "$IMV_MLFLOW/logs/server_$PORT.log" >&2; exit 1; }
  sleep 1
done
echo "MLflow:  http://localhost:$PORT   (server log: $IMV_MLFLOW/logs/server_$PORT.log)"
JUMP=${CLUSTER_JUMP:-${CLUSTER_LOGIN:-}}      # the host that your laptop can reach from outside
echo "From your laptop:  ssh -N -L $PORT:localhost:$PORT${JUMP:+ -J ${CLUSTER_USER:-$USER}@$JUMP} ${CLUSTER_USER:-$USER}@$(hostname -f)"
echo "In the page: set the switch at the top left to 'Model training'. The mode 'GenAI' shows no training."
echo "With VS Code Remote: no ssh line. Forward port $PORT in the Ports view and open it in the browser."
"$BIN/python" -m integrations.mlflow_tracking.track sync --match "${MATCH:-}" --watch "${SYNC_SECONDS:-60}"
