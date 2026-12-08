#!/bin/bash
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --job-name=object_map_view
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Serve recordings of the object map lab in the two ways of README section 9, for a fixed time.
# Both servers listen on 127.0.0.1 of the compute node. No other node can reach them.
# A second host reaches them with `ssh -L`: a compute node accepts SSH from a user with a running job there.
# The job ends by itself after SECONDS_UP seconds. It needs no GPU.
#
# Usage (from the repository root):
#   tools/submit.sh perception/object_map/serve_job.sh
#   tools/submit.sh --export=ALL,ROOT=/a/folder/with/rrd/files,FILE=object_map_seed0.rrd perception/object_map/serve_job.sh
# Plain sbatch works too with your own options, for example "sbatch -p cpu perception/object_map/serve_job.sh".
#
# Variables: ROOT (folder for way A), FILE (file below ROOT for way B), PORT_A, PORT_WEB, PORT_DATA,
# SECONDS_UP (at most 540: the time limit of the job is 10 minutes).

set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/../..}" || exit 1
[[ -f tools/serve_recordings.py ]] || {
    echo "[serve_job] $PWD is not the repository root. Submit from the root." >&2
    exit 2
}

DATA=${IMV_DATA:-$HOME/imv_data}  # the folder for large data: tools/site.example.sh
VENV=${VENV:-$DATA/rerun_env/venv}
ROOT=${ROOT:-$DATA/rerun_env/recordings/26014509}
FILE=${FILE:-object_map_seed0.rrd}
PORT_A=${PORT_A:-9100}
PORT_WEB=${PORT_WEB:-9190}
PORT_DATA=${PORT_DATA:-9877}
SECONDS_UP=${SECONDS_UP:-480}
NODE=$(hostname -f)

[[ -f "$ROOT/$FILE" ]] || {
    echo "[serve_job] no file $ROOT/$FILE" >&2
    exit 2
}
((SECONDS_UP <= 540)) || {
    echo "[serve_job] SECONDS_UP=$SECONDS_UP is more than 540" >&2
    exit 2
}

# `venv/bin/rerun` is a Python script that starts the real program as a child process.
# Thus the stop at the end ends the child first, then the script.
PYTHONUNBUFFERED=1 "$VENV/bin/python" tools/serve_recordings.py "$ROOT" --port "$PORT_A" &
PID_A=$!
"$VENV/bin/rerun" --serve-web --bind 127.0.0.1 --web-viewer-port "$PORT_WEB" --port "$PORT_DATA" "$ROOT/$FILE" &
PID_B=$!

for _ in $(seq 1 60); do
    [[ $(ss -ltn | grep -c -E "127\.0\.0\.1:($PORT_A|$PORT_WEB|$PORT_DATA)\s") -eq 3 ]] && break
    sleep 1
done
echo "[serve_job] listeners on $NODE:"
ss -ltn | grep -E ":($PORT_A|$PORT_WEB|$PORT_DATA)\s"
echo "[serve_job] ready for $SECONDS_UP s. On the second host:"
echo "[serve_job]   ssh -N -L $PORT_A:localhost:$PORT_A -L $PORT_WEB:localhost:$PORT_WEB -L $PORT_DATA:localhost:$PORT_DATA $NODE"
echo "[serve_job]   way A: http://127.0.0.1:$PORT_A/?rrd=$FILE"
echo "[serve_job]   way B: http://127.0.0.1:$PORT_WEB?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A$PORT_DATA%2Fproxy"

sleep "$SECONDS_UP"

pkill -TERM -P "$PID_B"
kill "$PID_A" "$PID_B" 2>/dev/null
wait "$PID_A" "$PID_B" 2>/dev/null
for _ in $(seq 1 20); do
    LEFT=$(ss -ltn | grep -c -E ":($PORT_A|$PORT_WEB|$PORT_DATA)\s")
    ((LEFT == 0)) && break
    sleep 0.5
done
echo "[serve_job] servers stopped. Listeners left on the three ports: $LEFT"
