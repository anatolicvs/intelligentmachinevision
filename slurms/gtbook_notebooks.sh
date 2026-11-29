#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxcpu
#SBATCH --job-name=gtbook_notebooks
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# Run the notebooks of the book "Introduction to Robotics and Perception" (Dellaert, Hutchinson) headless, CPU only.
# Source: third_party/robotics. Runner: third_party/robotics/scripts/run_notebooks.py (upstream, not changed).
# Digest: third_party/_digests/robotics.md. Submit from the repository root:
#
#   sbatch slurms/gtbook_notebooks.sh                                    # core, offline, online: about 2 minutes
#   sbatch --export=ALL,STAGES=core slurms/gtbook_notebooks.sh           # 4 notebooks, about 40 seconds
#   sbatch --export=ALL,STAGES=online slurms/gtbook_notebooks.sh         # retry the 3 notebooks that download
#   sbatch --export=ALL,STAGES=custom,NOTEBOOKS="S71_drone_state.ipynb" slurms/gtbook_notebooks.sh
#
# Stages (each stage has its own summary.json):
#   core     S36, S44, S55, S64: Q-learning, Bayes filters, PRM and RRT, ICP and PoseSLAM.
#   offline  All tracked notebooks but the online three (58 of 61). With NO_NET=1 the stage runs in a
#            network namespace that has only the loopback interface: a pass proves that no download is necessary.
#   online   S53, S54, S76. They download from raw.githubusercontent.com (gtbook/diffdrive.py:49,
#            gtbook/stonehenge.py:17), download.pytorch.org (DeepLabV3), github.com (torch hub MiDaS) and zenodo.org.
#   custom   The notebooks in NOTEBOOKS, with network.
#
# Variables:
#   STAGES     stages to run, in this order. Default "core offline online".
#   NOTEBOOKS  notebook paths relative to third_party/robotics, for the stage custom.
#   WORKERS    notebooks in parallel (one kernel process each). Default 8.
#   TIMEOUT    seconds for each cell. Default 300, as upstream (_config.yml:13).
#   NO_NET     1 (default): remove the network in the stage offline (unshare -rn). 0: keep the network.
#   GTBOOK     data directory outside the repository. Default /data/dust/group/it/crystalsfirst/aytac/gtbook
#   VENV       the uv venv. Default $GTBOOK/venv (Python 3.13, gtbook 0.0.41, gtsam 4.3.0, CPU torch).
#   OUT_ROOT   parent of the run directories. Default $GTBOOK/runs
#   RUN_ID     name of the run directory. Default the Slurm job id.
#
# Install one time on a node with internet, outside the repository. The compute nodes max-wn151 and max-wng018
# had internet on 2026-11-28 (the job prints an HTTP probe of each download host):
#   source /etc/profile.d/modules.sh
#   module load maxwell pixi
#   export GTBOOK=/data/dust/group/it/crystalsfirst/aytac/gtbook
#   export UV_PYTHON_INSTALL_DIR=$GTBOOK/python UV_CACHE_DIR=$GTBOOK/uv_cache
#   mkdir -p $GTBOOK
#   pixi exec uv venv --managed-python --python 3.13 $GTBOOK/venv
#   pixi exec uv pip install --python $GTBOOK/venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchvision
#   pixi exec uv pip install --python $GTBOOK/venv/bin/python "gtbook>=0.0.41" "plotly>=5.24.1,<6" "kaleido>=0.2.1,<1" \
#     nbclient nbformat ipykernel ipywidgets pandas matplotlib pillow timm graphviz
# Install torch first: the second command then keeps the CPU build. gtbook 0.0.41 needs Python >= 3.13 (PyPI).
# gtbook.display draws the graphs with the Graphviz program dot: /usr/bin/dot of the node (2.44.0).
#
# Outputs: $OUT_ROOT/$RUN_ID/<stage>/ with summary.json, the executed notebook copies, *.result.json and
# *.error.txt (upstream formats); $OUT_ROOT/$RUN_ID/report.tsv (one line for each notebook); packages.txt.
# The job writes nothing into third_party/robotics. It compares `git status` before and after (exit 3 on a change).
# Exit status: 0 all notebooks passed, 1 one or more failed, 2 setup error, 3 the submodule tree changed.
#
# Checked 2026-11-28 at checkout bf65a5d: Slurm jobs 26013600 and 26013688 (43 code notebooks passed, 18 have no
# code, 0 failed) and job 26013828 (stage custom through --export).

set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
STAGES=${STAGES:-"core offline online"}
NOTEBOOKS=${NOTEBOOKS:-}
WORKERS=${WORKERS:-8}
TIMEOUT=${TIMEOUT:-300}
NO_NET=${NO_NET:-1}
GTBOOK=${GTBOOK:-/data/dust/group/it/crystalsfirst/aytac/gtbook}
VENV=${VENV:-$GTBOOK/venv}
OUT_ROOT=${OUT_ROOT:-$GTBOOK/runs}
RUN_ID=${RUN_ID:-${SLURM_JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}}

SRC=$REPO/third_party/robotics
PY=$VENV/bin/python
RUN_DIR=$OUT_ROOT/$RUN_ID
CORE=(S36_vacuum_RL.ipynb S44_logistics_perception.ipynb S55_diffdrive_planning.ipynb S64_driving_perception.ipynb)
ONLINE=(S53_diffdrive_sensing.ipynb S54_diffdrive_perception.ipynb S76_drone_learning.ipynb)
PROBE_URLS=(https://raw.githubusercontent.com/gtbook/robotics/main/README.md https://download.pytorch.org/whl/cpu/
    https://github.com/intel-isl/MiDaS https://zenodo.org/records/10765346)

[[ -x $PY ]] || { echo "[gtbook_notebooks] $PY is missing. Run the install block in this file." >&2; exit 2; }
[[ -f $SRC/scripts/run_notebooks.py ]] || { echo "[gtbook_notebooks] $SRC has no runner. Run: git submodule update --init third_party/robotics" >&2; exit 2; }
command -v dot >/dev/null || { echo "[gtbook_notebooks] the Graphviz program dot is not on PATH." >&2; exit 2; }

# Caches. Downloads stay in the group directory. Small per-job state goes to the node-local temporary directory.
JOB_TMP=$(mktemp -d "${TMPDIR:-/tmp}/gtbook_${RUN_ID}_XXXXXX")
trap 'rm -rf "$JOB_TMP"' EXIT
export TORCH_HOME=$GTBOOK/cache/torch
export HF_HOME=$GTBOOK/cache/huggingface
export MPLCONFIGDIR=$JOB_TMP/matplotlib
export IPYTHONDIR=$JOB_TMP/ipython
export JUPYTER_RUNTIME_DIR=$JOB_TMP/jupyter_runtime
mkdir -p "$RUN_DIR" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$IPYTHONDIR" "$JUPYTER_RUNTIME_DIR"

cd "$SRC"
echo "[gtbook_notebooks] host $(hostname), job ${SLURM_JOB_ID:-local}, date $(date -Is)"
echo "[gtbook_notebooks] source $SRC at $(git rev-parse --short HEAD), stages: $STAGES, workers $WORKERS"
echo "[gtbook_notebooks] run directory: $RUN_DIR"
echo "[gtbook_notebooks] $(dot -V 2>&1), $(nproc) CPUs, $("$PY" -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())')"
"$PY" -c 'import importlib.metadata as m; print("\n".join(sorted(f"{d.metadata["Name"]}=={d.version}" for d in m.distributions())))' > "$RUN_DIR/packages.txt"
git --no-optional-locks status --porcelain --ignored > "$JOB_TMP/tree_before.txt"

# Print the HTTP status of each download host. "000" means that the host is not reachable.
probe_network() {
    local url
    for url in "${PROBE_URLS[@]}"; do
        echo "[gtbook_notebooks] probe $url -> HTTP $(curl -s -o /dev/null -m 15 -L -w '%{http_code}' "$url" || true)"
    done
}

# run_stage NAME NET NOTEBOOK...   NET is "net" or "nonet".
run_stage() {
    local name=$1 net=$2 status=0
    shift 2
    local cmd=("$PY" scripts/run_notebooks.py --output "$RUN_DIR/$name" --workers "$WORKERS" --timeout "$TIMEOUT" "$@")
    if [[ $net == nonet ]] && ! unshare -rn ip link set lo up 2>/dev/null; then
        echo "[gtbook_notebooks] stage $name: unshare -rn is not possible on this node. The stage keeps the network."
        net=net
    fi
    echo "[gtbook_notebooks] stage $name: $# notebooks, network: $net"
    SECONDS=0
    if [[ $net == nonet ]]; then
        # New user and network namespace. Only the loopback interface exists: the kernels talk over 127.0.0.1.
        # The probe must print HTTP 000: it is the evidence in the log that the namespace has no network.
        echo "[gtbook_notebooks] probe in the namespace ${PROBE_URLS[0]} -> HTTP $(unshare -rn bash -c \
            'ip link set lo up; curl -s -o /dev/null -m 10 -w "%{http_code}" "$1"' _ "${PROBE_URLS[0]}" || true)"
        unshare -rn bash -c 'ip link set lo up && exec "$@"' _ "${cmd[@]}" || status=$?
    else
        "${cmd[@]}" || status=$?
    fi
    echo "$name $net $SECONDS $status" >> "$RUN_DIR/stages.txt"
    echo "[gtbook_notebooks] stage $name: exit $status after $SECONDS s"
    [[ $status == 0 ]] || FAILED=1
}

FAILED=0
: > "$RUN_DIR/stages.txt"
for stage in $STAGES; do
    case $stage in
    core)
        run_stage core net "${CORE[@]}"
        ;;
    offline)
        mapfile -t ALL < <(git ls-files '*.ipynb')
        OFFLINE=()
        for nb in "${ALL[@]}"; do
            [[ " ${ONLINE[*]} " == *" $nb "* ]] || OFFLINE+=("$nb")
        done
        if [[ $NO_NET == 1 ]]; then run_stage offline nonet "${OFFLINE[@]}"; else run_stage offline net "${OFFLINE[@]}"; fi
        ;;
    online)
        probe_network
        run_stage online net "${ONLINE[@]}"
        ;;
    custom)
        read -r -a CUSTOM <<< "$NOTEBOOKS"
        [[ ${#CUSTOM[@]} -gt 0 ]] || { echo "[gtbook_notebooks] the stage custom needs NOTEBOOKS." >&2; exit 2; }
        run_stage custom net "${CUSTOM[@]}"
        ;;
    *)
        echo "[gtbook_notebooks] STAGES=$stage is not valid. Use core, offline, online or custom." >&2
        exit 2
        ;;
    esac
done

# One line for each notebook: stage, notebook, status, seconds, failed cell, last line of the error.
"$PY" - "$RUN_DIR" <<'PYEOF'
import json, re, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
ansi = re.compile(r"\x1b\[[0-9;]*m")
rows = []
for line in (run_dir / "stages.txt").read_text().splitlines():
    stage, net, seconds, status = line.split()
    summary = run_dir / stage / "summary.json"
    if not summary.exists():
        print(f"[gtbook_notebooks] stage {stage}: no summary.json (the runner stopped before the first notebook)")
        continue
    results = json.loads(summary.read_text())["results"]
    counts = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
        error = [s for s in ansi.sub("", r.get("error", "")).splitlines() if s.strip()]
        rows.append((stage, r["notebook"], r["status"], str(r.get("seconds", 0)), str(r.get("cell", "")),
                     error[-1].strip()[:240] if error else ""))
    print(f"[gtbook_notebooks] stage {stage} (network: {net}, wall {seconds} s): "
          + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
header = ("stage", "notebook", "status", "seconds", "cell", "error")
(run_dir / "report.tsv").write_text("\n".join("\t".join(r) for r in [header, *rows]) + "\n")
for r in rows:
    if r[2] not in ("passed", "no_code"):
        print(f"[gtbook_notebooks] NOT PASSED {r[0]} {r[1]} cell {r[4]}: {r[5]}")
print(f"[gtbook_notebooks] report: {run_dir / 'report.tsv'}")
PYEOF

if ! git --no-optional-locks status --porcelain --ignored | diff "$JOB_TMP/tree_before.txt" - > "$RUN_DIR/submodule_tree.diff"; then
    echo "[gtbook_notebooks] the run changed $SRC:" >&2
    cat "$RUN_DIR/submodule_tree.diff" >&2
    exit 3
fi
rm -f "$RUN_DIR/submodule_tree.diff"
echo "[gtbook_notebooks] submodule tree unchanged. done: exit $FAILED, $RUN_DIR"
exit "$FAILED"
