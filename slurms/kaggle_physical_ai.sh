#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
#SBATCH --job-name=kaggle_physical_ai
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Proof run of the Kaggle notebooks of physical_ai/ (physical_ai/kaggle/README.md), headless on one CPU node.
# Each notebook runs in a new, empty folder, as it does on Kaggle: it writes the lesson files, makes its Python
# environment with uv, downloads its asset files, runs run.py and the tests of each lesson, and compares each
# number with the committed results.json. The job asks for 4 cores, the size of a Kaggle CPU machine.
# The node needs internet (PyPI, GitHub, Hugging Face). Submit from the repository root:
#
#   tools/submit.sh slurms/kaggle_physical_ai.sh                                        # all notebooks, full mode
#   tools/submit.sh --export=ALL,MODE=quick slurms/kaggle_physical_ai.sh                # the reduced mode
#   tools/submit.sh --export=ALL,NOTEBOOKS="p1_openusd p4_so101" slurms/kaggle_physical_ai.sh
#   bash slurms/kaggle_physical_ai.sh                                                   # the same, without Slurm
#
# Variables:
#   MODE       full (default) or quick.
#   NOTEBOOKS  short names: p1_openusd p2_newton p3_sensors p4_so101 p5_so101_data. Default: all.
#   TAG        a name for this machine in the output folder. Default: node. Use no host name.
#   PROOF      the work folder. Default: $IMV_DATA/physical_ai_kaggle_proof.
#   THREADS    threads of the math libraries. Default 4.
#   COLD       1 (default): before each notebook, delete the environments, the data and the Warp kernel cache of
#              this TAG, as on a new Kaggle machine. The package cache of uv stays.
#              2: the same, and each notebook starts with an empty package cache, so its time holds each download.
#              0: keep all.
# Outputs: $PROOF/runs/<notebook>_<MODE>_<TAG>/{run.ipynb, physical_ai_out/comparison.json, nbconvert.log}.
# Then collect the comparisons into the repository:
#   pixi run --frozen -e pora python -m physical_ai.kaggle.build_notebooks --collect "$PROOF/runs"

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
MODE=${MODE:-full}
NOTEBOOKS=${NOTEBOOKS:-"p1_openusd p2_newton p3_sensors p4_so101 p5_so101_data"}
TAG=${TAG:-node}
PROOF=${PROOF:-$IMV_DATA/physical_ai_kaggle_proof}
THREADS=${THREADS:-4}
COLD=${COLD:-1}
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_kaggle_physical_ai
export UV_CACHE_DIR=$PROOF/uv_cache UV_PYTHON_INSTALL_DIR=$PROOF/uv_python
export PAI_KAGGLE_MODE=$MODE PAI_KAGGLE_HEAVY=$PROOF/heavy_$TAG
export WARP_CACHE_PATH=$PAI_KAGGLE_HEAVY/warp_cache          # Warp compiles its CPU kernels into this folder

cd "$REPO"
kernel=(pixi run --frozen -e pora)
if ! command -v uv >/dev/null 2>&1; then                 # the notebooks call uv; keep it out of the pixi environment
    if [[ ! -x $PROOF/uvtool/bin/uv ]]; then
        "${kernel[@]}" python -m venv "$PROOF/uvtool" && "$PROOF/uvtool/bin/python" -m pip install -q uv
    fi
    export PATH=$PROOF/uvtool/bin:$PATH
fi
echo "[kaggle_physical_ai] job ${SLURM_JOB_ID:-local}, mode $MODE, tag $TAG, cold $COLD, $(uv --version)"
echo "[kaggle_physical_ai] CPU $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(nproc) cores for this job"
"${kernel[@]}" python -m physical_ai.kaggle.build_notebooks --check || exit 1

status=0
for name in $NOTEBOOKS; do
    notebook=physical_ai_$name.ipynb
    work=$PROOF/runs/physical_ai_${name}_${MODE}_$TAG
    if [[ "$COLD" != "0" ]]; then
        rm -rf "$PAI_KAGGLE_HEAVY"
        if [[ "$COLD" == "2" ]]; then                    # also no package cache and no Python of uv
            export UV_CACHE_DIR=$PAI_KAGGLE_HEAVY/uv_cache UV_PYTHON_INSTALL_DIR=$PAI_KAGGLE_HEAVY/uv_python
        fi
    fi
    rm -rf "$work" && mkdir -p "$work" && cp "physical_ai/kaggle/$notebook" "$work/" || { status=1; continue; }
    start=$(date +%s)
    (cd "$work" && "${kernel[@]}" --manifest-path "$REPO/pixi.toml" jupyter nbconvert --to notebook --execute \
        --ExecutePreprocessor.timeout=7200 --output run.ipynb "$notebook" > nbconvert.log 2>&1)
    code=$?
    echo "[kaggle_physical_ai] $notebook: exit $code in $(( $(date +%s) - start )) s"
    [[ $code -ne 0 ]] && { status=1; tail -n 15 "$work/nbconvert.log"; }
    [[ -f $work/physical_ai_out/comparison.json ]] && "${kernel[@]}" python - "$work/physical_ai_out/comparison.json" <<'EOF'
import json, sys
p = json.load(open(sys.argv[1]))
for row in p["lessons"]:
    t, c = row["tests"], row["comparison"]
    print(f"    {row['lesson']:26s} run {row['run']['seconds']:6.1f} s  tests {t['passed']} passed {t['failed']} failed "
          f"{t['skipped']} skipped in {t['seconds']:6.1f} s  values {c['values']}: {c['exact']} exact, {c['close']} close, "
          f"{c['machine']} machine, {c['different']} different, {c['missing']} missing")
print(f"    total {p['seconds']} s, runs and tests passed: {p['all_runs_and_tests_passed']}, "
      f"committed values repeat: {p['all_committed_values_repeat']}")
EOF
done
exit $status
