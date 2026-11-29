#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxgpu
#SBATCH --constraint="A100|L40S|H100|H200"
#SBATCH --job-name=vla_iclr26_lessons
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# Lessons A, B and C of third_party/_digests/iclr26_vla.md ("State of VLA Research at ICLR 2026"):
#   A  benchmark error bars (NumPy, CPU)                      vla/tools/iclr26_benchmark_ci.py
#   B  action-chunk tokenizers on real data, official FAST+   vla/tools/iclr26_action_tokenizers.py
#   C  discrete diffusion against autoregressive decoding     vla/tools/iclr26_discrete_diffusion.py  (GPU)
# Submit from the repository root:
#
#   sbatch slurms/vla_iclr26_lessons.sh
#   sbatch --export=ALL,LESSONS=C,STEPS=300,SEEDS=1,TAG=smoke slurms/vla_iclr26_lessons.sh       # smoke test of C
#   sbatch --export=ALL,LESSONS=C,STEPS=20000,SEEDS=1,TAG=tune20k slurms/vla_iclr26_lessons.sh   # longer training
#
# Never V100: the torch wheels of this repository have no sm_70 kernels. Keep the constraint.
#
# pixi and the partitions (measured with probe jobs 26015903 and 26015904 on 2026-11-28):
#   pixi.lock of this repository has version 7. `module load maxwell pixi` only puts /software/pixi/bin first in PATH.
#   maxgpu   (max-wng043):    /software is the file system max-software. /software/pixi/bin/pixi is 0.83.0. It reads the lock.
#   hpcgwgpu (max-hpcgwg001): /software is the file system com-software. /software/pixi/bin/pixi is 0.56.0. It does not.
#   ~/.pixi/bin/pixi (0.63.2, the first pixi in PATH without the module) does not read it either.
#   Job 26014744 failed for this reason: "The lock file version is 7, but only up to including version 6 is supported".
# This script therefore tests each pixi it can find and takes the first one that reads the lock file.
# It stops in the first seconds, with the list of what it tried, if none does.
#
# Variables:
#   LESSONS        letters to run. Default ABC.
#   STEPS          training steps per model in lesson C. Default 12000.
#   SEEDS          training seeds in lesson C. Default 3.
#   TAG            suffix of the lesson C output files. Default empty (the files that the digest cites).
#   OPENPI_ROOT    the openpi install with the FAST tokenizer copy. Default /data/dust/group/it/crystalsfirst/aytac/openpi
#   PIXI           a pixi binary to try first. Default empty.
#   PIXI_FALLBACK  a pixi binary on a file system that every partition sees. The script tries it after the module's pixi.
#                  Default /data/dust/group/it/crystalsfirst/aytac/pixi/0.83.0/bin/pixi (a copy of the max-software binary).
# Environments: A and C run in the default pixi environment (torch, scipy). B runs in the openpi uv environment,
# because it needs pyarrow and transformers; install: see slurms/vla_openpi_check.sh.
# Outputs: vla/figures/iclr26/lesson_{a,b,c}_*.{json,png}

set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
LESSONS=${LESSONS:-ABC}
STEPS=${STEPS:-12000}
SEEDS=${SEEDS:-3}
TAG=${TAG:-}
OPENPI_ROOT=${OPENPI_ROOT:-/data/dust/group/it/crystalsfirst/aytac/openpi}
OPENPI_PY=$OPENPI_ROOT/venv/bin/python
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_vla_iclr26
export HF_HOME=$OPENPI_ROOT/hf_home
export HF_HUB_OFFLINE=1
export FAST_TOKENIZER_DIR=$OPENPI_ROOT/hf_fast

source /etc/profile.d/modules.sh
module load maxwell pixi
cd "$REPO"

# Take the first pixi that can read pixi.lock and start the default environment. Stop early if none can.
PIXI_FALLBACK=${PIXI_FALLBACK:-/data/dust/group/it/crystalsfirst/aytac/pixi/0.83.0/bin/pixi}
LOCK_VERSION=$(sed -n 's/^version: *//p;1q' pixi.lock)
TRIED=""
CHOSEN=""
for CANDIDATE in "${PIXI:-}" "$(command -v pixi || true)" "$PIXI_FALLBACK" "$HOME/.pixi/bin/pixi"; do
    [[ -n "$CANDIDATE" && -x "$CANDIDATE" ]] || continue
    [[ "$TRIED" == *"  $CANDIDATE ("* ]] && continue
    if "$CANDIDATE" run --frozen python -c "import sys" > /dev/null 2>&1; then
        CHOSEN=$CANDIDATE
        break
    fi
    TRIED+="  $CANDIDATE ($("$CANDIDATE" --version 2>&1 | head -1)): cannot run the frozen environment"$'\n'
done
if [[ -z "$CHOSEN" ]]; then
    {
        echo "[vla_iclr26_lessons] ERROR: no pixi on $(hostname) (partition ${SLURM_JOB_PARTITION:-none}) reads pixi.lock version $LOCK_VERSION."
        echo "Tried:"
        printf '%s' "$TRIED"
        echo "Known on 2026-11-28: pixi 0.83.0 reads the lock file. pixi 0.56.0 and 0.63.2 do not."
        echo "Fix 1: submit to maxgpu. Its /software/pixi/bin/pixi is 0.83.0."
        echo "Fix 2: give a newer binary: sbatch --export=ALL,PIXI=/path/to/pixi slurms/vla_iclr26_lessons.sh"
    } >&2
    exit 3
fi
PIXI=$CHOSEN
echo "[vla_iclr26_lessons] host $(hostname), partition ${SLURM_JOB_PARTITION:-none}, job ${SLURM_JOB_ID:-local}, lessons $LESSONS"
echo "[vla_iclr26_lessons] pixi.lock version $LOCK_VERSION, using $PIXI ($("$PIXI" --version))"
[[ -n "$TRIED" ]] && printf '[vla_iclr26_lessons] skipped, cannot read the lock file:\n%s' "$TRIED"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo "[vla_iclr26_lessons] tests in the pixi environment"
"$PIXI" run --frozen python -m pytest -q -p no:cacheprovider \
    vla/tests/test_benchmark_stats.py vla/tests/test_action_chunk_tokenizers.py vla/tests/test_discrete_diffusion.py \
    vla/tests/test_rt_action_tokens.py

if [[ "$LESSONS" == *A* ]]; then
    echo "[vla_iclr26_lessons] lesson A"
    "$PIXI" run --frozen python vla/tools/iclr26_benchmark_ci.py > /dev/null
fi
if [[ "$LESSONS" == *B* ]]; then
    echo "[vla_iclr26_lessons] lesson B: tests against the official FAST code, then the experiment (openpi environment)"
    "$OPENPI_PY" -m pytest -q -p no:cacheprovider vla/tests/test_action_chunk_tokenizers.py
    "$OPENPI_PY" vla/tools/iclr26_action_tokenizers.py
fi
if [[ "$LESSONS" == *C* ]]; then
    echo "[vla_iclr26_lessons] lesson C"
    "$PIXI" run --frozen python vla/tools/iclr26_discrete_diffusion.py --steps "$STEPS" --seeds "$SEEDS" ${TAG:+--tag "$TAG"}
fi
echo "[vla_iclr26_lessons] done"
