#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=vla_openpi_check
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Lesson D of third_party/_digests/iclr26_vla.md: openpi (pi0, pi0-FAST, pi0.5; Apache-2.0) on a GPU node.
#   0. FFmpeg 7 libraries for torchcodec (vla/tools/openpi_fetch_ffmpeg.py; one directory with FFmpeg libraries only),
#   1. openpi's own tests (all tests without the "manual" mark; they build the models with random weights),
#   2. vla/tools/iclr26_openpi_check.py: inference with pi05_droid and pi0_fast_droid on the README example input
#      (random-noise images: it gives the speed, not the quality),
#   3. vla/tools/openpi_real_frames.py: open-loop action prediction of pi05_droid on real DROID frames, with controls.
# Submit from the repository root:
#
#   tools/submit.sh slurms/vla_openpi_check.sh
#   tools/submit.sh --export=ALL,RUN_TESTS=0 slurms/vla_openpi_check.sh                    # steps 2 and 3
#   tools/submit.sh --export=ALL,RUN_TESTS=0,RUN_CHECK=0 slurms/vla_openpi_check.sh        # step 3 only: real frames
#   tools/submit.sh --export=ALL,RUN_CHECK=0,RUN_REAL=0 slurms/vla_openpi_check.sh         # step 1 only: openpi's tests
#
# Never V100: jax 0.5.3 with CUDA 12 and 12 GB checkpoints need a newer GPU. Keep the GPU class default.
# This script does not use pixi, so it also runs on nodes with an old pixi (see slurms/vla_iclr26_lessons.sh for the
# pixi versions).
#
# Install one time (login node or any node with internet), from the repository root. The code is the git submodule
# third_party/openpi. The environment, the checkpoints and the data are in the data folder $IMV_DATA:
#   source tools/env.sh                    # pixi and IMV_DATA from your site file
#   D=$IMV_DATA/openpi
#   GIT_LFS_SKIP_SMUDGE=1 git submodule update --init third_party/openpi
#   ln -sfn "$PWD/third_party/openpi" $D/repo          # back-link: this script reads the code through $D/repo
#   cd third_party/openpi
#   GIT_LFS_SKIP_SMUDGE=1 UV_CACHE_DIR=$D/uv_cache UV_PYTHON_INSTALL_DIR=$D/uv_python UV_PYTHON_PREFERENCE=only-managed \
#     UV_PROJECT_ENVIRONMENT=$D/venv pixi exec uv sync --frozen
#   cd -
#   pixi run --frozen python -I vla/tools/openpi_fetch_checkpoint.py pi05_droid          # 12.43 GB
#   pixi run --frozen python -I vla/tools/openpi_fetch_checkpoint.py pi0_fast_droid      # 10.84 GB
#   python3 -I vla/tools/openpi_fetch_ffmpeg.py                                          # FFmpeg 7.1.5 libraries, 50 MB download
#   $D/venv/bin/python -I vla/tools/openpi_real_frames.py --fetch                        # 40 DROID episodes, 96 MB
#
# Variables:
#   OPENPI_ROOT  Default $IMV_DATA/openpi
#   RUN_TESTS    1 (default) runs the openpi tests first, 0 skips them
#   RUN_CHECK    1 (default) runs the inference check on the README example input, 0 skips it
#   RUN_REAL     1 (default) runs the open-loop prediction on real DROID frames, 0 skips it
#   CONFIGS      checkpoints for the inference check. Default "pi05_droid pi0_fast_droid"
#   FFMPEG_LIB   directory with the FFmpeg 7 libraries. Default $OPENPI_ROOT/ffmpeg7/lib
#   TEST_TIMEOUT seconds for each of the two pytest runs. Default 1200. See the note on the training test below.
# Outputs: vla/figures/iclr26/lesson_d_openpi.json, vla/figures/iclr26/lesson_d_real_frames.{json,png},
#          $OPENPI_ROOT/logs/pytest_<job>_{src,scripts}.{log,xml}
# The script removes the temporary directory of each pytest run ($OPENPI_ROOT/work/pytest_<job>_*) when the run ends.
#
# FFmpeg: torchcodec 0.4.0 accepts FFmpeg 4 to 7 and looks for libavutil.so.56 to .59 in the system. The nodes have
# none. The directory $FFMPEG_LIB holds FFmpeg 7.1.5 libraries only, so LD_LIBRARY_PATH shadows no other library.
# openpi's short training test (scripts/train_test.py) is not stable on these nodes (2026-11-28, 17 runs: 3 passed,
# 10 aborted with the glibc message "corrupted double-linked list", 4 stalled; the same with and without FFmpeg).
# Each failure is in the part of the test that resumes from a checkpoint. `timeout` stops a stalled run, so the
# job still reaches steps 2 and 3. Exit code 124 means "stopped by the timeout", 134 means "aborted".
#
# openpi sets its cache directory OPENPI_DATA_HOME to mode 777 (src/openpi/shared/download.py:25-29, 151-153).
# The cache therefore sits below $OPENPI_ROOT/cache, which this script keeps at mode 750.
# WANDB_MODE=disabled: no run data leaves the cluster.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
OPENPI_ROOT=${OPENPI_ROOT:-$IMV_DATA/openpi}
RUN_TESTS=${RUN_TESTS:-1}
RUN_CHECK=${RUN_CHECK:-1}
RUN_REAL=${RUN_REAL:-1}
CONFIGS=${CONFIGS:-"pi05_droid pi0_fast_droid"}
FFMPEG_LIB=${FFMPEG_LIB:-$OPENPI_ROOT/ffmpeg7/lib}
TEST_TIMEOUT=${TEST_TIMEOUT:-1200}
PY=$OPENPI_ROOT/venv/bin/python
JOB=${SLURM_JOB_ID:-local}

mkdir -p "$OPENPI_ROOT/cache" "$OPENPI_ROOT/logs" "$OPENPI_ROOT/work"
chmod 750 "$OPENPI_ROOT/cache"
export OPENPI_DATA_HOME=$OPENPI_ROOT/cache/openpi_data
export HF_HOME=$OPENPI_ROOT/hf_home
export HF_LEROBOT_HOME=$OPENPI_ROOT/hf_home/lerobot
export XDG_CACHE_HOME=$OPENPI_ROOT/cache/xdg
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_openpi
export WANDB_MODE=disabled
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # JAX takes GPU memory as needed, so the reported memory is the real use
export TOKENIZERS_PARALLELISM=false

echo "[vla_openpi_check] host $(hostname), job $JOB"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"$PY" -c "import jax, torch, transformers; print('jax', jax.__version__, jax.devices(), 'torch', torch.__version__, 'transformers', transformers.__version__)"
echo "[vla_openpi_check] openpi commit $(git -C "$OPENPI_ROOT/repo" rev-parse HEAD)"

# Step 0: FFmpeg libraries for torchcodec. The tool downloads nothing when the directory is complete.
"$PY" -I "$REPO/vla/tools/openpi_fetch_ffmpeg.py" --root "$(dirname "$FFMPEG_LIB")" \
    || echo "[vla_openpi_check] WARNING: no FFmpeg libraries in $FFMPEG_LIB. openpi's test_with_real_dataset will fail."
export LD_LIBRARY_PATH=$FFMPEG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
"$PY" -I -c "
import re, torchcodec
from torchcodec.decoders import VideoDecoder
loaded = sorted(set(re.findall(r'(/\S*/lib(?:avutil|avcodec|torchcodec_decoder)\S*)', open('/proc/self/maps').read())))
print('[vla_openpi_check] torchcodec', torchcodec.__version__, 'loads with:')
print(*('    ' + path for path in loaded), sep='\n')
" || echo "[vla_openpi_check] WARNING: torchcodec does not load."

if [[ "$RUN_TESTS" == "1" ]]; then
    # Two runs. scripts/train_test.py sets JAX_PLATFORMS=cpu when pytest imports it (line 7); in one common run
    # that would move every model test to the CPU.
    for PART in "src packages" "scripts"; do
        NAME=pytest_${JOB}_${PART%% *}
        echo "[vla_openpi_check] openpi tests (not manual): $PART"
        # shellcheck disable=SC2086
        (cd "$OPENPI_ROOT/repo" && timeout --kill-after=30 "$TEST_TIMEOUT" "$PY" -m pytest -m "not manual" -p no:cacheprovider -rA --tb=short \
            --basetemp="$OPENPI_ROOT/work/$NAME" --junitxml="$OPENPI_ROOT/logs/$NAME.xml" $PART) \
            > "$OPENPI_ROOT/logs/$NAME.log" 2>&1
        echo "[vla_openpi_check] pytest exit code $? ($PART), log $OPENPI_ROOT/logs/$NAME.log"
        # Remove the temporary files of the tests. The training test leaves 3 GB of checkpoints for each run.
        rm -rf "${OPENPI_ROOT:?}/work/${NAME:?}"
        grep -E "^(PASSED|FAILED|ERROR|SKIPPED) |^=+ .*(passed|failed|error)" "$OPENPI_ROOT/logs/$NAME.log" | tail -70
    done
fi

cd "$REPO"
if [[ "$RUN_CHECK" == "1" ]]; then
    echo "[vla_openpi_check] inference: $CONFIGS"
    # shellcheck disable=SC2086
    "$PY" vla/tools/iclr26_openpi_check.py --root "$OPENPI_ROOT/checkpoints" --configs $CONFIGS
    echo "[vla_openpi_check] inference exit code $?"
fi
if [[ "$RUN_REAL" == "1" ]]; then
    echo "[vla_openpi_check] open-loop prediction on real DROID frames"
    if [[ ! -f "$OPENPI_ROOT/droid_sample/_fetch_manifest.json" ]]; then
        "$PY" -I vla/tools/openpi_real_frames.py --fetch --root "$OPENPI_ROOT/droid_sample"
    fi
    "$PY" vla/tools/openpi_real_frames.py --root "$OPENPI_ROOT/droid_sample" --checkpoints "$OPENPI_ROOT/checkpoints"
    echo "[vla_openpi_check] real frames exit code $?"
fi
echo "[vla_openpi_check] done"
