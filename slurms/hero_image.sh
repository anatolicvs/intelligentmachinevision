#!/bin/bash
#SBATCH --time=0-00:30:00
#SBATCH --nodes=1
#SBATCH --partition=maxcpu
#SBATCH --job-name=hero_image
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# The image at the top of README.md: the SO-ARM100 arm holds an apple. CPU only, about 3 minutes.
#   Stage 1: MuJoCo physics. The arm picks the apple off a block and holds it (tools/hero_arm_apple.py).
#   Stage 2: Blender Cycles. A path-traced picture of the last simulation frame (tools/hero_render_blender.py).
# Credits and method: assets/readme/CREDITS.md. Submit from the repository root:
#
#   sbatch slurms/hero_image.sh
#   sbatch --export=ALL,SAMPLES=64,WIDTH=800,HEIGHT=450,OUT=logs/hero/preview.jpg slurms/hero_image.sh   # preview
#   sbatch --export=ALL,SWEEP=1 slurms/hero_image.sh     # also: which friction values and apple sizes hold
#
# Variables:
#   SAMPLES   light paths for each pixel. Default 384.
#   WIDTH, HEIGHT   picture size in pixels. Default 1600 x 900.
#   OUT       picture file, .jpg or .png. Default assets/readme/so100_apple.jpg.
#   SWEEP     1 runs the friction and size sweep too and writes assets/readme/so100_apple_sweep.json. Default 0.
#   SIM_PY    Python with mujoco and scipy. Default third_party/mujoco_playground/.venv/bin/python.
#   BLENDER_PY  Python with bpy. Default /data/dust/group/it/crystalsfirst/aytac/blender/venv/bin/python.
#
# Install the renderer one time (970 MB, outside the repository):
#   source /etc/profile.d/modules.sh && module load maxwell pixi
#   B=/data/dust/group/it/crystalsfirst/aytac/blender
#   export UV_CACHE_DIR=$B/uv_cache UV_PYTHON_INSTALL_DIR=$B/python
#   pixi exec uv venv --python 3.11 $B/venv
#   pixi exec uv pip install --python $B/venv/bin/python bpy numpy pillow      # bpy 5.0.1
# Outputs: $OUT, assets/readme/so100_apple_grasp.json, logs/hero/so100_apple_scene.npz

set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
SAMPLES=${SAMPLES:-384}
WIDTH=${WIDTH:-1600}
HEIGHT=${HEIGHT:-900}
OUT=${OUT:-assets/readme/so100_apple.jpg}
SWEEP=${SWEEP:-0}
SIM_PY=${SIM_PY:-$REPO/third_party/mujoco_playground/.venv/bin/python}
BLENDER_PY=${BLENDER_PY:-/data/dust/group/it/crystalsfirst/aytac/blender/venv/bin/python}
THREADS=${SLURM_CPUS_PER_TASK:-8}

cd "$REPO"
echo "[hero_image] host $(hostname), job ${SLURM_JOB_ID:-local}, threads $THREADS"
for py in "$SIM_PY" "$BLENDER_PY"; do
    [[ -x "$py" ]] || { echo "[hero_image] missing interpreter: $py (see the header of this script)"; exit 2; }
done

"$SIM_PY" -m pytest -q -p no:cacheprovider tools/tests/test_hero_arm_apple.py
"$SIM_PY" tools/hero_arm_apple.py
if [[ "$SWEEP" == "1" ]]; then
    "$SIM_PY" tools/hero_arm_apple.py --sweep
fi
"$BLENDER_PY" -W ignore tools/hero_render_blender.py --samples "$SAMPLES" --width "$WIDTH" --height "$HEIGHT" \
    --threads "$THREADS" --out "$OUT" | grep -v "^Fra:"
echo "[hero_image] done: $OUT"
