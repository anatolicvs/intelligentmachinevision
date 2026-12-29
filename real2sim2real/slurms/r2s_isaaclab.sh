#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# GPU: ray tracing cores for OVRTX
#SBATCH --job-name=r2s_isaaclab
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Isaac Lab without Isaac Sim: how fast are its two renderers, and do its demos run? From the repository root:
#
#   sbatch --export=ALL,BOX=isaaclab.sif,LAB=ISAACLAB_FOLDER,HOME_DIR=FOLDER,OUT=FOLDER,SCENE_XML=FILE real2sim2real/slurms/r2s_isaaclab.sh
#
# Install once (OVRTX needs glibc 2.35, so all of it lives in a container):
#   apptainer build --fakeroot isaaclab.sif real2sim2real/envs/isaaclab.def
#   git clone -b v3.1.0 https://github.com/isaac-sim/IsaacLab.git, then in the container: uv sync --extra fovi --extra ovrtx --extra rsl-rl
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
: "${BOX:?}" "${LAB:?}" "${HOME_DIR:?}" "${OUT:?}"
mkdir -p "$OUT" "$HOME_DIR"
ENVS=$(dirname "$(realpath "$HOME_DIR")")                                    # the caches of the installation lie beside HOME_DIR
ROOT=$PWD; N=$(nvidia-smi -L | wc -l); nvidia-smi -L
# The host's Vulkan file names a path that the container does not have. This one lets the loader search.
echo '{"file_format_version": "1.0.1", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.4.329"}}' > "$OUT/nvidia_icd.json"
box() {  # box GPU COMMAND
  apptainer exec --nv --cleanenv --home "$HOME_DIR" --bind "$ROOT,$LAB,$OUT,$ENVS${BINDS:+,$BINDS}" \
    --env "CUDA_VISIBLE_DEVICES=$1,UV_CACHE_DIR=$ENVS/uv_cache_box,UV_PYTHON_INSTALL_DIR=$ENVS/uv_python_box,PYTHONNOUSERSITE=1,VK_DRIVER_FILES=$OUT/nvidia_icd.json,VK_ICD_FILENAMES=$OUT/nvidia_icd.json,BENCHMARK_MODE=render,OMNI_KIT_ACCEPT_EULA=YES,WARP_CACHE_PATH=$HOME_DIR/warp_$1,XDG_CACHE_HOME=$ENVS/isaaclab_cache_box,UV_PROJECT_ENVIRONMENT=${3:-$LAB/.venv}" \
    "$BOX" bash -c "$2"
}
bench() {  # bench GPU WORLDS SIDE: Isaac Lab's own benchmark, a Franka arm in front of a cabinet
  box "$1" "cd $LAB && uv run --no-sync python scripts/benchmarks/benchmark_renderer.py --keep_warp_cache --num_envs $2 --resolution $3 --num_frames 60 --json \
    ovrtx_constant_diffuse_newpipe ovrtx_diffuse_mdl_newpipe ovrtx_full_mdl_newpipe newton_lbvh_lbvh" > "$OUT/render_$2_$3.json" 2> "$OUT/render_$2_$3.log"
  echo "bench $2 worlds $3 px: exit $?"
}
# The benchmark always draws with OVRTX on the first GPU and has one folder for its raw logs. So: one size after the other,
# with a folder of its own. The demos use the second GPU.
mkdir -p "$OUT/raw" "$LAB/benchmarks"
( BINDS="$OUT/raw:$LAB/benchmarks"; bench 0 256 128; bench 0 1024 128; bench 0 4096 128; bench 0 1024 256 ) &
(( N < 2 )) && wait
( box $((N > 1)) "cd $ROOT/third_party/isaaclab_demos && uv run --locked isaaclab-demos run --extra ovrtx --extra video coffee --smoke --water --headless" "$ENVS/isaaclab_launcher_box" \
    > "$OUT/coffee.log" 2>&1; echo "coffee demo: exit $?"
  box $((N > 1)) "cd $LAB && uv run --no-sync isaaclab example foveated-camera --max_steps 60" > "$OUT/fovea.log" 2>&1; echo "foveated camera example: exit $?" ) &
wait
# The table of the notebook in Newton, the physics library under Isaac Lab. SCENE_XML: the MuJoCo file of the export step.
if [[ -n ${SCENE_XML:-} ]]; then
  BINDS=$(dirname "$SCENE_XML") box 0 "cd $ROOT && PYTHONPATH=$ROOT $LAB/.venv/bin/python -m real2sim2real.experiments.newton_scene $SCENE_XML $OUT/newton.json" > "$OUT/newton.log" 2>&1
  echo "table in Newton: exit $?"
fi
tail -n 4 "$OUT"/*.log
echo "[isaaclab] done"
