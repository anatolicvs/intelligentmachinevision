#!/bin/bash
#SBATCH --time=0-01:30:00
#SBATCH --nodes=1
# GPU: the ray tracer needs RT cores
#SBATCH --job-name=r2s_rays
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Trace rays (3DGRT) or rasterize 3D Gaussians (3DGUT)? NVIDIA 3DGRUT trains both on the same photos; Nsight Systems
# looks at the frames of the hidden views. Every eighth photo is hidden.
#
#   sbatch --export=ALL,PHOTOS=SCENE/recon/recon.3dgrut/colmap,OUT=FOLDER real2sim2real/slurms/r2s_rays.sh
#
# PHOTOS holds images/ and sparse/0/. Install once: real2sim2real/envs/artifixer.sh and artifixer_notebook.sh
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"; REPO=$PWD
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
: "${PHOTOS:?set PHOTOS to a COLMAP folder}" "${OUT:?set OUT to the output folder}"
ROOT=$IMV_DATA/real2sim2real; PY=$ROOT/envs/artifixer/bin/python; STEPS=${STEPS:-10000}; MODES=${MODES:-"3dgut 3dgrt"}
NSIGHT=${NSIGHT:-$(ls -d /opt/nvidia/nsight-systems/*/ | sort -V | tail -1)}
export PYTHONPATH=$REPO:$ROOT/envs/playground_py312:$ROOT/envs/artifixer_notebook TORCH_EXTENSIONS_DIR=$ROOT/torch_extensions_notebook
export TORCH_HOME=$ROOT/torch_home TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 ARTIFIXER_BINDS=/opt/nvidia:/opt/nvidia
mkdir -p "$OUT"
cat > "$OUT/go.py" <<'P'
"""Start a program of 3DGRUT with the shader compiler that belongs to it: go.py [nsys ...] -- PROGRAM ARGUMENTS"""
import os, runpy, subprocess, sys
from pathlib import Path
if "3dgrt" in __file__:  # the ray tracer needs the older compiler of slangtorch, 3DGUT the one of the container
    import slangtorch
    os.environ["PATH"] = f"{Path(slangtorch.__file__).parent / 'bin'}:{os.environ['PATH']}"
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
k = sys.argv.index("--")
if k > 1:
    sys.exit(subprocess.run([*sys.argv[1:k], sys.executable, __file__, *sys.argv[k:]]).returncode)
sys.argv = sys.argv[k + 1:]
sys.path.insert(0, os.getcwd())
runpy.run_path(sys.argv[0], run_name="__main__")
P
nvidia-smi --query-gpu=name --format=csv,noheader
N=$(nvidia-smi -L | wc -l); k=0; PIDS=()
one() {
  local build=$ROOT/torch_extensions_notebook go=$OUT/go_$1.py
  [[ $1 == 3dgut ]] && build=$IMV_DATA/artifixer/torch_extensions && export PYTHONPATH=$REPO
  cp "$OUT/go.py" "$go"
  export TORCH_EXTENSIONS_DIR=$OUT/build_$1; [[ -d $TORCH_EXTENSIONS_DIR ]] || cp -r "$build" "$TORCH_EXTENSIONS_DIR"
  cd "$REPO/third_party/3DGRUT-ArtiFixer" || return 1
  local t=$SECONDS
  "$PY" "$go" -- train.py --config-name "apps/colmap_$1_mcmc.yaml" path="$PHOTOS" out_dir="$OUT/$1" experiment_name=run \
    n_iterations="$STEPS" +novel_path=null +selected_indices_file=null +train_test_split_file=null +image_path_override=null +num_selected_indices=1000000 ${EXTRA:-} || return 1
  echo "train seconds $((SECONDS - t))"
  local c; c=$(find "$OUT/$1" -name ckpt_last.pt | head -1)
  "$PY" "$go" "$NSIGHT/bin/nsys" profile --trace=cuda,nvtx --export=sqlite --force-overwrite=true -o "$OUT/$1/frames" \
    -- render.py --checkpoint "$c" --path "$PHOTOS" --out-dir "$OUT/$1/hidden" || return 1
  cd "$REPO" && python3 -m real2sim2real.tools.nsight "$OUT/$1/frames.sqlite" > "$OUT/$1/nsight.json"
}
for m in $MODES; do
  CUDA_VISIBLE_DEVICES=$((k % N)) one "$m" > "$OUT/$m.log" 2>&1 & PIDS+=($!); k=$((k + 1))
done
for p in "${PIDS[@]}"; do wait "$p" || echo "one of the two failed"; done
for m in $MODES; do echo "== $m"; grep -h "train seconds\|mean_psnr\|ms/frame" "$OUT/$m.log" | tail -4; cat "$OUT/$m/nsight.json"; done
