#!/usr/bin/env bash
# Build the ArtiFixer environment of the testbed (plugins recon.3dgrut and refine.artifixer). Run once, with internet:
#
#   bash real2sim2real/envs/artifixer.sh            # container, 1.3B checkpoint, base models
#   WITH_14B=1 bash real2sim2real/envs/artifixer.sh # also the 14B checkpoint and Wan2.1-T2V-14B (about 130 GB more)
#
# The environment is the published ArtiFixer container (CUDA 12, x86), pulled by digest with Singularity
# (docs/setup.md of nv-tlabs/ArtiFixer). There is no Docker on the cluster. The script writes:
#   $IMV_DATA/containers/artifixer_cuda12-ffmpeg-free-20261021-5b1bb939.sif
#   $IMV_DATA/artifixer/checkpoints/artifixer-1.3b.pt     NVIDIA OneWay Noncommercial License: research use only
#   $IMV_DATA/artifixer/hf_home/                          Wan2.1 (Apache-2.0), Qwen3-VL-4B (Apache-2.0).
#                                                         The optional scale phase also needs MoGe-2 (CC-BY-NC-SA-4.0):
#                                                         this script does not download it
#   $R2S_ROOT/envs/artifixer/bin/python                   wrapper: Python of the container, with the binds below
#
# The checkout third_party/ArtiFixer supplies the application; the container supplies the dependencies.
# The wrapper binds third_party/3DGRUT-ArtiFixer onto third_party/ArtiFixer/thirdparty/3DGRUT-ArtiFixer, so the
# nested submodule stays uninitialized (same commit 6e91363, see `git -C third_party/ArtiFixer ls-tree HEAD thirdparty`).
# The image has no FFmpeg: the wrapper passes IMAGEIO_FFMPEG_EXE (default: `ffmpeg` on PATH, else the pixi
# environment `media` of this repository).
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
AF=${ARTIFIXER_ROOT:-$IMV_DATA/artifixer}
IMAGE_DIGEST=sha256:9c5aa877cbc2ff1be3c06d58296768b88d7ee5ac3ee5b244afc729a1f79a5d23
SIF=$IMV_DATA/containers/artifixer_cuda12-ffmpeg-free-20261021-5b1bb939.sif
HF_REV=4d82a1472e8cae0e7b40a96c7fdda6c35cc2f5fc   # nvidia/ArtiFixer
mkdir -p "$IMV_DATA/containers" "$AF/checkpoints" "$AF/hf_home" "$AF/torch_extensions" "$ROOT/envs/artifixer/bin"

if [[ ! -s $SIF ]]; then
  export SINGULARITY_CACHEDIR=${SINGULARITY_CACHEDIR:-$IMV_DATA/containers/cache}
  for try in 1 2 3 4 5 6; do  # the registry sometimes resets a layer stream; the layer cache keeps finished layers
    singularity pull "$SIF" "docker://ghcr.io/nv-tlabs/artifixer@$IMAGE_DIGEST" && break
    echo "[artifixer.sh] pull failed (try $try), retry in 20 s" >&2
    sleep 20
  done
fi
test -s "$SIF"

HF="pixi exec --spec huggingface_hub hf"
if [[ -f $HOME/.config/hf/token.env ]]; then set -a; source "$HOME/.config/hf/token.env"; set +a; fi
export HF_HOME=$AF/hf_home
$HF download nvidia/ArtiFixer artifixer-1.3b.pt config.json README.md --revision "$HF_REV" --local-dir "$AF/checkpoints"
$HF download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --revision 0fad780a534b6463e45facd96134c9f345acfa5b
$HF download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17
# The caption phase embeds the caption with a T5 encoder. Upstream takes it from the 14B base repository
# (prepare_colmap_artifixer_inputs.py:71). The 1.3B repository holds the same five T5 files (same LFS hashes,
# checked 2026-12-18), so the plugins pass --text_encoder_model_id Wan-AI/Wan2.1-T2V-1.3B-Diffusers.
if [[ ${WITH_14B:-0} == 1 ]]; then
  $HF download Wan-AI/Wan2.1-T2V-14B-Diffusers --revision 38ec498cb3208fb688890f8cc7e94ede2cbd7f68
  $HF download nvidia/ArtiFixer artifixer-14b.pt --revision "$HF_REV" --local-dir "$AF/checkpoints"
fi

# Jobs run with HF_HUB_OFFLINE=1 and load the models by name (revision "main"). A download by revision writes no
# refs/main, so point refs/main of each pinned model at its snapshot.
for d in "$AF"/hf_home/hub/models--*; do
  if [[ ! -f $d/refs/main ]]; then mkdir -p "$d/refs"; printf "%s" "$(ls "$d/snapshots" | head -n 1)" > "$d/refs/main"; fi
done

FFMPEG_DEFAULT=$(command -v ffmpeg || true)
FFMPEG_DEFAULT=${FFMPEG_DEFAULT:-$REPO/.pixi/envs/media/bin/ffmpeg}
cat > "$ROOT/envs/artifixer/bin/python" <<EOF
#!/usr/bin/env bash
# Python of the ArtiFixer container. Written by real2sim2real/envs/artifixer.sh; do not edit.
# Extra binds: ARTIFIXER_BINDS="a:b,c:d". GPU: all GPUs of CUDA_VISIBLE_DEVICES.
REPO=$REPO
SIF=$SIF
BINDS="\$REPO,$IMV_DATA,\$REPO/third_party/3DGRUT-ArtiFixer:\$REPO/third_party/ArtiFixer/thirdparty/3DGRUT-ArtiFixer"
[[ -n "\${ARTIFIXER_BINDS:-}" ]] && BINDS="\$BINDS,\$ARTIFIXER_BINDS"
ENVS=(--env "PYTHONNOUSERSITE=1" --env "HF_HOME=\${HF_HOME:-$AF/hf_home}"
      --env "TORCH_EXTENSIONS_DIR=\${TORCH_EXTENSIONS_DIR:-$AF/torch_extensions}"
      --env "IMAGEIO_FFMPEG_EXE=\${IMAGEIO_FFMPEG_EXE:-$FFMPEG_DEFAULT}")
for v in PYTHONPATH CUDA_VISIBLE_DEVICES HF_HUB_OFFLINE TORCH_HOME TENSORBOARD_ROOT IMV_DATA ARTIFIXER_ROOT \\
         PYTORCH_CUDA_ALLOC_CONF OMP_NUM_THREADS R2S_ROOT; do
  [[ -n "\${!v:-}" ]] && ENVS+=(--env "\$v=\${!v}")
done
exec singularity exec --nv --cleanenv --bind "\$BINDS" "\${ENVS[@]}" "\$SIF" python "\$@"
EOF
chmod +x "$ROOT/envs/artifixer/bin/python"
"$ROOT/envs/artifixer/bin/python" -c "import torch, diffusers, threedgrut; print('[artifixer.sh] torch', torch.__version__, 'diffusers', diffusers.__version__)"
