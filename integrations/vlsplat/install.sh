#!/usr/bin/env bash
# Install everything the VLSplat lesson needs, on a login node (it needs the network). Run from the repository root:
#
#   bash integrations/vlsplat/install.sh            # all steps
#   bash integrations/vlsplat/install.sh data       # one step: src tools venv masks weights data
#
# No conda and no pip into the system: pixi gives the CUDA 12.1 compiler and gcc 12, uv gives the two Python
# environments from the frozen uv.lock files. toolenv.pixi.lock has lock format 7: it needs pixi 0.83 or newer.
# Everything goes under $VLSPLAT (default $IMV_DATA/vlsplat).
# The submodule third_party/VLSplat stays clean: the script works on a copy of its pinned commit.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel)
cd "$REPO"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
V=${VLSPLAT:-$IMV_DATA/vlsplat}
LESSON=$REPO/integrations/vlsplat
export UV_CACHE_DIR=$V/uv_cache UV_PYTHON_INSTALL_DIR=$V/uv_python UV_LINK_MODE=copy
export HF_HOME=$V/hf_home PYTHONNOUSERSITE=1
mkdir -p "$V"

# Pinned external inputs. Each weight file is checked against its sha256.
SAM2_COMMIT=2b90b9f5ceec907a1c18123530e92e794ad901a4                 # github.com/facebookresearch/sam2
SAM2_HF_REV=665f8e2ad61cf5f53d65644ff27c8ee525124610                  # huggingface.co/facebook/sam2.1-hiera-large
SAM2_SHA256=2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318
GDINO_REV=a2bb814dd30d776dcf7e30523b00659f4f141c71                    # huggingface.co/IDEA-Research/grounding-dino-tiny
GDINO_SHA256=1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3   # model.safetensors
CLIP_REV=18d0535469bb561bf468d76c1d73aa35156c922b                     # huggingface.co/timm/vit_large_patch14_clip_224.openai
SCENE=${SCENE:-ai_048_010}
CAMERAS=${CAMERAS:-cam_00 cam_01}

step_src() {   # a copy of the pinned upstream commit, with the vendored CUDA sources
  if [[ ! -f $V/src/train_vlsplat.py ]]; then
    mkdir -p "$V/src"
    git -C third_party/VLSplat archive --format=tar HEAD | tar -x -C "$V/src"
  fi
  git -C third_party/VLSplat rev-parse HEAD > "$V/src/UPSTREAM_COMMIT"
}

step_tools() {   # nvcc 12.1 and gcc 12 from conda-forge
  mkdir -p "$V/toolenv"
  cp "$LESSON/toolenv.pixi.toml" "$V/toolenv/pixi.toml"
  cp "$LESSON/toolenv.pixi.lock" "$V/toolenv/pixi.lock"
  (cd "$V/toolenv" && pixi install --frozen)
}

step_venv() {   # training environment, then the two CUDA extensions from the pinned sources
  UV_PROJECT_ENVIRONMENT=$V/venv pixi exec uv sync --frozen --project "$LESSON/env_vlsplat"
  (cd "$V/toolenv" && pixi run bash -c '
    export CUDA_HOME=$CONDA_PREFIX CC=$CC CXX=$CXX MAX_JOBS=8 TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
    uv pip install --python "$0/venv/bin/python" --no-build-isolation \
      "$0/src/submodules/diff-gaussian-rasterization" "$0/src/submodules/simple-knn"' "$V")
  "$V/venv/bin/python" -c "import diff_gaussian_rasterization, simple_knn._C, open_clip, torch; print('venv ok', torch.__version__)"
}

step_masks() {   # mask environment and the SAM2 source at the pinned commit
  UV_PROJECT_ENVIRONMENT=$V/venv_masks pixi exec uv sync --frozen --project "$LESSON/env_masks"
  if [[ ! -d $V/sam2_src/.git ]]; then
    git clone -q https://github.com/facebookresearch/sam2 "$V/sam2_src"
  fi
  git -C "$V/sam2_src" checkout -q "$SAM2_COMMIT"
}

step_weights() {
  mkdir -p "$V/weights"
  local ckpt=$V/weights/sam2.1_hiera_large.pt
  if [[ ! -f $ckpt ]]; then
    curl -fL --retry 3 -o "$ckpt" \
      "https://huggingface.co/facebook/sam2.1-hiera-large/resolve/$SAM2_HF_REV/sam2.1_hiera_large.pt"
  fi
  echo "$SAM2_SHA256  $ckpt" | sha256sum -c -
  # Grounding DINO at the pinned revision; the job loads it offline from this folder.
  "$V/venv_masks/bin/python" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('IDEA-Research/grounding-dino-tiny', revision='$GDINO_REV',
      allow_patterns=['*.json', '*.txt', 'model.safetensors'], local_dir='$V/weights/grounding-dino-tiny'))"
  echo "$GDINO_SHA256  $V/weights/grounding-dino-tiny/model.safetensors" | sha256sum -c -
  # CLIP ViT-L-14 'openai': upstream calls open_clip without a revision, so fetch 'main' once and check that
  # 'main' is the pinned revision. Then record the sha256 of the file that open_clip reads.
  "$V/venv/bin/python" - "$CLIP_REV" <<'EOF'
import hashlib, sys
from huggingface_hub import HfApi
import open_clip
sha = HfApi().model_info("timm/vit_large_patch14_clip_224.openai").sha
assert sha == sys.argv[1], f"CLIP revision changed: {sha}"
open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
from huggingface_hub import hf_hub_download
for name in ("open_clip_model.safetensors", "open_clip_pytorch_model.bin"):
    try:
        p = hf_hub_download("timm/vit_large_patch14_clip_224.openai", name, local_files_only=True)
    except Exception:
        continue
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print("clip file", name, h)
EOF
}

step_data() {   # the open Hypersim scene, converted to the folder layout of upstream
  OMP_NUM_THREADS=1 PYTHONPATH=$REPO "$V/venv/bin/python" -m integrations.vlsplat.hypersim \
    --scene "$SCENE" --cameras $CAMERAS --out "$V/data/hypersim/$SCENE"
}

steps=${*:-src tools venv masks weights data}
for s in $steps; do
  echo "== install step: $s"
  "step_$s"
done
