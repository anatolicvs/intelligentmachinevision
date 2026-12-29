#!/usr/bin/env bash
# Install the pinned environment of the SageVLA-A2 lesson (ours).
#
#   1. $SVLA/src     `git archive` of the upstream commit in pins.py (CC BY-NC-SA 4.0), plus our robot schema
#                    schema/so101_mujoco.yaml in src/lerobot/dataset_schemas/configs/.
#   2. $SVLA/venv    uv environment, Python 3.11: env/requirements.lock.txt (or env/requirements.in on the first
#                    run, which then writes the lock file), deepspeed 0.19.5, the upstream package (editable).
#   3. The Transformers patch of upstream step 7 (tutorials/installation.md): the SageVLA-A2 copy of
#                    modeling_qwen3_5.py into the installed transformers package. The pi0 and pi05 copies are
#                    not needed for this lesson.
#   4. $SVLA/ffmpeg  FFmpeg 7.1 shared libraries from conda-forge (pixi, env/ffmpeg.pixi.lock). torchcodec decodes
#                    the mp4 history clips with them; the nodes have no system FFmpeg. Lesson commands that read
#                    the data set set LD_LIBRARY_PATH=$SVLA/ffmpeg/.pixi/envs/default/lib (slurms/sagevla_a2.sh).
#
# SVLA = ${SAGEVLA_A2_ROOT:-$IMV_DATA/sagevla_a2}. Run from the repository root on a node with internet:
#   bash vla/sagevla_a2/install_env.sh
# No flash-attn: the lesson runs every attention through PyTorch SDPA (pins.TRAIN["attn_implementation"]).
# No causal-conv1d: the patched Qwen3.5 file falls back to a torch convolution.
set -uo pipefail

REPO=$(git rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
SVLA=${SAGEVLA_A2_ROOT:-$IMV_DATA/sagevla_a2}
HERE=vla/sagevla_a2
mkdir -p "$SVLA/logs" || exit 1

PIN=$(sed -n 's/^UPSTREAM_COMMIT = "\([0-9a-f]*\)"/\1/p' $HERE/pins.py)
UPDIR=third_party/SageVLA-A-series
if ! git -C "$UPDIR" rev-parse --git-dir > /dev/null 2>&1; then
    git clone -q https://github.com/Sage-PhysicalAI/SageVLA-A-series.git "$UPDIR" || exit 1
fi
git -C "$UPDIR" cat-file -e "$PIN^{commit}" 2> /dev/null || git -C "$UPDIR" fetch -q origin || exit 1

echo "[install] 1/4 upstream $PIN -> $SVLA/src"
SRC=$SVLA/src
if [[ "$(cat "$SRC/.commit" 2> /dev/null)" != "$PIN" ]]; then
    rm -rf "$SRC.part" && mkdir -p "$SRC.part" || exit 1
    git -C "$UPDIR" archive "$PIN" | tar -x -C "$SRC.part" || exit 1
    rm -rf "$SRC" && mv "$SRC.part" "$SRC" && echo "$PIN" > "$SRC/.commit" || exit 1
fi
cp $HERE/schema/so101_mujoco.yaml "$SRC/src/lerobot/dataset_schemas/configs/so101_mujoco.yaml" || exit 1
# Upstream scripts read data sets through ./data (tutorials/installation.md, step 10).
mkdir -p "$SVLA/lerobot" && ln -sfn "$SVLA/lerobot" "$SRC/data" || exit 1

echo "[install] 2/4 environment -> $SVLA/venv"
export UV_CACHE_DIR=$SVLA/uv_cache UV_PYTHON_INSTALL_DIR=$SVLA/uv_python
UV=(env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv)
PY=$SVLA/venv/bin/python
TORCH_INDEX=(--extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match)
LOCK=$HERE/env/requirements.lock.txt
LOG=$SVLA/logs/install_venv.log
[[ -x $PY ]] || "${UV[@]}" venv --python 3.11 --managed-python "$SVLA/venv" > "$LOG" 2>&1 || { tail "$LOG" >&2; exit 1; }
if [[ -f $LOCK ]]; then
    "${UV[@]}" pip sync --python "$PY" "${TORCH_INDEX[@]}" "$LOCK" >> "$LOG" 2>&1 || { tail -20 "$LOG" >&2; exit 1; }
else
    "${UV[@]}" pip install --python "$PY" "${TORCH_INDEX[@]}" -r $HERE/env/requirements.in >> "$LOG" 2>&1 \
        || { tail -20 "$LOG" >&2; exit 1; }
    # deepspeed is a source package whose setup.py imports torch: build it against the installed torch.
    "${UV[@]}" pip install --python "$PY" "${TORCH_INDEX[@]}" --no-build-isolation-package deepspeed \
        "deepspeed==0.19.5" >> "$LOG" 2>&1 || { tail -20 "$LOG" >&2; exit 1; }
    "${UV[@]}" pip install --python "$PY" "${TORCH_INDEX[@]}" -e "$SRC" >> "$LOG" 2>&1 || { tail -20 "$LOG" >&2; exit 1; }
    "${UV[@]}" pip freeze --python "$PY" --exclude-editable > "$LOCK" || exit 1
fi
# The upstream package itself, without touching the locked versions.
"${UV[@]}" pip install --python "$PY" --no-deps -e "$SRC" >> "$LOG" 2>&1 || { tail -20 "$LOG" >&2; exit 1; }

echo "[install] 3/4 transformers patch (upstream step 7)"
TF=$("$PY" -c "import pathlib, transformers; print(pathlib.Path(transformers.__file__).parent)") || exit 1
cp "$SRC/src/lerobot/policies/sagevla_a2/transformers_replace/models/qwen3_5/modeling_qwen3_5.py" \
    "$TF/models/qwen3_5/modeling_qwen3_5.py" || exit 1
"$PY" - "$SRC" "$TF" << 'EOF' || exit 1
import hashlib, pathlib, sys
src, tf = map(pathlib.Path, sys.argv[1:])
a = src / "src/lerobot/policies/sagevla_a2/transformers_replace/models/qwen3_5/modeling_qwen3_5.py"
b = src / "src/lerobot/policies/internvla_a1_5/transformers_replace/models/qwen3_5/modeling_qwen3_5.py"
c = tf / "models/qwen3_5/modeling_qwen3_5.py"
h = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (a, b, c)]
assert h[0] == h[2], h
# installation.md step 7 calls the two copies identical. At the pinned commit they differ by one blank line.
same_code = [l for l in a.read_text().splitlines() if l.strip()] == [l for l in b.read_text().splitlines() if l.strip()]
print(f"[install] modeling_qwen3_5.py patched, sha256 {h[0][:16]}; InternVLA-A1.5 copy equal without blank lines: {same_code}")
EOF
echo "[install] 4/4 FFmpeg 7.1 shared libraries -> $SVLA/ffmpeg"
mkdir -p "$SVLA/ffmpeg"
printf '%s\n' '[workspace]' 'name = "sagevla-a2-ffmpeg"' 'channels = ["conda-forge"]' 'platforms = ["linux-64"]' '' \
    '[dependencies]' 'ffmpeg = "7.1.*"' > "$SVLA/ffmpeg/pixi.toml"
[[ -f $HERE/env/ffmpeg.pixi.lock ]] && cp "$HERE/env/ffmpeg.pixi.lock" "$SVLA/ffmpeg/pixi.lock"
(cd "$SVLA/ffmpeg" && pixi install > "$SVLA/logs/install_ffmpeg.log" 2>&1) || { tail "$SVLA/logs/install_ffmpeg.log" >&2; exit 1; }
[[ -f $HERE/env/ffmpeg.pixi.lock ]] || cp "$SVLA/ffmpeg/pixi.lock" "$HERE/env/ffmpeg.pixi.lock"
LD_LIBRARY_PATH=$SVLA/ffmpeg/.pixi/envs/default/lib "$PY" -c \
    "import torch, torchcodec.decoders; print('[install] torchcodec', torchcodec.__version__, 'loads with FFmpeg 7.1')" || exit 1
echo "[install] done: $PY ($("$PY" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)'))"
