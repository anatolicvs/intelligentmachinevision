#!/usr/bin/env bash
# Install the two pinned Python environments of the Nemotron-VLA lesson (ours).
#
#   1. $NVLA/venv                    lesson environment: torch 2.10 (CUDA 12.8), transformers 5.27, MetaWorld 3.1.2.
#                                    Source: vla/nemotron_vla/env/uv.lock.
#   2. $NVLA/playground_src/.venv    MuJoCo Playground at the commit that this repository records, with its own
#                                    uv.lock (extras rl and so101).
#   3. $NVLA/mujoco_menagerie        the SO-101 model files at the commit that this repository records. Without
#                                    this folder the Playground downloads the menagerie at HEAD (not pinned).
#
# NVLA = ${NEMOTRON_VLA_ROOT:-$IMV_DATA/nemotron_vla}. Run from the repository root on a node with internet:
#   bash vla/nemotron_vla/install_env.sh
# Run it again at any time: it changes only what differs from the pins.
set -uo pipefail

REPO=$(git rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
NVLA=${NEMOTRON_VLA_ROOT:-$IMV_DATA/nemotron_vla}
mkdir -p "$NVLA/logs" || exit 1

PG_PIN=$(sed -n 's/^PLAYGROUND_COMMIT = "\([0-9a-f]*\)"/\1/p' vla/nemotron_vla/pins.py)
PG_REC=$(git ls-tree HEAD third_party/mujoco_playground | awk '{print $3}')
MG_REC=$(git ls-tree HEAD third_party/mujoco_menagerie | awk '{print $3}')
UP_PIN=$(sed -n 's/^UPSTREAM_COMMIT = "\([0-9a-f]*\)"/\1/p' vla/nemotron_vla/pins.py)
UP_REC=$(git ls-tree HEAD third_party/nemotron-vla | awk '{print $3}')
[[ -n $PG_PIN && $PG_PIN == "$PG_REC" ]] || {
    echo "[install] pins.py PLAYGROUND_COMMIT=$PG_PIN but the repository records $PG_REC" >&2; exit 2; }
[[ -n $UP_PIN && $UP_PIN == "$UP_REC" ]] || {
    echo "[install] pins.py UPSTREAM_COMMIT=$UP_PIN but the repository records $UP_REC" >&2; exit 2; }
[[ -n $MG_REC ]] || { echo "[install] third_party/mujoco_menagerie is not a submodule here" >&2; exit 2; }
# Each step reads the pinned commit from the object store of the submodule (git archive, git show). It never
# moves the HEAD of a checked-out submodule. A missing submodule is cloned; a missing commit is fetched.
for sub in third_party/nemotron-vla third_party/mujoco_playground third_party/mujoco_menagerie; do
    git -C "$sub" rev-parse --git-dir > /dev/null 2>&1 || git submodule update --init "$sub" || exit 1
done
for pair in "third_party/nemotron-vla $UP_REC" "third_party/mujoco_playground $PG_REC" \
            "third_party/mujoco_menagerie $MG_REC"; do
    set -- $pair
    git -C "$1" cat-file -e "$2^{commit}" 2> /dev/null || git -C "$1" fetch -q origin "$2" || exit 1
done

# uv runs through pixi. Python interpreters and the package cache go to the data folder.
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
export UV_PYTHON_INSTALL_DIR=$NVLA/uv_python
UV=(env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv)

echo "[install] 1/3 lesson environment -> $NVLA/venv"
UV_PROJECT_ENVIRONMENT=$NVLA/venv "${UV[@]}" sync --frozen --managed-python --python 3.12 \
    --project vla/nemotron_vla/env > "$NVLA/logs/install_venv.log" 2>&1 \
    || { tail -20 "$NVLA/logs/install_venv.log" >&2; exit 1; }

echo "[install] 2/3 MuJoCo Playground $PG_PIN -> $NVLA/playground_src"
PG=$NVLA/playground_src
if [[ "$(cat "$PG/.commit" 2>/dev/null)" != "$PG_PIN" ]]; then
    rm -rf "$PG.part" && mkdir -p "$PG.part" || exit 1
    git -C third_party/mujoco_playground archive "$PG_PIN" | tar -x -C "$PG.part" || exit 1
    [[ -d $PG/.venv ]] && mv "$PG/.venv" "$PG.part/.venv"
    rm -rf "$PG" && mv "$PG.part" "$PG" && echo "$PG_PIN" > "$PG/.commit" || exit 1
fi
rm -rf "$PG/.local"     # a menagerie that an earlier run downloaded at HEAD
(cd "$PG" && "${UV[@]}" sync --frozen --managed-python --python 3.12 --extra rl --extra so101) \
    > "$NVLA/logs/install_playground.log" 2>&1 \
    || { tail -20 "$NVLA/logs/install_playground.log" >&2; exit 1; }

echo "[install] 3/3 MuJoCo Menagerie $MG_REC (robotstudio_so101) -> $NVLA/mujoco_menagerie"
MG=$NVLA/mujoco_menagerie     # the Playground looks here: <playground_src>/../mujoco_menagerie (_src/paths.py)
if [[ "$(cat "$MG/.commit" 2>/dev/null)" != "$MG_REC" ]]; then
    rm -rf "$MG" && mkdir -p "$MG" || exit 1
    git -C third_party/mujoco_menagerie archive "$MG_REC" robotstudio_so101 | tar -x -C "$MG" || exit 1
    echo "$MG_REC" > "$MG/.commit"
fi

# A record of what is installed: the commits, the lock files and the installed packages.
{
    echo "{"
    echo " \"upstream_commit\": \"$UP_REC\","
    echo " \"playground_commit\": \"$PG_PIN\","
    echo " \"menagerie_commit\": \"$MG_REC\","
    echo " \"lesson_uv_lock_sha256\": \"$(sha256sum vla/nemotron_vla/env/uv.lock | cut -d' ' -f1)\","
    echo " \"playground_uv_lock_sha256\": \"$(sha256sum "$PG/uv.lock" | cut -d' ' -f1)\","
    echo " \"lesson_python\": \"$("$NVLA/venv/bin/python" -c 'import sys; print(sys.version.split()[0])')\","
    echo " \"playground_python\": \"$("$PG/.venv/bin/python" -c 'import sys; print(sys.version.split()[0])')\""
    echo "}"
} > "$NVLA/ENV_MANIFEST.json"
"${UV[@]}" pip freeze --python "$NVLA/venv/bin/python" > "$NVLA/logs/freeze_venv.txt" 2>/dev/null
"${UV[@]}" pip freeze --python "$PG/.venv/bin/python" > "$NVLA/logs/freeze_playground.txt" 2>/dev/null
echo "[install] done: $NVLA/ENV_MANIFEST.json"
