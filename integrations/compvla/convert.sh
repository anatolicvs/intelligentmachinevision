#!/bin/bash
# Convert the raw CompVLA demonstrations into LeRobot v3.0 data sets with the official code. CPU only.
# Run from the repository root, after integrations/compvla/install_env.sh:
#
#   bash integrations/compvla/convert.sh                          # 4 tasks, both splits
#   TASKS="Dispense" SPLITS="heldout" bash integrations/compvla/convert.sh
#   tools/submit.sh slurms/compvla_convert.sh                     # the same as a Slurm job
#
# Splits:
#   train    the first 100 episodes of a task in sorted folder order. This is the official training set
#            (third_party/CompVLA/README.md:71, datasets_convert/raw_to_lerobot.yaml).
#   heldout  the other episodes of the release: 7 (Erase), 15 (Pivot), 9 (PnP), 11 (Dispense).
#            Ours: the official code does not use them. We use them to test a trained model.
#
# Variables:
#   COMPVLA_HOME  default $IMV_DATA/compvla. Input: $COMPVLA_HOME/raw_data/<Task>/<episode>/ (unzipped release).
#   TASKS         default "Erase Pivot PnP Dispense"
#   SPLITS        default "train heldout"
#   TRAIN_EPISODES  default 100
#   PARALLEL      1 (default): convert the tasks of a split at the same time. 0: one after the other.
#   FORCE         1: remove an unfinished output folder and convert again. Default 0: stop at such a folder.
#
# Output: $COMPVLA_HOME/datasets/lerobot/<Task> (train) and $COMPVLA_HOME/datasets/lerobot_heldout/<Task>.
# A finished data set holds the file .converted. Logs: $COMPVLA_HOME/datasets/logs/.
#
# The official scripts read their settings and write their output below the working directory
# (datasets_convert/raw_to_lerobot.py:36-52). This script gives them a working directory of links in
# $COMPVLA_HOME/convert_ws/, with its own raw_to_lerobot.yaml. So it writes nothing into the submodule.
# The official v2.1 to v3.0 step keeps a copy "<Task>_old". We remove that copy after a good conversion.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
# shellcheck source=tools/env.sh
source "$REPO/tools/env.sh"
COMPVLA_HOME=${COMPVLA_HOME:-$IMV_DATA/compvla}
SRC=$REPO/third_party/CompVLA
PY=$COMPVLA_HOME/venv/bin/python
TASKS=${TASKS:-Erase Pivot PnP Dispense}
SPLITS=${SPLITS:-train heldout}
TRAIN_EPISODES=${TRAIN_EPISODES:-100}
PARALLEL=${PARALLEL:-1}
FORCE=${FORCE:-0}
RAW=$COMPVLA_HOME/raw_data
LOGS=$COMPVLA_HOME/datasets/logs
export HF_HOME=$COMPVLA_HOME/hf_home
export HF_LEROBOT_HOME=$COMPVLA_HOME/hf_home/lerobot
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

[[ -x $PY ]] || { echo "[compvla_convert] no venv: run bash integrations/compvla/install_env.sh" >&2; exit 1; }
mkdir -p "$LOGS"

convert_one() {   # convert_one SPLIT TASK
  local split=$1 task=$2 raw out count ws
  local all=("$RAW/$task"/*/)
  if [[ $split == train ]]; then
    raw=$RAW
    out=$COMPVLA_HOME/datasets/lerobot
    count=$TRAIN_EPISODES
  else
    raw=$COMPVLA_HOME/raw_heldout
    out=$COMPVLA_HOME/datasets/lerobot_heldout
    count=$(( ${#all[@]} - TRAIN_EPISODES ))
    rm -rf "${raw:?}/$task"
    mkdir -p "$raw/$task"
    local episode
    for episode in "${all[@]:$TRAIN_EPISODES}"; do ln -s "${episode%/}" "$raw/$task/"; done
  fi
  if (( count < 1 || ${#all[@]} < TRAIN_EPISODES )); then
    echo "[compvla_convert] $split/$task: ${#all[@]} raw episodes in $RAW/$task, not enough"; return 1
  fi
  if [[ -f $out/$task/.converted ]]; then
    echo "[compvla_convert] $split/$task: done before ($(cat "$out/$task/.converted"))"; return 0
  fi
  if [[ -e $out/$task || -e $out/${task}_old ]]; then
    if [[ $FORCE != 1 ]]; then
      echo "[compvla_convert] $split/$task: unfinished output in $out/$task. Set FORCE=1 to convert again."; return 1
    fi
    rm -rf "${out:?}/$task" "${out:?}/${task}_old"
  fi
  # A working directory of links, one for each task: the settings file holds the episode count of that task.
  ws=$COMPVLA_HOME/convert_ws/$split/$task
  rm -rf "$ws"
  mkdir -p "$ws/datasets_convert" "$out"
  ln -s "$SRC/utils" "$ws/utils"
  local name
  for name in raw_to_lerobot.py utils.py v21_to_v30.py features.yaml tasks.json; do
    ln -s "$SRC/datasets_convert/$name" "$ws/datasets_convert/$name"
  done
  printf 'raw_dataset_path: %s\noutput_dataset_path: %s\nnum_episodes: %d\nfps: 10\n' "$raw" "$out" "$count" \
    > "$ws/datasets_convert/raw_to_lerobot.yaml"
  local start
  start=$(date +%s)
  (
    cd "$ws"
    "$PY" -m datasets_convert.raw_to_lerobot --task "$task"
    "$PY" datasets_convert/v21_to_v30.py --repo-id="$task" --root="$out/$task" --push-to-hub=false
  ) > "$LOGS/${split}_$task.log" 2>&1 || { echo "[compvla_convert] $split/$task: failed, see $LOGS/${split}_$task.log"; return 1; }
  rm -rf "${out:?}/${task}_old"
  echo "$count episodes, $(( $(date +%s) - start )) s, official code $(git -C "$SRC" rev-parse --short HEAD)" > "$out/$task/.converted"
  echo "[compvla_convert] $split/$task: $(cat "$out/$task/.converted"), $(du -sh "$out/$task" | cut -f1)"
}

status=0
for split in $SPLITS; do
  pids=()
  for task in $TASKS; do
    if [[ $PARALLEL == 1 ]]; then
      convert_one "$split" "$task" &
      pids+=($!)
    else
      convert_one "$split" "$task" || status=1
    fi
  done
  for pid in "${pids[@]+"${pids[@]}"}"; do wait "$pid" || status=1; done
done
exit $status
