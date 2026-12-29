#!/usr/bin/env bash
# Records the code version of a Slurm job at its start.
#
# Writes $IMV_MLFLOW/jobs/<job id>/ (default $IMV_DATA/mlflow/jobs/):
#   stamp.json        commit, branch, script, submit line, start time, number of changed files
#   changes.patch.gz  the changes in .py, .sh and .toml files that were not committed at the start
#   new_files.txt     the .py, .sh and .toml files that git did not know at the start
# `track.py sync` copies the folder into the MLflow run and sets the commit as the source version.
# It only reads the repository. The first call of a job wins; IMV_STAMP=0 turns it off. Interactive jobs get no stamp.
set -uo pipefail
repo=$1
job=${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}}
job=${job:-${SLURM_JOB_ID:?}}
record=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null)
# An interactive allocation lives for hours while the code changes: no stamp.
[[ $record == *BatchFlag=0* ]] && exit 0
out=${IMV_MLFLOW:-${IMV_DATA:-$HOME/imv_data}/mlflow}/jobs/$SLURM_JOB_ID
mkdir -p "$(dirname "$out")" && mkdir "$out" 2>/dev/null || exit 0
export GIT_OPTIONAL_LOCKS=0
g() { git -C "$repo" "$@"; }
files=('*.py' '*.sh' '*.toml')
g diff HEAD --ignore-submodules=all -- "${files[@]}" | gzip -n > "$out/changes.patch.gz"
g ls-files --others --exclude-standard -- "${files[@]}" > "$out/new_files.txt"
changed=$(( $(g diff HEAD --ignore-submodules=all --name-only -- "${files[@]}" | wc -l) + $(wc -l < "$out/new_files.txt") ))
# Slurm runs a copy of the batch script, so its own name comes from the job record.
script=$(sed -n 's/^ *Command=//p' <<< "$record" | head -n 1)
script=${script#"$repo"/}
submit=$(sed -n 's/^ *SubmitLine=//p' <<< "$record" | head -n 1)
json() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g' | tr -d '\n'; }
printf '{"job": "%s", "name": "%s", "commit": "%s", "branch": "%s", "script": "%s", "submit": "%s", "changed_files": %d, "start": "%s"}\n' \
  "$job" "$(json "${SLURM_JOB_NAME:-}")" "$(g rev-parse HEAD)" "$(json "$(g rev-parse --abbrev-ref HEAD)")" \
  "$(json "${script:-unknown}")" "$(json "$submit")" "$changed" "$(date -Is)" > "$out/stamp.json.part" && mv "$out/stamp.json.part" "$out/stamp.json"
