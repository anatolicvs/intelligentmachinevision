#!/usr/bin/env bash
# Build the Kaggle copy of every chapter of the book and upload the copies that changed since their last upload.
#
#   sbatch slurms/kaggle_chapters.sh
#
# Kaggle accepts about one notebook every few minutes, so a full round takes hours. The job can start again after a
# stop: $IMV_DATA/kaggle_staging/chapters/pushed/ holds the SHA-256 of each uploaded notebook.
#SBATCH --job-name=kaggle_chapters
#SBATCH --nodes=1
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
venv="${IM:-$IMV_DATA/interactive_math}/venv/bin"
kaggle=$PWD/.pixi/envs/publish/bin/kaggle
stage=$IMV_DATA/kaggle_staging/chapters
mkdir -p "$stage/new" "$stage/pushed"

# Only chapters that have a copy in interactive_math/kaggle/notebooks/ and are committed without open changes:
# unfinished text must not go public.
mapfile -t chapters < <(git ls-files 'interactive_math/*/[0-9][0-9]_*.py' | while read -r file; do
  name=${file#interactive_math/} name=${name%.py}
  [[ -f interactive_math/kaggle/notebooks/${name/\//__}.ipynb ]] && git diff --quiet HEAD -- "$file" && echo "$name"
done)
echo "${#chapters[@]} chapters"
PATH="$venv:$PATH" python interactive_math/kaggle/build_kaggle.py --public --stage "$stage/new" "${chapters[@]}" || exit 1

failed=0
for folder in "$stage"/new/*/; do
  slug=$(basename "$folder")
  sum=$(cat "$folder$slug.ipynb" "$folder/kernel-metadata.json" | sha256sum | cut -d' ' -f1)
  [[ $(cat "$stage/pushed/$slug" 2>/dev/null) == "$sum" ]] && continue
  answer=""
  for _ in $(seq 100); do
    answer=$("$kaggle" kernels push -p "$folder" 2>&1)
    grep -qiE 'rate limited|429|too many|maximum batch|session count' <<<"$answer" || break
    sleep 180
  done
  if grep -q 'successfully pushed' <<<"$answer"; then
    echo "$sum" >"$stage/pushed/$slug"
    echo "OK   $slug"
  else
    failed=$((failed + 1))
    echo "FAIL $slug: $(tail -n 1 <<<"$answer" | cut -c1-300)"
  fi
done
echo "done, $failed failed"
exit $((failed > 0))
