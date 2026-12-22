#!/usr/bin/env bash
# Update the browser playground by hand, one step at a time. Run it from any folder of the repository.
#
#   real2sim2real/space/playground.sh setup          once: a small Python environment (needs pixi, no GPU)
#   real2sim2real/space/playground.sh build          download the scenes, pack the page, check it for private data
#   real2sim2real/space/playground.sh test           the packed scenes must behave like the lesson code
#   real2sim2real/space/playground.sh look           open the page on this computer: http://localhost:8000
#   real2sim2real/space/playground.sh publish        upload the page that you looked at (asks first)
#   real2sim2real/space/playground.sh status         what is online now
#
# Only for a new scene from the video, before "build":
#
#   tools/submit.sh slurms/r2s_openarm.sh                         one GPU, about 5 minutes
#   real2sim2real/space/playground.sh scene RUN_FOLDER            50 test picks, then copy the scene to the release
#   real2sim2real/space/playground.sh dataset                     upload the release to the public dataset (asks first)
#   real2sim2real/space/playground.sh pin REVISION                let the code and the README use that revision
#
# "dataset" and "publish" need a Hugging Face token with write access: export HF_TOKEN, or run "hf auth login" once
# ("dataset" needs HF_TOKEN). Settings: SPACE (Space to update), PAGE (folder of the built page), PORT.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"
source tools/env.sh
SPACE=${SPACE:-anatolicvs/real2sim2real-playground}
DATASET=anatolicvs/openarm-r2s-scenes
VENV=$IMV_DATA/real2sim2real/envs/playground
PAGE=${PAGE:-$IMV_DATA/real2sim2real/playground_page}
RELEASE=$IMV_DATA/real2sim2real/openarm_release
RESULTS=real2sim2real/results
export PYTHONPATH=$REPO PYTHONNOUSERSITE=1 MUJOCO_GL=${MUJOCO_GL:-egl}

py() {
  [[ -x $VENV/bin/python ]] || { echo "Run this first: $0 setup" >&2; exit 1; }
  "$VENV/bin/python" "$@"
}
ask() {
  local answer
  read -r -p "$1 [y/N] " answer
  [[ $answer == [yY] ]] || { echo "Stopped. Nothing was uploaded."; exit 1; }
}
need_page() { [[ -f $PAGE/index.html ]] || { echo "No page in $PAGE. Run this first: $0 build" >&2; exit 1; }; }

case ${1:-help} in
  setup)
    [[ -x $VENV/bin/python ]] || pixi exec uv venv --python 3.12 "$VENV"
    pixi exec uv pip install --python "$VENV/bin/python" -r real2sim2real/space/requirements.txt
    echo "Ready. Next: $0 build" ;;
  build)
    py -m real2sim2real.space.build --out "$PAGE"
    echo "Next: $0 test, then $0 look" ;;
  test)
    py -m pytest -q real2sim2real/tests/test_space.py ;;
  look)
    need_page
    echo "Open http://localhost:${PORT:-8000} and run each scene once. Ctrl+C stops the page."
    py -m http.server --bind 127.0.0.1 --directory "$PAGE" "${PORT:-8000}" ;;
  publish)
    need_page
    ask "Replace the public page of $SPACE with $PAGE?"
    py -m real2sim2real.space.build --out "$PAGE" --no-build --push "$SPACE" ;;
  status)
    py -c "from huggingface_hub import HfApi; import sys; a = HfApi()
for kind, name in (('space', sys.argv[1]), ('dataset', sys.argv[2])):
    i = a.repo_info(name, repo_type=kind); print(kind, name, i.sha, i.last_modified)" "$SPACE" "$DATASET"
    grep -o 'openarm-r2s-scenes", "[0-9a-f]*' real2sim2real/space/runner.py | sed 's/.*"/this code uses the dataset revision /' ;;
  scene)
    run=${2:?give the run folder, for example \$IMV_DATA/real2sim2real/runs/openarm_JOB}
    scene=$run/scenes/tabletop_synthetic
    [[ -f $scene/robot/robot.openarm/scene_openarm.xml && -f $run/tabletop_synthetic.mp4 ]] \
      || { echo "$run holds no finished scene" >&2; exit 1; }
    py -m real2sim2real.openarm.benchmark --scene "$scene" --episodes 50 --workers "${WORKERS:-8}" \
      --out $RESULTS/openarm_benchmark_video_synthetic.json
    if [[ -d $RELEASE/video ]]; then mv "$RELEASE/video" "$RELEASE.video_$(date +%Y%m%d_%H%M%S)"; fi  # keep the old one
    mkdir -p "$RELEASE/video" "$RELEASE/results"
    cp -r "$scene/robot/robot.openarm" "$run"/tabletop_synthetic.{mp4,truth.json} "$RELEASE/video/"
    cp $RESULTS/openarm_{benchmark_video_synthetic,video_synthetic}.json "$RELEASE/results/"
    echo "Next: write the new numbers into the dataset entry (\$IMV_DATA/hf_backup/items.toml), then $0 dataset" ;;
  dataset)
    py tools/hf_backup.py push openarm-r2s-scenes --dry-run
    ask "Upload these files to the public dataset $DATASET?"
    py tools/hf_backup.py push openarm-r2s-scenes
    echo "Next: $0 pin REVISION, with the dataset revision that '$0 status' prints" ;;
  pin)
    new=${2:?give the dataset revision, 40 characters}
    [[ $new =~ ^[0-9a-f]{40}$ ]] || { echo "not a full revision: $new" >&2; exit 1; }
    old=$(grep -oP 'openarm-r2s-scenes", "\K[0-9a-f]{40}' real2sim2real/space/runner.py)
    sed -i "s/$old/$new/g" real2sim2real/space/runner.py real2sim2real/openarm/README.md
    echo "$old -> $new. Next: $0 build" ;;
  *)
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d; s/^# \{0,1\}//' ;;
esac
