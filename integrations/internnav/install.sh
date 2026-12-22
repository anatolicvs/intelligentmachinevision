#!/usr/bin/env bash
# Builds the environment of the InternData-N1 lesson and downloads and unpacks the data subset.
# Run it one time, on a machine with internet, from the repository root:
#
#   bash integrations/internnav/install.sh
#
# Before the first run, accept the license of the dataset on its page with your Hugging Face account
# (https://huggingface.co/datasets/InternRobotics/InternData-N1). The script accepts nothing on your behalf.
# It reads the token from HF_TOKEN, or from ~/.config/hf/token.env if that file exists.
#
# What it writes, all under $IMV_DATA (see tools/env.sh):
#   internnav/venv/                    uv environment from integrations/internnav/env/uv.lock (Python 3.11, torch 2.6.0)
#   interndata_n1/v7b05993/            the downloaded files, at the pinned dataset commit (71 GB)
#   interndata_n1/extracted/vln_ce_r2r/          23 VLN-CE R2R scenes, unpacked
#   interndata_n1/extracted/vln_n1_replica_zed/  11 VLN-N1 Replica scenes, unpacked
set -uo pipefail
REPO=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source tools/env.sh || exit 1
REV=7b05993b21813c3787f2f7f604bfc22b80c48c8e   # InternRobotics/InternData-N1, branch main on 2026-12-19
ROOT=$IMV_DATA/interndata_n1
DL=$ROOT/v7b05993
X=$ROOT/extracted
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
export UV_PYTHON_INSTALL_DIR=$IMV_DATA/internnav/uv_python UV_PYTHON_PREFERENCE=only-managed
[ -z "${HF_TOKEN:-}" ] && [ -f "$HOME/.config/hf/token.env" ] && { set -a; source "$HOME/.config/hf/token.env"; set +a; }
step() { echo "[install] $(date +%H:%M:%S) $*"; }

step "1/3 environment -> $IMV_DATA/internnav/venv"
(cd integrations/internnav/env && UV_PROJECT_ENVIRONMENT=$IMV_DATA/internnav/venv env -u PYTHONPATH pixi exec uv sync --frozen) || exit 1

step "2/3 data subset at $REV -> $DL"
# The 23 smallest VLN-CE R2R scenes (58 GB), all 11 Replica scenes of VLN-N1 with the ZED camera (18 GB),
# and the R2R episode files of VLN-CE and VLN-PE (a few MB).
CE_SCENES="gZ6f7yhEvPG YmJkqBEsHnH HxpKQynjfin XcA2TqTSSAj GdvgFV5R1Z5 Pm6F8kyY3z2 D7G3Y4RVNrH dhjEzFoUFzH 17DRP5sb8fy
JF19kD82Mey s8pcmisQ38h PuKPg4mmafe VVfe2KiqLaN pRbA3pwrgk9 jh4fc5c5qoQ e9zR4mvMWw7 cV4RVeZvu5T 5q7pvUzZiYa
uNb9QFRL6hY VFuaQ6m2Qom aayBHfsNo7d 1LXtFkjw3qL i5noydFURQK"
# huggingface-cli takes all patterns after one --include (a second --include would replace the first).
inc=(--include "vln_ce/raw_data/r2r/**" "vln_pe/raw_data/**" "vln_n1/traj_data/replica_zed/*")
for s in $CE_SCENES; do inc+=("vln_ce/traj_data/r2r/$s.tar.gz"); done
mkdir -p "$DL" || exit 1
"$IMV_DATA/internnav/venv/bin/huggingface-cli" download InternRobotics/InternData-N1 --repo-type dataset --revision "$REV" \
    --local-dir "$DL" "${inc[@]}" --max-workers 8 || { echo "[install] download failed: accepted the license?" >&2; exit 2; }

step "3/3 unpack -> $X"
mkdir -p "$X/vln_ce_r2r" "$X/vln_n1_replica_zed" || exit 1
for f in "$DL"/vln_ce/traj_data/r2r/*.tar.gz; do
  [ -d "$X/vln_ce_r2r/$(basename "$f" .tar.gz)" ] || echo "$f vln_ce_r2r"
done > "$ROOT/.todo"
for f in "$DL"/vln_n1/traj_data/replica_zed/*.tar.gz; do
  [ -d "$X/vln_n1_replica_zed/$(basename "$f" .tar.gz)" ] || echo "$f vln_n1_replica_zed"
done >> "$ROOT/.todo"
xargs -P 12 -L 1 sh -c 'tar xzf "$0" -C "'"$X"'/$1"' < "$ROOT/.todo" || exit 3
rm -f "$ROOT/.todo"
step "done: $(ls "$X/vln_ce_r2r" | wc -l) VLN-CE scenes, $(ls "$X/vln_n1_replica_zed" | wc -l) Replica scenes"
