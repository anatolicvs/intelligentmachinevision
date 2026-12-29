#!/usr/bin/env bash
# Run urdf2vla steps for one robot project inside the Isaac Lab Arena image, on one GPU (level 2 of the lesson).
#
#   ACCEPT_EULA=Y GPU=0 bash vla/urdf2vla/isaac/run_project.sh ROBOT STEP [STEP ...]
#
#   ROBOT  a robot of vla/urdf2vla/cpu_lab.py (franka, crx3ia, so101, ...), or ROBOT@COPY for one more project of the
#          same robot (franka@c1: collect on several GPUs at once). When $PROJECTS/ROBOT does not exist, cpu_lab
#          makes it on the host and runs the four host steps first.
#   STEP   one urdf2vla command with its arguments, as one word: "import_robot" "collect_dataset --num-demos 10"
#          "answer robot.default_pose=suggested". The script adds --project. It stops at the first step that
#          does not end with status ok. One extra step that is not a urdf2vla command:
#          "link_gr00t_dataset DIR NAME" links a converted dataset (for example upstream's) as datasets/NAME_gr00t, so
#          that evaluate_vla --dataset NAME finds its modality file without a new collection.
# Logs: <project>/logs/run_NN_<skill>.{out,err,json}, NN counts on over all runs of the project. Each evaluate_vla
# step also keeps its report as build/eval_report_NN.yaml (upstream writes build/eval_report.yaml every time).
#
# Isaac Sim starts only after you accept the NVIDIA Isaac Sim Additional Software and Materials License
# (https://www.nvidia.com/en-us/agreements/enterprise-software/isaac-sim-additional-software-and-materials-license/).
# This script never accepts it for you: give ACCEPT_EULA=Y yourself. It writes privacy.toml with every consent false
# and never sets PRIVACY_CONSENT. Images, USD files and the NVIDIA assets that Isaac Sim downloads stay in the data
# folder; never put them in git.
#
# Variables: GPU (CUDA index, default 0), SLOT (name of the Kit home, default gpu$GPU),
# SIF (default $IMV_DATA/containers/urdf2vla_arena_b9e37c5.sif),
# PROJECTS (default $URDF2VLA_DATA/projects/isaac), STEP_TIMEOUT (default 2h per step).
set -uo pipefail
REPO=${REPO:-$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)}
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export URDF2VLA_DATA=${URDF2VLA_DATA:-$IMV_DATA/urdf2vla}
D=$URDF2VLA_DATA
ROBOT=$1
shift
GPU=${GPU:-0}
SIF=${SIF:-$IMV_DATA/containers/urdf2vla_arena_b9e37c5.sif}
PROJECTS=${PROJECTS:-$D/projects/isaac}
P=$PROJECTS/$ROBOT
WT=$D/upstream_$(sed -n 's/^UPSTREAM_COMMIT = "\(.......\).*/\1/p' "$REPO/vla/urdf2vla/pins.py")
LAB=/workspaces/isaaclab_arena/submodules/IsaacLab
tag="[urdf2vla_isaac:$ROBOT:gpu$GPU]"

if [[ ${ACCEPT_EULA:-} != Y ]]; then
    echo "$tag Isaac Sim starts only after you accept its license. Read it, then run again with ACCEPT_EULA=Y." >&2
    exit 3
fi

# 1. the project and the host steps (CPU, upstream venv)
if [[ ! -d $P ]]; then
    (cd "$REPO" && "$D/venv/bin/python" -m vla.urdf2vla.cpu_lab --robots "$ROBOT" --tag "$(basename "$PROJECTS")" \
        --out "$PROJECTS/cpu_lab_$ROBOT.json") || exit 4
fi

# 2. the runtime file: the repository template with the data folder written in (it lives in the project, not in git)
sed "s#\${URDF2VLA_DATA}#$D#g" "$REPO/vla/urdf2vla/runtime/isaac.yaml" > "$P/runtime.yaml"

# 3. Kit home and caches, one set per GPU so that parallel runs do not share a lock
# CUDA_VISIBLE_DEVICES lists GPU first and then every other GPU of the node. A list with GPU alone crashed Isaac Sim at
# start on a node with 2 GPUs (job 26192518, carb.glinterop): the renderer saw 2 GPUs, CUDA only 1.
CVD=$GPU
for ((i = 0; i < $(nvidia-smi -L | wc -l); i++)); do ((i == GPU)) || CVD+=",$i"; done
cvd_env=(--env "CUDA_VISIBLE_DEVICES=$CVD")
[[ ${CVD_MODE:-order} == none ]] && cvd_env=()   # test switch: let Isaac Sim see every GPU in the default order
# one Kit home and cache for each job and queue: two Isaac Sim instances must not share them
H=$D/isaac_home/${SLURM_JOB_ID:-local}_${SLOT:-gpu$GPU}
mkdir -p "$H/home/.nvidia-omniverse/config" "$H/kitcache" "$H/portable"
printf '[privacy]\nperformance = false\npersonalization = false\nusage = false\n' > "$H/home/.nvidia-omniverse/config/privacy.toml"

mkdir -p "$P/logs" "$P/datasets"
# Kit's crash reporter tried to upload a crash dump to NVIDIA (job 26192539), although privacy.toml is all false.
# A copy of the Isaac Lab app files with "crashreporter.enabled = false" replaces the originals in the container.
KIT_APPS=/workspaces/isaaclab_arena/submodules/IsaacLab/apps
rm -rf "$H/apps" && mkdir -p "$H/apps"
singularity exec --cleanenv "$SIF" tar -C "$KIT_APPS" -cf - . | tar -C "$H/apps" -xf - || exit 6
for k in "$H"/apps/*.kit; do printf '\n[settings.crashreporter]\nenabled = false\n' >> "$k"; done
n=$(find "$P/logs" -maxdepth 1 -name 'run_*.json' | wc -l)
for step in "$@"; do
    read -r -a words <<< "$step"
    skill=${words[0]}
    start=$(date +%s)
    echo "$tag $(date +%H:%M:%S) $step"
    if [[ $skill == link_gr00t_dataset ]]; then
        ln -sfn "${words[1]}" "$P/datasets/${words[2]}_gr00t" && echo "$tag link_gr00t_dataset: ${words[2]}_gr00t" && continue
        exit 5
    fi
    n=$((n + 1))
    f=$(printf '%02d_%s' "$n" "$skill")
    # --cleanenv drops VIRTUAL_ENV; without it isaaclab.sh takes the Python of Isaac Sim, which has no Isaac Lab
    # (job 26192506: "No module named 'lazy_loader'")
    timeout --kill-after=60 "${STEP_TIMEOUT:-2h}" singularity exec --nv --cleanenv --writable-tmpfs \
        --home "$H/home" --bind "$H/kitcache:/isaac-sim/kit/cache" --bind "$H/portable" \
        --bind "$D:$D" --bind "$REPO:$REPO:ro" --bind "$H/apps:$KIT_APPS:ro" \
        --env "ACCEPT_EULA=$ACCEPT_EULA" "${cvd_env[@]}" --env "URDF2VLA_DATA=$D" \
        --env "URDF2VLA_RUNTIME=$P/runtime.yaml" --env "PYTHONPATH=$WT/src" --env "HDF5_USE_FILE_LOCKING=FALSE" \
        --env "PATH=$REPO/vla/urdf2vla/isaac/bin:$LAB:/opt/isaaclab-venv/bin:/usr/local/bin:/usr/bin:/bin" \
        --env PYTHONDONTWRITEBYTECODE=1 --env "HF_HOME=$D/hf_home" \
        --env "VIRTUAL_ENV=/opt/isaaclab-venv" \
        "$SIF" bash -c '/isaac-sim/license.sh >/dev/null && /isaac-sim/privacy.sh >/dev/null && cd "$0" && exec "$@"' \
        "$WT" "$LAB/isaaclab.sh" -p -m urdf2vla.cli "${words[@]}" --project "$P" > "$P/logs/run_$f.out" 2> "$P/logs/run_$f.err"
    code=$?
    # isaaclab.sh can print lines before the JSON of the CLI
    # and after it (job 26192519: "[INFO] Using Python: ..." after the JSON); keep the first JSON object only
    python3 -c '
import json, sys
t = open(sys.argv[1]).read()
i = 0 if t.startswith("{") else t.find("\n{") + 1
try:
    d = json.JSONDecoder().raw_decode(t[i:])[0] if i > 0 or t.startswith("{") else {}
except ValueError:
    d = {}
open(sys.argv[2], "w").write(json.dumps(d, indent=2, ensure_ascii=False) + "\n")' "$P/logs/run_$f.out" "$P/logs/run_$f.json"
    status=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status','none'))" "$P/logs/run_$f.json" 2>/dev/null || echo none)
    if [[ $skill == evaluate_vla && -f $P/build/eval_report.yaml ]]; then cp "$P/build/eval_report.yaml" "$P/build/eval_report_$n.yaml"; fi
    echo "$tag $f: exit $code, status $status, $(( $(date +%s) - start )) s"
    if [[ $status != ok ]]; then
        python3 -c "import json,sys; d=json.load(open(sys.argv[1])); [print('  ', x) for x in d.get('errors', [])[:5] + [q['key'] + ': ' + q['prompt'] for q in d.get('questions', [])]]" \
            "$P/logs/run_$f.json" 2>/dev/null || tail -n 20 "$P/logs/run_$f.err"
        exit 5
    fi
done
echo "$tag all steps ok"
