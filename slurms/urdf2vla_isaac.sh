#!/bin/bash
#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
#SBATCH --job-name=urdf2vla_isaac
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# GPU: the RTX renderer of Isaac Sim needs RT cores (L40S, RTX 6000, A6000)
#
# GPU job, level 2 of vla/urdf2vla/README.md: urdf2vla's simulation steps in the Isaac Lab Arena image
# (vla/urdf2vla/isaac/run_project.sh), all GPUs of the node in parallel, QUEUES_PER_GPU queues on each GPU
# (default: one queue for each 12 GB of GPU memory; one Isaac Sim instance per queue).
#
# Isaac Sim starts only after YOU accept the NVIDIA Isaac Sim Additional Software and Materials License:
# https://www.nvidia.com/en-us/agreements/enterprise-software/isaac-sim-additional-software-and-materials-license/
# This script never accepts it for you. Submit from the repository root:
#
#   sbatch --export=ALL,ACCEPT_EULA=Y slurms/urdf2vla_isaac.sh
#   sbatch --export=ALL,ACCEPT_EULA=Y,PLAN_FILE=my_plan.txt slurms/urdf2vla_isaac.sh
#   sbatch --export=ALL,ACCEPT_EULA=Y,COLLECT_TOTAL=600 slurms/urdf2vla_isaac.sh
#
# COLLECT_TOTAL=N replaces the plan: every queue q makes its own project COLLECT_ROBOT@c<q> (default franka) and
# collects N / (number of queues) scripted demonstrations with seed 1000 * (q + 1). At the end the job merges them
# (vla/urdf2vla/merge_demos.py) with upstream's 50 and converts the result for GR00T.
#
# A plan has one line per robot: "ROBOT: STEP | STEP | ...". Lines go to the queues in turn; the steps of one line run
# in order. Default plan: below (PLAN). Outputs: $URDF2VLA_DATA/projects/isaac/<robot>/ and, in git, the summary
# vla/urdf2vla/results/isaac_<job>.json (no images, no USD).
# Logs: nvidia-smi every 30 s in the run folder. Stall watchdog: stop when no project log grows for STALL_MIN
# minutes (default 30).
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export URDF2VLA_DATA=${URDF2VLA_DATA:-$IMV_DATA/urdf2vla}
D=$URDF2VLA_DATA
export PROJECTS=${PROJECTS:-$D/projects/isaac}
STALL_MIN=${STALL_MIN:-30}
JOB=${SLURM_JOB_ID:-local}
RUN=$D/isaac_runs/$JOB
tag="[urdf2vla_isaac]"
T="--timeout 3600"
# upstream's Franka checkpoint (pins.MODELS) and its training data (pins.DATASETS), both from gr00t_track/install_env.sh
UPSTREAM_CKPT=$D/hf_home/hub/models--umegan--urdf2vla-franka-gr00t-n1.7/snapshots/86cae367f909ec83bbb14befb61a095e72c124bb
UPSTREAM_DS=$D/datasets/franka_pickplace_08294ab
PLAN=${PLAN:-"franka: import_robot $T | launch_sim $T | configure_vla_interface | setup_teleoperation $T | collect_dataset --device scripted --num-demos 10 | convert_dataset | evaluate_vla --replay --episodes 10 --video | link_gr00t_dataset $UPSTREAM_DS up | evaluate_vla --model $UPSTREAM_CKPT --dataset up --episodes 50
so101: import_robot $T | launch_sim $T | configure_vla_interface | setup_teleoperation $T | collect_dataset --device scripted --num-demos 4
crx3ia: import_robot $T | answer robot.default_pose=suggested | configure_robot | configure_task | configure_camera | import_robot $T | launch_sim $T
dual_franka: import_robot $T | launch_sim $T | configure_vla_interface | setup_teleoperation $T | collect_dataset --device scripted --num-demos 4"}
[[ -n ${PLAN_FILE:-} ]] && PLAN=$(cat "$PLAN_FILE")

if [[ ${ACCEPT_EULA:-} != Y ]]; then
    echo "$tag Isaac Sim starts only after you accept its license. Read it, then submit with --export=ALL,ACCEPT_EULA=Y." >&2
    exit 3
fi
mkdir -p "$RUN" "$PROJECTS"
echo "$tag job $JOB on $(hostname -s), run folder $RUN"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
NGPU=$(nvidia-smi -L | wc -l)
mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0)
QPG=${QUEUES_PER_GPU:-$((mem / 12000))}
((QPG >= 1)) || QPG=1
NQ=$((NGPU * QPG))
echo "$tag $NGPU GPU(s) with $mem MiB, $QPG queue(s) on each GPU"
if [[ -n ${COLLECT_TOTAL:-} ]]; then
    per=$(( (COLLECT_TOTAL + NQ - 1) / NQ ))
    budget=$((per * 150))                   # seconds; upstream needed 30 min for 63 attempts on one L40S
    export STEP_TIMEOUT=$((budget + 900))s
    PLAN=$(for ((q = 0; q < NQ; q++)); do
        echo "${COLLECT_ROBOT:-franka}@c$q: import_robot $T | launch_sim $T | configure_vla_interface | setup_teleoperation $T | collect_dataset --device scripted --num-demos $per --seed $((1000 * (q + 1))) --timeout $budget"
    done)
fi
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 30 > "$RUN/nvidia_smi.csv" &
smi=$!
printf '%s\n' "$PLAN" > "$RUN/plan.txt"
# bash reads a script while it runs: the queues run a copy, so that an edit of the repository file cannot break them
cp "$REPO/vla/urdf2vla/isaac/run_project.sh" "$RUN/run_project.sh"
export REPO

# NQ queues: line i goes to queue i mod NQ, queue q runs on GPU q mod NGPU
mapfile -t lines < <(grep -v '^\s*$' "$RUN/plan.txt")
pids=()
for ((q = 0; q < NQ; q++)); do
    (
        for ((i = q; i < ${#lines[@]}; i += NQ)); do
            robot=${lines[$i]%%:*}
            IFS='|' read -r -a steps <<< "${lines[$i]#*:}"
            for k in "${!steps[@]}"; do steps[$k]=$(echo "${steps[$k]}" | xargs); done
            GPU=$((q % NGPU)) SLOT=q$q bash "$RUN/run_project.sh" "$robot" "${steps[@]}" > "$RUN/${robot}.log" 2>&1
            echo "$tag $robot in queue $q on GPU $((q % NGPU)): exit $?"
        done
    ) &
    pids+=($!)
    sleep 20   # Isaac Sim instances that start at the same moment compete for the shader cache
done

killtree() { local c; for c in $(pgrep -P "$1"); do killtree "$c"; done; kill -TERM "$1" 2>/dev/null; }
last=0
stalled=0
while true; do
    alive=0
    for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    ((alive)) || break
    sleep 60
    size=$(du -sb "$PROJECTS" "$RUN" 2>/dev/null | awk '{s += $1} END {print s}')
    if ((size == last)); then stalled=$((stalled + 1)); else stalled=0; last=$size; fi
    if ((stalled >= STALL_MIN)); then
        echo "$tag nothing new for $STALL_MIN min: stop" >&2
        for p in "${pids[@]}"; do killtree "$p"; done
        break
    fi
done
wait "${pids[@]}"   # not a bare wait: that would also wait for the nvidia-smi sampler, which never ends

if [[ -n ${COLLECT_TOTAL:-} ]]; then
    # one file with all new demonstrations (and upstream's 50 when their attributes match), converted for GR00T in
    # the project of GPU 0: datasets/many.hdf5 -> datasets/many_gr00t (train with DATASET=<that folder>)
    host="$PROJECTS/${COLLECT_ROBOT:-franka}@c0"
    ins=("$PROJECTS/${COLLECT_ROBOT:-franka}"@c*/datasets/demos.hdf5)
    rm -f "$host/datasets/many.hdf5"
    up=$UPSTREAM_DS/raw/demos.hdf5
    if [[ ${COLLECT_ROBOT:-franka} == franka && -f $up ]] \
        && (cd "$REPO" && "$D/gr00t_venv/bin/python" -m vla.urdf2vla.merge_demos "$host/datasets/many.hdf5" "${ins[@]}" "$up" > "$RUN/merge.json"); then
        echo "$tag merged ${#ins[@]} collections and upstream's demonstrations"
    else
        echo "$tag merge with upstream's file failed or skipped: merge the new collections only"
        rm -f "$host/datasets/many.hdf5"
        (cd "$REPO" && "$D/gr00t_venv/bin/python" -m vla.urdf2vla.merge_demos "$host/datasets/many.hdf5" "${ins[@]}" > "$RUN/merge.json")
    fi
    GPU=0 SLOT=q0 bash "$RUN/run_project.sh" "${COLLECT_ROBOT:-franka}@c0" "convert_dataset --dataset many --timeout 14400" > "$RUN/convert_many.log" 2>&1
    echo "$tag convert many: exit $?"
fi
kill "$smi" 2>/dev/null
"$D/venv/bin/python" "$REPO/vla/urdf2vla/isaac/summarize.py" --projects "$PROJECTS" --run "$RUN" \
    --out "$REPO/vla/urdf2vla/results/isaac_$JOB.json"
cat "$RUN"/*.log | grep "^\[urdf2vla_isaac"
