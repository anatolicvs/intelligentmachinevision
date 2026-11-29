#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --job-name=ros2srrc_build
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# ros2srrc (branch jazzy): build the colcon workspace and move one robot through the ros2srrc
# interface, headless, on a CPU node. No sudo, no Docker, no display.
# Guide: integrations/ros2srrc/README.md. Digest: third_party/_digests/ros2srrc.md.
# Submit from the repository root:
#
#   tools/submit.sh slurms/ros2srrc_build.sh
#   tools/submit.sh --export=ALL,CLEAN=0 slurms/ros2srrc_build.sh              # keep the build of the last job
#   tools/submit.sh --export=ALL,PACKAGE=ros2srrc_ur3,CONFIG=ur3_1 slurms/ros2srrc_build.sh
#   tools/submit.sh --time=0-02:00:00 --export=ALL,CLEAN=0,RENDER=0,SWEEP=1 slurms/ros2srrc_build.sh   # all 15 robots
#
# Variables:
#   PACKAGE      robot package for the motion checks. Default ros2srrc_irb120
#   CONFIG       configuration ID in PACKAGE/config/configurations.yaml. Default irb120_1
#   CLEAN        1 (default): delete build/, install/, log/ and build all 35 packages again. 0: keep them
#   RENDER       1 (default): run the camera probe (step 5). 0: skip it
#   SWEEP        1: also run steps 3 and 4 for each of the 15 robots (step 6, about 45 minutes). Default 0
#   ROS2SRRC_WS  environment and workspace. Default $IMV_DATA/ros2srrc_ws
#
# Steps: 1 unit tests of our Python code, 2 colcon build with a report for each package,
#        3 motion check and upstream demo program with ros2_control mock hardware,
#        4 the same two checks in Gz Harmonic (server only, no GUI),
#        5 camera probe: does a Gz rendering sensor give images without a display?
#        6 (SWEEP=1) the two checks for each of the 15 robots, in both modes
# Steps 3 and 4 print PASS or FAIL. The exit status is 1 if step 1, 2, 3 or 4 fails.
# Steps 5 and 6 report only: the robot checks need no rendering, and the sweep is a survey.
# Outputs: $ROS2SRRC_WS/build_report.tsv and, in $IMV_LOGS/ros2srrc/JOB_ID/ (default logs/ in the repository):
#          mock/check_report.json, mock/program_report.json, gz/check_report.json,
#          gz/program_report.json, the launch logs, render/VARIANT.log and sweep/sweep.tsv
#
# Install one time on a node with internet (a login node):
#   bash integrations/ros2srrc/install_env.sh     # conda environment, 11 GB, and 4 source repositories

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
INT=$REPO/integrations/ros2srrc
export ROS2SRRC_WS=${ROS2SRRC_WS:-$IMV_DATA/ros2srrc_ws}
export PACKAGE=${PACKAGE:-ros2srrc_irb120}
export CONFIG=${CONFIG:-irb120_1}
export CLEAN=${CLEAN:-1}
RENDER=${RENDER:-1}
SWEEP=${SWEEP:-0}
export ROS_DOMAIN_ID=$(( ${SLURM_JOB_ID:-0} % 100 + 1 ))    # one domain for each job
LOGS_ROOT=${IMV_LOGS:-logs}
[[ $LOGS_ROOT == /* ]] || LOGS_ROOT=$REPO/$LOGS_ROOT   # an absolute path: the steps below run in $ROS2SRRC_WS
LOGS=$LOGS_ROOT/ros2srrc/${SLURM_JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOGS"
[[ -d $ROS2SRRC_WS/env/.pixi/envs/default ]] || { echo "[ros2srrc] no environment. Run: bash integrations/ros2srrc/install_env.sh" >&2; exit 2; }

CPU_MODEL=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')
GPUS=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
echo "[ros2srrc] host $(hostname), job ${SLURM_JOB_ID:-local}, cpu $CPU_MODEL, GPUs ${GPUS:-0}," \
     "glibc $(ldd --version | head -n 1 | awk '{print $NF}'), DISPLAY '${DISPLAY:-}'"
echo "[ros2srrc] ros2srrc $(git -C "$REPO/third_party/ros2srrc" rev-parse --short HEAD)" \
     "($(git -C "$REPO/third_party/ros2srrc" rev-parse --abbrev-ref HEAD)), robot $PACKAGE $CONFIG, logs $LOGS"
cd "$ROS2SRRC_WS" || exit 2
FAILED=()

echo "[ros2srrc] step 1/6: unit tests of integrations/ros2srrc (no ROS graph, no simulator)"
( export ROS2SRRC_NO_OVERLAY=1; source "$INT/env.sh" && python -m pytest -q -p no:cacheprovider "$INT/tests" ) \
    || FAILED+=("unit tests")

echo "[ros2srrc] step 2/6: colcon build (CLEAN=$CLEAN)"
SECONDS=0
JOBS=${SLURM_CPUS_PER_TASK:-8} bash "$INT/build_ws.sh" || FAILED+=("build")
echo "[ros2srrc] build time ${SECONDS} s"

echo "[ros2srrc] step 3/6: ros2_control mock hardware, MoveIt 2, /Move and /Robmove"
OUT=$LOGS/mock bash "$INT/run_check.sh" mock || FAILED+=("mock")

echo "[ros2srrc] step 4/6: Gz Harmonic server only, gz_ros2_control, MoveIt 2, /Move and /Robmove"
OUT=$LOGS/gz bash "$INT/run_check.sh" gz || FAILED+=("gz")

if [[ $RENDER == 1 ]]; then
    echo "[ros2srrc] step 5/6: camera probe without a display (report only)"
    OUT=$LOGS/render bash "$INT/check_rendering.sh" || echo "[ros2srrc] camera probe: no variant gave an image"
else
    echo "[ros2srrc] step 5/6: skipped (RENDER=$RENDER)"
fi

if [[ $SWEEP == 1 ]]; then
    echo "[ros2srrc] step 6/6: the 15 robots, mock hardware and Gz Harmonic (report only)"
    OUT=$LOGS/sweep bash "$INT/sweep_robots.sh" mock gz || echo "[ros2srrc] sweep: one or more rows are FAIL"
else
    echo "[ros2srrc] step 6/6: skipped (SWEEP=$SWEEP)"
fi

( export ROS2SRRC_NO_OVERLAY=1; source "$INT/env.sh" && python - "$LOGS" <<'SUMMARY_PY'
import json, pathlib, sys
logs = pathlib.Path(sys.argv[1])
for mode in ("mock", "gz"):
    check, program = logs / mode / "check_report.json", logs / mode / "program_report.json"
    if check.is_file():
        report = json.loads(check.read_text())
        steps = report["steps"]
        errors = [s["max_abs_joint_error_rad"] for s in steps if s["max_abs_joint_error_rad"] is not None]
        positions = [s["position_error_m"] for s in steps if s["position_error_m"] is not None]
        planned = sum(s["stage"] != "planning" for s in steps)
        print(f"[ros2srrc] SUMMARY {mode} motion check: {report['verdict']}, {sum(s['passed'] for s in steps)} of "
              f"{len(steps)} steps, planner success {planned} of {len(steps)}, max joint error "
              f"{max(errors, default=float('nan')):.3e} rad, max position error {max(positions, default=float('nan')):.3e} m")
        for number, step in enumerate(steps, 1):
            print(f"[ros2srrc] SUMMARY {mode} step {number} {step['name']}: {step['result']} | "
                  f"wall {step['wall_time_s']:.3f} s | ROS {step['ros_time_s']:.3f} s")
    if program.is_file():
        report = json.loads(program.read_text())
        error = report["max_abs_joint_error_rad"]
        print(f"[ros2srrc] SUMMARY {mode} upstream program: {report['verdict']}, {report['steps_ok']} of "
              f"{report['expected_steps']} steps, wall {report['wall_time_s']:.1f} s, joint error at the end "
              f"{float('nan') if error is None else error:.3e} rad")
SUMMARY_PY
)

if [[ ${#FAILED[@]} == 0 ]]; then
    echo "[ros2srrc] RESULT PASS: unit tests, build, mock hardware and Gz Harmonic"
    echo "[ros2srrc] done"
    exit 0
fi
echo "[ros2srrc] RESULT FAIL: ${FAILED[*]}"
exit 1
