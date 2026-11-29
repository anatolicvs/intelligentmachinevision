#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxcpu
#SBATCH --job-name=exploy_export
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# exploy: export a trained mjlab policy (Agility Digit V3) to one ONNX file that holds the
# observation code, the actor and the action processing. Then verify the file. CPU only.
# Guide: integrations/exploy/README.md. Digest: third_party/_digests/exploy.md.
# Submit from the repository root:
#
#   sbatch slurms/exploy_export.sh
#   sbatch --export=ALL,QUICK=1 slurms/exploy_export.sh      # smoke test: 100 samples, 1 x 100 steps
#   sbatch --export=ALL,CPP=0 slurms/exploy_export.sh        # no C++ controller step
#
# Variables:
#   TASK         mjlab task. Default Mjlab-Velocity-Flat-Digit-V3
#   CHECKPOINT   trained checkpoint. Default: model_11999.pt of Slurm job 25768273
#                (/data/dust/user/oezkanay/mjlab_runs/logs/rsl_rl/digit_velocity_flat/2026-11-13_01-04-20)
#   OUT          output directory. Default $EXPLOY_ROOT/exports/digit_v3_flat
#   SAMPLES      states for the PyTorch-to-ONNX comparison. Default 1000
#   EPISODES     simulator rollouts for each policy. Default 5
#   STEPS        steps for each rollout. Default 500 (10 s of robot time)
#   QUICK        1 sets SAMPLES=100, EPISODES=1, STEPS=100. Default 0
#   CPP          auto (default): run the C++ step if its pixi environment exists. 1: always. 0: never
#   EXPLOY_ROOT  environment and output root. Default /data/dust/group/it/crystalsfirst/aytac/exploy
#
# Steps: 1 exploy core tests, 2 our unit tests, 3 export, 4 verify (parity, rollouts, latency),
#        5 tests on the exported file and exploy mjlab adapter tests on Digit V3,
#        6 C++ controller (build, 154 tests, loopback run).
# Outputs in OUT: digit_v3_flat_policy.onnx, export_report.json, verify_report.json,
#                 parity_dataset.npz, cpp_loopback.log, cpp_loopback_report.json
#
# Install one time on a node with internet (login node or max-wng*):
#   bash integrations/exploy/install_env.sh      # Python environment, 9 GB
#   bash integrations/exploy/build_cpp.sh        # optional: C++ toolchain for step 6, 6 GB

set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
EXPLOY_ROOT=${EXPLOY_ROOT:-/data/dust/group/it/crystalsfirst/aytac/exploy}
TASK=${TASK:-Mjlab-Velocity-Flat-Digit-V3}
CHECKPOINT=${CHECKPOINT:-/data/dust/user/oezkanay/mjlab_runs/logs/rsl_rl/digit_velocity_flat/2026-11-13_01-04-20/model_11999.pt}
OUT=${OUT:-$EXPLOY_ROOT/exports/digit_v3_flat}
QUICK=${QUICK:-0}
CPP=${CPP:-auto}
if [[ "$QUICK" == "1" ]]; then
    SAMPLES=${SAMPLES:-100}; EPISODES=${EPISODES:-1}; STEPS=${STEPS:-100}
else
    SAMPLES=${SAMPLES:-1000}; EPISODES=${EPISODES:-5}; STEPS=${STEPS:-500}
fi

PY=$EXPLOY_ROOT/venv/bin/python
INT=$REPO/integrations/exploy
EXPLOY=$REPO/third_party/exploy
[[ -x $PY ]] || { echo "[exploy_export] $PY is missing. Run: bash integrations/exploy/install_env.sh" >&2; exit 2; }
[[ -f $CHECKPOINT ]] || { echo "[exploy_export] checkpoint is missing: $CHECKPOINT" >&2; exit 2; }

export PYTHONDONTWRITEBYTECODE=1          # keep the submodules clean
export WANDB_MODE=disabled                # mjlab imports wandb; no login on a compute node
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_exploy
# MuJoCo Warp compiles its CPU kernels one time for each CPU model (1 to 4 minutes).
CPU_MODEL=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | tr -cs 'A-Za-z0-9' '_')
export WARP_CACHE_PATH=$EXPLOY_ROOT/warp_cache/$CPU_MODEL
mkdir -p "$OUT" "$WARP_CACHE_PATH"
PYTEST=("$PY" -m pytest -q -p no:cacheprovider -W ignore::DeprecationWarning -W ignore::UserWarning)
KEEP='^\[exploy_'   # stdout lines of our scripts. mjlab tables and Warp lines stay out of the log.

echo "[exploy_export] host $(hostname), job ${SLURM_JOB_ID:-local}, cpu$CPU_MODEL, glibc $(ldd --version | head -1 | awk '{print $NF}')"
echo "[exploy_export] task $TASK, checkpoint $CHECKPOINT"
echo "[exploy_export] out $OUT, samples $SAMPLES, episodes $EPISODES, steps $STEPS"
cd "$EXPLOY_ROOT"

echo "[exploy_export] step 1/6: exploy core tests (third_party/exploy, marker core)"
"${PYTEST[@]}" -m core --rootdir "$EXPLOY" -c "$EXPLOY/pytest.ini" "$EXPLOY/python/exploy/exporter/core"

echo "[exploy_export] step 2/6: our unit tests (no simulator)"
"${PYTEST[@]}" "$INT/tests/test_onnx_policy.py"

echo "[exploy_export] step 3/6: export the trained checkpoint"
"$PY" -u "$INT/export_trained_policy.py" --task "$TASK" --checkpoint "$CHECKPOINT" --out "$OUT" \
    | grep --line-buffered -E "$KEEP"

echo "[exploy_export] step 4/6: verify the ONNX file against the PyTorch policy"
"$PY" -u "$INT/verify_onnx.py" --task "$TASK" --checkpoint "$CHECKPOINT" --out "$OUT" \
    --samples "$SAMPLES" --episodes "$EPISODES" --steps "$STEPS" \
    | grep --line-buffered -E "$KEEP"

echo "[exploy_export] step 5/6: tests on the exported file, exploy mjlab adapter tests on Digit V3"
EXPLOY_EXPORT_DIR=$OUT EXPLOY_SIM_TESTS=1 "${PYTEST[@]}" \
    "$INT/tests/test_exported_artifact.py" "$INT/tests/test_upstream_mjlab_adapter.py"

COMMIT=$(git -C "$EXPLOY" rev-parse --short HEAD)
if [[ "$CPP" == "1" || ( "$CPP" == "auto" && -d $EXPLOY_ROOT/cpp/exploy_$COMMIT/.pixi/envs/cpp ) ]]; then
    echo "[exploy_export] step 6/6: C++ controller (build, unit tests, loopback run)"
    EXPLOY_ROOT=$EXPLOY_ROOT ONNX_FILE=$OUT/digit_v3_flat_policy.onnx \
        bash "$INT/build_cpp.sh" loopback
    "$PY" "$INT/check_cpp_loopback.py" --onnx "$OUT/digit_v3_flat_policy.onnx" \
        --log "$OUT/cpp_loopback.log" --report "$OUT/cpp_loopback_report.json"
else
    echo "[exploy_export] step 6/6: skipped (CPP=$CPP). Run: bash integrations/exploy/build_cpp.sh"
fi

"$PY" - "$OUT" <<'SUMMARY_PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
export = json.loads((out / "export_report.json").read_text())
verify = json.loads((out / "verify_report.json").read_text())
parity, rollout, latency = verify["parity"], verify["rollout"], verify["latency"]
print(f"[exploy_export] SUMMARY onnx {export['onnx_file']} ({export['onnx_bytes']} bytes)")
print(f"[exploy_export] SUMMARY trained weights: max diff to checkpoint "
      f"{export['weight_check']['max_abs_diff_actor_vs_checkpoint']}, iteration "
      f"{export['weight_check']['checkpoint_iteration']}")
print(f"[exploy_export] SUMMARY exploy evaluate passed: {export['exploy_evaluate']['passed']}")
print(f"[exploy_export] SUMMARY parity N={parity['samples']}: max abs diff obs "
      f"{parity['max_abs_diff']['obs']:.3g}, actions {parity['max_abs_diff']['actions']:.3g}")
print(f"[exploy_export] SUMMARY rollout {rollout['episodes']} x {rollout['steps_per_episode']} steps: "
      f"mean return torch {rollout['torch_mean_return']:.4f}, onnx {rollout['onnx_mean_return']:.4f}, "
      f"max rel diff of one seed {rollout['max_rel_diff_return_per_seed']:.3g}")
print(f"[exploy_export] SUMMARY latency 1 thread: full step mean {latency['full_step']['mean_ms']:.4f} ms, "
      f"p99 {latency['full_step']['p99_ms']:.4f} ms, control period {latency['control_period_ms']:.1f} ms")
cpp = out / "cpp_loopback_report.json"
if cpp.is_file():
    report = json.loads(cpp.read_text())
    print(f"[exploy_export] SUMMARY C++ loopback {report['cycles']} cycles: max abs diff to Python "
          f"{report['max_abs_diff_cpp_vs_python']:.3g}, passed {report['passed']}")
SUMMARY_PY
echo "[exploy_export] done"
