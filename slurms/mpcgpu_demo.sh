#!/bin/bash
#SBATCH --time=0-01:30:00
#SBATCH --nodes=1
# GPU: one GPU with cooperative-launch support; the script reads its compute capability
#SBATCH --job-name=mpcgpu_demo
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# MPCGPU (Adabag et al., ICRA 2024, arXiv 2309.08079): build third_party/MPCGPU and run its examples on one GPU.
# Lesson: fundamentals/gpu_mpc/README.md. Submit from the repository root:
#
#   sbatch slurms/mpcgpu_demo.sh
#   sbatch --export=ALL,KNOTS="64",TIMING=0,GATES=0 slurms/mpcgpu_demo.sh     # short run: one horizon
#
# Steps:
#   1. QDLDL with CMake (the CPU baseline that upstream supports).
#   2. The upstream host tests (no GPU).
#   3. The two figure-eight tracking demos, horizon 64: PCG on the GPU and QDLDL on the CPU.
#   4. The pick-and-place task of the paper for each horizon in KNOTS and for both back ends.
#      "correctness" builds have no timers. "timing" builds keep the timers of the solver.
#   5. One Schur system of the task, written to disk (the lesson tests read it).
#   6. The upstream GPU gates (tools/run_gates.sh).
#
# Variables:
#   NVCC         the CUDA compiler. Default: nvcc on PATH, then $CUDA_HOME/bin/nvcc. CUDA 12 for sm_70 GPUs.
#   MPCGPU_VENV  Python 3.11 or later with third_party/MPCGPU/requirements-dev.txt. Default $IMV_DATA/mpcgpu/venv
#   KNOTS        horizons of step 4. Default "32 64 128 256 512" (the horizons of the paper)
#   TIMING       1 (default) runs the timing builds of step 4. 0 skips them.
#   TRIALS       repeats of each timing run. Default 3.
#   GATES        1 (default) runs step 6. 0 skips it. The gates compile about 20 small programs.
#   OUT          output directory. Default $IMV_DATA/mpcgpu/runs/<job>
# Outputs: $OUT/meta.json, $OUT/fig8/*.log, $OUT/icra/{correctness,timing}/<backend>-N<knots>/summary.json,
#          $OUT/dump/N64/mpc_*.bin, $OUT/gates.log. Then, on any machine:
#   pixi run --frozen -e pora python -m fundamentals.gpu_mpc.upstream_results $OUT --host LABEL
#
# Install the environment once, on a node with network access, from the repository root:
#   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}   # the folder for large data
#   git -C third_party/MPCGPU submodule update --init --recursive
#   pixi exec uv venv --python 3.12 $IMV_DATA/mpcgpu/venv
#   pixi exec uv pip install --python $IMV_DATA/mpcgpu/venv/bin/python -r third_party/MPCGPU/requirements-dev.txt
# The build writes only git-ignored files into the clone: build/, tmp/, qdldl/build/.

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
KNOTS=${KNOTS:-"32 64 128 256 512"}
TIMING=${TIMING:-1}
TRIALS=${TRIALS:-3}
GATES=${GATES:-1}
MPCGPU_VENV=${MPCGPU_VENV:-$IMV_DATA/mpcgpu/venv}
OUT=${OUT:-$IMV_DATA/mpcgpu/runs/${SLURM_JOB_ID:-local}}
PY=$MPCGPU_VENV/bin/python
NVCC=${NVCC:-$(command -v nvcc || true)}
if [[ -z "$NVCC" && -n "${CUDA_HOME:-}" ]]; then NVCC=$CUDA_HOME/bin/nvcc; fi
if [[ ! -x "$NVCC" ]]; then
    echo "[mpcgpu] no CUDA compiler. Set NVCC or CUDA_HOME, for example in your shell." >&2
    exit 2
fi
export PATH="$(dirname "$NVCC"):$PATH"   # the upstream gates call plain nvcc
export LD_LIBRARY_PATH="$(dirname "$(dirname "$NVCC")")/lib64:${LD_LIBRARY_PATH:-}"

M=$REPO/third_party/MPCGPU
cd "$M"
if [[ ! -f GBD-PCG/include/pcg.cuh || ! -f qdldl/CMakeLists.txt ]]; then
    echo "[mpcgpu] the nested submodules are empty. Run: git -C third_party/MPCGPU submodule update --init --recursive" >&2
    exit 2
fi
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)
ARCH=sm_${cap/./}
mkdir -p "$OUT"/{fig8,icra/correctness,icra/timing,dump/N64}
echo "[mpcgpu] host $(hostname), job ${SLURM_JOB_ID:-local}, arch $ARCH, knots $KNOTS, timing $TIMING, gates $GATES"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
"$NVCC" --version | tail -n 2

"$PY" - "$OUT/meta.json" "$ARCH" "$NVCC" <<'EOF'
import json, os, socket, subprocess, sys
out, arch, nvcc = sys.argv[1:4]
def run(*cmd):
    return subprocess.check_output(cmd, text=True).strip()
gpu = run("nvidia-smi", "--query-gpu=name,compute_cap,memory.total,driver_version", "--format=csv,noheader").splitlines()[0]
name, cap, memory, driver = [part.strip() for part in gpu.split(",")]
meta = {
    "host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID", "local"),
    "gpu": name, "compute_capability": cap, "gpu_memory": memory, "driver": driver, "arch": arch,
    "nvcc": run(nvcc, "--version").splitlines()[-2], "cpu": run("bash", "-c", "lscpu | sed -n 's/^Model name: *//p'"),
    "commits": {name: run("git", "-C", name, "rev-parse", "HEAD") for name in (".", "GBD-PCG", "GLASS", "GRiD", "qdldl")},
}
json.dump(meta, open(out, "w"), indent=2)
EOF

build() {  # target knots profile [extra flags] -> prints the path of the program
    "$PY" tools/build.py "$1" --knots "$2" --profile "$3" --arch "$ARCH" --nvcc "$NVCC" ${4:+--extra="$4"} \
        ${5:+--output "$5"}
}
RUN=(env LD_LIBRARY_PATH="$M/qdldl/build/out:$LD_LIBRARY_PATH")

echo "[mpcgpu] step 1: QDLDL"
cmake -S qdldl -B qdldl/build -DQDLDL_FLOAT=true -DQDLDL_LONG=false > "$OUT/qdldl_cmake.log"
cmake --build qdldl/build --parallel 1 >> "$OUT/qdldl_cmake.log"

echo "[mpcgpu] step 2: host tests"
"$PY" -m pytest test/test_host.py -q -p no:cacheprovider 2>&1 | tee "$OUT/host_tests.log" | tail -n 3 \
    || echo "[mpcgpu] host tests: failures above"

echo "[mpcgpu] step 3: figure-eight demos, horizon 64"
for backend in pcg qdldl; do
    exe=$(build "$backend" 64 correctness)
    "${RUN[@]}" "$exe" examples/trajfiles/0_0 "$OUT/fig8/$backend" | tee "$OUT/fig8/$backend.log"
done

echo "[mpcgpu] step 4: pick-and-place task"
for n in $KNOTS; do
    for backend in pcg qdldl; do
        exe=$(build "icra-$backend" "$n" correctness)
        dir=$OUT/icra/correctness/$backend-N$n
        "${RUN[@]}" "$exe" --out "$dir" --trials 2 | tee "$dir.log" || echo "[mpcgpu] $backend N=$n: exit status $?"
        "$PY" tools/icra_report.py "$dir" | tee -a "$dir.log" || true
        if [[ "$TIMING" == "1" ]]; then
            exe=$(build "icra-$backend" "$n" timing)
            dir=$OUT/icra/timing/$backend-N$n
            # Exit status 3 means that the trials differ. Timing builds stop on the wall clock, so they can differ.
            "${RUN[@]}" "$exe" --out "$dir" --trials "$TRIALS" | tee "$dir.log" || echo "[mpcgpu] $backend N=$n timing: exit status $?"
        fi
    done
done

echo "[mpcgpu] step 5: one Schur system of the task, horizon 64, linear solve 3000"
exe=$(build icra-pcg 64 correctness "-DDUMP_KKT -DDUMP_KKT_AT_SOLVE=3000" "$M/build/correctness/dump-icra-pcg-14x64-float.exe")
"${RUN[@]}" MPCGPU_DUMP_DIR="$OUT/dump/N64" "$exe" --out "$OUT/dump/N64/run" > "$OUT/dump/N64/run.log" \
    || echo "[mpcgpu] dump: the run failed"
ls "$OUT/dump/N64" | tr '\n' ' '; echo

if [[ "$GATES" == "1" ]]; then
    echo "[mpcgpu] step 6: upstream GPU gates"
    ARCH=$ARCH NVCC=$NVCC PYTHON=$PY "${RUN[@]}" tools/run_gates.sh -p no:cacheprovider 2>&1 | tee "$OUT/gates.log" | tail -n 15 \
        || echo "[mpcgpu] gates: failures above"
fi
echo "[mpcgpu] done: $OUT"
