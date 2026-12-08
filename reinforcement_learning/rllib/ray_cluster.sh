# Ray cluster inside a Slurm job (ours). Source it from a Slurm script of this lesson:
#   source reinforcement_learning/rllib/ray_cluster.sh
#   rllib_setup RUN_DIR          # environment variables, Ray head on this node, workers on the other nodes
#   rllib_monitor RUN_DIR        # nvidia-smi and CPU samples every 30 s into RUN_DIR
#   ... drivers: python -m reinforcement_learning.rllib.train --ray-address auto ...
#   rllib_teardown               # stops the samplers and Ray (also runs on exit)
#
# One Ray head per job: the first node of the allocation. With --nodes=N > 1, `srun` starts one Ray worker on
# each other node (`ray start --address HEAD:PORT --block`). Each node offers all of its cores and GPUs to Ray.
# Settings: RLLIB_ROOT (default $IMV_DATA/rllib), RAY_PORT (6379), RAY_METRICS_PORT (8090), RAY_DASHBOARD_PORT (8265).

RLLIB_ROOT=${RLLIB_ROOT:-$IMV_DATA/rllib}
RLLIB_PY=$RLLIB_ROOT/venv/bin/python
RLLIB_RAY=$RLLIB_ROOT/venv/bin/ray
RAY_PORT=${RAY_PORT:-6379}
RAY_METRICS_PORT=${RAY_METRICS_PORT:-8090}
RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-8265}
_RLLIB_PIDS=()

rllib_log() { echo "[rllib] $(date +%H:%M:%S) $*"; }
# The cores of this node for this job. GNU nproc obeys OMP_NUM_THREADS, and rllib_env sets it to 1.
rllib_ncpu() { env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc; }

rllib_env() {
    unset PYTHONPATH
    export PYTHONPATH=$REPO PYTHONNOUSERSITE=1
    # No usage statistics to the Ray developers (on by default for `ray start`, usage_lib.py of Ray 2.61.0).
    export RAY_USAGE_STATS_ENABLED=0
    # One BLAS and torch thread for each process: up to 128 env runners share one node.
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    # The same CPU code path for torch on every CPU type (the SO-101 task, see vla/nemotron_vla/so101_sim.py).
    export MKL_CBWR=COMPATIBLE ATEN_CPU_CAPABILITY=default
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
    # A short temp folder: Ray's Unix socket paths must stay below about 100 bytes.
    export RAY_TMP=/tmp/ray_${SLURM_JOB_ID:-$$}
}

rllib_setup() {  # RUN_DIR
    local run=$1
    rllib_env
    mkdir -p "$run" || return 1
    [[ -x $RLLIB_PY ]] || { echo "[rllib] no environment: bash reinforcement_learning/rllib/install_env.sh" >&2; return 1; }
    RAY_HEAD_IP=$(hostname -I | awk '{print $1}')
    export RAY_ADDRESS=$RAY_HEAD_IP:$RAY_PORT
    local ncpu ngpu
    ncpu=$(rllib_ncpu)
    ngpu=$(nvidia-smi -L 2>/dev/null | wc -l)
    rllib_log "head: $ncpu cores, $ngpu GPUs, Ray $($RLLIB_PY -c 'import ray; print(ray.__version__)')"
    "$RLLIB_RAY" start --head --node-ip-address="$RAY_HEAD_IP" --port="$RAY_PORT" --num-cpus="$ncpu" \
        --num-gpus="$ngpu" --temp-dir="$RAY_TMP" --metrics-export-port="$RAY_METRICS_PORT" \
        --include-dashboard=true --dashboard-host=127.0.0.1 --dashboard-port="$RAY_DASHBOARD_PORT" \
        --disable-usage-stats > "$run/ray_head.log" 2>&1 || { tail -20 "$run/ray_head.log" >&2; return 1; }
    trap rllib_teardown EXIT
    local nnodes=${SLURM_JOB_NUM_NODES:-1}
    if (( nnodes > 1 )); then
        rllib_log "workers on $((nnodes - 1)) more nodes"
        # One task on each node except the head node. --overlap: the batch step keeps running beside it.
        srun --overlap --nodes=$((nnodes - 1)) --ntasks=$((nnodes - 1)) --ntasks-per-node=1 \
            --exclude="$(hostname -s)" bash -c "
                export PYTHONNOUSERSITE=1 RAY_USAGE_STATS_ENABLED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
                export MKL_CBWR=COMPATIBLE ATEN_CPU_CAPABILITY=default PYTHONPATH=$REPO
                exec $RLLIB_RAY start --address=$RAY_ADDRESS --num-cpus=\$(env -u OMP_NUM_THREADS nproc) \
                    --num-gpus=\$(nvidia-smi -L 2>/dev/null | wc -l) --temp-dir=$RAY_TMP \
                    --metrics-export-port=$RAY_METRICS_PORT --disable-usage-stats --block" \
            > "$run/ray_workers.log" 2>&1 &
        _RLLIB_PIDS+=($!)
        local want=$nnodes have=0
        for _ in $(seq 120); do
            have=$("$RLLIB_PY" -c "import ray; ray.init(address='auto', logging_level='ERROR'); \
print(sum(1 for n in ray.nodes() if n['Alive']))" 2>/dev/null | tail -1)
            [[ $have == "$want" ]] && break
            sleep 5
        done
        rllib_log "nodes alive: $have of $want"
    fi
    "$RLLIB_RAY" status --address="$RAY_ADDRESS" > "$run/ray_status_start.txt" 2>&1
}

rllib_monitor() {  # RUN_DIR: GPU and CPU samples every 30 s (the owner's rule for every GPU job)
    local run=$1
    if command -v nvidia-smi > /dev/null 2>&1; then
        nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 >> "$run/nvidia_smi.csv" &
        _RLLIB_PIDS+=($!)
    fi
    "$RLLIB_PY" -m reinforcement_learning.rllib.sysmon --out "$run/cpu_use.csv" --every 30 &
    _RLLIB_PIDS+=($!)
}

rllib_teardown() {
    "$RLLIB_RAY" status --address="${RAY_ADDRESS:-}" > "${RLLIB_RUN:-.}/ray_status_end.txt" 2>&1 || true
    for p in "${_RLLIB_PIDS[@]}"; do kill "$p" 2> /dev/null; done
    # `ray stop` ends every Ray process of this user on this node. A Slurm batch job owns its whole node, so
    # these are the processes of this job (jobs of this lesson are named rllib_*). Never on a shared machine.
    if [[ ${SLURM_JOB_NAME:-} == rllib_* ]]; then "$RLLIB_RAY" stop --force > /dev/null 2>&1 || true; fi
    rm -rf "$RAY_TMP"
    _RLLIB_PIDS=()
}
