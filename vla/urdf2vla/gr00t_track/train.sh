#!/usr/bin/env bash
# Fine-tune GR00T N1.7 on a urdf2vla dataset with every GPU of one node, then run upstream's release_check.
#
# The recipe is upstream train_vla (src/urdf2vla/gr00t/train.py): base nvidia/GR00T-N1.7-DROID, embodiment
# new_embodiment, the vision-language model frozen (--no-tune-llm --no-tune-visual), the projector and the
# flow-matching action head trained. Upstream ran it on one L40S: batch 32, 10,000 steps (320,000 samples).
# Here the batch per GPU comes from a probe: all GPUs run 15 steps for each candidate batch, and the script takes the
# largest batch whose peak memory stays under TARGET_MEM_FRAC of the GPU. The number of steps keeps SAMPLES fixed.
#
#   bash vla/urdf2vla/gr00t_track/train.sh             # normally from slurms/urdf2vla_gr00t_train.sh
#
# Variables (all optional):
#   DATASET          LeRobot v2.1 folder with urdf2vla_modality_*.py   (default: the upstream Franka dataset)
#   BASE_REPO        Hugging Face id of the base model                  (default nvidia/GR00T-N1.7-DROID)
#   RUN              run folder under $URDF2VLA_DATA/runs               (default franka_<date>)
#   SAMPLES          training samples in total                          (default 640000 = 2x upstream)
#   PER_GPU_BATCH    skip the probe and use this batch per GPU
#   PROBE_BATCHES    candidate batches for each GPU, smallest first      (default "448 512 576")
#   WORKERS          data loader processes per GPU (video decoding)     (default 12)
#   STAGE_SHM        1: copy the dataset to /dev/shm first              (default 1)
#   TARGET_MEM_FRAC  memory limit for the choice                        (default 0.80)
#   MIN_MEM_FRAC     a choice under this fraction stops the script      (default 0.70)
#   LR               learning rate                                      (default 1e-4, as upstream)
#   RELEASE_ONLY     1: no training; release_check and the summary for the checkpoints of RUN
set -euo pipefail
REPO=${REPO:-$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)}
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
D=${URDF2VLA_DATA:-$IMV_DATA/urdf2vla}
DATASET=${DATASET:-$D/datasets/franka_pickplace_08294ab}
BASE_REPO=${BASE_REPO:-nvidia/GR00T-N1.7-DROID}
RUN=${RUN:-franka_$(date +%Y%m%d_%H%M)}
SAMPLES=${SAMPLES:-640000}
# H200 141 GB, 4 GPUs (DeepSpeed ZeRO-2), 50 Franka demos: batch 256 peaks at 75.4 GB (job 26192402),
# batch 288 at 69.5 GB (job 26192485)
PROBE_BATCHES=${PROBE_BATCHES:-448 512 576}
# 12 workers on the network file system (job 26192402) and 24 workers with the dataset in memory (job 26192485)
# both gave about 510 samples/s, and no worker waited for a shard after the start: the data is not the limit.
# Each of the 24 workers held about 10 GB of host memory; 12 workers leave memory for larger datasets.
WORKERS=${WORKERS:-12}
STAGE_SHM=${STAGE_SHM:-1}
TARGET_MEM_FRAC=${TARGET_MEM_FRAC:-0.80}
MIN_MEM_FRAC=${MIN_MEM_FRAC:-0.70}
LR=${LR:-1e-4}
OUT=$D/runs/$RUN
PY=$D/gr00t_venv/bin/python
GR00T=$D/external/Isaac-GR00T
FINETUNE=$GR00T/gr00t/experiment/launch_finetune.py
tag="[urdf2vla_gr00t_train]"
mkdir -p "$OUT"

export HF_HOME=$D/hf_home TOKENIZERS_PARALLELISM=false
# The weights are local, but transformers 4.57 asks the Hub for model_info of the backbone when it loads the tokenizer
# (_patch_mistral_regex), also with HF_HUB_OFFLINE=1, where it fails. Cosmos-Reason2-2B is gated: give the token.
if [[ -z ${HF_TOKEN:-} && -f $HOME/.config/hf/token.env ]]; then set -a; source "$HOME/.config/hf/token.env"; set +a; fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID              # CUDA index = nvidia-smi index (the probe reads nvidia-smi)
export LD_LIBRARY_PATH=$D/ffmpeg7/.pixi/envs/default/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}  # torchcodec needs FFmpeg 4-7
export PYTHONPATH=$GR00T${PYTHONPATH:+:$PYTHONPATH}
NGPU=$(nvidia-smi -L | wc -l)
if [[ $STAGE_SHM == 1 ]]; then
    SHM=/dev/shm/urdf2vla_${SLURM_JOB_ID:-$$}
    trap 'rm -rf "$SHM"' EXIT
    mkdir -p "$SHM" && cp -rL "$DATASET" "$SHM/" && DATASET=$SHM/$(basename "$DATASET")
    echo "$tag dataset staged in memory: $(du -sh "$DATASET" | cut -f1)"
fi
MOD=$(ls "$DATASET"/urdf2vla_modality_*.py | head -n 1)
BASE=$("$PY" -c "from huggingface_hub import snapshot_download as s; print(s('$BASE_REPO', local_files_only=True))")
echo "$tag run=$OUT gpus=$NGPU dataset=$DATASET base=$BASE_REPO modality=$(basename "$MOD")"

common=(--base-model-path "$BASE" --dataset-path "$DATASET" --embodiment-tag new_embodiment
        --modality-config-path "$MOD" --no-tune-llm --no-tune-visual --tune-projector --tune-diffusion-model
        --learning-rate "$LR")

if [[ ${RELEASE_ONLY:-0} == 1 ]]; then
    echo "$tag RELEASE_ONLY: checks of the checkpoints of $OUT"
elif [[ -z ${PER_GPU_BATCH:-} ]]; then
    # Probe: the real set-up (all GPUs, torchrun) trains 15 steps for each candidate batch, smallest first;
    # nvidia-smi samples the memory every second. A single-GPU probe misleads: with 4 GPUs the optimizer state is
    # split over the GPUs (batch 288: 114 GB alone in job 26192485, 69 GB each in the 4-GPU run of the same job).
    read -r -a cand <<< "$PROBE_BATCHES"
    : > "$OUT/probe_mem.csv"
    for b in "${cand[@]}"; do
        nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -l 1 \
            | sed -u "s/^/$b, /" >> "$OUT/probe_mem.csv" &
        smi=$!
        "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" "$FINETUNE" "${common[@]}" \
            --output-dir "$OUT/probe_b$b" --num-gpus "$NGPU" --global-batch-size $((b * NGPU)) --max-steps 15 \
            --save-steps 100000 --dataloader-num-workers "$WORKERS" > "$OUT/probe_b$b.log" 2>&1
        code=$?
        kill "$smi" 2>/dev/null; pkill -P "$smi" 2>/dev/null || true
        echo "$tag probe batch $b: exit $code"
        ((code == 0)) || break   # a larger batch cannot fit either
    done
    PER_GPU_BATCH=$("$PY" - "$OUT/probe_mem.csv" "$TARGET_MEM_FRAC" "$PROBE_BATCHES" "$OUT" "$MIN_MEM_FRAC" <<'EOF'
import json, sys
from pathlib import Path
csv, frac, cand, out = sys.argv[1], float(sys.argv[2]), [int(x) for x in sys.argv[3].split()], Path(sys.argv[4])
min_frac = float(sys.argv[5])
peak, total = {}, {}  # (batch, gpu) -> MiB
for line in open(csv):
    f = [x.strip() for x in line.split(",")]
    if len(f) != 4 or not all(x.isdigit() for x in f):
        continue
    b, i, used, tot = (int(x) for x in f)
    peak[b, i] = max(peak.get((b, i), 0), used)
    total[b, i] = tot
rows = []
for b in cand:
    gpus = [i for (bb, i) in peak if bb == b]
    log = out / f"probe_b{b}.log"
    if not gpus or not log.exists():
        continue
    text = log.read_text(errors="replace")
    ok = "Traceback" not in text and "out of memory" not in text
    worst = max(gpus, key=lambda i: peak[b, i] / total[b, i])
    sps = [float(x) for x in __import__("re").findall(r"train_samples_per_second': ([0-9.]+)", text)]
    rows.append({"batch": b, "peak_mib": peak[b, worst], "total_mib": total[b, worst],
                 "frac": round(peak[b, worst] / total[b, worst], 3), "ran": ok, "samples_per_s": sps[-1] if sps else None})
good = [r for r in rows if r["ran"] and r["frac"] <= frac]
best = max(good, key=lambda r: r["batch"]) if good else None
# 0: no candidate ran under the limit; -1: the best candidate leaves more than 1 - MIN_MEM_FRAC of the GPU unused
choice = 0 if best is None else (best["batch"] if best["frac"] >= min_frac else -1)
(out / "probe.json").write_text(json.dumps({"target_frac": frac, "min_frac": min_frac, "rows": rows, "choice": choice},
                                           indent=1) + "\n")
print(choice)
EOF
)
    echo "$tag probe: $(tr -d '\n ' < "$OUT/probe.json")"
    if [[ $PER_GPU_BATCH == 0 ]]; then echo "$tag no probe ran under the limit: see $OUT/probe_b*.log" >&2; exit 2; fi
    if [[ $PER_GPU_BATCH == -1 ]]; then echo "$tag all probes under MIN_MEM_FRAC: raise PROBE_BATCHES" >&2; exit 2; fi
    # each probe saves its final weights (trainer.save_model); only the logs and the memory numbers matter
    find "$OUT" -path "*/probe_b*" \( -name "*.safetensors" -o -name "*.pt" -o -name "*.bin" \) -delete
fi

if [[ ${RELEASE_ONLY:-0} != 1 ]]; then
GLOBAL=$((PER_GPU_BATCH * NGPU))
STEPS=$(( (SAMPLES + GLOBAL - 1) / GLOBAL ))
SAVE=$(( (STEPS + 3) / 4 ))
echo "$tag train: per_gpu_batch=$PER_GPU_BATCH global=$GLOBAL steps=$STEPS save_every=$SAVE lr=$LR"
cat > "$OUT/train_args.json" <<EOF
{"dataset": "$(basename "$DATASET")", "base": "$BASE_REPO", "gpus": $NGPU, "per_gpu_batch": $PER_GPU_BATCH,
 "global_batch": $GLOBAL, "steps": $STEPS, "samples": $SAMPLES, "save_steps": $SAVE, "lr": "$LR", "workers_per_gpu": $WORKERS,
 "upstream_recipe": {"gpus": 1, "global_batch": 32, "steps": 10000, "samples": 320000, "lr": "1e-4"}}
EOF
start=$(date +%s)
date "+%Y/%m/%d %H:%M:%S" > "$OUT/train_window.txt"   # GPU numbers of summarize_train.py
"$PY" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" "$FINETUNE" "${common[@]}" \
    --output-dir "$OUT/checkpoints" --num-gpus "$NGPU" --global-batch-size "$GLOBAL" --max-steps "$STEPS" \
    --save-steps "$SAVE" --save-total-limit 4 --dataloader-num-workers "$WORKERS"
echo "$tag training took $(( $(date +%s) - start )) s"
date "+%Y/%m/%d %H:%M:%S" >> "$OUT/train_window.txt"
fi

# upstream's check before any simulation: does the model open the gripper where the demonstrations open it?
# one checkpoint for each GPU at a time
g=0
for ck in "$OUT"/checkpoints/checkpoint-*; do
    [[ -f $ck/config.json ]] || continue
    CUDA_VISIBLE_DEVICES=$g "$PY" "$REPO/vla/urdf2vla/gr00t_track/release_check.py" --checkpoint "$ck" --dataset "$DATASET" \
        --out "$OUT/release_check_$(basename "$ck").json" > "$OUT/release_check_$(basename "$ck").log" 2>&1 &
    g=$(( (g + 1) % NGPU )); ((g == 0)) && wait
done
wait
"$PY" "$REPO/vla/urdf2vla/gr00t_track/summarize_train.py" "$OUT" --out "$REPO/vla/urdf2vla/results/train_$RUN.json"
echo "$tag done"
