#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=kaggle_imitation
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Proof of the Kaggle notebooks of imitation_learning/kaggle/ on a cluster GPU (imitation_learning/kaggle/README.md).
# Submit from the repository root:
#
#   sbatch slurms/kaggle_imitation.sh                                   # steps: vla notebooks
#   sbatch --export=ALL,STEPS=record slurms/kaggle_imitation.sh         # record the samples again
#   sbatch --export=ALL,STEPS=vla,HELDOUT_TASKS=Dispense,FLOAT32=1 slurms/kaggle_imitation.sh
#
# Steps (variable STEPS, in this order):
#   record     record_vla_samples.py: 8 held-out frames of each task with the actions of our checkpoint -> $SAMPLES
#   vla        compvla_hub_check.py on a folder with the layout of the model repository, with a GPU memory cap:
#              mode samples for each task of TASKS, mode heldout for each task of HELDOUT_TASKS
#   card       the loading code of the model card (card_snippet.py), with the local folder in place of the download
#   notebooks  both notebooks, top to bottom, each in an empty folder
#
# Variables:
#   STEPS          default "vla notebooks". Also: record, card, control
#   TASKS          default "Dispense Erase Pivot PnP"
#   HELDOUT_TASKS  tasks for the full held-out test. Default "Dispense". Empty: no held-out test.
#   CAP_GB         GPU memory that PyTorch gets, as on a 16 GB card. Default 15. 0: no cap.
#   FLOAT32        1 also tries the first task in float32, to show whether it fits the cap. Default 0.
#   NB_MODE        mode of the VLA notebook: demo (default) or heldout
#   NOTEBOOKS      default "bc_dagger_compounding_error compvla_hub_inference"
#   AS_USERS       default "user": each notebook runs once. "user root": a second run with USER=root LOGNAME=root,
#                  as on Kaggle, in its own folder notebook_<name>_<job>_root
#   COMPVLA_HOME   venv, data sets and training runs of integrations/compvla/. Default $IMV_DATA/compvla
#   STAGED         staged model repository without weights. Default $IMV_DATA/hf_staging/compvla-pi0-finetune
#   SAMPLES        folder of the samples files. Default $IMV_DATA/hf_staging/compvla-pi0-finetune-samples/samples
#   RUNS           folder for the results. Default $IMV_DATA/kaggle_staging/_proof/imitation
# Outputs: $RUNS/vla_<job>/*.json, $RUNS/notebook_<name>_<job>/, $SAMPLES/{<Task>_heldout_samples.npz, record_report.json}
# Needs: the CompVLA venv with the tokenizer cache (step record only), the pixi environment pora (step notebooks).
# The job makes no request to the Hub: the notebook reads the local folders through the same code path.

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
STEPS=${STEPS:-vla notebooks}
TASKS=${TASKS:-Dispense Erase Pivot PnP}
HELDOUT_TASKS=${HELDOUT_TASKS-Dispense}
CAP_GB=${CAP_GB:-15}
FLOAT32=${FLOAT32:-0}
NB_MODE=${NB_MODE:-demo}
NOTEBOOKS=${NOTEBOOKS:-bc_dagger_compounding_error compvla_hub_inference}
AS_USERS=${AS_USERS:-user}
COMPVLA_HOME=${COMPVLA_HOME:-$IMV_DATA/compvla}
STAGED=${STAGED:-$IMV_DATA/hf_staging/compvla-pi0-finetune}
SAMPLES=${SAMPLES:-$IMV_DATA/hf_staging/compvla-pi0-finetune-samples/samples}
RUNS=${RUNS:-$IMV_DATA/kaggle_staging/_proof/imitation}
JOB=${SLURM_JOB_ID:-local}
PY=$COMPVLA_HOME/venv/bin/python
KAGGLE=$REPO/imitation_learning/kaggle
THREADS=${SLURM_CPUS_PER_TASK:-8}
WORKERS=$(( THREADS > 6 ? 6 : THREADS ))

export HF_HOME=$COMPVLA_HOME/hf_home HF_LEROBOT_HOME=$COMPVLA_HOME/hf_home/lerobot
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS MPLBACKEND=Agg
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_kaggle_imitation
cd "$REPO"
CAP=()
if [[ "$CAP_GB" != "0" ]]; then CAP=(--cap-gb "$CAP_GB"); fi
echo "[kaggle_imitation] job $JOB, steps: $STEPS, GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"

# A folder with the layout of the model repository: the staged files of each task, the weights and the samples.
LAYOUT=$RUNS/hub_layout
layout() {
  mkdir -p "$LAYOUT"
  for task in Dispense Erase Pivot PnP; do
    mkdir -p "$LAYOUT/$task"
    ln -sf "$STAGED/$task"/* "$LAYOUT/$task/"
    ln -sf "$COMPVLA_HOME/train_results/full/$task/checkpoints/100000/pretrained_model/model.safetensors" "$LAYOUT/$task/"
  done
  ln -sfn "$SAMPLES" "$LAYOUT/samples"
}

for step in $STEPS; do
  SECONDS=0
  case $step in
    record)
      "$PY" "$KAGGLE/record_vla_samples.py" --out "$SAMPLES" --home "$COMPVLA_HOME"
      ;;
    vla)
      layout
      OUT=$RUNS/vla_$JOB
      mkdir -p "$OUT"
      for task in $TASKS; do
        "$PY" "$KAGGLE/compvla_hub_check.py" --task "$task" --source "$LAYOUT" "${CAP[@]}" --out "$OUT/${task}_samples.json"
      done
      if [[ "$FLOAT32" == "1" ]]; then
        first=${TASKS%% *}
        "$PY" "$KAGGLE/compvla_hub_check.py" --task "$first" --source "$LAYOUT" "${CAP[@]}" --dtype float32 \
          --out "$OUT/${first}_samples_float32.json"
      fi
      for task in $HELDOUT_TASKS; do
        "$PY" "$KAGGLE/compvla_hub_check.py" --task "$task" --mode heldout --source "$LAYOUT" \
          --data "$COMPVLA_HOME/datasets/lerobot_heldout" --workers "$WORKERS" "${CAP[@]}" --out "$OUT/${task}_heldout.json"
      done
      ;;
    control)
      # Negative control: the samples of Dispense with the weights of the Erase policy. The check must fail.
      layout
      WRONG=$RUNS/control_layout
      rm -rf "$WRONG"
      mkdir -p "$WRONG/Dispense" "$RUNS/control_$JOB"
      ln -s "$LAYOUT/Erase"/* "$WRONG/Dispense/"
      ln -sfn "$SAMPLES" "$WRONG/samples"
      CONTROL=$RUNS/control_$JOB/Dispense_samples_with_erase_weights.json
      "$PY" "$KAGGLE/compvla_hub_check.py" --task Dispense --source "$WRONG" "${CAP[@]}" --out "$CONTROL" >/dev/null
      "$PY" - "$CONTROL" <<'PYEOF'
import json
import sys

result = json.load(open(sys.argv[1]))
difference = result["difference_to_reference"]
print(f"[kaggle_imitation] control: test passed {result['pass']}, mean difference {difference['mean']:.3f}, "
      f"numbers over {result['tolerance']['large']}: {100 * difference['share_over_large']:.1f} %")
sys.exit(1 if result["pass"] else 0)  # the check must reject the weights of another policy
PYEOF
      ;;
    card)
      # The loading code of the model card, with the download replaced by the local folder.
      layout
      ( cd "$REPO/third_party/CompVLA" && "$PY" - "$KAGGLE/card_snippet.py" "$LAYOUT" <<'PYEOF'
import sys
import huggingface_hub

huggingface_hub.snapshot_download = lambda *args, **kwargs: sys.argv[2]
sys.path.insert(0, ".")
exec(compile(open(sys.argv[1]).read(), "card_snippet.py", "exec"))
PYEOF
      ) 2>&1 | grep -E "chunk \(|Error|error" | sed 's/^/[kaggle_imitation] card snippet: /'
      ;;
    notebooks)
      layout
      for who in $AS_USERS; do
        for name in $NOTEBOOKS; do
          RUN_DIR=$RUNS/notebook_${name}_$JOB
          IDENTITY=()
          if [[ "$who" == "root" ]]; then RUN_DIR=${RUN_DIR}_root; IDENTITY=(USER=root LOGNAME=root); fi
          mkdir -p "$RUN_DIR"
          cp "$KAGGLE/$name.ipynb" "$RUN_DIR/"
          start=$SECONDS
          (
            cd "$RUN_DIR"
            env -u PYTHONPATH "${IDENTITY[@]}" COMPVLA_PYTHON="$PY" COMPVLA_CODE="$REPO/third_party/CompVLA" \
              COMPVLA_SOURCE="$LAYOUT" COMPVLA_DATA="$COMPVLA_HOME/datasets/lerobot_heldout" COMPVLA_MODE="$NB_MODE" \
              COMPVLA_CAP_GB="$CAP_GB" COMPVLA_WORKERS="$WORKERS" \
              pixi run --manifest-path "$REPO/pixi.toml" --frozen -e pora jupyter nbconvert --to notebook --execute \
              "$name.ipynb" --output "$name.run.ipynb" --ExecutePreprocessor.timeout=5400
          )
          echo "[kaggle_imitation] notebook $name as $who: $((SECONDS - start)) s, in $RUN_DIR"
        done
      done
      ;;
    *)
      echo "[kaggle_imitation] unknown step: $step" >&2
      exit 2
      ;;
  esac
  echo "[kaggle_imitation] step $step: $SECONDS s"
done
echo "[kaggle_imitation] done"
