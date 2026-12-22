#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --job-name=pipeline_k8s
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# A Kubernetes cluster inside one Slurm job (integrations/pipeline_k8s/README.md). Submit from the repository root:
#
#   tools/submit.sh slurms/pipeline_k8s.sh                  # every experiment
#   tools/submit.sh slurms/pipeline_k8s.sh node node node   # chosen experiments, a new cluster for each
#
# One node with 64 cores or more gives four Kubernetes nodes of 16 cores. For a smaller machine:
#   tools/submit.sh --export=ALL,WORKERS=2,CPUS_PER_NODE=8 slurms/pipeline_k8s.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
# In 2 of 5 jobs, one process of the lab got a SIGTERM from outside about 12 s after the start of the job.
sleep 30
for experiment in "${@:-all}"; do
  bash integrations/pipeline_k8s/demo.sh "$experiment"
done
