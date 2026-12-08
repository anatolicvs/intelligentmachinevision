# Example site file. Copy it to ~/.config/imv/site.sh (or set IMV_SITE to your copy) and adapt the values.
# tools/env.sh sources it. tools/submit.sh reads the Slurm values. Keep your real site file out of git.
#
# Load pixi when your cluster offers it as an environment module:
# module load pixi
#
# Folder for large data: datasets, checkpoints, Python environments (default ~/imv_data).
# export IMV_DATA=$HOME/imv_data
#
# Slurm logs written by tools/submit.sh (default logs/ in the repository, git-ignored).
# export IMV_LOGS=$HOME/imv_logs
#
# Slurm partitions and the GPU feature constraint. The names differ for each cluster: see "sinfo -o '%P %f'".
# This code needs GPUs with compute capability 8.0 or higher (for example A100, L40S, H100, H200).
# A GPU script names its class in a marker line "# imv-gpu: default|rtx|80gb"; tools/submit.sh maps the class here.
# export IMV_CPU_PARTITION=cpu
# export IMV_GPU_PARTITION=gpu
# export IMV_GPU_CONSTRAINT="a100|h100"            # class default
# export IMV_GPU_PARTITION_RTX=gpu                 # class rtx: RT cores for rendering (Isaac Sim)
# export IMV_GPU_CONSTRAINT_RTX="l40s|rtx6000"
# export IMV_GPU_CONSTRAINT_80GB="a100_80gb|h100"   # class 80gb: 80 GB of GPU memory
# export IMV_GPU_GRES="gpu:1"                      # when your cluster wants a GPU request
#
# Login host and node domain for the SSH tunnel helpers (viewers that run on a compute node).
# export CLUSTER_LOGIN=login.example.org
# export CLUSTER_USER=alice                # your user name on the login host, if it differs
# export CLUSTER_DOMAIN=example.org
