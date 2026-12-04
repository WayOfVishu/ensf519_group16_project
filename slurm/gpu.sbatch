#!/bin/bash
# Any run on a TALC GPU. Submit from the project root (the log path is relative to it):
#   sbatch -J distilbert-s0 slurm/gpu.sbatch configs/distilbert.yaml --seed 0 --final
#   sbatch -J bilstm --time=03:00:00 slurm/gpu.sbatch configs/bilstm.yaml --final
# Everything after the script name goes to `python -m entrylevel.run`.
#SBATCH --job-name=el-gpu
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=2      # TALC gpulimit QOS: at most 2 CPUs per user
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%j.out

set -eo pipefail
module load python/3.14.6
module load cuda/12.6.2
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HUB_OFFLINE=1   # compute nodes use the cached model; download it once on the login node
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation between training and eval

echo "Job $SLURM_JOB_ID on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m entrylevel.run "$@"
