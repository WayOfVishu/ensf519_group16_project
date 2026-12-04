#!/bin/bash
# DistilBERT smoke run: 1 epoch on 10% of the training split, to time an epoch.
# Submit from the project root:
#   sbatch slurm/smoke_distilbert.sbatch
# Then read the epoch time in notebook 03, section 6.
#SBATCH --job-name=el-smoke
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=2      # TALC gpulimit QOS: at most 2 CPUs per user
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x-%j.out

set -eo pipefail
module load python/3.14.6
module load cuda/12.6.2
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation between training and eval

echo "Job $SLURM_JOB_ID on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m entrylevel.run configs/distilbert_smoke.yaml --notes "smoke: 1 epoch on 10%"
