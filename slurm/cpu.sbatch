#!/bin/bash
# Any run on a TALC CPU node (the baseline and the RQ2 baseline OOF). Submit from the project root:
#   sbatch -J baseline slurm/cpu.sbatch configs/baseline.yaml --final
#   sbatch -J rq2-baseline slurm/cpu.sbatch configs/rq2_oof_baseline.yaml
# Everything after the script name goes to `python -m entrylevel.run`.
#SBATCH --job-name=el-cpu
#SBATCH --partition=cpu16
#SBATCH --cpus-per-task=4
# TF-IDF bigrams count every word pair before pruning, hence 16G; lower it if the queue rejects it.
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x-%j.out

set -eo pipefail
module load python/3.14.6
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate

echo "Job $SLURM_JOB_ID on $(hostname), $(date)"
python -m entrylevel.run "$@"
