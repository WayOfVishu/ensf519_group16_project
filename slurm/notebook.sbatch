#!/bin/bash
# Execute a notebook in place on a TALC GPU, skipping the code cells whose indices (in nb.cells) follow
# the notebook name. Skipped cells keep the outputs they already have. Submit from the project root:
#   sbatch -J nb05 slurm/notebook.sbatch 05_rq2_cleanlab.ipynb 7 19 21
# (05: 7 starts a new OOF run, 19 would redraw the judged hand-check sample, 21 needs the judged sheets.)
#SBATCH --job-name=el-notebook
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=2      # TALC gpulimit QOS: at most 2 CPUs per user
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x-%j.out

set -eo pipefail
module load python/3.14.6
module load cuda/12.6.2
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HUB_OFFLINE=1   # compute nodes use the cached model; download it once on the login node

echo "Job $SLURM_JOB_ID on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python - "$@" <<'EOF'
import sys
import time

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

path, skip = sys.argv[1], {int(i) for i in sys.argv[2:]}
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, kernel_name="python3", timeout=None, resources={"metadata": {"path": "."}})
failed = False
with client.setup_kernel():
    for index, cell in enumerate(nb.cells):
        if cell.cell_type != "code" or index in skip:
            continue
        start = time.time()
        try:
            client.execute_cell(cell, index)
        except CellExecutionError as error:
            print(f"[{index}] FAILED: {str(error).strip().splitlines()[-1]}", flush=True)
            failed = True
        nbformat.write(nb, path)  # save after every cell, so a crash keeps what finished
        if failed:
            break
        print(f"[{index}] {time.time() - start:.1f}s", flush=True)
print(f"Done: {path}, {'FAILED' if failed else 'ok'}", flush=True)
sys.exit(1 if failed else 0)
EOF
