# ENSF 519 Project — Is It Really Entry-Level?

*Group 16: Nic Boilard, Teresa Lavoie, Vihang Shah*

We predict a job's seniority from its posting description alone (title removed, level words masked), and we measure how often the requirements text contradicts the recruiter's label.

- **RQ1:** predict 4 classes (Internship/Entry, Associate, Mid-Senior, Director+) with a TF-IDF + logistic regression baseline, Model A (BiLSTM + attention, from scratch), and Model B (DistilBERT, 512-token chunks averaged). The main metric is macro-F1 on the LinkedIn test set and on our hand-labelled set.
- **RQ2:** run cleanlab on 5-fold out-of-fold probabilities to estimate the share of mislabelled postings, then hand-check a sample.

The dates and rules below come from our execution plan (Nov 17), which also has the owners and the risks.

## Setup

**Option 1**: Local environment using `uv`

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. From this directory, create the virtual environment in `.venv/`:
   - with an NVIDIA GPU: `uv sync --extra cuda` (PyTorch for CUDA 12.6)
   - on Apple Silicon or without a GPU: `uv sync --extra cpu`
3. Start Jupyter from this directory and run the notebooks in order. The paths in the notebooks are relative to this directory.

**Option 2**: TALC

1. Clone the repo into your home directory and create the environment on the login node:

   ```bash
   ssh <your_IT_account_name>@talc.ucalgary.ca
   git clone https://github.com/WayOfVishu/ensf519_group16_project.git && cd ensf519_group16_project
   uv sync --extra cuda
   ```
2. Still on the login node, cache DistilBERT (the batch scripts run with `HF_HUB_OFFLINE=1`) and point the raw data at `/work`:

   ```bash
   .venv/bin/python -c "from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained('distilbert-base-uncased'); AutoModel.from_pretrained('distilbert-base-uncased')"
   export ENTRYLEVEL_RAW_DIR=/work/<your folder>/raw   # add this to ~/.bashrc
   ```
3. Interactive work (notebooks, the smoke test):

   ```bash
   salloc --partition=gpu --time=01:00:00 --gpus-per-node=1 --cpus-per-task=2 --mem=8G   # GPU jobs: at most 2 CPUs per user
   module load python/3.14.6
   module load cuda/12.6.2
   source .venv/bin/activate
   jupyter lab --no-browser --ip=0.0.0.0 --port=8888
   ```
4. Real runs go through `sbatch`, so that they survive a dropped SSH session and queue overnight. Always submit from the project root, because the log path `slurm/logs/` is relative to it:

   ```bash
   sbatch slurm/smoke_distilbert.sbatch                                         # time one epoch first
   sbatch -J distilbert-s0 slurm/gpu.sbatch configs/distilbert.yaml --seed 0 --final
   sbatch -J baseline slurm/cpu.sbatch configs/baseline.yaml --final
   squeue -u $USER
   ```

## Project structure

```
ensf519_group16_project/
├── 00_data_and_masking.ipynb         # Nic: download, coverage, merge, clean, mask, split, checks, T1
├── 01_baseline_and_leak_audit.ipynb  # Teresa: scoring, baseline, top features (F3)
├── 02_bilstm_attention.ipynb         # Teresa: Model A, attention plots
├── 03_distilbert.ipynb               # Vihang: Model B, smoke run, final runs
├── 04_hand_labelled_set.ipynb        # all: pick ~100 app postings, blind labels, Cohen's κ (T3)
├── 05_rq2_cleanlab.ipynb             # Vihang + Nic: OOF probabilities, cleanlab, F2, hand check (T4)
├── 06_results_and_figures.ipynb      # Teresa: every table and figure for the report
├── entrylevel/
│   ├── __init__.py
│   ├── data.py           # *load, merge labels, clean, split (save/load provided)
│   ├── masking.py        # *the one level-word list every model uses
│   ├── evaluate.py       # *macro-F1, per-class F1, confusion matrix, κ
│   ├── baseline.py       # *TF-IDF + logistic regression
│   ├── bilstm.py         # *Model A
│   ├── distilbert.py     # *Model B, with chunking
│   ├── cleanlab_rq2.py   # *k-fold OOF probabilities + find_label_issues
│   ├── run.py            # provided: one command per run; logs to results/runs.csv
│   └── utils.py          # provided: paths, seeds, configs, run logging, Kaggle download
├── configs/              # one YAML per run type: model, seed, hyperparameters, split version
├── slurm/                # sbatch scripts for TALC (logs/ is gitignored)
├── data/                 # gitignored except split ids; see data/README.md
├── outputs/              # gitignored: saved models and probability arrays, one folder per run
├── results/              # committed: runs.csv, runs/<run_id>.json, exhibit tables, rq2/
├── labelling/            # committed: labelling guide, final labels (ids only)
├── assets/               # figures for the report
├── report.md             # report draft (exported to PDF for D2L)
├── make_submission.py
├── make_submission.sh
├── pyproject.toml
└── uv.lock
```

Complete the files marked with a star (*). Each stub has a docstring that gives its inputs and outputs, and a notebook cell checks it. The provided parts (`run.py`, `utils.py`, and the save/load helpers) fix the file formats that we all share, so change them only with the group's agreement.

## Workflow and hand-offs

1. **Notebook 00** (by **Fri Nov 20**): freeze `data/splits/v1/`. Commit `split_ids.csv` and `meta.json`, and tell the group.
2. **Notebook 01**: the baseline doubles as the leak audit. If a level word slipped through, extend `LEVEL_TERMS` and re-freeze the splits as v2 (notebook 00, section 9) before the Nov 20 cut-off.
3. **Notebooks 02 and 03** train on the frozen split; **04** runs in parallel.
4. **Notebook 05** needs the baseline (and optionally a deep model).
5. **Notebook 06** builds the report's exhibits once the numbers are frozen (**Sun Nov 29**).

## Running and logging

Every run that counts goes through one command, from this directory:

```bash
python -m entrylevel.run configs/baseline.yaml            # dev run: scores validation only
python -m entrylevel.run configs/baseline.yaml --final    # also scores the LinkedIn test set and the hand-labelled set
python -m entrylevel.run configs/distilbert.yaml --seed 1 --final
python -m entrylevel.run configs/rq2_oof_baseline.yaml    # RQ2: k-fold OOF + cleanlab
python -m entrylevel.run --score-hand <run_id>            # add the hand-labelled score to a final run later
```

Each run saves its model to `outputs/<run_id>/`, appends one row to `results/runs.csv` (run id, model, config, seed, split version, val/test/hand macro-F1, wall time, git commit), and writes the full details (config, per-class F1, confusion matrices, training history) to `results/runs/<run_id>.json`.

### Reproducing the report

| Exhibit | Command or notebook |
| --- | --- |
| T1 | notebook 00 (writes `results/t1_class_counts.csv`) |
| T2, F1 | `python -m entrylevel.run configs/{baseline,bilstm,distilbert}.yaml --final` (seeds 0–2), then notebook 06 |
| T3 | notebook 04 (writes `results/kappa.json`), then notebook 06 |
| F2, T4 | `python -m entrylevel.run configs/rq2_oof_baseline.yaml`, then notebook 05 |
| F3 | notebook 01 (writes `results/f3_top_features_<version>.csv`) |

## Rules we agreed on

- Nobody changes the masking list or the splits after **Fri Nov 20** without telling the group. `save_splits()` refuses to overwrite a frozen split with a different one.
- Tune on validation only. Use `--final` once per final model, and never pick a checkpoint by its test score.
- `results/runs.csv` is append-only. On a merge conflict, keep both sides' rows.
- No raw Kaggle data or app postings in the repo or the submission (`make_submission.py` refuses any CSV with a text column).

## Data and licence

LinkedIn Job Postings (2023–24), [`arshkon/linkedin-job-postings`](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) on Kaggle (A. Koneru), about 124k postings. Download it with notebook 00, section 1.

- **Licence:** _TODO (notebook 00, section 1)_

The hand-labelled set is ~100 of the 344 postings collected by our job-search web app; only the posting text is used.

## Submission

The graded deliverable is the report PDF on D2L. Upload it by **Thu Dec 3** (deadline Fri Dec 4, 11:59 PM; 48-hour grace to Sun Dec 6). If the rubric also asks for code, create the ZIP from this directory:

- macOS/Linux: `sh make_submission.sh`
- Windows (PowerShell): `py make_submission.py`

Both create `ENSF519_Group16_project_submission.zip` with the code, notebooks, configs, results, and report, and no data.
