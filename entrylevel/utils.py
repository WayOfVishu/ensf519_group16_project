"""Provided helpers shared by every workstream: paths, seeds, devices, configs, and run logging.

Nothing here is a modelling decision, so this file is complete. Every run goes
through ``log_run()``, which appends one row to ``results/runs.csv`` and writes
the full details to ``results/runs/<run_id>.json``. That table becomes the
report's results table, so every number in the report should trace back to it.
"""

import csv
import json
import os
import random
import secrets
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
# On TALC, keep the Kaggle download outside the repo folder (e.g. in /work)
# and point ENTRYLEVEL_RAW_DIR at it.
RAW_DIR = Path(os.environ.get("ENTRYLEVEL_RAW_DIR", DATA_DIR / "raw"))
SPLITS_DIR = DATA_DIR / "splits"
HAND_LABELLED_DIR = DATA_DIR / "hand_labelled"
LABELLING_SHEETS_DIR = DATA_DIR / "labelling"  # sheets that contain posting text (gitignored)

CONFIGS_DIR = PROJECT_ROOT / "configs"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"  # checkpoints and probability arrays (gitignored)
RESULTS_DIR = PROJECT_ROOT / "results"  # runs.csv, per-run JSON, exhibit tables (committed)
RUNS_CSV = RESULTS_DIR / "runs.csv"
RUNS_JSON_DIR = RESULTS_DIR / "runs"
LABELLING_DIR = PROJECT_ROOT / "labelling"  # guide and final labels, ids only (committed)
ASSETS_DIR = PROJECT_ROOT / "assets"  # figures for the report

KAGGLE_DATASET = "arshkon/linkedin-job-postings"

RUNS_CSV_COLUMNS = [
    "run_id",
    "timestamp",
    "model",
    "task",
    "config",
    "seed",
    "split_version",
    "train_fraction",
    "val_macro_f1",
    "test_macro_f1",
    "hand_macro_f1",
    "wall_time_min",
    "git_commit",
    "notes",
]


def set_seed(seed):
    """Seed Python, NumPy, and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """Return the best available torch.device: CUDA (or ROCm), then MPS, then CPU."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path, **overrides):
    """Load a YAML run config.

    Keyword overrides that are not None replace config values, e.g.
    ``load_config("configs/distilbert.yaml", seed=1)``. The config's path,
    relative to the project root, is stored under ``config["config_path"]``.
    """
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    for key, value in overrides.items():
        if value is not None:
            config[key] = value
    try:
        config["config_path"] = path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        config["config_path"] = path.as_posix()
    return config


def new_run_id(name, seed):
    """Return a unique, sortable run id such as ``20261121-143005_distilbert_s0_3f9a``.

    The random suffix keeps two jobs that start in the same second apart.
    """
    return f"{datetime.now():%Y%m%d-%H%M%S}_{name}_s{seed}_{secrets.token_hex(2)}"


def run_dir_for(run_id):
    """Create and return ``outputs/<run_id>/`` for checkpoints and probability arrays."""
    path = OUTPUTS_DIR / run_id
    path.mkdir(parents=True, exist_ok=False)
    return path


def git_commit():
    """Return the short hash of HEAD, plus ``-dirty`` if code or configs have uncommitted changes."""
    try:
        commit = _git("rev-parse", "--short", "HEAD")
        dirty = _git("status", "--porcelain", "--untracked-files=no", "--", "entrylevel", "configs")
    except (OSError, subprocess.CalledProcessError):
        return ""
    return commit + ("-dirty" if dirty else "")


def log_run(row, details=None):
    """Append one row to results/runs.csv and write results/runs/<run_id>.json.

    args:
        row: dict with keys from RUNS_CSV_COLUMNS (missing keys are left blank)
        details: dict of anything else worth keeping (config, per-class F1,
                 confusion matrices, training history, ...)
    outputs:
        path of the JSON file
    """
    unknown = set(row) - set(RUNS_CSV_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown runs.csv columns: {sorted(unknown)}")
    RUNS_JSON_DIR.mkdir(parents=True, exist_ok=True)

    write_header = not RUNS_CSV.exists() or RUNS_CSV.stat().st_size == 0
    if not write_header:
        with open(RUNS_CSV, encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        if header != RUNS_CSV_COLUMNS:
            raise ValueError(f"{RUNS_CSV} has columns {header}, expected {RUNS_CSV_COLUMNS}")

    with open(RUNS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUNS_CSV_COLUMNS, lineterminator="\n")
        if write_header:
            writer.writeheader()
        writer.writerow({column: _csv_value(row.get(column)) for column in RUNS_CSV_COLUMNS})

    json_path = RUNS_JSON_DIR / f"{row['run_id']}.json"
    _write_json(json_path, {"row": row, **(details or {})})
    return json_path


def update_run(run_id, row_updates, scores=None):
    """Fill in columns of an existing run, e.g. its hand-labelled score once that set exists.

    args:
        run_id: the run to update
        row_updates: dict of runs.csv columns to set
        scores: dict merged into the "scores" entry of the run's JSON
    """
    import pandas as pd

    unknown = set(row_updates) - set(RUNS_CSV_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown runs.csv columns: {sorted(unknown)}")
    runs = pd.read_csv(RUNS_CSV, dtype=str, keep_default_na=False)
    match = runs["run_id"] == run_id
    if match.sum() != 1:
        raise KeyError(f"Expected one row for {run_id} in {RUNS_CSV}, found {match.sum()}")
    for column, value in row_updates.items():
        runs.loc[match, column] = str(_csv_value(value))
    runs.to_csv(RUNS_CSV, index=False, lineterminator="\n")

    details = load_run_details(run_id)
    details["row"].update(row_updates)
    details.setdefault("scores", {}).update(scores or {})
    _write_json(RUNS_JSON_DIR / f"{run_id}.json", details)


def load_runs():
    """Return results/runs.csv as a DataFrame."""
    import pandas as pd

    return pd.read_csv(RUNS_CSV)


def load_run_details(run_id):
    """Return the JSON details that log_run() wrote for a run."""
    with open(RUNS_JSON_DIR / f"{run_id}.json", encoding="utf-8") as f:
        return json.load(f)


class Timer:
    """Measure wall time: ``with Timer() as timer: ...`` then ``timer.minutes``."""

    def __enter__(self):
        self.start = time.perf_counter()
        self.minutes = None
        return self

    def __exit__(self, *exc_info):
        self.minutes = (time.perf_counter() - self.start) / 60
        return False


def download_linkedin(raw_dir=None):
    """Download LinkedIn Job Postings (2023–24) from Kaggle into ``<raw_dir>/linkedin/``.

    Uses kagglehub, which needs a Kaggle API token (``~/.kaggle/kaggle.json``,
    or the KAGGLE_USERNAME and KAGGLE_KEY environment variables). kagglehub
    keeps its own copy in ``~/.cache/kagglehub``; set KAGGLEHUB_CACHE to move
    it if your home quota is small, or delete it after the copy.

    outputs:
        path of the folder that holds postings.csv
    """
    import kagglehub

    target = Path(raw_dir or RAW_DIR) / "linkedin"
    if (target / "postings.csv").exists():
        print("Already downloaded:", target)
        return target
    print(f"Downloading {KAGGLE_DATASET} ...")
    cache_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    shutil.copytree(cache_path, target, dirs_exist_ok=True)
    print("Saved to", target)
    return target


def json_default(value):
    """``json.dump(..., default=json_default)`` for paths, NumPy values, and tensors."""
    if isinstance(value, Path):
        return value.as_posix()
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=json_default)
        f.write("\n")


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else f"{float(value):.4f}"
    return value


def _git(*args):
    return subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
