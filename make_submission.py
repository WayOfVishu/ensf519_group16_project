"""Build the code submission ZIP: only the files needed to reproduce our results.

The report and reflections are separate PDFs on D2L, so they are not included.
Everything here is an allowlist: virtual environments, build output, caches, raw
data, labelling sheets with posting text, and superseded runs are never added.
"""

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "ENSF519_Group16_project_submission.zip"
ARCHIVE_ROOT = "ENSF519_Group16_project"

TOP_LEVEL_FILES = (
    ".python-version",
    "00_data_and_masking.ipynb",
    "01_baseline_and_leak_audit.ipynb",
    "02_bilstm_attention.ipynb",
    "03_distilbert.ipynb",
    "04_hand_labelled_set.ipynb",
    "05_rq2_cleanlab.ipynb",
    "06_results_and_figures.ipynb",
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "make_submission.sh",
    "make_submission.py",
)

# folder -> file patterns to include (searched recursively)
FOLDERS = {
    "entrylevel": ("*.py",),
    "configs": ("*.yaml",),
    "slurm": ("*.sbatch",),
    "labelling": ("*.md", "*.csv"),
    "results": ("*.csv", "*.json"),
    "assets": ("*.png", "*.pdf", "*.svg"),
    "data/splits/v2": ("split_ids.csv", "meta.json"),  # v1 was superseded by the leak fix
}

# Allowlisted files that are superseded: the first RQ2 out-of-fold run, replaced by
# 20261204-181858_rq2_oof_baseline_s0_6799 (its run log stays in results/runs/).
EXCLUDE = ("results/rq2/20261204-172041_rq2_oof_baseline_s0_ab6b_*",)

# The final runs whose trained checkpoints (outputs/<run_id>/) go in the ZIP. outputs/ is gitignored,
# so copy each folder from TALC first (README, "Trained checkpoints"). A run folder over
# MAX_CHECKPOINT_MB is left out and must be shared as a download link instead (DistilBERT).
CHECKPOINT_RUNS = (
    "20261204-172037_baseline_s0_58cf",
    "20261204-185752_bilstm_s0_0c1f",
    "20261203-233949_distilbert_s0_8b06",
)
MAX_CHECKPOINT_MB = 200


def checkpoint_files():
    """Return the checkpoint files to include, and print which runs are missing or too large."""
    files = []
    for run_id in CHECKPOINT_RUNS:
        run_dir = ROOT / "outputs" / run_id
        run_files = [path for path in run_dir.rglob("*") if path.is_file()] if run_dir.is_dir() else []
        size_mb = sum(path.stat().st_size for path in run_files) / 1e6
        if not run_files:
            print(f"  checkpoint missing, not included: outputs/{run_id}/ (copy it from TALC)")
        elif size_mb > MAX_CHECKPOINT_MB:
            print(f"  checkpoint too large ({size_mb:.0f} MB), not included: outputs/{run_id}/ (share a link)")
        else:
            print(f"  checkpoint included: outputs/{run_id}/ ({size_mb:.0f} MB)")
            files.extend(run_files)
    return files


# A CSV with one of these columns holds posting text, which must not be
# shared (Kaggle data).
TEXT_COLUMNS = {"text", "text_unmasked", "description", "title"}


def submission_files():
    """Return the files that should be included in a submission."""
    files = [ROOT / name for name in TOP_LEVEL_FILES]
    for folder, patterns in FOLDERS.items():
        for pattern in patterns:
            files.extend(
                path for path in (ROOT / folder).rglob(pattern)
                if path.is_file()
                and not any(part.startswith(".") for part in path.relative_to(ROOT).parts)
                and not any(path.relative_to(ROOT).match(excluded) for excluded in EXCLUDE)
            )

    for path in files:
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"Missing or linked submission file: {path}")
        if path.suffix == ".csv":
            with open(path, newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), [])
            leaked = TEXT_COLUMNS & {column.strip().lower() for column in header}
            if leaked:
                raise ValueError(f"{path.relative_to(ROOT)} has posting text ({sorted(leaked)}); remove it")

    files.extend(checkpoint_files())
    return sorted(set(files), key=lambda path: path.relative_to(ROOT).as_posix())


def main():
    files = submission_files()
    with NamedTemporaryFile(dir=ROOT, suffix=".zip", delete=False) as temp:
        temporary_path = Path(temp.name)

    try:
        with ZipFile(temporary_path, "w", compression=ZIP_DEFLATED) as archive:
            for path in files:
                name = f"{ARCHIVE_ROOT}/{path.relative_to(ROOT).as_posix()}"
                archive.write(path, arcname=name)
        temporary_path.replace(OUTPUT)
    finally:
        temporary_path.unlink(missing_ok=True)

    size_mb = OUTPUT.stat().st_size / 1e6
    print(f"Created {OUTPUT.name} ({len(files)} files, {size_mb:.0f} MB)")


if __name__ == "__main__":
    main()
