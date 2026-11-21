"""Build a ZIP of the project's code, notebooks, configs, and results, with no data.

The graded deliverable is the report PDF on D2L. Use this only if the rubric
also asks for the code.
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
    "report.md",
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
    "data/splits": ("split_ids.csv", "meta.json"),
}

# A CSV with one of these columns holds posting text, which must not be
# shared (Kaggle terms, our app's postings).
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

    print(f"Created {OUTPUT.name} ({len(files)} files)")


if __name__ == "__main__":
    main()
