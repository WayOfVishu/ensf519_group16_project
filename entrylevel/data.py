"""Load, merge labels, clean, and split the LinkedIn postings (owner: Nic).

The frozen split files that ``save_splits()`` writes are the hand-off to
every model: everything downstream reads them with ``load_split()``.
"""

import hashlib
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .masking import LEVEL_TERMS, MASK_TOKEN
from .utils import HAND_LABELLED_DIR, RAW_DIR, SPLITS_DIR, json_default

# The recruiter's formatted_experience_level -> our 4 classes (proposal, Table 1)
LABEL_MAP = {
    "Internship": "Internship/Entry",
    "Entry level": "Internship/Entry",
    "Associate": "Associate",
    "Mid-Senior level": "Mid-Senior",
    "Director": "Director+",
    "Executive": "Director+",
}
CLASSES = ["Internship/Entry", "Associate", "Mid-Senior", "Director+"]  # label_id = index
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

SPLITS = ("train", "val", "test")
# Bump to "v2" (and update every config, and tell the group) if the masking
# list or the cleaning changes after the leak audit. Cut-off: Fri Nov 20.
SPLIT_VERSION = "v2"
# The columns of every split file
SPLIT_COLUMNS = ["job_id", "text", "text_unmasked", "label", "label_id", "desc_hash"]

HAND_LABELLED_PATH = HAND_LABELLED_DIR / "hand_labelled.parquet"


def load_postings(raw_dir=None):
    """Load the main LinkedIn postings table.

    args:
        raw_dir: the folder that holds linkedin/postings.csv (default: utils.RAW_DIR)
    outputs:
        postings: DataFrame with at least the columns job_id, title,
                  description, and formatted_experience_level, one row per posting
    """
    raw_dir = Path(RAW_DIR if raw_dir is None else raw_dir)
    ####################################
    # Your implementation starts here. #
    ####################################
    # Reading only the columns you need (usecols=...) keeps memory down.
    return pd.read_csv(
        raw_dir / "linkedin" / "postings.csv",
        usecols=["job_id", "title", "description", "formatted_experience_level"],
	)
    ##################################
    # Your implementation ends here. #
    ##################################
    # return postings


def label_coverage(postings):
    """Count each formatted_experience_level value, including missing labels.

    outputs:
        coverage: DataFrame indexed by level (missing labels as "<missing>"),
                  with the columns "count" and "share" (fraction of all
                  postings), sorted by count
    """
    
    ####################################
    # Your implementation starts here. #
    ####################################
    levels = postings["formatted_experience_level"].astype("string")
    counts = levels.fillna("<missing>").value_counts()
    coverage = counts.rename("count").to_frame()
    coverage["share"] = coverage["count"] / len(postings)
    ##################################
    # Your implementation ends here. #
    ##################################
    return coverage


def merge_labels(postings):
    """Map the recruiter's level to our 4 classes and drop unlabelled rows.

    outputs:
        labelled: a copy of postings without the rows whose level is missing
                  or not in LABEL_MAP, plus the columns "label" (a name from
                  CLASSES) and "label_id" (its index in CLASSES, int)
    """
    ####################################
    # Your implementation starts here. #
    ####################################
    labels = postings["formatted_experience_level"].map(LABEL_MAP)
    keep = labels.notna()

    labelled = postings.loc[keep].copy()
    labelled["label"] = labels.loc[keep]
    labelled["label_id"] = labelled["label"].map(CLASS_TO_ID).astype(int)
    ##################################
    # Your implementation ends here. #
    ##################################
    return labelled


def class_weights(label_ids, num_classes=NUM_CLASSES):
    """Return per-class weights for class-weighted cross-entropy.

    Use the "balanced" formula n_samples / (num_classes * count_c), which is
    what scikit-learn's class_weight="balanced" uses, so that the baseline and
    both deep models weight the classes the same way. Compute it on the
    training split only.

    args:
        label_ids: array-like of int label ids
    outputs:
        weights: np.ndarray of shape (num_classes,), float32
    """
    ####################################
    # Your implementation starts here. #
    ####################################
    label_ids = np.asarray(label_ids, dtype=np.int64)
    if np.any((label_ids < 0) | (label_ids >= num_classes)):
        raise ValueError("Label IDs must be between 0 and num_classes - 1.")

    counts = np.bincount(label_ids, minlength=num_classes)
    if np.any(counts == 0):
        raise ValueError("Every class must have at least one example.")

    return (label_ids.size / (num_classes * counts)).astype(np.float32)
    ##################################
    # Your implementation ends here. #
    ##################################


def clean_text(text):
    """Normalise one description: decode HTML entities, remove HTML tags, and collapse whitespace.

    Replace each tag with a space (not with nothing), so that
    "<p>one</p><p>two</p>" becomes "one two" rather than "onetwo".

    outputs:
        cleaned: str with single spaces and no leading or trailing whitespace
                 ("" for a missing description)
    """
    ####################################
    # Your implementation starts here. #
    ####################################
    if pd.isna(text):
        return ""

    decoded = html.unescape(text)
    without_tags = re.sub(r"</?[A-Za-z][^>]*>", " ", decoded)
    return " ".join(without_tags.split())
    ##################################
    # Your implementation ends here. #
    ##################################


def clean_postings(labelled, min_tokens):
    """Clean the labelled postings and drop very short ones.

    args:
        labelled: the output of merge_labels()
        min_tokens: drop postings whose cleaned description has fewer
                    whitespace-separated words than this (pick it from the
                    length histogram in notebook 00)
    outputs:
        cleaned: DataFrame with exactly the columns job_id, text_unmasked (the
                 cleaned description), label, and label_id. The title is not
                 kept, because it gives the answer away.
    """
    ####################################
    # Your implementation starts here. #
    ####################################
    cleaned = labelled[["job_id", "label", "label_id"]].copy()
    cleaned["text_unmasked"] = labelled["description"].map(clean_text)

    word_counts = cleaned["text_unmasked"].str.split().str.len()
    columns = ["job_id", "text_unmasked", "label", "label_id"]
    return cleaned.loc[word_counts >= min_tokens, columns].copy()
    ##################################
    # Your implementation ends here. #
    ##################################


def description_hash(text):
    """Return a hash that is equal for postings with the same description.

    Normalise before hashing (e.g. lowercase, keep only letters and digits,
    collapse whitespace), so that copies that differ only in case,
    punctuation, or spacing share a hash.

    outputs:
        digest: hex string, e.g. from hashlib.sha1(...).hexdigest()
    """
    ####################################
    # Your implementation starts here. #
    ####################################
    words = re.findall(r"[^\W_]+", text.casefold())
    normalized = " ".join(words)
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()
    ##################################
    # Your implementation ends here. #
    ##################################


def make_splits(cleaned, seed=0):
    """Assign every posting to train, val, or test (80/10/10).

    The split is stratified by label_id and grouped by desc_hash, so that
    duplicate postings always land in the same split.

    args:
        cleaned: DataFrame with the columns label_id and desc_hash
        seed: random seed
    outputs:
        split: pd.Series aligned with cleaned.index, with values "train", "val", or "test"
    """
    ####################################
    # Your implementation starts here. #
    ####################################
    # Hint: sklearn.model_selection.StratifiedGroupKFold(n_splits=10,
    # shuffle=True, random_state=seed) gives 10 folds of about 10% each that
    # respect the groups. Use one fold as test, another as val, and the rest
    # as train.
    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(
        n_splits=10, shuffle=True, random_state=seed
    )
    folds = splitter.split(
        cleaned, y=cleaned["label_id"], groups=cleaned["desc_hash"]
    )

    split = pd.Series("train", index=cleaned.index)
    for name, (_, position) in zip(("test", "val"), folds):
        split.iloc[position] = name

    return split
    ##################################
    # Your implementation ends here. #
    ##################################


def load_app_postings(path):
    """Load the 344 postings exported from our job-search app.

    Not used in the end: the populated app database could not be recovered, so
    notebook 04 samples the hand-labelled set from the LinkedIn test split
    instead. Kept for a CSV export with the columns posting_id, title, and
    description (e.g. the app's discovered_jobs table: id, title, description).

    outputs:
        app_postings: DataFrame with posting_id, title, and description
    """
    app_postings = None
    ####################################
    # Your implementation starts here. #
    ####################################
    app_postings = pd.read_csv(path, dtype={"posting_id": str})
    missing = {"posting_id", "title", "description"} - set(app_postings.columns)
    if missing:
        raise ValueError(f"{path} is missing the columns {sorted(missing)}")
    has_text = app_postings["description"].fillna("").str.strip() != ""
    app_postings = (app_postings.loc[has_text, ["posting_id", "title", "description"]]
                    .drop_duplicates("posting_id")
                    .reset_index(drop=True))
    ##################################
    # Your implementation ends here. #
    ##################################
    return app_postings


def save_splits(df, version=SPLIT_VERSION, meta=None, overwrite=False):
    """Save a frozen split (provided).

    Writes ``data/splits/<version>/{train,val,test}.parquet`` (gitignored),
    plus ``split_ids.csv`` and ``meta.json``, which are committed so that all
    three of us can check we have the same split. If ``split_ids.csv`` already
    exists and differs from this split, nothing is written unless
    ``overwrite=True``: a different split needs a new version and a heads-up
    to the group.

    args:
        df: DataFrame with SPLIT_COLUMNS and a "split" column
        version: split version, e.g. "v1"
        meta: dict of settings to record (min_tokens, seed, ...)
    """
    missing = [column for column in [*SPLIT_COLUMNS, "split"] if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    out_dir = SPLITS_DIR / version
    ids_path = out_dir / "split_ids.csv"
    ids = df[["job_id", "split"]].sort_values("job_id").reset_index(drop=True)
    if ids_path.exists() and not overwrite:
        frozen = pd.read_csv(ids_path)
        if not frozen.astype(str).equals(ids.astype(str)):
            raise RuntimeError(
                f"{ids_path} already exists and differs from this split. Splits are frozen: "
                "save under a new version (e.g. v2) and tell the group, or pass overwrite=True."
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in SPLITS:
        part = df.loc[df["split"] == split, SPLIT_COLUMNS].reset_index(drop=True)
        part.to_parquet(out_dir / f"{split}.parquet", index=False)
        counts[split] = {name: int((part["label_id"] == i).sum()) for i, name in enumerate(CLASSES)}
    ids.to_csv(ids_path, index=False, lineterminator="\n")

    meta = {
        **(meta or {}),
        "version": version,
        "classes": CLASSES,
        "mask_token": MASK_TOKEN,
        "level_terms": list(LEVEL_TERMS),
        "counts": counts,
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=json_default)
        f.write("\n")
    sizes = ", ".join(f"{split} {sum(c.values()):,}" for split, c in counts.items())
    print(f"Saved split {version} to {out_dir}: {sizes}")


def load_split(split, version=SPLIT_VERSION):
    """Load one frozen split as a DataFrame with SPLIT_COLUMNS (provided)."""
    path = SPLITS_DIR / version / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run notebook 00 to build split {version} from the raw data.")
    return pd.read_parquet(path)


def load_split_meta(version=SPLIT_VERSION):
    """Return the meta.json that save_splits() wrote for a split version (provided)."""
    with open(SPLITS_DIR / version / "meta.json", encoding="utf-8") as f:
        return json.load(f)


def load_hand_labelled():
    """Load the final hand-labelled set, or None if notebook 04 has not produced it yet (provided).

    outputs:
        DataFrame with posting_id, text, text_unmasked, label, and label_id
    """
    if not HAND_LABELLED_PATH.exists():
        return None
    return pd.read_parquet(HAND_LABELLED_PATH)
