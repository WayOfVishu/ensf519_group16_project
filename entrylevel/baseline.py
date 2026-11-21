"""Baseline: TF-IDF + logistic regression, which doubles as the leak audit (owner: Teresa).

Every model module has the same interface, so run.py and the RQ2 k-fold code
can treat them alike:

    model, info = fit(config, train_df, val_df, device=None, run_dir=None)
    probs = predict_proba(model, texts, config=None, device=None)  # (n, NUM_CLASSES)
    save_bundle(model, run_dir) / load_bundle(run_dir, device=None)
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .data import CLASSES
from .evaluate import macro_f1

# TfidfVectorizer lowercases before it tokenizes, so the mask token arrives as
# "[level]". The default token pattern would turn it into the ordinary word
# "level"; this pattern keeps it as one feature.
TOKEN_PATTERN = r"\[level\]|\b\w\w+\b"


def build_baseline(config, C):
    """Build an unfitted TF-IDF + logistic regression pipeline.

    args:
        config: the baseline config (configs/baseline.yaml); use its "tfidf" and
                "logreg" sections
        C: inverse regularisation strength for this fit
    outputs:
        pipeline: sklearn Pipeline with the steps "tfidf" and "logreg"
    """
    pipeline = None
    ####################################
    # Your implementation starts here. #
    ####################################
    # TfidfVectorizer(token_pattern=TOKEN_PATTERN, ...) and
    # LogisticRegression(C=C, class_weight=..., max_iter=...).

    ##################################
    # Your implementation ends here. #
    ##################################
    return pipeline


def fit(config, train_df, val_df, device=None, run_dir=None):
    """Fit the baseline, choosing C on the validation set.

    args:
        config: the baseline config; config["logreg"]["C_grid"] lists the C
                values to try (a single value skips the search)
        train_df, val_df: DataFrames with the columns "text" and "label_id"
        device, run_dir: unused (kept for the shared interface)
    outputs:
        model: the pipeline fitted on train_df with the best C
        info: dict with "best_C" and "val_macro_f1_by_C" ({C: score})
    """
    model, info = None, None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return model, info


def predict_proba(model, texts, config=None, device=None):
    """Return class probabilities, shape (len(texts), NUM_CLASSES), columns in CLASSES order."""
    probs = None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return probs


def top_features(model, k=30):
    """Return the k features with the largest positive weight for each class (leak audit, F3).

    outputs:
        features: dict {class name: list of (feature, weight) tuples, largest
                  weight first}, in CLASSES order
    """
    features = None
    ####################################
    # Your implementation starts here. #
    ####################################
    # model.named_steps["tfidf"].get_feature_names_out() and
    # model.named_steps["logreg"].coef_, shape (NUM_CLASSES, n_features)

    ##################################
    # Your implementation ends here. #
    ##################################
    return features


def save_bundle(model, run_dir):
    """Save the fitted pipeline to run_dir/model.joblib (provided)."""
    joblib.dump(model, Path(run_dir) / "model.joblib")


def load_bundle(run_dir, device=None):
    """Load a pipeline saved by save_bundle() (provided)."""
    return joblib.load(Path(run_dir) / "model.joblib")
