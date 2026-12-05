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

from .data import CLASSES, NUM_CLASSES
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
    tfidf_params = dict(config.get("tfidf", {}))
    if isinstance(tfidf_params.get("ngram_range"), list):
        tfidf_params["ngram_range"] = tuple(tfidf_params["ngram_range"])

    logreg_params = dict(config.get("logreg", {}))
    logreg_params.pop("C_grid", None)
    logreg_params["C"] = C

    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(token_pattern=TOKEN_PATTERN, **tfidf_params)),
            ("logreg", LogisticRegression(**logreg_params)),
        ]
    )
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
    c_grid = config["logreg"]["C_grid"]
    
    # Build a clean copy of config without C_grid so LogisticRegression(**logreg_params) won't fail
    clean_config = {
        **config,
        "logreg": {k: v for k, v in config["logreg"].items() if k != "C_grid"},
    }

    best_score = -1.0
    best_c = None
    best_model = None
    val_macro_f1_by_c = {}

    for c in c_grid:
        c_val = float(c)
        candidate = build_baseline(clean_config, C=c_val)
        candidate.fit(train_df["text"], train_df["label_id"])

        val_preds = candidate.predict(val_df["text"])
        score = float(macro_f1(val_df["label_id"], val_preds))
        val_macro_f1_by_c[c_val] = score

        if score > best_score:
            best_score = score
            best_c = c_val
            best_model = candidate

    model = best_model
    info = {
        "best_C": best_c,
        "val_macro_f1_by_C": val_macro_f1_by_c,
    }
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
    texts_list = list(texts)
    if len(texts_list) == 0:
        return np.empty((0, NUM_CLASSES), dtype=float)

    raw_probs = np.asarray(model.predict_proba(texts_list), dtype=float)
    probs = np.zeros((len(texts_list), NUM_CLASSES), dtype=float)

    # Align columns to 0..NUM_CLASSES-1 in case any class was absent during fit()
    for col_idx, class_id in enumerate(model.classes_):
        probs[:, int(class_id)] = raw_probs[:, col_idx]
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
    tfidf = model.named_steps["tfidf"]
    logreg = model.named_steps["logreg"]

    feature_names = tfidf.get_feature_names_out()
    coefs = np.asarray(logreg.coef_, dtype=float)

    # Map each class_id in logreg.classes_ to its row index in coefs
    class_id_to_row = {int(cid): idx for idx, cid in enumerate(logreg.classes_)}

    features = {}
    for class_id, class_name in enumerate(CLASSES):
        if class_id not in class_id_to_row:
            features[str(class_name)] = []
            continue

        row_weights = coefs[class_id_to_row[class_id]]
        # Keep strictly positive weights and sort descending
        pos_indices = np.where(row_weights > 0)[0]
        top_indices = pos_indices[np.argsort(row_weights[pos_indices])[::-1][:k]]

        features[str(class_name)] = [
            (str(feature_names[idx]), float(row_weights[idx]))
            for idx in top_indices
        ]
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
