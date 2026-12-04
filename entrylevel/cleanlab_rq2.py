"""RQ2: out-of-fold probabilities and cleanlab's label issues (owners: Vihang + Nic).

No posting may be scored by a model that trained on its label, so every
probability here comes from k-fold cross-validation. The folds are grouped by
desc_hash, so that duplicate postings never sit on both sides of a fold.
"""

import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import CLASSES, NUM_CLASSES

# cleanlab's filter_by setting for find_issues(): record it in the report.
FILTER_BY = "prune_by_noise_rate"


def _grouped_folds(labels, groups, k, seed):
    """(train_idx, held_out_idx) pairs: stratified by label, grouped by desc_hash."""
    folds = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(folds.split(np.zeros(len(labels)), labels, groups))


def _check_all_scored(oof_probs):
    missing = np.isnan(oof_probs).any(axis=1)
    if missing.any():
        raise RuntimeError(f"{missing.sum()} postings were never scored by any fold")


def _equal_quota(pool_sizes, total, rng):
    """Split total as equally as possible across classes, capped by each class's pool size."""
    quota = np.zeros(len(pool_sizes), dtype=int)
    remaining = total
    while remaining > 0:
        open_classes = np.flatnonzero(quota < pool_sizes)
        if open_classes.size == 0:
            raise ValueError(f"only {int(np.sum(pool_sizes))} postings to sample from, but {total} requested")
        if remaining < open_classes.size:
            open_classes = rng.permutation(open_classes)[:remaining]
        quota[open_classes] += 1
        remaining -= open_classes.size
    return quota


def out_of_fold_probs(model_module, config, df, k=5, seed=0, device=None, inner_val_fraction=0.1):
    """Out-of-fold class probabilities from any model with the shared fit/predict_proba interface.

    args:
        model_module: baseline, bilstm, or distilbert (anything with fit() and predict_proba())
        config: that model's config
        df: the postings to score, with the columns "text", "label_id", and "desc_hash"
        k: number of folds
        seed: random seed for the folds
        device: torch.device for the deep models
        inner_val_fraction: share of each fold's training part held out as the
                            val_df that fit() uses to choose C or to stop early
    outputs:
        oof_probs: np.ndarray (len(df), NUM_CLASSES), in df's row order; row i
                   comes from the one model that did not train on posting i
    """
    oof_probs = None
    ####################################
    # Your implementation starts here. #
    ####################################
    # Hint: StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    # with y=df["label_id"] and groups=df["desc_hash"]. Split each fold's
    # training part again, also grouped, into the fit and val parts. Start
    # from np.full(..., np.nan) so that a row that is never scored shows up.
    df = df.reset_index(drop=True)
    labels = df["label_id"].to_numpy()
    groups = df["desc_hash"].to_numpy()
    texts = df["text"].to_numpy()
    oof_probs = np.full((len(df), NUM_CLASSES), np.nan)
    for fold, (train_idx, held_out_idx) in enumerate(_grouped_folds(labels, groups, k, seed)):
        # Hold out a grouped val part of this fold's training part for fit()'s C choice or early
        # stopping. A plain grouped shuffle, not stratified: StratifiedGroupKFold with 10 splits
        # takes ~1 min per fold on 75k postings, and ~7.5k val postings keep the class mix anyway.
        inner = GroupShuffleSplit(n_splits=1, test_size=inner_val_fraction, random_state=seed + 1 + fold)
        fit_pos, val_pos = next(inner.split(train_idx, groups=groups[train_idx]))
        fit_df = df.iloc[train_idx[fit_pos]].reset_index(drop=True)
        val_df = df.iloc[train_idx[val_pos]].reset_index(drop=True)
        model, _ = model_module.fit(config, fit_df, val_df, device=device, run_dir=None)
        oof_probs[held_out_idx] = model_module.predict_proba(model, texts[held_out_idx].tolist(), config, device)
        print(f"  fold {fold + 1}/{k}: fit {len(fit_df):,}, val {len(val_df):,}, scored {len(held_out_idx):,}")

    _check_all_scored(oof_probs)
    ##################################
    # Your implementation ends here. #
    ##################################
    return oof_probs


def out_of_fold_probs_features(features, labels, groups, k=5, seed=0, C=1.0):
    """Out-of-fold probabilities from logistic regression on precomputed features.

    For the frozen DistilBERT [CLS] option: embed once with
    distilbert.embed_cls(), then fit one LogisticRegression per fold. Use the
    same grouped, stratified folds as out_of_fold_probs().

    args:
        features: np.ndarray (n, d)
        labels: np.ndarray (n,) of label ids
        groups: np.ndarray (n,) of desc_hash values
    outputs:
        oof_probs: np.ndarray (n, NUM_CLASSES)
    """
    oof_probs = None
    ####################################
    # Your implementation starts here. #
    ####################################
    labels = np.asarray(labels)
    oof_probs = np.full((len(labels), NUM_CLASSES), np.nan)
    for train_idx, held_out_idx in _grouped_folds(labels, np.asarray(groups), k, seed):
        # Scaling keeps lbfgs converging on raw 768-d embeddings; balanced weights match the baseline.
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
        model.fit(features[train_idx], labels[train_idx])
        probs = model.predict_proba(features[held_out_idx])
        oof_probs[np.ix_(held_out_idx, model.classes_.astype(int))] = probs
        # A class absent from a fold's training part gets probability 0, not NaN.
        missing = np.setdiff1d(np.arange(NUM_CLASSES), model.classes_.astype(int))
        oof_probs[np.ix_(held_out_idx, missing)] = 0.0
    _check_all_scored(oof_probs)
    ##################################
    # Your implementation ends here. #
    ##################################
    return oof_probs


def find_issues(labels, oof_probs):
    """Return a boolean mask of the postings whose posted label cleanlab flags as likely wrong.

    Hint: cleanlab.filter.find_label_issues(labels=..., pred_probs=...).
    Record the filter_by setting you use in the report.

    outputs:
        issues: np.ndarray of bool, shape (n,)
    """
    issues = None
    ####################################
    # Your implementation starts here. #
    ####################################
    # n_jobs=1: cleanlab's multiprocessing can hang in Windows notebooks, and one core is fast enough here.
    issues = np.asarray(
        find_label_issues(labels=np.asarray(labels), pred_probs=np.asarray(oof_probs),
                          filter_by=FILTER_BY, n_jobs=1),
        dtype=bool,
    )
    ##################################
    # Your implementation ends here. #
    ##################################
    return issues


def issue_table(df, oof_probs, issues):
    """One row per posting, without any posting text (it is saved under results/).

    outputs:
        table: DataFrame with the columns job_id, posted_label,
               predicted_label (argmax of oof_probs), self_confidence (the
               probability of the posted label), and flagged (bool)
    """
    table = None
    ####################################
    # Your implementation starts here. #
    ####################################
    labels = df["label_id"].to_numpy()
    classes = np.asarray(CLASSES)
    table = pd.DataFrame({
        "job_id": df["job_id"].to_numpy(),
        "posted_label": classes[labels],
        "predicted_label": classes[oof_probs.argmax(axis=1)],
        "self_confidence": oof_probs[np.arange(len(labels)), labels],
        "flagged": np.asarray(issues, dtype=bool),
    })
    ##################################
    # Your implementation ends here. #
    ##################################
    return table


def flagged_share_by_label(df, oof_probs, issues):
    """F2: per posted label, how many postings are flagged and how many read as a higher level.

    outputs:
        table: DataFrame indexed by CLASSES with the columns
            n: postings with that posted label,
            flagged: how many of them are flagged,
            flagged_share: flagged / n,
            flagged_read_higher_share: share of the n that are flagged AND
                whose predicted class is a higher level than the posted one
                (for Internship/Entry, this is the headline X%)
    """
    table = None
    ####################################
    # Your implementation starts here. #
    ####################################
    # CLASSES is ordered from junior to senior, so "higher" is a larger label id.
    labels = df["label_id"].to_numpy()
    issues = np.asarray(issues, dtype=bool)
    read_higher = issues & (oof_probs.argmax(axis=1) > labels)
    rows = []
    for class_id in range(NUM_CLASSES):
        posted = labels == class_id
        n = int(posted.sum())
        flagged = int((issues & posted).sum())
        rows.append({
            "n": n,
            "flagged": flagged,
            "flagged_share": flagged / n if n else np.nan,
            "flagged_read_higher_share": int((read_higher & posted).sum()) / n if n else np.nan,
        })
    table = pd.DataFrame(rows, index=pd.Index(CLASSES, name="posted_label"))
    ##################################
    # Your implementation ends here. #
    ##################################
    return table


def flag_overlap(issues_a, issues_b):
    """How much two models' flagged sets agree.

    outputs:
        overlap: dict with n_a, n_b, n_both, jaccard (n_both / size of the
                 union), and share_of_a_in_b (n_both / n_a)
    """
    overlap = None
    ####################################
    # Your implementation starts here. #
    ####################################
    a = np.asarray(issues_a, dtype=bool)
    b = np.asarray(issues_b, dtype=bool)
    n_a, n_b, n_both, n_union = int(a.sum()), int(b.sum()), int((a & b).sum()), int((a | b).sum())
    overlap = {
        "n_a": n_a,
        "n_b": n_b,
        "n_both": n_both,
        "jaccard": n_both / n_union if n_union else float("nan"),
        "share_of_a_in_b": n_both / n_a if n_a else float("nan"),
    }
    ##################################
    # Your implementation ends here. #
    ##################################
    return overlap


def sample_hand_check(df, oof_probs, issues, n_flagged=50, n_control=20, seed=0):
    """Draw the blinded hand-check sample for T4.

    n_flagged flagged postings stratified by posted label, plus n_control
    unflagged postings as a control, shuffled together. Decide how to split
    the 50 across the classes (equal or proportional); if a class has fewer
    flags than its share, take all of them.

    outputs:
        sheet: DataFrame for the judges with the columns check_id, job_id,
               posted_label, text, judgement, better_label, notes (the last
               three empty). It must not show whether a posting was flagged
               or what the model predicted.
        key: DataFrame with check_id, job_id, flagged, predicted_label (kept
             away from the judges until both have finished)
    """
    sheet, key = None, None
    ####################################
    # Your implementation starts here. #
    ####################################
    # Equal split across posted labels, for flags AND controls: proportional would give Director+
    # only a couple of flags, and equal controls stop the class mix from hinting which rows are flagged.
    df = df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    labels = df["label_id"].to_numpy()
    issues = np.asarray(issues, dtype=bool)

    def draw(pool_mask, total):
        pools = [np.flatnonzero(pool_mask & (labels == c)) for c in range(NUM_CLASSES)]
        quota = _equal_quota(np.array([len(pool) for pool in pools]), total, rng)
        return np.concatenate([rng.choice(pool, size=q, replace=False) for pool, q in zip(pools, quota)])

    picked = np.concatenate([draw(issues, n_flagged), draw(~issues, n_control)])
    picked = rng.permutation(picked)
    check_ids = np.arange(1, len(picked) + 1)
    classes = np.asarray(CLASSES)

    sheet = pd.DataFrame({
        "check_id": check_ids,
        "job_id": df["job_id"].to_numpy()[picked],
        "posted_label": classes[labels[picked]],
        "text": df["text"].to_numpy()[picked],
        "judgement": "",
        "better_label": "",
        "notes": "",
    })
    key = pd.DataFrame({
        "check_id": check_ids,
        "job_id": sheet["job_id"],
        "flagged": issues[picked],
        "predicted_label": classes[oof_probs[picked].argmax(axis=1)],
    })
    ##################################
    # Your implementation ends here. #
    ##################################
    return sheet, key
