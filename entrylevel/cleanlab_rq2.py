"""RQ2: out-of-fold probabilities and cleanlab's label issues (owners: Vihang + Nic).

No posting may be scored by a model that trained on its label, so every
probability here comes from k-fold cross-validation. The folds are grouped by
desc_hash, so that duplicate postings never sit on both sides of a fold.
"""

import numpy as np
import pandas as pd
from cleanlab.filter import find_label_issues
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from .data import CLASSES, NUM_CLASSES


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

    ##################################
    # Your implementation ends here. #
    ##################################
    return sheet, key
