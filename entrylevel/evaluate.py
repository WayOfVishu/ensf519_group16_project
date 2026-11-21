"""One scoring module for every model (owner: Teresa, used by everyone).

Score validation as often as you like. Score the test sets once per final
model only: run.py does that only when given --final.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from .data import CLASSES, NUM_CLASSES


def macro_f1(y_true, y_pred):
    """Return the macro-averaged F1 score over the NUM_CLASSES classes.

    Average over labels=range(NUM_CLASSES), so every score averages the same
    four classes. On the ~100-posting hand-labelled set a class may be missing
    from y_true; then its F1 is undefined, so say in the report how you
    handled it.

    args:
        y_true, y_pred: array-like of int label ids
    outputs:
        score: float
    """
    score = None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return score


def evaluate_probs(y_true, probs):
    """Score predicted class probabilities against the true labels.

    args:
        y_true: array-like of int label ids, shape (n,)
        probs: np.ndarray of shape (n, NUM_CLASSES); the prediction is the argmax
    outputs:
        scores: dict with plain Python values (it is saved as JSON):
            "macro_f1": float,
            "accuracy": float,
            "per_class_f1": {class name: float}, in CLASSES order,
            "confusion": list of NUM_CLASSES lists (rows = true class,
                         columns = predicted class),
            "n": number of postings
    """
    scores = None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return scores


def plot_confusion_matrix(confusion, title=None, normalize=True, path=None):
    """Plot a confusion matrix with the class names on both axes.

    args:
        confusion: NUM_CLASSES x NUM_CLASSES counts (rows = true class)
        title: figure title
        normalize: if True, show each row as fractions of its true class, and
                   the counts in the cell labels
        path: if given, save the figure there (e.g. assets/f1_confusion_matrix.png)
    outputs:
        fig: the matplotlib Figure
    """
    fig = None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return fig


def cohen_kappa(labels_a, labels_b):
    """Return Cohen's kappa between two labellers' labels for the same postings.

    args:
        labels_a, labels_b: array-like of labels (class names or ids), same order
    outputs:
        kappa: float
    """
    kappa = None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return kappa
