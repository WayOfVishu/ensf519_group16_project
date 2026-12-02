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
    score = float(
        f1_score(
            y_true,
            y_pred,
            labels=range(NUM_CLASSES),
            average="macro",
            zero_division=0,
        )
    )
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
    y_true_arr = np.asarray(y_true)
    probs_arr = np.asarray(probs)
    y_pred = np.argmax(probs_arr, axis=1)

    per_class = np.atleast_1d(
        f1_score(
            y_true_arr,
            y_pred,
            labels=range(NUM_CLASSES),
            average=None,
            zero_division=0,
        )
    )

    cm = confusion_matrix(
        y_true_arr,
        y_pred,
        labels=range(NUM_CLASSES),
    )

    scores = {
        "macro_f1": float(macro_f1(y_true_arr, y_pred)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "per_class_f1": {
            str(cls_name): float(score)
            for cls_name, score in zip(CLASSES, per_class)
        },
        "confusion": cm.astype(int).tolist(),
        "n": int(len(y_true_arr)),
    }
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
    cm = np.asarray(confusion, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)

    if normalize:
        display_matrix = np.divide(
            cm,
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0,
        )
        vmin, vmax = 0.0, 1.0
    else:
        display_matrix = cm
        vmin, vmax = 0.0, float(cm.max()) if cm.size > 0 else 1.0

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(display_matrix, interpolation="nearest", cmap="Blues", vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(NUM_CLASSES)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(CLASSES, rotation=30, ha="right")
    ax.set_yticklabels(CLASSES)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    if title is not None:
        ax.set_title(title)

    threshold = (vmin + vmax) / 2.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            count = int(round(cm[i, j]))
            if normalize:
                cell_text = f"{display_matrix[i, j]:.2f}\n({count})"
            else:
                cell_text = f"{count}"

            text_color = "white" if display_matrix[i, j] > threshold else "black"
            ax.text(
                j,
                i,
                cell_text,
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )

    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=200, bbox_inches="tight")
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
    kappa = float(cohen_kappa_score(labels_a, labels_b))
    ##################################
    # Your implementation ends here. #
    ##################################
    return kappa
