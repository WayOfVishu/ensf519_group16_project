"""ENSF 519 Group 16 project: "Is It Really Entry-Level?"

``import entrylevel`` loads the light modules only. Import the model modules
explicitly (``from entrylevel import baseline, bilstm, distilbert``), so that
the data notebooks don't load PyTorch and Transformers.
"""

from . import data, evaluate, masking, utils
from .data import CLASS_TO_ID, CLASSES, LABEL_MAP, NUM_CLASSES, SPLIT_VERSION
from .masking import LEVEL_TERMS, MASK_TOKEN

__all__ = [
    "CLASSES",
    "CLASS_TO_ID",
    "LABEL_MAP",
    "LEVEL_TERMS",
    "MASK_TOKEN",
    "NUM_CLASSES",
    "SPLIT_VERSION",
    "data",
    "evaluate",
    "masking",
    "utils",
]
