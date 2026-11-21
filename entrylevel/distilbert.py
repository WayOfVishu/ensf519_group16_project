"""Model B: fine-tuned DistilBERT with 512-token chunks averaged (owner: Vihang).

Same interface as baseline.py: fit(), predict_proba(), save_bundle(), load_bundle().
The "bundle" here is a dict {"model", "tokenizer", "config"}.
"""

import copy
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .data import NUM_CLASSES, class_weights
from .evaluate import macro_f1
from .masking import MASK_TOKEN

PRETRAINED = "distilbert-base-uncased"


def load_tokenizer(name=PRETRAINED):
    """Load the DistilBERT tokenizer and add MASK_TOKEN as a special token.

    As a special token, "[LEVEL]" stays one token instead of being lowercased
    and split into "[", "level", "]".

    outputs:
        tokenizer: a fast tokenizer for which tokenizer.tokenize("a [LEVEL] role")
                   contains "[LEVEL]"
    """
    tokenizer = None
    ####################################
    # Your implementation starts here. #
    ####################################
    # Hint: tokenizer.add_tokens([MASK_TOKEN], special_tokens=True)

    ##################################
    # Your implementation ends here. #
    ##################################
    return tokenizer


def chunk_encode(texts, tokenizer, max_length=512, stride=0):
    """Tokenize postings and split each into chunks of at most max_length tokens.

    Every chunk is a complete model input ([CLS] ... [SEP]). A posting that
    fits in max_length tokens gives one chunk.

    args:
        texts: list of str
        tokenizer: from load_tokenizer()
        stride: number of tokens shared by consecutive chunks of a posting
    outputs:
        chunks: dict with
            "input_ids": list with one list of int per chunk,
            "posting_index": np.ndarray of int, shape (num_chunks,), the
                             position in texts of the posting each chunk came from
    """
    chunks = None
    ####################################
    # Your implementation starts here. #
    ####################################
    # Hint: tokenizer(texts, truncation=True, max_length=max_length,
    # stride=stride, return_overflowing_tokens=True) also returns
    # "overflow_to_sample_mapping", which is posting_index.

    ##################################
    # Your implementation ends here. #
    ##################################
    return chunks


class ChunkDataset(Dataset):
    """One item per chunk: (input_ids, label of the chunk's posting)."""

    def __init__(self, input_ids, labels):
        ####################################
        # Your implementation starts here. #
        ####################################
        pass
        ##################################
        # Your implementation ends here. #
        ##################################

    def __len__(self):
        ####################################
        # Your implementation starts here. #
        ####################################
        pass
        ##################################
        # Your implementation ends here. #
        ##################################

    def __getitem__(self, idx):
        ####################################
        # Your implementation starts here. #
        ####################################
        pass
        ##################################
        # Your implementation ends here. #
        ##################################


def collate_chunks(batch, pad_id):
    """Pad a list of (input_ids, label) pairs into one batch.

    Use it as collate_fn=partial(collate_chunks, pad_id=tokenizer.pad_token_id).

    outputs:
        batch: dict with "input_ids" (B, T), "attention_mask" (B, T), and
               "labels" (B,), all LongTensors
    """
    out = None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return out


def build_model(tokenizer, name=PRETRAINED, num_labels=NUM_CLASSES):
    """Load pretrained DistilBERT with a new linear classification head.

    Resize the token embeddings to len(tokenizer), because MASK_TOKEN is a
    new token.

    outputs:
        model: AutoModelForSequenceClassification
    """
    model = None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return model


def aggregate_chunks(chunk_probs, posting_index, num_postings, mode="average"):
    """Combine chunk probabilities into one row per posting.

    args:
        chunk_probs: np.ndarray (num_chunks, NUM_CLASSES)
        posting_index: np.ndarray (num_chunks,), from chunk_encode()
        num_postings: number of postings
        mode: "average" (mean over a posting's chunks) or "first" (its first
              chunk only, for the ablation)
    outputs:
        probs: np.ndarray (num_postings, NUM_CLASSES)
    """
    probs = None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return probs


def fit(config, train_df, val_df, device, run_dir=None):
    """Fine-tune DistilBERT, keeping the epoch with the best validation macro-F1.

    args:
        config: configs/distilbert.yaml (pretrained, max_length, stride,
                train_chunks, chunking, batch_size, grad_accum_steps, lr,
                weight_decay, epochs, warmup_fraction, fp16,
                class_weighted_loss, num_workers)
        train_df, val_df: DataFrames with the columns "text" and "label_id"
        device: torch.device
        run_dir: optional folder for mid-training checkpoints (worth it on
                 TALC, where a job can hit its time limit; run.py saves the
                 final bundle with save_bundle())
    outputs:
        bundle: dict {"model": the best model in eval mode, "tokenizer", "config"}
        info: dict with "best_epoch", "best_val_macro_f1", and "history", a list
              with one dict per epoch: train_loss, val_macro_f1, seconds (the
              smoke run reads history[0]["seconds"] to time an epoch)
    """
    bundle, info = None, None
    ####################################
    # Your implementation starts here. #
    ####################################
    # 1. load_tokenizer(), and chunk the training texts. With
    #    config["train_chunks"] == "all", every chunk carries its posting's
    #    label; with "first", train on each posting's first chunk only.
    # 2. build_model(...).to(device); torch.optim.AdamW(lr, weight_decay);
    #    get_linear_schedule_with_warmup with warmup_fraction of the total
    #    number of optimizer steps.
    # 3. Loss: nn.CrossEntropyLoss(weight=...) on model(...).logits, with
    #    class_weights() of the training postings if config["class_weighted_loss"].
    # 4. fp16 on CUDA: torch.autocast("cuda", dtype=torch.float16) and
    #    torch.amp.GradScaler("cuda"). If batch 16 x 512 tokens does not fit
    #    in 8 GB, lower batch_size and raise grad_accum_steps so that their
    #    product stays 16.
    # 5. After each epoch: validation macro-F1 on chunk-averaged
    #    predict_proba(), print the epoch time, and keep the best weights.

    ##################################
    # Your implementation ends here. #
    ##################################
    return bundle, info


def predict_proba(bundle, texts, config, device, batch_size=64):
    """Return probabilities per posting, shape (len(texts), NUM_CLASSES).

    Chunk the texts, take the softmax of each chunk's logits, and combine the
    chunks with aggregate_chunks(mode=config["chunking"]).
    """
    probs = None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return probs


def embed_cls(texts, config, device, batch_size=64):
    """Frozen DistilBERT features for the cheaper RQ2 model (no fine-tuning).

    Run the pretrained encoder (AutoModel, no classification head) over every
    chunk, take the hidden state of the first token ([CLS]), and average it
    over each posting's chunks. In a frozen model the new [LEVEL] embedding is
    random, so consider replacing MASK_TOKEN with tokenizer.mask_token here,
    and note the choice in the report.

    outputs:
        features: np.ndarray (len(texts), hidden_size), float32
    """
    features = None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return features


def save_bundle(bundle, run_dir):
    """Save the model, tokenizer, and config to run_dir/model/ (provided)."""
    out_dir = Path(run_dir) / "model"
    bundle["model"].save_pretrained(out_dir)
    bundle["tokenizer"].save_pretrained(out_dir)
    with open(out_dir / "entrylevel_config.json", "w", encoding="utf-8") as f:
        json.dump(bundle["config"], f, indent=2)


def load_bundle(run_dir, device):
    """Load a bundle saved by save_bundle() (provided)."""
    path = Path(run_dir) / "model"
    with open(path / "entrylevel_config.json", encoding="utf-8") as f:
        config = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    return {"model": model, "tokenizer": tokenizer, "config": config}
