"""Model A: BiLSTM + attention over learned word embeddings, trained from scratch (owner: Teresa).

Same interface as baseline.py: fit(), predict_proba(), save_bundle(), load_bundle().
The "bundle" here is a dict {"model", "vocab", "config"}.
"""

import copy
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

from .data import NUM_CLASSES, class_weights
from .evaluate import macro_f1

PAD_TOKEN, UNK_TOKEN = "<pad>", "<unk>"
PAD_ID, UNK_ID = 0, 1


def tokenize(text):
    """Split a masked description into lowercase word tokens.

    "[LEVEL]" must come out as the single token "[level]", not "level".

    outputs:
        tokens: list of str
    """
    tokens = None
    ####################################
    # Your implementation starts here. #
    ####################################
    # Hint: lowercase, then re.findall with an alternation that tries
    # r"\[level\]" before the ordinary word pattern.

    ##################################
    # Your implementation ends here. #
    ##################################
    return tokens


def build_vocab(token_lists, max_size=30000, min_freq=2):
    """Build a word -> id mapping from the training texts only.

    PAD_TOKEN gets PAD_ID (0) and UNK_TOKEN gets UNK_ID (1). The remaining ids
    go to the most frequent words, most frequent first, up to max_size entries
    in total, skipping words seen fewer than min_freq times.

    args:
        token_lists: list of token lists (from tokenize())
    outputs:
        vocab: dict str -> int
    """
    vocab = None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return vocab


def encode(tokens, vocab, max_len=512):
    """Map tokens to ids (UNK_ID for unknown words), keeping the first max_len tokens.

    outputs:
        ids: list of int
    """
    ids = None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return ids


class PostingDataset(Dataset):
    """Encoded postings and their labels. Tokenize and encode everything once, in __init__."""

    def __init__(self, texts, labels, vocab, max_len=512):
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
        """Return (ids, label): a LongTensor of shape (length,) and an int."""
        ####################################
        # Your implementation starts here. #
        ####################################
        pass
        ##################################
        # Your implementation ends here. #
        ##################################


def collate_batch(batch):
    """Pad a list of (ids, label) pairs into one batch.

    outputs:
        ids: LongTensor (B, T), padded with PAD_ID to the longest posting in the batch
        lengths: LongTensor (B,), the unpadded lengths (each at least 1)
        labels: LongTensor (B,)
    """
    ids, lengths, labels = None, None, None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return ids, lengths, labels


class BiLSTMAttention(nn.Module):
    """Embedding -> BiLSTM -> attention over the time steps -> linear classifier.

    The attention scores each time step's BiLSTM output, takes a softmax of
    the scores over the non-padded steps only, and uses the weighted sum of
    the outputs as the posting's representation.
    """

    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_layers=1,
                 dropout=0.3, num_classes=NUM_CLASSES, pad_id=PAD_ID):
        super().__init__()
        ####################################
        # Your implementation starts here. #
        ####################################
        # Suggested layers: nn.Embedding(..., padding_idx=pad_id);
        # nn.LSTM(..., batch_first=True, bidirectional=True); an attention
        # scorer, e.g. nn.Linear(2 * hidden_dim, 1) or a small tanh MLP;
        # nn.Dropout; nn.Linear(2 * hidden_dim, num_classes).

        ##################################
        # Your implementation ends here. #
        ##################################

    def forward(self, ids, lengths):
        """
        args:
            ids: LongTensor (B, T)
            lengths: LongTensor (B,)
        outputs:
            logits: (B, num_classes)
            attention: (B, T); each row sums to 1 over its first lengths[b]
                       positions and is 0 on the padding
        """
        logits, attention = None, None
        ####################################
        # Your implementation starts here. #
        ####################################
        # pack_padded_sequence(embedded, lengths.cpu(), batch_first=True,
        # enforce_sorted=False) lets the LSTM skip the padding, and
        # pad_packed_sequence(..., total_length=ids.shape[1]) restores (B, T).
        # Set the padded scores to -inf (masked_fill) before the softmax.

        ##################################
        # Your implementation ends here. #
        ##################################
        return logits, attention


def build_model(config, vocab_size):
    """Build BiLSTMAttention with the sizes from the config (provided)."""
    return BiLSTMAttention(
        vocab_size=vocab_size,
        embed_dim=config["embed_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    )


def fit(config, train_df, val_df, device, run_dir=None):
    """Train Model A with early stopping on validation macro-F1.

    args:
        config: configs/bilstm.yaml (vocab_size, min_freq, max_len, embed_dim,
                hidden_dim, num_layers, dropout, batch_size, lr, grad_clip,
                max_epochs, patience, class_weighted_loss, num_workers)
        train_df, val_df: DataFrames with the columns "text" and "label_id"
        device: torch.device
        run_dir: optional folder for mid-training checkpoints (run.py saves
                 the final bundle with save_bundle())
    outputs:
        bundle: dict {"model": the best BiLSTMAttention in eval mode,
                      "vocab": vocab, "config": config}
        info: dict with "best_epoch", "best_val_macro_f1", and "history", a
              list with one dict per epoch: train_loss, val_macro_f1, seconds
    """
    bundle, info = None, None
    ####################################
    # Your implementation starts here. #
    ####################################
    # 1. Tokenize, build the vocab on train_df only, and build the two
    #    DataLoaders (shuffle the training one; collate_fn=collate_batch).
    # 2. build_model(config, len(vocab)).to(device), torch.optim.Adam, and
    #    nn.CrossEntropyLoss(weight=...) with class_weights() of the training
    #    labels if config["class_weighted_loss"].
    # 3. Each epoch: train, clipping gradients (config["grad_clip"]), then
    #    compute the validation macro-F1.
    # 4. Keep a copy of the best state_dict (copy.deepcopy), and stop after
    #    config["patience"] epochs without improvement.
    # 5. Load the best weights back before returning.

    ##################################
    # Your implementation ends here. #
    ##################################
    return bundle, info


def predict_proba(bundle, texts, config, device, batch_size=128):
    """Return softmax probabilities, shape (len(texts), NUM_CLASSES), in the input order.

    Use model.eval() and torch.no_grad().
    """
    probs = None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return probs


def attention_weights(bundle, texts, device):
    """Return the attention over each text's tokens, for the plots in notebook 02.

    outputs:
        results: list with one (tokens, weights) pair per text, where tokens is
                 the list of tokens the model saw (after truncation) and
                 weights is an np.ndarray of the same length
    """
    results = None
    ####################################
    # Your implementation starts here. #
    ####################################

    ##################################
    # Your implementation ends here. #
    ##################################
    return results


def save_bundle(bundle, run_dir):
    """Save the weights, vocabulary, and config to run_dir/model.pt (provided)."""
    torch.save(
        {"state_dict": bundle["model"].state_dict(), "vocab": bundle["vocab"], "config": bundle["config"]},
        Path(run_dir) / "model.pt",
    )


def load_bundle(run_dir, device):
    """Load a bundle saved by save_bundle() (provided)."""
    saved = torch.load(Path(run_dir) / "model.pt", map_location=device)
    model = build_model(saved["config"], len(saved["vocab"]))
    model.load_state_dict(saved["state_dict"])
    return {"model": model.to(device).eval(), "vocab": saved["vocab"], "config": saved["config"]}
