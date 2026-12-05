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
    tokens = re.findall(r"\[level\]|\b\w+\b", text.lower())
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
    counts = Counter()
    for tokens in token_lists:
        counts.update(tokens)

    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}

    for word, freq in counts.most_common():
        if len(vocab) >= max_size:
            break
        if freq < min_freq:
            continue
        if word not in vocab:
            vocab[word] = len(vocab)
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
    ids = [vocab.get(token, UNK_ID) for token in tokens[:max_len]]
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
        self.encoded_texts = [
            torch.tensor(encode(tokenize(text), vocab, max_len=max_len), dtype=torch.long)
            for text in texts
        ]
        self.labels = [int(label) for label in labels]
        ##################################
        # Your implementation ends here. #
        ##################################

    def __len__(self):
        ####################################
        # Your implementation starts here. #
        ####################################
        return len(self.labels)
        ##################################
        # Your implementation ends here. #
        ##################################

    def __getitem__(self, idx):
        """Return (ids, label): a LongTensor of shape (length,) and an int."""
        ####################################
        # Your implementation starts here. #
        ####################################
        return self.encoded_texts[idx], self.labels[idx]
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
    id_seqs, label_list = zip(*batch)

    # Guard against empty sequences so lengths are at least 1 (required by pack_padded_sequence)
    safe_seqs = [
        seq if len(seq) > 0 else torch.tensor([UNK_ID], dtype=torch.long)
        for seq in id_seqs
    ]

    lengths = torch.tensor([len(seq) for seq in safe_seqs], dtype=torch.long)
    ids = pad_sequence(safe_seqs, batch_first=True, padding_value=PAD_ID)
    labels = torch.tensor(label_list, dtype=torch.long)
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
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn_score = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.classifier = nn.Linear(2 * hidden_dim, num_classes)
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
        B, T = ids.shape

        embedded = self.dropout(self.embedding(ids))  # (B, T, embed_dim)

        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=T
        )  # (B, T, 2 * hidden_dim)
        lstm_out = self.dropout(lstm_out)

        scores = self.attn_score(lstm_out).squeeze(-1)  # (B, T)

        # Mask out padded positions before softmax
        positions = torch.arange(T, device=ids.device).unsqueeze(0)  # (1, T)
        pad_mask = positions >= lengths.to(ids.device).unsqueeze(1)  # (B, T)
        scores = scores.masked_fill(pad_mask, float("-inf"))

        attention = torch.softmax(scores, dim=-1)  # (B, T)

        # Weighted sum of BiLSTM outputs: (B, 1, T) @ (B, T, 2*H) -> (B, 2*H)
        context = torch.bmm(attention.unsqueeze(1), lstm_out).squeeze(1)
        logits = self.classifier(self.dropout(context))  # (B, num_classes)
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
    train_texts = train_df["text"].tolist()
    train_labels = train_df["label_id"].tolist()
    val_texts = val_df["text"].tolist()
    val_labels = val_df["label_id"].tolist()

    train_token_lists = [tokenize(t) for t in train_texts]
    vocab = build_vocab(
        train_token_lists,
        max_size=config["vocab_size"],
        min_freq=config["min_freq"],
    )

    max_len = config["max_len"]
    batch_size = config["batch_size"]
    num_workers = config.get("num_workers", 0)

    train_ds = PostingDataset(train_texts, train_labels, vocab, max_len=max_len)
    val_ds = PostingDataset(val_texts, val_labels, vocab, max_len=max_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=num_workers,
    )

    # 2. build_model(config, len(vocab)).to(device), torch.optim.Adam, and
    #    nn.CrossEntropyLoss(weight=...) with class_weights() of the training
    #    labels if config["class_weighted_loss"].
    model = build_model(config, len(vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    if config.get("class_weighted_loss", False):
        weights = class_weights(train_labels)
        if not isinstance(weights, torch.Tensor):
            weights = torch.tensor(weights, dtype=torch.float32)
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    # 3. Each epoch: train, clipping gradients (config["grad_clip"]), then
    #    compute the validation macro-F1.
    best_val_f1 = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    history = []

    for epoch in range(1, config["max_epochs"] + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        total_samples = 0

        for ids, lengths, labels in train_loader:
            ids = ids.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits, _ = model(ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()

            if config.get("grad_clip") is not None:
                nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])

            optimizer.step()

            bs = labels.size(0)
            total_loss += loss.item() * bs
            total_samples += bs

        train_loss = total_loss / max(total_samples, 1)

        # Validation evaluation
        model.eval()
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for ids, lengths, labels in val_loader:
                ids = ids.to(device)
                lengths = lengths.to(device)
                logits, _ = model(ids, lengths)
                preds = logits.argmax(dim=-1).cpu().numpy()
                all_preds.extend(preds)
                all_targets.extend(labels.numpy())

        val_macro_f1 = macro_f1(all_targets, all_preds)
        elapsed = time.time() - t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_macro_f1": val_macro_f1,
                "seconds": elapsed,
            }
        )

        # 4. Keep a copy of the best state_dict (copy.deepcopy), and stop after
        #    config["patience"] epochs without improvement.
        if val_macro_f1 > best_val_f1:
                best_val_f1 = val_macro_f1
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config["patience"]:
                break

    # 5. Load the best weights back before returning.
    model.load_state_dict(best_state)
    model.eval()

    bundle = {"model": model, "vocab": vocab, "config": config}
    info = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "history": history,
    }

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
    model = bundle["model"].to(device)
    vocab = bundle["vocab"]
    cfg = config if config is not None else bundle["config"]
    max_len = cfg.get("max_len", 512)

    dummy_labels = [0] * len(texts)
    dataset = PostingDataset(texts, dummy_labels, vocab, max_len=max_len)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )

    model.eval()
    all_probs = []
    with torch.no_grad():
        for ids, lengths, _ in loader:
            ids = ids.to(device)
            lengths = lengths.to(device)
            logits, _ = model(ids, lengths)
            batch_probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(batch_probs)

    if len(all_probs) > 0:
        probs = np.concatenate(all_probs, axis=0)
    else:
        probs = np.empty((0, NUM_CLASSES), dtype=np.float32)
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
    model = bundle["model"].to(device)
    vocab = bundle["vocab"]
    max_len = bundle["config"].get("max_len", 512)

    model.eval()
    results = []
    with torch.no_grad():
        for text in texts:
            tokens = tokenize(text)[:max_len]
            if len(tokens) == 0:
                results.append(([], np.array([], dtype=np.float32)))
                continue

            token_ids = encode(tokens, vocab, max_len=max_len)
            ids = torch.tensor([token_ids], dtype=torch.long, device=device)
            lengths = torch.tensor([len(token_ids)], dtype=torch.long)

            _, attn = model(ids, lengths)
            weights = attn[0, : len(tokens)].cpu().numpy()
            results.append((tokens, weights))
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
