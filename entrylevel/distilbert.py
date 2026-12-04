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

from .data import CLASSES, NUM_CLASSES, class_weights
from .evaluate import macro_f1
from .masking import MASK_TOKEN

PRETRAINED = "distilbert-base-uncased"
_ENCODE_BATCH = 1000  # postings per tokenizer call in chunk_encode()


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
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.add_tokens([MASK_TOKEN], special_tokens=True)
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
            "input_ids": list with one 1-D np.int32 array of token ids per chunk,
            "posting_index": np.ndarray of int, shape (num_chunks,), the
                             position in texts of the posting each chunk came from
    """
    chunks = None
    ####################################
    # Your implementation starts here. #
    ####################################
    # Each chunk is kept as a small int32 array, not a list of Python ints: the
    # full training split is ~170k chunks, which as Python ints is over 2 GB, and
    # DataLoader workers slowly copy those pages (refcounts) until the job runs
    # out of memory. Tokenizing in batches also caps the peak while encoding.
    texts = list(texts)
    input_ids, posting_index = [], []
    for start in range(0, len(texts), _ENCODE_BATCH):
        encoded = tokenizer(
            texts[start : start + _ENCODE_BATCH],
            truncation=True,
            max_length=max_length,
            stride=stride,
            return_overflowing_tokens=True,
        )
        input_ids.extend(np.asarray(ids, dtype=np.int32) for ids in encoded["input_ids"])
        posting_index.extend(start + i for i in encoded["overflow_to_sample_mapping"])
    chunks = {
        "input_ids": input_ids,
        "posting_index": np.asarray(posting_index, dtype=np.int64),
    }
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
        self.input_ids = input_ids
        self.labels = np.asarray(labels, dtype=np.int64)
        assert len(self.input_ids) == len(self.labels)
        ##################################
        # Your implementation ends here. #
        ##################################

    def __len__(self):
        ####################################
        # Your implementation starts here. #
        ####################################
        return len(self.input_ids)
        ##################################
        # Your implementation ends here. #
        ##################################

    def __getitem__(self, idx):
        ####################################
        # Your implementation starts here. #
        ####################################
        return self.input_ids[idx], int(self.labels[idx])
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
    max_len = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for row, (ids, _) in enumerate(batch):
        input_ids[row, : len(ids)] = torch.as_tensor(ids, dtype=torch.long)
        attention_mask[row, : len(ids)] = 1
    labels = torch.tensor([label for _, label in batch], dtype=torch.long)
    out = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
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
    model = AutoModelForSequenceClassification.from_pretrained(
        name,
        num_labels=num_labels,
        id2label=dict(enumerate(CLASSES)),
        label2id={label: i for i, label in enumerate(CLASSES)},
    )
    # New rows ([LEVEL]) start at the mean of the pretrained embeddings. This is
    # what transformers' default mean_resizing does (its added noise is scaled
    # by 1e-9), but without its Cholesky check, which fails on torch builds
    # without LAPACK (e.g. AMD's ROCm wheels for Windows).
    old_num_tokens = model.get_input_embeddings().num_embeddings
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    with torch.no_grad():
        weight = model.get_input_embeddings().weight
        weight[old_num_tokens:] = weight[:old_num_tokens].mean(dim=0)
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
    chunk_probs = np.asarray(chunk_probs)
    posting_index = np.asarray(posting_index)
    if mode == "average":
        sums = np.zeros((num_postings, chunk_probs.shape[1]), dtype=np.float64)
        np.add.at(sums, posting_index, chunk_probs)
        counts = np.bincount(posting_index, minlength=num_postings)
        if (counts == 0).any():
            raise ValueError("every posting needs at least one chunk")
        probs = (sums / counts[:, None]).astype(chunk_probs.dtype)
    elif mode == "first":
        postings, first_chunk = np.unique(posting_index, return_index=True)
        if len(postings) != num_postings:
            raise ValueError("every posting needs at least one chunk")
        probs = chunk_probs[first_chunk]  # np.unique sorts, so row i is posting i
    else:
        raise ValueError(f"unknown chunking mode {mode!r}; expected 'average' or 'first'")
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
    use_amp = bool(config.get("fp16")) and device.type == "cuda"
    grad_accum = max(1, int(config.get("grad_accum_steps", 1)))
    seed = int(config.get("seed", 0))

    # 1. Tokenizer and training chunks.
    tokenizer = load_tokenizer(config["pretrained"])
    train_labels = train_df["label_id"].to_numpy()
    chunks = chunk_encode(train_df["text"].tolist(), tokenizer,
                          max_length=config["max_length"], stride=config["stride"])
    input_ids, posting_index = chunks["input_ids"], chunks["posting_index"]
    if config.get("train_chunks", "all") == "first":
        _, keep = np.unique(posting_index, return_index=True)
        input_ids = [input_ids[i] for i in keep]
        posting_index = posting_index[keep]
    dataset = ChunkDataset(input_ids, train_labels[posting_index])
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=partial(collate_chunks, pad_id=tokenizer.pad_token_id),
        num_workers=config.get("num_workers", 0),
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )
    print(f"Training on {len(dataset):,} chunks from {len(train_df):,} postings "
          f"({len(dataset) / max(len(train_df), 1):.2f} chunks per posting)", flush=True)

    # 2. Model, optimizer, and a linear schedule with warmup.
    model = build_model(tokenizer, config["pretrained"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                  weight_decay=config["weight_decay"])
    steps_per_epoch = -(-len(loader) // grad_accum)  # ceiling division
    total_steps = steps_per_epoch * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(config["warmup_fraction"] * total_steps), total_steps)

    # 3. Class weights come from the training postings, not the chunks.
    weight = None
    if config.get("class_weighted_loss"):
        weights = class_weights(train_labels)
        if weights is None:
            raise NotImplementedError("data.class_weights() returned None: finish it first")
        weight = torch.as_tensor(weights, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    # 4. Mixed precision on CUDA only.
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    bundle = {"model": model, "tokenizer": tokenizer, "config": dict(config)}
    val_labels = val_df["label_id"].to_numpy()
    val_texts = val_df["text"].tolist()
    history, best_f1, best_epoch, best_state = [], -1.0, None, None
    log_every = max(1, len(loader) // 20)

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        running_loss, seen = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"]).logits
            loss = loss_fn(logits.float(), batch["labels"])  # loss in float32
            scaler.scale(loss / grad_accum).backward()
            running_loss += loss.item() * len(batch["labels"])
            seen += len(batch["labels"])

            if step % grad_accum == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % log_every == 0:
                elapsed = time.perf_counter() - start
                print(f"  epoch {epoch} step {step}/{len(loader)}: loss {running_loss / seen:.4f}, "
                      f"{elapsed / 60:.1f} min elapsed, ~{elapsed / step * len(loader) / 60:.1f} min/epoch",
                      flush=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start

        # 5. Validation macro-F1 on chunk-averaged predictions. Its time is
        # logged apart: it covers the full val split whatever train_fraction is,
        # so the smoke run's projection must not scale it.
        if device.type == "cuda":
            # Return the training activations' cached blocks before evaluation,
            # which needs differently sized ones (a T4 ran out of memory here).
            torch.cuda.empty_cache()
        val_start = time.perf_counter()
        val_probs = predict_proba(bundle, val_texts, config, device)
        val_seconds = time.perf_counter() - val_start
        val_f1 = macro_f1(val_labels, val_probs.argmax(axis=1))
        if val_f1 is None:
            raise NotImplementedError("evaluate.macro_f1() returned None: finish it first")
        val_f1 = float(val_f1)
        history.append({"epoch": epoch, "train_loss": running_loss / max(seen, 1),
                        "val_macro_f1": val_f1, "seconds": seconds, "val_seconds": val_seconds})
        print(f"Epoch {epoch}: train loss {history[-1]['train_loss']:.4f}, "
              f"val macro-F1 {val_f1:.4f}, train {seconds / 60:.1f} min, "
              f"val {val_seconds / 60:.1f} min", flush=True)

        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            if run_dir is not None:
                # If the job hits its time limit, the best epoch so far survives here.
                checkpoint_dir = Path(run_dir) / "checkpoint_best"
                model.save_pretrained(checkpoint_dir)
                tokenizer.save_pretrained(checkpoint_dir)
                with open(checkpoint_dir / "history.json", "w", encoding="utf-8") as f:
                    json.dump({"best_epoch": best_epoch, "history": history}, f, indent=2)

    model.load_state_dict(best_state)
    model.eval()
    info = {"best_epoch": best_epoch, "best_val_macro_f1": best_f1, "history": history}
    ##################################
    # Your implementation ends here. #
    ##################################
    return bundle, info


def predict_proba(bundle, texts, config, device, batch_size=32):
    """Return probabilities per posting, shape (len(texts), NUM_CLASSES).

    Chunk the texts, take the softmax of each chunk's logits, and combine the
    chunks with aggregate_chunks(mode=config["chunking"]).
    """
    probs = None
    ####################################
    # Your implementation starts here. #
    ####################################
    model, tokenizer = bundle["model"], bundle["tokenizer"]
    use_amp = bool(config.get("fp16")) and device.type == "cuda"
    chunks = chunk_encode(texts, tokenizer, max_length=config["max_length"], stride=config["stride"])
    input_ids = chunks["input_ids"]
    # Batch chunks of similar length together, so that little time goes to padding.
    order = np.argsort([len(ids) for ids in input_ids], kind="stable")
    collate = partial(collate_chunks, pad_id=tokenizer.pad_token_id)
    chunk_probs = np.zeros((len(input_ids), model.config.num_labels), dtype=np.float32)

    was_training = model.training
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            batch = collate([(input_ids[i], 0) for i in idx])
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=batch["input_ids"].to(device),
                               attention_mask=batch["attention_mask"].to(device)).logits
            chunk_probs[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    model.train(was_training)

    probs = aggregate_chunks(chunk_probs, chunks["posting_index"], len(texts),
                             mode=config.get("chunking", "average"))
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
    # A frozen model has never seen [LEVEL], so the masked spans become the
    # tokenizer's own [MASK] token, which the pretrained encoder does know.
    tokenizer = AutoTokenizer.from_pretrained(config["pretrained"])
    texts = [text.replace(MASK_TOKEN, tokenizer.mask_token) for text in texts]
    encoder = AutoModel.from_pretrained(config["pretrained"]).to(device).eval()
    use_amp = bool(config.get("fp16")) and device.type == "cuda"

    chunks = chunk_encode(texts, tokenizer, max_length=config["max_length"], stride=config["stride"])
    input_ids = chunks["input_ids"]
    order = np.argsort([len(ids) for ids in input_ids], kind="stable")
    collate = partial(collate_chunks, pad_id=tokenizer.pad_token_id)
    chunk_features = np.zeros((len(input_ids), encoder.config.hidden_size), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            batch = collate([(input_ids[i], 0) for i in idx])
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                hidden = encoder(input_ids=batch["input_ids"].to(device),
                                 attention_mask=batch["attention_mask"].to(device)).last_hidden_state
            chunk_features[idx] = hidden[:, 0].float().cpu().numpy()

    features = aggregate_chunks(chunk_features, chunks["posting_index"], len(texts),
                                mode=config.get("chunking", "average")).astype(np.float32)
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
