"""Run CNN and RNN EDA reproduction experiments on SST-2.

Place this file at:
    src/run_cnn_rnn_reproduction.py

Run from the project root, for example:
    python -m src.run_cnn_rnn_reproduction --fractions 0.1 1.0 --seeds 13 21 42 87 100 --device cuda --resume

Outputs:
    outputs/cnn_rnn_results.csv
    outputs/cnn_rnn_summary_table.csv
    outputs/cnn_rnn_gain_table.csv
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .data import load_sst2, stratified_fraction
from .eda import EDAConfig, augment_dataset

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
PAD = "<pad>"
UNK = "<unk>"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


@dataclass
class Vocab:
    stoi: dict[str, int]

    @property
    def size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.stoi.get(tok, self.stoi[UNK]) for tok in tokenize(text)[:max_len]]
        if len(ids) < max_len:
            ids.extend([self.stoi[PAD]] * (max_len - len(ids)))
        return ids


def build_vocab(texts: Iterable[str], max_vocab_size: int = 30000, min_freq: int = 1) -> Vocab:
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))
    words = [w for w, c in counts.most_common(max_vocab_size - 2) if c >= min_freq]
    stoi = {PAD: 0, UNK: 1}
    stoi.update({w: i + 2 for i, w in enumerate(words)})
    return Vocab(stoi=stoi)


def make_loader(
    texts: list[str],
    labels: list[int],
    vocab: Vocab,
    max_len: int,
    batch_size: int,
    shuffle: bool,
    device: str,
) -> DataLoader:
    x = torch.tensor([vocab.encode(t, max_len) for t in texts], dtype=torch.long)
    y = torch.tensor(labels, dtype=torch.long)
    ds = TensorDataset(x, y)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=(device == "cuda"),
    )


class TextCNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv = nn.Conv1d(embed_dim, 128, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(128, 20)
        self.fc2 = nn.Linear(20, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)              # batch, seq, dim
        emb = emb.transpose(1, 2)            # batch, dim, seq
        h = self.relu(self.conv(emb))
        h = torch.max(h, dim=2).values       # global max pooling
        h = self.dropout(h)
        h = self.relu(self.fc1(h))
        h = self.dropout(h)
        return self.fc2(h)


class TextRNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(128, 20)
        self.fc2 = nn.Linear(20, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        _, (h_n, _) = self.lstm(emb)
        # h_n shape: num_directions, batch, hidden. Concatenate final forward and backward states.
        h = torch.cat([h_n[-2], h_n[-1]], dim=1)
        h = self.dropout(h)
        h = self.relu(self.fc1(h))
        h = self.dropout(h)
        return self.fc2(h)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> tuple[float, float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    losses = []
    y_true: list[int] = []
    y_pred: list[int] = []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        losses.append(float(loss.item()))
        pred = torch.argmax(logits, dim=1)
        y_true.extend(yb.cpu().numpy().tolist())
        y_pred.extend(pred.cpu().numpy().tolist())
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro"))
    return float(np.mean(losses)), acc, f1


def train_eval_neural(
    model_kind: str,
    train_texts: list[str],
    train_labels: list[int],
    test_texts: list[str],
    test_labels: list[int],
    seed: int,
    device: str,
    max_len: int,
    max_vocab_size: int,
    embed_dim: int,
    batch_size: int,
    epochs: int,
    patience: int,
    lr: float,
) -> dict[str, float]:
    set_seed(seed)

    # Hold out 10 percent of the sampled training data for early stopping.
    tr_texts, val_texts, tr_labels, val_labels = train_test_split(
        train_texts,
        train_labels,
        test_size=0.10,
        stratify=train_labels,
        random_state=seed,
    )

    vocab = build_vocab(tr_texts, max_vocab_size=max_vocab_size, min_freq=1)
    train_loader = make_loader(tr_texts, tr_labels, vocab, max_len, batch_size, True, device)
    val_loader = make_loader(val_texts, val_labels, vocab, max_len, batch_size, False, device)
    test_loader = make_loader(test_texts, test_labels, vocab, max_len, batch_size, False, device)

    if model_kind == "cnn":
        model = TextCNN(vocab.size, embed_dim).to(device)
    elif model_kind == "rnn":
        model = TextRNN(vocab.size, embed_dim).to(device)
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = math.inf
    best_state = None
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        val_loss, val_acc, val_f1 = evaluate(model, val_loader, device)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    _, test_acc, test_f1 = evaluate(model, test_loader, device)
    return {
        "accuracy": test_acc,
        "macro_f1": test_f1,
        "vocab_size": vocab.size,
        "best_val_loss": best_val_loss,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CNN and RNN EDA reproduction on SST-2.")
    parser.add_argument("--models", nargs="+", default=["cnn", "rnn"], choices=["cnn", "rnn"])
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.3, 0.5, 1.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[13, 21, 42, 87, 100])
    parser.add_argument("--num-aug", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--max-vocab-size", type=int, default=30000)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default=None, choices=[None, "cpu", "cuda"])
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def completed_keys(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return set((str(r.model), float(r.fraction), int(r.seed), bool(r.eda)) for r in df.itertuples())


def append_csv(path: Path, row: dict) -> None:
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def write_summary(out_dir: Path) -> None:
    results_path = out_dir / "cnn_rnn_results.csv"
    if not results_path.exists():
        return
    df = pd.read_csv(results_path)
    summary = (
        df.groupby(["model", "fraction", "eda"], as_index=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            n_runs=("seed", "count"),
            n_original_train_mean=("n_original_train", "mean"),
            n_effective_train_mean=("n_effective_train", "mean"),
        )
        .sort_values(["model", "fraction", "eda"])
    )
    summary.to_csv(out_dir / "cnn_rnn_summary_table.csv", index=False)

    rows = []
    for (model, fraction), g in summary.groupby(["model", "fraction"]):
        if set(g["eda"].astype(bool)) != {False, True}:
            continue
        no = g[g["eda"].astype(bool) == False].iloc[0]
        yes = g[g["eda"].astype(bool) == True].iloc[0]
        rows.append(
            {
                "model": model,
                "fraction": fraction,
                "accuracy_no_eda": no["accuracy_mean"],
                "accuracy_eda": yes["accuracy_mean"],
                "accuracy_gain_pp": 100 * (yes["accuracy_mean"] - no["accuracy_mean"]),
                "macro_f1_no_eda": no["macro_f1_mean"],
                "macro_f1_eda": yes["macro_f1_mean"],
                "macro_f1_gain_pp": 100 * (yes["macro_f1_mean"] - no["macro_f1_mean"]),
            }
        )
    gain_cols = [
        "model",
        "fraction",
        "accuracy_no_eda",
        "accuracy_eda",
        "accuracy_gain_pp",
        "macro_f1_no_eda",
        "macro_f1_eda",
        "macro_f1_gain_pp",
    ]
    gain = pd.DataFrame(rows, columns=gain_cols)
    if not gain.empty:
        gain = gain.sort_values(["model", "fraction"])
    gain.to_csv(out_dir / "cnn_rnn_gain_table.csv", index=False)

    # Also print the exact table values needed for the report.
    if not gain.empty:
        print("\nEDA gain table, percentage points:")
        print(gain.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def main() -> None:
    args = parse_args()
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but torch.cuda.is_available() is False.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "cnn_rnn_results.csv"

    config = vars(args).copy()
    config["device_resolved"] = device
    config["dataset"] = "GLUE/SST-2, validation split used as held-out test"
    (out_dir / "cnn_rnn_config_used.json").write_text(json.dumps(config, indent=2))

    print(f"Using device: {device}")
    print("Loading SST-2...")
    ds = load_sst2()
    print(f"Train={len(ds.train_texts):,}; held-out validation/test={len(ds.test_texts):,}")

    eda_cfg = EDAConfig(
        alpha_sr=args.alpha,
        alpha_ri=args.alpha,
        alpha_rs=args.alpha,
        p_rd=args.alpha,
        num_aug=args.num_aug,
    )

    done = completed_keys(results_path) if args.resume else set()
    total = len(args.models) * len(args.fractions) * len(args.seeds) * 2
    pbar = tqdm(total=total, desc="CNN/RNN reproduction runs")

    for model in args.models:
        for fraction in args.fractions:
            for seed in args.seeds:
                base_texts, base_labels = stratified_fraction(ds.train_texts, ds.train_labels, fraction, seed)
                for use_eda in [False, True]:
                    key = (model, float(fraction), int(seed), bool(use_eda))
                    if key in done:
                        pbar.update(1)
                        continue

                    if use_eda:
                        train_texts, train_labels = augment_dataset(base_texts, base_labels, seed, eda_cfg)
                    else:
                        train_texts, train_labels = base_texts, base_labels

                    start = time.time()
                    metrics = train_eval_neural(
                        model_kind=model,
                        train_texts=train_texts,
                        train_labels=train_labels,
                        test_texts=ds.test_texts,
                        test_labels=ds.test_labels,
                        seed=seed,
                        device=device,
                        max_len=args.max_len,
                        max_vocab_size=args.max_vocab_size,
                        embed_dim=args.embedding_dim,
                        batch_size=args.batch_size,
                        epochs=args.epochs,
                        patience=args.patience,
                        lr=args.lr,
                    )
                    row = {
                        "model": model,
                        "fraction": fraction,
                        "seed": seed,
                        "eda": use_eda,
                        "n_original_train": len(base_texts),
                        "n_effective_train": len(train_texts),
                        "accuracy": metrics["accuracy"],
                        "macro_f1": metrics["macro_f1"],
                        "vocab_size": metrics["vocab_size"],
                        "best_val_loss": metrics["best_val_loss"],
                        "elapsed_sec": time.time() - start,
                    }
                    append_csv(results_path, row)
                    pbar.update(1)
                    print(json.dumps(row, indent=2))

                    # Keep summary updated in case the run is interrupted.
                    write_summary(out_dir)

    pbar.close()
    write_summary(out_dir)
    print(f"\nDone. Raw results: {results_path}")
    print(f"Summary: {out_dir / 'cnn_rnn_summary_table.csv'}")
    print(f"Gains: {out_dir / 'cnn_rnn_gain_table.csv'}")


if __name__ == "__main__":
    main()
