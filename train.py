"""Train and compare Simple RNN vs LSTM for Twitter sentiment analysis.

Dataset : Twitter US Airline Sentiment (data/Tweets.csv, 14,640 tweets)
Labels  : negative / neutral / positive
Split   : stratified 80% train / 10% validation / 10% test (seed 42)
          Duplicate tweet texts are removed before splitting so the same
          text can never appear in both train and test.
Models  : Embedding(100) -> RNN(128) / LSTM(128) -> Dropout -> Linear(3)
          Balanced class weights are used because the dataset is imbalanced
          (about 63% negative). Early stopping on validation macro-F1.

Outputs : models/*.pt, models/vocab.json, models/config.json,
          results/metrics.json, results/*.png, results/classification_report.txt

Run:  python train.py
"""

import json
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset

from src.model import build_model
from src.preprocessing import LABELS, LABEL_TO_IDX, Vocab, tokenize

ROOT = Path(__file__).resolve().parent
SEED = 42
MAX_LEN = 40
VOCAB_SIZE = 10000
EMBED_DIM = 100
HIDDEN_DIM = 128
DROPOUT = 0.3
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_EPOCHS = 15
PATIENCE = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TweetDataset(Dataset):
    def __init__(self, encoded, labels):
        self.encoded = encoded
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        ids = self.encoded[idx]
        length = max(1, sum(1 for i in ids if i != 0))
        return (torch.tensor(ids, dtype=torch.long),
                torch.tensor(length, dtype=torch.long),
                torch.tensor(self.labels[idx], dtype=torch.long))


def run_epoch(model, loader, criterion, optimizer=None):
    """One pass over the data. Trains if optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, all_true, all_pred = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, lengths, y in loader:
            x, lengths, y = x.to(DEVICE), lengths.to(DEVICE), y.to(DEVICE)
            logits = model(x, lengths)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * len(y)
            all_true.extend(y.cpu().tolist())
            all_pred.extend(logits.argmax(1).cpu().tolist())
    n = len(all_true)
    return (total_loss / n,
            accuracy_score(all_true, all_pred),
            f1_score(all_true, all_pred, average="macro", zero_division=0),
            all_true, all_pred)


def train_one(cell, train_loader, val_loader, vocab_size, class_weights):
    set_seed()
    model = build_model(cell, vocab_size, EMBED_DIM, HIDDEN_DIM,
                        len(LABELS), DROPOUT).to(DEVICE)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32).to(DEVICE))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {"train_loss": [], "train_acc": [], "val_loss": [],
               "val_acc": [], "val_f1": []}
    best_val_f1, best_state, bad_epochs = -1.0, None, 0
    print(f"\n=== Training {cell.upper()} ===")
    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc, _, _, _ = run_epoch(model, train_loader, criterion,
                                             optimizer)
        va_loss, va_acc, va_f1, _, _ = run_epoch(model, val_loader, criterion)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["val_f1"].append(va_f1)
        print(f"epoch {epoch:2d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
              f"| val loss {va_loss:.4f} acc {va_acc:.4f} macro-F1 {va_f1:.4f} "
              f"| {time.time() - t0:.0f}s")
        if va_f1 > best_val_f1 + 1e-4:
            best_val_f1 = va_f1
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"early stopping at epoch {epoch}")
                break
    model.load_state_dict(best_state)
    return model, history


def plot_curves(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for cell, hist in histories.items():
        epochs = range(1, len(hist["train_loss"]) + 1)
        axes[0].plot(epochs, hist["train_loss"], marker="o",
                     label=f"{cell.upper()} train")
        axes[0].plot(epochs, hist["val_loss"], marker="s", linestyle="--",
                     label=f"{cell.upper()} val")
        axes[1].plot(epochs, hist["train_acc"], marker="o",
                     label=f"{cell.upper()} train")
        axes[1].plot(epochs, hist["val_acc"], marker="s", linestyle="--",
                     label=f"{cell.upper()} val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), [label.title() for label in LABELS])
    ax.set_yticks(range(3), [label.title() for label in LABELS])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm.tolist()


def plot_class_distribution(counts, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#c0392b", "#7f8c8d", "#27ae60"]
    bars = ax.bar([label.title() for label in LABELS],
                  [counts[label] for label in LABELS], color=colors)
    total = sum(counts.values())
    for bar, label in zip(bars, LABELS):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 150,
                f"{counts[label]:,}\n({counts[label] / total:.1%})",
                ha="center")
    ax.set_ylabel("Number of tweets")
    ax.set_title("Class distribution (full dataset)")
    ax.set_ylim(0, max(counts.values()) * 1.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    set_seed()
    torch.set_num_threads(os.cpu_count() or 1)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    df = pd.read_csv(ROOT / "data" / "Tweets.csv")
    df = df[["text", "airline_sentiment"]].dropna()
    raw_counts = df["airline_sentiment"].value_counts().to_dict()
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"dataset: {len(df):,} tweets after removing duplicate texts "
          f"(raw counts: {raw_counts})")
    print("label counts:", df["airline_sentiment"].value_counts().to_dict())

    df["tokens"] = df["text"].apply(tokenize)
    df = df[df["tokens"].str.len() > 0].reset_index(drop=True)
    y = df["airline_sentiment"].map(LABEL_TO_IDX).to_numpy()

    idx = np.arange(len(df))
    train_idx, temp_idx = train_test_split(
        idx, test_size=0.20, random_state=SEED, stratify=y)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=SEED, stratify=y[temp_idx])
    print(f"split: train {len(train_idx):,} | val {len(val_idx):,} | "
          f"test {len(test_idx):,}")

    vocab = Vocab.build(df["tokens"].iloc[train_idx],
                        max_size=VOCAB_SIZE, max_len=MAX_LEN)
    print(f"vocabulary size: {len(vocab):,}")
    encoded = [vocab.encode_tokens(tokens) for tokens in df["tokens"]]

    def make_loader(indices, shuffle):
        ds = TweetDataset([encoded[i] for i in indices], y[indices])
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = make_loader(train_idx, shuffle=True)
    val_loader = make_loader(val_idx, shuffle=False)
    test_loader = make_loader(test_idx, shuffle=False)

    class_weights = compute_class_weight(
        "balanced", classes=np.array([0, 1, 2]), y=y[train_idx])
    print("class weights (negative/neutral/positive):",
          np.round(class_weights, 3).tolist())

    plot_class_distribution(
        {label: int(raw_counts[label]) for label in LABELS},
        ROOT / "results" / "class_distribution.png")

    criterion_plain = nn.CrossEntropyLoss()
    results, histories, models = {}, {}, {}
    report_lines = []
    for cell in ("rnn", "lstm"):
        model, history = train_one(cell, train_loader, val_loader,
                                   len(vocab), class_weights)
        models[cell], histories[cell] = model, history
        _, val_acc, val_f1, _, _ = run_epoch(model, val_loader,
                                             criterion_plain)
        _, test_acc, test_f1, y_true, y_pred = run_epoch(
            model, test_loader, criterion_plain)
        report = classification_report(
            y_true, y_pred, target_names=[l.title() for l in LABELS],
            digits=4, zero_division=0)
        cm = plot_confusion(y_true, y_pred,
                            f"{cell.upper()} confusion matrix (test set)",
                            ROOT / "results" / f"confusion_matrix_{cell}.png")
        results[cell] = {
            "val_accuracy": round(float(val_acc), 4),
            "val_macro_f1": round(float(val_f1), 4),
            "test_accuracy": round(float(test_acc), 4),
            "test_macro_f1": round(float(test_f1), 4),
            "test_confusion_matrix": cm,
            "epochs_trained": len(history["train_loss"]),
        }
        report_lines.append(f"===== {cell.upper()} (test set) =====\n{report}")
        print(f"{cell.upper()}: val acc {val_acc:.4f} macro-F1 {val_f1:.4f} | "
              f"test acc {test_acc:.4f} macro-F1 {test_f1:.4f}")
        torch.save(model.state_dict(), ROOT / "models" / f"{cell}_model.pt")

    plot_curves(histories, ROOT / "results" / "training_curves.png")
    (ROOT / "results" / "classification_report.txt").write_text(
        "\n".join(report_lines), encoding="utf-8")

    best_cell = max(results, key=lambda c: results[c]["val_macro_f1"])
    torch.save(models[best_cell].state_dict(),
               ROOT / "models" / "best_model.pt")
    vocab.save(ROOT / "models" / "vocab.json")
    config = {
        "best_model": best_cell,
        "labels": LABELS,
        "max_len": MAX_LEN,
        "vocab_size": len(vocab),
        "embed_dim": EMBED_DIM,
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
    }
    (ROOT / "models" / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8")

    metrics = {
        "dataset": {
            "name": "Twitter US Airline Sentiment",
            "total_tweets_raw": int(sum(raw_counts.values())),
            "tweets_after_dedup": int(len(df)),
            "label_counts_raw": {k: int(v) for k, v in raw_counts.items()},
            "split": {"train": int(len(train_idx)), "val": int(len(val_idx)),
                      "test": int(len(test_idx))},
            "vocab_size": len(vocab),
        },
        "models": results,
        "best_model_by_val_macro_f1": best_cell,
    }
    (ROOT / "results" / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nbest model by validation macro-F1: {best_cell.upper()}")
    print("saved: models/, results/metrics.json, results/*.png")


if __name__ == "__main__":
    main()
