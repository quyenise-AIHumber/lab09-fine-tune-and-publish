
"""Evaluation helpers for Lab 09; never fit models on evaluation rows."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from finetune import ID_TO_LABEL, MAX_LENGTH
from tickets_data import LABELS

plt.switch_backend("Agg")


def score_predictions(true_labels, predicted_labels):
    """Return accuracy and macro F1 for the four support queues."""
    return {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "macro_f1": float(
            f1_score(true_labels, predicted_labels, labels=LABELS, average="macro", zero_division=0)
        ),
    }


def predict_transformer(model, tokenizer, texts, batch_size=16):
    """Predict queue names without updating weights or returning test labels."""
    model.eval()
    device = next(model.parameters()).device
    predictions = []
    values = [str(text) for text in texts]

    for start in range(0, len(values), batch_size):
        batch = tokenizer(
            values[start : start + batch_size],
            padding=True,  # pad to longest message *in this batch*
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            indices = model(**batch).logits.argmax(dim=1).cpu().tolist()
        predictions.extend(ID_TO_LABEL[int(index)] for index in indices)

    return predictions


def save_learning_curve(results, destination):
    """Plot mean validation accuracy with min/max bands over training seeds."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    methods = ["most_frequent", "tfidf_logreg", "head", "full"]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))

    for method in methods:
        rows = results.loc[results["method"] == method]
        if rows.empty:
            continue
        summary = (
            rows.groupby("train_size")["val_accuracy"]
            .agg(["mean", "min", "max"])
            .sort_index()
        )
        x = summary.index.to_numpy(dtype=int)
        ax.plot(x, summary["mean"].to_numpy(), marker="o", label=method)
        ax.fill_between(
            x,
            summary["min"].to_numpy(dtype=float),
            summary["max"].to_numpy(dtype=float),
            alpha=0.15,
        )

    ax.set(xlabel="Training examples", ylabel="Validation accuracy", ylim=(0, 1.02))
    ax.set_title("Ticket classification: data-size learning curves")
    ax.grid(alpha=0.2)
    ax.legend(title="Method", loc="lower right")
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def save_confusion_matrix(true_labels, predicted_labels, destination):
    """Save a 4-by-4 count matrix for the validation-selected final method."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(true_labels, predicted_labels, labels=LABELS)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(np.arange(len(LABELS)), labels=LABELS, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(LABELS)), labels=LABELS)
    ax.set_xlabel("Predicted queue")
    ax.set_ylabel("Actual queue")
    ax.set_title("Held-out test: confusion matrix")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)
