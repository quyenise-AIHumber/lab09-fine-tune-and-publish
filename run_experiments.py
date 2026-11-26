
"""Lab 09 comparison: validation grid first, then one final held-out evaluation.

Run `python run_experiments.py --stage grid` for all 36 validation runs.
Only after inspecting results run `python run_experiments.py --stage final`.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from sklearn.metrics import accuracy_score

from baselines import fit_majority, fit_tfidf
from evaluate import (
    predict_transformer,
    save_confusion_matrix,
    save_learning_curve,
    score_predictions,
)
from finetune import train_finetune
from prepare import sample_train, split_tickets
from tickets_data import LABELS

REPORTS = Path(__file__).resolve().parent / "reports"
OWN_MESSAGES = Path(__file__).resolve().parent / "data" / "own_messages.csv"
MODEL_DIR = Path(__file__).resolve().parent / "model"
SPLIT_SEED = 42
FINAL_SEED = 42  # predeclared; NOT picked using held-out test performance
SIZES = (100, 200, 400)
SEEDS = (42, 43, 44)
METHODS = ("most_frequent", "tfidf_logreg", "head", "full")
EPOCHS = 3
LEARNING_RATE = 2e-5
BATCH_SIZE = 8


def sample_id(train_df):
    """Prove all methods within a seed/size use exactly the same rows."""
    encoded = ",".join(str(x) for x in sorted(train_df["ticket_id"])).encode()
    return hashlib.sha256(encoded).hexdigest()[:12]


def append_unique(path, row, key_columns):
    """Write after each run so interrupted grids can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame()
    new = pd.DataFrame([row])
    if not existing.empty:
        same = pd.Series(True, index=existing.index)
        for field in key_columns:
            same &= existing[field].astype(str) == str(row[field])
        existing = existing.loc[~same]
    output = pd.concat([existing, new], ignore_index=True)
    temporary = path.with_name(path.name + ".tmp")
    output.to_csv(temporary, index=False)
    temporary.replace(path)


def has_run(path, method, size, seed, fingerprint):
    if not path.exists():
        return False
    rows = pd.read_csv(path)
    found = rows.loc[
        (rows["method"] == method)
        & (rows["train_size"] == size)
        & (rows["seed"] == seed)
    ]
    if found.empty:
        return False
    if len(found) != 1 or found.iloc[0]["sample_id"] != fingerprint:
        raise ValueError("Existing results do not match the current sample; investigate.")
    return True


def grid_run(smoke=False):
    """No test or own-message predictions are made anywhere in this stage."""
    REPORTS.mkdir(exist_ok=True, parents=True)
    splits = split_tickets(seed=SPLIT_SEED)
    training_pool, validation = splits["train"], splits["val"]
    sizes = (32,) if smoke else SIZES
    seeds = (42,) if smoke else SEEDS
    epochs = 1 if smoke else EPOCHS
    results_path = REPORTS / ("results_smoke.csv" if smoke else "results.csv")
    epochs_path = REPORTS / ("epochs_smoke.csv" if smoke else "epochs.csv")

    for n in sizes:
        for seed in seeds:
            training = sample_train(training_pool, n=n, seed=seed)
            fingerprint = sample_id(training)
            print(f"\nTraining size={n}, seed={seed}, sample={fingerprint}")
            for method in METHODS:
                if has_run(results_path, method, n, seed, fingerprint):
                    print(f"  {method}: existing result found - skip")
                    continue

                start = perf_counter()
                if method == "most_frequent":
                    majority = fit_majority(training)
                    predictions = [majority] * len(validation)
                    best_epoch = None
                    train_loss = None
                    val_loss = None
                elif method == "tfidf_logreg":
                    classifier = fit_tfidf(training, seed=seed)
                    predictions = classifier.predict(validation["text"])
                    best_epoch = None
                    train_loss = None
                    val_loss = None
                else:
                    model, tokenizer, history, best_epoch = train_finetune(
                        training,
                        validation,
                        mode=method,
                        seed=seed,
                        epochs=epochs,
                        learning_rate=LEARNING_RATE,
                        batch_size=BATCH_SIZE,
                    )
                    predictions = predict_transformer(
                        model, tokenizer, validation["text"]
                    )
                    chosen = history.loc[history["epoch"] == best_epoch].iloc[0]
                    train_loss = float(chosen["train_loss"])
                    val_loss = float(chosen["val_loss"])
                    for _, h in history.iterrows():
                        append_unique(
                            epochs_path,
                            {
                                "method": method,
                                "train_size": n,
                                "seed": seed,
                                "epoch": int(h["epoch"]),
                                "train_loss": float(h["train_loss"]),
                                "val_loss": float(h["val_loss"]),
                                "val_accuracy": float(h["val_accuracy"]),
                            },
                            ["method", "train_size", "seed", "epoch"],
                        )
                    measured_accuracy = accuracy_score(validation["label"], predictions)
                    assert abs(float(chosen["val_accuracy"]) - measured_accuracy) < 1e-8
                    del model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                scores = score_predictions(validation["label"], predictions)
                row = {
                    "method": method,
                    "train_size": n,
                    "seed": seed,
                    "sample_id": fingerprint,
                    "val_accuracy": scores["accuracy"],
                    "val_macro_f1": scores["macro_f1"],
                    "best_epoch": best_epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "epochs_budget": epochs if method in ("head", "full") else 0,
                    "learning_rate": LEARNING_RATE if method in ("head", "full") else None,
                    "seconds": round(perf_counter() - start, 2),
                }
                append_unique(
                    results_path, row, ["method", "train_size", "seed"]
                )
                print(f"  {method}: val accuracy={scores['accuracy']:.3f}")

    results = pd.read_csv(results_path)
    needed = len(sizes) * len(seeds) * len(METHODS)
    assert len(results) == needed, f"Expected {needed} experiment rows."
    chart_path = REPORTS / (
        "learning_curve_smoke.png" if smoke else "learning_curve.png"
    )
    save_learning_curve(results, chart_path)
    summary = (
        results.groupby(["method", "train_size"])["val_accuracy"]
        .agg(mean="mean", minimum="min", maximum="max")
        .reset_index()
        .sort_values(["train_size", "method"])
    )
    summary.to_csv(
        REPORTS / ("summary_smoke.csv" if smoke else "summary.csv"),
        index=False,
    )
    print("\nValidation-only accuracy summary (mean/min/max):")
    print(summary.round(3).to_string(index=False))
    print("Test and your 40 messages were NOT accessed for scoring.")
    print("Saved:", results_path, chart_path)


def pick_by_validation(rows):
    """Rank methods without ever consulting test or own-message scores."""
    summary = (
        rows.groupby("method")[["val_accuracy", "val_macro_f1"]]
        .mean()
        .reset_index()
    )
    simplicity = {"most_frequent": 0, "tfidf_logreg": 1, "head": 2, "full": 3}
    summary["simplicity"] = summary["method"].map(simplicity)
    ranked = summary.sort_values(
        ["val_accuracy", "val_macro_f1", "simplicity"],
        ascending=[False, False, True],
    )
    return str(ranked.iloc[0]["method"]), ranked


def load_own_messages():
    own = pd.read_csv(OWN_MESSAGES)
    if list(own.columns) != ["text", "label"] or len(own) != 40:
        raise ValueError("Own-message CSV must have 40 rows and columns text,label.")
    if any((own["label"] == label).sum() != 10 for label in LABELS):
        raise ValueError("Own-message CSV must contain ten rows per label.")
    if own["text"].isna().any() or own["text"].str.strip().eq("").any():
        raise ValueError("Own-message CSV contains empty messages.")
    return own


def final_run():
    """Freeze choice by validation before any held-out scoring."""
    grid_path = REPORTS / "results.csv"
    if not grid_path.exists():
        raise FileNotFoundError("Run the full validation grid before --stage final.")
    results = pd.read_csv(grid_path)
    expected_keys = {(m, n, s) for m in METHODS for n in SIZES for s in SEEDS}
    actual_keys = set(zip(results.method, results.train_size, results.seed, strict=True))
    if len(results) != 36 or actual_keys != expected_keys:
        raise ValueError("Expected exactly 36 unique validation-grid runs.")

    largest = results.loc[results["train_size"] == max(SIZES)]
    selected, ranking = pick_by_validation(largest)
    best_baseline, _ = pick_by_validation(
        largest.loc[largest["method"].isin(("most_frequent", "tfidf_logreg"))]
    )
    best_finetuned, _ = pick_by_validation(
        largest.loc[largest["method"].isin(("head", "full"))]
    )
    print("Selection uses ONLY the mean validation results at 400 examples:")
    print(ranking.round(3).to_string(index=False))
    print("Overall selected:", selected)
    print("Best simple baseline:", best_baseline)
    print("Best DistilBERT variant:", best_finetuned)
    print("Predeclared final training seed:", FINAL_SEED)

    # Refit a single deterministic instance for each method on the SAME 400 rows.
    partitions = split_tickets(seed=SPLIT_SEED)
    train = sample_train(partitions["train"], n=max(SIZES), seed=FINAL_SEED)
    majority_label = fit_majority(train)
    tfidf_model = fit_tfidf(train, seed=FINAL_SEED)
    model, tokenizer, history, best_epoch = train_finetune(
        train,
        partitions["val"],
        mode=best_finetuned,
        seed=FINAL_SEED,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE,
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MODEL_DIR)
    history.to_csv(REPORTS / "final_finetuned_history.csv", index=False)

    # NO model selection, hyperparameter changes, or retraining after this point.
    test = partitions["test"]
    own = load_own_messages()
    test_predictions = {
        "most_frequent": [majority_label] * len(test),
        "tfidf_logreg": list(tfidf_model.predict(test["text"])),
        best_finetuned: predict_transformer(model, tokenizer, test["text"]),
    }
    own_predictions = {
        "most_frequent": [majority_label] * len(own),
        "tfidf_logreg": list(tfidf_model.predict(own["text"])),
        best_finetuned: predict_transformer(model, tokenizer, own["text"]),
    }

    results_final = {
        "selection_basis": "highest mean validation accuracy at 400 examples over seeds 42,43,44; macro F1 tie-break",
        "selected_method": selected,
        "best_baseline": best_baseline,
        "best_finetuned_method": best_finetuned,
        "final_training_seed": FINAL_SEED,
        "final_training_examples": max(SIZES),
        "finetuned_best_epoch": int(best_epoch),
        "methods": {},
    }
    for method in test_predictions:
        test_score = score_predictions(test["label"], test_predictions[method])
        own_score = score_predictions(own["label"], own_predictions[method])
        results_final["methods"][method] = {"test": test_score, "own_40": own_score}
        print(f"  {method}: test={test_score}, own40={own_score}")

    save_confusion_matrix(
        test["label"], test_predictions[selected], REPORTS / "confusion_matrix.png"
    )
    pd.DataFrame({
        "ticket_id": test["ticket_id"],
        "text": test["text"],
        "actual": test["label"],
        "predicted": test_predictions[selected],
    }).to_csv(REPORTS / "test_predictions.csv", index=False)
    pd.DataFrame({
        "text": own["text"],
        "actual": own["label"],
        "predicted": own_predictions[selected],
    }).to_csv(REPORTS / "own_predictions.csv", index=False)
    with (REPORTS / "final.json").open("w", encoding="utf-8") as file:
        json.dump(results_final, file, indent=2)
    print("\nFinal results saved to reports/final.json and reports/confusion_matrix.png")
    print("Publishing checkpoint saved to ignored local model/ directory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["grid", "final"], default="grid")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "final":
        if args.smoke:
            parser.error("--smoke is only for the validation grid")
        final_run()
    else:
        grid_run(smoke=args.smoke)


if __name__ == "__main__":
    main()
