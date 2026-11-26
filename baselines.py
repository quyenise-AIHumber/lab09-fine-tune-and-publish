"""Majority and TF-IDF baselines for Lab 09."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

from prepare import sample_train, split_tickets


def fit_majority(train_df):
    """Find the most frequent label in training data."""
    return train_df["label"].value_counts().idxmax()


def fit_tfidf(train_df, seed=42):
    """Train TF-IDF plus logistic regression."""
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(ngram_range=(1, 2)),
            ),
            (
                "logreg",
                LogisticRegression(
                    max_iter=1000,
                    random_state=seed,
                ),
            ),
        ]
    )

    model.fit(train_df["text"], train_df["label"])
    return model


def evaluate_baselines(train_df, val_df, seed=42):
    """Evaluate both models on identical validation rows."""

    majority_label = fit_majority(train_df)
    majority_predictions = [majority_label] * len(val_df)

    tfidf_model = fit_tfidf(train_df, seed=seed)
    tfidf_predictions = tfidf_model.predict(val_df["text"])

    return {
        "most_frequent": accuracy_score(val_df["label"], majority_predictions),
        "tfidf_logreg": accuracy_score(val_df["label"], tfidf_predictions),
    }


def main():
    data = split_tickets(seed=42)

    training = sample_train(
        data["train"],
        n=100,
        seed=42,
    )

    results = evaluate_baselines(
        training,
        data["val"],
        seed=42,
    )

    print("Training rows:", len(training))
    print("Validation rows:", len(data["val"]))

    for method, accuracy in results.items():
        print(f"{method}: {accuracy:.3f}")

    Path("reports").mkdir(exist_ok=True)

    pd.DataFrame(
        [
            {
                "method": method,
                "train_size": 100,
                "seed": 42,
                "validation_accuracy": float(accuracy),
            }
            for method, accuracy in results.items()
        ]
    ).to_csv("reports/baselines_part2.csv", index=False)


if __name__ == "__main__":
    main()
