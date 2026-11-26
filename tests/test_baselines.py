"""Tests for Lab 09 classification baselines."""

from baselines import evaluate_baselines, fit_majority
from prepare import sample_train, split_tickets


def test_majority_comes_from_training_labels():
    data = split_tickets(seed=42)

    train = sample_train(data["train"], 100, seed=42)

    actual = fit_majority(train)

    expected = train["label"].value_counts().idxmax()

    assert actual == expected


def test_tfidf_beats_majority_on_validation():
    data = split_tickets(seed=42)

    train = sample_train(data["train"], 100, seed=42)

    results = evaluate_baselines(
        train,
        data["val"],
        seed=42,
    )

    assert results["tfidf_logreg"] > results["most_frequent"]
