"""Lab 09: automated tests for data preparation."""

import pytest

from prepare import sample_train, split_tickets
from tickets_data import LABELS, make_tickets


# TEST 1: Correct split sizes and no overlapping IDs
@pytest.mark.parametrize("seed", [42, 43, 44])
def test_split_sizes_and_no_overlap(seed):
    data = split_tickets(seed=seed)

    assert len(data["train"]) == 720
    assert len(data["val"]) == 240
    assert len(data["test"]) == 240

    ids = {name: set(frame["ticket_id"]) for name, frame in data.items()}

    assert ids["train"].isdisjoint(ids["val"])
    assert ids["train"].isdisjoint(ids["test"])
    assert ids["val"].isdisjoint(ids["test"])

    # All 1,200 original tickets must be accounted for
    original_ids = set(make_tickets()["ticket_id"])

    assert ids["train"] | ids["val"] | ids["test"] == original_ids


# TEST 2: Stratified splits preserve label proportions
@pytest.mark.parametrize("seed", [42, 43, 44])
def test_stratified_label_distribution(seed):
    original = make_tickets()
    data = split_tickets(seed=seed)

    original_mix = original["label"].value_counts(normalize=True)

    for frame in data.values():
        actual_mix = frame["label"].value_counts(normalize=True)

        assert set(frame["label"]) == set(LABELS)

        for label in LABELS:
            difference = abs(actual_mix[label] - original_mix[label])

            assert difference < 0.02


# TEST 3: Same seed creates identical partitions
def test_split_is_reproducible():
    first = split_tickets(seed=42)
    second = split_tickets(seed=42)

    for name in ("train", "val", "test"):
        assert first[name]["ticket_id"].tolist() == (second[name]["ticket_id"].tolist())


# TEST 4: Samples have correct sizes and use train only
@pytest.mark.parametrize("n", [100, 200, 400])
def test_sample_size_and_training_membership(n):
    data = split_tickets(seed=42)

    sample = sample_train(
        data["train"],
        n=n,
        seed=42,
    )

    train_ids = set(data["train"]["ticket_id"])
    sample_ids = set(sample["ticket_id"])

    assert len(sample) == n
    assert len(sample_ids) == n
    assert sample_ids.issubset(train_ids)
    assert set(sample["label"]) == set(LABELS)


# TEST 5: Small samples remain stratified
@pytest.mark.parametrize("n", [100, 200, 400])
def test_sample_preserves_label_proportions(n):
    data = split_tickets(seed=42)

    train_mix = data["train"]["label"].value_counts(normalize=True)

    sample = sample_train(
        data["train"],
        n=n,
        seed=42,
    )

    sample_mix = sample["label"].value_counts(normalize=True)

    for label in LABELS:
        difference = abs(sample_mix[label] - train_mix[label])

        assert difference < 0.04


# TEST 6: Same sample seed returns identical ticket IDs
def test_sample_is_reproducible():
    train = split_tickets(seed=42)["train"]

    sample_a = sample_train(train, 200, seed=42)
    sample_b = sample_train(train, 200, seed=42)

    assert sample_a["ticket_id"].tolist() == (sample_b["ticket_id"].tolist())


# TEST 7: Sampling all train rows preserves the full set
def test_full_training_sample():
    train = split_tickets(seed=42)["train"]

    sample = sample_train(train, len(train), seed=42)

    assert len(sample) == 720

    assert set(sample["ticket_id"]) == set(train["ticket_id"])


# TEST 8: Invalid sample sizes are rejected
@pytest.mark.parametrize(
    "invalid_n",
    [0, 3, 721, 2.5, "100"],
)
def test_invalid_sample_sizes(invalid_n):
    train = split_tickets(seed=42)["train"]

    with pytest.raises(ValueError):
        sample_train(train, invalid_n, seed=42)
