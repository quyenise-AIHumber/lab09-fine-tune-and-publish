"""Lab 09 - Stratified splitting and training samples."""

from sklearn.model_selection import train_test_split

from tickets_data import LABELS, make_tickets

# ---------------------------------------------------
# 1. Create a fixed 60/20/20 split
# ---------------------------------------------------


def split_tickets(seed=42):
    """Create non-overlapping train, validation and test sets."""

    df = make_tickets()

    # First split: 60% train, 40% remaining
    train_df, remaining_df = train_test_split(
        df,
        test_size=0.40,
        random_state=seed,
        stratify=df["label"],
    )

    # Second split: remaining 40% into two equal sets
    val_df, test_df = train_test_split(
        remaining_df,
        test_size=0.50,
        random_state=seed,
        stratify=remaining_df["label"],
    )

    return {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


# ---------------------------------------------------
# 2. Draw a stratified smaller training sample
# ---------------------------------------------------


def sample_train(train_df, n, seed=42):
    """Sample n rows only from the training partition."""

    if not isinstance(n, int):
        raise ValueError("Sample size must be an integer.")

    if n < len(LABELS) or n > len(train_df):
        raise ValueError("Invalid training sample size.")

    if n == len(train_df):
        return train_df.copy().reset_index(drop=True)

    selected, _ = train_test_split(
        train_df,
        train_size=n,
        random_state=seed,
        stratify=train_df["label"],
    )

    return selected.reset_index(drop=True)


# ---------------------------------------------------
# 3. Verify all partitions and training samples
# ---------------------------------------------------

if __name__ == "__main__":
    data = split_tickets(seed=42)

    print("\nDATA SPLIT")
    print("-" * 40)

    for name, frame in data.items():
        print(f"{name}: {len(frame)} rows")
        print(frame["label"].value_counts().to_dict())

    train_ids = set(data["train"]["ticket_id"])
    val_ids = set(data["val"]["ticket_id"])
    test_ids = set(data["test"]["ticket_id"])

    # Each original ticket ID belongs to one partition only
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    print("\nPASS: No overlapping ticket IDs.")

    print("\nSTRATIFIED TRAINING SAMPLES")
    print("-" * 40)

    for n in (100, 200, 400):
        sample = sample_train(
            data["train"],
            n=n,
            seed=42,
        )

        assert len(sample) == n

        assert set(sample["ticket_id"]).issubset(train_ids)

        assert set(sample["label"]) == set(LABELS)

        print(f"\nSample size: {n}")
        print(sample["label"].value_counts().to_dict())

    print("\nPASS: All training samples validated.")
