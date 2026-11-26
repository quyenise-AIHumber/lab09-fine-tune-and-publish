"""Lab 09: head-only and full DistilBERT training."""

import argparse
import gc
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

from prepare import sample_train, split_tickets
from tickets_data import LABELS

MODEL_ID = "distilbert/distilbert-base-uncased"
LABEL_TO_ID = {name: index for index, name in enumerate(LABELS)}
ID_TO_LABEL = {index: name for name, index in LABEL_TO_ID.items()}
MAX_LENGTH = 96
REPORTS = Path(__file__).resolve().parent / "reports"


# 1. Fix random seeds
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 2. Tokenize text and construct batches
def make_text_loader(frame, tokenizer, batch_size, shuffle=False, seed=42):
    records = []

    for text, label in zip(frame["text"], frame["label"], strict=True):
        encoding = tokenizer(
            str(text),
            truncation=True,
            max_length=MAX_LENGTH,
        )
        encoding["labels"] = LABEL_TO_ID[label]
        records.append(encoding)

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        return_tensors="pt",
    )

    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        records,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        generator=generator,
    )


# 3. Build head-only or fully trainable DistilBERT
def build_model(mode, seed=42):
    if mode not in ("head", "full"):
        raise ValueError("mode must be 'head' or 'full'")

    seed_everything(seed)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=len(LABELS),
        label2id=LABEL_TO_ID,
        id2label=ID_TO_LABEL,
    )

    if mode == "head":
        for param in model.distilbert.parameters():
            param.requires_grad = False

        assert not any(p.requires_grad for p in model.distilbert.parameters())

    return model


# 4. Evaluate on the fixed validation data
def run_validation(model, loader, device):
    model.eval()

    loss_sum = 0.0
    correct = 0
    count = 0

    with torch.no_grad():
        for batch in loader:
            batch = {key: tensor.to(device) for key, tensor in batch.items()}

            output = model(**batch)
            size = len(batch["labels"])

            loss_sum += float(output.loss.item()) * size

            predicted = output.logits.argmax(dim=1)
            correct += int((predicted == batch["labels"]).sum())
            count += size

    return loss_sum / count, correct / count


# 5. Fine-tune and log each epoch
def train_finetune(
    train_df,
    val_df,
    mode,
    seed=42,
    epochs=3,
    learning_rate=2e-5,
    batch_size=8,
):
    if epochs < 1:
        raise ValueError("epochs must be positive")

    seed_everything(seed)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = build_model(mode, seed=seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_loader = make_text_loader(train_df, tokenizer, batch_size, True, seed)
    val_loader = make_text_loader(val_df, tokenizer, batch_size * 2, False, seed)

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate)

    history = []
    best_accuracy = -1.0
    best_loss = float("inf")
    best_epoch = None
    best_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0

        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}

            optimizer.zero_grad(set_to_none=True)

            output = model(**batch)
            output.loss.backward()
            optimizer.step()

            size = len(batch["labels"])
            total_loss += float(output.loss.item()) * size
            total_count += size

        val_loss, val_accuracy = run_validation(model, val_loader, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / total_count,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )

        # Select using validation, never test data.
        if val_accuracy > best_accuracy or (
            val_accuracy == best_accuracy and val_loss < best_loss
        ):
            best_accuracy = val_accuracy
            best_loss = val_loss
            best_epoch = epoch

            best_weights = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

        print(
            f"{mode} | epoch {epoch}/{epochs} | "
            f"train loss {total_loss / total_count:.3f} | "
            f"val accuracy {val_accuracy:.3f}"
        )

    model.load_state_dict(best_weights)

    return model, tokenizer, pd.DataFrame(history), best_epoch


# 6. Run initial experiments
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["head", "full", "both"],
        default="both",
    )
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")

    args = parser.parse_args()

    data = split_tickets(seed=42)

    n = 32 if args.smoke else args.n
    epochs = 1 if args.smoke else args.epochs

    training = sample_train(
        data["train"],
        n=n,
        seed=args.seed,
    )

    variants = ("head", "full") if args.mode == "both" else (args.mode,)

    REPORTS.mkdir(parents=True, exist_ok=True)

    for mode in variants:
        model, _, history, best_epoch = train_finetune(
            training,
            data["val"],
            mode=mode,
            seed=args.seed,
            epochs=epochs,
        )

        output_name = (
            f"part2_smoke_{mode}.csv"
            if args.smoke
            else f"part2_{mode}_{n}_seed{args.seed}.csv"
        )

        history.to_csv(
            REPORTS / output_name,
            index=False,
        )

        print(f"Best epoch ({mode}): {best_epoch}")
        print(f"Saved: {REPORTS / output_name}")

        del model
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("Test and own-messages sets were NOT evaluated.")


if __name__ == "__main__":
    main()
