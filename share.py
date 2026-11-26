
"""Create a model card from the actual Lab 09 results."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
MODEL_DIR = ROOT / "model"
BASE_MODEL = "distilbert/distilbert-base-uncased"


def build_model_card(final, results):
    """Generate the card using measured evaluation results."""

    chosen = final["best_finetuned_method"]
    methods = ["most_frequent", "tfidf_logreg", chosen]

    # Compare using the largest training size.
    grid = results.loc[results["train_size"] == 400]

    rows = []

    for name in methods:
        val_mean = grid.loc[
            grid["method"] == name, "val_accuracy"
        ].mean()

        metrics = final["methods"][name]

        rows.append(
            f"| {name} | 400 | {val_mean:.3f} | "
            f"{metrics['test']['accuracy']:.3f} | "
            f"{metrics['test']['macro_f1']:.3f} | "
            f"{metrics['own_40']['accuracy']:.3f} |"
        )

    return "\n".join(
        [
            "---",
            "language: en",
            "license: apache-2.0",
            f"base_model: {BASE_MODEL}",
            "pipeline_tag: text-classification",
            "tags:",
            "  - ticket-routing",
            "  - distilbert",
            "---",
            "",
            "# Lakeshore Bike Share support ticket classifier",
            "",
            "## Intended use",
            "Suggest one of four support queues:",
            "billing, bike_fault, station, account.",
            "Human review is required for ambiguous messages.",
            "",
            "## Training data",
            "This model was fine-tuned on 400 observations",
            "selected from 1,200 synthetic support tickets.",
            "The data split was 720/240/240.",
            f"Base model: {BASE_MODEL}.",
            f"Fine-tuning variant: {chosen}.",
            "Learning rate: 2e-5. Epochs: 3. Batch size: 8.",
            "Maximum token length: 96.",
            "Model selection used validation data only.",
            "",
            "## Results",
            "All methods used the same 400 sampled training rows.",
            "Validation means are from seeds 42, 43 and 44.",
            "",
            "| Method | Train rows | Val accuracy | "
            "Test accuracy | Test macro F1 | Own 40 accuracy |",
            "|---|---:|---:|---:|---:|---:|",
            *rows,
            "",
            "## Limitations",
            "The training messages were invented and reuse",
            "sentence patterns. The model has not been",
            "validated on live customer support records.",
            "Some messages are vague or combine categories.",
            "The independent 40-message evaluation is small.",
            "Scores are not guaranteed to be calibrated.",
            "Use human review before routing tickets.",
            "",
        ]
    )


def main():
    final = json.loads(
        (REPORTS / "final.json").read_text(
            encoding="utf-8"
        )
    )

    results = pd.read_csv(REPORTS / "results.csv")

    if not (MODEL_DIR / "config.json").exists():
        raise FileNotFoundError(
            "Run Part 3 final evaluation first."
        )

    if not any(MODEL_DIR.glob("*.safetensors")):
        raise FileNotFoundError(
            "Saved model weights are missing."
        )

    card = build_model_card(final, results)

    (MODEL_DIR / "README.md").write_text(
        card, encoding="utf-8"
    )

    print("Model card created: model/README.md")


if __name__ == "__main__":
    main()
