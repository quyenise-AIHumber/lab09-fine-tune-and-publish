
"""Gradio ticket sorter using the published or local model."""

import os
from functools import lru_cache

import gradio as gr
import spaces
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

LABELS = ("billing", "bike_fault", "station", "account")


@lru_cache(maxsize=1)
def load_resources():
    """Load the model only once."""

    source = os.environ.get("MODEL", "model")

    tokenizer = AutoTokenizer.from_pretrained(source)

    model = (
        AutoModelForSequenceClassification.from_pretrained(
            source
        )
    )

    model.eval()

    return tokenizer, model


def predict_scores(text, tokenizer=None, model=None):
    """Return all four classification scores."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError(
            "Please enter a support message."
        )

    if tokenizer is None or model is None:
        tokenizer, model = load_resources()

    batch = tokenizer(
        text.strip(),
        truncation=True,
        max_length=96,
        return_tensors="pt",
    )

    model.eval()

    with torch.no_grad():
        logits = model(**batch).logits.squeeze(0)

        probabilities = torch.softmax(
            logits, dim=-1
        ).cpu().tolist()

    label_map = model.config.id2label

    scores = {
        str(label_map.get(i, label_map.get(str(i)))):
        float(probability)
        for i, probability in enumerate(probabilities)
    }

    if set(scores) != set(LABELS):
        raise ValueError(
            "Model labels do not match ticket queues."
        )

    return scores


@spaces.GPU(duration=60)
def classify(text):
    """Display clear messages instead of empty-input errors."""

    if not isinstance(text, str) or not text.strip():
        return (
            None,
            "Please enter a support message "
            "before classifying.",
        )

    scores = predict_scores(text)

    recommended = max(scores, key=scores.get)

    return (
        scores,
        f"Suggested queue: {recommended}. "
        "Review before routing.",
    )


def build_demo():
    return gr.Interface(
        fn=classify,
        inputs=gr.Textbox(
            lines=4,
            label="Customer support message",
        ),
        outputs=[
            gr.Label(
                label="Score for each queue",
                num_top_classes=4,
            ),
            gr.Textbox(label="Suggested action"),
        ],
        title="Lakeshore Bike Share - Ticket Sorter",
        description=(
            "A classifier trained on synthetic tickets. "
            "Human review is recommended."
        ),
        examples=[
            ["I was charged twice for one ride"],
            ["The rear brake on my bike is broken"],
            ["The station kiosk has stopped working"],
            ["I forgot my account password"],
        ],
    )


if __name__ == "__main__":
    build_demo().launch()
