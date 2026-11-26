"""Part 4 tests for transformer training and publishing."""

from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DistilBertConfig,
    DistilBertForSequenceClassification,
)

from app import LABELS, classify, predict_scores
from finetune import (
    LABEL_TO_ID,
    MODEL_ID,
    build_model,
    make_text_loader,
)
from share import build_model_card

# ============================================================
# TEST 1: Tokenization truncates long text and keeps labels
# ============================================================


def test_tokenization_truncates_and_preserves_labels():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    rows = pd.DataFrame(
        {
            "text": [
                "refund " * 400,
                "bike has no brakes",
            ],
            "label": ["billing", "bike_fault"],
        }
    )

    loader = make_text_loader(
        rows,
        tokenizer,
        batch_size=2,
        shuffle=False,
    )

    batch = next(iter(loader))

    assert batch["input_ids"].shape[1] <= 96

    assert batch["labels"].tolist() == [
        LABEL_TO_ID["billing"],
        LABEL_TO_ID["bike_fault"],
    ]


# ============================================================
# HELPER: Create a tiny batch for testing weight updates
# ============================================================


def tiny_batch():
    return {
        "input_ids": torch.tensor([[101, 1023, 102], [101, 4406, 102]]),
        "attention_mask": torch.ones((2, 3), dtype=torch.long),
        "labels": torch.tensor([0, 1]),
    }


# ============================================================
# HELPER: Perform one optimization step
# ============================================================


def one_step(model):
    model.train()

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=1e-3,
    )

    optimizer.zero_grad()

    output = model(**tiny_batch())

    output.loss.backward()

    optimizer.step()


# ============================================================
# TEST 2: Head-only training freezes the DistilBERT body
# ============================================================


def test_head_only_freezes_body():
    model = build_model("head", seed=11)

    assert all(not p.requires_grad for p in model.distilbert.parameters())

    assert any(p.requires_grad for p in model.classifier.parameters())


# ============================================================
# TEST 3: Head-only training does not change body weights
# ============================================================


def test_head_step_preserves_body_weights():
    model = build_model("head", seed=11)

    body = model.distilbert.transformer.layer[0].attention.q_lin.weight

    before_body = body.detach().clone()

    before_head = model.classifier.weight.detach().clone()

    one_step(model)

    assert torch.equal(before_body, body)

    assert not torch.equal(
        before_head,
        model.classifier.weight,
    )


# ============================================================
# TEST 4: Full fine-tuning changes body weights
#         and is repeatable with the same seed
# ============================================================


def test_full_step_updates_body_and_repeats():

    def run(seed):
        model = build_model("full", seed=seed)

        weight = model.distilbert.transformer.layer[0].attention.q_lin.weight

        before = weight.detach().clone()

        one_step(model)

        return before, weight.detach().clone()

    first_before, first_after = run(19)

    second_before, second_after = run(19)

    assert not torch.equal(
        first_before,
        first_after,
    )

    torch.testing.assert_close(
        first_before,
        second_before,
        rtol=0,
        atol=0,
    )

    torch.testing.assert_close(
        first_after,
        second_after,
        rtol=1e-6,
        atol=1e-6,
    )


# ============================================================
# HELPER: Build a miniature DistilBERT model for fast tests
# ============================================================


def make_tiny_model():
    torch.manual_seed(9)

    config = DistilBertConfig(
        vocab_size=100,
        max_position_embeddings=64,
        n_layers=1,
        n_heads=2,
        dim=16,
        hidden_dim=32,
        dropout=0.0,
        attention_dropout=0.0,
        seq_classif_dropout=0.0,
        num_labels=4,
    )

    return DistilBertForSequenceClassification(config)


# ============================================================
# TEST 5: Tiny transformer can memorize a small batch
# ============================================================


def test_tiny_transformer_can_memorize():
    torch.set_num_threads(1)

    model = make_tiny_model()

    batch = {
        "input_ids": torch.tensor([[1, 10, 2], [1, 20, 2]]),
        "attention_mask": torch.ones((2, 3), dtype=torch.long),
        "labels": torch.tensor([0, 1]),
    }

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.01,
    )

    model.train()

    initial = float(model(**batch).loss.item())

    for _ in range(120):
        optimizer.zero_grad()

        loss = model(**batch).loss

        loss.backward()

        optimizer.step()

    model.eval()

    with torch.no_grad():
        final = model(**batch)

    assert float(final.loss.item()) < initial * 0.15

    assert final.logits.argmax(dim=1).tolist() == [0, 1]


# ============================================================
# TEST 6: Saving and reloading preserves model predictions
# ============================================================


def test_model_save_and_reload(tmp_path):
    model = make_tiny_model().eval()

    inputs = {"input_ids": torch.tensor([[1, 10, 2]])}

    with torch.no_grad():
        before = model(**inputs).logits

    model.save_pretrained(
        tmp_path,
        safe_serialization=True,
    )

    reloaded = AutoModelForSequenceClassification.from_pretrained(tmp_path).eval()

    with torch.no_grad():
        after = reloaded(**inputs).logits

    torch.testing.assert_close(
        before,
        after,
        rtol=0,
        atol=1e-6,
    )


# ============================================================
# TEST 7: Model card has all required sections
# ============================================================


def test_model_card_has_required_headings():
    scores = {
        "accuracy": 0.8,
        "macro_f1": 0.79,
    }

    final = {
        "best_finetuned_method": "full",
        "methods": {
            name: {
                "test": scores,
                "own_40": scores,
            }
            for name in (
                "most_frequent",
                "tfidf_logreg",
                "full",
            )
        },
    }

    grid = pd.DataFrame(
        [(name, 400, 0.8) for name in final["methods"]],
        columns=[
            "method",
            "train_size",
            "val_accuracy",
        ],
    )

    card = build_model_card(final, grid)

    for heading in (
        "license: apache-2.0",
        "base_model:",
        "pipeline_tag:",
        "## Intended use",
        "## Training data",
        "## Results",
        "## Limitations",
    ):
        assert heading in card


# ============================================================
# TEST 8: Gradio app returns four valid probabilities
# ============================================================


def test_app_returns_four_probabilities():

    class FakeModel:
        config = SimpleNamespace(id2label={i: label for i, label in enumerate(LABELS)})

        def eval(self):
            return self

        def __call__(self, **kwargs):
            return SimpleNamespace(logits=torch.tensor([[1.0, 2.0, 3.0, 4.0]]))

    def fake_tokenizer(text, **kwargs):
        return {"input_ids": torch.ones((1, 3), dtype=torch.long)}

    scores = predict_scores(
        "The station is broken",
        fake_tokenizer,
        FakeModel(),
    )

    assert set(scores) == set(LABELS)

    assert all(0 <= value <= 1 for value in scores.values())

    assert sum(scores.values()) == pytest.approx(
        1.0,
        abs=1e-6,
    )


# ============================================================
# TEST 9: Empty input produces a clear message
# ============================================================


@pytest.mark.parametrize(
    "empty",
    ["", "  ", "\n"],
)
def test_empty_input_message(empty):
    scores, message = classify(empty)

    assert scores is None

    assert "enter a support message" in message.lower()
