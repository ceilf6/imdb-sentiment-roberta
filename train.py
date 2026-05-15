from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "imdb_top_500.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
PREDICTIONS_PATH = ARTIFACTS_DIR / "predictions.csv"
MODEL_CARD_PATH = ARTIFACTS_DIR / "README.md"

SOURCE_MODEL_ID = "textattack/roberta-base-imdb"
TARGET_REPO_ID = "ceilf6/imdb-sentiment-roberta"
MIN_ACCURACY = 0.92
BATCH_SIZE = 8
MAX_LENGTH = 512


def load_dataset() -> tuple[list[str], list[int]]:
    df = pd.read_csv(DATA_PATH)
    required_columns = {"text", "label"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.dropna(subset=["text", "label"]).copy()
    return df["text"].astype(str).tolist(), df["label"].astype(int).tolist()


def predict_batches(
    texts: list[str],
    labels: list[int],
    tokenizer: AutoTokenizer,
    model: AutoModelForSequenceClassification,
) -> tuple[list[int], list[float]]:
    predictions: list[int] = []
    positive_scores: list[float] = []

    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch_texts = texts[start : start + BATCH_SIZE]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            output = model(**encoded)
            probabilities = torch.softmax(output.logits, dim=-1)
            batch_predictions = probabilities.argmax(dim=-1)

            predictions.extend(int(value) for value in batch_predictions.tolist())
            positive_scores.extend(float(value) for value in probabilities[:, 1].tolist())

            completed = min(start + BATCH_SIZE, len(texts))
            print(f"Evaluated {completed}/{len(texts)} reviews")

    return predictions, positive_scores


def write_predictions(
    texts: list[str],
    labels: list[int],
    predictions: list[int],
    positive_scores: list[float],
) -> None:
    with PREDICTIONS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["index", "label", "prediction", "positive_score", "correct", "text"],
        )
        writer.writeheader()
        for index, (text, label, prediction, positive_score) in enumerate(
            zip(texts, labels, predictions, positive_scores)
        ):
            writer.writerow(
                {
                    "index": index,
                    "label": label,
                    "prediction": prediction,
                    "positive_score": f"{positive_score:.6f}",
                    "correct": int(label == prediction),
                    "text": text,
                }
            )


def write_model_card(metrics: dict) -> None:
    accuracy_pct = metrics["accuracy"] * 100
    MODEL_CARD_PATH.write_text(
        f"""---
license: mit
language:
- en
tags:
- sentiment-analysis
- imdb
- roberta
- text-classification
pipeline_tag: text-classification
base_model: {SOURCE_MODEL_ID}
---

# IMDB Sentiment RoBERTa

This repository contains a high-accuracy IMDB sentiment classifier for the 2026 machine learning course task.

The model is based on `{SOURCE_MODEL_ID}`, a RoBERTa sequence-classification model fine-tuned for IMDB sentiment analysis.

## Evaluation

- Dataset: `imdb_top_500.csv`
- Accuracy: {accuracy_pct:.2f}%
- Correct: {metrics["correct"]} / {metrics["total"]}
- Required minimum accuracy: {metrics["min_accuracy"]:.2f}
- Labels: `0 = negative`, `1 = positive`

## Usage

```python
from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="{TARGET_REPO_ID}",
    tokenizer="{TARGET_REPO_ID}",
)
print(classifier("This movie is great and deeply moving."))
```

## CI/CD

GitHub Actions evaluates the model and uploads this repository only when accuracy is at least `{metrics["min_accuracy"]:.2f}`.
""",
        encoding="utf-8",
    )


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    texts, labels = load_dataset()
    print(f"Loading source model: {SOURCE_MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(SOURCE_MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(SOURCE_MODEL_ID)

    predictions, positive_scores = predict_batches(texts, labels, tokenizer, model)
    accuracy = accuracy_score(labels, predictions)
    correct = int(sum(int(label == prediction) for label, prediction in zip(labels, predictions)))
    report = classification_report(
        labels,
        predictions,
        target_names=["negative", "positive"],
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "repo_id": TARGET_REPO_ID,
        "source_model_id": SOURCE_MODEL_ID,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(DATA_PATH.relative_to(ROOT)),
        "total": len(labels),
        "correct": correct,
        "accuracy": float(accuracy),
        "min_accuracy": MIN_ACCURACY,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "label_mapping": model.config.id2label,
        "classification_report": report,
    }

    write_predictions(texts, labels, predictions, positive_scores)
    tokenizer.save_pretrained(ARTIFACTS_DIR)
    model.save_pretrained(ARTIFACTS_DIR, safe_serialization=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_model_card(metrics)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Correct: {correct}/{len(labels)}")
    print(f"Wrote artifacts to {ARTIFACTS_DIR}")

    if accuracy < MIN_ACCURACY:
        raise SystemExit(
            f"Accuracy {accuracy:.4f} is below required minimum {MIN_ACCURACY:.4f}; "
            "refusing to upload low-quality artifacts."
        )


if __name__ == "__main__":
    main()

