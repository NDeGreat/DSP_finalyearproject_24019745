"""Trains a local Random Forest URL-safety classifier and persists it to disk.

Usage:
    python train_model.py [--data data/urls.csv] [--output model.joblib]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from dataset import DatasetLoadError, DEFAULT_DATASET_PATH, load_training_data


def train(
    X: pd.DataFrame, y: pd.Series, random_state: int = 42
) -> tuple[RandomForestClassifier, np.ndarray, dict]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=random_state
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predictions),
    }
    return model, model.feature_importances_, metrics


def save_model(model: RandomForestClassifier, feature_names: list[str], path: Path) -> None:
    joblib.dump({"model": model, "feature_names": feature_names}, path)


def _print_report(metrics: dict, feature_names: list[str], feature_importances: np.ndarray) -> None:
    print("\n=== Evaluation Metrics ===")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 score:  {metrics['f1']:.4f}")
    print("Confusion matrix (rows=actual, cols=predicted, [benign, malicious]):")
    print(metrics["confusion_matrix"])

    print("\n=== Feature Importances ===")
    importances = pd.Series(feature_importances, index=feature_names)
    print(importances.sort_values(ascending=False).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=Path("model.joblib"))
    args = parser.parse_args()

    try:
        X, y = load_training_data(args.data)
    except DatasetLoadError as exc:
        print(f"Failed to load training data: {exc}", file=sys.stderr)
        sys.exit(1)

    feature_names = list(X.columns)
    model, feature_importances, metrics = train(X, y)
    _print_report(metrics, feature_names, feature_importances)

    save_model(model, feature_names, args.output)
    print(f"\nSaved model to {args.output}")


if __name__ == "__main__":
    main()
