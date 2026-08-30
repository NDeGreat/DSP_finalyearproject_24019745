"""Loads a labeled URL CSV and converts it into a feature matrix for training.

Expected CSV schema: a `url` column and a `label` column. Label values are
matched case-insensitively against LABEL_SYNONYMS; unrecognized values raise
DatasetLoadError rather than being silently coerced. No network I/O happens
here — feature extraction is delegated entirely to extractor.extract_features.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from extractor import URLFeatureExtractionError, extract_features

DEFAULT_DATASET_PATH = Path("data/urls.csv")

LABEL_SYNONYMS = {
    "benign": 0,
    "safe": 0,
    "legitimate": 0,
    "0": 0,
    "malicious": 1,
    "phishing": 1,
    "malware": 1,
    "spam": 1,
    "1": 1,
}

REQUIRED_COLUMNS = ("url", "label")


class DatasetLoadError(ValueError):
    """Raised when the dataset file is missing, unreadable, or has an invalid schema/labels."""


def load_raw_dataset(csv_path: Path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError as exc:
        raise DatasetLoadError(
            f"Dataset file not found at {csv_path!s}. Expected a CSV with columns "
            f"{REQUIRED_COLUMNS!r} (url, label)."
        ) from exc
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise DatasetLoadError(
            f"Could not parse {csv_path!s} as CSV: {exc}"
        ) from exc

    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetLoadError(
            f"Dataset at {csv_path!s} is missing required column(s) {missing}. "
            f"Found columns: {list(df.columns)}. Expected {REQUIRED_COLUMNS!r}."
        )
    return df


def normalize_labels(raw_labels: pd.Series) -> pd.Series:
    cleaned = raw_labels.astype(str).str.strip().str.lower()
    mapped = cleaned.map(LABEL_SYNONYMS)

    unrecognized = sorted(set(cleaned[mapped.isna()]))
    if unrecognized:
        raise DatasetLoadError(
            f"Unrecognized label value(s) {unrecognized}. "
            f"Recognized values map to 0 (benign): "
            f"{sorted(k for k, v in LABEL_SYNONYMS.items() if v == 0)}, "
            f"or to 1 (malicious): {sorted(k for k, v in LABEL_SYNONYMS.items() if v == 1)}."
        )
    return mapped.astype(int)


def build_feature_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    labels = normalize_labels(df["label"])

    feature_rows = []
    kept_labels = []
    skipped = 0
    for url, label in zip(df["url"], labels):
        try:
            features = extract_features(url)
        except (TypeError, URLFeatureExtractionError):
            skipped += 1
            continue
        feature_rows.append(features.to_feature_dict())
        kept_labels.append(label)

    if skipped:
        print(f"Skipped {skipped}/{len(df)} rows: malformed URLs")

    X = pd.DataFrame(feature_rows)
    y = pd.Series(kept_labels, name="label", dtype=int)
    return X, y


def load_training_data(csv_path: Path = DEFAULT_DATASET_PATH) -> tuple[pd.DataFrame, pd.Series]:
    df = load_raw_dataset(csv_path)
    return build_feature_dataset(df)
