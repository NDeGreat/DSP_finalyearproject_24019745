"""Flags features that separate the two training classes suspiciously
cleanly — a systematic replacement for the ad hoc groupby().describe()
checks used repeatedly this project to diagnose dataset artifacts (the
uses_https/digit_ratio/subdomain_count biases found in data/urls.csv).

A flagged feature is a candidate for manual review, not an automatic
failure: it might be a genuinely strong, causally valid signal. This tool
surfaces candidates fast; it doesn't replace judgment.

Usage:
    python audit_dataset.py [--data data/urls.csv] [--threshold 0.85]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from dataset import DatasetLoadError, DEFAULT_DATASET_PATH, load_training_data

DEFAULT_THRESHOLD = 0.85

# Domain-expectation priors: +1 means a higher value is expected to lean
# malicious, -1 means it's expected to lean safe. Features with a
# statistically strong but *directionally backwards* relationship are a
# more targeted signal of a dataset artifact than raw separation magnitude
# alone — this caught uses_https (AUC 0.75, well under any reasonable
# magnitude threshold, yet its direction is inverted from expectation).
# Features not listed here have no strong a priori direction and are only
# judged on separation magnitude.
EXPECTED_DIRECTIONS = {
    "uses_https": -1,
    "num_digits": +1,
    "digit_ratio": +1,
    "num_suspicious_keywords": +1,
    "has_brand_impersonation": +1,
    "has_suspicious_tld": +1,
    "is_shortened": +1,
    "is_ip_host": +1,
    "has_punycode": +1,
    "has_double_slash_redirect": +1,
    "num_at_symbols": +1,
}


def compute_feature_separation(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    rows = []
    for column in X.columns:
        values = X[column].astype(float)
        auc = roc_auc_score(y, values)
        separation = max(auc, 1 - auc)

        benign_mean = values[y == 0].mean()
        malicious_mean = values[y == 1].mean()
        actual_direction = 1 if malicious_mean > benign_mean else -1

        expected_direction = EXPECTED_DIRECTIONS.get(column)
        direction_mismatch = expected_direction is not None and expected_direction != actual_direction

        rows.append(
            {
                "feature": column,
                "separation": separation,
                "benign_mean": benign_mean,
                "malicious_mean": malicious_mean,
                "direction_mismatch": direction_mismatch,
            }
        )

    return pd.DataFrame(rows).sort_values("separation", ascending=False).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    try:
        X, y = load_training_data(args.data)
    except DatasetLoadError as exc:
        print(f"Failed to load training data: {exc}", file=sys.stderr)
        sys.exit(1)

    report = compute_feature_separation(X, y)

    print(f"Dataset: {args.data} ({len(X)} rows)")
    print(f"Flagging threshold: separation > {args.threshold}\n")

    pd.set_option("display.width", 120)
    for _, row in report.iterrows():
        markers = []
        if row["separation"] > args.threshold:
            markers.append("[!] SUSPICIOUS (high separation)")
        if row["direction_mismatch"]:
            markers.append("[!] DIRECTION MISMATCH (backwards from expectation)")
        marker = "  " + " | ".join(markers) if markers else ""
        print(
            f"{row['feature']:28s} separation={row['separation']:.3f}  "
            f"benign_mean={row['benign_mean']:<10.4f} malicious_mean={row['malicious_mean']:<10.4f}{marker}"
        )

    high_separation = report[report["separation"] > args.threshold]
    mismatched = report[report["direction_mismatch"]]
    print(f"\n{len(high_separation)} feature(s) flagged for high separation.")
    print(f"{len(mismatched)} feature(s) flagged for backwards direction: {list(mismatched['feature'])}")
    if len(high_separation) or len(mismatched):
        print(
            "\nA flagged feature isn't necessarily wrong - check whether the class "
            "difference reflects a real-world pattern or a dataset sourcing artifact. "
            "A direction mismatch is the stronger signal: it means the feature's "
            "relationship to the label is the opposite of what domain expectation "
            "predicts, which is what caused the uses_https false positives found "
            "earlier in this project."
        )


if __name__ == "__main__":
    main()
