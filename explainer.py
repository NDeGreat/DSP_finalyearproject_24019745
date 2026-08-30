"""Per-instance explanations for URL safety predictions, via SHAP.

Unlike a global feature-importance ranking, this explains why one specific
URL got its specific verdict: positive contributions push the prediction
toward "malicious", negative contributions push it toward "safe". Explains
an already-trained model — no retraining involved.
"""

from __future__ import annotations

import pandas as pd
import shap


def build_explainer(model) -> shap.TreeExplainer:
    return shap.TreeExplainer(model)


def explain_instance(
    explainer: shap.TreeExplainer,
    feature_row: pd.DataFrame,
    feature_names: list[str],
    top_n: int = 5,
) -> tuple[list[dict], float]:
    """Returns (top contributions sorted by |contribution| descending, base_value).

    base_value is the model's baseline malicious-probability before any
    feature effects; base_value + sum(all contributions) == predict_proba
    for the malicious class (SHAP's additive property).
    """
    shap_values = explainer.shap_values(feature_row, check_additivity=False)
    malicious_contributions = shap_values[0, :, 1]
    base_value = float(explainer.expected_value[1])

    pairs = sorted(
        zip(feature_names, malicious_contributions), key=lambda p: abs(p[1]), reverse=True
    )
    top = [
        {
            "feature": name,
            "contribution": float(contribution),
            "value": float(feature_row.iloc[0][name]),
        }
        for name, contribution in pairs[:top_n]
    ]
    return top, base_value
