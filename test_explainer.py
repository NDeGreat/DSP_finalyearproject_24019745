"""Tests for explainer.py against a small, fast, deterministic toy model
(not the full production model.joblib) so this suite stays quick and stable."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from explainer import build_explainer, explain_instance

FEATURE_NAMES = ["url_length", "num_digits", "uses_https", "subdomain_count"]


def _toy_model_and_data():
    rng = np.random.RandomState(0)
    n = 200
    X = pd.DataFrame(
        {
            "url_length": rng.randint(10, 200, n),
            "num_digits": rng.randint(0, 30, n),
            "uses_https": rng.randint(0, 2, n),
            "subdomain_count": rng.randint(0, 5, n),
        }
    )
    # Simple rule so the model has real, learnable signal.
    y = ((X["num_digits"] > 15) & (X["uses_https"] == 0)).astype(int)

    model = RandomForestClassifier(n_estimators=50, random_state=0)
    model.fit(X, y)
    return model, X


def test_explain_instance_returns_expected_shape():
    model, X = _toy_model_and_data()
    explainer = build_explainer(model)

    row = X.iloc[[0]]
    top, base_value = explain_instance(explainer, row, FEATURE_NAMES, top_n=3)

    assert len(top) == 3
    assert 0.0 <= base_value <= 1.0
    for item in top:
        assert {"feature", "contribution", "value"} <= item.keys()
        assert item["feature"] in FEATURE_NAMES


def test_explain_instance_sorted_by_absolute_contribution():
    model, X = _toy_model_and_data()
    explainer = build_explainer(model)

    row = X.iloc[[1]]
    top, _ = explain_instance(explainer, row, FEATURE_NAMES, top_n=4)

    contributions = [item["contribution"] for item in top]
    assert contributions == sorted(contributions, key=abs, reverse=True)


def test_base_value_plus_all_contributions_matches_predict_proba():
    model, X = _toy_model_and_data()
    explainer = build_explainer(model)

    row = X.iloc[[2]]
    # Request all features, not just the top-N, to check the additive property exactly.
    top, base_value = explain_instance(explainer, row, FEATURE_NAMES, top_n=len(FEATURE_NAMES))

    reconstructed = base_value + sum(item["contribution"] for item in top)
    actual = model.predict_proba(row)[0, 1]
    assert reconstructed == pytest.approx(actual, abs=1e-6)
