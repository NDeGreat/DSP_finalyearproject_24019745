"""Tests for the FastAPI URL safety analysis endpoints.

Runs against the real trained model.joblib in the repo (requires
`python train_model.py` to have been run at least once).
"""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from domain_lookup import DomainAgeInfo
from main import app

BENIGN_URL = "https://www.wikipedia.org/"
MALICIOUS_URL = "http://185.233.94.151:57893/bin.sh"


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_analyze_returns_standardized_payload(client):
    response = client.post("/analyze", json={"url": BENIGN_URL})
    assert response.status_code == 200
    body = response.json()

    assert body["url"] == BENIGN_URL
    assert body["verdict"] in ("safe", "malicious")
    assert 0.0 <= body["confidence"] <= 1.0
    assert 0.0 <= body["base_value"] <= 1.0
    assert len(body["top_contributing_features"]) == 5
    for feature in body["top_contributing_features"]:
        assert {"feature", "contribution", "value"} <= feature.keys()

    contributions = [f["contribution"] for f in body["top_contributing_features"]]
    assert contributions == sorted(contributions, key=abs, reverse=True)


def test_analyze_malicious_sample_flagged(client):
    response = client.post("/analyze", json={"url": MALICIOUS_URL})
    assert response.status_code == 200
    body = response.json()
    assert body["verdict"] == "malicious"
    # Sign convention: positive contribution pushes toward malicious.
    top_contribution = body["top_contributing_features"][0]["contribution"]
    assert top_contribution > 0


def test_analyze_rejects_malformed_url(client):
    response = client.post("/analyze", json={"url": "   "})
    assert response.status_code == 400
    assert "detail" in response.json()


def test_analyze_rejects_missing_url_field(client):
    response = client.post("/analyze", json={})
    assert response.status_code == 422


def test_analyze_domain_age_defaults_to_omitted(client):
    response = client.post("/analyze", json={"url": BENIGN_URL})
    assert response.status_code == 200
    assert response.json()["domain_age"] is None


def test_analyze_includes_domain_age_when_requested(client):
    fake_result = DomainAgeInfo(
        domain="wikipedia.org",
        age_days=9000,
        creation_date="2001-01-13T00:00:00+00:00",
        lookup_successful=True,
        error=None,
    )
    with patch("main.get_domain_age", return_value=fake_result):
        response = client.post("/analyze", json={"url": BENIGN_URL, "include_domain_age": True})

    assert response.status_code == 200
    domain_age = response.json()["domain_age"]
    assert domain_age["age_days"] == 9000
    assert domain_age["lookup_successful"] is True
