"""FastAPI backend for the URL Safety Analyzer.

Loads the locally trained Random Forest model (model.joblib) once at startup
and serves predictions using only extractor.py's local feature extraction —
no external reputation APIs or network lookups happen at request time.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from domain_lookup import get_domain_age
from explainer import build_explainer, explain_instance
from extractor import URLFeatureExtractionError, extract_features, get_hostname
from schemas import DomainAgeInfo, FeatureContribution, URLAnalysisRequest, URLAnalysisResponse

DEFAULT_MODEL_PATH = Path("model.joblib")
TOP_N_FEATURES = 5

_model_state: dict = {}


class ModelLoadError(RuntimeError):
    """Raised when the trained model artifact is missing or unreadable."""


def load_model_bundle(path: Path = DEFAULT_MODEL_PATH) -> dict:
    try:
        bundle = joblib.load(path)
    except FileNotFoundError as exc:
        raise ModelLoadError(
            f"Model file not found at {path!s}. Run `python train_model.py` first "
            "to train and save a model."
        ) from exc
    except Exception as exc:
        raise ModelLoadError(f"Failed to load model from {path!s}: {exc}") from exc

    required_keys = {"model", "feature_names"}
    if not required_keys.issubset(bundle):
        raise ModelLoadError(
            f"Model file at {path!s} is missing expected keys {sorted(required_keys)}."
        )
    return bundle


@asynccontextmanager
async def lifespan(app: FastAPI):
    _model_state.update(load_model_bundle())
    _model_state["explainer"] = build_explainer(_model_state["model"])
    yield
    _model_state.clear()


app = FastAPI(title="URL Safety Analyzer", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in _model_state}


@app.post("/analyze", response_model=URLAnalysisResponse)
def analyze(request: URLAnalysisRequest) -> URLAnalysisResponse:
    try:
        features = extract_features(request.url)
    except (TypeError, URLFeatureExtractionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    model = _model_state["model"]
    feature_names = _model_state["feature_names"]
    feature_dict = features.to_feature_dict()

    ordered_row = pd.DataFrame([{name: feature_dict[name] for name in feature_names}])
    predicted_class = int(model.predict(ordered_row)[0])
    probabilities = model.predict_proba(ordered_row)[0]
    confidence = float(probabilities[predicted_class])

    top_contributions, base_value = explain_instance(
        _model_state["explainer"], ordered_row, feature_names, top_n=TOP_N_FEATURES
    )

    domain_age = None
    if request.include_domain_age:
        hostname = get_hostname(features.url)
        age_info = get_domain_age(hostname)
        domain_age = DomainAgeInfo(
            domain=age_info.domain,
            age_days=age_info.age_days,
            creation_date=age_info.creation_date,
            lookup_successful=age_info.lookup_successful,
            error=age_info.error,
        )

    return URLAnalysisResponse(
        url=features.url,
        verdict="malicious" if predicted_class == 1 else "safe",
        confidence=confidence,
        top_contributing_features=[FeatureContribution(**item) for item in top_contributions],
        base_value=base_value,
        domain_age=domain_age,
    )


app.mount("/", StaticFiles(directory="static", html=True), name="static")
