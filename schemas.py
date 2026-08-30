"""Standardized request/response payloads for the URL safety analysis API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class URLAnalysisRequest(BaseModel):
    url: str = Field(..., min_length=1, description="The URL to analyze")
    include_domain_age: bool = Field(
        False,
        description="If true, performs a live WHOIS lookup for domain age. "
        "Adds latency and is informational only — it does not affect the verdict.",
    )


class FeatureContribution(BaseModel):
    feature: str
    contribution: float = Field(
        ..., description="Signed SHAP contribution: positive pushes toward malicious, negative toward safe."
    )
    value: float


class DomainAgeInfo(BaseModel):
    domain: str
    age_days: int | None
    creation_date: str | None
    lookup_successful: bool
    error: str | None


class URLAnalysisResponse(BaseModel):
    url: str
    verdict: Literal["safe", "malicious"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    top_contributing_features: list[FeatureContribution]
    base_value: float = Field(
        ..., ge=0.0, le=1.0, description="Baseline malicious-probability before any feature effects."
    )
    domain_age: DomainAgeInfo | None = None
