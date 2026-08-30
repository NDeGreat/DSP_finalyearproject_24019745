"""Domain age lookup via WHOIS.

Unlike extractor.py, this module performs live network lookups and is
therefore kept separate: it is used only as an optional, informational
enrichment on top of the model's prediction, and never feeds into the
trained model's feature vector or the ML pipeline in dataset.py/train_model.py.

Failures (timeouts, missing WHOIS records, privacy-protected registrations,
IP-based hosts with no domain to look up) are caught explicitly and reported
in the returned DomainAgeInfo rather than raised, since this is best-effort
enrichment that should never break a /analyze request.
"""

from __future__ import annotations

import socket
from dataclasses import dataclass
from datetime import datetime, timezone

import whois

from extractor import is_ip_address_host

DEFAULT_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class DomainAgeInfo:
    domain: str
    age_days: int | None
    creation_date: str | None
    lookup_successful: bool
    error: str | None


def _earliest_date(value) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, (list, tuple)):
        candidates = [v for v in value if isinstance(v, datetime)]
        return min(candidates) if candidates else None
    return None


def get_domain_age(hostname: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> DomainAgeInfo:
    if is_ip_address_host(hostname):
        return DomainAgeInfo(
            domain=hostname,
            age_days=None,
            creation_date=None,
            lookup_successful=False,
            error="Cannot perform a WHOIS lookup on an IP address",
        )

    previous_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(timeout)
    try:
        record = whois.whois(hostname)
    except Exception as exc:
        first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
        return DomainAgeInfo(
            domain=hostname,
            age_days=None,
            creation_date=None,
            lookup_successful=False,
            error=f"WHOIS lookup failed: {first_line[:200]}",
        )
    finally:
        socket.setdefaulttimeout(previous_timeout)

    creation_date = _earliest_date(getattr(record, "creation_date", None))
    if creation_date is None:
        return DomainAgeInfo(
            domain=hostname,
            age_days=None,
            creation_date=None,
            lookup_successful=False,
            error="WHOIS record has no creation date",
        )

    if creation_date.tzinfo is None:
        creation_date = creation_date.replace(tzinfo=timezone.utc)
    age_days = (datetime.now(timezone.utc) - creation_date).days

    return DomainAgeInfo(
        domain=hostname,
        age_days=age_days,
        creation_date=creation_date.isoformat(),
        lookup_successful=True,
        error=None,
    )
