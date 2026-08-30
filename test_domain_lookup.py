"""Tests for domain_lookup.py, with WHOIS mocked so tests stay offline."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

from domain_lookup import get_domain_age


def test_ip_host_short_circuits_without_calling_whois():
    with patch("domain_lookup.whois.whois") as mock_whois:
        result = get_domain_age("192.168.1.1")

    mock_whois.assert_not_called()
    assert result.lookup_successful is False
    assert result.age_days is None
    assert "IP address" in result.error


def test_successful_lookup_computes_age_from_single_date():
    created = datetime.now(timezone.utc) - timedelta(days=100)
    fake_record = SimpleNamespace(creation_date=created.replace(tzinfo=None))

    with patch("domain_lookup.whois.whois", return_value=fake_record):
        result = get_domain_age("example.com")

    assert result.lookup_successful is True
    assert result.error is None
    assert 99 <= result.age_days <= 100


def test_successful_lookup_takes_earliest_of_multiple_dates():
    older = datetime.now(timezone.utc) - timedelta(days=500)
    newer = datetime.now(timezone.utc) - timedelta(days=10)
    fake_record = SimpleNamespace(creation_date=[newer.replace(tzinfo=None), older.replace(tzinfo=None)])

    with patch("domain_lookup.whois.whois", return_value=fake_record):
        result = get_domain_age("example.com")

    assert result.lookup_successful is True
    assert 499 <= result.age_days <= 500


def test_missing_creation_date_reports_failure():
    fake_record = SimpleNamespace(creation_date=None)

    with patch("domain_lookup.whois.whois", return_value=fake_record):
        result = get_domain_age("example.com")

    assert result.lookup_successful is False
    assert result.age_days is None
    assert "creation date" in result.error


def test_whois_exception_is_caught_and_reported():
    with patch("domain_lookup.whois.whois", side_effect=ConnectionError("timed out")):
        result = get_domain_age("example.com")

    assert result.lookup_successful is False
    assert result.age_days is None
    assert "timed out" in result.error
