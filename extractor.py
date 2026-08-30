"""Numerical feature extraction for URL safety analysis.

This module is pure and network-free: it never performs DNS, WHOIS, or HTTP
lookups. All features are derived purely from the URL string itself (and an
offline public-suffix snapshot bundled with `tldextract`). Network-dependent
signals (e.g. domain age via python-whois) belong in a separate module, not
here — keeping this module reputation-API-free by construction.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from urllib.parse import urlparse

import tldextract

_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

KNOWN_URL_SHORTENERS = (
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "adf.ly",
    "rebrand.ly",
    "cutt.ly",
)

SUSPICIOUS_KEYWORDS = (
    "login",
    "verify",
    "secure",
    "account",
    "update",
    "confirm",
    "signin",
    "banking",
    "password",
    "billing",
    "suspend",
    "unlock",
    "webscr",
    "authenticate",
    "validate",
)

KNOWN_BRANDS = {
    "paypal": "paypal.com",
    "google": "google.com",
    "apple": "apple.com",
    "amazon": "amazon.com",
    "microsoft": "microsoft.com",
    "facebook": "facebook.com",
    "instagram": "instagram.com",
    "netflix": "netflix.com",
    "chase": "chase.com",
    "wellsfargo": "wellsfargo.com",
    "bankofamerica": "bankofamerica.com",
    "linkedin": "linkedin.com",
    "dropbox": "dropbox.com",
    "adobe": "adobe.com",
    "ebay": "ebay.com",
    "twitter": "twitter.com",
    "yahoo": "yahoo.com",
    "outlook": "outlook.com",
}

SUSPICIOUS_TLDS = (
    "tk",
    "ml",
    "ga",
    "cf",
    "gq",
    "xyz",
    "top",
    "click",
    "link",
    "loan",
    "work",
)


class URLFeatureExtractionError(ValueError):
    """Raised when a URL is empty, malformed, or has no resolvable hostname."""


@dataclass(frozen=True)
class URLFeatures:
    url: str
    url_length: int
    hostname_length: int
    subdomain_count: int
    entropy_full_url: float
    entropy_hostname: float
    num_dots: int
    num_hyphens: int
    num_at_symbols: int
    num_question_marks: int
    num_equals_signs: int
    num_underscores: int
    num_percent_signs: int
    num_ampersands: int
    num_slashes: int
    num_digits: int
    digit_ratio: float
    is_ip_host: bool
    uses_https: bool
    has_punycode: bool
    is_shortened: bool
    has_double_slash_redirect: bool
    path_length: int
    num_query_params: int
    hyphen_ratio: float
    slash_ratio: float
    dot_ratio: float
    num_suspicious_keywords: int
    has_brand_impersonation: bool
    has_suspicious_tld: bool

    def to_dict(self) -> dict:
        return asdict(self)

    def to_feature_dict(self) -> dict:
        """Numeric/boolean features only (no raw URL) — ready for pandas/scikit-learn."""
        features = asdict(self)
        del features["url"]
        return features


def compute_shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    return -sum((n / length) * math.log2(n / length) for n in counts.values())


def is_ip_address_host(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def count_subdomains(hostname: str) -> int:
    if is_ip_address_host(hostname):
        return 0
    extracted = _TLD_EXTRACTOR(hostname)
    if not extracted.subdomain:
        return 0
    return len([label for label in extracted.subdomain.split(".") if label])


def has_punycode_host(hostname: str) -> bool:
    return "xn--" in hostname.lower()


def is_shortened_url(hostname: str) -> bool:
    if is_ip_address_host(hostname):
        return False
    extracted = _TLD_EXTRACTOR(hostname)
    registered_domain = f"{extracted.domain}.{extracted.suffix}".lower()
    return registered_domain in KNOWN_URL_SHORTENERS


def has_double_slash_in_path(normalized_url: str) -> bool:
    scheme_sep = normalized_url.find("://")
    after_scheme = normalized_url[scheme_sep + 3:] if scheme_sep != -1 else normalized_url
    return "//" in after_scheme


def count_suspicious_keywords(url_lower: str) -> int:
    return sum(1 for keyword in SUSPICIOUS_KEYWORDS if keyword in url_lower)


def has_brand_impersonation(hostname: str) -> bool:
    if is_ip_address_host(hostname):
        return False
    extracted = _TLD_EXTRACTOR(hostname)
    registered_domain = f"{extracted.domain}.{extracted.suffix}".lower()
    hostname_lower = hostname.lower()
    return any(
        brand in hostname_lower and registered_domain != real_domain
        for brand, real_domain in KNOWN_BRANDS.items()
    )


def has_suspicious_tld_host(hostname: str) -> bool:
    if is_ip_address_host(hostname):
        return False
    extracted = _TLD_EXTRACTOR(hostname)
    return extracted.suffix.lower() in SUSPICIOUS_TLDS


def _normalize_url_for_parsing(url: str) -> str:
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        return "http://" + url
    return url


def _validate_and_parse(url: str):
    """Validates `url` and returns (stripped_url, hostname, normalized_url, ParseResult).

    Raises TypeError for non-string input and URLFeatureExtractionError for
    empty, malformed, or hostless URLs. Shared by extract_features and the
    public get_hostname helper so validation logic isn't duplicated.
    """
    if not isinstance(url, str):
        raise TypeError("url must be a string")

    stripped = url.strip()
    if not stripped:
        raise URLFeatureExtractionError("URL must not be empty or whitespace")

    try:
        candidate = _normalize_url_for_parsing(stripped)
        parsed = urlparse(candidate)
    except ValueError as exc:
        raise URLFeatureExtractionError(f"Failed to parse URL: {url!r}") from exc

    hostname = parsed.hostname
    if not hostname:
        raise URLFeatureExtractionError(f"Could not determine a hostname for URL: {url!r}")

    return stripped, hostname, candidate, parsed


def get_hostname(url: str) -> str:
    """Validates `url` and returns its hostname. Network-free, like the rest of this module."""
    _, hostname, _, _ = _validate_and_parse(url)
    return hostname


def extract_features(url: str) -> URLFeatures:
    stripped, hostname, candidate, parsed = _validate_and_parse(url)

    url_length = len(stripped)
    num_digits = sum(1 for c in stripped if c.isdigit())
    num_hyphens = stripped.count("-")
    num_dots = stripped.count(".")
    num_slashes = stripped.count("/")
    num_query_params = len([p for p in parsed.query.split("&") if p]) if parsed.query else 0

    return URLFeatures(
        url=stripped,
        url_length=url_length,
        hostname_length=len(hostname),
        subdomain_count=count_subdomains(hostname),
        entropy_full_url=compute_shannon_entropy(stripped),
        entropy_hostname=compute_shannon_entropy(hostname),
        num_dots=num_dots,
        num_hyphens=num_hyphens,
        num_at_symbols=stripped.count("@"),
        num_question_marks=stripped.count("?"),
        num_equals_signs=stripped.count("="),
        num_underscores=stripped.count("_"),
        num_percent_signs=stripped.count("%"),
        num_ampersands=stripped.count("&"),
        num_slashes=num_slashes,
        num_digits=num_digits,
        digit_ratio=(num_digits / url_length) if url_length else 0.0,
        is_ip_host=is_ip_address_host(hostname),
        uses_https=parsed.scheme.lower() == "https",
        has_punycode=has_punycode_host(hostname),
        is_shortened=is_shortened_url(hostname),
        has_double_slash_redirect=has_double_slash_in_path(candidate),
        path_length=len(parsed.path),
        num_query_params=num_query_params,
        hyphen_ratio=(num_hyphens / url_length) if url_length else 0.0,
        slash_ratio=(num_slashes / url_length) if url_length else 0.0,
        dot_ratio=(num_dots / url_length) if url_length else 0.0,
        num_suspicious_keywords=count_suspicious_keywords(stripped.lower()),
        has_brand_impersonation=has_brand_impersonation(hostname),
        has_suspicious_tld=has_suspicious_tld_host(hostname),
    )
