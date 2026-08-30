"""Sanity-check script and pytest suite for extractor.py.

Run `python test_extractor.py` for a human-readable feature comparison, or
`pytest test_extractor.py -v` to check the extraction invariants.
"""

import pandas as pd
import pytest

from extractor import (
    URLFeatureExtractionError,
    URLFeatures,
    extract_features,
)

BENIGN_URLS = [
    "https://www.google.com",
    "https://github.com/python/cpython",
    "https://en.wikipedia.org/wiki/Python_(programming_language)",
    "http://example.com/about",
]

SUSPICIOUS_URLS = [
    "http://192.168.1.1/login/verify",
    "http://secure-login.paypal.com.verify-account.example-phish.ru/account/update?user=1234",
    "http://xj4k2m9s7q1z8h3n.tk/wp-content/uploads/invoice_9382ff.php?id=93hf8s7d6f9s8d7f",
    "http://paypa1-secure.com-verify.account.login.update.info/index.php?redirect=http://evil.com&user=admin&pass=1234==",
    "http://xn--pypal-4ve.com/secure/login",
    "http://bit.ly/3xK9zQa",
    "http://example.com//accounts.google.com/signin",
]

MALFORMED_INPUTS = ["", "   ", None]


def print_feature_table(urls, label):
    print(f"\n=== {label} ===")
    rows = [extract_features(u).to_dict() for u in urls]
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))


def test_benign_urls_parse_successfully():
    for url in BENIGN_URLS:
        features = extract_features(url)
        assert isinstance(features, URLFeatures)


def test_suspicious_urls_parse_successfully():
    for url in SUSPICIOUS_URLS:
        features = extract_features(url)
        assert isinstance(features, URLFeatures)


def test_ip_host_detected():
    features = extract_features(SUSPICIOUS_URLS[0])
    assert features.is_ip_host is True


def test_subdomain_count_flags_suspicious_higher_than_benign():
    suspicious = extract_features(
        "http://secure-login.paypal.com.verify-account.example-phish.ru/account/update?user=1234"
    )
    benign = extract_features("https://www.google.com")
    assert suspicious.subdomain_count > benign.subdomain_count


def test_entropy_flags_random_string_higher():
    random_token = extract_features(
        "http://xj4k2m9s7q1z8h3n.tk/wp-content/uploads/invoice_9382ff.php?id=93hf8s7d6f9s8d7f"
    )
    plain = extract_features("https://www.google.com")
    assert random_token.entropy_full_url > plain.entropy_full_url


def test_punycode_detected():
    features = extract_features("http://xn--pypal-4ve.com/secure/login")
    assert features.has_punycode is True


def test_shortened_url_detected():
    features = extract_features("http://bit.ly/3xK9zQa")
    assert features.is_shortened is True


def test_double_slash_redirect_detected():
    features = extract_features("http://example.com//accounts.google.com/signin")
    assert features.has_double_slash_redirect is True


def test_suspicious_keywords_counted():
    features = extract_features(
        "http://secure-login.paypal.com.verify-account.example-phish.ru/account/update?user=1234"
    )
    assert features.num_suspicious_keywords >= 4
    assert extract_features("https://www.google.com").num_suspicious_keywords == 0


def test_brand_impersonation_detected():
    features = extract_features(
        "http://secure-login.paypal.com.verify-account.example-phish.ru/account/update?user=1234"
    )
    assert features.has_brand_impersonation is True
    assert extract_features("https://www.paypal.com/login").has_brand_impersonation is False


def test_suspicious_tld_detected():
    features = extract_features(
        "http://xj4k2m9s7q1z8h3n.tk/wp-content/uploads/invoice_9382ff.php?id=93hf8s7d6f9s8d7f"
    )
    assert features.has_suspicious_tld is True
    assert extract_features("https://www.google.com").has_suspicious_tld is False


def test_path_length_and_query_params():
    features = extract_features("http://example.com/a/b/c?x=1&y=2")
    assert features.path_length == len("/a/b/c")
    assert features.num_query_params == 2


def test_ratio_features_are_bounded():
    features = extract_features("https://www.google.com")
    assert 0.0 <= features.hyphen_ratio <= 1.0
    assert 0.0 <= features.slash_ratio <= 1.0
    assert 0.0 <= features.dot_ratio <= 1.0


def test_to_feature_dict_excludes_url_and_is_numeric():
    features = extract_features("https://www.google.com")
    feature_dict = features.to_feature_dict()
    assert "url" not in feature_dict
    assert all(isinstance(v, (int, float, bool)) for v in feature_dict.values())


def test_malformed_inputs_raise():
    for bad_input in MALFORMED_INPUTS:
        if bad_input is None:
            with pytest.raises(TypeError):
                extract_features(bad_input)
        else:
            with pytest.raises(URLFeatureExtractionError):
                extract_features(bad_input)


if __name__ == "__main__":
    print_feature_table(BENIGN_URLS, "Benign URLs")
    print_feature_table(SUSPICIOUS_URLS, "Suspicious URLs")

    print("\n=== Malformed Input Handling ===")
    for bad_input in MALFORMED_INPUTS:
        try:
            extract_features(bad_input)
        except (TypeError, URLFeatureExtractionError) as exc:
            print(f"Correctly raised for {bad_input!r}: {type(exc).__name__}: {exc}")
