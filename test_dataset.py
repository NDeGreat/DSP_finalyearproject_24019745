"""Tests for dataset.py against small synthetic CSVs.

Uses pytest's tmp_path fixture so tests stay fully offline and don't depend
on a real labeled dataset being present in the project.
"""

import pytest

from dataset import DatasetLoadError, build_feature_dataset, load_raw_dataset
from extractor import URLFeatures

VALID_CSV = """url,label
https://www.google.com,Benign
https://github.com/python/cpython,safe
http://192.168.1.1/login/verify,PHISHING
http://xj4k2m9s7q1z8h3n.tk/wp-content/uploads/invoice.php,malicious
"""

MISSING_URL_COLUMN_CSV = """website,label
https://www.google.com,benign
"""

BAD_LABEL_CSV = """url,label
https://www.google.com,benign
http://example.com,unknown_value
"""

CSV_WITH_MALFORMED_URL = """url,label
https://www.google.com,benign
,malicious
http://192.168.1.1/login,phishing
"""


def test_valid_csv_normalizes_mixed_case_labels(tmp_path):
    csv_path = tmp_path / "urls.csv"
    csv_path.write_text(VALID_CSV)

    df = load_raw_dataset(csv_path)
    X, y = build_feature_dataset(df)

    assert len(X) == 4
    assert list(y) == [0, 0, 1, 1]


def test_missing_url_column_raises(tmp_path):
    csv_path = tmp_path / "urls.csv"
    csv_path.write_text(MISSING_URL_COLUMN_CSV)

    with pytest.raises(DatasetLoadError):
        load_raw_dataset(csv_path)


def test_unrecognized_label_raises(tmp_path):
    csv_path = tmp_path / "urls.csv"
    csv_path.write_text(BAD_LABEL_CSV)

    df = load_raw_dataset(csv_path)
    with pytest.raises(DatasetLoadError, match="unknown_value"):
        build_feature_dataset(df)


def test_malformed_url_row_is_skipped(tmp_path, capsys):
    csv_path = tmp_path / "urls.csv"
    csv_path.write_text(CSV_WITH_MALFORMED_URL)

    df = load_raw_dataset(csv_path)
    X, y = build_feature_dataset(df)

    assert len(X) == 2
    assert len(y) == 2
    captured = capsys.readouterr()
    assert "Skipped 1/3" in captured.out


def test_missing_dataset_file_raises(tmp_path):
    with pytest.raises(DatasetLoadError):
        load_raw_dataset(tmp_path / "does_not_exist.csv")


def test_feature_columns_match_to_feature_dict_keys(tmp_path):
    csv_path = tmp_path / "urls.csv"
    csv_path.write_text(VALID_CSV)

    df = load_raw_dataset(csv_path)
    X, _ = build_feature_dataset(df)

    expected_keys = set(URLFeatures.__dataclass_fields__) - {"url"}
    assert set(X.columns) == expected_keys
    assert "url" not in X.columns
