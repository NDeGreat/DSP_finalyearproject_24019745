"""Fetches fresh, currently-active malicious URLs from URLhaus's public feed,
so the malicious training class gets the same scrutiny and refresh the
benign class has already had (via fetch_common_crawl_urls.py). The static
16,600-row malicious class has never been audited or refreshed this project.

This is a one-time, offline data-collection tool: it is never called at
runtime by the API and has no bearing on the "no external reputation APIs"
architectural constraint — same category as fetch_common_crawl_urls.py and
domain_lookup.py.

Usage:
    python fetch_malicious_urls.py
    python fetch_malicious_urls.py --limit 2000 --output data/malicious_feed.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import sys
from pathlib import Path

import httpx

URLHAUS_FEED_URL = "https://urlhaus.abuse.ch/downloads/csv_recent/"
REQUEST_TIMEOUT = 30.0
DEFAULT_LIMIT = 2000
DEFAULT_OUTPUT_PATH = Path("data/malicious_feed.csv")
DEFAULT_EXISTING_DATASET = Path("data/urls.csv")


class URLHausError(RuntimeError):
    """Raised when the URLhaus feed can't be reached or parsed."""


def fetch_feed(client: httpx.Client) -> list[dict]:
    try:
        response = client.get(URLHAUS_FEED_URL, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise URLHausError(f"Failed to fetch URLhaus feed: {exc}") from exc

    # The feed starts with several '#'-prefixed comment lines (including the
    # header, also commented) before the actual CSV rows.
    lines = [line for line in response.text.splitlines() if line.strip()]
    data_lines = [line for line in lines if not line.startswith("#")]
    header_line = next((line.lstrip("# ") for line in lines if line.startswith("# id")), None)

    if not data_lines or not header_line:
        raise URLHausError("URLhaus feed response did not contain the expected CSV structure.")

    fieldnames = [name.strip('"') for name in header_line.split(",")]
    reader = csv.DictReader(io.StringIO("\n".join(data_lines)), fieldnames=fieldnames)

    records = []
    for row in reader:
        try:
            records.append({k: v.strip('"') if v else v for k, v in row.items()})
        except AttributeError:
            continue
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Max URLs to sample from the feed.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--existing-data",
        type=Path,
        default=DEFAULT_EXISTING_DATASET,
        help="Existing dataset to dedupe against.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with httpx.Client() as client:
        try:
            records = fetch_feed(client)
        except URLHausError as exc:
            print(f"Failed to fetch malicious URL feed: {exc}", file=sys.stderr)
            sys.exit(1)

    print(f"Fetched {len(records)} raw records from URLhaus.")

    online_urls = {
        record["url"]
        for record in records
        if record.get("url_status") == "online" and record.get("url")
    }
    print(f"{len(online_urls)} are currently marked online.")

    if args.existing_data.exists():
        import pandas as pd

        existing_urls = set(pd.read_csv(args.existing_data)["url"])
        online_urls -= existing_urls
        print(f"{len(online_urls)} remain after removing overlap with {args.existing_data}.")

    if not online_urls:
        print("No new URLs to write.", file=sys.stderr)
        sys.exit(1)

    rng = random.Random(args.seed)
    sample = rng.sample(sorted(online_urls), min(args.limit, len(online_urls)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        f.write("url,label\n")
        for url in sample:
            f.write(f"{url},malicious\n")

    print(f"\nWrote {len(sample)} malicious URLs to {args.output}")
    print("Review the file, then merge it into data/urls.csv and retrain with train_model.py.")


if __name__ == "__main__":
    main()
