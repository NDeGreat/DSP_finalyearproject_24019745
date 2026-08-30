"""Fetches real-world benign URLs from Common Crawl's CDX Index API, to
diversify data/urls.csv's benign class with real URL structures (paths,
query strings, numeric/alphanumeric IDs) instead of hand-written templates
or bare root domains.

This is a one-time, offline data-collection tool: it is never called at
runtime by the API and has no bearing on the "no external reputation APIs"
architectural constraint — it's a build-time dataset ingredient, not a live
lookup used to make a safety decision (same category as domain_lookup.py's
WHOIS calls, which are also isolated from the request-time detection path).

Limitation: Common Crawl only captures publicly crawlable pages, so it
cannot supply real examples of authenticated/private URLs (e.g. an actual
logged-in dashboard). It's strongest for public e-commerce, news, forum,
and government pages that use real numeric/alphanumeric IDs in their URLs.

Usage:
    python fetch_common_crawl_urls.py
    python fetch_common_crawl_urls.py --domains my_domains.txt --per-domain 30 --output data/common_crawl_benign.csv
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import httpx

CDX_COLLINFO_URL = "https://index.commoncrawl.org/collinfo.json"
CDX_BASE_URL = "https://index.commoncrawl.org"
REQUEST_TIMEOUT = 30.0
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 3.0
DELAY_BETWEEN_DOMAINS_SECONDS = 1.0

DEFAULT_OUTPUT_PATH = Path("data/common_crawl_benign.csv")

DEFAULT_DOMAINS = [
    "amazon.com",
    "ebay.com",
    "etsy.com",
    "walmart.com",
    "target.com",
    "bestbuy.com",
    "wikipedia.org",
    "nytimes.com",
    "bbc.co.uk",
    "reuters.com",
    "cnn.com",
    "reddit.com",
    "stackoverflow.com",
    "github.com",
    "medium.com",
    "wordpress.com",
    "irs.gov",
    "usa.gov",
    "cdc.gov",
    "nih.gov",
    "who.int",
    "booking.com",
    "tripadvisor.com",
    "yelp.com",
    "imdb.com",
    "goodreads.com",
    "espn.com",
    "weather.com",
    "investopedia.com",
    "healthline.com",
]


class CommonCrawlError(RuntimeError):
    """Raised when the CDX index can't be reached or returns an unusable response."""


def get_latest_crawl_id(client: httpx.Client) -> str:
    try:
        response = client.get(CDX_COLLINFO_URL, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        collections = response.json()
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        raise CommonCrawlError(f"Failed to fetch crawl list from {CDX_COLLINFO_URL}: {exc}") from exc

    if not collections:
        raise CommonCrawlError("Common Crawl's collection list was empty.")
    return collections[0]["id"]  # most recent crawl is listed first


RAW_FETCH_MULTIPLIER = 15  # fetch this many times `limit` raw records before HTML-filtering + sampling
MAX_RAW_FETCH = 1000


def fetch_domain_urls(client: httpx.Client, crawl_id: str, domain: str, limit: int, rng: random.Random) -> list[str]:
    raw_limit = min(limit * RAW_FETCH_MULTIPLIER, MAX_RAW_FETCH)
    params = {
        "url": f"*.{domain}",
        "output": "json",
        "limit": str(raw_limit),
        # Only status:200 server-side — combining a mime filter with `limit` can make the
        # CDX server report a false "no captures" if the first `limit` raw records (in
        # urlkey order, before filtering) happen not to match. HTML filtering is done
        # client-side below instead, after parsing every record's own "mime" field.
        "filter": "status:200",
    }
    cdx_url = f"{CDX_BASE_URL}/{crawl_id}-index"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.get(cdx_url, params=params, timeout=REQUEST_TIMEOUT)
        except httpx.HTTPError as exc:
            if attempt == MAX_RETRIES:
                print(f"  [{domain}] request failed after {MAX_RETRIES} attempts: {exc}", file=sys.stderr)
                return []
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)
            continue

        if response.status_code == 404:
            # CDX returns 404 when a domain has zero matches in this crawl.
            return []
        if response.status_code == 503:
            if attempt == MAX_RETRIES:
                print(f"  [{domain}] still rate-limited after {MAX_RETRIES} attempts, skipping", file=sys.stderr)
                return []
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)
            continue
        if response.status_code != 200:
            print(f"  [{domain}] unexpected status {response.status_code}, skipping", file=sys.stderr)
            return []

        candidates = []
        seen = set()
        for line in response.text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            url = record.get("url")
            mime = (record.get("mime") or "").lower()
            if not url or "html" not in mime or url in seen:
                continue
            seen.add(url)
            candidates.append(url)

        rng.shuffle(candidates)
        return candidates[:limit]

    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--domains",
        type=Path,
        default=None,
        help="Path to a text file of domains (one per line). Defaults to a built-in list.",
    )
    parser.add_argument("--per-domain", type=int, default=20, help="Max URLs to fetch per domain.")
    parser.add_argument("--crawl", type=str, default=None, help="Crawl ID (e.g. CC-MAIN-2024-33). Defaults to the latest available.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling which URLs to keep per domain.")
    args = parser.parse_args()

    if args.domains:
        domains = [line.strip() for line in args.domains.read_text().splitlines() if line.strip()]
    else:
        domains = DEFAULT_DOMAINS

    rng = random.Random(args.seed)

    with httpx.Client() as client:
        try:
            crawl_id = args.crawl or get_latest_crawl_id(client)
        except CommonCrawlError as exc:
            print(f"Failed to determine crawl ID: {exc}", file=sys.stderr)
            sys.exit(1)

        print(f"Using crawl: {crawl_id}")

        all_urls: set[str] = set()
        for i, domain in enumerate(domains, start=1):
            print(f"[{i}/{len(domains)}] Fetching {domain}...")
            urls = fetch_domain_urls(client, crawl_id, domain, args.per_domain, rng)
            print(f"  -> {len(urls)} URLs")
            all_urls.update(urls)
            if i < len(domains):
                time.sleep(DELAY_BETWEEN_DOMAINS_SECONDS)

    if not all_urls:
        print("No URLs were fetched — nothing written.", file=sys.stderr)
        sys.exit(1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        f.write("url,label\n")
        for url in sorted(all_urls):
            f.write(f"{url},benign\n")

    print(f"\nWrote {len(all_urls)} unique benign URLs to {args.output}")
    print("Review the file, then merge it into data/urls.csv and retrain with train_model.py.")


if __name__ == "__main__":
    main()
