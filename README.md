# URL Safety Analyzer

An **explainable AI (XAI)** backend that classifies URLs as `safe` or
`malicious` using a locally trained Random Forest model over 29 custom,
hand-engineered URL features — no external reputation APIs (VirusTotal,
Google Safe Browsing, etc.) are used at request time. Every verdict comes
with a genuine per-instance explanation via SHAP (Shapley values): not just
"this feature matters in general," but "this specific feature pushed *this
URL's* score toward malicious or safe, by this much."

## Tech stack

- Python 3.10+
- FastAPI + Uvicorn (API)
- scikit-learn (Random Forest classifier)
- SHAP (`TreeExplainer`) for per-instance explainability
- pandas / numpy (data processing)
- tldextract (offline public-suffix-aware domain parsing)
- python-whois (optional, informational domain-age lookup only)

## Project layout

| File | Purpose |
|---|---|
| `extractor.py` | Network-free feature extraction from a raw URL (length, entropy, subdomain/path/query structure, symbol frequencies and ratios, suspicious-keyword/brand/TLD checks, punycode/shortener/redirect flags, etc. — 29 features total) |
| `dataset.py` | Loads a labeled CSV, validates it, and converts it into a feature matrix via `extractor.py` |
| `train_model.py` | Trains the Random Forest on the feature matrix and saves it to `model.joblib` |
| `explainer.py` | Wraps `shap.TreeExplainer` to produce signed, per-instance feature contributions for one prediction (the "why" behind each verdict) |
| `domain_lookup.py` | Optional, isolated WHOIS-based domain-age lookup (a runtime module that makes network calls) |
| `fetch_common_crawl_urls.py` | Offline data-prep tool: pulls real, diverse benign URLs from Common Crawl's CDX index to enrich `data/urls.csv` (see below) |
| `main.py` | FastAPI app: `/health` and `/analyze` endpoints, plus mounting the web UI |
| `schemas.py` | Pydantic request/response models |
| `static/` | The web UI (`index.html`, `style.css`, `app.js`) served at `/` — no build step, no framework |
| `test_*.py` | Pytest suites for each module above |

## 1. Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Prepare the training dataset

Place a labeled CSV at `data/urls.csv` with two columns:

- `url` — the raw URL string
- `label` — `0`/`benign`/`safe`/`legitimate` for safe URLs, or `1`/`malicious`/`phishing`/`malware`/`spam` for unsafe URLs (case-insensitive)

```csv
url,label
https://www.wikipedia.org/,benign
http://185.233.94.151:57893/bin.sh,malicious
```

Aim for at least a few hundred examples per class, ideally 1,000+, and roughly
balanced classes for a model that generalizes well.

### Enriching the benign class with real-world URLs

Hand-labeled or scraped benign lists often skew toward bare root domains
(`example.com` with no path), which teaches the model that any URL with a
realistic path — an order ID, a tracking number, a dashboard link — looks
suspicious just because the training data never showed it a legitimate
example of one. `fetch_common_crawl_urls.py` pulls real, diverse URLs
(with real paths, query strings, and IDs) for a list of known-legitimate
domains from [Common Crawl](https://commoncrawl.org)'s public CDX index:

```bash
python fetch_common_crawl_urls.py
# or customize:
python fetch_common_crawl_urls.py --domains my_domains.txt --per-domain 30 --output data/common_crawl_benign.csv
```

This writes a reviewable CSV (default `data/common_crawl_benign.csv`) —
check it, then append it to `data/urls.csv` and retrain. It's a one-time,
offline, build-time tool (not called by the running API), and it can't
supply examples of authenticated/private pages (e.g. an actual logged-in
dashboard) since Common Crawl only indexes publicly crawlable pages.

## 3. Train the model

```bash
python train_model.py
# or with a custom path/output:
python train_model.py --data data/urls.csv --output model.joblib
```

This prints accuracy/precision/recall/F1, a confusion matrix, and feature
importances, then saves the trained model + feature list to `model.joblib`.
The printed feature importances are a *global* diagnostic for you, the
trainer — they're separate from the *per-instance* SHAP explanations the API
returns for each individual prediction (see below).

## 4. Run the API

```bash
uvicorn main:app --reload
```

The app loads `model.joblib` at startup and builds the SHAP explainer once
— train a model first, or it will fail to start with a clear error telling
you to run `train_model.py`. Importing `shap` adds a one-time ~5s startup
cost (JIT-related), and each `/analyze` call takes ~0.2s to compute its
explanation — both measured, not estimated, in this project's environment.

### Web UI

Open **http://127.0.0.1:8000/** in a browser. Type in a URL and click
**Analyze** to see:

- A risk card with a **Safe**/**Malicious** badge and a color-matched
  confidence meter (green for safe, red for malicious).
- An informational domain-age line (e.g. "Domain registered 9,355 days ago"),
  shown only when the WHOIS lookup succeeds.
- An explainability table of the top contributing features for *that
  specific URL* (real per-instance SHAP values, not a static global
  ranking), with human-readable labels, actual values, and a diverging
  impact bar — red/positive for factors pushing toward malicious, green/negative
  for factors pushing toward safe — plus a baseline caption showing how the
  model's 50/50 starting point moved to its final verdict.
- A graceful error banner showing the API's message if the URL is rejected
  (e.g. empty input) or the server is unreachable.

The page is plain HTML/CSS/JS served directly by FastAPI (`static/`, mounted
in `main.py`) — no separate frontend build or internet access required.

### `GET /health`

```bash
curl http://127.0.0.1:8000/health
```

### `POST /analyze`

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.google.com"}'
```

Response:

```json
{
  "url": "https://www.google.com",
  "verdict": "safe",
  "confidence": 1.0,
  "top_contributing_features": [
    {"feature": "dot_ratio", "contribution": -0.172, "value": 0.0909},
    {"feature": "entropy_full_url", "contribution": -0.074, "value": 3.664},
    {"feature": "uses_https", "contribution": 0.052, "value": 1.0}
  ],
  "base_value": 0.5,
  "domain_age": null
}
```

`contribution` is a signed SHAP value: **positive pushes the prediction
toward malicious, negative pushes it toward safe** — this is a genuine
per-instance explanation (via `shap.TreeExplainer`), not a static global
feature-importance ranking, so different URLs can and do get different
explanations even when the same features show up. `base_value` is the
model's baseline malicious-probability (~0.5) before any feature effects;
`base_value` plus the sum of *all* features' contributions (not just the
top few shown) reconstructs the model's raw probability for the malicious
class.

To also include a live WHOIS domain-age lookup (adds latency, informational
only — it does not affect the verdict), pass `include_domain_age: true`:

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.wikipedia.org/", "include_domain_age": true}'
```

Malformed or empty URLs return a `400` with a `detail` message instead of a
crash.

## 5. Run the tests

```bash
pytest -v
```

All test suites (`test_extractor.py`, `test_dataset.py`, `test_domain_lookup.py`,
`test_explainer.py`, `test_api.py`) run fully offline against synthetic data,
a small toy model, or mocked network calls — no real dataset or live WHOIS
access is required to pass them.
