const FEATURE_LABELS = {
  url_length: "URL Length",
  hostname_length: "Hostname Length",
  subdomain_count: "Subdomain Count",
  entropy_full_url: "URL Entropy",
  entropy_hostname: "Hostname Entropy",
  num_dots: "Number of Dots",
  num_hyphens: "Number of Hyphens",
  num_at_symbols: "'@' Symbol Count",
  num_question_marks: "'?' Symbol Count",
  num_equals_signs: "'=' Symbol Count",
  num_underscores: "Underscore Count",
  num_percent_signs: "'%' Symbol Count",
  num_ampersands: "'&' Symbol Count",
  num_slashes: "Slash Count",
  num_digits: "Digit Count",
  digit_ratio: "Digit Ratio",
  is_ip_host: "Uses IP Address",
  uses_https: "Uses HTTPS",
  has_punycode: "Contains Punycode",
  is_shortened: "Known URL Shortener",
  has_double_slash_redirect: "Double-Slash Redirect Pattern",
  path_length: "Path Length",
  num_query_params: "Query Parameter Count",
  hyphen_ratio: "Hyphen Ratio",
  slash_ratio: "Slash Ratio",
  dot_ratio: "Dot Ratio",
  num_suspicious_keywords: "Suspicious Keyword Count",
  has_brand_impersonation: "Brand Impersonation",
  has_suspicious_tld: "Suspicious Domain Extension",
};

const FEATURE_DESCRIPTIONS = {
  url_length: "Longer URLs can be used to hide suspicious content or bury the real destination.",
  hostname_length: "Unusually long hostnames are often auto-generated rather than chosen by a real business.",
  subdomain_count: "Excess subdomains are a common trick to mimic a trusted brand (e.g. paypal.com.verify-login.ru).",
  entropy_full_url: "High randomness in the URL text can indicate an auto-generated or obfuscated address.",
  entropy_hostname: "High randomness in the hostname often points to a machine-generated malicious domain.",
  num_dots: "An unusual number of dots can signal a deceptive, multi-part fake domain.",
  num_hyphens: "Extra hyphens are frequently used to imitate a legitimate brand name.",
  num_at_symbols: "The '@' symbol can be used to disguise the real destination of a link.",
  num_question_marks: "Query strings can carry tracking parameters or obfuscated redirect targets.",
  num_equals_signs: "Many parameters can indicate tracking, obfuscation, or redirect-chaining attempts.",
  num_underscores: "Unusual punctuation patterns can be used to mimic legitimate-looking addresses.",
  num_percent_signs: "Percent-encoding can be used to hide malicious characters from a quick glance.",
  num_ampersands: "Many chained parameters can indicate a complex tracking or redirect scheme.",
  num_slashes: "Deep path structures can be used to bury malicious content several levels down.",
  num_digits: "A high digit count can indicate a randomly generated or obfuscated address.",
  digit_ratio: "A high proportion of digits relative to length is common in auto-generated URLs.",
  is_ip_host: "Legitimate sites rarely link directly to a raw IP address instead of a domain name.",
  uses_https: "Malicious sites are statistically less likely to use a valid HTTPS certificate.",
  has_punycode: "Punycode can be used to spoof lookalike domains with foreign characters (homograph attacks).",
  is_shortened: "Link shorteners can hide the true destination of a URL until it's too late.",
  has_double_slash_redirect: "A stray '//' in the path can be used to redirect visitors to a different site.",
  path_length: "A long or deep path can be used to bury malicious content away from the visible domain.",
  num_query_params: "Many query parameters can indicate tracking, obfuscation, or a crafted redirect chain.",
  hyphen_ratio: "A high proportion of hyphens (relative to length) is common in fake brand-name lookalikes.",
  slash_ratio: "A high proportion of slashes (relative to length) can indicate an unusually convoluted path.",
  dot_ratio: "A high proportion of dots (relative to length) can signal a deceptive multi-part fake domain.",
  num_suspicious_keywords: "Words like 'login', 'verify', or 'secure' are commonly used to bait phishing victims.",
  has_brand_impersonation: "A known brand name appears in the address, but the actual domain doesn't belong to that brand.",
  has_suspicious_tld: "Some domain extensions (e.g. .tk, .xyz) are free or cheap and disproportionately abused for phishing.",
};

const BOOLEAN_FEATURES = new Set([
  "is_ip_host",
  "uses_https",
  "has_punycode",
  "is_shortened",
  "has_double_slash_redirect",
  "has_brand_impersonation",
  "has_suspicious_tld",
]);

function labelFor(key) {
  return FEATURE_LABELS[key] ?? key.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function descriptionFor(key) {
  return FEATURE_DESCRIPTIONS[key] ?? "";
}

function isPlausibleUrl(value) {
  const trimmed = value.trim();
  if (!trimmed || /\s/.test(trimmed)) return false;
  if (trimmed.toLowerCase().startsWith("localhost")) return true;
  return trimmed.includes(".");
}

function formatValue(key, value) {
  if (BOOLEAN_FEATURES.has(key) && (value === 0 || value === 1)) {
    return value === 1 ? "Yes" : "No";
  }
  if (typeof value !== "number") return String(value);
  return Number.isInteger(value) ? String(value) : value.toFixed(3);
}

const form = document.getElementById("analyze-form");
const urlInput = document.getElementById("url-input");
const validationHint = document.getElementById("validation-hint");
const submitBtn = document.getElementById("submit-btn");
const errorBanner = document.getElementById("error-banner");
const riskCard = document.getElementById("risk-card");
const verdictBadge = document.getElementById("verdict-badge");
const confidenceLabel = document.getElementById("confidence-label");
const confidenceMeterFill = document.getElementById("confidence-meter-fill");
const domainAgeLine = document.getElementById("domain-age-line");
const explainability = document.getElementById("explainability");
const baselineCaption = document.getElementById("baseline-caption");
const featureTableBody = document.getElementById("feature-table-body");

urlInput.addEventListener("input", () => {
  const value = urlInput.value;
  if (!value.trim()) {
    urlInput.classList.remove("invalid");
    validationHint.textContent = "";
    validationHint.classList.remove("warning");
    return;
  }
  if (isPlausibleUrl(value)) {
    urlInput.classList.remove("invalid");
    validationHint.textContent = "";
    validationHint.classList.remove("warning");
  } else {
    urlInput.classList.add("invalid");
    validationHint.textContent = "This doesn't look like a valid URL.";
    validationHint.classList.add("warning");
  }
});

function hideError() {
  errorBanner.classList.add("hidden");
  errorBanner.textContent = "";
}

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.classList.remove("hidden");
  riskCard.classList.add("hidden");
  explainability.classList.add("hidden");
}

function setLoading(isLoading) {
  submitBtn.disabled = isLoading;
  submitBtn.textContent = isLoading ? "Analyzing…" : "Analyze";
}

function renderResult(result) {
  const isSafe = result.verdict === "safe";

  verdictBadge.textContent = isSafe ? "Safe" : "Malicious";
  verdictBadge.className = `verdict-badge ${isSafe ? "safe" : "malicious"}`;

  const confidencePct = Math.round(result.confidence * 100);
  confidenceLabel.textContent = `${confidencePct}% confidence`;

  confidenceMeterFill.className = `meter-fill ${isSafe ? "safe" : "malicious"}`;
  confidenceMeterFill.style.width = `${confidencePct}%`;

  if (result.domain_age && result.domain_age.lookup_successful) {
    const { age_days, creation_date } = result.domain_age;
    const dateOnly = creation_date ? creation_date.slice(0, 10) : "unknown date";
    domainAgeLine.textContent = `Domain registered ${age_days.toLocaleString()} days ago (${dateOnly})`;
    domainAgeLine.classList.remove("hidden");
  } else {
    domainAgeLine.textContent = "";
    domainAgeLine.classList.add("hidden");
  }

  // base_value and confidence are on different scales (P(malicious) vs. P(predicted class)),
  // so both sides of the caption are expressed as P(malicious) to stay arithmetically honest.
  const baselineMaliciousPct = Math.round(result.base_value * 100);
  const finalMaliciousPct = isSafe ? 100 - confidencePct : confidencePct;
  baselineCaption.textContent =
    `Baseline ${baselineMaliciousPct}% malicious → these factors moved the malicious probability to ${finalMaliciousPct}%`;

  const maxAbsContribution = Math.max(
    ...result.top_contributing_features.map((item) => Math.abs(item.contribution)),
    0.0001
  );

  featureTableBody.innerHTML = "";
  for (const item of result.top_contributing_features) {
    const row = document.createElement("tr");

    const featureCell = document.createElement("td");
    const description = descriptionFor(item.feature);
    featureCell.innerHTML = `
      <div class="feature-name">${labelFor(item.feature)}</div>
      ${description ? `<div class="feature-desc">${description}</div>` : ""}
    `;

    const valueCell = document.createElement("td");
    valueCell.textContent = formatValue(item.feature, item.value);

    const contributionCell = document.createElement("td");
    const towardMalicious = item.contribution >= 0;
    const barPct = (Math.abs(item.contribution) / maxAbsContribution) * 100;
    const sign = towardMalicious ? "+" : "−";
    contributionCell.innerHTML = `
      <div class="contribution-cell">
        <span class="contribution-value ${towardMalicious ? "positive" : "negative"}">${sign}${(Math.abs(item.contribution) * 100).toFixed(1)}%</span>
        <div class="contribution-bar-track">
          <div class="contribution-bar-fill ${towardMalicious ? "positive" : "negative"}" style="width: ${barPct}%"></div>
        </div>
      </div>
    `;

    row.append(featureCell, valueCell, contributionCell);
    featureTableBody.appendChild(row);
  }

  riskCard.classList.remove("hidden");
  explainability.classList.remove("hidden");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const url = urlInput.value.trim();
  if (!url) {
    validationHint.textContent = "Please enter a URL to analyze.";
    validationHint.classList.add("warning");
    return;
  }

  hideError();
  setLoading(true);

  try {
    const response = await fetch("/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, include_domain_age: true }),
    });

    let body;
    try {
      body = await response.json();
    } catch {
      body = null;
    }

    if (!response.ok) {
      const message = body && body.detail ? body.detail : "Something went wrong — please try again.";
      showError(message);
      return;
    }

    renderResult(body);
  } catch {
    showError("Could not reach the server. Please check your connection and try again.");
  } finally {
    setLoading(false);
  }
});
