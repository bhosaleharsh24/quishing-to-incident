import json
import random
import re
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

IPV4_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

SUSPICIOUS_WORDS = [
    "login", "verify", "kyc", "upi", "bank", "sbi", "hdfc", "icici",
    "mahabank", "axis", "urgent", "update", "alert", "secure", "account",
    "confirm", "reset", "pin", "otp", "password", "signin", "wallet",
    "freeze", "suspend", "blocked", "refund", "reward", "prize", "claim",
]

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "rb.gy",
    "is.gd", "ow.ly", "cutt.ly", "shorturl.at", "tiny.cc",
}

SUSPICIOUS_TLDS = {
    ".xyz", ".top", ".click", ".zip", ".tk", ".ml", ".ga", ".cf",
    ".gq", ".buzz", ".rest", ".shop", ".info", ".support", ".online",
}

FEATURE_NAMES = [
    "url_length",
    "host_length",
    "path_length",
    "num_dots",
    "num_hyphens",
    "num_slashes",
    "num_digits",
    "num_query_params",
    "has_ip",
    "has_at",
    "is_https",
    "suspicious_word_count",
    "has_shortener",
    "suspicious_tld",
    "subdomain_depth",
]


def extract_url_features(url: str) -> list[float]:
    url = (url or "").strip()
    lower_url = url.lower()
    is_https = 1.0 if lower_url.startswith("https://") else 0.0
    parsed = urlparse(url if "://" in url else f"http://{url}")
    hostname = (parsed.hostname or "").lower().strip(".")
    path_and_query = parsed.path + (f"?{parsed.query}" if parsed.query else "")

    has_ip = 1.0 if IPV4_RE.match(hostname) else 0.0
    tld = f".{hostname.rsplit('.', 1)[1]}" if (not has_ip and "." in hostname) else ""
    num_query_params = float(len([p for p in parsed.query.split("&") if p])) if parsed.query else 0.0
    suspicious_word_count = float(sum(1 for w in SUSPICIOUS_WORDS if w in lower_url))
    subdomain_depth = float(max(0, hostname.count(".") - 1)) if (hostname and not has_ip) else 0.0

    return [
        float(len(url)),
        float(len(hostname)),
        float(len(path_and_query)),
        float(hostname.count(".")),
        float(url.count("-")),
        float(parsed.path.count("/")),
        float(sum(ch.isdigit() for ch in url)),
        num_query_params,
        has_ip,
        1.0 if "@" in url else 0.0,
        is_https,
        suspicious_word_count,
        1.0 if hostname in SHORTENERS else 0.0,
        1.0 if tld in SUSPICIOUS_TLDS else 0.0,
        subdomain_depth,
    ]


def build_synthetic_dataset(seed: int = 42, per_class: int = 700) -> tuple[list[str], list[int]]:
    rng = random.Random(seed)
    urls: list[str] = []
    labels: list[int] = []

    benign_domains = [
        "example.org", "github.com", "wikipedia.org", "docs.python.org",
        "microsoft.com", "mozilla.org", "company.example", "university.edu",
        "newsportal.in", "data.gov.in", "apache.org", "stackoverflow.com",
        "medium.com", "meetup.com", "blog.developer.org", "portal.hr.example",
        "events.community.org", "science.example.org", "careers.acme.example",
        "catalog.books.example",
    ]
    benign_paths = [
        "/docs/getting-started", "/articles/2026/tech-review",
        "/events/register-now", "/about/leadership-team",
        "/courses/python-basics", "/help/faq", "/products/catalog",
        "/blog/release-notes", "/calendar/december", "/reports/q4-summary",
        "/wiki/Network_security", "/community/guidelines", "/maps/venue",
        "/downloads/guide", "/projects/overview", "/search",
    ]
    benign_auth_paths = [
        "/account/settings", "/login", "/support/ticket", "/security/tips",
        "/update/preferences", "/bank/branches",
    ]

    for _ in range(per_class):
        scheme = "https" if rng.random() < 0.88 else "http"
        if rng.random() < 0.04:
            # Edge case: benign shortened event link
            host = rng.choice(["bit.ly", "tinyurl.com", "t.co"])
            path = f"/{rng.randint(100, 999)}event{rng.choice(['A', 'B', 'C'])}"
            query = ""
        else:
            host = rng.choice(benign_domains)
            if rng.random() < 0.12:
                path = rng.choice(benign_auth_paths)
            else:
                path = rng.choice(benign_paths)
                if rng.random() < 0.25:
                    path += f"/{rng.choice(['intro', 'part', 'item', '2026'])}-{rng.randint(1, 99)}"
            query = ""
            if rng.random() < 0.22:
                query = f"?{rng.choice(['page', 'lang', 'ref', 'tab'])}={rng.choice(['1', '2', 'en', 'docs'])}"
        urls.append(f"{scheme}://{host}{path}{query}")
        labels.append(0)

    phish_brands = ["sbi", "hdfc", "icici", "axis", "mahabank", "upi", "paytm", "bank"]
    phish_lures = ["kyc", "verify", "urgent", "update", "alert", "confirm", "reset", "unlock", "refund", "otp"]
    phish_paths = [
        "verify-account", "kyc-update", "reset-pin", "urgent-login",
        "confirm-upi", "restore-access", "claim-reward", "otp-check", "secure-signin",
    ]
    phish_tlds = [".xyz", ".top", ".click", ".tk", ".info", ".online", ".shop", ".support", ".example"]

    for _ in range(per_class):
        pattern = rng.choices(["ip", "subdomain", "tld", "short_or_at", "subtle"], weights=[22, 28, 25, 17, 8])[0]
        scheme = "http" if rng.random() < 0.78 else "https"
        brand = rng.choice(phish_brands)
        lure1, lure2 = rng.sample(phish_lures, 2)
        path = rng.choice(phish_paths)
        token = rng.randint(1000, 99999)

        if pattern == "ip":
            ip = f"{rng.choice([192, 198, 203])}.{rng.choice([0, 51, 113])}.{rng.randint(1, 250)}.{rng.randint(2, 250)}"
            url = f"{scheme}://{ip}/{brand}-{lure1}-{path}?id={token}"
        elif pattern == "subdomain":
            sub = f"{brand}-{lure1}-{lure2}.{rng.choice(['login', 'verify', 'auth', 'secure'])}.example"
            url = f"{scheme}://{sub}/{path}/{token}"
        elif pattern == "tld":
            tld = rng.choice(phish_tlds)
            host = f"{brand}-{lure1}-{lure2}{tld}"
            url = f"{scheme}://{host}/{path}?user=acct{token}&confirm=1"
        elif pattern == "short_or_at":
            if rng.random() < 0.5:
                host = rng.choice(["bit.ly", "tinyurl.com", "rb.gy", "cutt.ly", "shorturl.at"])
                url = f"{scheme}://{host}/{brand}-{lure1}-{token}"
            else:
                ip = f"198.51.100.{rng.randint(2, 250)}"
                url = f"{scheme}://{brand}-notice.example@{ip}/{path}"
        else:
            # Harder phishing URLs with fewer obvious clues
            tld = rng.choice([".info", ".online", ".com", ".net"])
            url = f"{scheme}://{lure1}-portal-{rng.randint(10, 99)}{tld}/home?r={token}"

        urls.append(url)
        labels.append(1)

    return urls, labels


def main() -> None:
    urls, labels = build_synthetic_dataset()
    X = np.array([extract_url_features(u) for u in urls], dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    model = xgb.XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        base_score=0.5,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    metrics = {
        "dataset": "synthetic-offline-url-benchmark (demo)",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "false_positive_rate": round(fpr, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "feature_names": FEATURE_NAMES,
    }

    model_path = MODELS_DIR / "xgb_url_model.json"
    metrics_path = MODELS_DIR / "url_metrics.json"
    model.save_model(str(model_path))
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Model trained and saved successfully!")
    print(f" - Model:   {model_path}")
    print(f" - Metrics: {metrics_path}")
    print(
        f"Precision: {metrics['precision'] * 100:.1f}% | "
        f"Recall: {metrics['recall'] * 100:.1f}% | "
        f"FPR: {metrics['false_positive_rate'] * 100:.1f}% | "
        f"Accuracy: {metrics['accuracy'] * 100:.1f}%"
    )


if __name__ == "__main__":
    main()