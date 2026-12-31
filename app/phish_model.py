import re
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

try:
    import shap
except ImportError:
    shap = None

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from train_model import FEATURE_NAMES, extract_url_features

MODEL_PATH = ROOT_DIR / "models" / "xgb_url_model.json"

FEATURE_DESCRIPTIONS = {
    "url_length": "Total URL length",
    "host_length": "Domain/host length",
    "path_length": "Path and query length",
    "num_dots": "Dots in domain (possible subdomain spoofing)",
    "num_hyphens": "Hyphens in URL",
    "num_slashes": "Path depth (number of slashes)",
    "num_digits": "Numeric characters in URL",
    "num_query_params": "Query parameters count",
    "has_ip": "Uses raw IP address instead of a domain name",
    "has_at": "Contains '@' symbol (URL redirect trick)",
    "is_https": "HTTPS encryption status",
    "suspicious_word_count": "Banking / KYC / urgency keywords in URL",
    "has_shortener": "Uses URL shortener service",
    "suspicious_tld": "Uses high-risk domain ending",
    "subdomain_depth": "Extra nested subdomains",
}

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

MARATHI_MARKERS = [
    "तुमचे", "होईल", "लगेच", "तात्काळ", "बँक", "वाचवण्यासाठी",
    "खालील", "करून", "आणि", "पूर्ण करा", "खाते बंद होईल", "सेवा",
]

HINDI_MARKERS = [
    "आपका", "होगा", "जाएगा", "तुरंत", "करें", "वरना",
    "दिए", "गए", "अपना", "में", "और", "बैंक खाता",
]

URGENCY_PHRASES = {
    "English": [
        "urgent", "immediately", "within 24 hours", "suspended",
        "account block", "will be blocked", "verify kyc", "kyc verification",
        "upi freeze", "freeze", "action required", "reset pin",
        "unauthorized", "security alert", "deactivated", "confirm now",
        "locked", "otp", "expire",
    ],
    "Hindi": [
        "तुरंत", "तुरंत सूचना", "खाता बंद होगा", "बंद हो जाएगा", "वरना",
        "24 घंटे में", "बैंक खाता", "अपडेट करें", "kyc अपडेट",
        "सत्यापित करें", "अवरुद्ध", "चेतावनी", "ओटीपी", "तुरंत स्कैन",
    ],
    "Marathi": [
        "तात्काळ", "लगेच", "बँक खाते", "खाते बंद होईल", "बंद होईल",
        "वाचवण्यासाठी", "पूर्ण करा", "kyc पूर्ण", "upi सेवा",
        "ब्लॉक होईल", "अपडेट करा", "तपासणी करा", "लगेच स्कॅन",
    ],
}

_MODEL: xgb.XGBClassifier | None = None
_EXPLAINER = None


def _get_model() -> xgb.XGBClassifier:
    global _MODEL
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. Run 'python train_model.py' first."
            )
        model = xgb.XGBClassifier()
        model.load_model(str(MODEL_PATH))
        _MODEL = model
    return _MODEL


def _compute_shap_row(model: xgb.XGBClassifier, X: np.ndarray) -> tuple[np.ndarray, str]:
    global _EXPLAINER
    if shap is not None:
        try:
            if _EXPLAINER is None:
                _EXPLAINER = shap.TreeExplainer(model)
            sv = _EXPLAINER.shap_values(X)
            if isinstance(sv, list):
                row = np.asarray(sv[1], dtype=float)[0]
            else:
                arr = np.asarray(sv, dtype=float)
                if arr.ndim == 3:
                    row = arr[0, :, 1]
                elif arr.ndim == 2:
                    row = arr[0]
                else:
                    row = arr
            return row, "shap.TreeExplainer"
        except Exception:
            pass
    # Exact TreeSHAP directly from XGBoost (works without the heavy shap/pandas deps)
    dmat = xgb.DMatrix(X, feature_names=FEATURE_NAMES)
    contribs = model.get_booster().predict(dmat, pred_contribs=True)
    return np.asarray(contribs[0, :-1], dtype=float), "xgboost-TreeSHAP"


def _format_reason(feat: str, val: float, shap_val: float) -> str:
    label = FEATURE_DESCRIPTIONS.get(feat, feat)
    if feat == "is_https":
        status = "Uses HTTPS" if val >= 1.0 else "No HTTPS (plain HTTP)"
        direction = "increases risk" if shap_val > 0 else "reduces risk"
        return f"{status} ({direction})"
    if feat in {"has_ip", "has_at", "has_shortener", "suspicious_tld"}:
        if val >= 1.0:
            return f"{label} (yes)"
        return f"{label} (no)"
    return f"{label}: {int(val) if val.is_integer() else round(val, 2)}"


def score_url(url: str) -> dict:
    model = _get_model()
    feats = extract_url_features(url)
    X = np.array([feats], dtype=np.float32)

    prob = float(model.predict_proba(X)[0][1])
    risk_score = round(prob * 100.0, 1)

    shap_row, explainer_used = _compute_shap_row(model, X)
    contributions = []
    for name, val, sv in zip(FEATURE_NAMES, feats, shap_row):
        contributions.append(
            {
                "feature": name,
                "label": FEATURE_DESCRIPTIONS.get(name, name),
                "value": float(val),
                "shap_value": round(float(sv), 4),
                "direction": "risk" if sv > 0 else "safe",
                "reason": _format_reason(name, float(val), float(sv)),
            }
        )

    risk_drivers = [c for c in contributions if c["shap_value"] > 0]
    if risk_score >= 35 and risk_drivers:
        top_reasons = sorted(risk_drivers, key=lambda c: c["shap_value"], reverse=True)[:3]
    else:
        top_reasons = sorted(contributions, key=lambda c: abs(c["shap_value"]), reverse=True)[:3]

    return {
        "url": url,
        "phishing_probability": round(prob, 4),
        "risk_score": risk_score,
        "verdict": "PHISHING" if risk_score >= 50 else "SAFE",
        "explainer": explainer_used,
        "top_reasons": top_reasons,
    }


def analyze_text_urgency(text: str) -> dict:
    text = text or ""
    lower_text = text.lower()

    if DEVANAGARI_RE.search(text):
        mr_hits = sum(1 for m in MARATHI_MARKERS if m in text)
        hi_hits = sum(1 for h in HINDI_MARKERS if h in text)
        language = "Marathi" if mr_hits > hi_hits else "Hindi"
    else:
        language = "English"

    matched_phrases: list[str] = []
    for lang, phrases in URGENCY_PHRASES.items():
        for phrase in phrases:
            haystack = lower_text if lang == "English" else text
            if phrase in haystack and phrase not in matched_phrases:
                matched_phrases.append(phrase)

    urgency_score = min(100.0, float(len(matched_phrases) * 20))
    return {
        "language": language,
        "urgency_score": urgency_score,
        "matched_phrases": matched_phrases,
        "is_urgent": urgency_score >= 40,
    }


def assess_artifact(scan_result: dict) -> dict:
    qr_urls = scan_result.get("qr_urls", [])
    url_results = [score_url(u) for u in qr_urls]
    text_result = analyze_text_urgency(scan_result.get("text", ""))

    max_url_score = max((u["risk_score"] for u in url_results), default=0.0)
    urgency_score = text_result["urgency_score"]

    if url_results:
        combined_score = round(
            min(100.0, max(0.75 * max_url_score + 0.25 * urgency_score, 0.9 * max_url_score, 0.65 * urgency_score)),
            1,
        )
    else:
        combined_score = round(urgency_score * 0.65, 1)

    if combined_score >= 70:
        risk_level = "HIGH"
    elif combined_score >= 35:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    is_quishing = bool(url_results) and combined_score >= 35
    return {
        "combined_risk_score": combined_score,
        "risk_level": risk_level,
        "is_quishing": is_quishing,
        "text_analysis": text_result,
        "url_analyses": url_results,
    }


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from app.qr_scanner import scan_artifact

    data_dir = ROOT_DIR / "data"
    for file_path in sorted(data_dir.iterdir()):
        if file_path.suffix.lower() in {".pdf", ".eml"}:
            scan = scan_artifact(file_path.read_bytes(), file_path.name)
            assessment = assess_artifact(scan)
            ta = assessment["text_analysis"]
            print(
                f"[{file_path.name}] Risk: {assessment['combined_risk_score']}/100 "
                f"({assessment['risk_level']}) | Quishing: {assessment['is_quishing']} | Lang: {ta['language']}"
            )
            print(f"  Urgent phrases ({int(ta['urgency_score'])}/100): {ta['matched_phrases']}")
            for u in assessment["url_analyses"]:
                print(f"  URL ({u['verdict']} {u['risk_score']}/100 via {u['explainer']}): {u['url']}")
                for r in u["top_reasons"]:
                    print(f"    - {r['reason']} (SHAP: {r['shap_value']:+})")