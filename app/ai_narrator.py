import json
import os
import sqlite3
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

def _default_db_path() -> Path:
    override = os.getenv("INCIDENTS_DB_PATH", "").strip()
    if override:
        return Path(override)
    if os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        return Path(tempfile.gettempdir()) / "incidents.db"
    return ROOT_DIR / "data" / "incidents.db"


DB_PATH = _default_db_path()


def _extract_host(url: str) -> str:
    if not url:
        return "malicious-domain"
    parsed = urlparse(url if "://" in url else f"http://{url}")
    return parsed.hostname or url


def _build_recommended_actions(inc: dict) -> list[str]:
    user = inc.get("user_email", "the affected user")
    ip = inc.get("ip_address", "unknown IP")
    device = inc.get("device", "unknown device")
    sender = (inc.get("evidence") or {}).get("sender") or "the sender"
    host = _extract_host(inc.get("qr_url", ""))
    phrases = (inc.get("evidence") or {}).get("matched_phrases") or []
    joined_phrases = " ".join(str(p).lower() for p in phrases)

    actions = [
        f"Revoke all active sessions for {user} and force an immediate password + MFA reset.",
        f"Block IP {ip}, quarantine device '{device}', and block sender '{sender}' and domain '{host}' at the gateway.",
        f"Notify {user} via a separate trusted channel to verify whether they scanned the QR code inside '{inc.get('filename', 'the file')}'.",
    ]
    if any(k in joined_phrases for k in ("kyc", "upi", "bank", "बैंक", "बँक", "खाते", "खाता")):
        actions.append(
            "Advise the user to check linked bank/UPI activity immediately and freeze payment credentials if entered."
        )
    else:
        actions.append(
            "Audit recent inbox rules, OAuth grants, and sign-in logs for signs of lateral movement."
        )
    return actions


def _build_prompt(inc: dict) -> str:
    ev = inc.get("evidence") or {}
    shap_reasons = [r.get("reason", "") for r in (ev.get("shap_reasons") or [])[:3]]
    login_reasons = (ev.get("login_reasons") or [])[:3]
    return (
        "You are a SOC incident analyst. Write EXACTLY 2 clear, concise sentences explaining "
        "this correlated QR-code phishing (quishing) incident and why it is dangerous, using "
        "only the facts below. Do not invent facts or add bullet points.\n\n"
        f"User: {inc.get('user_email')}\n"
        f"File: {inc.get('filename')} (Language: {inc.get('language')})\n"
        f"Sender: {ev.get('sender') or 'unknown'}\n"
        f"QR URL: {inc.get('qr_url')} (Risk score: {ev.get('url_risk_score')}/100)\n"
        f"Top URL clues: {', '.join(shap_reasons)}\n"
        f"Anomalous login: {inc.get('location')} via {inc.get('device')} ({inc.get('ip_address')}) "
        f"{inc.get('minutes_after_email'):+.1f} minutes after email delivery\n"
        f"Travel/login clues: {', '.join(login_reasons)}\n"
        f"Severity: {inc.get('severity')} ({inc.get('incident_score')}/100)\n"
    )


def _try_ollama(prompt: str) -> tuple[str | None, str | None]:
    if os.getenv("VERCEL") and not os.getenv("OLLAMA_HOST", "").strip():
        return None, None
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "").strip()
    try:
        if not model:
            req = urllib.request.Request(f"{host}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                tags = json.loads(resp.read().decode("utf-8"))
            models = tags.get("models") or []
            if not models:
                return None, None
            model = models[0].get("name", "")
            if not model:
                return None, None

        payload = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": 140},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{host}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = (data.get("response") or "").strip().replace("\n", " ")
        if text:
            return text, f"ollama ({model})"
    except Exception:
        return None, None
    return None, None


def _try_openai_compatible(prompt: str) -> tuple[str | None, str | None]:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    model = os.getenv("LLM_MODEL", "").strip()
    if not (api_key and base_url and model):
        return None, None
    try:
        payload = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 160,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
            .replace("\n", " ")
        )
        if text:
            return text, f"api-llm ({model})"
    except Exception:
        return None, None
    return None, None


def _deterministic_narrative(inc: dict) -> str:
    ev = inc.get("evidence") or {}
    user = inc.get("user_email", "Unknown user")
    lang = inc.get("language", "English")
    filename = inc.get("filename", "attachment")
    host = _extract_host(inc.get("qr_url", ""))
    url_score = ev.get("url_risk_score", 0)
    location = inc.get("location", "an unknown location")
    device = inc.get("device", "an unknown device")
    ip = inc.get("ip_address", "unknown IP")
    mins = inc.get("minutes_after_email", 0.0)
    dist = inc.get("distance_km", 0.0)
    speed = inc.get("speed_kmh", 0.0)
    severity = inc.get("severity", "HIGH")
    score = inc.get("incident_score", 0.0)

    shap_list = ev.get("shap_reasons") or []
    top_clue = shap_list[0].get("reason", "suspicious URL pattern") if shap_list else "suspicious URL pattern"

    travel_note = (
        f"an impossible-travel login from {location} ({dist:.0f} km, {speed:.0f} km/h)"
        if dist > 300 and speed > 900
        else f"an anomalous login from {location}"
    )

    sentence_1 = (
        f"{user} received a {lang} quishing file ('{filename}') containing a QR link to "
        f"'{host}' (risk {url_score}/100, top signal: {top_clue}), followed {mins:+.1f} minutes "
        f"later by {travel_note} on {device} ({ip})."
    )
    sentence_2 = (
        f"This {severity} incident ({score}/100) strongly indicates likely credential compromise "
        f"via the QR phishing lure, requiring immediate session revocation, account lockout/reset, "
        f"and gateway blocking of the sender and IP."
    )
    return f"{sentence_1} {sentence_2}"


def generate_incident_narrative(inc: dict) -> dict:
    """Generate a 2-sentence incident summary and action list (LLM if available, else offline)."""
    prompt = _build_prompt(inc)
    narrative, mode = _try_openai_compatible(prompt)
    if not narrative:
        narrative, mode = _try_ollama(prompt)
    if not narrative:
        narrative = _deterministic_narrative(inc)
        mode = "offline-grounded-narrator"

    actions = _build_recommended_actions(inc)
    return {
        "narrative": narrative,
        "recommended_actions": actions,
        "narrator_mode": mode,
    }


def enrich_incidents_with_narratives(
    incidents: list[dict], db_path: Path = DB_PATH
) -> tuple[list[dict], float]:
    """Run storytelling ONLY on confirmed incidents and persist results to SQLite."""
    t0 = time.perf_counter()
    enriched: list[dict] = []

    with sqlite3.connect(db_path) as conn:
        for inc in incidents:
            story = generate_incident_narrative(inc)
            inc_copy = dict(inc)
            inc_copy["narrative"] = story["narrative"]
            inc_copy["recommended_actions"] = story["recommended_actions"]
            inc_copy["narrator_mode"] = story["narrator_mode"]

            conn.execute(
                """
                UPDATE incidents
                SET narrative = ?, recommended_actions_json = ?
                WHERE incident_id = ?
                """,
                (
                    inc_copy["narrative"],
                    json.dumps(inc_copy["recommended_actions"], ensure_ascii=False),
                    inc_copy["incident_id"],
                ),
            )
            enriched.append(inc_copy)
        conn.commit()

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return enriched, latency_ms


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from app.login_correlator import get_dashboard_data

    data = get_dashboard_data()
    incidents = data["incidents"]
    if not incidents:
        print("No incidents found. Run 'python app\\login_correlator.py' first.")
    else:
        enriched, latency_ms = enrich_incidents_with_narratives(incidents)
        print(f"Generated AI stories for {len(enriched)} incident(s) in {latency_ms} ms:\n")
        for inc in enriched:
            print(f"[{inc['incident_id']}] {inc['user_email']} ({inc['narrator_mode']})")
            print(f"  Summary: {inc['narrative']}")
            print("  Actions:")
            for act in inc["recommended_actions"]:
                print(f"   - {act}")
            print()