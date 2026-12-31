import json
import os
import socket
import sqlite3
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai_narrator import (
    _build_recommended_actions,
    _deterministic_narrative,
    enrich_incidents_with_narratives,
)
from app.login_correlator import (
    DATA_DIR,
    DB_PATH,
    LOGIN_CSV,
    analyze_login_logs,
    correlate_incidents,
    get_dashboard_data,
    init_db,
    save_scanned_alert,
)
from app.phish_model import assess_artifact
from app.qr_scanner import scan_artifact

STATIC_DIR = Path(__file__).resolve().parent / "static"
if not STATIC_DIR.exists():
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
METRICS_PATH = ROOT_DIR / "models" / "url_metrics.json"

ALLOWED_EXTS = {".pdf", ".eml", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}
IS_VERCEL = bool(os.getenv("VERCEL"))
MAX_UPLOAD_BYTES = (4 if IS_VERCEL else 10) * 1024 * 1024

_STATE = {
    "last_correlation_ms": 0.0,
    "last_narration_ms": 0.0,
    "narrator_mode": "offline-grounded-narrator",
}

app = FastAPI(title="Quishing-to-Incident API", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _ollama_reachable() -> bool:
    if IS_VERCEL and not os.getenv("OLLAMA_HOST", "").strip():
        return False
    raw = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    parsed = urlparse(raw if "://" in raw else f"http://{raw}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    try:
        with socket.create_connection((host, port), timeout=0.15):
            return True
    except OSError:
        return False


def _enrich_incidents_fast(incidents: list[dict]) -> tuple[list[dict], float]:
    has_api = all(
        os.getenv(k, "").strip() for k in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")
    )
    if has_api or _ollama_reachable():
        enriched, ms = enrich_incidents_with_narratives(incidents, DB_PATH)
        mode = enriched[0].get("narrator_mode", "llm") if enriched else "llm"
        _STATE["narrator_mode"] = mode
        return enriched, ms

    t0 = time.perf_counter()
    enriched: list[dict] = []
    with sqlite3.connect(DB_PATH) as conn:
        for inc in incidents:
            inc_copy = dict(inc)
            inc_copy["narrative"] = _deterministic_narrative(inc_copy)
            inc_copy["recommended_actions"] = _build_recommended_actions(inc_copy)
            inc_copy["narrator_mode"] = "offline-grounded-narrator"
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
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    _STATE["narrator_mode"] = "offline-grounded-narrator"
    return enriched, ms


def _ensure_logins_loaded() -> None:
    init_db(DB_PATH)
    with sqlite3.connect(DB_PATH) as conn:
        count = conn.execute("SELECT COUNT(*) FROM login_events").fetchone()[0]
    if count == 0 and LOGIN_CSV.exists():
        analyze_login_logs(LOGIN_CSV, DB_PATH)


def _run_full_pipeline_for_bytes(raw_bytes: bytes, filename: str, window_minutes: int = 120) -> dict:
    safe_name = Path(filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTS))}",
        )
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise HTTPException(status_code=400, detail=f"File exceeds {limit_mb} MB limit.")

    t0 = time.perf_counter()
    _ensure_logins_loaded()

    scan = scan_artifact(raw_bytes, safe_name)
    assessment = assess_artifact(scan)
    save_scanned_alert(scan, assessment, DB_PATH)

    incidents, corr_ms = correlate_incidents(window_minutes=window_minutes, db_path=DB_PATH)
    incidents, narr_ms = _enrich_incidents_fast(incidents)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    _STATE["last_correlation_ms"] = corr_ms
    _STATE["last_narration_ms"] = narr_ms

    matched_incidents = [i for i in incidents if i["filename"] == safe_name]
    return {
        "scan": scan,
        "assessment": assessment,
        "matched_incidents": matched_incidents,
        "timing_ms": {
            "total_ms": total_ms,
            "correlation_ms": corr_ms,
            "narration_ms": narr_ms,
        },
        "narrator_mode": _STATE["narrator_mode"],
    }


def _load_metrics_summary(data: dict) -> dict:
    model_metrics = {}
    if METRICS_PATH.exists():
        model_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    alerts = data["alerts"]
    logins = data["logins"]
    incidents = data["incidents"]

    quishing_alerts = sum(1 for a in alerts if a["is_quishing"])
    anomalous_logins = sum(1 for l in logins if l["is_anomalous"])
    sample_names = {a["filename"] for a in alerts}
    expected_quish = {"sample_kyc_en.pdf", "sample_kyc_hi.eml", "sample_kyc_mr.eml"}
    expected_safe = {"sample_safe_invite.pdf"}

    demo_accuracy = None
    if expected_quish.issubset(sample_names) and expected_safe.issubset(sample_names):
        inc_files = {i["filename"] for i in incidents}
        tp = len(expected_quish & inc_files)
        tn = len(expected_safe - inc_files)
        demo_accuracy = round((tp + tn) / (len(expected_quish) + len(expected_safe)) * 100.0, 1)

    return {
        "model_metrics": model_metrics,
        "counts": {
            "total_alerts": len(alerts),
            "quishing_alerts": quishing_alerts,
            "safe_alerts": len(alerts) - quishing_alerts,
            "total_logins": len(logins),
            "anomalous_logins": anomalous_logins,
            "correlated_incidents": len(incidents),
        },
        "demo_correlation_accuracy_pct": demo_accuracy,
        "last_correlation_ms": _STATE["last_correlation_ms"],
        "last_narration_ms": _STATE["last_narration_ms"],
        "narrator_mode": _STATE["narrator_mode"],
    }


@app.get("/")
def serve_dashboard():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return {"status": "Backend running", "note": "Create app/static/index.html next."}
    return FileResponse(str(index_file))


@app.get("/api/health")
def health():
    return {"status": "ok", "narrator_mode": _STATE["narrator_mode"]}


@app.get("/api/samples")
def list_samples():
    if not DATA_DIR.exists():
        return {"samples": []}
    samples = [
        {"filename": p.name, "size_bytes": p.stat().st_size, "type": p.suffix.lower().lstrip(".")}
        for p in sorted(DATA_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTS
    ]
    return {"samples": samples}


@app.get("/api/dashboard")
def dashboard():
    _ensure_logins_loaded()
    data = get_dashboard_data(DB_PATH)
    for inc in data["incidents"]:
        inc.setdefault("narrator_mode", _STATE["narrator_mode"])
    return {
        **data,
        "metrics": _load_metrics_summary(data),
    }


@app.post("/api/scan")
async def scan_upload(file: UploadFile = File(...), window_minutes: int = 120):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")
    raw = await file.read()
    return _run_full_pipeline_for_bytes(raw, file.filename, window_minutes=window_minutes)


@app.post("/api/scan-sample/{filename}")
def scan_sample(filename: str, window_minutes: int = 120):
    safe_name = Path(filename).name
    target = (DATA_DIR / safe_name).resolve()
    if target.parent != DATA_DIR.resolve() or not target.exists():
        raise HTTPException(status_code=404, detail=f"Sample file '{safe_name}' not found.")
    return _run_full_pipeline_for_bytes(target.read_bytes(), safe_name, window_minutes=window_minutes)


@app.post("/api/run-demo")
def run_demo(window_minutes: int = 120):
    t0 = time.perf_counter()
    if LOGIN_CSV.exists():
        analyze_login_logs(LOGIN_CSV, DB_PATH)

    sample_files = [
        p for p in sorted(DATA_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in {".pdf", ".eml"}
    ]
    for fp in sample_files:
        scan = scan_artifact(fp.read_bytes(), fp.name)
        assessment = assess_artifact(scan)
        save_scanned_alert(scan, assessment, DB_PATH)

    incidents, corr_ms = correlate_incidents(window_minutes=window_minutes, db_path=DB_PATH)
    incidents, narr_ms = _enrich_incidents_fast(incidents)
    _STATE["last_correlation_ms"] = corr_ms
    _STATE["last_narration_ms"] = narr_ms

    data = get_dashboard_data(DB_PATH)
    for inc in data["incidents"]:
        inc.setdefault("narrator_mode", _STATE["narrator_mode"])

    return {
        "scanned_files": [p.name for p in sample_files],
        "timing_ms": {
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "correlation_ms": corr_ms,
            "narration_ms": narr_ms,
        },
        **data,
        "metrics": _load_metrics_summary(data),
    }


@app.post("/api/reset")
def reset_alerts():
    init_db(DB_PATH)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM scanned_alerts")
        conn.execute("DELETE FROM incidents")
        conn.commit()
    _STATE["last_correlation_ms"] = 0.0
    _STATE["last_narration_ms"] = 0.0
    return {"status": "cleared"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)