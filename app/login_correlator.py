import csv
import json
import math
import os
import sqlite3
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import duckdb
import numpy as np
from sklearn.ensemble import IsolationForest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DATA_DIR = ROOT_DIR / "data"
LOGIN_CSV = DATA_DIR / "login_logs.csv"


def _default_db_path() -> Path:
    override = os.getenv("INCIDENTS_DB_PATH", "").strip()
    if override:
        return Path(override)
    if os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        return Path(tempfile.gettempdir()) / "incidents.db"
    return DATA_DIR / "incidents.db"


DB_PATH = _default_db_path()


def _to_epoch(ts: str) -> float:
    if not ts:
        return 0.0
    try:
        dt = datetime.fromisoformat(ts.strip().replace("Z", ""))
        return dt.replace(tzinfo=timezone.utc).timestamp()
    except Exception:
        return 0.0


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _ip_prefix(ip: str) -> str:
    parts = (ip or "").strip().split(".")
    return ".".join(parts[:3]) if len(parts) >= 3 else (ip or "")


def init_db(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS login_events (
                login_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                ts_epoch REAL NOT NULL,
                city TEXT,
                country TEXT,
                lat REAL,
                lon REAL,
                device TEXT,
                ip_address TEXT,
                status TEXT,
                distance_km REAL,
                speed_kmh REAL,
                is_new_device INTEGER,
                is_new_country INTEGER,
                if_raw_score REAL,
                anomaly_score REAL,
                is_anomalous INTEGER,
                reasons_json TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scanned_alerts (
                alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT UNIQUE NOT NULL,
                file_type TEXT,
                sender TEXT,
                recipient TEXT,
                subject TEXT,
                timestamp TEXT,
                ts_epoch REAL,
                text_excerpt TEXT,
                decoder_used TEXT,
                qr_urls_json TEXT,
                combined_risk_score REAL,
                risk_level TEXT,
                is_quishing INTEGER,
                language TEXT,
                urgency_score REAL,
                matched_phrases_json TEXT,
                url_analyses_json TEXT,
                top_reasons_json TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS incidents (
                incident_id TEXT PRIMARY KEY,
                alert_id INTEGER,
                login_id INTEGER,
                user_email TEXT,
                filename TEXT,
                email_time TEXT,
                login_time TEXT,
                minutes_after_email REAL,
                severity TEXT,
                incident_score REAL,
                language TEXT,
                location TEXT,
                device TEXT,
                ip_address TEXT,
                qr_url TEXT,
                distance_km REAL,
                speed_kmh REAL,
                timeline_json TEXT,
                evidence_json TEXT,
                narrative TEXT DEFAULT '',
                recommended_actions_json TEXT DEFAULT '[]'
            )
            """
        )
        conn.commit()


def analyze_login_logs(csv_path: Path = LOGIN_CSV, db_path: Path = DB_PATH) -> list[dict]:
    init_db(db_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Login log CSV not found at {csv_path}. Run 'python generate_data.py' first."
        )

    raw_rows: list[dict] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_rows.append(
                {
                    "user_email": row["user_email"].strip().lower(),
                    "timestamp": row["timestamp"].strip(),
                    "ts_epoch": _to_epoch(row["timestamp"]),
                    "city": row["city"].strip(),
                    "country": row["country"].strip(),
                    "lat": float(row["lat"]),
                    "lon": float(row["lon"]),
                    "device": row["device"].strip(),
                    "ip_address": row["ip_address"].strip(),
                    "status": row.get("status", "success").strip(),
                }
            )

    raw_rows.sort(key=lambda r: (r["user_email"], r["ts_epoch"]))

    # Compute each user's home location using median coordinates (robust against outliers)
    user_lats: dict[str, list[float]] = defaultdict(list)
    user_lons: dict[str, list[float]] = defaultdict(list)
    user_countries: dict[str, Counter] = defaultdict(Counter)
    for r in raw_rows:
        user_lats[r["user_email"]].append(r["lat"])
        user_lons[r["user_email"]].append(r["lon"])
        user_countries[r["user_email"]][r["country"]] += 1

    home_coords = {
        u: (median(user_lats[u]), median(user_lons[u])) for u in user_lats
    }
    home_country = {
        u: cnt.most_common(1)[0][0] for u, cnt in user_countries.items()
    }

    # Build behavioral features chronologically per user
    seen_devices: dict[str, set[str]] = defaultdict(set)
    seen_countries: dict[str, set[str]] = defaultdict(set)
    seen_ips: dict[str, set[str]] = defaultdict(set)
    prev_login: dict[str, dict] = {}
    features: list[list[float]] = []

    for r in raw_rows:
        u = r["user_email"]
        dt = datetime.fromisoformat(r["timestamp"].replace("Z", ""))
        hour_of_day = dt.hour + dt.minute / 60.0
        prefix = _ip_prefix(r["ip_address"])
        home_lat, home_lon = home_coords[u]
        dist_home = _haversine_km(home_lat, home_lon, r["lat"], r["lon"])

        if u not in prev_login:
            dist_prev = 0.0
            mins_prev = 0.0
            speed_kmh = 0.0
            is_new_device = 0
            is_new_country = 0
            is_new_ip = 0
        else:
            p = prev_login[u]
            dist_prev = _haversine_km(p["lat"], p["lon"], r["lat"], r["lon"])
            mins_prev = max((r["ts_epoch"] - p["ts_epoch"]) / 60.0, 1.0)
            speed_kmh = dist_prev / (mins_prev / 60.0)
            is_new_device = 0 if r["device"] in seen_devices[u] else 1
            is_new_country = 0 if r["country"] in seen_countries[u] else 1
            is_new_ip = 0 if prefix in seen_ips[u] else 1

        r["distance_km"] = round(dist_prev, 1)
        r["minutes_since_prev"] = round(mins_prev, 1)
        r["speed_kmh"] = round(speed_kmh, 1)
        r["distance_from_home_km"] = round(dist_home, 1)
        r["is_new_device"] = is_new_device
        r["is_new_country"] = is_new_country
        r["is_new_ip"] = is_new_ip

        features.append(
            [
                hour_of_day,
                dist_prev,
                min(speed_kmh, 25000.0),
                dist_home,
                float(is_new_device),
                float(is_new_country),
                float(is_new_ip),
            ]
        )

        prev_login[u] = r
        seen_devices[u].add(r["device"])
        seen_countries[u].add(r["country"])
        seen_ips[u].add(prefix)

    X = np.array(features, dtype=np.float64)
    iso = IsolationForest(n_estimators=150, contamination="auto", random_state=42)
    if_preds = iso.fit_predict(X)
    if_scores = iso.decision_function(X)

    results: list[dict] = []
    for r, pred, raw_score in zip(raw_rows, if_preds, if_scores):
        impossible_travel = r["distance_km"] > 300 and r["speed_kmh"] > 900
        reasons: list[str] = []
        if impossible_travel:
            reasons.append(
                f"Impossible travel: {r['distance_km']:.0f} km in "
                f"{r['minutes_since_prev']:.0f} min ({r['speed_kmh']:.0f} km/h)"
            )
        if r["is_new_country"]:
            reasons.append(
                f"New country: {r['country']} (usual: {home_country[r['user_email']]})"
            )
        if r["is_new_device"]:
            reasons.append(f"New device: {r['device']}")
        if r["is_new_ip"]:
            reasons.append(f"New IP subnet: {r['ip_address']}")

        # Scale anomaly score cleanly into 0..100
        if_risk = max(0.0, min(100.0, (0.15 - float(raw_score)) / 0.35 * 100.0))
        rule_boost = (
            (45.0 if impossible_travel else 0.0)
            + (25.0 if r["is_new_country"] else 0.0)
            + (15.0 if r["is_new_device"] else 0.0)
            + (10.0 if r["is_new_ip"] else 0.0)
        )
        anomaly_score = round(min(100.0, max(if_risk, rule_boost)), 1)
        is_anomalous = 1 if (impossible_travel or (pred == -1 and anomaly_score >= 60)) else 0

        if is_anomalous and not reasons:
            reasons.append(f"Isolation Forest outlier (score: {anomaly_score:.1f}/100)")

        r["if_raw_score"] = round(float(raw_score), 4)
        r["anomaly_score"] = anomaly_score
        r["is_anomalous"] = is_anomalous
        r["reasons"] = reasons
        results.append(r)

    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM login_events")
        conn.executemany(
            """
            INSERT INTO login_events (
                user_email, timestamp, ts_epoch, city, country, lat, lon,
                device, ip_address, status, distance_km, speed_kmh,
                is_new_device, is_new_country, if_raw_score, anomaly_score,
                is_anomalous, reasons_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r["user_email"], r["timestamp"], r["ts_epoch"],
                    r["city"], r["country"], r["lat"], r["lon"],
                    r["device"], r["ip_address"], r["status"],
                    r["distance_km"], r["speed_kmh"],
                    r["is_new_device"], r["is_new_country"],
                    r["if_raw_score"], r["anomaly_score"],
                    r["is_anomalous"], json.dumps(r["reasons"], ensure_ascii=False),
                )
                for r in results
            ],
        )
        conn.commit()

    return results


def save_scanned_alert(
    scan: dict, assessment: dict, db_path: Path = DB_PATH
) -> dict:
    init_db(db_path)
    ta = assessment["text_analysis"]
    url_analyses = assessment.get("url_analyses", [])
    top_reasons = url_analyses[0]["top_reasons"] if url_analyses else []
    recipient = (scan.get("recipient") or "").strip().lower()
    ts = scan.get("timestamp") or ""

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO scanned_alerts (
                filename, file_type, sender, recipient, subject, timestamp,
                ts_epoch, text_excerpt, decoder_used, qr_urls_json,
                combined_risk_score, risk_level, is_quishing, language,
                urgency_score, matched_phrases_json, url_analyses_json,
                top_reasons_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(filename) DO UPDATE SET
                file_type=excluded.file_type,
                sender=excluded.sender,
                recipient=excluded.recipient,
                subject=excluded.subject,
                timestamp=excluded.timestamp,
                ts_epoch=excluded.ts_epoch,
                text_excerpt=excluded.text_excerpt,
                decoder_used=excluded.decoder_used,
                qr_urls_json=excluded.qr_urls_json,
                combined_risk_score=excluded.combined_risk_score,
                risk_level=excluded.risk_level,
                is_quishing=excluded.is_quishing,
                language=excluded.language,
                urgency_score=excluded.urgency_score,
                matched_phrases_json=excluded.matched_phrases_json,
                url_analyses_json=excluded.url_analyses_json,
                top_reasons_json=excluded.top_reasons_json
            """,
            (
                scan["filename"],
                scan.get("file_type", ""),
                scan.get("sender", ""),
                recipient,
                scan.get("subject", ""),
                ts,
                _to_epoch(ts),
                (scan.get("text") or "")[:400],
                scan.get("decoder_used", "none"),
                json.dumps(scan.get("qr_urls", []), ensure_ascii=False),
                float(assessment["combined_risk_score"]),
                assessment["risk_level"],
                1 if assessment["is_quishing"] else 0,
                ta["language"],
                float(ta["urgency_score"]),
                json.dumps(ta["matched_phrases"], ensure_ascii=False),
                json.dumps(url_analyses, ensure_ascii=False),
                json.dumps(top_reasons, ensure_ascii=False),
            ),
        )
        conn.commit()
        row = conn.execute(
            "SELECT alert_id FROM scanned_alerts WHERE filename = ?",
            (scan["filename"],),
        ).fetchone()
    return {"alert_id": row[0], "filename": scan["filename"]}


def correlate_incidents(
    window_minutes: int = 120, db_path: Path = DB_PATH
) -> tuple[list[dict], float]:
    """Use DuckDB SQL to link Quishing alerts to anomalous logins within a time window."""
    t0 = time.perf_counter()
    init_db(db_path)

    with sqlite3.connect(db_path) as sconn:
        alert_rows = sconn.execute(
            """
            SELECT alert_id, filename, recipient, sender, subject, timestamp,
                   ts_epoch, combined_risk_score, risk_level, is_quishing,
                   language, qr_urls_json, matched_phrases_json, top_reasons_json
            FROM scanned_alerts
            """
        ).fetchall()
        login_rows = sconn.execute(
            """
            SELECT login_id, user_email, timestamp, ts_epoch, city, country,
                   device, ip_address, distance_km, speed_kmh, anomaly_score,
                   is_anomalous, reasons_json
            FROM login_events
            """
        ).fetchall()

    dconn = duckdb.connect(database=":memory:")
    dconn.execute(
        """
        CREATE TABLE alerts (
            alert_id INTEGER,
            filename VARCHAR,
            recipient VARCHAR,
            sender VARCHAR,
            subject VARCHAR,
            timestamp VARCHAR,
            ts_epoch DOUBLE,
            combined_risk_score DOUBLE,
            risk_level VARCHAR,
            is_quishing INTEGER,
            language VARCHAR,
            qr_urls_json VARCHAR,
            matched_phrases_json VARCHAR,
            top_reasons_json VARCHAR
        )
        """
    )
    dconn.execute(
        """
        CREATE TABLE logins (
            login_id INTEGER,
            user_email VARCHAR,
            timestamp VARCHAR,
            ts_epoch DOUBLE,
            city VARCHAR,
            country VARCHAR,
            device VARCHAR,
            ip_address VARCHAR,
            distance_km DOUBLE,
            speed_kmh DOUBLE,
            anomaly_score DOUBLE,
            is_anomalous INTEGER,
            reasons_json VARCHAR
        )
        """
    )

    if alert_rows:
        dconn.executemany(
            "INSERT INTO alerts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            alert_rows,
        )
    if login_rows:
        dconn.executemany(
            "INSERT INTO logins VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            login_rows,
        )

    joined = dconn.execute(
        """
        SELECT
            a.alert_id, a.filename, a.recipient, a.sender, a.subject,
            a.timestamp, a.combined_risk_score, a.risk_level, a.language,
            a.qr_urls_json, a.matched_phrases_json, a.top_reasons_json,
            l.login_id, l.timestamp, l.city, l.country, l.device, l.ip_address,
            l.distance_km, l.speed_kmh, l.anomaly_score, l.reasons_json,
            ROUND((l.ts_epoch - a.ts_epoch) / 60.0, 1) AS minutes_after_email
        FROM alerts a
        INNER JOIN logins l
            ON LOWER(TRIM(a.recipient)) = LOWER(TRIM(l.user_email))
        WHERE a.is_quishing = 1
          AND a.ts_epoch > 0
          AND l.is_anomalous = 1
          AND l.ts_epoch >= (a.ts_epoch - 300)
          AND l.ts_epoch <= (a.ts_epoch + ?)
        ORDER BY l.ts_epoch DESC
        """,
        [int(window_minutes) * 60],
    ).fetchall()
    dconn.close()

    incidents: list[dict] = []
    with sqlite3.connect(db_path) as sconn:
        sconn.execute("DELETE FROM incidents")
        for idx, row in enumerate(joined, start=1):
            (
                alert_id, filename, user_email, sender, subject,
                email_time, risk_score, risk_level, language,
                qr_urls_json, phrases_json, url_reasons_json,
                login_id, login_time, city, country, device, ip_address,
                distance_km, speed_kmh, anomaly_score, login_reasons_json,
                minutes_after,
            ) = row

            qr_urls = json.loads(qr_urls_json or "[]")
            phrases = json.loads(phrases_json or "[]")
            url_reasons = json.loads(url_reasons_json or "[]")
            login_reasons = json.loads(login_reasons_json or "[]")
            qr_url = qr_urls[0] if qr_urls else ""

            incident_score = round(
                min(100.0, 0.5 * risk_score + 0.5 * anomaly_score + 10.0), 1
            )
            if incident_score >= 85:
                severity = "CRITICAL"
            elif incident_score >= 65:
                severity = "HIGH"
            else:
                severity = "MEDIUM"

            inc_id = f"INC-2026-{idx:03d}"
            timeline = [
                {
                    "time": email_time,
                    "stage": "Quishing Delivery",
                    "detail": f"Suspicious {language} message '{filename}' from {sender or 'unknown'} arrived with embedded QR code.",
                },
                {
                    "time": email_time,
                    "stage": "Offline QR & ML Detection",
                    "detail": f"Decoded URL flagged ({risk_score}/100, {risk_level}): {qr_url}",
                },
                {
                    "time": login_time,
                    "stage": "Anomalous Login",
                    "detail": f"Login from {city}, {country} ({ip_address}, {device}) {minutes_after:+.1f} min after email.",
                },
                {
                    "time": login_time,
                    "stage": "Incident Correlated",
                    "detail": f"DuckDB linked QR alert and suspicious login for {user_email} ({severity}).",
                },
            ]
            evidence = {
                "sender": sender,
                "subject": subject,
                "matched_phrases": phrases,
                "shap_reasons": url_reasons,
                "login_reasons": login_reasons,
                "url_risk_score": risk_score,
                "login_anomaly_score": anomaly_score,
            }

            sconn.execute(
                """
                INSERT INTO incidents (
                    incident_id, alert_id, login_id, user_email, filename,
                    email_time, login_time, minutes_after_email, severity,
                    incident_score, language, location, device, ip_address,
                    qr_url, distance_km, speed_kmh, timeline_json, evidence_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inc_id, alert_id, login_id, user_email, filename,
                    email_time, login_time, float(minutes_after), severity,
                    incident_score, language, f"{city}, {country}", device,
                    ip_address, qr_url, float(distance_km), float(speed_kmh),
                    json.dumps(timeline, ensure_ascii=False),
                    json.dumps(evidence, ensure_ascii=False),
                ),
            )

            incidents.append(
                {
                    "incident_id": inc_id,
                    "alert_id": alert_id,
                    "login_id": login_id,
                    "user_email": user_email,
                    "filename": filename,
                    "email_time": email_time,
                    "login_time": login_time,
                    "minutes_after_email": float(minutes_after),
                    "severity": severity,
                    "incident_score": incident_score,
                    "language": language,
                    "location": f"{city}, {country}",
                    "device": device,
                    "ip_address": ip_address,
                    "qr_url": qr_url,
                    "distance_km": float(distance_km),
                    "speed_kmh": float(speed_kmh),
                    "timeline": timeline,
                    "evidence": evidence,
                    "narrative": "",
                    "recommended_actions": [],
                }
            )
        sconn.commit()

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return incidents, latency_ms


def get_dashboard_data(db_path: Path = DB_PATH) -> dict:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        alerts = [dict(r) for r in conn.execute("SELECT * FROM scanned_alerts ORDER BY alert_id DESC").fetchall()]
        logins = [dict(r) for r in conn.execute("SELECT * FROM login_events ORDER BY ts_epoch DESC").fetchall()]
        inc_rows = [dict(r) for r in conn.execute("SELECT * FROM incidents ORDER BY incident_score DESC, incident_id ASC").fetchall()]

    for a in alerts:
        a["qr_urls"] = json.loads(a.pop("qr_urls_json") or "[]")
        a["matched_phrases"] = json.loads(a.pop("matched_phrases_json") or "[]")
        a["url_analyses"] = json.loads(a.pop("url_analyses_json") or "[]")
        a["top_reasons"] = json.loads(a.pop("top_reasons_json") or "[]")

    for l in logins:
        l["reasons"] = json.loads(l.pop("reasons_json") or "[]")

    for i in inc_rows:
        i["timeline"] = json.loads(i.pop("timeline_json") or "[]")
        i["evidence"] = json.loads(i.pop("evidence_json") or "{}")
        i["recommended_actions"] = json.loads(i.pop("recommended_actions_json") or "[]")

    return {"alerts": alerts, "logins": logins, "incidents": inc_rows}


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from app.phish_model import assess_artifact
    from app.qr_scanner import scan_artifact

    logins = analyze_login_logs()
    flagged = [l for l in logins if l["is_anomalous"]]
    print(f"Analyzed {len(logins)} logins | Flagged suspicious: {len(flagged)}")
    for l in flagged:
        print(f"  - {l['user_email']} @ {l['timestamp']} ({l['city']}, {l['country']}) Score: {l['anomaly_score']}/100")

    for fp in sorted(DATA_DIR.iterdir()):
        if fp.suffix.lower() in {".pdf", ".eml"}:
            scan = scan_artifact(fp.read_bytes(), fp.name)
            assessment = assess_artifact(scan)
            save_scanned_alert(scan, assessment)

    incidents, latency_ms = correlate_incidents()
    print(f"\nDuckDB correlated {len(incidents)} incident(s) in {latency_ms} ms:")
    for inc in incidents:
        print(
            f"  [{inc['incident_id']}] {inc['severity']} ({inc['incident_score']}/100) | "
            f"{inc['user_email']} | {inc['filename']} ({inc['language']}) -> "
            f"{inc['location']} (+{inc['minutes_after_email']} min)"
        )