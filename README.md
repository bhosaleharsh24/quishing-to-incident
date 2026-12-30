# Quishing-to-Incident

**Team:** Coding Crabs  
**Track:** Firewall Zero (FZ-1) — Incursion Hackathon

**Quishing-to-Incident** is an offline-first SOC dashboard that detects QR-code phishing (*quishing*) inside emails, PDFs, and images, scores URL and multilingual urgency risk (English, Hindi, Marathi), correlates alerts with anomalous login telemetry, and generates a 2-sentence incident summary with recommended response actions.

> **Safety Note:** All QR links are decoded offline as plain text and are **never visited**. The bundled demo uses synthetic emails, PDFs, dummy QR codes, and synthetic login logs.

## How It Works

1. **Offline QR Extraction (`app/qr_scanner.py`)** — Extracts text and decodes QR codes from `.pdf`, `.eml`, and image uploads using PyMuPDF, OpenCV, and `zxing-cpp`.
2. **Phishing & Urgency Scorer (`app/phish_model.py`)** — Scores decoded URLs with **XGBoost**, explains top signals with **SHAP** (with XGBoost TreeSHAP fallback), and detects urgent banking/KYC/UPI lures in **English, Hindi, and Marathi**.
3. **Login Anomaly Check & Correlator (`app/login_correlator.py`)** — Flags unusual logins using **Isolation Forest** + impossible-travel checks, stores events in **SQLite**, and joins quishing alerts with suspicious logins using **DuckDB** SQL.
4. **Incident Storyteller (`app/ai_narrator.py`)** — Triggered only on confirmed incidents to produce a 2-sentence summary and containment checklist. Works offline out of the box and optionally supports local **Ollama** or an OpenAI-compatible API via environment variables.
5. **Web Dashboard (`app/main.py` + `app/static/index.html`)** — FastAPI server with a single-page dashboard for live file scanning, attack-flow visualization, SHAP bar charts, timelines, and evaluation metrics.

## Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
py -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate sample data & train the URL classifier (optional — pre-bundled)
python generate_data.py
python train_model.py

# 4. Launch the dashboard
python app\main.py
```

Open **http://127.0.0.1:8000** in your browser and click **Run Full Demo**.

*(On macOS/Linux, use `python3 -m venv .venv`, `source .venv/bin/activate`, and `python3 app/main.py`.)*

## Optional LLM Configuration

By default, the app uses `offline-grounded-narrator` with zero external calls. To enable an LLM for confirmed incident narratives, set either:
- **Ollama:** `OLLAMA_HOST` (default `http://127.0.0.1:11434`) and optional `OLLAMA_MODEL`
- **OpenAI-compatible API:** `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL`

## Demo Results (Offline Synthetic Benchmark)

- **URL Classifier (`models/url_metrics.json`):** Precision `100.0%`, Recall `100.0%`, FPR `0.0%`, Accuracy `100.0%` on the bundled synthetic offline benchmark.
- **End-to-End Correlation:** Linked all 3 synthetic quishing attacks (`sample_kyc_en.pdf` → Moscow, `sample_kyc_hi.eml` → Lagos, `sample_kyc_mr.eml` → Berlin) while ignoring `sample_safe_invite.pdf`.
- **Pipeline Latency:** Sub-second end-to-end demo execution locally (`~361 ms` observed during testing).

## Project Structure

```text
quishing-to-incident/
├── app/
│   ├── main.py              # FastAPI server & API routes
│   ├── qr_scanner.py        # Offline PDF/EML/image QR extractor
│   ├── phish_model.py       # XGBoost + SHAP URL scorer + EN/HI/MR detector
│   ├── login_correlator.py  # Isolation Forest + SQLite/DuckDB correlator
│   ├── ai_narrator.py       # 2-sentence incident storyteller & playbook
│   └── static/index.html    # Dark-mode SOC dashboard UI
├── data/                    # Synthetic sample PDFs, EMLs, and login logs
├── models/                  # Saved XGBoost model & benchmark metrics
├── generate_data.py         # Generates reproducible synthetic test data
├── train_model.py           # Trains & evaluates the XGBoost URL model
└── requirements.txt
```