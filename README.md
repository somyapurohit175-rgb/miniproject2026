# AI-Powered Satellite-Based Water Quality Monitoring (miniproject2026)

Sentinel-2 + GLORIA → baseline ML + CNN-LSTM → anomaly detection → deterministic risk engine → guarded AI summaries → Streamlit dashboard with PDF/CSV reports.

All water-quality outputs are **satellite-derived screening estimates, not laboratory-confirmed measurements**.

## Quick start

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Terminal 1 — API (development/reference data if full ML artifacts are absent)
uvicorn backend.main:app --reload --port 8000

# Terminal 2 — Streamlit frontend
streamlit run frontend/app.py

# Automated tests
pytest tests/ -v
```

The dashboard defaults to `USE_MOCK=0` and calls FastAPI. Set `USE_MOCK=1` only
for standalone local mode. If the full Sentinel prediction CSV and hotspot JSON
are absent, the API uses explicitly labelled reference/mock observations.

## Artifact status

The ZIP contains the five executed notebooks, four lake verification figures,
report, source code and notebook-derived evaluation metrics. It does not contain
the full GLORIA raw CSVs, full Sentinel processed CSV/NPZ/JSON files, or trained
model binaries. Notebook preview CSVs are stored under `data/reference/` and
are explicitly not full datasets. See `data/raw/README.md`,
`data/processed/README.md`, `models/README.md` and `docs/UTKARSH_TASK_GUIDE.md`.

## Project layout

- `ml/` — executed EDA, Sentinel ingestion, baseline/anomaly and CNN-LSTM notebooks.
- `data/` — raw/processed data locations and notebook preview/reference artifacts.
- `models/` — notebook-derived metrics; trained weights must be handed off separately.
- `shared/` — deterministic risk engine, 3-tier guarded summariser and PDF/CSV report generator.
- `backend/` — FastAPI application exposing the six agreed endpoints.
- `frontend/` — Streamlit app, HTTP API client, Folium maps and Plotly charts.
- `tests/` — unit, API-contract and integration tests.
- `docs/` — report, architecture, task guide, project plans and verification figures.
- `dev_tools/` — architecture generator, notebook preview extractor and dev stand-in backend.

See `docs/UTKARSH_TASK_GUIDE.md` for the task-by-task runbook and explicit
remaining handoffs. API details are in `SPEC.md` and
`docs/API_CONTRACT_ADDENDUM.md`.

## Optional AI summarization

Install Ollama, then run `ollama pull qwen2.5:3b`. Optional Groq/Gemini keys go
in a local `.env` copied from `.env.example`; never commit credentials.

## Hydro-Observatory interface update

The Streamlit interface now follows the supplied 13-page *Interactive UI and Motion Design Specification*: a daylight-first limestone canvas, mineral borders, estuarine-teal controls, scientific serif headings, tabular telemetry, restrained 220 ms reveal motion, and reduced-motion support. The four workspaces are Map & Hotspots, Trends & Comparison, Incident Report, and Model Evaluation & QA. Folium retains satellite imagery and adds light/dark cartographic basemap choices.

The threshold reset action is implemented as a Streamlit `on_click` callback. Widget-owned session-state values are set before widget creation and reset only in the callback phase, preventing `StreamlitWidgetAlreadyInstantiatedError`.

PDF reports now explain NDWI, NDCI, NDTI, estimated chlorophyll-a, estimated TSS, anomaly score, and the deterministic risk score in plain language. They describe why each feature is used, what higher/lower values generally suggest, the rule-engine scaling and weighting, scene-quality context, hotspot limitations, and field/laboratory follow-up. CSV exports include provenance and interpretation notes. All estimates are explicitly distinguished from laboratory-confirmed measurements.

### Run in Windows

```bat
run_project.bat
```

Or start the backend and dashboard separately using the Quick start commands above. `USE_MOCK=1` is suitable for a local demonstration without a running API; mock/reference results remain labelled as such.
