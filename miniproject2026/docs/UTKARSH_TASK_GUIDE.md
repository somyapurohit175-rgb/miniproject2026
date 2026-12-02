# Utkarsh (Member B) — completed work, runbook and remaining handoffs

This guide maps the three supplied planning documents to the files in this
repository. Status is based on the supplied ZIP and tests executed in this
workspace on 2026-11-30.

**Status legend**
- ✅ Implemented and verified in this workspace.
- 🟡 Implemented, but needs a local/live service, original data, or teammate handoff.
- ⬜ Cannot be completed from the supplied files; the missing dependency is named.

## 1. Setup and repository orientation

1. Extract the ZIP and open the `miniproject2026/` folder.
2. Create and activate an environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env`; never commit `.env` or API keys.
4. The dashboard theme is in `.streamlit/config.toml`. Start Streamlit from the
   repository root so relative paths and package imports resolve.
5. The original three PDFs are retained in `docs/project_plans/`.

## 2. Day 1 — frontend foundation (Kickoff plan, Member B)

| Requirement | Status | Implementation / verification |
|---|---|---|
| Streamlit environment, dark theme and folder structure | ✅ | `.streamlit/config.toml`, `frontend/components/`, `frontend/utils/`, root requirements |
| API client and four-lake selector | ✅ | `frontend/api_client.py`, `frontend/app.py` |
| Standalone mock series for all four lakes | ✅ | `frontend/utils/mock_data.py`; UI labels mock data as mock |
| Folium satellite/dark basemaps and hotspot layers | ✅ | `frontend/components/map_view.py`; map-layer HTML test passes |
| KPI cards, risk labels, charts and incident card | ✅ | `frontend/components/kpi_cards.py`, `frontend/components/charts.py`, `frontend/app.py` |
| PDF inspection report and historical CSV download | ✅ | `shared/report_generator.py`; PDF/CSV integration test passes |
| Initial report content and architecture/methodology | ✅ | `docs/Final_Project_Report.docx`, Sections 1–4 |
| University-specific cover/certificate/declaration template | ⬜ | The university template was not included; transfer this report content into the official template |
| Design reference research/screenshots from Pinterest/Dribbble/etc. | ⬜ | The plan explicitly assigns this browsing/discussion to the team; no reference captures were supplied |

### How to run the standalone dashboard

```bash
# .env: USE_MOCK=1
streamlit run frontend/app.py
```

Mock data is intentionally synthetic and should only be used to demonstrate
layout and interaction. It is not an environmental observation.

## 3. Day 2 — deterministic risk engine, dashboard and PDF (Member B)

| Requirement | Status | Implementation / verification |
|---|---|---|
| One shared risk engine for backend and frontend | ✅ | `shared/risk_engine.py` |
| Configurable watch/high thresholds and slider overrides | ✅ | `shared/risk_thresholds.json`, `apply_overrides()` |
| Weighted 0–100 risk score and LOW/MEDIUM/HIGH classification | ✅ | Deterministic weighted sub-scores; never decided by an LLM |
| Triggered-rule explanations and missing-value handling | ✅ | `compute_risk()` |
| Unit tests for thresholds, boundaries, overrides and missing data | ✅ | `tests/test_risk_engine.py` |
| Dashboard risk/KPI views and threshold sliders | ✅ | `frontend/app.py`, `frontend/components/kpi_cards.py` |
| Downloadable inspection PDF and observation CSV | ✅ | `shared/report_generator.py`; exercised by integration tests |
| Report methodology / risk equation | ✅ | `docs/Final_Project_Report.docx`, Section 3.4 |

Risk engine defaults are in `shared/risk_thresholds.json`. The report and UI
explain that TSS watch levels and indicator weights are project heuristics;
Chl-a thresholds reference Carlson trophic-state bands. Satellite proxies are
not lab measurements.

## 4. Day 3 — AI incident summarizer, evaluation dashboard, architecture (Member B)

| Requirement | Status | Implementation / verification |
|---|---|---|
| Ollama Qwen2.5 3B first-priority tier | 🟡 | Implemented in `shared/llm_summary.py`; install Ollama and run `ollama pull qwen2.5:3b` locally for a real live test |
| Gemini/Groq cloud fallback | 🟡 | Implemented; requires a valid key in local `.env` and outbound network |
| Deterministic final fallback | ✅ | `template_summary()` uses verified observations and triggered rules |
| Exact Pydantic `IncidentSummary` schema | ✅ | `shared/llm_summary.py` |
| Risk-level, number, confidence and unsupported-claim validation | ✅ | `validate_and_sanitize_summary()` |
| Required summarizer tests | ✅ | `tests/test_llm_summary.py`; fake Ollama server verifies the Ollama path and fallback |
| Live Ollama JSON screenshot | ⬜ | Cannot be captured here: Ollama is not installed/running in this workspace. Capture after running the dashboard locally |
| AI source status, regenerate button and fallback trace | ✅ | AI incident card in `frontend/app.py` |
| Regression/anomaly evaluation tables and ONNX charts | ✅ | `frontend/components/charts.py`; source metrics in `models/metrics_comparison.json` |
| Training/parity figure display when figures exist | 🟡 | Dashboard embeds optional figures from `docs/figures/`; original model plots were not supplied except architecture and lake QA plots |
| Three-tier architecture diagram | ✅ | `docs/figures/architecture.png`; generator `dev_tools/make_architecture.py` |
| Insert architecture figure into report Section 3 | ✅ | `docs/Final_Project_Report.docx`, Figure 3.1 |
| Section 6 results tables with actual notebook metrics | ✅ | Report Tables 6.1–6.3; values transcribed from saved notebook outputs and `models/metrics_comparison.json` |
| Commit/push to `feat/frontend-ui` | ⬜ | Git remote credentials/network are unavailable here; run the commands in Section 8 yourself |

### Install and test the local LLM

```bash
# Install Ollama from https://ollama.com/download
ollama pull qwen2.5:3b
curl http://localhost:11434/api/tags
```

Add one provider key to `.env` if cloud fallback is desired:
`GROQ_API_KEY=...` or `GEMINI_API_KEY=...`. Do not commit `.env`.

Then start the backend and dashboard, click **Regenerate summary**, and capture
a screenshot showing `Source · Local SLM: Ollama` and the fallback trace. If
Ollama is stopped, verify the cloud/template fallback instead.

## 5. Day 4 — FastAPI integration, maps, tests and report (Member B)

| Requirement | Status | Implementation / verification |
|---|---|---|
| API URL from Streamlit secrets/env; local default | ✅ | `frontend/api_client.py` |
| `USE_MOCK=False` default | ✅ | `frontend/api_client.py`; set `USE_MOCK=1` only for standalone mode |
| Six API client methods | ✅ | `get_water_bodies`, `get_timeseries`, `get_analysis`, `get_metrics`, `check_health`, `trigger_refresh` |
| 300-second caching and refresh invalidation | ✅ | `st.cache_data(ttl=300)`; refresh clears cache on `updated` |
| Friendly connection/timeout/HTTP errors | ✅ | `ApiError` and dashboard warnings |
| Backend status indicator and refresh button | ✅ | Sidebar in `frontend/app.py` |
| Threshold sliders call backend analysis | ✅ | Query parameters forwarded to `/analysis`; backend uses shared risk engine |
| Folium bounds, satellite/dark layers, heatmap and marker toggles | ✅ | `frontend/components/map_view.py`; layer test passes |
| Hotspot popups show coordinates and spectral details | ✅ | `frontend/components/map_view.py` |
| Metrics evaluation retrieved through API | ✅ | `/api/metrics` → `frontend/components/charts.py` |
| End-to-end tests for API, map, AI fallback, PDF/CSV and refresh | ✅ | `tests/test_api_contract.py`, `tests/test_e2e_dashboard.py`; see verification below |
| Streamlit AppTest UI scenarios | 🟡 | Four UI tests are present but skipped here because Streamlit is not installed and package network access is unavailable |
| FastAPI app at `backend/main.py` | 🟡 | Added six-endpoint contract implementation. It delegates to shared service and clearly reports no ONNX model loaded when weights are absent |
| Real ONNX CPU inference and baseline model loading | ⬜ | Trained `.onnx`/`.pkl` model files were not included in the ZIP |
| Live Planetary Computer refresh | ⬜ | The backend refresh route currently reports `up_to_date` from local data; live STAC refresh requires the Member A ingestion implementation and network access |
| Section 5 implementation details and screenshot captions | ✅ | `docs/Final_Project_Report.docx`, Sections 5.1–5.5; screenshots remain placeholders |
| Root Dockerfile | ✅ | Added `Dockerfile` for the FastAPI service; requires real model/data files before production use |

### Start the integrated development service

Terminal 1 (repository root):

```bash
uvicorn backend.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000/docs` to inspect Swagger. Terminal 2:

```bash
streamlit run frontend/app.py
```

The frontend defaults to `USE_MOCK=0` and calls the backend. With the supplied
archive, the backend serves calibrated mock/reference time series because the
real prediction CSV and hotspot JSON are absent. The UI must show the mock-data
banner. Do not remove it until the true artifacts are installed.

## 5b. Real data restored (2026-11-30 update)

Real artifacts supplied later are now installed and used automatically
(`data_source = real_csv`, `hotspot_source = real_json`):

| Installed file | Location |
|---|---|
| `sentinel_final_predictions.csv`, `sentinel_timeseries.csv`, `sentinel_anomalies.csv` | `data/processed/` |
| `anomaly_benchmark.csv/.npz`, `gloria_cleaned.csv` | `data/processed/` |
| 4 lake `.npz` patch stacks (32x9x64x64) | `data/processed/sentinel_patches/` |
| 4 lake `.geojson` boundaries | `data/processed/lake_boundaries/` |
| `spatial_hotspots.json` (rebuilt by `scripts/build_hotspots.py` from the real patches) | `data/processed/` |

Latest real screening (rule engine, default thresholds): Bellandur LOW 28.4 (3 hotspots),
Hussain Sagar MEDIUM 35.0 (0), Yamuna Okhla MEDIUM 32.4 (1), Sukhna MEDIUM 35.0 (0).
Hotspot counts match the notebook 03b outputs. `scripts/preprocess_gloria.py` is
Somya's GLORIA cleaning script (needs raw GLORIA files to re-run).

Still missing: trained `.pkl`/`.onnx` binaries (backend still reports `model_loaded=false`)
and residual statistics. These come from Somya's Colab runs.

## 6. Data extraction audit — superseded by section 5b where real files now exist

The ZIP contains the five executed notebooks and four Sentinel-2 verification
PNG figures. It does **not** contain the full original input or processed data
files required to reconstruct complete cleaned CSVs:

- GLORIA raw inputs missing: `GLORIA_meta_and_lab.csv`, `GLORIA_qc_flags.csv`,
  `GLORIA_Rrs.csv`.
- Sentinel outputs missing: `sentinel_timeseries.csv`,
  `sentinel_final_predictions.csv`, `spatial_hotspots.json`, and the four
  `sentinel_patches/*.npz` files.
- Model binaries missing: `cnn_lstm_best.pt`, `cnn_lstm_fp32.onnx`,
  `cnn_lstm_int8.onnx`, baseline estimator files and residual-statistics file.

The notebooks retain only small rendered dataframe previews. The helper
`python dev_tools/export_notebook_previews.py` extracts those into
`data/reference/gloria_cleaned_preview.csv` (3 rows) and
`data/reference/sentinel_final_predictions_preview.csv` (8 rows). They are
explicitly labelled previews, not complete clean datasets. Never rename them
to the production filenames or feed them to the dashboard as real data.

The saved evaluation metrics were transcribed from notebook execution outputs
and copied to `models/metrics_comparison.json`. The scientific notes state
that GLORIA training data and Sentinel test data are not equivalent and that
anomaly labels are semi-synthetic; do not claim the CNN-LSTM universally
outperforms the baselines.

## 7. Verification results in this workspace

Command:

```bash
pytest -q
```

Result (earlier run, with pytest installed): **40 passed, 4 skipped**. NOT re-run after the real-data update: this session had no pytest/pydantic/fastapi/streamlit and no network. Only the risk engine, CSV loader and hotspot loader were re-checked directly on the real data. Run `pytest tests/ -v` locally. The four skipped cases are Streamlit AppTest
scenarios; Streamlit could not be installed because package-network access was
unavailable. The API contract, risk engine, LLM guardrails/fallback (using a
local fake Ollama HTTP server), map layer HTML, PDF/CSV generation and refresh
contract tests passed.

This is not equivalent to a live Ollama, real ONNX, real Planetary Computer or
browser-rendered Streamlit acceptance test. Perform those checks on a machine
with the required dependencies and original artifacts.

## 8. Git workflow

After reviewing the changes and adding the missing teammate artifacts:

```bash
git status
git add backend/ Dockerfile shared/ tests/ frontend/ docs/ data/reference/ models/ dev_tools/ requirements.txt .env.example .gitignore
git commit -m "feat(frontend): complete risk, AI summaries, dashboard integration and reporting"
git push origin feat/frontend-ui
```

Coordinate the shared `backend/`, `shared/`, `tests/` and `SPEC.md` ownership
with Somya before merging. Never commit `.env`, raw licensed data, huge raster
files or model binaries without agreement on repository storage policy.

## 9. Final handoff checklist

- [x] Day 1 frontend foundation and mock dashboard code
- [x] Day 2 shared deterministic risk engine, dashboard and PDF/CSV reports
- [x] Day 3 3-tier guarded summarizer, evaluation UI, architecture and report tables
- [x] Day 4 API client, map layers, API contract backend and documentation draft
- [x] Automated tests runnable with dependency-aware skips
- [x] Restore Sentinel processed CSV/NPZ/GeoJSON + rebuild hotspot JSON (raw GLORIA files still absent; cleaned CSV present)
- [ ] Add trained baseline and ONNX model binaries and wire actual inference
- [ ] Run live Ollama and optional cloud-provider tests; save screenshots
- [ ] Install Streamlit and execute the four browser/UI acceptance tests
- [ ] Verify live Planetary Computer refresh and browser-rendered map tiles
- [ ] Insert real deployment screenshots and transfer report into university template
- [ ] Commit, push and open the pull request from the user's GitHub environment
