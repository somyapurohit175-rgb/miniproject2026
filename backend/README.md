# Backend: FastAPI + ONNX Runtime Inference + Deterministic Risk Engine

CPU-only FastAPI REST service connecting persisted GLORIA/Sentinel-2 datasets, ONNX FP32/INT8 CNN-LSTM inference, GLORIA Random Forest proxy models, spatial hotspot clusters, deterministic risk classification, and guardrailed incident summarization.

## Structure
- `main.py`: FastAPI application entrypoint, CORS configuration, startup lifespan loader, and `GET /api/health`.
- `schemas.py`: Strict Pydantic v2 request/response schemas matching `SPEC.md` Section 8.
- `risk_engine.py`: Deterministic conservative Risk Engine (`classify_lake_risk`, `RiskThresholds`).
- `cnn_lstm_norm_stats.json`: Train-split input/target normalization statistics for ONNX inference.
- `routers/water_bodies.py`: REST endpoints:
  - `GET /api/health`
  - `GET /api/water-bodies`
  - `GET /api/timeseries/{lake_id}`
  - `GET /api/water-bodies/{water_body_id}/timeseries`
  - `GET /api/water-bodies/{water_body_id}/observations`
  - `GET /api/water-bodies/{water_body_id}/patch-layer`
  - `GET /api/hotspots/{lake_id}`
  - `POST /api/report/{lake_id}`
  - `GET /api/water-bodies/{water_body_id}/analysis`
  - `GET /api/metrics`
  - `GET /api/evaluation`
  - `GET /api/gloria`
  - `POST /api/water-bodies/{water_body_id}/refresh`
  - `POST /api/water-bodies/{water_body_id}/fetch-latest`
- `services/data_loader.py`: Startup loader and in-memory cache for CSVs, GeoJSON boundaries, NPZ patches, GLORIA matchups, and evaluation JSONs.
- `services/inference.py`: CPU-only `ModelInferenceService` loading `baseline_chla.pkl`, `baseline_tss.pkl`, `cnn_lstm_fp32.onnx`, and `cnn_lstm_int8.onnx` once at startup.
- `services/sentinel_fetch.py`: On-demand Microsoft Planetary Computer Sentinel-2 L2A band processor.
- `test_risk_engine.py`: Risk Engine unit tests and 128-row real dataset check.

## Running Locally (from repository root)
```bash
# Activate environment (Windows PowerShell: .venv\Scripts\Activate.ps1)
pip install -r backend/requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
API Documentation: http://127.0.0.1:8000/docs
Health Check: http://127.0.0.1:8000/api/health

## Deploying Backend on Render (Python Web Service)
- **Branch:** `integration`
- **Root Directory:** *(leave blank / repository root)*
- **Environment:** Python `3.11` (`PYTHON_VERSION=3.11.0`)
- **Build Command:** `pip install -r backend/requirements.txt`
- **Start Command:** `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- **Health Check Path:** `/api/health`
- **Optional Environment Variables:** See root `.env.example` (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OLLAMA_URL`; if omitted, deterministic fallback summaries are used).
- **Alternative (Docker):** Render can also build directly from the root `Dockerfile` (`CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]`).
