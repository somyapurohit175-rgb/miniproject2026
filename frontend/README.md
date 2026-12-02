# Frontend: Streamlit Dashboard + Folium Maps

Interactive geospatial screening dashboard connected over HTTP (`frontend/api_client.py`) to the FastAPI backend.

## Structure
- `app.py`: Streamlit dashboard entrypoint (water-body search/selection, batched sidebar analysis controls, 12 KPI cards, Folium map + spectral raster overlays, Plotly trend charts, incident report & PDF/CSV exports, model evaluation & GLORIA provenance).
- `api_client.py`: Strict `httpx` client calling FastAPI backend endpoints (`/api/health`, `/api/water-bodies`, `/api/water-bodies/{id}/observations`, `/api/hotspots/{id}`, `/api/water-bodies/{id}/patch-layer`, `/api/report/{id}`, `/api/evaluation`, `/api/gloria`, `/api/water-bodies/{id}/fetch-latest`). Never falls back to mock data when the backend fails.
- `charts.py`: Plotly time-series, regression comparison, anomaly benchmark, CPU latency, and GLORIA scatter charts.
- `data_loader.py`: Water-body search/fuzzy-matching and spectral patch extraction helpers.
- `exports.py`: Filtered UTF-8 CSV and A4 PDF inspection report exporters.
- `map_view.py`: Folium map builder with verified GeoJSON boundaries, 64x64 spectral overlays, and hotspot markers.
- `risk_logic.py`: Validated incident report schema and deterministic threshold helpers.
- `styles.py`: AquaWatch theme CSS, header bar, scientific disclaimer, and 12 KPI cards.

## Running Locally (from repository root)
Ensure the FastAPI backend is running first (`uvicorn backend.main:app --host 127.0.0.1 --port 8000`), then start Streamlit:

```bash
# Optional if backend runs on a custom host/port:
# PowerShell: $env:AQUAWATCH_API_URL = "http://127.0.0.1:8000"
streamlit run frontend/app.py --server.port 8501
```
Open in browser: http://localhost:8501
