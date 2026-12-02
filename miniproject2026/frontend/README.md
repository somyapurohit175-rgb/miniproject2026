# Frontend: Streamlit + Folium + Plotly

Run from the **repo root**: `streamlit run frontend/app.py` (needs a backend on `API_BASE_URL`, default http://127.0.0.1:8000) or `USE_MOCK=1 streamlit run frontend/app.py`.

- `app.py` page, sidebar (backend status, lake selector, live threshold sliders, Sentinel-2 refresh), tabs
- `api_client.py` HTTP layer: env/secrets URL, `USE_MOCK`, 300 s cache, friendly errors
- `components/` `kpi_cards.py`, `map_view.py` (Esri + CartoDB layers, bbox, heatmap, markers), `charts.py` (time series, comparison, evaluation)
- `utils/` `mock_data.py`, `local_service.py` (API-shaped local service), `theme.py`
