# Upgrade notes — Hydro-Observatory dashboard

## Fixed
- Removed post-instantiation writes to Streamlit widget keys. Threshold reset now runs through `on_click=_reset_thresholds`, which executes before the next widget render.
- Initialized threshold state before creating sliders; this prevents `StreamlitWidgetAlreadyInstantiatedError` for `tss_high`, `chla_bloom`, and `anomaly_z`.

## UI/UX
- Replaced the generic dark dashboard styling with the supplied daylight-first palette: Limestone Paper `#F6F5F0`, Chalk White `#FCFBF8`, River Mist `#ECEEEB`, Basalt Slate `#1C2A30`, Estuarine Teal `#145369`, Glacial River Blue `#2B7A9B`, semantic risk colors, algae olive and silt umber.
- Applied editorial serif headings, instrument-style sans-serif UI, tabular metric typography, restrained KPI entrance transitions and reduced-motion accessibility.
- Reorganized navigation into four workspaces: Map & Hotspots; Trends & Comparison; Incident Report; Model Evaluation & QA.
- Updated Plotly to a light scientific canvas and added CartoDB Positron as a daylight basemap choice while preserving satellite imagery and an optional dark basemap.

## Reports
- PDF explains NDWI, NDCI, NDTI, estimated chlorophyll-a, estimated TSS, anomaly score and deterministic risk scoring.
- Includes feature purpose, plain-language value interpretation, risk component thresholds/weights/sub-scores, scene quality, hotspots, AI summary provenance, limitations and field/laboratory next steps.
- CSV preserves every observation and includes provenance and interpretation columns.

## Validation performed
- Python compile check: passed.
- Automated test suite: 42 passed, 4 skipped.
- PDF generation smoke test: passed; produced a valid 3-page A4 PDF from the local reference dataset.
- CSV generation smoke test: passed; all 32 observations were exported in the smoke test.
- Full Streamlit browser/AppTest execution could not be run in the packaging environment because Streamlit itself is not installed in that environment. It is declared in `requirements.txt` and is installed by the included Windows launcher.

## Scientific note
The project contains satellite-derived model proxies and reference data. It does not contain all upstream raw datasets or trained model binaries; see the existing `data/`, `models/` and project documentation. Do not interpret the estimates as laboratory-confirmed values or as proof of illegal dumping.
