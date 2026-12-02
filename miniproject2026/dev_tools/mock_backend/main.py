"""Stand-in FastAPI server implementing the 6-endpoint contract (SPEC.md section 4 + docs/API_CONTRACT_ADDENDUM.md).

Purpose: lets the Streamlit frontend be developed and integration-tested before Member A's real backend
(ONNX Runtime inference) is merged. Run from the repo root:
    uvicorn dev_tools.mock_backend.main:app --reload --port 8000
It reads real artifacts from data/processed + models if present, otherwise uses calibrated mock data.
"""
from typing import Optional

from fastapi import FastAPI, HTTPException, Query

from frontend.utils import local_service as svc

app = FastAPI(title="Water Quality Monitoring - DEV stand-in backend", version="0.1-dev")


def _guard(fn, *a, **k):
    try:
        return fn(*a, **k)
    except (KeyError, IndexError):
        raise HTTPException(status_code=404, detail="Unknown water body id or date")


@app.get("/api/health")
def health():
    return svc.health()


@app.get("/api/water-bodies")
def water_bodies():
    return svc.water_bodies()


@app.get("/api/waterbodies/{wb_id}/timeseries")
def timeseries(wb_id: str):
    return _guard(svc.timeseries, wb_id)


@app.get("/api/waterbodies/{wb_id}/analysis")
def analysis(wb_id: str, tss_high: Optional[float] = Query(None, gt=0), chla_bloom: Optional[float] = Query(None, gt=0),
             anomaly_z: Optional[float] = Query(None, gt=0), date: Optional[str] = None, regenerate: bool = False):
    try:
        return _guard(svc.analysis, wb_id, tss_high=tss_high, chla_bloom=chla_bloom, anomaly_z=anomaly_z, date=date, regenerate=regenerate)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/api/waterbodies/{wb_id}/refresh")
def refresh(wb_id: str):
    return _guard(svc.refresh, wb_id)


@app.get("/api/metrics")
def metrics():
    return svc.metrics()
