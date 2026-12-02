"""FastAPI application for the integrated water-quality screening project.

This implementation exposes the agreed six-endpoint API and delegates the
shared risk/summarisation logic to ``frontend.utils.local_service``. When the
real Sentinel prediction CSV and hotspot JSON are installed, that service
loads them automatically. In their absence it serves clearly labelled
reference/mock data. It deliberately reports ``model_loaded=False`` because
no ONNX weights were included in the supplied archive; it never claims to run
an unavailable model.

Run from the repository root:
    uvicorn backend.main:app --reload --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query

from frontend.utils import local_service as service


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load/validate local data and threshold configuration at startup. Model
    # loading is intentionally not faked: health() reports availability.
    service.health()
    yield


app = FastAPI(
    title="AI-Powered Satellite Water Quality Monitoring API",
    version="1.0.0",
    description=(
        "Satellite-derived screening API. Risk is deterministic; AI summaries "
        "cannot override risk. Values are not laboratory-confirmed."
    ),
    lifespan=lifespan,
)


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Unknown water body id or date") from exc
    except (IndexError, ValueError) as exc:
        # ValueError from a malformed date or invalid override is a client error.
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/health")
def health():
    return service.health()


@app.get("/api/water-bodies")
def water_bodies():
    return service.water_bodies()


@app.get("/api/waterbodies/{wb_id}/timeseries")
def timeseries(wb_id: str):
    return _call(service.timeseries, wb_id)


@app.get("/api/waterbodies/{wb_id}/analysis")
def analysis(
    wb_id: str,
    tss_high: Optional[float] = Query(None, gt=0),
    chla_bloom: Optional[float] = Query(None, gt=0),
    anomaly_z: Optional[float] = Query(None, gt=0),
    date: Optional[str] = None,
    regenerate: bool = False,
):
    return _call(
        service.analysis,
        wb_id,
        tss_high=tss_high,
        chla_bloom=chla_bloom,
        anomaly_z=anomaly_z,
        date=date,
        regenerate=regenerate,
    )


@app.post("/api/waterbodies/{wb_id}/refresh")
def refresh(wb_id: str):
    return _call(service.refresh, wb_id)


@app.get("/api/metrics")
def metrics():
    return service.metrics()
