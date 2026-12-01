"""Communication layer between Streamlit and the FastAPI backend (Day 4, Task B1).

- API_BASE_URL from Streamlit secrets or env (default http://127.0.0.1:8000)
- USE_MOCK defaults to False; set env USE_MOCK=1 for standalone Day-1 mode (local mock data, no server)
- st.cache_data (300 s) on read endpoints; cleared after a successful refresh
- Connection failures / timeouts become ApiError with a friendly message (never a traceback in the UI)
"""
from __future__ import annotations

import os
from typing import Any, Optional

import requests
import streamlit as st

CACHE_TTL_S = 300
TIMEOUT_S = 20
USE_MOCK = os.getenv("USE_MOCK", "0").lower() in ("1", "true", "yes")


def _base_url() -> str:
    try:
        v = st.secrets.get("API_BASE_URL")  # type: ignore[attr-defined]
        if v:
            return str(v).rstrip("/")
    except Exception:
        pass
    return os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


class ApiError(Exception):
    """Friendly, displayable error."""


def _http(method: str, path: str, **kw) -> Any:
    url = f"{_base_url()}{path}"
    try:
        r = requests.request(method, url, timeout=kw.pop("timeout", TIMEOUT_S), **kw)
    except requests.exceptions.ConnectionError:
        raise ApiError(f"Cannot reach the backend at {_base_url()}. Is it running?")
    except requests.exceptions.Timeout:
        raise ApiError("The backend took too long to respond (timeout).")
    except requests.exceptions.RequestException as e:
        raise ApiError(f"Request failed: {type(e).__name__}")
    if r.status_code == 404:
        raise ApiError("Not found: unknown water body or date.")
    if r.status_code >= 400:
        raise ApiError(f"Backend returned HTTP {r.status_code}.")
    try:
        return r.json()
    except ValueError:
        raise ApiError("Backend returned invalid JSON.")


def _local():
    from frontend.utils import local_service  # lazy: only needed in mock mode
    return local_service


@st.cache_data(ttl=CACHE_TTL_S, show_spinner=False)
def get_water_bodies() -> dict:
    return _local().water_bodies() if USE_MOCK else _http("GET", "/api/water-bodies")


@st.cache_data(ttl=CACHE_TTL_S, show_spinner=False)
def get_timeseries(wb_id: str) -> dict:
    return _local().timeseries(wb_id) if USE_MOCK else _http("GET", f"/api/waterbodies/{wb_id}/timeseries")


@st.cache_data(ttl=CACHE_TTL_S, show_spinner=False)
def _get_analysis_cached(wb_id: str, tss_high, chla_bloom, anomaly_z, nonce: int) -> dict:
    return _fetch_analysis(wb_id, tss_high, chla_bloom, anomaly_z, False)


def _fetch_analysis(wb_id, tss_high, chla_bloom, anomaly_z, regenerate) -> dict:
    if USE_MOCK:
        return _local().analysis(wb_id, tss_high=tss_high, chla_bloom=chla_bloom, anomaly_z=anomaly_z, regenerate=regenerate)
    params = {k: v for k, v in dict(tss_high=tss_high, chla_bloom=chla_bloom, anomaly_z=anomaly_z).items() if v is not None}
    if regenerate:
        params["regenerate"] = "true"
    return _http("GET", f"/api/waterbodies/{wb_id}/analysis", params=params, timeout=90)


def get_analysis(wb_id: str, tss_high: Optional[float] = None, chla_bloom: Optional[float] = None,
                 anomaly_z: Optional[float] = None, regenerate: bool = False) -> dict:
    """Risk assessment + hotspots + AI summary. Thresholds are sent to the backend risk engine (never computed in the UI)."""
    if regenerate:  # bypass cache so the fallback chain is visible during demos
        return _fetch_analysis(wb_id, tss_high, chla_bloom, anomaly_z, True)
    return _get_analysis_cached(wb_id, tss_high, chla_bloom, anomaly_z, st.session_state.get("_analysis_nonce", 0))


@st.cache_data(ttl=CACHE_TTL_S, show_spinner=False)
def get_metrics() -> dict:
    return _local().metrics() if USE_MOCK else _http("GET", "/api/metrics")


def check_health() -> dict:
    """Never raises. Returns {'state': 'green'|'amber'|'red', 'detail': str, ...}."""
    try:
        h = _local().health() if USE_MOCK else _http("GET", "/api/health", timeout=4)
    except ApiError as e:
        return {"state": "red", "detail": str(e)}
    except Exception as e:  # noqa: BLE001
        return {"state": "red", "detail": f"Health check failed: {type(e).__name__}"}
    status = str(h.get("status", "")).lower()
    if USE_MOCK:
        return {"state": "amber", "detail": "Mock mode (local data, no backend)", **h}
    if status == "ok" and h.get("model_loaded"):
        return {"state": "green", "detail": "API connected, ONNX model loaded", **h}
    if status in ("ok", "initializing", "starting"):
        return {"state": "amber", "detail": h.get("message") or "API up, model not loaded / initializing", **h}
    return {"state": "red", "detail": h.get("message") or "Backend reports a problem", **h}


def trigger_refresh(wb_id: str) -> dict:
    res = _local().refresh(wb_id) if USE_MOCK else _http("POST", f"/api/waterbodies/{wb_id}/refresh", timeout=120)
    if res.get("status") == "updated":
        st.cache_data.clear()
        st.session_state["_analysis_nonce"] = st.session_state.get("_analysis_nonce", 0) + 1
    return res
