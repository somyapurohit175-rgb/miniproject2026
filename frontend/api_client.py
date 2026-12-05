"""HTTP client connecting the Streamlit frontend strictly to the FastAPI backend."""

from __future__ import annotations

import os
import threading
import time
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np
import pandas as pd
import streamlit as st

from frontend.risk_logic import SUMMARY_SOURCE_LABELS, ValidatedIncidentReport

DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_COLD_START_TIMEOUT = 60.0
DEFAULT_MAX_TIMEOUT_RETRIES = 2
_LOCAL_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1", "testserver"})

_CLIENT_LOCK = threading.Lock()
_SHARED_CLIENT: httpx.Client | None = None


def _is_unpatched_httpx_request() -> bool:
    return getattr(httpx.request, "__module__", "").startswith("httpx")


def _get_pooled_client() -> httpx.Client:
    global _SHARED_CLIENT
    with _CLIENT_LOCK:
        if _SHARED_CLIENT is None or _SHARED_CLIENT.is_closed:
            _SHARED_CLIENT = httpx.Client(
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                follow_redirects=True,
            )
        return _SHARED_CLIENT


class BackendAPIError(RuntimeError):
    """Raised when the FastAPI backend is unreachable or returns an error status."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = message


def get_api_base_url() -> str:
    raw = os.getenv("AQUAWATCH_API_URL", DEFAULT_API_URL).strip()
    return (raw or DEFAULT_API_URL).rstrip("/")


def is_local_backend_url(base_url: str) -> bool:
    """Return True if `base_url` points to a local or test host."""
    try:
        host = (urlparse(base_url).hostname or "").strip().lower()
    except ValueError:
        return False
    return host in _LOCAL_HOSTNAMES


def _format_connection_error(base_url: str, exc: Exception) -> str:
    """Build actionable error guidance tailored to remote cloud vs local backends."""
    if is_local_backend_url(base_url):
        return (
            f"Unable to reach FastAPI backend at {base_url} ({exc}). "
            "Start the backend with: uvicorn backend.main:app --host 127.0.0.1 --port 8000"
        )
    return (
        f"Unable to reach cloud backend at {base_url} ({exc}). "
        "The cloud server may be waking up from inactivity (which can take 30-60 seconds). "
        "Please wait a moment and click Retry Connection."
    )


def _build_httpx_timeout(timeout: float | httpx.Timeout) -> httpx.Timeout:
    """Allow full read duration for cold starts while keeping connect timeout bounded."""
    if isinstance(timeout, httpx.Timeout):
        return timeout
    read_secs = max(1.0, float(timeout))
    connect_secs = min(15.0, read_secs)
    return httpx.Timeout(connect=connect_secs, read=read_secs, write=15.0, pool=connect_secs)


def _request_json(
    method: str,
    path: str,
    *,
    base_url: str,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout: float | httpx.Timeout = DEFAULT_COLD_START_TIMEOUT,
    max_retries: int = DEFAULT_MAX_TIMEOUT_RETRIES,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}{path}"
    clean_params = (
        {k: v for k, v in params.items() if v is not None}
        if params is not None
        else None
    )
    eff_timeout = _build_httpx_timeout(timeout)
    retries_allowed = max(0, int(max_retries))

    resp: httpx.Response | None = None
    last_timeout_exc: Exception | None = None
    use_pooled = _is_unpatched_httpx_request()
    for attempt in range(retries_allowed + 1):
        try:
            if use_pooled:
                resp = _get_pooled_client().request(
                    method,
                    url,
                    params=clean_params,
                    json=json_body,
                    timeout=eff_timeout,
                )
            else:
                resp = httpx.request(
                    method,
                    url,
                    params=clean_params,
                    json=json_body,
                    timeout=eff_timeout,
                )
            last_timeout_exc = None
            break
        except (httpx.ReadTimeout, httpx.ConnectTimeout) as exc:
            last_timeout_exc = exc
            if attempt < retries_allowed:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise BackendAPIError(_format_connection_error(base_url, exc)) from exc
        except httpx.HTTPError as exc:
            raise BackendAPIError(_format_connection_error(base_url, exc)) from exc

    if resp is None:
        raise BackendAPIError(
            _format_connection_error(base_url, last_timeout_exc or RuntimeError("No response"))
        )

    if resp.status_code >= 400:
        detail = f"HTTP {resp.status_code} from {path}"
        try:
            err_json = resp.json()
            if isinstance(err_json, dict) and err_json.get("detail"):
                detail = f"HTTP {resp.status_code}: {err_json['detail']}"
        except Exception:
            if resp.text:
                detail = f"HTTP {resp.status_code}: {resp.text[:240]}"
        raise BackendAPIError(detail, status_code=resp.status_code)

    try:
        data = resp.json()
    except Exception as exc:
        raise BackendAPIError(f"Invalid JSON returned by backend endpoint {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise BackendAPIError(f"Unexpected non-object JSON payload from {path}.")
    return data


def fetch_health(base_url: str, timeout: float = DEFAULT_COLD_START_TIMEOUT) -> dict[str, Any]:
    return _request_json(
        "GET",
        "/api/health",
        base_url=base_url,
        timeout=timeout,
        max_retries=DEFAULT_MAX_TIMEOUT_RETRIES,
    )


@st.cache_data(ttl=300, max_entries=8, show_spinner=False)
def fetch_water_bodies(
    base_url: str,
    timeout: float = DEFAULT_COLD_START_TIMEOUT,
) -> tuple[dict[str, dict[str, Any]], str]:
    payload = _request_json(
        "GET",
        "/api/water-bodies",
        base_url=base_url,
        timeout=timeout,
        max_retries=DEFAULT_MAX_TIMEOUT_RETRIES,
    )
    registry: dict[str, dict[str, Any]] = {}
    for item in payload.get("water_bodies") or []:
        lid = str(item["lake_id"])
        registry[lid] = {
            **item,
            "site_id": lid,
            "background_source": "SPEC.md §3 (via FastAPI)",
        }
    return registry, str(payload.get("disclaimer") or "")


@st.cache_data(ttl=300, max_entries=64, show_spinner=False)
def fetch_observations(
    base_url: str,
    lake_id: str,
    *,
    model: str = "CNN-LSTM (ONNX FP32)",
    start_date: str | None = None,
    end_date: str | None = None,
    z_thresh: float = 2.0,
    chla_thresh: float = 30.0,
    tss_thresh: float = 50.0,
    include_all_models: bool = True,
) -> dict[str, Any]:
    return _request_json(
        "GET",
        f"/api/water-bodies/{lake_id}/observations",
        base_url=base_url,
        params={
            "model": model,
            "start_date": start_date,
            "end_date": end_date,
            "z_thresh": z_thresh,
            "chla_thresh": chla_thresh,
            "tss_thresh": tss_thresh,
            "include_all_models": include_all_models,
        },
        timeout=DEFAULT_COLD_START_TIMEOUT,
    )


@st.cache_data(ttl=300, max_entries=128, show_spinner=False)
def fetch_hotspots(base_url: str, lake_id: str, date: str | None = None) -> dict[str, Any]:
    return _request_json(
        "GET",
        f"/api/hotspots/{lake_id}",
        base_url=base_url,
        params={"date": date},
    )


@st.cache_data(ttl=300, max_entries=128, show_spinner=False)
def fetch_patch_layer(
    base_url: str,
    lake_id: str,
    date: str | None,
    layer: str,
) -> dict[str, Any]:
    raw = _request_json(
        "GET",
        f"/api/water-bodies/{lake_id}/patch-layer",
        base_url=base_url,
        params={"date": date, "layer": layer},
    )
    grid_rows = [
        [np.nan if v is None else float(v) for v in row]
        for row in (raw.get("grid") or [])
    ]
    return {
        "grid": np.asarray(grid_rows, dtype=np.float32),
        "water_mask": np.asarray(raw.get("water_mask") or [], dtype=bool),
        "bounds": [float(b) for b in (raw.get("bounds") or [])],
        "vmin": float(raw.get("vmin", -0.2)),
        "vmax": float(raw.get("vmax", 0.6)),
        "date": str(raw.get("date") or date or ""),
        "layer": str(raw.get("layer") or layer),
    }


def post_report(
    base_url: str,
    lake_id: str,
    *,
    date: str | None,
    include_llm_summary: bool = True,
    model: str | None = None,
    anomaly_thresh: float | None = None,
    chla_bloom: float | None = None,
    tss_high: float | None = None,
    regenerate: bool = False,
    latest_row: dict[str, Any] | None = None,
    site_type: str = "lake",
) -> dict[str, Any]:
    raw = _request_json(
        "POST",
        f"/api/report/{lake_id}",
        base_url=base_url,
        json_body={
            "date": date,
            "include_llm_summary": include_llm_summary,
            "model": model,
            "anomaly_thresh": anomaly_thresh,
            "chla_bloom": chla_bloom,
            "tss_high": tss_high,
            "regenerate": regenerate,
        },
        timeout=20.0,
        max_retries=1,
    )
    ra = raw["risk_assessment"]
    inc = raw["incident_summary"]
    proxies = ra.get("proxy_estimates") or {}
    generated_by = str(inc.get("generated_by") or "deterministic_fallback")
    source_label = SUMMARY_SOURCE_LABELS.get(generated_by, "Deterministic Template")
    supporting_obs_list = list(ra.get("supporting_evidence") or [])
    narrative = str(inc.get("supporting_observations") or "")
    if narrative and narrative not in supporting_obs_list:
        supporting_obs_list = [narrative, *supporting_obs_list]

    normalized = {
        "water_body": str(raw["lake_name"]),
        "lake_id": str(raw["lake_id"]),
        "site_type": site_type,
        "observation_date": str(raw["observation_date"]),
        "event_type": str(inc["event_type"]),
        "risk_level": str(ra["risk_level"]),
        "risk_score": float(ra["risk_score"]),
        "risk_rule_triggered": str(ra.get("risk_rule_triggered") or ""),
        "triggered_rules": list(ra.get("triggered_rules") or []),
        "risk_explanation": (latest_row or {}).get("risk_explanation"),
        "affected_location": str(inc["affected_location"]),
        "supporting_observations": supporting_obs_list,
        "narrative_summary": narrative or "No supporting observations recorded.",
        "recommended_action": str(inc["recommended_action"]),
        "proxy_estimates": {
            "chla_est_ug_l": proxies.get("pred_chla_proxy"),
            "tss_est_mg_l": proxies.get("pred_tss_proxy"),
            "NDWI_med": proxies.get("NDWI_med"),
            "NDCI_med": proxies.get("NDCI_med"),
            "NDTI_med": proxies.get("NDTI_med"),
        },
        "supporting_hotspots": list(ra.get("supporting_hotspots") or []),
        "summary_source": source_label,
        "generated_by": generated_by,
        "is_lab_confirmed": bool(inc.get("is_lab_confirmed", False)),
        "disclaimer": str(raw.get("disclaimer") or ""),
        "api_summary_source": raw.get("summary_source"),
    }
    validated = ValidatedIncidentReport.model_validate(normalized)
    return validated.model_dump()


@st.cache_data(ttl=300, max_entries=8, show_spinner=False)
def fetch_evaluation(base_url: str) -> dict[str, Any]:
    return _request_json("GET", "/api/evaluation", base_url=base_url)


@st.cache_data(ttl=300, max_entries=4, show_spinner=False)
def fetch_gloria(base_url: str) -> dict[str, Any]:
    raw = _request_json("GET", "/api/gloria", base_url=base_url, timeout=30.0)
    scatter_df = pd.DataFrame(raw.get("scatter_rows") or [])
    sample_df = pd.DataFrame(raw.get("sample_rows") or [])
    return {
        **raw,
        "scatter_df": scatter_df,
        "sample_df": sample_df,
    }


def post_refresh_availability(base_url: str, lake_id: str) -> dict[str, Any]:
    return _request_json(
        "POST",
        f"/api/water-bodies/{lake_id}/refresh",
        base_url=base_url,
        timeout=15.0,
        max_retries=0,
    )


def post_fetch_latest_scene(base_url: str, lake_id: str) -> dict[str, Any]:
    res = _request_json(
        "POST",
        f"/api/water-bodies/{lake_id}/fetch-latest",
        base_url=base_url,
        timeout=45.0,
        max_retries=0,
    )
    if res.get("patch_frame") is not None:
        res["patch_frame"] = np.asarray(res["patch_frame"], dtype=np.float32)
    return res
