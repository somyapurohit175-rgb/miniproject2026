"""HTTP client connecting the Streamlit frontend strictly to the FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import httpx
import numpy as np
import pandas as pd
import streamlit as st

from frontend.risk_logic import SUMMARY_SOURCE_LABELS, ValidatedIncidentReport

DEFAULT_API_URL = "http://127.0.0.1:8000"


class BackendAPIError(RuntimeError):
    """Raised when the FastAPI backend is unreachable or returns an error status."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = message


def get_api_base_url() -> str:
    raw = os.getenv("AQUAWATCH_API_URL", DEFAULT_API_URL).strip()
    return (raw or DEFAULT_API_URL).rstrip("/")


def _request_json(
    method: str,
    path: str,
    *,
    base_url: str,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}{path}"
    clean_params = (
        {k: v for k, v in params.items() if v is not None}
        if params is not None
        else None
    )
    try:
        resp = httpx.request(
            method,
            url,
            params=clean_params,
            json=json_body,
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        raise BackendAPIError(
            f"Unable to reach FastAPI backend at {base_url} ({exc}). "
            "Start the backend with: uvicorn backend.main:app --host 127.0.0.1 --port 8000"
        ) from exc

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


def fetch_health(base_url: str, timeout: float = 5.0) -> dict[str, Any]:
    return _request_json("GET", "/api/health", base_url=base_url, timeout=timeout)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_water_bodies(base_url: str) -> tuple[dict[str, dict[str, Any]], str]:
    payload = _request_json("GET", "/api/water-bodies", base_url=base_url)
    registry: dict[str, dict[str, Any]] = {}
    for item in payload.get("water_bodies") or []:
        lid = str(item["lake_id"])
        registry[lid] = {
            **item,
            "site_id": lid,
            "background_source": "SPEC.md §3 (via FastAPI)",
        }
    return registry, str(payload.get("disclaimer") or "")


@st.cache_data(ttl=300, show_spinner=False)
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
        },
        timeout=30.0,
    )


@st.cache_data(ttl=300, show_spinner=False)
def fetch_hotspots(base_url: str, lake_id: str, date: str | None = None) -> dict[str, Any]:
    return _request_json(
        "GET",
        f"/api/hotspots/{lake_id}",
        base_url=base_url,
        params={"date": date},
    )


@st.cache_data(ttl=300, show_spinner=False)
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
        },
        timeout=25.0,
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


@st.cache_data(ttl=300, show_spinner=False)
def fetch_evaluation(base_url: str) -> dict[str, Any]:
    return _request_json("GET", "/api/evaluation", base_url=base_url)


@st.cache_data(ttl=300, show_spinner=False)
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
        timeout=20.0,
    )


def post_fetch_latest_scene(base_url: str, lake_id: str) -> dict[str, Any]:
    res = _request_json(
        "POST",
        f"/api/water-bodies/{lake_id}/fetch-latest",
        base_url=base_url,
        timeout=60.0,
    )
    if res.get("patch_frame") is not None:
        res["patch_frame"] = np.asarray(res["patch_frame"], dtype=np.float32)
    return res
