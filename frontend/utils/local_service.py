"""API-shaped service built on local files / mock data + the shared engines.

Used (a) by frontend/api_client.py when USE_MOCK=1 (standalone Day-1 mode) and
(b) by dev_tools/mock_backend (a stand-in FastAPI server until Somya's backend lands).
Responses follow docs/API_CONTRACT_ADDENDUM.md (extends SPEC.md section 4).
"""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pandas as pd

from shared.llm_summary import SOURCE_LABELS, generate_incident_summary_with_trace
from shared.risk_engine import apply_overrides, compute_risk, load_thresholds, spectral_variation
from frontend.utils import mock_data as md

_summary_cache: dict = {}


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _row_dict(r: pd.Series) -> dict:
    return {"date": r["date"], "cloud_cover": _f(r["cloud_cover"]), "water_pixel_count": int(r["water_pixel_count"]),
            "ndwi_mean": _f(r["ndwi_mean"]), "ndci_mean": _f(r["ndci_mean"]), "ndti_mean": _f(r["ndti_mean"]),
            "pred_chla": _f(r["pred_chla"]), "pred_tss": _f(r["pred_tss"]), "anomaly_score": _f(r["anomaly_score"]),
            "is_anomaly": bool(r["is_anomaly"])}


def _lake_df(lake_id: str) -> pd.DataFrame:
    if lake_id not in md.WATER_BODIES:
        raise KeyError(lake_id)
    df, _ = md.load_timeseries_df()
    return df[df["water_body_id"] == lake_id].sort_values("date").reset_index(drop=True)


def _risk_for_row(lake_df: pd.DataFrame, idx: int, cfg: dict):
    r = lake_df.iloc[idx]
    hist = lake_df.iloc[:idx]
    sv = spectral_variation(_f(r["ndci_mean"]), _f(r["ndti_mean"]), hist["ndci_mean"].tolist(), hist["ndti_mean"].tolist())
    return compute_risk(pred_chla=_f(r["pred_chla"]), pred_tss=_f(r["pred_tss"]), anomaly_score=_f(r["anomaly_score"]),
                        spectral_var=sv, thresholds=cfg), sv


def _latest_idx(lake_df: pd.DataFrame) -> int:
    ok = lake_df.index[lake_df["pred_chla"].notna()]
    return int(ok[-1]) if len(ok) else len(lake_df) - 1


def health() -> dict:
    files = md.real_files_present()
    return {"status": "ok", "mode": "local_service", "model_loaded": False, "onnx_model": None,
            "data_source": md.load_timeseries_df()[1], "real_files_present": files,
            "message": "Reference dev service (no ONNX model loaded). Replace with the FastAPI backend from Member A."}


def water_bodies() -> dict:
    cfg = load_thresholds()
    out = []
    for lid, wb in md.WATER_BODIES.items():
        ldf = _lake_df(lid)
        i = _latest_idx(ldf)
        risk, _ = _risk_for_row(ldf, i, cfg)
        out.append({k: wb[k] for k in ("id", "name", "city", "center_lat", "center_lon", "bbox")} | {
            "latest_observation_date": ldf.iloc[i]["date"], "latest_risk_level": risk.level,
            "latest_risk_score": risk.score, "active_anomalies": int(ldf.iloc[i]["is_anomaly"])})
    return {"water_bodies": out, "disclaimer": md.DISCLAIMER}


def timeseries(lake_id: str) -> dict:
    ldf = _lake_df(lake_id)
    return {"water_body_id": lake_id, "data_source": md.load_timeseries_df()[1],
            "observations": [_row_dict(r) for _, r in ldf.iterrows()], "disclaimer": md.DISCLAIMER}


def analysis(lake_id: str, *, tss_high: Optional[float] = None, chla_bloom: Optional[float] = None,
             anomaly_z: Optional[float] = None, date: Optional[str] = None, regenerate: bool = False) -> dict:
    ldf = _lake_df(lake_id)
    i = _latest_idx(ldf) if not date else int(ldf.index[ldf["date"] == date][0])
    cfg = apply_overrides(load_thresholds(), tss_high=tss_high, chla_bloom=chla_bloom, anomaly_z=anomaly_z)
    risk, sv = _risk_for_row(ldf, i, cfg)
    row = ldf.iloc[i]
    wb = md.WATER_BODIES[lake_id]
    hs, hs_src = md.hotspots_for(lake_id, row["date"])
    hotspots = [{"rank": k + 1, "label": f"Hotspot {k + 1}", "lat": h["lat"], "lon": h["lon"], "severity": h.get("severity_score"),
                 "ndti": h.get("peak_ndti"), "ndci": h.get("peak_ndci"), "signal": h.get("dominant_signal"),
                 "pixel_count": h.get("pixel_count")} for k, h in enumerate(hs)]
    rules = [r.__dict__ for r in risk.triggered_rules]
    verified = {"water_body_id": lake_id, "name": wb["name"], "city": wb["city"], "date": row["date"], "risk_level": risk.level,
                "risk_score": risk.score, "pred_chla": _f(row["pred_chla"]), "pred_tss": _f(row["pred_tss"]),
                "anomaly_score": _f(row["anomaly_score"]), "ndti": _f(row["ndti_mean"]), "ndci": _f(row["ndci_mean"]),
                "ndwi": _f(row["ndwi_mean"]), "water_pixel_count": int(row["water_pixel_count"]),
                "triggered_rules": rules, "hotspots": hotspots}
    key = (lake_id, row["date"], risk.level, risk.score)
    if regenerate or key not in _summary_cache:
        summary, trace = generate_incident_summary_with_trace(verified)
        _summary_cache[key] = (summary.model_dump(), trace)
    summary_d, trace = _summary_cache[key]
    return {"water_body_id": lake_id, "name": wb["name"], "city": wb["city"], "center_lat": wb["center_lat"],
            "center_lon": wb["center_lon"], "bbox": wb["bbox"], "observation_date": row["date"],
            "observation": _row_dict(row) | {"spectral_variation": round(sv, 3)},
            "risk": risk.to_dict(), "hotspots": hotspots, "incident_summary": summary_d,
            "summary_source_label": SOURCE_LABELS[summary_d["generated_by"]], "summary_trace": trace,
            "data_source": md.load_timeseries_df()[1], "hotspot_source": hs_src, "disclaimer": md.DISCLAIMER}


def _normalize_real_metrics(raw: dict) -> Optional[dict]:
    """Best-effort mapping of Somya's metrics_comparison.json to the normalized shape; None if unrecognised."""
    try:
        if "regression" in raw and "anomaly" in raw:
            return raw
        out = md.load_reference_metrics()
        out["source"] = "models/metrics_comparison.json (partially parsed)"
        dep = raw.get("deployment_inference_formats", {})
        out["raw_available_keys"] = list(raw.keys())
        out["limitations"] = raw.get("limitations", out.get("limitations"))
        out["scientific_note"] = raw.get("scientific_note", out["scientific_note"])
        out["_raw_deployment"] = dep
        return out
    except Exception:
        return None


def metrics() -> dict:
    p = md.MODELS_DIR / "metrics_comparison.json"
    if p.is_file():
        import json
        norm = _normalize_real_metrics(json.loads(p.read_text(encoding="utf-8")))
        if norm:
            return norm
    return md.load_reference_metrics()


def refresh(lake_id: str) -> dict:
    ldf = _lake_df(lake_id)
    return {"water_body_id": lake_id, "status": "up_to_date", "latest_scene_date": ldf.iloc[-1]["date"],
            "message": "Reference dev service cannot query Planetary Computer; the real backend does. No new scene recorded."}
