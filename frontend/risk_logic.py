"""Deterministic Risk Engine wrapper (`shared.risk_engine`) and guardrailed incident reporting (`shared.llm_summary`)."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from shared.llm_summary import IncidentSummary, generate_incident_summary
from shared.risk_engine import evaluate_observation_risk
from frontend.styles import MANDATORY_DISCLAIMER


SUMMARY_SOURCE_LABELS: dict[str, str] = {
    "ollama": "Local Ollama",
    "groq": "Cloud API fallback",
    "gemini": "Cloud API fallback",
    "deterministic_fallback": "Deterministic Template",
}


class ValidatedIncidentReport(BaseModel):
    """Schema-validated incident report payload for UI rendering & PDF/JSON export."""

    model_config = ConfigDict(extra="allow")

    water_body: str = Field(min_length=1)
    lake_id: str = Field(min_length=1)
    site_type: str = "lake"
    observation_date: str = Field(min_length=1)
    event_type: str = Field(min_length=1)
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    risk_score: float = Field(ge=0.0, le=100.0)
    risk_rule_triggered: str = ""
    triggered_rules: list[str] = Field(default_factory=list)
    risk_explanation: str | None = None
    affected_location: str = Field(min_length=1)
    supporting_observations: list[str] = Field(default_factory=list)
    narrative_summary: str = Field(min_length=1)
    recommended_action: str = Field(min_length=1)
    proxy_estimates: dict[str, Any] = Field(default_factory=dict)
    supporting_hotspots: list[dict[str, Any]] = Field(default_factory=list)
    summary_source: Literal["Local Ollama", "Cloud API fallback", "Deterministic Template"]
    generated_by: Literal["ollama", "groq", "gemini", "deterministic_fallback"]
    is_lab_confirmed: Literal[False] = False
    disclaimer: str = MANDATORY_DISCLAIMER


def _is_finite(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _finite_or_none(val: Any) -> float | None:
    return float(val) if _is_finite(val) else None


def apply_model_and_thresholds(
    records: list[dict[str, Any]],
    *,
    hotspots_by_date: dict[str, list[dict[str, Any]]] | None,
    model_choice: str,
    z_threshold: float = 2.0,
    chla_threshold: float = 30.0,
    tss_threshold: float = 50.0,
    risk_medium_min: float | None = None,
    risk_high_min: float = 4.5,
    onnx_overrides: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Compute per-observation active metrics, anomaly flags, and deterministic risk."""
    low_choice = (model_choice or "").lower()
    use_baseline = low_choice.startswith("baseline")
    use_int8 = "int8" in low_choice
    overrides = onnx_overrides or {}
    enriched: list[dict[str, Any]] = []

    for idx, r in enumerate(records):
        dt = r["date"]
        if use_baseline:
            chla = _finite_or_none(r.get("baseline_chla"))
            tss = _finite_or_none(r.get("baseline_tss"))
            z_score = _finite_or_none(r.get("baseline_anomaly_score"))
            anomaly_method = "Baseline trailing robust MAD Z-score (6 indicators)"
            proxy_source = "Day 2 GLORIA Random Forest proxy"
        elif use_int8:
            ov = overrides.get(dt, {})
            chla = _finite_or_none(ov.get("chla") if ov else r.get("cnn_int8_chla"))
            tss = _finite_or_none(ov.get("tss") if ov else r.get("cnn_int8_tss"))
            z_score = _finite_or_none(ov.get("anomaly_score") if ov else r.get("cnn_int8_anomaly_score"))
            anomaly_method = "CNN-LSTM (ONNX INT8) validation-calibrated residual Z-score"
            proxy_source = "Day 3 CNN-LSTM (ONNX INT8) forecast of RF proxy"
        else:
            ov = overrides.get(dt, {})
            chla = _finite_or_none(ov.get("chla") if ov else r.get("cnn_chla"))
            tss = _finite_or_none(ov.get("tss") if ov else r.get("cnn_tss"))
            z_score = _finite_or_none(ov.get("anomaly_score") if ov else r.get("cnn_anomaly_score"))
            anomaly_method = "CNN-LSTM validation-calibrated residual Z-score (max across 5 outputs)"
            proxy_source = "Day 3 CNN-LSTM (ONNX FP32) forecast of RF proxy"

        is_anom = bool(_is_finite(z_score) and float(z_score) > float(z_threshold))
        hs_for_date = hotspots_by_date.get(dt) if hotspots_by_date is not None else None
        risk = evaluate_observation_risk(
            anomaly_score=z_score,
            hotspots=hs_for_date,
            chla_val=chla,
            tss_val=tss,
            z_threshold=z_threshold,
            risk_medium_min=risk_medium_min,
            risk_high_min=risk_high_min,
            chla_threshold=chla_threshold,
            tss_threshold=tss_threshold,
            anomaly_drivers=r.get("anomaly_drivers") if use_baseline else None,
            historical_obs=records[: idx + 1],
        )

        enriched.append(
            {
                **r,
                "chla_est_ug_l": chla,
                "tss_est_mg_l": tss,
                "anomaly_score": z_score,
                "is_anomaly": is_anom,
                "anomaly_method": anomaly_method,
                "proxy_source": proxy_source,
                "risk_score": risk["risk_score"],
                "risk_level": risk["risk_level"],
                "risk_rule_triggered": risk["risk_rule_triggered"],
                "triggered_rules": risk["triggered_rules"],
                "supporting_evidence": risk["supporting_evidence"],
                "risk_explanation": risk["risk_explanation"],
                "hotspot_count": risk["hotspot_count"],
            }
        )
    return enriched


def build_incident_report(
    *,
    water_body: dict[str, Any],
    latest_row: dict[str, Any] | None,
    hotspots: list[dict[str, Any]] | None,
    allow_llm: bool = True,
) -> dict[str, Any] | None:
    """Build deterministic Risk Engine assessment and validated LLM/fallback incident summary."""
    if not latest_row:
        return None

    hs_list = sorted(
        list(hotspots or []),
        key=lambda h: _finite_or_none(h.get("severity_score")) or 0.0,
        reverse=True,
    )
    risk_level = str(latest_row.get("risk_level") or "LOW")
    if risk_level not in ("LOW", "MEDIUM", "HIGH"):
        risk_level = "LOW"
    risk_score = _finite_or_none(latest_row.get("risk_score"))
    if risk_score is None:
        risk_score = 0.0
    obs_date = str(latest_row.get("date") or "")

    risk_assessment = {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "anomaly_score": _finite_or_none(latest_row.get("anomaly_score")),
        "hotspot_count": len(hs_list) if hotspots is not None else latest_row.get("hotspot_count"),
        "risk_rule_triggered": str(latest_row.get("risk_rule_triggered") or ""),
        "supporting_evidence": list(latest_row.get("supporting_evidence") or []),
    }
    proxy_estimates = {
        "pred_chla_proxy": _finite_or_none(latest_row.get("chla_est_ug_l")),
        "pred_tss_proxy": _finite_or_none(latest_row.get("tss_est_mg_l")),
        "NDWI_med": _finite_or_none(latest_row.get("NDWI_med")),
        "NDCI_med": _finite_or_none(latest_row.get("NDCI_med")),
        "NDTI_med": _finite_or_none(latest_row.get("NDTI_med")),
    }

    summary: IncidentSummary = generate_incident_summary(
        lake_name=str(water_body["lake_name"]),
        observation_date=obs_date,
        risk_assessment=risk_assessment,
        hotspots=hs_list,
        proxy_estimates=proxy_estimates,
        allow_llm=allow_llm,
    )

    # Enforce strict parity even if anything upstream changes
    if summary.risk_level != risk_level or summary.is_lab_confirmed is not False:
        summary = generate_incident_summary(
            lake_name=str(water_body["lake_name"]),
            observation_date=obs_date,
            risk_assessment=risk_assessment,
            hotspots=hs_list,
            proxy_estimates=proxy_estimates,
            allow_llm=False,
        )

    source_label = SUMMARY_SOURCE_LABELS.get(summary.generated_by, "Deterministic Template")
    supporting_obs_list = list(latest_row.get("supporting_evidence") or [])
    if summary.supporting_observations and summary.supporting_observations not in supporting_obs_list:
        supporting_obs_list = [summary.supporting_observations, *supporting_obs_list]

    raw_report = {
        "water_body": str(water_body["lake_name"]),
        "lake_id": str(water_body["lake_id"]),
        "site_type": str(water_body.get("site_type", "lake")),
        "observation_date": obs_date,
        "event_type": summary.event_type,
        "risk_level": risk_level,
        "risk_score": risk_score,
        "risk_rule_triggered": str(latest_row.get("risk_rule_triggered") or ""),
        "triggered_rules": list(latest_row.get("triggered_rules") or []),
        "risk_explanation": latest_row.get("risk_explanation"),
        "affected_location": summary.affected_location,
        "supporting_observations": supporting_obs_list,
        "narrative_summary": summary.supporting_observations,
        "recommended_action": summary.recommended_action,
        "proxy_estimates": {
            "chla_est_ug_l": proxy_estimates["pred_chla_proxy"],
            "tss_est_mg_l": proxy_estimates["pred_tss_proxy"],
            "NDWI_med": proxy_estimates["NDWI_med"],
            "NDCI_med": proxy_estimates["NDCI_med"],
            "NDTI_med": proxy_estimates["NDTI_med"],
        },
        "supporting_hotspots": hs_list,
        "summary_source": source_label,
        "generated_by": summary.generated_by,
        "is_lab_confirmed": False,
        "disclaimer": MANDATORY_DISCLAIMER,
    }
    validated = ValidatedIncidentReport.model_validate(raw_report)
    return validated.model_dump()


def build_deterministic_incident_report(
    *,
    water_body: dict[str, Any],
    latest_row: dict[str, Any] | None,
    hotspots: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Backwards-compatible deterministic incident report builder (no external LLM calls)."""
    return build_incident_report(
        water_body=water_body,
        latest_row=latest_row,
        hotspots=hotspots,
        allow_llm=False,
    )
