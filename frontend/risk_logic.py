"""Local deterministic risk engine and rule-grounded incident assessment (no FastAPI)."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


def _is_finite(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _finite_or_none(val: Any) -> float | None:
    return float(val) if _is_finite(val) else None


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def evaluate_observation_risk(
    *,
    anomaly_score: float | None,
    hotspots: list[dict[str, Any]] | None,
    chla_val: float | None,
    tss_val: float | None,
    z_threshold: float = 2.0,
    chla_threshold: float = 30.0,
    tss_threshold: float = 50.0,
    anomaly_drivers: str | None = None,
) -> dict[str, Any]:
    """Evaluate SPEC.md Section 5.3 conservative deterministic risk locally."""
    hs_list = list(hotspots or [])
    hs_count = len(hs_list) if hotspots is not None else None
    med_min = max(0.0, float(z_threshold))
    high_min = max(4.5, med_min + 2.0)

    if not _is_finite(anomaly_score) or hs_count is None:
        return {
            "risk_score": None,
            "risk_level": None,
            "anomaly_score": float(anomaly_score) if _is_finite(anomaly_score) else None,
            "hotspot_count": hs_count,
            "risk_rule_triggered": "INSUFFICIENT_DATA",
            "triggered_rules": ["INSUFFICIENT_DATA"],
            "supporting_evidence": [
                "Missing or warm-up anomaly score / spatial hotspot count; deterministic elevation skipped."
            ],
        }

    anom = float(anomaly_score)
    sev_vals = [_finite_or_none(h.get("severity_score")) for h in hs_list]
    max_sev = max((s for s in sev_vals if s is not None), default=0.0)

    # Continuous screening score (SPEC.md §5.3)
    temporal_component = 60.0 * min(anom / 10.0, 1.0)
    spatial_component = 40.0 * (
        0.6 * min(hs_count / 5.0, 1.0) + 0.4 * _clamp01(max_sev)
    )
    risk_score = round(max(0.0, min(100.0, temporal_component + spatial_component)), 2)

    evidence: list[str] = []
    triggered_rules: list[str] = []

    if hs_count == 0 and anom >= med_min:
        risk_level = "LOW"
        rule = "UNCORROBORATED_ANOMALY_ONLY"
        evidence.append(
            f"Anomaly score {anom:.2f} >= {med_min:.2f}, but 0 spatial hotspots corroborated the signal (conservative rule holds LOW)."
        )
    elif anom < med_min:
        risk_level = "LOW"
        rule = "NO_CORROBORATED_ANOMALY"
        evidence.append(
            f"Anomaly score {anom:.2f} is below active Z-score cutoff ({med_min:.2f})."
        )
    elif anom > high_min and hs_count >= 1:
        risk_level = "HIGH"
        rule = "HIGH_SCORE_WITH_HOTSPOTS"
        evidence.append(
            f"Anomaly score {anom:.2f} > {high_min:.2f} corroborated by {hs_count} spatial hotspot cluster(s) (max severity {max_sev:.2f})."
        )
    else:
        risk_level = "MEDIUM"
        rule = "MEDIUM_SCORE_WITH_HOTSPOTS"
        evidence.append(
            f"Anomaly score {anom:.2f} in [{med_min:.2f}, {high_min:.2f}] corroborated by {hs_count} spatial hotspot cluster(s)."
        )

    triggered_rules.append(rule)

    if anomaly_drivers and anomaly_drivers != "insufficient_history":
        evidence.append(f"Temporal drivers: {anomaly_drivers}.")

    if hs_list:
        signals = sorted({str(h.get("dominant_signal") or "unknown") for h in hs_list})
        evidence.append(f"Spatial hotspot signals: {', '.join(signals)}.")

    if _is_finite(chla_val) and float(chla_val) >= float(chla_threshold):
        triggered_rules.append("CHLA_THRESHOLD_EXCEEDED")
        evidence.append(
            f"Estimated Chl-a ({float(chla_val):.2f} ug/L) exceeds alert cutoff ({float(chla_threshold):.1f} ug/L)."
        )
    if _is_finite(tss_val) and float(tss_val) >= float(tss_threshold):
        triggered_rules.append("TSS_THRESHOLD_EXCEEDED")
        evidence.append(
            f"Estimated TSS ({float(tss_val):.2f} mg/L) exceeds alert cutoff ({float(tss_threshold):.1f} mg/L)."
        )

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "anomaly_score": anom,
        "hotspot_count": hs_count,
        "risk_rule_triggered": rule,
        "triggered_rules": triggered_rules,
        "supporting_evidence": evidence,
    }


def apply_model_and_thresholds(
    records: list[dict[str, Any]],
    *,
    hotspots_by_date: dict[str, list[dict[str, Any]]] | None,
    model_choice: str,
    z_threshold: float,
    chla_threshold: float,
    tss_threshold: float,
) -> list[dict[str, Any]]:
    """Compute per-observation active metrics, anomaly flags, and deterministic risk."""
    use_baseline = model_choice.startswith("Baseline")
    enriched: list[dict[str, Any]] = []

    for r in records:
        dt = r["date"]
        if use_baseline:
            chla = _finite_or_none(r.get("baseline_chla"))
            tss = _finite_or_none(r.get("baseline_tss"))
            z_score = _finite_or_none(r.get("baseline_anomaly_score"))
        else:
            chla = _finite_or_none(r.get("cnn_chla"))
            tss = _finite_or_none(r.get("cnn_tss"))
            z_score = _finite_or_none(r.get("cnn_anomaly_score"))

        is_anom = bool(_is_finite(z_score) and float(z_score) > float(z_threshold))
        hs_for_date = hotspots_by_date.get(dt) if hotspots_by_date is not None else None
        risk = evaluate_observation_risk(
            anomaly_score=z_score,
            hotspots=hs_for_date,
            chla_val=chla,
            tss_val=tss,
            z_threshold=z_threshold,
            chla_threshold=chla_threshold,
            tss_threshold=tss_threshold,
            anomaly_drivers=r.get("anomaly_drivers"),
        )

        enriched.append(
            {
                **r,
                "chla_est_ug_l": chla,
                "tss_est_mg_l": tss,
                "anomaly_score": z_score,
                "is_anomaly": is_anom,
                "risk_score": risk["risk_score"],
                "risk_level": risk["risk_level"],
                "risk_rule_triggered": risk["risk_rule_triggered"],
                "triggered_rules": risk["triggered_rules"],
                "supporting_evidence": risk["supporting_evidence"],
                "hotspot_count": risk["hotspot_count"],
            }
        )
    return enriched


def build_deterministic_incident_report(
    *,
    water_body: dict[str, Any],
    latest_row: dict[str, Any] | None,
    hotspots: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Build deterministic rule-grounded incident assessment strictly from verified data."""
    if not latest_row:
        return None

    hs_list = sorted(
        list(hotspots or []),
        key=lambda h: _finite_or_none(h.get("severity_score")) or 0.0,
        reverse=True,
    )
    risk_level = latest_row.get("risk_level") or "LOW"
    risk_score = latest_row.get("risk_score")
    obs_date = latest_row.get("date")

    if not hs_list:
        event_type = (
            "elevated_anomaly_uncorroborated"
            if latest_row.get("is_anomaly")
            else "baseline_screening"
        )
        affected_location = f"{water_body['lake_name']} (no localized spatial clusters >= 3 px)"
    else:
        signals = {str(h.get("dominant_signal") or "") for h in hs_list}
        if "combined" in signals or ({"algal_bloom_proxy", "turbidity_sediment_proxy"} <= signals):
            event_type = "combined"
        elif "algal_bloom_proxy" in signals:
            event_type = "algal_bloom_proxy"
        elif "turbidity_sediment_proxy" in signals:
            event_type = "turbidity_sediment_proxy"
        else:
            event_type = "combined"
        coord_parts = [
            f"{float(h['lat']):.4f} N, {float(h['lon']):.4f} E"
            for h in hs_list[:2]
            if _is_finite(h.get("lat")) and _is_finite(h.get("lon"))
        ]
        loc_suffix = f" near {'; '.join(coord_parts)}" if coord_parts else ""
        affected_location = (
            f"{water_body['lake_name']} ({len(hs_list)} spatial cluster(s){loc_suffix})"
        )

    if risk_level == "HIGH":
        recommended_action = (
            "Prioritize prompt shoreline field inspection and collect laboratory grab samples near top-ranked hotspot coordinates."
        )
    elif risk_level == "MEDIUM":
        recommended_action = (
            "Schedule routine field verification and inspect inlet/shoreline zones matching the flagged hotspot coordinates."
        )
    else:
        recommended_action = (
            "Continue routine satellite screening cadence; no immediate field escalation triggered by conservative rules."
        )

    return {
        "water_body": water_body["lake_name"],
        "lake_id": water_body["lake_id"],
        "observation_date": obs_date,
        "event_type": event_type,
        "risk_level": risk_level,
        "risk_score": risk_score,
        "risk_rule_triggered": latest_row.get("risk_rule_triggered"),
        "triggered_rules": latest_row.get("triggered_rules") or [],
        "affected_location": affected_location,
        "supporting_observations": latest_row.get("supporting_evidence") or [],
        "recommended_action": recommended_action,
        "proxy_estimates": {
            "chla_est_ug_l": latest_row.get("chla_est_ug_l"),
            "tss_est_mg_l": latest_row.get("tss_est_mg_l"),
            "NDWI_med": latest_row.get("NDWI_med"),
            "NDCI_med": latest_row.get("NDCI_med"),
            "NDTI_med": latest_row.get("NDTI_med"),
        },
        "supporting_hotspots": hs_list,
        "summary_source": "deterministic_local_rule_engine",
        "is_lab_confirmed": False,
        "disclaimer": (
            "Satellite-derived screening estimates for field prioritization only. "
            "This platform does not independently confirm illegal dumping or replace laboratory water-quality verification."
        ),
    }
