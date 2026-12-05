"""FastAPI router for water bodies, time series, hotspots, analysis, metrics, and STAC refresh."""

from __future__ import annotations

from datetime import date as dt_date, datetime, timedelta
import math
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query, Request
import numpy as np
import pystac_client
from pystac_client.stac_api_io import StacApiIO

from backend.schemas import (
    AnalysisResponse,
    ArtifactInventoryItem,
    EnrichedObservationRecord,
    EvaluationArtifactsResponse,
    FetchLatestResponse,
    GloriaSummaryResponse,
    HotspotsResponse,
    IncidentSummaryOut,
    LatestObservation,
    LatestRiskStatus,
    ObservationsResponse,
    PatchLayerResponse,
    PredictionTimeseriesRecord,
    ProxyEstimatesOut,
    RefreshResponse,
    ReportRequest,
    ReportResponse,
    RiskAssessmentOut,
    SpatialHotspot,
    SpecTimeseriesRecord,
    SpecTimeseriesResponse,
    TimeseriesResponse,
    WaterBodiesResponse,
    WaterBodyItem,
)
from backend.services.data_loader import (
    DataLoader,
    ObservationDateNotFoundError,
    SCIENTIFIC_DISCLAIMER,
    UnknownWaterBodyError,
)
from backend.services.inference import ModelInferenceService
from backend.services.sentinel_fetch import fetch_and_process_latest_scene
from shared.llm_summary import IncidentSummary, generate_incident_summary
from shared.risk_engine import RiskConfig, calculate_risk, evaluate_observation_risk


router = APIRouter(tags=["water-bodies"])

STAC_API_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
STAC_MAX_CLOUD_COVER = 20
STAC_TIMEOUT_SECONDS = 12
EMPTY_HOTSPOTS_MESSAGE = (
    "No spatial hotspots exceeded the historical baseline for this observation date."
)


def _get_loader(request: Request) -> DataLoader:
    loader = getattr(request.app.state, "data_loader", None)
    if loader is None:
        raise HTTPException(status_code=503, detail="DataLoader is not initialized.")
    return loader


def _get_inference(request: Request) -> ModelInferenceService | None:
    return getattr(request.app.state, "inference_service", None)


def _finite_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _get_available_models(
    loader: DataLoader,
    inference: ModelInferenceService | None,
    lake_id: str,
) -> list[str]:
    states = getattr(inference, "component_states", {}) if inference is not None else {}

    def _loaded(name: str) -> bool:
        st_obj = states.get(name)
        return bool(st_obj is not None and getattr(st_obj, "loaded", False))

    has_patch = loader.get_patch_archive(lake_id) is not None
    stats_ok = _loaded("cnn_lstm_norm_stats") and _loaded("cnn_lstm_residual_stats")
    options: list[str] = []
    if _loaded("cnn_lstm_fp32") and stats_ok and has_patch:
        options.append("CNN-LSTM (ONNX FP32)")
    elif loader.predictions_df is not None:
        options.append("CNN-LSTM (ONNX FP32)")
    if _loaded("cnn_lstm_int8") and stats_ok and has_patch:
        options.append("CNN-LSTM (ONNX INT8)")
    if (_loaded("baseline_chla") and _loaded("baseline_tss")) or loader.anomalies_df is not None:
        options.append("Baseline (RF + MAD Z-Score)")
    return options


def _get_int8_predictions(
    loader: DataLoader,
    inference: ModelInferenceService | None,
    lake_id: str,
) -> dict[str, dict[str, Any]]:
    cached = loader.onnx_int8_cache.get(lake_id)
    if cached is not None:
        return cached
    if inference is None or "int8" not in getattr(inference, "onnx_sessions", {}):
        return {}
    if inference.norm_stats is None or inference.residual_stats is None:
        return {}
    archive = loader.get_patch_archive(lake_id)
    if archive is None:
        return {}

    lock = loader._int8_locks.get(lake_id) or loader._lock
    with lock:
        cached = loader.onnx_int8_cache.get(lake_id)
        if cached is not None:
            return cached

        patches = archive["patches"]
        patch_dates = archive["dates"]
        if patches.ndim != 4 or len(patch_dates) < 5:
            return {}

        anom_records = loader.get_anomaly_observations(lake_id)
        rec_by_date = {r["date"]: r for r in anom_records}

        seqs: list[np.ndarray] = []
        actuals: list[list[float]] = []
        target_dates: list[str] = []
        for idx in range(4, len(patch_dates)):
            dt = patch_dates[idx]
            row = rec_by_date.get(dt)
            if not row:
                continue
            vals = [
                _finite_or_none(row.get("NDWI_med")),
                _finite_or_none(row.get("NDCI_med")),
                _finite_or_none(row.get("NDTI_med")),
                _finite_or_none(row.get("pred_chla_proxy")),
                _finite_or_none(row.get("pred_tss_proxy")),
            ]
            if any(v is None for v in vals):
                continue
            seqs.append(patches[idx - 4 : idx])
            actuals.append([float(v) for v in vals])  # type: ignore[arg-type]
            target_dates.append(dt)

        if not seqs:
            return {}

        out = inference.score_sequence_anomaly(
            np.stack(seqs, axis=0),
            np.asarray(actuals, dtype=np.float32),
            variant="int8",
        )
        if not out.get("available"):
            return {}

        scores = out["anomaly_score"] if isinstance(out["anomaly_score"], list) else [out["anomaly_score"]]
        flags = out["is_anomaly"] if isinstance(out["is_anomaly"], list) else [out["is_anomaly"]]
        preds = out["predicted_raw"]
        if len(target_dates) == 1 and isinstance(preds, dict):
            pred_rows = [[preds["NDWI"], preds["NDCI"], preds["NDTI"], preds["Chla"], preds["TSS"]]]
        else:
            pred_rows = preds

        result: dict[str, dict[str, Any]] = {}
        for dt, sc, flg, pr in zip(target_dates, scores, flags, pred_rows):
            result[dt] = {
                "chla": _finite_or_none(pr[3]),
                "tss": _finite_or_none(pr[4]),
                "anomaly_score": _finite_or_none(sc),
                "is_anomaly": bool(flg),
            }
        with loader._lock:
            loader.onnx_int8_cache[lake_id] = result
            # Invalidate any non-int8 cached observations for this lake so future calls include int8
            stale_keys = [k for k in loader._observations_cache if k[0] == lake_id and not k[-1]]
            for k in stale_keys:
                loader._observations_cache.pop(k, None)
        return result


def _parse_iso_date(date_str: str) -> dt_date:
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid date format '{date_str}'. Expected YYYY-MM-DD.",
        ) from exc


def _handle_data_error(exc: Exception) -> HTTPException:
    if isinstance(exc, (UnknownWaterBodyError, ObservationDateNotFoundError)):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, (FileNotFoundError, ValueError)):
        return HTTPException(status_code=503, detail=str(exc))
    return HTTPException(status_code=500, detail="Unexpected backend data error.")


def _build_latest_observation_model(obs: dict[str, Any]) -> LatestObservation:
    return LatestObservation(
        date=obs["date"],
        cloud_cover=obs.get("cloud_cover"),
        water_pixel_count=obs.get("water_pixel_count"),
        NDWI_med=obs.get("NDWI_med"),
        NDCI_med=obs.get("NDCI_med"),
        NDTI_med=obs.get("NDTI_med"),
        pred_chla_proxy=obs.get("pred_chla_proxy"),
        pred_tss_proxy=obs.get("pred_tss_proxy"),
        baseline_anomaly_score=obs.get("baseline_anomaly_score"),
        is_anomaly=bool(obs.get("is_anomaly", False)),
        open_water_pct=obs.get("open_water_pct"),
        veg_cover_pct=obs.get("veg_cover_pct"),
        cnn_lstm_pred_chla=obs.get("cnn_lstm_pred_chla"),
        cnn_lstm_pred_tss=obs.get("cnn_lstm_pred_tss"),
        cnn_lstm_anomaly_score=obs.get("cnn_lstm_anomaly_score"),
        cnn_lstm_is_anomaly=obs.get("cnn_lstm_is_anomaly"),
    )


def _evaluate_lake_assessment(
    loader: DataLoader,
    lake_id: str,
    *,
    observation_date: str | None = None,
    config: RiskConfig | None = None,
) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    meta = loader.validate_water_body_id(lake_id)
    history = loader.get_anomaly_observations(lake_id)
    latest_obs = loader.get_latest_observation(lake_id, date=observation_date)
    selected_date = latest_obs["date"]

    try:
        _, hotspots = loader.get_hotspots(lake_id, date=selected_date)
    except ObservationDateNotFoundError:
        hotspots = []

    obs_for_risk = {**latest_obs, "hotspots": hotspots, "hotspot_count": len(hotspots)}
    risk_result = calculate_risk(obs_for_risk, history, config=config)

    proxy_estimates = {
        "pred_chla_proxy": latest_obs.get("pred_chla_proxy"),
        "pred_tss_proxy": latest_obs.get("pred_tss_proxy"),
        "NDCI_med": latest_obs.get("NDCI_med"),
        "NDTI_med": latest_obs.get("NDTI_med"),
        "NDWI_med": latest_obs.get("NDWI_med"),
    }
    risk_assessment = {
        "risk_score": risk_result.risk_score,
        "risk_level": risk_result.risk_level,
        "anomaly_score": risk_result.anomaly_score,
        "hotspot_count": risk_result.hotspot_count,
        "supporting_evidence": risk_result.supporting_evidence,
        "risk_rule_triggered": risk_result.risk_rule_triggered,
        "triggered_rules": risk_result.triggered_rules,
        "supporting_hotspots": hotspots,
        "proxy_estimates": proxy_estimates,
    }
    return meta.lake_name, latest_obs, history, hotspots, proxy_estimates, risk_assessment


def _summary_cache_extra_key(
    risk_assessment: dict[str, Any],
    proxy_estimates: dict[str, Any],
    allow_llm: bool,
) -> tuple[Any, ...]:
    score = _finite_or_none(risk_assessment.get("risk_score"))
    anom = _finite_or_none(risk_assessment.get("anomaly_score"))
    chla = _finite_or_none(proxy_estimates.get("pred_chla_proxy"))
    tss = _finite_or_none(proxy_estimates.get("pred_tss_proxy"))
    return (
        round(score, 2) if score is not None else None,
        round(anom, 4) if anom is not None else None,
        risk_assessment.get("hotspot_count"),
        round(chla, 2) if chla is not None else None,
        round(tss, 2) if tss is not None else None,
        len(risk_assessment.get("supporting_evidence") or []),
        bool(allow_llm),
    )


def _get_or_generate_summary(
    loader: DataLoader,
    *,
    lake_id: str,
    lake_name: str,
    observation_date: str,
    risk_assessment: dict[str, Any],
    hotspots: list[dict[str, Any]],
    proxy_estimates: dict[str, Any],
    allow_llm: bool,
    regenerate: bool = False,
) -> tuple[IncidentSummary, bool]:
    risk_level = str(risk_assessment["risk_level"])
    extra_key = _summary_cache_extra_key(risk_assessment, proxy_estimates, allow_llm)
    if not regenerate:
        cached = loader.get_cached_summary(lake_id, observation_date, risk_level, extra_key)
        if cached is not None:
            return cached, True

    summary = generate_incident_summary(
        lake_name=lake_name,
        observation_date=observation_date,
        risk_assessment=risk_assessment,
        hotspots=hotspots,
        proxy_estimates=proxy_estimates,
        allow_llm=allow_llm,
    )
    loader.set_cached_summary(lake_id, observation_date, risk_level, summary, extra_key)
    return summary, False


@router.get("/water-bodies", response_model=WaterBodiesResponse)
def list_water_bodies(request: Request) -> WaterBodiesResponse:
    """Return the four approved water bodies with boundaries and latest risk status."""
    loader = _get_loader(request)
    if loader._water_bodies_response_cache is not None:
        return loader._water_bodies_response_cache
    try:
        items: list[WaterBodyItem] = []
        for meta in loader.get_all_water_bodies():
            boundary = loader.get_boundary(meta.lake_id)
            history = loader.get_anomaly_observations(meta.lake_id)
            latest_obs = loader.get_latest_observation(meta.lake_id)
            obs_date = latest_obs["date"]
            try:
                _, hotspots = loader.get_hotspots(meta.lake_id, date=obs_date)
            except ObservationDateNotFoundError:
                hotspots = []

            risk_res = calculate_risk(
                {**latest_obs, "hotspots": hotspots, "hotspot_count": len(hotspots)},
                history,
                config=RiskConfig(),
            )
            active_anomalies = sum(1 for row in history if row.get("is_anomaly"))

            items.append(
                WaterBodyItem(
                    lake_id=meta.lake_id,
                    lake_name=meta.lake_name,
                    city=meta.city,
                    center_lat=meta.center_lat,
                    center_lon=meta.center_lon,
                    bbox=list(meta.bbox),
                    boundary=boundary,
                    site_type=meta.site_type,
                    role=meta.role,
                    pipeline_limitation=meta.pipeline_limitation,
                    latest_risk_status=LatestRiskStatus(
                        observation_date=obs_date,
                        risk_level=risk_res.risk_level,
                        risk_score=risk_res.risk_score,
                        anomaly_score=risk_res.anomaly_score,
                        hotspot_count=int(risk_res.hotspot_count or 0),
                        active_anomalies=active_anomalies,
                        supporting_evidence=risk_res.supporting_evidence,
                        risk_rule_triggered=risk_res.risk_rule_triggered,
                    ),
                    latest_observation=_build_latest_observation_model(latest_obs),
                )
            )
        resp = WaterBodiesResponse(water_bodies=items, disclaimer=SCIENTIFIC_DISCLAIMER)
        with loader._lock:
            loader._water_bodies_response_cache = resp
        return resp
    except Exception as exc:
        raise _handle_data_error(exc) from exc


def _filter_records_by_date(
    records: list[dict[str, Any]],
    start_date: str | None,
    end_date: str | None,
) -> list[dict[str, Any]]:
    start_dt = _parse_iso_date(start_date) if start_date is not None else None
    end_dt = _parse_iso_date(end_date) if end_date is not None else None
    if start_dt is not None and end_dt is not None and start_dt > end_dt:
        raise HTTPException(
            status_code=400,
            detail=f"start_date '{start_date}' must not be after end_date '{end_date}'.",
        )
    filtered: list[dict[str, Any]] = []
    for row in records:
        row_date = row["date"]
        if start_date is not None and row_date < start_date:
            continue
        if end_date is not None and row_date > end_date:
            continue
        filtered.append(row)
    return filtered


@router.get("/water-bodies/{water_body_id}/timeseries", response_model=TimeseriesResponse)
def get_water_body_timeseries(
    water_body_id: str,
    request: Request,
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
) -> TimeseriesResponse:
    """Return chronological observations from `sentinel_final_predictions.csv`."""
    loader = _get_loader(request)
    try:
        meta = loader.validate_water_body_id(water_body_id)
        records = _filter_records_by_date(
            loader.get_final_predictions(water_body_id),
            start_date,
            end_date,
        )
        return TimeseriesResponse(
            water_body_id=meta.lake_id,
            lake_name=meta.lake_name,
            count=len(records),
            records=[PredictionTimeseriesRecord(**row) for row in records],
            disclaimer=SCIENTIFIC_DISCLAIMER,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise _handle_data_error(exc) from exc


@router.get("/timeseries/{lake_id}", response_model=SpecTimeseriesResponse)
def get_spec_timeseries(
    lake_id: str,
    request: Request,
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
) -> SpecTimeseriesResponse:
    """SPEC.md Section 8.2: Return chronological observations from `sentinel_anomalies.csv`."""
    loader = _get_loader(request)
    try:
        meta = loader.validate_water_body_id(lake_id)
        records = _filter_records_by_date(
            loader.get_anomaly_observations(lake_id),
            start_date,
            end_date,
        )
        spec_records = [
            SpecTimeseriesRecord(
                date=r["date"],
                NDWI_med=r["NDWI_med"],
                NDCI_med=r["NDCI_med"],
                NDTI_med=r["NDTI_med"],
                pred_chla_proxy=r["pred_chla_proxy"],
                pred_tss_proxy=r["pred_tss_proxy"],
                baseline_anomaly_score=r["baseline_anomaly_score"],
                is_anomaly=r["is_anomaly"],
                open_water_pct=r["open_water_pct"],
                veg_cover_pct=r["veg_cover_pct"],
                anomaly_drivers=r["anomaly_drivers"],
                sufficient_history=r["sufficient_history"],
            )
            for r in records
        ]
        return SpecTimeseriesResponse(
            lake_id=meta.lake_id,
            lake_name=meta.lake_name,
            count=len(spec_records),
            records=spec_records,
            disclaimer=SCIENTIFIC_DISCLAIMER,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise _handle_data_error(exc) from exc


@router.get("/hotspots/{lake_id}", response_model=HotspotsResponse)
def get_hotspots(
    lake_id: str,
    request: Request,
    date: str | None = Query(default=None),
) -> HotspotsResponse:
    """SPEC.md Section 8.3: Return spatial hotspot clusters from `spatial_hotspots.json`."""
    loader = _get_loader(request)
    if date is not None:
        _parse_iso_date(date)
    try:
        selected_date, clusters = loader.get_hotspots(lake_id, date=date)
        return HotspotsResponse(
            lake_id=lake_id,
            date=selected_date,
            crs="EPSG:4326",
            hotspot_count=len(clusters),
            hotspots=[SpatialHotspot(**c) for c in clusters],
            message=EMPTY_HOTSPOTS_MESSAGE if not clusters else None,
            disclaimer=SCIENTIFIC_DISCLAIMER,
        )
    except Exception as exc:
        raise _handle_data_error(exc) from exc


@router.get("/water-bodies/{water_body_id}/analysis", response_model=AnalysisResponse)
def get_water_body_analysis(
    water_body_id: str,
    request: Request,
    tss_high: float | None = Query(default=None, ge=0.0),
    chla_bloom: float | None = Query(default=None, ge=0.0),
    anomaly_thresh: float | None = Query(default=None, ge=0.0),
    regenerate: bool = Query(default=False),
) -> AnalysisResponse:
    """Return latest/historical observations, deterministic risk, hotspots, and summary."""
    loader = _get_loader(request)
    try:
        config = RiskConfig(
            anomaly_thresh=anomaly_thresh,
            tss_high=tss_high,
            chla_bloom=chla_bloom,
        )
        lake_name, latest_obs, history, hotspots, proxy_estimates, risk_assessment = (
            _evaluate_lake_assessment(loader, water_body_id, config=config)
        )
        selected_date = latest_obs["date"]
        summary, cached = _get_or_generate_summary(
            loader,
            lake_id=water_body_id,
            lake_name=lake_name,
            observation_date=selected_date,
            risk_assessment=risk_assessment,
            hotspots=hotspots,
            proxy_estimates=proxy_estimates,
            allow_llm=True,
            regenerate=regenerate,
        )
        spec_history = [
            SpecTimeseriesRecord(
                date=r["date"],
                NDWI_med=r["NDWI_med"],
                NDCI_med=r["NDCI_med"],
                NDTI_med=r["NDTI_med"],
                pred_chla_proxy=r["pred_chla_proxy"],
                pred_tss_proxy=r["pred_tss_proxy"],
                baseline_anomaly_score=r["baseline_anomaly_score"],
                is_anomaly=r["is_anomaly"],
                open_water_pct=r["open_water_pct"],
                veg_cover_pct=r["veg_cover_pct"],
                anomaly_drivers=r["anomaly_drivers"],
                sufficient_history=r["sufficient_history"],
            )
            for r in history
        ]
        return AnalysisResponse(
            water_body_id=water_body_id,
            lake_name=lake_name,
            observation_date=selected_date,
            latest_observation=_build_latest_observation_model(latest_obs),
            historical_count=len(spec_history),
            historical_observations=spec_history,
            risk_assessment=RiskAssessmentOut(
                **{
                    **risk_assessment,
                    "supporting_hotspots": [SpatialHotspot(**h) for h in hotspots],
                    "proxy_estimates": ProxyEstimatesOut(**proxy_estimates),
                }
            ),
            hotspots=[SpatialHotspot(**h) for h in hotspots],
            incident_summary=IncidentSummaryOut(**summary.model_dump()),
            summary_source=summary.summary_source,
            cached_summary=cached,
            disclaimer=SCIENTIFIC_DISCLAIMER,
        )
    except Exception as exc:
        raise _handle_data_error(exc) from exc


@router.post("/report/{lake_id}", response_model=ReportResponse)
def generate_report(
    lake_id: str,
    request: Request,
    payload: ReportRequest | None = Body(default=None),
) -> ReportResponse:
    """SPEC.md Section 8.4: Generate deterministic risk report + guardrailed summary."""
    loader = _get_loader(request)
    inference = _get_inference(request)
    req = payload or ReportRequest()
    if req.date is not None:
        _parse_iso_date(req.date)

    try:
        if (
            req.model is None
            and req.anomaly_thresh is None
            and req.chla_bloom is None
            and req.tss_high is None
        ):
            lake_name, latest_obs, _, hotspots, proxy_estimates, risk_assessment = (
                _evaluate_lake_assessment(
                    loader,
                    lake_id,
                    observation_date=req.date,
                    config=RiskConfig(),
                )
            )
            selected_date = latest_obs["date"]
            regen_flag = bool(req.regenerate)
        else:
            meta = loader.validate_water_body_id(lake_id)
            lake_name = meta.lake_name
            avail_models = _get_available_models(loader, inference, lake_id)
            req_model = req.model if req.model in avail_models else (avail_models[0] if avail_models else (req.model or "CNN-LSTM (ONNX FP32)"))
            enriched = _build_enriched_observations(
                loader=loader,
                inference=inference,
                lake_id=lake_id,
                model_choice=req_model,
                z_thresh=float(req.anomaly_thresh) if req.anomaly_thresh is not None else 2.0,
                chla_thresh=float(req.chla_bloom) if req.chla_bloom is not None else 30.0,
                tss_thresh=float(req.tss_high) if req.tss_high is not None else 50.0,
                include_all_models="int8" in req_model.lower(),
            )
            if not enriched:
                raise ObservationDateNotFoundError(f"No observations available for '{lake_id}'.")
            if req.date is None:
                target_row = enriched[-1]
            else:
                matches = [r for r in enriched if r["date"] == req.date]
                if not matches:
                    raise ObservationDateNotFoundError(
                        f"Observation date '{req.date}' not found for '{lake_id}'."
                    )
                target_row = matches[-1]
            selected_date = target_row["date"]
            hotspots = list(target_row["hotspots"])
            proxy_estimates = {
                "pred_chla_proxy": target_row.get("chla_est_ug_l"),
                "pred_tss_proxy": target_row.get("tss_est_mg_l"),
                "NDCI_med": target_row.get("NDCI_med"),
                "NDTI_med": target_row.get("NDTI_med"),
                "NDWI_med": target_row.get("NDWI_med"),
            }
            risk_assessment = {
                "risk_score": target_row["risk_score"],
                "risk_level": target_row["risk_level"],
                "anomaly_score": target_row["anomaly_score"],
                "hotspot_count": target_row["hotspot_count"],
                "supporting_evidence": target_row["supporting_evidence"],
                "risk_rule_triggered": target_row["risk_rule_triggered"],
                "triggered_rules": target_row["triggered_rules"],
                "supporting_hotspots": hotspots,
                "proxy_estimates": proxy_estimates,
            }
            regen_flag = bool(req.regenerate)

        summary, _ = _get_or_generate_summary(
            loader,
            lake_id=lake_id,
            lake_name=lake_name,
            observation_date=selected_date,
            risk_assessment=risk_assessment,
            hotspots=hotspots,
            proxy_estimates=proxy_estimates,
            allow_llm=req.include_llm_summary,
            regenerate=regen_flag,
        )
        return ReportResponse(
            lake_id=lake_id,
            lake_name=lake_name,
            observation_date=selected_date,
            risk_assessment=RiskAssessmentOut(
                **{
                    **risk_assessment,
                    "supporting_hotspots": [SpatialHotspot(**h) for h in hotspots],
                    "proxy_estimates": ProxyEstimatesOut(**proxy_estimates),
                }
            ),
            incident_summary=IncidentSummaryOut(**summary.model_dump()),
            summary_source=summary.summary_source,
            disclaimer=SCIENTIFIC_DISCLAIMER,
        )
    except Exception as exc:
        raise _handle_data_error(exc) from exc


@router.get("/metrics")
def get_metrics(request: Request) -> dict[str, Any]:
    """Return verified model evaluation metrics from `models/metrics_comparison.json`."""
    loader = _get_loader(request)
    try:
        metrics = loader.get_metrics()
        return {**metrics, "disclaimer": SCIENTIFIC_DISCLAIMER}
    except Exception as exc:
        raise _handle_data_error(exc) from exc


def _build_enriched_observations(
    *,
    loader: DataLoader,
    inference: ModelInferenceService | None,
    lake_id: str,
    model_choice: str,
    z_thresh: float = 2.0,
    chla_thresh: float = 30.0,
    tss_thresh: float = 50.0,
    include_all_models: bool = True,
) -> list[dict[str, Any]]:
    low_choice = (model_choice or "").lower()
    use_baseline = low_choice.startswith("baseline")
    use_int8 = "int8" in low_choice
    need_int8 = bool(use_int8 or include_all_models or lake_id in loader.onnx_int8_cache)

    cache_key = (
        lake_id,
        model_choice,
        round(float(z_thresh), 4),
        round(float(chla_thresh), 4),
        round(float(tss_thresh), 4),
        need_int8,
    )
    cached = loader._observations_cache.get(cache_key)
    if cached is not None:
        return cached

    anom_rows = loader.get_anomaly_observations(lake_id)
    pred_rows = loader.get_final_predictions(lake_id)
    pred_by_date = {r["date"]: r for r in pred_rows}
    int8_by_date = (
        _get_int8_predictions(loader, inference, lake_id)
        if need_int8
        else {}
    )
    lake_hotspots = (loader.hotspots or {}).get(lake_id, {})

    enriched: list[dict[str, Any]] = []
    for idx, a in enumerate(anom_rows):
        dt = a["date"]
        p = pred_by_date.get(dt, {})
        i8 = int8_by_date.get(dt, {})

        cloud_cover = p.get("cloud_cover") if p.get("cloud_cover") is not None else a.get("tile_cloud_pct")
        water_px = p.get("water_pixel_count") if p.get("water_pixel_count") is not None else a.get("selected_water_px")

        base_chla = _finite_or_none(a.get("pred_chla_proxy"))
        base_tss = _finite_or_none(a.get("pred_tss_proxy"))
        base_z = _finite_or_none(a.get("baseline_anomaly_score"))
        cnn_chla = _finite_or_none(p.get("pred_chla"))
        cnn_tss = _finite_or_none(p.get("pred_tss"))
        cnn_z = _finite_or_none(p.get("anomaly_score"))
        i8_chla = _finite_or_none(i8.get("chla"))
        i8_tss = _finite_or_none(i8.get("tss"))
        i8_z = _finite_or_none(i8.get("anomaly_score"))

        if use_baseline:
            chla, tss, z_score = base_chla, base_tss, base_z
            anomaly_method = "Baseline trailing robust MAD Z-score (6 indicators)"
            proxy_source = "Day 2 GLORIA Random Forest proxy"
        elif use_int8:
            chla, tss, z_score = i8_chla, i8_tss, i8_z
            anomaly_method = "CNN-LSTM (ONNX INT8) validation-calibrated residual Z-score"
            proxy_source = "Day 3 CNN-LSTM (ONNX INT8) forecast of RF proxy"
        else:
            chla, tss, z_score = cnn_chla, cnn_tss, cnn_z
            anomaly_method = "CNN-LSTM validation-calibrated residual Z-score (max across 5 outputs)"
            proxy_source = "Day 3 CNN-LSTM (ONNX FP32) forecast of RF proxy"

        is_anom = bool(z_score is not None and float(z_score) > float(z_thresh))
        hs_for_date = list(lake_hotspots.get(dt, []))
        risk = evaluate_observation_risk(
            anomaly_score=z_score,
            hotspots=hs_for_date,
            chla_val=chla,
            tss_val=tss,
            z_threshold=z_thresh,
            chla_threshold=chla_thresh,
            tss_threshold=tss_thresh,
            anomaly_drivers=a.get("anomaly_drivers") if use_baseline else None,
            historical_obs=anom_rows[: idx + 1],
        )

        enriched.append(
            {
                "date": dt,
                "scene_id": a.get("scene_id"),
                "cloud_cover": cloud_cover,
                "local_cloud_pct": a.get("local_cloud_pct"),
                "water_pixel_count": water_px,
                "open_water_pct": a.get("open_water_pct"),
                "veg_cover_pct": a.get("veg_cover_pct"),
                "NDWI_med": a.get("NDWI_med"),
                "NDCI_med": a.get("NDCI_med"),
                "NDTI_med": a.get("NDTI_med"),
                "NDCI_p90": a.get("NDCI_p90"),
                "NDTI_p90": a.get("NDTI_p90"),
                "baseline_chla": base_chla,
                "baseline_tss": base_tss,
                "baseline_anomaly_score": base_z,
                "baseline_is_anomaly": a.get("is_anomaly"),
                "cnn_chla": cnn_chla,
                "cnn_tss": cnn_tss,
                "cnn_anomaly_score": cnn_z,
                "cnn_is_anomaly": p.get("is_anomaly"),
                "cnn_int8_chla": i8_chla,
                "cnn_int8_tss": i8_tss,
                "cnn_int8_anomaly_score": i8_z,
                "cnn_int8_is_anomaly": i8.get("is_anomaly"),
                "anomaly_drivers": a.get("anomaly_drivers"),
                "sufficient_history": a.get("sufficient_history"),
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
                "hotspots": hs_for_date,
            }
        )
    with loader._lock:
        if len(loader._observations_cache) >= 64:
            loader._observations_cache.pop(next(iter(loader._observations_cache)))
        loader._observations_cache[cache_key] = enriched
    return enriched


@router.get("/water-bodies/{water_body_id}/observations", response_model=ObservationsResponse)
def get_water_body_observations(
    water_body_id: str,
    request: Request,
    model: str = Query(default="CNN-LSTM (ONNX FP32)"),
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
    z_thresh: float = Query(default=2.0, ge=0.0, le=10.0),
    chla_thresh: float = Query(default=30.0, ge=0.0),
    tss_thresh: float = Query(default=50.0, ge=0.0),
    include_all_models: bool = Query(default=True),
) -> ObservationsResponse:
    """Return model-aware enriched observations, hotspots, and deterministic risk scores."""
    loader = _get_loader(request)
    inference = _get_inference(request)
    try:
        meta = loader.validate_water_body_id(water_body_id)
        avail_models = _get_available_models(loader, inference, water_body_id)
        selected_model = model if model in avail_models else (avail_models[0] if avail_models else model)
        all_rows = _build_enriched_observations(
            loader=loader,
            inference=inference,
            lake_id=water_body_id,
            model_choice=selected_model,
            z_thresh=z_thresh,
            chla_thresh=chla_thresh,
            tss_thresh=tss_thresh,
            include_all_models=include_all_models,
        )
        filtered = _filter_records_by_date(all_rows, start_date, end_date)
        archive_min = all_rows[0]["date"] if all_rows else None
        archive_max = all_rows[-1]["date"] if all_rows else None
        return ObservationsResponse(
            water_body_id=meta.lake_id,
            lake_name=meta.lake_name,
            model_engine=selected_model,
            available_models=avail_models,
            archive_min_date=archive_min,
            archive_max_date=archive_max,
            total_archive_count=len(all_rows),
            count=len(filtered),
            hotspots_available=loader.hotspots is not None,
            records=[EnrichedObservationRecord(**r) for r in filtered],
            disclaimer=SCIENTIFIC_DISCLAIMER,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise _handle_data_error(exc) from exc


@router.get("/water-bodies/{water_body_id}/patch-layer", response_model=PatchLayerResponse)
def get_water_body_patch_layer(
    water_body_id: str,
    request: Request,
    date: str | None = Query(default=None),
    layer: str = Query(default="NDWI"),
) -> PatchLayerResponse:
    """Return a real 64x64 spectral raster layer (`NDWI`, `NDCI`, `NDTI`) from NPZ patches."""
    loader = _get_loader(request)
    if date is not None:
        _parse_iso_date(date)
    try:
        payload = loader.get_patch_layer(water_body_id, date, layer)
        return PatchLayerResponse(**payload, disclaimer=SCIENTIFIC_DISCLAIMER)
    except Exception as exc:
        raise _handle_data_error(exc) from exc


@router.get("/gloria", response_model=GloriaSummaryResponse)
def get_gloria_summary(request: Request) -> GloriaSummaryResponse:
    """Return QC-passed GLORIA summary statistics and sample records."""
    loader = _get_loader(request)
    try:
        summary = loader.get_gloria_summary()
        return GloriaSummaryResponse(**summary, disclaimer=SCIENTIFIC_DISCLAIMER)
    except Exception as exc:
        raise _handle_data_error(exc) from exc


@router.get("/evaluation", response_model=EvaluationArtifactsResponse)
def get_evaluation_artifacts(request: Request) -> EvaluationArtifactsResponse:
    """Return model evaluation JSONs and disk artifact inventory."""
    loader = _get_loader(request)
    try:
        return EvaluationArtifactsResponse(
            metrics_comparison=loader.metrics_comparison,
            baseline_metrics=loader.baseline_metrics,
            cnn_lstm_metrics=loader.cnn_lstm_metrics,
            onnx_benchmark=loader.onnx_benchmark,
            artifact_inventory=[ArtifactInventoryItem(**item) for item in loader.get_artifact_inventory()],
            disclaimer=SCIENTIFIC_DISCLAIMER,
        )
    except Exception as exc:
        raise _handle_data_error(exc) from exc


@router.post("/water-bodies/{water_body_id}/fetch-latest", response_model=FetchLatestResponse)
def fetch_latest_water_body_scene(
    water_body_id: str,
    request: Request,
) -> FetchLatestResponse:
    """Query Planetary Computer, process newest cloud-clear Sentinel-2 scene, and run RF+ONNX."""
    loader = _get_loader(request)
    inference = _get_inference(request)
    try:
        meta = loader.validate_water_body_id(water_body_id)
        boundary = loader.get_boundary(water_body_id)
        existing_records = loader.get_anomaly_observations(water_body_id)
        patch_archive = loader.get_patch_archive(water_body_id)
    except Exception as exc:
        raise _handle_data_error(exc) from exc

    res = fetch_and_process_latest_scene(
        lake_id=meta.lake_id,
        lake_name=meta.lake_name,
        bbox=list(meta.bbox),
        boundary=boundary,
        existing_records=existing_records,
        patch_archive=patch_archive,
        inference_service=inference,
    )
    return FetchLatestResponse(
        updated=bool(res.get("updated", False)),
        status=str(res.get("status", "error")),
        latest_local_date=str(res.get("latest_local_date") or ""),
        message=str(res.get("message") or ""),
        obscured_date=res.get("obscured_date"),
        obscured_cloud_pct=res.get("obscured_cloud_pct"),
        record=res.get("record"),
        hotspots=[SpatialHotspot(**h) for h in (res.get("hotspots") or [])],
        patch_frame=res.get("patch_frame"),
        patch_bounds=res.get("patch_bounds"),
        patch_channels=list(res.get("patch_channels") or []),
        datasets_modified=False,
        disclaimer=SCIENTIFIC_DISCLAIMER,
    )


def _query_planetary_computer_newer_scenes(
    bbox: list[float],
    latest_local_date: str,
) -> list[dict[str, Any]]:
    """Query Microsoft Planetary Computer STAC API with strict 12s timeout (read-only)."""
    start_dt = datetime.strptime(latest_local_date, "%Y-%m-%d").date() + timedelta(days=1)
    end_dt = max(dt_date.today(), start_dt)
    stac_io = StacApiIO(timeout=STAC_TIMEOUT_SECONDS)
    catalog = pystac_client.Client.open(STAC_API_URL, stac_io=stac_io)
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{start_dt.isoformat()}/{end_dt.isoformat()}",
        query={"eo:cloud_cover": {"lt": STAC_MAX_CLOUD_COVER}},
        max_items=10,
    )
    scenes: list[dict[str, Any]] = []
    for item in search.items():
        scenes.append(
            {
                "scene_id": item.id,
                "datetime": item.datetime.isoformat() if item.datetime else None,
                "eo_cloud_cover": item.properties.get("eo:cloud_cover"),
            }
        )
    scenes.sort(key=lambda s: str(s.get("datetime") or ""), reverse=True)
    return scenes


@router.post("/water-bodies/{water_body_id}/refresh", response_model=RefreshResponse)
def refresh_water_body_availability(
    water_body_id: str,
    request: Request,
) -> RefreshResponse:
    """Check Planetary Computer STAC for newer Sentinel-2 L2A scenes without modifying data."""
    loader = _get_loader(request)
    try:
        meta = loader.validate_water_body_id(water_body_id)
        latest_obs = loader.get_latest_observation(water_body_id)
        latest_local_date = latest_obs["date"]
    except Exception as exc:
        raise _handle_data_error(exc) from exc

    try:
        scenes = _query_planetary_computer_newer_scenes(meta.bbox, latest_local_date)
        if scenes:
            latest_remote = str(scenes[0].get("datetime") or "")[:10] or None
            return RefreshResponse(
                water_body_id=meta.lake_id,
                lake_name=meta.lake_name,
                status="newer_data_available",
                latest_local_date=latest_local_date,
                latest_remote_date=latest_remote,
                newer_scene_count=len(scenes),
                candidate_scenes=scenes[:5],
                datasets_modified=False,
                message=(
                    f"Found {len(scenes)} Sentinel-2 L2A scene(s) with <{STAC_MAX_CLOUD_COVER}% "
                    f"tile cloud cover newer than {latest_local_date}. Local datasets were not modified."
                ),
                disclaimer=SCIENTIFIC_DISCLAIMER,
            )
        return RefreshResponse(
            water_body_id=meta.lake_id,
            lake_name=meta.lake_name,
            status="no_new_data",
            latest_local_date=latest_local_date,
            latest_remote_date=None,
            newer_scene_count=0,
            candidate_scenes=[],
            datasets_modified=False,
            message=(
                f"No Sentinel-2 L2A scenes with <{STAC_MAX_CLOUD_COVER}% tile cloud cover "
                f"found after {latest_local_date}."
            ),
            disclaimer=SCIENTIFIC_DISCLAIMER,
        )
    except Exception:
        return RefreshResponse(
            water_body_id=meta.lake_id,
            lake_name=meta.lake_name,
            status="unavailable",
            latest_local_date=latest_local_date,
            latest_remote_date=None,
            newer_scene_count=0,
            candidate_scenes=[],
            datasets_modified=False,
            message=(
                "Microsoft Planetary Computer STAC catalog is currently unreachable or timed out; "
                "continuing to serve verified local observations."
            ),
            disclaimer=SCIENTIFIC_DISCLAIMER,
        )
