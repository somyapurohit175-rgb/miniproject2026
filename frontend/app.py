"""AquaWatch Sentinel — Standalone Local Data Water Quality Monitoring Dashboard."""

from __future__ import annotations

from datetime import date, datetime
from html import escape
import math
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

# Support `streamlit run frontend/app.py` from repo root and `streamlit run app.py` from frontend/
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from frontend.charts import (
    PLOTLY_CONFIG,
    build_anomaly_benchmark_chart,
    build_gloria_scatter_chart,
    build_latency_size_chart,
    build_regression_comparison_chart,
    build_trend_chart,
)
from frontend.data_loader import (
    load_boundary_geometry,
    load_gloria_dataset,
    load_lake_hotspots,
    load_lake_registry,
    load_lake_timeseries,
    load_model_evaluation_artifacts,
    load_spatial_patch_layer,
    scan_artifact_inventory,
)
from frontend.exports import build_filtered_csv_bytes, build_inspection_pdf_bytes
from frontend.map_view import OVERLAY_OPTIONS, build_water_body_map
from frontend.risk_logic import (
    apply_model_and_thresholds,
    build_deterministic_incident_report,
)
from frontend.styles import (
    PALETTE,
    get_theme_css,
    render_12_kpi_cards,
    render_disclaimer,
    render_top_header,
    risk_colors,
)


def _resolve_root_dir() -> str:
    custom = os.getenv("AQUAWATCH_ROOT_DIR", "").strip()
    return str(Path(custom).resolve()) if custom else str(_REPO_ROOT)


def _parse_iso(date_str: str | None) -> date | None:
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _median_delta_pct(values: list[float | None], latest: float | None) -> float | None:
    latest_f = _finite_float(latest)
    if latest_f is None:
        return None
    clean = [f for f in (_finite_float(v) for v in values) if f is not None]
    if len(clean) < 2:
        return None
    med = float(pd.Series(clean).median())
    if not math.isfinite(med) or med == 0.0:
        return None
    return ((latest_f - med) / abs(med)) * 100.0


def _mean_or_none(values: list[float | int | None]) -> float | None:
    clean = [f for f in (_finite_float(v) for v in values) if f is not None]
    if not clean:
        return None
    return float(sum(clean) / len(clean))


def _init_state(lake_ids: list[str]) -> None:
    defaults: dict[str, Any] = {
        "active_lake_id": lake_ids[0],
        "sb_lake_search": "",
        "active_start_date": None,
        "active_end_date": None,
        "active_model": "CNN-LSTM (ONNX FP32)",
        "active_z_thresh": 2.0,
        "active_chla_thresh": 30.0,
        "active_tss_thresh": 50.0,
        "map_overlay": OVERLAY_OPTIONS[0],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _available_model_options(inventory: dict[str, dict[str, Any]], ts_sources: dict[str, bool]) -> list[str]:
    options: list[str] = []
    if ts_sources.get("sentinel_final_predictions") or inventory["cnn_lstm_fp32_onnx"]["exists"]:
        options.append("CNN-LSTM (ONNX FP32)")
    if ts_sources.get("sentinel_anomalies") or inventory["baseline_chla_pkl"]["exists"]:
        options.append("Baseline (RF + MAD Z-Score)")
    if not options:
        options.append("Baseline (RF + MAD Z-Score)")
    return options


def _render_missing_banner(title: str, missing_paths: list[str], extra_note: str = "") -> None:
    paths_html = "".join(f"<li><code>{escape(p)}</code></li>" for p in missing_paths)
    extra_html = f"<div style='margin-top:6px; color:#64748B;'>{escape(extra_note)}</div>" if extra_note else ""
    st.markdown(
        f"""
<div class="aw-notice aw-notice--warn">
  <strong>{escape(title)}</strong>
  <ul style="margin:6px 0 0 18px; padding:0;">{paths_html}</ul>
  {extra_html}
</div>
""",
        unsafe_allow_html=True,
    )


def _render_tab_overview_map(
    *,
    root_dir: str,
    water_body: dict[str, Any],
    boundary: dict[str, Any] | None,
    hotspots_by_date: dict[str, list[dict[str, Any]]] | None,
    filtered_rows: list[dict[str, Any]],
    overlay: str,
    inventory: dict[str, dict[str, Any]],
) -> None:
    latest_row = filtered_rows[-1] if filtered_rows else None
    obs_date = latest_row["date"] if latest_row else None

    if hotspots_by_date is None:
        active_hotspots: list[dict[str, Any]] | None = None
    elif obs_date and obs_date in hotspots_by_date:
        active_hotspots = hotspots_by_date[obs_date]
    elif hotspots_by_date:
        latest_hs_date = sorted(hotspots_by_date.keys())[-1]
        active_hotspots = hotspots_by_date[latest_hs_date] if obs_date is None else []
    else:
        active_hotspots = []

    patch_layer = None
    if obs_date and overlay in ("NDWI", "NDCI", "NDTI"):
        patch_layer = load_spatial_patch_layer(root_dir, water_body["lake_id"], obs_date, overlay)

    map_col, side_col = st.columns([0.65, 0.35], gap="medium")
    with map_col:
        fmap, spectral_notice = build_water_body_map(
            water_body=water_body,
            boundary=boundary,
            hotspots=active_hotspots,
            latest_row=latest_row,
            overlay=overlay,
            patch_layer=patch_layer,
        )
        if spectral_notice:
            st.markdown(f'<div class="aw-notice aw-notice--info">{escape(spectral_notice)}</div>', unsafe_allow_html=True)
        if boundary is None:
            st.markdown(
                f'<div class="aw-notice aw-notice--warn">Polygon boundary missing (<code>data/processed/lake_boundaries/{escape(water_body["lake_id"])}.geojson</code>). Displaying verified <code>SPEC.md</code> bounding box.</div>',
                unsafe_allow_html=True,
            )

        if fmap is None:
            st.error("Map unavailable: verified coordinates for this water body are missing or invalid.")
        else:
            st_folium(
                fmap,
                height=500,
                use_container_width=True,
                returned_objects=["last_object_clicked_popup"],
                key=f"aw_map_{water_body['lake_id']}_{overlay}_{obs_date or 'none'}",
            )

    with side_col:
        def _fmt(v: Any, d: int = 2, unit: str = "") -> str:
            num = _finite_float(v)
            return f"{num:.{d}f}{unit}" if num is not None else "Data unavailable"

        wpx = latest_row.get("water_pixel_count") if latest_row else None
        wpx_str = f"{int(wpx):,} px" if wpx is not None and _finite_float(wpx) is not None else "Data unavailable"

        st.markdown(
            f"""
<div class="aw-panel">
  <div class="aw-panel-title">Scene Telemetry</div>
  <div class="aw-kv-row"><span class="aw-kv-k">Observation Date</span><span class="aw-kv-v">{escape(obs_date or 'Data unavailable')}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Cloud Cover</span><span class="aw-kv-v">{_fmt(latest_row.get('cloud_cover') if latest_row else None, 1, '%')}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Valid Water Pixels</span><span class="aw-kv-v">{wpx_str}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Open Water / Veg</span><span class="aw-kv-v">{_fmt(latest_row.get('open_water_pct') if latest_row else None, 1, '%')} / {_fmt(latest_row.get('veg_cover_pct') if latest_row else None, 1, '%')}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">NDWI / NDCI / NDTI</span><span class="aw-kv-v">{_fmt(latest_row.get('NDWI_med') if latest_row else None, 3)} / {_fmt(latest_row.get('NDCI_med') if latest_row else None, 3)} / {_fmt(latest_row.get('NDTI_med') if latest_row else None, 3)}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Chl-a / TSS Est.</span><span class="aw-kv-v">{_fmt(latest_row.get('chla_est_ug_l') if latest_row else None, 1, ' &micro;g/L')} &middot; {_fmt(latest_row.get('tss_est_mg_l') if latest_row else None, 1, ' mg/L')}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Triggered Rule</span><span class="aw-kv-v">{escape(str((latest_row or {}).get('risk_rule_triggered') or 'Data unavailable'))}</span></div>
</div>
""",
            unsafe_allow_html=True,
        )
        if latest_row is None:
            _render_missing_banner(
                "Scene telemetry unavailable",
                [
                    "data/processed/sentinel_anomalies.csv",
                    "data/processed/sentinel_final_predictions.csv",
                ],
                "Processed Sentinel-2 scene summaries are not present in this branch.",
            )

        st.markdown('<div class="aw-panel-title" style="margin-top:8px;">Ranked Hotspots</div>', unsafe_allow_html=True)
        if active_hotspots is None:
            _render_missing_banner(
                "Hotspot dataset missing",
                ["data/processed/spatial_hotspots.json"],
            )
        elif not active_hotspots:
            st.markdown(
                '<div class="aw-notice aw-notice--ok">No spatial hotspot clusters exceeded the historical baseline for this observation date.</div>',
                unsafe_allow_html=True,
            )
        else:
            sorted_hs = sorted(active_hotspots, key=lambda h: _finite_float(h.get("severity_score")) or 0.0, reverse=True)
            for idx, hs in enumerate(sorted_hs, start=1):
                sev = _finite_float(hs.get("severity_score")) or 0.0
                tier = "HIGH" if sev >= 0.70 else ("MEDIUM" if sev >= 0.40 else "LOW")
                fg, bg = risk_colors(tier)
                sig = str(hs.get("dominant_signal") or "unknown").replace("_", " ")
                lat_str = _fmt(hs.get("lat"), 5, " N")
                lon_str = _fmt(hs.get("lon"), 5, " E")
                px_cnt = int(_finite_float(hs.get("pixel_count")) or 0)
                st.markdown(
                    f"""
<div class="aw-hotspot-card" style="border-left-color:{fg};">
  <div style="display:flex; justify-content:space-between; align-items:center;">
    <span style="font-family:'JetBrains Mono',monospace; font-size:12px; font-weight:600;">#{idx} {escape(str(hs.get('hotspot_id') or ''))}</span>
    <span style="color:{fg}; background:{bg}; font-size:11px; font-weight:700; padding:2px 7px; border-radius:6px;">{tier} &middot; {sev:.2f}</span>
  </div>
  <div style="font-family:'JetBrains Mono',monospace; font-size:11.5px; color:#475569; margin-top:4px;">
    {lat_str}, {lon_str} &middot; {px_cnt} px &middot; {escape(sig)}
  </div>
</div>
""",
                    unsafe_allow_html=True,
                )

    with st.expander("Discovered Local Data & Model Artifacts Inventory", expanded=False):
        inv_rows = [
            {
                "Artifact": v["name"],
                "Path": v["rel_path"],
                "Status": "Loaded" if v["exists"] else "Missing",
                "Size (KB)": v["size_kb"] if v["exists"] else None,
            }
            for v in inventory.values()
        ]
        st.dataframe(pd.DataFrame(inv_rows), width="stretch", hide_index=True)


def _render_tab_trends_anomalies(
    *,
    filtered_rows: list[dict[str, Any]],
    chla_thresh: float,
    tss_thresh: float,
    z_thresh: float,
    model_choice: str,
) -> None:
    if not filtered_rows:
        _render_missing_banner(
            "Sentinel-2 time-series data unavailable",
            ["data/processed/sentinel_anomalies.csv", "data/processed/sentinel_final_predictions.csv"],
            "Once processed Sentinel-2 CSV artifacts exist in data/processed/ (or widen date range if loaded), all six trend charts and the anomaly table render automatically.",
        )
        return

    df = pd.DataFrame(filtered_rows)
    if len(df) < 3:
        st.markdown(
            '<div class="aw-notice aw-notice--warn">Fewer than 3 observations fall inside the selected window. Broaden the date filter for rolling baseline bands.</div>',
            unsafe_allow_html=True,
        )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(
            build_trend_chart(
                df,
                col="chla_est_ug_l",
                title=f"Chlorophyll-a Historical Trend ({model_choice})",
                y_title="Chl-a (ug/L)",
                line_color=PALETTE["series_chla"],
                band_rgba="rgba(16, 185, 129, 0.14)",
                threshold_val=chla_thresh,
                threshold_label=f"Chl-a Cutoff: {chla_thresh:.1f}",
                show_rangeslider=True,
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    with c2:
        st.plotly_chart(
            build_trend_chart(
                df,
                col="tss_est_mg_l",
                title=f"Total Suspended Solids Historical Trend ({model_choice})",
                y_title="TSS (mg/L)",
                line_color=PALETTE["series_tss"],
                band_rgba="rgba(217, 119, 6, 0.14)",
                threshold_val=tss_thresh,
                threshold_label=f"TSS Cutoff: {tss_thresh:.1f}",
                show_rangeslider=True,
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        st.plotly_chart(
            build_trend_chart(
                df,
                col="NDWI_med",
                title="NDWI Water-Extent Trend",
                y_title="NDWI",
                line_color=PALETTE["series_ndwi"],
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    with c4:
        st.plotly_chart(
            build_trend_chart(
                df,
                col="NDCI_med",
                title="NDCI Chlorophyll Index Trend",
                y_title="NDCI",
                line_color=PALETTE["series_ndci"],
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )

    c5, c6 = st.columns(2, gap="medium")
    with c5:
        st.plotly_chart(
            build_trend_chart(
                df,
                col="NDTI_med",
                title="NDTI Turbidity Index Trend",
                y_title="NDTI",
                line_color=PALETTE["series_ndti"],
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    with c6:
        st.plotly_chart(
            build_trend_chart(
                df,
                col="anomaly_score",
                title="Anomaly Z-Score / Residual Score",
                y_title="Z-Score",
                line_color=PALETTE["series_anom"],
                threshold_val=z_thresh,
                threshold_label=f"Z Cutoff: {z_thresh:.1f}",
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )

    st.markdown('<div class="aw-panel-title">Anomaly &amp; Screening Event Log</div>', unsafe_allow_html=True)
    anom_rows = [r for r in filtered_rows if r.get("is_anomaly")]
    if not anom_rows:
        st.markdown(
            '<div class="aw-notice aw-notice--ok">No observations exceeded the active Z-score threshold in the selected window. Showing full chronological log below.</div>',
            unsafe_allow_html=True,
        )
        display_rows = list(reversed(filtered_rows))
    else:
        display_rows = list(reversed(anom_rows))

    table_data = []
    for r in display_rows:
        table_data.append(
            {
                "Observation Date": r.get("date"),
                "Chl-a (µg/L)": round(float(r["chla_est_ug_l"]), 2) if r.get("chla_est_ug_l") is not None else None,
                "TSS (mg/L)": round(float(r["tss_est_mg_l"]), 2) if r.get("tss_est_mg_l") is not None else None,
                "Anomaly Z-Score": round(float(r["anomaly_score"]), 3) if r.get("anomaly_score") is not None else None,
                "Risk Score": round(float(r["risk_score"]), 1) if r.get("risk_score") is not None else None,
                "Risk Level": r.get("risk_level") or "Unavailable",
                "Triggered Rule": r.get("risk_rule_triggered") or "Unavailable",
            }
        )
    st.dataframe(pd.DataFrame(table_data), width="stretch", hide_index=True)


def _render_tab_incident_report(
    *,
    water_body: dict[str, Any],
    filtered_rows: list[dict[str, Any]],
    hotspots_by_date: dict[str, list[dict[str, Any]]] | None,
    model_choice: str,
) -> None:
    if not filtered_rows:
        _render_missing_banner(
            "Incident report & exports unavailable",
            ["data/processed/sentinel_anomalies.csv", "data/processed/sentinel_final_predictions.csv"],
            "Cannot generate an incident report or CSV/PDF export without processed Sentinel-2 observations in the selected date window.",
        )
        return

    latest_row = filtered_rows[-1]
    obs_date = latest_row["date"]
    hs_for_date = (hotspots_by_date or {}).get(obs_date, []) if hotspots_by_date is not None else None
    report = build_deterministic_incident_report(
        water_body=water_body,
        latest_row=latest_row,
        hotspots=hs_for_date,
    )
    if report is None:
        st.info("Data unavailable for incident reporting.")
        return

    left_col, right_col = st.columns([0.48, 0.52], gap="medium")
    with left_col:
        fg, bg = risk_colors(report.get("risk_level"))
        score_str = f"{report['risk_score']:.2f}" if report.get("risk_score") is not None else "Unavailable"
        proxies = report["proxy_estimates"]

        def _fmt(v: Any, d: int = 2) -> str:
            return f"{float(v):.{d}f}" if v is not None else "Unavailable"

        st.markdown('<div class="aw-panel-title">Deterministic Risk Breakdown</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
<table class="aw-table">
  <thead><tr><th>Assessment Field</th><th style="text-align:right;">Value</th></tr></thead>
  <tbody>
    <tr><td>Overall Risk Level</td><td style="text-align:right;"><span class="aw-risk-tag" style="color:{fg}; background:{bg};">{escape(str(report['risk_level']))}</span></td></tr>
    <tr><td>Risk Score (0–100)</td><td class="num">{score_str}</td></tr>
    <tr><td>Primary Rule Triggered</td><td class="num">{escape(str(report.get('risk_rule_triggered') or 'Unavailable'))}</td></tr>
    <tr><td>All Triggered Rules</td><td class="num">{escape(', '.join(report.get('triggered_rules') or []))}</td></tr>
    <tr><td>Anomaly Z-Score</td><td class="num">{_fmt(latest_row.get('anomaly_score'), 3)}</td></tr>
    <tr><td>Hotspot Clusters</td><td class="num">{len(hs_for_date) if hs_for_date is not None else 'Unavailable'}</td></tr>
    <tr><td>Estimated Chl-a / TSS</td><td class="num">{_fmt(proxies.get('chla_est_ug_l'), 2)} &micro;g/L &middot; {_fmt(proxies.get('tss_est_mg_l'), 2)} mg/L</td></tr>
    <tr><td>NDWI / NDCI / NDTI</td><td class="num">{_fmt(proxies.get('NDWI_med'), 3)} / {_fmt(proxies.get('NDCI_med'), 3)} / {_fmt(proxies.get('NDTI_med'), 3)}</td></tr>
  </tbody>
</table>
""",
            unsafe_allow_html=True,
        )

    with right_col:
        st.markdown('<div class="aw-panel-title">Rule-Verified Screening Assessment</div>', unsafe_allow_html=True)
        obs_bullets = "".join(f"<li>{escape(str(item))}</li>" for item in report["supporting_observations"])
        st.markdown(
            f"""
<div class="aw-panel" style="border-left: 4px solid #0284C7;">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
    <strong style="font-size:15px;">{escape(str(report['event_type']).replace('_', ' ').title())}</strong>
    <span class="aw-pill">Provenance: Deterministic Local Rule Engine (LLM Unavailable Offline)</span>
  </div>
  <div style="font-size:12px; font-weight:600; color:#64748B; text-transform:uppercase;">Affected Locations</div>
  <p style="margin:3px 0 10px 0; font-size:13.5px;">{escape(str(report['affected_location']))}</p>
  <div style="font-size:12px; font-weight:600; color:#64748B; text-transform:uppercase;">Supporting Quantitative Observations</div>
  <ul style="margin:4px 0 10px 18px; padding:0; font-size:13.5px;">{obs_bullets}</ul>
  <div style="font-size:12px; font-weight:600; color:#64748B; text-transform:uppercase;">Recommended Field Inspection Action</div>
  <p style="margin:3px 0 0 0; font-size:13.5px; font-weight:600; color:#0284C7;">{escape(str(report['recommended_action']))}</p>
</div>
""",
            unsafe_allow_html=True,
        )

    with st.expander("Raw Validated Assessment JSON Viewer", expanded=False):
        st.json(report)

    st.markdown('<div class="aw-panel-title" style="margin-top:8px;">Export Screening Deliverables</div>', unsafe_allow_html=True)
    pdf_bytes = build_inspection_pdf_bytes(
        water_body=water_body,
        report=report,
        latest_row=latest_row,
        model_choice=model_choice,
    )
    csv_bytes = build_filtered_csv_bytes(filtered_rows)

    e1, e2, _ = st.columns([0.28, 0.28, 0.44])
    with e1:
        st.download_button(
            label="Download Inspection Report (.pdf)",
            data=pdf_bytes,
            file_name=f"{water_body['lake_id']}_{obs_date}_inspection_report.pdf",
            mime="application/pdf",
            width="stretch",
        )
    with e2:
        st.download_button(
            label="Download Monitoring Dataset (.csv)",
            data=csv_bytes,
            file_name=f"{water_body['lake_id']}_filtered_timeseries.csv",
            mime="text/csv",
            width="stretch",
        )


def _render_tab_model_evaluation(root_dir: str, gloria_data: dict[str, Any]) -> None:
    artifacts = load_model_evaluation_artifacts(root_dir)
    for err in artifacts.get("errors") or []:
        st.warning(err)
    for err in gloria_data.get("errors") or []:
        st.warning(err)

    metrics_cmp = artifacts.get("metrics_comparison")

    def _fmt_stat(val: Any, fmt: str = ".4f", suffix: str = "") -> str:
        num = _finite_float(val)
        return f"{format(num, fmt)}{suffix}" if num is not None else "Data unavailable"

    if metrics_cmp is None:
        _render_missing_banner(
            "Saved model evaluation artifacts not found",
            [
                "models/metrics_comparison.json",
                "models/baseline_metrics.json",
                "models/cnn_lstm_metrics.json",
                "models/onnx_benchmark_results.json",
            ],
            "Model regression, anomaly F1, and ONNX latency comparisons cannot be displayed because the models/ evaluation directory is absent on this branch.",
        )
    else:
        if metrics_cmp.get("scientific_note"):
            st.markdown(f'<div class="aw-notice aw-notice--info">{escape(str(metrics_cmp["scientific_note"]))}</div>', unsafe_allow_html=True)

        day2 = (metrics_cmp.get("day2_gloria_baselines") or {}).get("selected_models") or {}
        day3 = metrics_cmp.get("day3_cnn_lstm") or {}
        persist_rows = day3.get("persistence_baseline_same_32_test") or []
        anom_cmp = ((day3.get("anomaly_comparison") or {}).get("synthetic_benchmark_n64")) or {}
        deploy = metrics_cmp.get("deployment_inference_formats") or {}
        sizes = deploy.get("file_sizes") or {}
        b1 = (deploy.get("cpu_benchmarks") or {}).get("batch_1") or {}

        r2_log_val = _fmt_stat((day2.get("Chla") or {}).get("test", {}).get("r2_log"), ".4f")
        n_test = (day2.get("Chla") or {}).get("test", {}).get("n_test")
        cnn_r2_val = _fmt_stat((day3.get("test_metrics_n32") or {}).get("Chla", {}).get("r2_orig"), ".4f")
        best_f1_val = _fmt_stat((anom_cmp.get("day2_rolling_mad") or {}).get("F1"), ".4f")
        recall_num = _finite_float((anom_cmp.get("day2_rolling_mad") or {}).get("Recall"))
        recall_txt = f"{recall_num:.2%}" if recall_num is not None else "Unavailable"
        lat_val = _fmt_stat((b1.get("onnx_fp32") or {}).get("mean_ms"), ".3f", " ms")
        size_val = _fmt_stat((sizes.get("onnx_fp32") or {}).get("mb"), ".4f", " MB")

        # Summary cards for Model Evaluation
        st.markdown(
            f"""
<div class="aw-kpi-grid">
  <div class="aw-card"><div class="aw-card-accent" style="background:#10B981;"></div><div class="aw-card-label">Day 2 GLORIA Chl-a R&sup2; (log)</div><div class="aw-card-value">{r2_log_val}</div><div class="aw-card-desc">Held-out GLORIA n={escape(str(n_test if n_test is not None else 'N/A'))}</div></div>
  <div class="aw-card"><div class="aw-card-accent" style="background:#0284C7;"></div><div class="aw-card-label">Day 3 CNN-LSTM Chl-a R&sup2;</div><div class="aw-card-value">{cnn_r2_val}</div><div class="aw-card-desc">Sentinel-2 test n=32 vs Persistence</div></div>
  <div class="aw-card"><div class="aw-card-accent" style="background:#7C3AED;"></div><div class="aw-card-label">Best Anomaly F1 (n=64)</div><div class="aw-card-value">{best_f1_val}</div><div class="aw-card-desc">Day 2 Rolling MAD (Recall {recall_txt})</div></div>
  <div class="aw-card"><div class="aw-card-accent" style="background:#0D9488;"></div><div class="aw-card-label">ONNX FP32 Mean Latency</div><div class="aw-card-value">{lat_val}</div><div class="aw-card-desc">Size {size_val}</div></div>
</div>
""",
            unsafe_allow_html=True,
        )

        # Charts row
        ch1, ch2, ch3 = st.columns(3, gap="medium")
        with ch1:
            if persist_rows:
                st.plotly_chart(build_regression_comparison_chart(persist_rows), width="stretch", config=PLOTLY_CONFIG)
        with ch2:
            if anom_cmp.get("day2_rolling_mad") and anom_cmp.get("cnn_lstm_residual"):
                st.plotly_chart(
                    build_anomaly_benchmark_chart(anom_cmp["day2_rolling_mad"], anom_cmp["cnn_lstm_residual"]),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                )
        with ch3:
            if sizes and b1:
                st.plotly_chart(build_latency_size_chart(sizes, b1), width="stretch", config=PLOTLY_CONFIG)

        # Formatted tables
        t1, t2 = st.columns(2, gap="medium")
        with t1:
            st.markdown('<div class="aw-panel-title">Regression Metrics: Day 2 RF Baselines &amp; Day 3 CNN-LSTM</div>', unsafe_allow_html=True)
            reg_rows = []
            for name, info in day2.items():
                t = info.get("test") or {}
                reg_rows.append(
                    {
                        "Model / Target": f"Day 2 RF · {name}",
                        "Dataset": f"GLORIA (n={t.get('n_test')})",
                        "R²": round(float(t["r2_orig"]), 4) if t.get("r2_orig") is not None else None,
                        "MAE": round(float(t["mae_orig"]), 3) if t.get("mae_orig") is not None else None,
                        "RMSE": round(float(t["rmse_orig"]), 3) if t.get("rmse_orig") is not None else None,
                    }
                )
            for row in persist_rows:
                reg_rows.append(
                    {
                        "Model / Target": f"CNN-LSTM · {row['Target']}",
                        "Dataset": "Sentinel-2 Test (n=32)",
                        "R²": round(float(row["CNN_LSTM_R2"]), 4),
                        "MAE": round(float(row["CNN_LSTM_MAE"]), 3),
                        "RMSE": round(float(row["CNN_LSTM_RMSE"]), 3),
                    }
                )
            st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)

        with t2:
            st.markdown('<div class="aw-panel-title">ONNX Deployment Format Comparison (Batch=1 CPU)</div>', unsafe_allow_html=True)
            fmt_rows = []
            for label, key in [("PyTorch FP32", "pytorch_fp32"), ("ONNX FP32 (Selected)", "onnx_fp32"), ("ONNX INT8", "onnx_int8")]:
                sz = sizes.get(key) or {}
                lat = b1.get(key) or {}
                fmt_rows.append(
                    {
                        "Format": label,
                        "Size (MB)": round(float(sz["mb"]), 4) if sz.get("mb") is not None else None,
                        "Mean (ms)": round(float(lat["mean_ms"]), 3) if lat.get("mean_ms") is not None else None,
                        "Median (ms)": round(float(lat["median_ms"]), 3) if lat.get("median_ms") is not None else None,
                        "P95 (ms)": round(float(lat["p95_ms"]), 3) if lat.get("p95_ms") is not None else None,
                        "Throughput (/s)": round(float(lat["samples_per_sec"]), 1) if lat.get("samples_per_sec") is not None else None,
                    }
                )
            st.dataframe(pd.DataFrame(fmt_rows), width="stretch", hide_index=True)

        with st.expander("Dataset Provenance & Known Benchmark Limitations", expanded=False):
            for lim in metrics_cmp.get("limitations") or []:
                st.markdown(f"- {lim}")

    # Real GLORIA In-Situ Reference Dataset Explorer (available directly from data/raw/gloria/ or data/processed/gloria_cleaned.csv)
    st.markdown('<div class="aw-panel-title" style="margin-top:16px;">GLORIA In-Situ Calibration Dataset Reference</div>', unsafe_allow_html=True)
    if gloria_data.get("available") and gloria_data.get("df") is not None:
        gdf: pd.DataFrame = gloria_data["df"]
        st.markdown(
            f'<div class="aw-notice aw-notice--ok">Loaded <b>{len(gdf):,}</b> QC-passed GLORIA observations from <code>{escape(str(gloria_data["source"]))}</code>.</div>',
            unsafe_allow_html=True,
        )
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("QC-Passed Rows", f"{len(gdf):,}")
        g2.metric("Valid Chl-a Samples", f"{int(gdf['Chla_effective'].notna().sum()):,}" if "Chla_effective" in gdf.columns else "Unavailable")
        g3.metric("Valid TSS Samples", f"{int(gdf['TSS'].notna().sum()):,}" if "TSS" in gdf.columns else "Unavailable")
        g4.metric("Distinct Countries", f"{int(gdf['Country'].nunique()):,}" if "Country" in gdf.columns else "Unavailable")

        if {"Chla_effective", "TSS", "Site_name", "Country"}.issubset(gdf.columns):
            st.plotly_chart(build_gloria_scatter_chart(gdf), width="stretch", config=PLOTLY_CONFIG)

        preview_cols = [c for c in ("GLORIA_ID", "Site_name", "Country", "Date_Time_UTC", "Chla_effective", "TSS", "Turbidity", "NDWI", "NDCI", "NDTI") if c in gdf.columns]
        with st.expander("Inspect QC-Passed GLORIA Sample Table (Top 200 rows)", expanded=False):
            st.dataframe(gdf[preview_cols].head(200), width="stretch", hide_index=True)
    else:
        _render_missing_banner(
            "GLORIA calibration dataset missing",
            ["data/processed/gloria_cleaned.csv", "data/raw/gloria/GLORIA_meta_and_lab.csv"],
        )


def main() -> None:
    st.set_page_config(
        page_title="AquaWatch Sentinel · Water Quality Monitoring",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(get_theme_css(), unsafe_allow_html=True)

    root_dir = _resolve_root_dir()
    registry = load_lake_registry(root_dir)
    lake_ids = list(registry.keys())
    _init_state(lake_ids)

    inventory = scan_artifact_inventory(root_dir)
    gloria_data = load_gloria_dataset(root_dir)

    # Pre-inspect current lake timeseries for sidebar date bounds & model options
    cur_lake_id = st.session_state["active_lake_id"]
    if cur_lake_id not in registry:
        cur_lake_id = lake_ids[0]
        st.session_state["active_lake_id"] = cur_lake_id

    ts_bundle = load_lake_timeseries(root_dir, cur_lake_id)
    raw_records = ts_bundle["records"]
    model_options = _available_model_options(inventory, ts_bundle["sources"])
    if st.session_state["active_model"] not in model_options:
        st.session_state["active_model"] = model_options[0]

    avail_dates = [d for d in (_parse_iso(r["date"]) for r in raw_records) if d is not None]
    min_d = min(avail_dates) if avail_dates else date(2024, 6, 1)
    max_d = max(avail_dates) if avail_dates else date.today()

    if st.session_state["active_start_date"] is None or st.session_state["active_start_date"] < min_d or st.session_state["active_start_date"] > max_d:
        st.session_state["active_start_date"] = min_d
    if st.session_state["active_end_date"] is None or st.session_state["active_end_date"] > max_d or st.session_state["active_end_date"] < min_d:
        st.session_state["active_end_date"] = max_d

    # Sidebar Controls
    with st.sidebar:
        st.markdown(
            """
<div class="aw-sidebar-brand">
  <span class="aw-sidebar-badge">Standalone Local Mode</span>
  <div class="aw-sidebar-title">AquaWatch Sentinel</div>
  <div class="aw-sidebar-sub">Multi-Lake Screening &amp; Anomaly Analytics</div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="aw-sidebar-section">Water Body</div>', unsafe_allow_html=True)
        search_query = (
            st.text_input(
                "Search Water Body",
                placeholder="Search lake or city...",
                type="search",
                icon=":material/search:",
                key="sb_lake_search",
                label_visibility="collapsed",
            )
            or ""
        ).strip()

        if search_query:
            q_low = search_query.lower()
            matched_lakes = [
                lid
                for lid in lake_ids
                if q_low in lid.lower()
                or q_low in registry[lid]["lake_name"].lower()
                or q_low in registry[lid]["city"].lower()
                or q_low in registry[lid].get("role", "").lower()
            ]
        else:
            matched_lakes = lake_ids

        if matched_lakes:
            dropdown_lakes = matched_lakes
            if search_query:
                st.caption(f"Showing {len(dropdown_lakes)} of {len(lake_ids)} water bodies")
        else:
            dropdown_lakes = lake_ids
            st.caption("No matching water bodies; showing all sites.")

        if st.session_state.get("sb_lake_id") not in dropdown_lakes:
            st.session_state["sb_lake_id"] = dropdown_lakes[0]

        with st.form("aquawatch_controls_form", clear_on_submit=False):
            chosen_lake = st.selectbox(
                "Water Body",
                options=dropdown_lakes,
                format_func=lambda lid: f"{registry[lid]['lake_name']} ({registry[lid]['city']})",
                placeholder="Select a water body...",
                key="sb_lake_id",
                label_visibility="collapsed",
            )

            st.markdown('<div class="aw-sidebar-section">Observation Window</div>', unsafe_allow_html=True)
            st.session_state["sb_start_date"] = max(
                min_d, min(max_d, st.session_state.get("sb_start_date") or st.session_state["active_start_date"])
            )
            st.session_state["sb_end_date"] = max(
                min_d, min(max_d, st.session_state.get("sb_end_date") or st.session_state["active_end_date"])
            )
            d1, d2 = st.columns(2, gap="small")
            with d1:
                chosen_start = st.date_input("Start Date", min_value=min_d, max_value=max_d, key="sb_start_date")
            with d2:
                chosen_end = st.date_input("End Date", min_value=min_d, max_value=max_d, key="sb_end_date")

            st.markdown('<div class="aw-sidebar-section">Model Engine</div>', unsafe_allow_html=True)
            if st.session_state.get("sb_model") not in model_options:
                st.session_state["sb_model"] = st.session_state["active_model"]
            chosen_model = st.selectbox("Model", options=model_options, key="sb_model", label_visibility="collapsed")

            with st.expander("Screening Thresholds", expanded=True):
                if "sb_z_thresh" not in st.session_state:
                    st.session_state["sb_z_thresh"] = float(st.session_state["active_z_thresh"])
                if "sb_chla_thresh" not in st.session_state:
                    st.session_state["sb_chla_thresh"] = float(st.session_state["active_chla_thresh"])
                if "sb_tss_thresh" not in st.session_state:
                    st.session_state["sb_tss_thresh"] = float(st.session_state["active_tss_thresh"])

                chosen_z = st.slider("Anomaly Z-Score Threshold", 1.5, 3.5, step=0.1, key="sb_z_thresh")
                chosen_chla = st.slider("Chl-a Threshold (µg/L)", 10.0, 80.0, step=2.5, key="sb_chla_thresh")
                chosen_tss = st.slider("TSS Threshold (mg/L)", 15.0, 120.0, step=5.0, key="sb_tss_thresh")

            submitted = st.form_submit_button(
                "Run Analysis",
                type="primary",
                width="stretch",
                icon=":material/play_arrow:",
            )
            if submitted:
                if chosen_lake not in registry:
                    st.warning("Please select a valid water body.")
                elif chosen_start > chosen_end:
                    st.warning("Start date must not be after end date.")
                else:
                    lake_changed = chosen_lake != st.session_state["active_lake_id"]
                    st.session_state["active_lake_id"] = chosen_lake
                    st.session_state["active_model"] = chosen_model
                    st.session_state["active_z_thresh"] = float(chosen_z)
                    st.session_state["active_chla_thresh"] = float(chosen_chla)
                    st.session_state["active_tss_thresh"] = float(chosen_tss)
                    if lake_changed:
                        st.session_state["active_start_date"] = None
                        st.session_state["active_end_date"] = None
                        st.session_state.pop("sb_start_date", None)
                        st.session_state.pop("sb_end_date", None)
                        st.rerun()
                    else:
                        st.session_state["active_start_date"] = chosen_start
                        st.session_state["active_end_date"] = chosen_end

        st.markdown('<div class="aw-sidebar-section">Map Overlay</div>', unsafe_allow_html=True)
        st.radio("Map Overlay", options=OVERLAY_OPTIONS, key="map_overlay", label_visibility="collapsed")

        st.markdown(
            """
<div class="aw-sidebar-note">
  <b>Live Satellite Fetch:</b> Unavailable in standalone local mode (no FastAPI/STAC ingestion worker). All analytics operate directly on local <code>data/</code> &amp; <code>models/</code> artifacts.
</div>
""",
            unsafe_allow_html=True,
        )

    # Active Lake Data Assembly
    active_id = st.session_state["active_lake_id"]
    water_body = registry[active_id]
    ts_bundle = load_lake_timeseries(root_dir, active_id)
    hotspots_by_date = load_lake_hotspots(root_dir, active_id)
    boundary = load_boundary_geometry(root_dir, active_id)

    for err in ts_bundle.get("errors") or []:
        st.warning(err)

    enriched_all = apply_model_and_thresholds(
        ts_bundle["records"],
        hotspots_by_date=hotspots_by_date,
        model_choice=st.session_state["active_model"],
        z_threshold=float(st.session_state["active_z_thresh"]),
        chla_threshold=float(st.session_state["active_chla_thresh"]),
        tss_threshold=float(st.session_state["active_tss_thresh"]),
    )

    s_iso = st.session_state["active_start_date"].isoformat()
    e_iso = st.session_state["active_end_date"].isoformat()
    filtered_rows = [r for r in enriched_all if s_iso <= r["date"] <= e_iso]
    latest_row = filtered_rows[-1] if filtered_rows else None

    # Data completeness status
    has_sentinel = len(filtered_rows) > 0
    has_hotspots = hotspots_by_date is not None
    data_complete = has_sentinel and has_hotspots and boundary is not None
    status_label = (
        f"Local Archive Ready ({len(filtered_rows)} scenes)"
        if data_complete
        else ("Partial Local Data — Processed Artifacts Missing" if not has_sentinel else "Partial Local Data (Some Artifacts Missing)")
    )

    # Top Header + Disclaimer
    st.markdown(
        render_top_header(
            lake_name=water_body["lake_name"],
            city=water_body["city"],
            role=water_body.get("role", "Monitored Water Body"),
            latest_date=latest_row["date"] if latest_row else None,
            data_status_text=status_label,
            data_complete=data_complete,
        ),
        unsafe_allow_html=True,
    )
    st.markdown(render_disclaimer(), unsafe_allow_html=True)

    # Compute 12 KPI Card Metrics strictly from loaded data
    if latest_row and hotspots_by_date is not None:
        latest_hs = hotspots_by_date.get(latest_row["date"], [])
        high_sev_cnt = sum(1 for h in latest_hs if float(h.get("severity_score") or 0.0) >= 0.70)
        tot_hs_cnt = len(latest_hs)
    else:
        high_sev_cnt = None
        tot_hs_cnt = None

    chla_latest = latest_row.get("chla_est_ug_l") if latest_row else None
    tss_latest = latest_row.get("tss_est_mg_l") if latest_row else None
    chla_delta = _median_delta_pct([r.get("chla_est_ug_l") for r in filtered_rows], chla_latest)
    tss_delta = _median_delta_pct([r.get("tss_est_mg_l") for r in filtered_rows], tss_latest)
    anom_count = sum(1 for r in filtered_rows if r.get("is_anomaly")) if filtered_rows else None

    st.markdown(
        render_12_kpi_cards(
            risk_level=latest_row.get("risk_level") if latest_row else None,
            risk_score=latest_row.get("risk_score") if latest_row else None,
            risk_rule=latest_row.get("risk_rule_triggered") if latest_row else None,
            chla_latest=chla_latest,
            chla_delta=chla_delta,
            tss_latest=tss_latest,
            tss_delta=tss_delta,
            anomaly_count=anom_count,
            total_passes=len(filtered_rows),
            high_sev_hotspots=high_sev_cnt,
            total_hotspots=tot_hs_cnt,
            latest_date=latest_row["date"] if latest_row else None,
            cloud_cover=latest_row.get("cloud_cover") if latest_row else None,
            avg_ndwi=_mean_or_none([r.get("NDWI_med") for r in filtered_rows]),
            avg_ndci=_mean_or_none([r.get("NDCI_med") for r in filtered_rows]),
            avg_ndti=_mean_or_none([r.get("NDTI_med") for r in filtered_rows]),
            valid_water_px=latest_row.get("water_pixel_count") if latest_row else None,
            mean_water_px=_mean_or_none([r.get("water_pixel_count") for r in filtered_rows]),
        ),
        unsafe_allow_html=True,
    )

    # Four Main Dashboard Sections
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Overview / Map & Hotspots",
            "2. Trends & Anomalies",
            "3. Incident Report & Exports",
            "4. Model Evaluation",
        ]
    )

    with tab1:
        _render_tab_overview_map(
            root_dir=root_dir,
            water_body=water_body,
            boundary=boundary,
            hotspots_by_date=hotspots_by_date,
            filtered_rows=filtered_rows,
            overlay=str(st.session_state["map_overlay"]),
            inventory=inventory,
        )

    with tab2:
        _render_tab_trends_anomalies(
            filtered_rows=filtered_rows,
            chla_thresh=float(st.session_state["active_chla_thresh"]),
            tss_thresh=float(st.session_state["active_tss_thresh"]),
            z_thresh=float(st.session_state["active_z_thresh"]),
            model_choice=str(st.session_state["active_model"]),
        )

    with tab3:
        _render_tab_incident_report(
            water_body=water_body,
            filtered_rows=filtered_rows,
            hotspots_by_date=hotspots_by_date,
            model_choice=str(st.session_state["active_model"]),
        )

    with tab4:
        _render_tab_model_evaluation(root_dir=root_dir, gloria_data=gloria_data)


if __name__ == "__main__":
    main()
