"""AquaWatch Sentinel — Interactive Satellite Water-Quality Screening Dashboard."""

from __future__ import annotations

from datetime import date, datetime
from html import escape
import math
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

from frontend.api_client import (
    BackendAPIError,
    fetch_evaluation,
    fetch_gloria,
    fetch_health,
    fetch_hotspots,
    fetch_observations,
    fetch_patch_layer,
    fetch_water_bodies,
    get_api_base_url,
    post_fetch_latest_scene,
    post_report,
)
from frontend.charts import (
    PLOTLY_CONFIG,
    build_anomaly_benchmark_chart,
    build_gloria_scatter_chart,
    build_latency_size_chart,
    build_regression_comparison_chart,
    build_trend_chart,
)
from frontend.data_loader import (
    extract_patch_layer_from_frame,
    normalize_overlay_layer_key,
    search_sites,
)
from frontend.exports import build_filtered_csv_bytes, build_inspection_pdf_bytes
from frontend.map_view import OVERLAY_OPTIONS, build_water_body_map
from frontend.risk_logic import apply_model_and_thresholds, build_incident_report
from frontend.styles import (
    PALETTE,
    get_theme_css,
    render_12_kpi_cards,
    render_disclaimer,
    render_top_header,
    risk_colors,
)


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


def _merge_live_record(
    site_id: str,
    api_records: list[dict[str, Any]],
    *,
    model_choice: str,
    z_thresh: float,
    chla_thresh: float,
    tss_thresh: float,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Merge any session-fetched live scene on top of backend API records."""
    live_store: dict[str, dict[str, Any]] = st.session_state.get("live_fetched_data") or {}
    live_entry = live_store.get(site_id)
    records = [dict(r) for r in api_records]
    if not live_entry:
        return records, None

    live_rec = live_entry.get("record")
    if not isinstance(live_rec, dict) or not live_rec.get("date"):
        return records, None

    live_date = str(live_rec["date"])
    live_hs = list(live_entry.get("hotspots") or [])
    enriched_live = apply_model_and_thresholds(
        [live_rec],
        hotspots_by_date={live_date: live_hs},
        model_choice=model_choice,
        z_threshold=z_thresh,
        chla_threshold=chla_thresh,
        tss_threshold=tss_thresh,
    )[0]
    enriched_live["hotspots"] = live_hs

    by_date = {r["date"]: r for r in records}
    by_date[live_date] = enriched_live
    merged = [by_date[d] for d in sorted(by_date)]
    return merged, live_entry


def _init_state(api_url: str, site_ids: list[str]) -> None:
    default_site = site_ids[0]
    obs_resp = fetch_observations(api_url, default_site)
    min_d = _parse_iso(obs_resp.get("archive_min_date")) or date(2024, 6, 1)
    max_d = _parse_iso(obs_resp.get("archive_max_date")) or date.today()
    model_opts = list(obs_resp.get("available_models") or [])
    default_model = model_opts[0] if model_opts else "Unavailable (Missing Model Artifacts)"

    defaults: dict[str, Any] = {
        "committed_site_id": default_site,
        "selected_site_id": default_site,
        "committed_start_date": min_d,
        "committed_end_date": max_d,
        "committed_model": default_model,
        "committed_z_thresh": 2.0,
        "committed_chla_thresh": 30.0,
        "committed_tss_thresh": 50.0,
        "sb_site_search": "",
        "sb_site_dropdown": default_site,
        "sb_start_date": min_d,
        "sb_end_date": max_d,
        "sb_model_select": default_model,
        "sb_z_slider": 2.0,
        "sb_chla_slider": 30.0,
        "sb_tss_slider": 50.0,
        "map_overlay": OVERLAY_OPTIONS[0],
        "live_fetched_data": {},
        "selected_hotspot_id": None,
        "fetch_notice": None,
        "analysis_notice": None,
        "report_cache": {},
        "backend_retry_token": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _commit_site_switch(api_url: str, new_site_id: str) -> None:
    """Switch committed site cleanly via FastAPI archive bounds."""
    obs_resp = fetch_observations(api_url, new_site_id)
    min_d = _parse_iso(obs_resp.get("archive_min_date")) or date(2024, 6, 1)
    max_d = _parse_iso(obs_resp.get("archive_max_date")) or date.today()
    model_opts = list(obs_resp.get("available_models") or [])
    cur_model = st.session_state.get("committed_model")
    next_model = cur_model if cur_model in model_opts else (model_opts[0] if model_opts else "Unavailable")

    st.session_state["committed_site_id"] = new_site_id
    st.session_state["selected_site_id"] = new_site_id
    st.session_state["sb_site_dropdown"] = new_site_id
    st.session_state["committed_start_date"] = min_d
    st.session_state["committed_end_date"] = max_d
    st.session_state["sb_start_date"] = min_d
    st.session_state["sb_end_date"] = max_d
    st.session_state["committed_model"] = next_model
    st.session_state["sb_model_select"] = next_model
    st.session_state["selected_hotspot_id"] = None
    st.session_state["analysis_notice"] = None
    st.session_state["fetch_notice"] = None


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


def _match_clicked_hotspot(
    popup_val: Any,
    hotspots: list[dict[str, Any]] | None,
) -> str | None:
    if not popup_val or not hotspots:
        return None
    popup_str = str(popup_val)
    for hs in hotspots:
        hid = str(hs.get("hotspot_id") or "")
        if hid and hid in popup_str:
            return hid
    return None


def _render_tab_overview_map(
    *,
    api_url: str,
    water_body: dict[str, Any],
    boundary: dict[str, Any] | None,
    active_hotspots: list[dict[str, Any]] | None,
    hotspots_error: str | None,
    filtered_rows: list[dict[str, Any]],
    overlay: str,
    live_entry: dict[str, Any] | None,
) -> None:
    latest_row = filtered_rows[-1] if filtered_rows else None
    obs_date = latest_row["date"] if latest_row else None
    lake_id = str(water_body["lake_id"])

    layer_key = normalize_overlay_layer_key(overlay)
    patch_layer = None
    patch_error: str | None = None
    if obs_date and layer_key in ("NDWI", "NDCI", "NDTI"):
        if (
            live_entry
            and isinstance(live_entry.get("record"), dict)
            and live_entry["record"].get("date") == obs_date
            and live_entry.get("patch_frame") is not None
        ):
            patch_layer = extract_patch_layer_from_frame(
                live_entry["patch_frame"],
                live_entry["patch_channels"],
                live_entry["patch_bounds"],
                obs_date,
                overlay,
            )
        else:
            try:
                patch_layer = fetch_patch_layer(api_url, lake_id, obs_date, layer_key)
            except BackendAPIError as exc:
                patch_error = exc.detail

    if water_body.get("pipeline_limitation"):
        st.markdown(
            f'<div class="aw-notice aw-notice--info"><strong>River Stretch Note:</strong> {escape(str(water_body["pipeline_limitation"]))}</div>',
            unsafe_allow_html=True,
        )

    if latest_row and latest_row.get("risk_explanation"):
        st.markdown(
            f'<div class="aw-notice aw-notice--info"><strong>Why Overall Risk is {escape(str(latest_row.get("risk_level") or "LOW"))}:</strong> {escape(str(latest_row["risk_explanation"]))}</div>',
            unsafe_allow_html=True,
        )

    map_col, side_col = st.columns([0.66, 0.34], gap="medium")
    with map_col:
        if patch_error:
            st.error(f"Failed to load {layer_key} raster overlay from backend: {patch_error}")

        fmap, spectral_notice = build_water_body_map(
            water_body=water_body,
            boundary=boundary,
            hotspots=active_hotspots,
            latest_row=latest_row,
            overlay=overlay,
            patch_layer=patch_layer,
        )
        if spectral_notice and not patch_error:
            st.markdown(f'<div class="aw-notice aw-notice--info">{escape(spectral_notice)}</div>', unsafe_allow_html=True)
        if boundary is None:
            st.markdown(
                f'<div class="aw-notice aw-notice--warn">Polygon boundary missing from backend for <code>{escape(lake_id)}</code>. Displaying verified <code>SPEC.md</code> bounding box.</div>',
                unsafe_allow_html=True,
            )

        if fmap is None:
            st.error("Map unavailable: verified coordinates for this site are missing or invalid.")
        else:
            map_state = st_folium(
                fmap,
                width=None,
                height=500,
                use_container_width=True,
                returned_objects=["last_object_clicked_popup"],
                key=f"aw_map_{lake_id}_{layer_key}_{obs_date or 'none'}",
            )
            clicked_id = _match_clicked_hotspot(
                (map_state or {}).get("last_object_clicked_popup"),
                active_hotspots,
            )
            if clicked_id:
                st.session_state["selected_hotspot_id"] = clicked_id

    with side_col:
        def _fmt(v: Any, d: int = 2, unit: str = "") -> str:
            num = _finite_float(v)
            return f"{num:.{d}f}{unit}" if num is not None else "Data unavailable"

        wpx = latest_row.get("water_pixel_count") if latest_row else None
        wpx_str = f"{int(wpx):,} px" if wpx is not None and _finite_float(wpx) is not None else "Data unavailable"

        st.markdown(
            f"""
<div class="aw-panel">
  <div class="aw-panel-title">Scene Telemetry &middot; {escape(water_body['lake_name'])}</div>
  <div class="aw-kv-row"><span class="aw-kv-k">Observation Date</span><span class="aw-kv-v">{escape(obs_date or 'Data unavailable')}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Cloud Cover</span><span class="aw-kv-v">{_fmt(latest_row.get('cloud_cover') if latest_row else None, 1, '%')}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Valid Water Pixels</span><span class="aw-kv-v">{wpx_str}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Open Water / Veg</span><span class="aw-kv-v">{_fmt(latest_row.get('open_water_pct') if latest_row else None, 1, '%')} / {_fmt(latest_row.get('veg_cover_pct') if latest_row else None, 1, '%')}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">NDWI / NDCI / NDTI (Obs)</span><span class="aw-kv-v">{_fmt(latest_row.get('NDWI_med') if latest_row else None, 3)} / {_fmt(latest_row.get('NDCI_med') if latest_row else None, 3)} / {_fmt(latest_row.get('NDTI_med') if latest_row else None, 3)}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Chl-a / TSS Est.</span><span class="aw-kv-v">{_fmt(latest_row.get('chla_est_ug_l') if latest_row else None, 1, ' &micro;g/L')} &middot; {_fmt(latest_row.get('tss_est_mg_l') if latest_row else None, 1, ' mg/L')}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Anomaly Z-Score</span><span class="aw-kv-v">{_fmt(latest_row.get('anomaly_score') if latest_row else None, 3)}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Triggered Rule</span><span class="aw-kv-v">{escape(str((latest_row or {}).get('risk_rule_triggered') or 'Data unavailable'))}</span></div>
</div>
""",
            unsafe_allow_html=True,
        )
        if latest_row is None:
            _render_missing_banner(
                f"No observations in selected window for {water_body['lake_name']}",
                ["Adjust the date filter in the sidebar and click Run Analysis."],
            )

        st.markdown('<div class="aw-panel-title" style="margin-top:8px;">Ranked Hotspots</div>', unsafe_allow_html=True)
        if hotspots_error:
            st.error(f"Hotspots API request failed: {hotspots_error}")
        elif active_hotspots is None:
            _render_missing_banner(
                "Hotspot dataset unavailable",
                ["data/processed/spatial_hotspots.json"],
            )
        elif not active_hotspots:
            st.markdown(
                '<div class="aw-notice aw-notice--ok">No spatial hotspot clusters exceeded the historical baseline for this observation date.</div>',
                unsafe_allow_html=True,
            )
        else:
            sorted_hs = sorted(active_hotspots, key=lambda h: _finite_float(h.get("severity_score")) or 0.0, reverse=True)
            selected_hid = st.session_state.get("selected_hotspot_id")
            if selected_hid and all(h.get("hotspot_id") != selected_hid for h in sorted_hs):
                selected_hid = None

            for idx, hs in enumerate(sorted_hs, start=1):
                hid = str(hs.get("hotspot_id") or "")
                sev = _finite_float(hs.get("severity_score")) or 0.0
                tier = "HIGH" if sev >= 0.70 else ("MEDIUM" if sev >= 0.40 else "LOW")
                fg, bg = risk_colors(tier)
                sig = str(hs.get("dominant_signal") or "unknown").replace("_", " ")
                lat_str = _fmt(hs.get("lat"), 5, " N")
                lon_str = _fmt(hs.get("lon"), 5, " E")
                px_cnt = int(_finite_float(hs.get("pixel_count")) or 0)
                is_sel = hid == selected_hid
                sel_style = "box-shadow: 0 0 0 2px rgba(2, 132, 199, 0.35);" if is_sel else ""
                st.markdown(
                    f"""
<div class="aw-hotspot-card" style="border-left-color:{fg}; {sel_style}">
  <div style="display:flex; justify-content:space-between; align-items:center;">
    <span style="font-family:'JetBrains Mono',monospace; font-size:12px; font-weight:600;">#{idx} {escape(hid)}</span>
    <span style="color:{fg}; background:{bg}; font-size:11px; font-weight:700; padding:2px 7px; border-radius:6px;">{tier} &middot; {sev:.2f}</span>
  </div>
  <div style="font-family:'JetBrains Mono',monospace; font-size:11.5px; color:#475569; margin-top:4px;">
    {lat_str}, {lon_str} &middot; {px_cnt} px &middot; {escape(sig)}
  </div>
</div>
""",
                    unsafe_allow_html=True,
                )
                if st.button(
                    f"Inspect #{idx}",
                    key=f"inspect_hs_{lake_id}_{obs_date}_{hid}",
                    width="stretch",
                ):
                    st.session_state["selected_hotspot_id"] = hid
                    selected_hid = hid

            if selected_hid:
                sel_hs = next((h for h in sorted_hs if h.get("hotspot_id") == selected_hid), None)
                if sel_hs:
                    rule_txt = str((latest_row or {}).get("risk_rule_triggered") or "Unavailable")
                    expl_txt = (latest_row or {}).get("risk_explanation") or (
                        ((latest_row or {}).get("supporting_evidence") or ["No additional notes."])[0]
                    )
                    st.markdown(
                        f"""
<div class="aw-panel" style="border-left:4px solid #0284C7; margin-top:6px;">
  <div class="aw-panel-title" style="font-size:13.5px;">Selected Hotspot Details &middot; {escape(str(sel_hs.get('hotspot_id')))}</div>
  <div class="aw-kv-row"><span class="aw-kv-k">Coordinates</span><span class="aw-kv-v">{_fmt(sel_hs.get('lat'), 5)} N, {_fmt(sel_hs.get('lon'), 5)} E</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Severity Score</span><span class="aw-kv-v">{_fmt(sel_hs.get('severity_score'), 3)} ({int(_finite_float(sel_hs.get('pixel_count')) or 0)} px)</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Peak NDCI / NDTI</span><span class="aw-kv-v">{_fmt(sel_hs.get('peak_ndci'), 4)} / {_fmt(sel_hs.get('peak_ndti'), 4)}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Scene NDWI / NDCI / NDTI</span><span class="aw-kv-v">{_fmt((latest_row or {}).get('NDWI_med'), 3)} / {_fmt((latest_row or {}).get('NDCI_med'), 3)} / {_fmt((latest_row or {}).get('NDTI_med'), 3)}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Est. Chl-a / TSS</span><span class="aw-kv-v">{_fmt((latest_row or {}).get('chla_est_ug_l'), 1, ' &micro;g/L')} &middot; {_fmt((latest_row or {}).get('tss_est_mg_l'), 1, ' mg/L')}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Triggered Rule</span><span class="aw-kv-v">{escape(rule_txt)}</span></div>
  <div style="font-size:12px; color:#475569; margin-top:6px;">{escape(str(expl_txt))}</div>
</div>
""",
                        unsafe_allow_html=True,
                    )

    inv_exp = st.expander(
        "Discovered Backend Data & Model Artifacts Inventory",
        expanded=False,
        key="aw_inventory_expander",
        on_change="rerun",
    )
    if inv_exp.open:
        with inv_exp:
            try:
                eval_payload = fetch_evaluation(api_url)
                inv_rows = [
                    {
                        "Artifact": item["name"],
                        "Path": item["rel_path"],
                        "Status": "Loaded" if item["exists"] else "Missing",
                        "Size (KB)": item["size_kb"] if item["exists"] else None,
                    }
                    for item in (eval_payload.get("artifact_inventory") or [])
                ]
                st.dataframe(pd.DataFrame(inv_rows), width="stretch", hide_index=True, alt="Artifact inventory table")
            except BackendAPIError as exc:
                st.error(f"Failed to load backend artifact inventory: {exc.detail}")


def _render_tab_trends_anomalies(
    *,
    water_body: dict[str, Any],
    filtered_rows: list[dict[str, Any]],
    chla_thresh: float,
    tss_thresh: float,
    z_thresh: float,
    model_choice: str,
) -> None:
    if not filtered_rows:
        _render_missing_banner(
            f"No data available for {water_body['lake_name']}",
            [
                "data/processed/sentinel_anomalies.csv",
                "data/processed/sentinel_final_predictions.csv",
            ],
            "Broaden the Start/End Date window in the sidebar and click Run Analysis.",
        )
        return

    df = pd.DataFrame(filtered_rows)
    low_choice = model_choice.lower()
    use_baseline = low_choice.startswith("baseline")
    use_int8 = "int8" in low_choice
    if use_baseline:
        proxy_label = "Day 2 RF Proxy"
        anom_label = f"Trailing MAD Z-Score > {z_thresh:.1f}"
        z_short = "MAD Z"
    elif use_int8:
        proxy_label = "CNN-LSTM (ONNX INT8) Forecast"
        anom_label = f"CNN-LSTM INT8 Residual Z > {z_thresh:.1f}"
        z_short = "INT8 Residual Z"
    else:
        proxy_label = "CNN-LSTM (ONNX FP32) Forecast"
        anom_label = f"CNN-LSTM FP32 Residual Z > {z_thresh:.1f}"
        z_short = "FP32 Residual Z"

    st.markdown(
        f"""
<div class="aw-notice aw-notice--info">
  <strong>Data Provenance &amp; Anomaly Rule Note ({escape(water_body['lake_name'])}):</strong>
  Chl-a and TSS charts show <b>{escape(proxy_label)}</b> estimates (not laboratory measurements);
  NDWI, NDCI, and NDTI charts show <b>observed Sentinel-2 L2A scene medians</b>.
  Red diamond markers denote scenes flagged by the <b>{escape(anom_label)}</b> detector across multiple spectral/proxy indicators —
  not by the Chl-a ({chla_thresh:.0f} &micro;g/L) or TSS ({tss_thresh:.0f} mg/L) reference cutoffs alone.
</div>
""",
        unsafe_allow_html=True,
    )

    if len(df) < 3:
        st.markdown(
            '<div class="aw-notice aw-notice--warn">Fewer than 3 observations fall inside the selected window. Broaden the date filter for rolling baseline bands.</div>',
            unsafe_allow_html=True,
        )

    site_key = water_body["lake_id"]
    chart_specs = [
        dict(
            col="chla_est_ug_l",
            title=f"Chl-a ({proxy_label})",
            y_title="Chl-a (ug/L)",
            line_color=PALETTE["series_chla"],
            band_rgba="rgba(16, 185, 129, 0.14)",
            threshold_val=chla_thresh,
            threshold_label=f"Chl-a Cutoff ({chla_thresh:.0f})",
        ),
        dict(
            col="tss_est_mg_l",
            title=f"TSS ({proxy_label})",
            y_title="TSS (mg/L)",
            line_color=PALETTE["series_tss"],
            band_rgba="rgba(217, 119, 6, 0.14)",
            threshold_val=tss_thresh,
            threshold_label=f"TSS Cutoff ({tss_thresh:.0f})",
        ),
        dict(
            col="NDWI_med",
            title="NDWI (Observed Sentinel-2 Median)",
            y_title="NDWI",
            line_color=PALETTE["series_ndwi"],
        ),
        dict(
            col="NDCI_med",
            title="NDCI (Observed Sentinel-2 Median)",
            y_title="NDCI",
            line_color=PALETTE["series_ndci"],
        ),
        dict(
            col="NDTI_med",
            title="NDTI (Observed Sentinel-2 Median)",
            y_title="NDTI",
            line_color=PALETTE["series_ndti"],
        ),
        dict(
            col="anomaly_score",
            title=f"Anomaly Score ({z_short})",
            y_title="Z-Score",
            line_color=PALETTE["series_anom"],
            threshold_val=z_thresh,
            threshold_label=f"Anomaly Cutoff (Z={z_thresh:.1f})",
        ),
    ]

    grid = st.grid(2, min_column_width=380, gap="medium")
    for idx, spec in enumerate(chart_specs):
        with grid.cell():
            fig = build_trend_chart(df, **spec)
            st.plotly_chart(
                fig,
                width="stretch",
                config=PLOTLY_CONFIG,
                key=f"trend_{site_key}_{model_choice}_{idx}_{len(filtered_rows)}_{z_thresh:.1f}",
                alt=f"{spec['title']} time-series chart for {water_body['lake_name']}",
            )

    st.markdown('<div class="aw-panel-title">Anomaly Event Log</div>', unsafe_allow_html=True)
    anom_rows = [r for r in filtered_rows if r.get("is_anomaly")]

    def _to_table_rows(rows_src: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for r in rows_src:
            out.append(
                {
                    "Observation Date": r.get("date"),
                    "Chl-a (µg/L)": round(float(r["chla_est_ug_l"]), 2) if _finite_float(r.get("chla_est_ug_l")) is not None else None,
                    "TSS (mg/L)": round(float(r["tss_est_mg_l"]), 2) if _finite_float(r.get("tss_est_mg_l")) is not None else None,
                    "Anomaly Score / Residual": round(float(r["anomaly_score"]), 3) if _finite_float(r.get("anomaly_score")) is not None else None,
                    "Risk Score": round(float(r["risk_score"]), 1) if _finite_float(r.get("risk_score")) is not None else None,
                    "Risk Level": r.get("risk_level") or "Unavailable",
                    "Triggered Rule": r.get("risk_rule_triggered") or "Unavailable",
                }
            )
        return out

    if not anom_rows:
        st.markdown(
            '<div class="aw-notice aw-notice--ok">No spectral anomalies exceeded the active threshold during this window.</div>',
            unsafe_allow_html=True,
        )
        all_exp = st.expander("View all observations in selected window", expanded=False, key="aw_all_obs_exp")
        with all_exp:
            st.dataframe(
                pd.DataFrame(_to_table_rows(list(reversed(filtered_rows)))),
                width="stretch",
                hide_index=True,
                alt="Chronological observations log",
            )
    else:
        st.dataframe(
            pd.DataFrame(_to_table_rows(list(reversed(anom_rows)))),
            width="stretch",
            hide_index=True,
            alt="Sortable anomaly event log",
        )


def _render_tab_incident_report(
    *,
    api_url: str,
    water_body: dict[str, Any],
    filtered_rows: list[dict[str, Any]],
    active_hotspots: list[dict[str, Any]] | None,
    model_choice: str,
    z_thresh: float,
    chla_thresh: float,
    tss_thresh: float,
    is_live_scene: bool,
) -> None:
    if not filtered_rows:
        _render_missing_banner(
            f"Incident report & exports unavailable for {water_body['lake_name']}",
            [
                "data/processed/sentinel_anomalies.csv",
                "data/processed/sentinel_final_predictions.csv",
            ],
            "Cannot generate an incident report or CSV/PDF export without processed Sentinel-2 observations in the selected date window.",
        )
        return

    latest_row = filtered_rows[-1]
    obs_date = latest_row["date"]
    lake_id = str(water_body["lake_id"])

    cache_key = (
        lake_id,
        obs_date,
        model_choice,
        str(latest_row.get("risk_level")),
        str(latest_row.get("risk_score")),
        round(z_thresh, 2),
        round(chla_thresh, 1),
        round(tss_thresh, 1),
        is_live_scene,
    )
    report_cache: dict[tuple[Any, ...], dict[str, Any]] = st.session_state.setdefault("report_cache", {})

    col_title, col_regen = st.columns([0.78, 0.22], vertical_alignment="bottom")
    with col_title:
        st.caption(f"Observation Date: {obs_date} · Model Engine: {model_choice}")
    with col_regen:
        force_regen = st.button("Regenerate Summary", key=f"regen_summary_{lake_id}", width="stretch")

    report: dict[str, Any] | None = None
    report_error: str | None = None

    if force_regen or cache_key not in report_cache:
        with st.spinner("Generating validated screening incident summary via backend..."):
            if is_live_scene:
                report = build_incident_report(
                    water_body=water_body,
                    latest_row=latest_row,
                    hotspots=active_hotspots,
                    allow_llm=True,
                )
            else:
                try:
                    report = post_report(
                        api_url,
                        lake_id,
                        date=obs_date,
                        include_llm_summary=True,
                        model=model_choice,
                        anomaly_thresh=z_thresh,
                        chla_bloom=chla_thresh,
                        tss_high=tss_thresh,
                        latest_row=latest_row,
                        site_type=str(water_body.get("site_type", "lake")),
                    )
                except BackendAPIError as exc:
                    report_error = exc.detail
        if report is not None:
            report_cache[cache_key] = report
    else:
        report = report_cache[cache_key]

    if report_error:
        st.error(f"Backend report generation failed: {report_error}")
        return

    if report is None:
        st.info("Data unavailable for incident reporting.")
        return

    if report.get("risk_explanation"):
        st.markdown(
            f'<div class="aw-notice aw-notice--info"><strong>Risk Rule Clarification:</strong> {escape(str(report["risk_explanation"]))}</div>',
            unsafe_allow_html=True,
        )

    left_col, right_col = st.columns([0.48, 0.52], gap="medium")
    with left_col:
        fg, bg = risk_colors(report.get("risk_level"))
        score_str = f"{report['risk_score']:.2f}" if report.get("risk_score") is not None else "Unavailable"
        proxies = report["proxy_estimates"]

        def _fmt(v: Any, d: int = 2) -> str:
            num = _finite_float(v)
            return f"{num:.{d}f}" if num is not None else "Unavailable"

        hs_cnt_display = (
            len(report.get("supporting_hotspots") or [])
            if report.get("supporting_hotspots") is not None
            else (len(active_hotspots) if active_hotspots is not None else "Unavailable")
        )
        st.markdown(f'<div class="aw-panel-title">Deterministic Risk Breakdown &middot; {escape(water_body["lake_name"])}</div>', unsafe_allow_html=True)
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
    <tr><td>Hotspot Clusters</td><td class="num">{hs_cnt_display}</td></tr>
    <tr><td>Estimated Chl-a / TSS</td><td class="num">{_fmt(proxies.get('chla_est_ug_l'), 2)} &micro;g/L &middot; {_fmt(proxies.get('tss_est_mg_l'), 2)} mg/L</td></tr>
    <tr><td>NDWI / NDCI / NDTI (Obs)</td><td class="num">{_fmt(proxies.get('NDWI_med'), 3)} / {_fmt(proxies.get('NDCI_med'), 3)} / {_fmt(proxies.get('NDTI_med'), 3)}</td></tr>
  </tbody>
</table>
""",
            unsafe_allow_html=True,
        )

    with right_col:
        st.markdown('<div class="aw-panel-title">Validated Screening Incident Summary</div>', unsafe_allow_html=True)
        obs_bullets = "".join(f"<li>{escape(str(item))}</li>" for item in report["supporting_observations"])
        summary_source = str(report.get("summary_source") or "Deterministic Template")
        st.markdown(
            f"""
<div class="aw-panel aw-ai-card">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
    <strong style="font-size:15px;">{escape(str(report['event_type']).replace('_', ' ').title())}</strong>
    <span class="aw-pill" style="border-color:#3D5A80; color:#3D5A80; background:#F1F5F9;">Source: {escape(summary_source)}</span>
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

    with st.container(horizontal=True, gap="medium"):
        st.download_button(
            label="Download Inspection Report (.pdf)",
            data=pdf_bytes,
            file_name=f"{lake_id}_{obs_date}_inspection_report.pdf",
            mime="application/pdf",
            key=f"dl_pdf_{lake_id}_{obs_date}_{model_choice}",
        )
        st.download_button(
            label="Download Monitoring Dataset (.csv)",
            data=csv_bytes,
            file_name=f"{lake_id}_{filtered_rows[0]['date']}_to_{obs_date}_timeseries.csv",
            mime="text/csv",
            key=f"dl_csv_{lake_id}_{obs_date}_{model_choice}",
        )


def _render_tab_model_evaluation(api_url: str) -> None:
    try:
        eval_payload = fetch_evaluation(api_url)
    except BackendAPIError as exc:
        st.error(f"Failed to load model evaluation metrics from backend: {exc.detail}")
        return

    try:
        gloria_data = fetch_gloria(api_url)
    except BackendAPIError as exc:
        gloria_data = {"available": False, "error": exc.detail}

    metrics_cmp = eval_payload.get("metrics_comparison")

    def _fmt_stat(val: Any, fmt: str = ".4f", suffix: str = "") -> str:
        num = _finite_float(val)
        return f"{format(num, fmt)}{suffix}" if num is not None else "Data unavailable"

    st.markdown(
        """
<div class="aw-notice aw-notice--info">
  <strong>Evaluation Provenance &amp; Ground-Truth Distinction:</strong>
  Day 2 Random Forest regression metrics are evaluated on actual <b>GLORIA laboratory water-quality matchups</b> (n=908 Chl-a / n=904 TSS).
  Day 3 CNN-LSTM regression metrics are evaluated on the held-out chronological <b>Sentinel-2 L2A test split</b> (n=32 scenes; Chl-a and TSS targets are Day 2 RF proxies, not lab ground truth).
  Anomaly Detection Precision/Recall/F1 metrics come from the <b>semi-synthetic plume injection benchmark</b> (n=64: 32 real + 32 simulated plumes).
</div>
""",
        unsafe_allow_html=True,
    )

    if metrics_cmp is None:
        _render_missing_banner(
            "Saved model evaluation artifacts not found on backend",
            [
                "models/metrics_comparison.json",
                "models/baseline_metrics.json",
                "models/cnn_lstm_metrics.json",
                "models/onnx_benchmark_results.json",
            ],
            "Model regression, anomaly F1, and ONNX latency comparisons cannot be displayed.",
        )
    else:
        if metrics_cmp.get("scientific_note"):
            st.caption(str(metrics_cmp["scientific_note"]))

        day2 = (metrics_cmp.get("day2_gloria_baselines") or {}).get("selected_models") or {}
        day3 = metrics_cmp.get("day3_cnn_lstm") or {}
        persist_rows = day3.get("persistence_baseline_same_32_test") or []
        anom_cmp = ((day3.get("anomaly_comparison") or {}).get("synthetic_benchmark_n64")) or {}
        real_anom = ((day3.get("anomaly_comparison") or {}).get("real_held_out_test_n32")) or {}
        deploy = metrics_cmp.get("deployment_inference_formats") or {}
        sizes = deploy.get("file_sizes") or {}
        b1 = (deploy.get("cpu_benchmarks") or {}).get("batch_1") or {}
        b32 = (deploy.get("cpu_benchmarks") or {}).get("batch_32") or {}

        r2_log_val = _fmt_stat((day2.get("Chla") or {}).get("test", {}).get("r2_log"), ".4f")
        n_test = (day2.get("Chla") or {}).get("test", {}).get("n_test")
        cnn_r2_val = _fmt_stat((day3.get("test_metrics_n32") or {}).get("Chla", {}).get("r2_orig"), ".4f")
        best_f1_val = _fmt_stat((anom_cmp.get("day2_rolling_mad") or {}).get("F1"), ".4f")
        recall_num = _finite_float((anom_cmp.get("day2_rolling_mad") or {}).get("Recall"))
        recall_txt = f"{recall_num:.2%}" if recall_num is not None else "Unavailable"
        lat_val = _fmt_stat((b1.get("onnx_fp32") or {}).get("mean_ms"), ".3f", " ms")
        size_val = _fmt_stat((sizes.get("onnx_fp32") or {}).get("mb"), ".4f", " MB")

        st.markdown(
            f"""
<div class="aw-kpi-grid">
  <div class="aw-card"><div class="aw-card-accent" style="background:#10B981;"></div><div class="aw-card-label">Day 2 GLORIA Chl-a R&sup2; (log)</div><div class="aw-card-value">{r2_log_val}</div><div class="aw-card-desc">Actual lab matchups · test n={escape(str(n_test if n_test is not None else 'N/A'))}</div></div>
  <div class="aw-card"><div class="aw-card-accent" style="background:#0284C7;"></div><div class="aw-card-label">Day 3 CNN-LSTM Chl-a R&sup2;</div><div class="aw-card-value">{cnn_r2_val}</div><div class="aw-card-desc">Sentinel-2 proxy test n=32 vs Persistence</div></div>
  <div class="aw-card"><div class="aw-card-accent" style="background:#7C3AED;"></div><div class="aw-card-label">Best Anomaly F1 (Semi-Synthetic)</div><div class="aw-card-value">{best_f1_val}</div><div class="aw-card-desc">Day 2 Rolling MAD (n=64; Recall {recall_txt})</div></div>
  <div class="aw-card"><div class="aw-card-accent" style="background:#0D9488;"></div><div class="aw-card-label">ONNX FP32 Mean Latency</div><div class="aw-card-value">{lat_val}</div><div class="aw-card-desc">Selected format · Size {size_val}</div></div>
</div>
""",
            unsafe_allow_html=True,
        )

        eval_grid = st.grid(3, min_column_width=320, gap="medium")
        if persist_rows:
            with eval_grid.cell():
                st.plotly_chart(
                    build_regression_comparison_chart(persist_rows),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    alt="CNN-LSTM vs Persistence R-squared comparison",
                )
                st.caption("Global held-out test split (t=24..31 across all 4 sites). Chl-a and TSS targets are Day 2 RF proxies.")
        if anom_cmp.get("day2_rolling_mad") and anom_cmp.get("cnn_lstm_residual"):
            with eval_grid.cell():
                st.plotly_chart(
                    build_anomaly_benchmark_chart(anom_cmp["day2_rolling_mad"], anom_cmp["cnn_lstm_residual"]),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    alt="Semi-synthetic anomaly detection benchmark comparison",
                )
                st.caption("Evaluated on 32 normal scenes + 32 simulated plumes (semi-synthetic benchmark, not lab ground truth).")
        if sizes and b1:
            with eval_grid.cell():
                st.plotly_chart(
                    build_latency_size_chart(sizes, b1),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    alt="PyTorch vs ONNX FP32 vs ONNX INT8 CPU latency",
                )
                st.caption("ONNX FP32 is fastest on CPU; INT8 reduces size by 74% with dynamic quantization CPU overhead.")

        t1, t2 = st.columns(2, gap="medium")
        with t1:
            st.markdown('<div class="aw-panel-title">Regression Metrics: Baseline RF vs CNN-LSTM</div>', unsafe_allow_html=True)
            reg_rows = []
            for name, info in day2.items():
                t = info.get("test") or {}
                reg_rows.append(
                    {
                        "Model / Target": f"Baseline RF · {name}",
                        "Split / Ground Truth": f"GLORIA Lab (n={t.get('n_test')})",
                        "R²": round(float(t["r2_orig"]), 4) if t.get("r2_orig") is not None else None,
                        "R² (log)": round(float(t["r2_log"]), 4) if t.get("r2_log") is not None else None,
                        "MAE": round(float(t["mae_orig"]), 3) if t.get("mae_orig") is not None else None,
                        "RMSE": round(float(t["rmse_orig"]), 3) if t.get("rmse_orig") is not None else None,
                    }
                )
            for row in persist_rows:
                reg_rows.append(
                    {
                        "Model / Target": f"CNN-LSTM · {row['Target']}",
                        "Split / Ground Truth": "Sentinel-2 Test (n=32, Proxy)",
                        "R²": round(float(row["CNN_LSTM_R2"]), 4),
                        "R² (log)": None,
                        "MAE": round(float(row["CNN_LSTM_MAE"]), 3),
                        "RMSE": round(float(row["CNN_LSTM_RMSE"]), 3),
                    }
                )
            st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True, alt="Regression comparison table")

        with t2:
            st.markdown('<div class="aw-panel-title">Anomaly Detection Comparison (Semi-Synthetic n=64)</div>', unsafe_allow_html=True)
            anom_rows = []
            for label, key in [("Baseline Rolling MAD", "day2_rolling_mad"), ("CNN-LSTM Residual", "cnn_lstm_residual")]:
                m = anom_cmp.get(key) or {}
                if m:
                    anom_rows.append(
                        {
                            "Detector": label,
                            "Precision": round(float(m["Precision"]), 4) if m.get("Precision") is not None else None,
                            "Recall": round(float(m["Recall"]), 4) if m.get("Recall") is not None else None,
                            "F1-Score": round(float(m["F1"]), 4) if m.get("F1") is not None else None,
                            "ROC-AUC": round(float(m["ROC-AUC"]), 4) if m.get("ROC-AUC") is not None else None,
                        }
                    )
            st.dataframe(pd.DataFrame(anom_rows), width="stretch", hide_index=True, alt="Anomaly benchmark table")
            if real_anom:
                st.caption(
                    f"Real held-out scenes (n=32, no lab labels): Rolling MAD flagged {real_anom.get('day2_rolling_mad_flagged')} vs "
                    f"CNN-LSTM residual {real_anom.get('cnn_lstm_residual_flagged')} (agreement: {real_anom.get('agreement_count')}/32)."
                )

            st.markdown('<div class="aw-panel-title" style="margin-top:10px;">Deployment Performance (PyTorch vs ONNX FP32 vs INT8)</div>', unsafe_allow_html=True)
            fmt_rows = []
            for label, key in [("PyTorch FP32", "pytorch_fp32"), ("ONNX FP32 (Selected)", "onnx_fp32"), ("ONNX INT8", "onnx_int8")]:
                sz = sizes.get(key) or {}
                lat1 = b1.get(key) or {}
                lat32 = b32.get(key) or {}
                fmt_rows.append(
                    {
                        "Format": label,
                        "Size (MB)": round(float(sz["mb"]), 4) if sz.get("mb") is not None else None,
                        "B1 Mean (ms)": round(float(lat1["mean_ms"]), 3) if lat1.get("mean_ms") is not None else None,
                        "B1 P95 (ms)": round(float(lat1["p95_ms"]), 3) if lat1.get("p95_ms") is not None else None,
                        "B32 Mean (ms)": round(float(lat32["mean_ms"]), 3) if lat32.get("mean_ms") is not None else None,
                        "B1 (/s)": round(float(lat1["samples_per_sec"]), 1) if lat1.get("samples_per_sec") is not None else None,
                    }
                )
            st.dataframe(pd.DataFrame(fmt_rows), width="stretch", hide_index=True, alt="ONNX deployment benchmark table")

        with st.expander("Dataset Provenance & Known Benchmark Limitations", expanded=False):
            for lim in metrics_cmp.get("limitations") or []:
                st.markdown(f"- {lim}")

    st.markdown('<div class="aw-panel-title" style="margin-top:16px;">Dataset Provenance: GLORIA In-Situ &amp; Sentinel-2 L2A Archive</div>', unsafe_allow_html=True)
    if gloria_data.get("error"):
        st.error(f"Failed to load GLORIA summary from backend: {gloria_data['error']}")
    elif gloria_data.get("available"):
        total_gloria = int(gloria_data.get("total_rows") or 0)
        valid_chla_cnt = int(gloria_data.get("valid_chla_count") or 0)
        valid_tss_cnt = int(gloria_data.get("valid_tss_count") or 0)
        total_s2 = int(gloria_data.get("total_sentinel_scenes") or 0)
        total_sites = int(gloria_data.get("total_sites") or 0)

        st.markdown(
            f'<div class="aw-notice aw-notice--ok">Loaded <b>{total_gloria:,}</b> QC-passed GLORIA observations from <code>{escape(str(gloria_data.get("source") or ""))}</code> alongside <b>{total_s2:,}</b> Sentinel-2 L2A scenes ({total_sites} sites).</div>',
            unsafe_allow_html=True,
        )
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("GLORIA QC-Passed Rows", f"{total_gloria:,}")
        g2.metric("Valid Chl-a Matchups", f"{valid_chla_cnt:,}")
        g3.metric("Valid TSS Matchups", f"{valid_tss_cnt:,}")
        g4.metric("Sentinel-2 Archive", f"{total_s2} scenes ({total_sites} sites)")

        scatter_df: pd.DataFrame = gloria_data.get("scatter_df", pd.DataFrame())
        if not scatter_df.empty and {"Chla_effective", "TSS"}.issubset(scatter_df.columns):
            st.plotly_chart(
                build_gloria_scatter_chart(scatter_df),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="GLORIA in-situ Chl-a vs TSS scatter plot",
            )

        sample_df: pd.DataFrame = gloria_data.get("sample_df", pd.DataFrame())
        if not sample_df.empty:
            with st.expander("Inspect QC-Passed GLORIA Sample Table (Top 200 rows)", expanded=False):
                st.dataframe(sample_df, width="stretch", hide_index=True, alt="GLORIA sample table")
    else:
        _render_missing_banner(
            "GLORIA calibration dataset missing on backend",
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

    api_url = get_api_base_url()

    try:
        health = fetch_health(api_url)
        registry, _ = fetch_water_bodies(api_url)
    except BackendAPIError as exc:
        st.error(f"FastAPI Backend Connection Failed ({api_url}): {exc.detail}")
        if st.button("Retry Connection", key="btn_retry_backend_boot"):
            st.session_state["backend_retry_token"] = int(st.session_state.get("backend_retry_token", 0)) + 1
            st.rerun()
        return

    if not registry:
        st.error(f"Backend at {api_url} returned zero water bodies.")
        return

    if health.get("status") != "ok":
        st.warning(
            f"Backend reports status='{health.get('status')}' "
            f"(data_ready={health.get('data_ready')}, models_ready={health.get('models_ready')})."
        )

    site_ids = list(registry.keys())
    try:
        _init_state(api_url, site_ids)
    except BackendAPIError as exc:
        st.error(f"Failed to load initial site archive from backend ({api_url}): {exc.detail}")
        return

    if st.session_state["committed_site_id"] not in registry:
        _commit_site_switch(api_url, site_ids[0])
    if "_pending_start_date" in st.session_state:
        pending_start = st.session_state.pop("_pending_start_date")
        if isinstance(pending_start, date):
            st.session_state["sb_start_date"] = pending_start
    if "_pending_end_date" in st.session_state:
        pending_dt = st.session_state.pop("_pending_end_date")
        if isinstance(pending_dt, date):
            st.session_state["sb_end_date"] = pending_dt
    committed_site_id: str = st.session_state["committed_site_id"]
    st.session_state["selected_site_id"] = committed_site_id

    with st.sidebar:
        st.markdown(
            """
<div class="aw-sidebar-brand">
  <span class="aw-sidebar-badge">AquaWatch Observatory</span>
  <div class="aw-sidebar-title">AquaWatch Sentinel</div>
  <div class="aw-sidebar-sub">Multi-Site Screening &amp; Anomaly Analytics</div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="aw-sidebar-section">Search Water Body</div>', unsafe_allow_html=True)
        search_query = (
            st.text_input(
                "Search Water Body",
                placeholder="Search lake, river, or city...",
                type="search",
                icon=":material/search:",
                key="sb_site_search",
                label_visibility="collapsed",
            )
            or ""
        ).strip()

        matched_ids, match_mode = search_sites(registry, search_query)
        if match_mode == "none":
            st.warning(f'No matching water body found for "{search_query}". Keeping current selection.')
            dropdown_options = [committed_site_id]
        elif match_mode in ("exact_or_partial", "fuzzy"):
            if match_mode == "fuzzy":
                suggestions = ", ".join(registry[sid]["lake_name"] for sid in matched_ids[:3])
                st.caption(f"Closest match: {suggestions}")
                for sid in matched_ids[:2]:
                    if sid != committed_site_id:
                        if st.button(
                            f"Switch to {registry[sid]['lake_name']}",
                            key=f"suggest_{sid}",
                            width="stretch",
                        ):
                            _commit_site_switch(api_url, sid)
                            st.rerun()
            else:
                st.caption(f"Showing {len(matched_ids)} matching site(s)")
            dropdown_options = (
                matched_ids if committed_site_id in matched_ids else [committed_site_id] + matched_ids
            )
        else:
            dropdown_options = site_ids

        global_min = date(2024, 6, 1)
        global_max = max(
            date.today(),
            st.session_state["committed_end_date"],
            st.session_state.get("sb_end_date", date(2026, 11, 24)),
            date(2026, 12, 31),
        )
        if st.session_state["sb_start_date"] < global_min:
            st.session_state["sb_start_date"] = global_min
        if st.session_state["sb_end_date"] > global_max:
            st.session_state["sb_end_date"] = global_max

        with st.form("aw_analysis_form", border=False):
            st.markdown('<div class="aw-sidebar-section">Water Body</div>', unsafe_allow_html=True)
            if st.session_state.get("sb_site_dropdown") not in dropdown_options:
                st.session_state["sb_site_dropdown"] = dropdown_options[0]
            chosen_site = st.selectbox(
                "Water Body",
                options=dropdown_options,
                format_func=lambda sid: f"{registry[sid]['lake_name']} ({registry[sid]['city']})",
                key="sb_site_dropdown",
                label_visibility="collapsed",
            )

            st.markdown('<div class="aw-sidebar-section">Observation Window</div>', unsafe_allow_html=True)
            d1, d2 = st.columns(2, gap="small")
            with d1:
                chosen_start = st.date_input("Start Date", min_value=global_min, max_value=global_max, key="sb_start_date")
            with d2:
                chosen_end = st.date_input("End Date", min_value=global_min, max_value=global_max, key="sb_end_date")

            try:
                preview_resp = fetch_observations(api_url, chosen_site)
                model_options = list(preview_resp.get("available_models") or [])
            except BackendAPIError:
                model_options = []
            if not model_options:
                model_options = ["Unavailable (Missing Model Artifacts)"]
            if st.session_state.get("sb_model_select") not in model_options:
                st.session_state["sb_model_select"] = model_options[0]

            st.markdown('<div class="aw-sidebar-section">Model Engine</div>', unsafe_allow_html=True)
            chosen_model = st.selectbox(
                "Model Engine",
                options=model_options,
                key="sb_model_select",
                label_visibility="collapsed",
            )

            with st.expander("Screening Thresholds", expanded=True):
                chosen_z = st.slider(
                    "Anomaly Z-Score Threshold",
                    1.5,
                    3.5,
                    step=0.1,
                    key="sb_z_slider",
                    help="Adjusts anomaly flagging cutoff (default 2.0) and deterministic risk elevation threshold.",
                )
                chosen_chla = st.slider(
                    "Chl-a Threshold (µg/L)",
                    10.0,
                    80.0,
                    step=2.5,
                    key="sb_chla_slider",
                )
                chosen_tss = st.slider(
                    "TSS Threshold (mg/L)",
                    15.0,
                    120.0,
                    step=5.0,
                    key="sb_tss_slider",
                )

            run_clicked = st.form_submit_button(
                "Run Analysis",
                type="primary",
                width="stretch",
                icon=":material/play_arrow:",
            )

        if run_clicked:
            if chosen_site not in registry:
                st.session_state["analysis_notice"] = ("warn", f"Invalid water-body ID '{chosen_site}'. Retaining previous valid analysis.")
            elif chosen_start > chosen_end:
                st.session_state["analysis_notice"] = ("warn", "Start date cannot be after end date. Retaining previous valid analysis.")
            else:
                try:
                    site_changed = chosen_site != committed_site_id
                    dates_untouched = (
                        chosen_start == st.session_state["committed_start_date"]
                        and chosen_end == st.session_state["committed_end_date"]
                    )
                    if site_changed and dates_untouched:
                        site_meta_resp = fetch_observations(api_url, chosen_site)
                        eff_start = _parse_iso(site_meta_resp.get("archive_min_date")) or chosen_start
                        eff_end = _parse_iso(site_meta_resp.get("archive_max_date")) or chosen_end
                    else:
                        eff_start = chosen_start
                        eff_end = chosen_end

                    target_resp = fetch_observations(
                        api_url,
                        chosen_site,
                        model=chosen_model,
                        start_date=eff_start.isoformat(),
                        end_date=eff_end.isoformat(),
                        z_thresh=float(chosen_z),
                        chla_thresh=float(chosen_chla),
                        tss_thresh=float(chosen_tss),
                    )
                    target_merged, _ = _merge_live_record(
                        chosen_site,
                        list(target_resp.get("records") or []),
                        model_choice=chosen_model,
                        z_thresh=float(chosen_z),
                        chla_thresh=float(chosen_chla),
                        tss_thresh=float(chosen_tss),
                    )
                    s_chk = eff_start.isoformat()
                    e_chk = eff_end.isoformat()
                    in_window = [r for r in target_merged if s_chk <= r["date"] <= e_chk]
                    if int(target_resp.get("total_archive_count") or 0) > 0 and not in_window:
                        min_avail = target_resp.get("archive_min_date") or "?"
                        max_avail = target_resp.get("archive_max_date") or "?"
                        st.session_state["analysis_notice"] = (
                            "warn",
                            f"No observations for {registry[chosen_site]['lake_name']} fall in {s_chk} to {e_chk} "
                            f"(available archive: {min_avail} to {max_avail}). Retaining previous valid analysis.",
                        )
                    else:
                        target_models = list(target_resp.get("available_models") or [])
                        final_model = (
                            chosen_model
                            if chosen_model in target_models
                            else (target_models[0] if target_models else "Unavailable (Missing Model Artifacts)")
                        )
                        st.session_state["committed_site_id"] = chosen_site
                        st.session_state["selected_site_id"] = chosen_site
                        st.session_state["committed_start_date"] = eff_start
                        st.session_state["committed_end_date"] = eff_end
                        st.session_state["committed_model"] = final_model
                        st.session_state["committed_z_thresh"] = float(chosen_z)
                        st.session_state["committed_chla_thresh"] = float(chosen_chla)
                        st.session_state["committed_tss_thresh"] = float(chosen_tss)
                        st.session_state["selected_hotspot_id"] = None
                        st.session_state["analysis_notice"] = None
                        st.session_state["fetch_notice"] = None
                        committed_site_id = chosen_site
                        if site_changed and dates_untouched:
                            st.session_state["_pending_start_date"] = eff_start
                            st.session_state["_pending_end_date"] = eff_end
                            st.rerun()
                except BackendAPIError as exc:
                    st.session_state["analysis_notice"] = ("error", f"Backend analysis request failed: {exc.detail}")

        active_site = registry[committed_site_id]
        st.markdown(
            f"""
<div class="aw-selected-site-card">
  <strong>Active: {escape(active_site['lake_name'])}</strong>
  <span>{escape(active_site['city'])} &middot; {escape(str(active_site.get('site_type', 'lake')).title())}</span><br/>
  <span style="color:#94A3B8;">Engine: {escape(str(st.session_state['committed_model']))}</span>
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="aw-sidebar-section">Map Layer</div>', unsafe_allow_html=True)
        st.radio("Map Layer", options=OVERLAY_OPTIONS, key="map_overlay", label_visibility="collapsed")

        st.markdown('<div class="aw-sidebar-section">Live Satellite Sync</div>', unsafe_allow_html=True)
        fetch_clicked = st.button(
            "Fetch Latest Scene",
            key="btn_fetch_latest",
            icon=":material/satellite_alt:",
            width="stretch",
        )

    water_body = registry[committed_site_id]
    committed_model = str(st.session_state["committed_model"])
    z_cut = float(st.session_state["committed_z_thresh"])
    chla_cut = float(st.session_state["committed_chla_thresh"])
    tss_cut = float(st.session_state["committed_tss_thresh"])
    s_iso = st.session_state["committed_start_date"].isoformat()
    e_iso = st.session_state["committed_end_date"].isoformat()

    if fetch_clicked:
        with st.status(
            f"Querying Planetary Computer & scoring latest Sentinel-2 L2A scene for {water_body['lake_name']} via backend...",
            expanded=True,
        ) as status_box:
            try:
                fetch_res = post_fetch_latest_scene(api_url, committed_site_id)
                if fetch_res.get("updated"):
                    live_store = dict(st.session_state.get("live_fetched_data") or {})
                    live_store[committed_site_id] = fetch_res
                    st.session_state["live_fetched_data"] = live_store
                    new_dt = _parse_iso((fetch_res.get("record") or {}).get("date"))
                    if new_dt and new_dt > st.session_state["committed_end_date"]:
                        st.session_state["committed_end_date"] = new_dt
                        st.session_state["_pending_end_date"] = new_dt
                    st.session_state["fetch_notice"] = ("ok", fetch_res["message"])
                    status_box.update(label="New Sentinel-2 L2A scene processed!", state="complete")
                    st.rerun()
                else:
                    st.session_state["fetch_notice"] = ("warn", fetch_res["message"])
                    status_box.update(label="Previous valid observation retained", state="complete")
            except BackendAPIError as exc:
                st.session_state["fetch_notice"] = ("error", f"Live scene refresh failed: {exc.detail}")
                status_box.update(label="Backend refresh failed", state="error")

    analysis_notice = st.session_state.get("analysis_notice")
    if analysis_notice:
        lvl, msg = analysis_notice
        if lvl == "error":
            st.error(msg)
        else:
            st.warning(msg)

    fetch_notice = st.session_state.get("fetch_notice")
    if fetch_notice:
        level, msg = fetch_notice
        if level == "ok":
            st.success(msg)
        elif level == "error":
            st.error(msg)
        else:
            st.info(msg)

    if committed_model.startswith("Unavailable"):
        st.warning("No executable model artifacts were reported by backend. Displaying available telemetry only.")

    try:
        obs_payload = fetch_observations(
            api_url,
            committed_site_id,
            model=committed_model,
            start_date=s_iso,
            end_date=e_iso,
            z_thresh=z_cut,
            chla_thresh=chla_cut,
            tss_thresh=tss_cut,
        )
    except BackendAPIError as exc:
        st.error(f"Failed to retrieve observations for {water_body['lake_name']} from backend: {exc.detail}")
        return

    merged_rows, live_entry = _merge_live_record(
        committed_site_id,
        list(obs_payload.get("records") or []),
        model_choice=committed_model,
        z_thresh=z_cut,
        chla_thresh=chla_cut,
        tss_thresh=tss_cut,
    )
    filtered_rows = [r for r in merged_rows if s_iso <= r["date"] <= e_iso]
    latest_row = filtered_rows[-1] if filtered_rows else None
    obs_date = latest_row["date"] if latest_row else None
    is_live_scene = bool(
        live_entry
        and isinstance(live_entry.get("record"), dict)
        and obs_date is not None
        and live_entry["record"].get("date") == obs_date
    )

    active_hotspots: list[dict[str, Any]] | None = None
    hotspots_error: str | None = None
    if obs_date:
        if is_live_scene:
            active_hotspots = list(live_entry.get("hotspots") or [])  # type: ignore[union-attr]
        else:
            try:
                hs_resp = fetch_hotspots(api_url, committed_site_id, date=obs_date)
                active_hotspots = list(hs_resp.get("hotspots") or [])
            except BackendAPIError as exc:
                hotspots_error = exc.detail
                active_hotspots = None

    boundary = water_body.get("boundary")
    has_sentinel = len(filtered_rows) > 0
    has_hotspots = active_hotspots is not None
    data_complete = has_sentinel and has_hotspots and boundary is not None
    if not filtered_rows:
        status_label = "No data available for this site"
    elif is_live_scene:
        status_label = f"Live + Backend Archive ({len(filtered_rows)} scenes)"
    elif data_complete:
        status_label = f"Backend API Connected ({len(filtered_rows)} scenes)"
    else:
        status_label = "Partial Data (See Warnings)"

    st.markdown(
        render_top_header(
            lake_name=water_body["lake_name"],
            city=water_body["city"],
            site_type=water_body.get("site_type", "lake"),
            role=water_body.get("role", ""),
            background_source=water_body.get("background_source", "SPEC.md §3"),
            latest_date=obs_date,
            data_status_text=status_label,
            data_complete=data_complete,
            model_engine=committed_model,
            cloud_cover=latest_row.get("cloud_cover") if latest_row else None,
            water_pixels=latest_row.get("water_pixel_count") if latest_row else None,
        ),
        unsafe_allow_html=True,
    )
    st.markdown(render_disclaimer(), unsafe_allow_html=True)

    if active_hotspots is not None:
        high_sev_cnt = sum(1 for h in active_hotspots if float(h.get("severity_score") or 0.0) >= 0.70)
        tot_hs_cnt = len(active_hotspots)
    else:
        high_sev_cnt = None
        tot_hs_cnt = None

    chla_latest = latest_row.get("chla_est_ug_l") if latest_row else None
    tss_latest = latest_row.get("tss_est_mg_l") if latest_row else None
    chla_delta = _median_delta_pct([r.get("chla_est_ug_l") for r in filtered_rows], chla_latest)
    tss_delta = _median_delta_pct([r.get("tss_est_mg_l") for r in filtered_rows], tss_latest)
    anom_count = sum(1 for r in filtered_rows if r.get("is_anomaly")) if filtered_rows else None

    low_m = committed_model.lower()
    if low_m.startswith("baseline"):
        anom_note = f"Trailing MAD Z > {z_cut:.1f}"
    elif "int8" in low_m:
        anom_note = f"CNN-LSTM INT8 residual Z > {z_cut:.1f}"
    else:
        anom_note = f"CNN-LSTM FP32 residual Z > {z_cut:.1f}"

    st.markdown(
        render_12_kpi_cards(
            risk_level=latest_row.get("risk_level") if latest_row else None,
            risk_score=latest_row.get("risk_score") if latest_row else None,
            risk_rule=latest_row.get("risk_rule_triggered") if latest_row else None,
            risk_explanation=latest_row.get("risk_explanation") if latest_row else None,
            anomaly_method_note=anom_note,
            chla_latest=chla_latest,
            chla_delta=chla_delta,
            tss_latest=tss_latest,
            tss_delta=tss_delta,
            anomaly_count=anom_count,
            total_passes=len(filtered_rows),
            high_sev_hotspots=high_sev_cnt,
            total_hotspots=tot_hs_cnt,
            latest_date=obs_date,
            cloud_cover=latest_row.get("cloud_cover") if latest_row else None,
            avg_ndwi=_mean_or_none([r.get("NDWI_med") for r in filtered_rows]),
            avg_ndci=_mean_or_none([r.get("NDCI_med") for r in filtered_rows]),
            avg_ndti=_mean_or_none([r.get("NDTI_med") for r in filtered_rows]),
            valid_water_px=latest_row.get("water_pixel_count") if latest_row else None,
            mean_water_px=_mean_or_none([r.get("water_pixel_count") for r in filtered_rows]),
        ),
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Overview / Map & Hotspots",
            "2. Trends & Anomalies",
            "3. Incident Report & Exports",
            "4. Model Evaluation",
        ],
        key="main_tabs",
        on_change="rerun",
    )

    if tab1.open:
        with tab1:
            _render_tab_overview_map(
                api_url=api_url,
                water_body=water_body,
                boundary=boundary,
                active_hotspots=active_hotspots,
                hotspots_error=hotspots_error,
                filtered_rows=filtered_rows,
                overlay=str(st.session_state["map_overlay"]),
                live_entry=live_entry,
            )

    if tab2.open:
        with tab2:
            _render_tab_trends_anomalies(
                water_body=water_body,
                filtered_rows=filtered_rows,
                chla_thresh=chla_cut,
                tss_thresh=tss_cut,
                z_thresh=z_cut,
                model_choice=committed_model,
            )

    if tab3.open:
        with tab3:
            _render_tab_incident_report(
                api_url=api_url,
                water_body=water_body,
                filtered_rows=filtered_rows,
                active_hotspots=active_hotspots,
                model_choice=committed_model,
                z_thresh=z_cut,
                chla_thresh=chla_cut,
                tss_thresh=tss_cut,
                is_live_scene=is_live_scene,
            )

    if tab4.open:
        with tab4:
            _render_tab_model_evaluation(api_url=api_url)


if __name__ == "__main__":
    main()
