"""AquaWatch Sentinel — Interactive Satellite Water-Quality Screening Dashboard."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from html import escape
import importlib
import inspect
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

import frontend.api_client as _api_client

if (
    "include_all_models" not in inspect.signature(_api_client.fetch_observations).parameters
    or "regenerate" not in inspect.signature(_api_client.post_report).parameters
):
    _api_client = importlib.reload(_api_client)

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
    is_local_backend_url,
    post_fetch_latest_scene,
    post_report,
)
from frontend.charts import (
    PLOTLY_CONFIG,
    build_anomaly_benchmark_chart,
    build_gloria_scatter_chart,
    build_latency_size_chart,
    build_regression_comparison_chart,
    build_site_model_comparison_chart,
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
    get_floating_nav_html,
    get_palette,
    get_theme_css,
    render_12_kpi_cards,
    render_active_filters_strip,
    render_disclaimer,
    render_top_header,
    risk_colors,
)

DATE_PRESETS: tuple[str, ...] = (
    "Last 7 days",
    "Last 30 days",
    "Last 90 days",
    "Full range",
)
RISK_FILTER_OPTIONS: tuple[str, ...] = ("All", "HIGH", "MEDIUM", "LOW")
NAV_OPTIONS: tuple[str, ...] = ("overview", "trends", "report", "eval")
DEFAULT_HOTSPOTS_LIMIT = 10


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


def _hotspot_tier(severity: float) -> str:
    if severity >= 0.70:
        return "HIGH"
    if severity >= 0.40:
        return "MEDIUM"
    return "LOW"


def _compute_preset_range(preset: str, min_d: date, max_d: date) -> tuple[date, date]:
    """Compute `(start, end)` anchored to the lake's actual latest available pass date."""
    if preset == "Last 7 days":
        return max(min_d, max_d - timedelta(days=7)), max_d
    if preset == "Last 30 days":
        return max(min_d, max_d - timedelta(days=30)), max_d
    if preset == "Last 90 days":
        return max(min_d, max_d - timedelta(days=90)), max_d
    return min_d, max_d


def _clamp_date_tuple(
    raw_val: Any,
    min_d: date,
    max_d: date,
) -> tuple[date, date] | tuple[date] | tuple[()]:
    """Ensure any stored date_range tuple respects the active lake's `[min_d, max_d]`."""
    def _clamp_one(d: date) -> date:
        if d < min_d:
            return min_d
        if d > max_d:
            return max_d
        return d

    if isinstance(raw_val, date) and not isinstance(raw_val, datetime):
        return (_clamp_one(raw_val),)
    if isinstance(raw_val, (tuple, list)):
        dates_only = [d for d in raw_val if isinstance(d, date) and not isinstance(d, datetime)]
        if len(dates_only) >= 2:
            s_d = _clamp_one(dates_only[0])
            e_d = _clamp_one(dates_only[1])
            return (s_d, e_d) if s_d <= e_d else (e_d, s_d)
        if len(dates_only) == 1:
            return (_clamp_one(dates_only[0]),)
        return ()
    return (min_d, max_d)


def _merge_live_record(
    live_entry: dict[str, Any] | None,
    api_records: list[dict[str, Any]],
    *,
    model_choice: str,
    z_thresh: float,
    chla_thresh: float,
    tss_thresh: float,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Merge any session-fetched live scene on top of backend API records."""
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


def _fetch_observations_compat(
    api_url: str,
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
    kwargs: dict[str, Any] = {
        "model": model,
        "start_date": start_date,
        "end_date": end_date,
        "z_thresh": z_thresh,
        "chla_thresh": chla_thresh,
        "tss_thresh": tss_thresh,
    }
    if "include_all_models" in inspect.signature(fetch_observations).parameters:
        kwargs["include_all_models"] = include_all_models
    return fetch_observations(api_url, lake_id, **kwargs)


def _post_report_compat(
    api_url: str,
    lake_id: str,
    *,
    regenerate: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    if "regenerate" in inspect.signature(post_report).parameters:
        kwargs["regenerate"] = regenerate
    return post_report(api_url, lake_id, **kwargs)


def _get_lake_archive_meta(
    api_url: str,
    lake_id: str,
    live_entry: dict[str, Any] | None = None,
) -> tuple[date, date, list[str]]:
    """Return `(avail_min, avail_max, available_models)` for `lake_id` from backend + live scene."""
    obs_resp = _fetch_observations_compat(
        api_url,
        lake_id,
        model="CNN-LSTM (ONNX FP32)",
        start_date=None,
        end_date=None,
        z_thresh=2.0,
        chla_thresh=30.0,
        tss_thresh=50.0,
        include_all_models=False,
    )
    min_d = _parse_iso(obs_resp.get("archive_min_date")) or date(2024, 6, 1)
    max_d = _parse_iso(obs_resp.get("archive_max_date")) or date.today()
    if live_entry and isinstance(live_entry.get("record"), dict):
        live_dt = _parse_iso(live_entry["record"].get("date"))
        if live_dt is not None:
            min_d = min(min_d, live_dt)
            max_d = max(max_d, live_dt)
    if min_d > max_d:
        min_d = max_d
    model_opts = list(obs_resp.get("available_models") or [])
    if not model_opts:
        model_opts = ["Unavailable (Missing Model Artifacts)"]
    return min_d, max_d, model_opts


@st.cache_data(ttl=60, max_entries=8, show_spinner=False)
def _cached_fetch_health(api_url: str, retry_token: int) -> dict[str, Any]:
    _ = retry_token
    return fetch_health(api_url)


@st.cache_data(ttl=300, max_entries=64, show_spinner=False)
def _load_filtered_api_bundle(
    api_url: str,
    lake: str,
    model_choice: str,
    z_thresh: float,
    chla_thresh: float,
    tss_thresh: float,
    include_all_models: bool = False,
) -> dict[str, Any]:
    """Cached backend query keyed on lake, model, and cutoffs (date filtering is local)."""
    return _fetch_observations_compat(
        api_url,
        lake,
        model=model_choice,
        start_date=None,
        end_date=None,
        z_thresh=z_thresh,
        chla_thresh=chla_thresh,
        tss_thresh=tss_thresh,
        include_all_models=include_all_models,
    )


@st.cache_data(max_entries=32, show_spinner=False)
def _cached_pdf_bytes(
    water_body: dict[str, Any],
    report: dict[str, Any],
    latest_row: dict[str, Any],
    model_choice: str,
) -> bytes:
    return build_inspection_pdf_bytes(
        water_body=water_body,
        report=report,
        latest_row=latest_row,
        model_choice=model_choice,
    )


@st.cache_data(max_entries=32, show_spinner=False)
def _cached_csv_bytes(records: list[dict[str, Any]]) -> bytes:
    return build_filtered_csv_bytes(records)


def get_filtered_data(
    api_url: str,
    lake: str,
    start_date: date,
    end_date: date,
    *,
    water_body: dict[str, Any],
    model_choice: str,
    z_thresh: float,
    chla_thresh: float,
    tss_thresh: float,
    risk_filter: str = "All",
    live_entry: dict[str, Any] | None = None,
    include_all_models: bool = False,
) -> dict[str, Any]:
    """Single source of truth for loading and filtering observations, hotspots, and summary metrics."""
    s_iso = start_date.isoformat()
    e_iso = end_date.isoformat()

    obs_payload = _load_filtered_api_bundle(
        api_url,
        lake,
        model_choice,
        float(z_thresh),
        float(chla_thresh),
        float(tss_thresh),
        include_all_models=include_all_models,
    )

    merged_rows, active_live = _merge_live_record(
        live_entry,
        list(obs_payload.get("records") or []),
        model_choice=model_choice,
        z_thresh=float(z_thresh),
        chla_thresh=float(chla_thresh),
        tss_thresh=float(tss_thresh),
    )
    filtered_rows = [r for r in merged_rows if s_iso <= str(r.get("date") or "") <= e_iso]
    latest_row = filtered_rows[-1] if filtered_rows else None
    obs_date = str(latest_row["date"]) if latest_row else None

    is_live_scene = bool(
        active_live
        and isinstance(active_live.get("record"), dict)
        and obs_date is not None
        and active_live["record"].get("date") == obs_date
    )

    raw_hotspots: list[dict[str, Any]] | None = None
    hotspots_error: str | None = None
    if obs_date:
        if is_live_scene:
            raw_hotspots = list(active_live.get("hotspots") or [])  # type: ignore[union-attr]
        elif (
            obs_payload.get("hotspots_available", True)
            and latest_row is not None
            and "hotspots" in latest_row
            and latest_row.get("hotspots") is not None
        ):
            raw_hotspots = list(latest_row.get("hotspots") or [])
        else:
            try:
                hs_resp = fetch_hotspots(api_url, lake, date=obs_date)
                raw_hotspots = list(hs_resp.get("hotspots") or [])
            except BackendAPIError as exc:
                hotspots_error = exc.detail
                raw_hotspots = None

    if raw_hotspots is not None and risk_filter != "All":
        active_hotspots = [
            hs
            for hs in raw_hotspots
            if _hotspot_tier(_finite_float(hs.get("severity_score")) or 0.0) == risk_filter
        ]
    else:
        active_hotspots = raw_hotspots

    if risk_filter != "All":
        table_rows = [
            r for r in filtered_rows if str(r.get("risk_level") or "").upper() == risk_filter
        ]
    else:
        table_rows = list(filtered_rows)

    all_hs_list = raw_hotspots or []
    high_sev_cnt = (
        sum(1 for h in all_hs_list if (_finite_float(h.get("severity_score")) or 0.0) >= 0.70)
        if raw_hotspots is not None
        else None
    )
    tot_hs_cnt = len(all_hs_list) if raw_hotspots is not None else None
    anom_count = sum(1 for r in filtered_rows if r.get("is_anomaly")) if filtered_rows else 0
    avg_risk_score = _mean_or_none([r.get("risk_score") for r in filtered_rows])

    return {
        "lake_id": lake,
        "water_body": water_body,
        "start_date": start_date,
        "end_date": end_date,
        "start_iso": s_iso,
        "end_iso": e_iso,
        "records": filtered_rows,
        "table_rows": table_rows,
        "latest_row": latest_row,
        "obs_date": obs_date,
        "raw_hotspots": raw_hotspots,
        "hotspots": active_hotspots,
        "hotspots_error": hotspots_error,
        "is_live_scene": is_live_scene,
        "live_entry": active_live,
        "total_hotspots": tot_hs_cnt,
        "high_sev_hotspots": high_sev_cnt,
        "anom_count": anom_count,
        "avg_risk_score": avg_risk_score,
        "archive_min_date": obs_payload.get("archive_min_date"),
        "archive_max_date": obs_payload.get("archive_max_date"),
        "total_archive_count": int(obs_payload.get("total_archive_count") or 0),
    }


def _init_state(api_url: str, site_ids: list[str]) -> None:
    default_site = site_ids[0]
    live_store: dict[str, dict[str, Any]] = st.session_state.get("live_fetched_data") or {}
    min_d, max_d, model_opts = _get_lake_archive_meta(api_url, default_site, live_store.get(default_site))
    default_model = model_opts[0]

    defaults: dict[str, Any] = {
        "last_lake_id": default_site,
        "sb_site_search": "",
        "sb_site_dropdown": default_site,
        "date_preset": "Full range",
        "date_range": (min_d, max_d),
        "active_start_date": min_d,
        "active_end_date": max_d,
        "sb_model_select": default_model,
        "sb_risk_filter": "All",
        "sb_z_slider": 2.0,
        "sb_chla_slider": 30.0,
        "sb_tss_slider": 50.0,
        "map_overlay": OVERLAY_OPTIONS[0],
        "main_nav": "overview",
        "live_fetched_data": {},
        "selected_hotspot_id": None,
        "last_map_popup_handled": None,
        "hs_show_all": False,
        "fetch_notice": None,
        "report_cache": {},
        "backend_retry_token": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_date_preset_cb(preset: str, min_d: date, max_d: date) -> None:
    s_d, e_d = _compute_preset_range(preset, min_d, max_d)
    st.session_state["date_preset"] = preset
    st.session_state["date_range"] = (s_d, e_d)
    st.session_state["active_start_date"] = s_d
    st.session_state["active_end_date"] = e_d
    st.session_state["selected_hotspot_id"] = None
    st.session_state["last_map_popup_handled"] = None


def _on_date_range_change_cb(min_d: date, max_d: date) -> None:
    raw_val = st.session_state.get("date_range")
    if isinstance(raw_val, (tuple, list)) and len(raw_val) == 2:
        d_s, d_e = raw_val[0], raw_val[1]
        if (
            isinstance(d_s, date)
            and isinstance(d_e, date)
            and not isinstance(d_s, datetime)
            and not isinstance(d_e, datetime)
            and d_s <= d_e
        ):
            st.session_state["active_start_date"] = d_s
            st.session_state["active_end_date"] = d_e
            st.session_state["selected_hotspot_id"] = None
            st.session_state["last_map_popup_handled"] = None
            matched_preset = next(
                (p for p in DATE_PRESETS if _compute_preset_range(p, min_d, max_d) == (d_s, d_e)),
                "Custom",
            )
            st.session_state["date_preset"] = matched_preset


def _reset_filters_cb(min_d: date, max_d: date, model_options: list[str]) -> None:
    st.session_state["sb_site_search"] = ""
    st.session_state["date_preset"] = "Full range"
    st.session_state["date_range"] = (min_d, max_d)
    st.session_state["active_start_date"] = min_d
    st.session_state["active_end_date"] = max_d
    st.session_state["sb_model_select"] = model_options[0] if model_options else "Unavailable"
    st.session_state["sb_risk_filter"] = "All"
    st.session_state["sb_z_slider"] = 2.0
    st.session_state["sb_chla_slider"] = 30.0
    st.session_state["sb_tss_slider"] = 50.0
    st.session_state["map_overlay"] = OVERLAY_OPTIONS[0]
    st.session_state["selected_hotspot_id"] = None
    st.session_state["last_map_popup_handled"] = None
    st.session_state["hs_show_all"] = False


def _select_site_cb(site_id: str) -> None:
    st.session_state["sb_site_dropdown"] = site_id


def _render_missing_banner(title: str, missing_paths: list[str], extra_note: str = "") -> None:
    paths_html = "".join(f"<li><code>{escape(p)}</code></li>" for p in missing_paths)
    extra_html = f"<div style='margin-top:6px; opacity:0.85;'>{escape(extra_note)}</div>" if extra_note else ""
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


def _render_empty_window_state(
    water_body: dict[str, Any],
    avail_min: date,
    avail_max: date,
    start_iso: str,
    end_iso: str,
) -> None:
    st.markdown(
        f"""
<div class="aw-empty-state">
  <h3>No data for this lake and date range</h3>
  <p style="margin:0 0 8px 0;">
    <strong>{escape(water_body['lake_name'])}</strong> has no cloud-cleared Sentinel-2 passes between
    <code>{escape(start_iso)}</code> and <code>{escape(end_iso)}</code>.
  </p>
  <p style="margin:0; font-size:12.5px;">
    Available archive window: <code>{avail_min.isoformat()}</code> to <code>{avail_max.isoformat()}</code>
  </p>
</div>
""",
        unsafe_allow_html=True,
    )
    col_l, col_btn, col_r = st.columns([1, 1, 1])
    with col_btn:
        st.button(
            "Reset to Full Range",
            key=f"btn_empty_reset_{water_body['lake_id']}",
            type="primary",
            width="stretch",
            icon=":material/restart_alt:",
            on_click=_apply_date_preset_cb,
            args=("Full range", avail_min, avail_max),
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
    bundle: dict[str, Any],
    boundary: dict[str, Any] | None,
    overlay: str,
    risk_filter: str,
    theme_type: str,
) -> None:
    water_body = bundle["water_body"]
    latest_row = bundle["latest_row"]
    obs_date = bundle["obs_date"]
    active_hotspots = bundle["hotspots"]
    hotspots_error = bundle["hotspots_error"]
    live_entry = bundle["live_entry"]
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

    selected_hid: str | None = st.session_state.get("selected_hotspot_id")
    if selected_hid and active_hotspots and all(h.get("hotspot_id") != selected_hid for h in active_hotspots):
        selected_hid = None
        st.session_state["selected_hotspot_id"] = None

    map_col, side_col = st.columns([0.62, 0.38], gap="medium")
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
            selected_hotspot_id=selected_hid,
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
            pin_gen = int(st.session_state.get("map_pin_gen", 0))
            map_state = st_folium(
                fmap,
                width=None,
                height=520,
                use_container_width=True,
                returned_objects=["last_object_clicked_popup"],
                key=f"aw_map_{lake_id}_{layer_key}_{obs_date or 'none'}_{risk_filter}_{selected_hid or 'none'}_{pin_gen}",
            )
            raw_popup = (map_state or {}).get("last_object_clicked_popup")
            clicked_id = _match_clicked_hotspot(raw_popup, active_hotspots)
            popup_token = (lake_id, obs_date, layer_key, risk_filter, str(raw_popup)) if raw_popup else None
            if (
                clicked_id
                and popup_token is not None
                and popup_token != st.session_state.get("last_map_popup_handled")
                and clicked_id != st.session_state.get("selected_hotspot_id")
            ):
                st.session_state["last_map_popup_handled"] = popup_token
                st.session_state["selected_hotspot_id"] = clicked_id
                st.rerun()

    with side_col:
        def _fmt(v: Any, d: int = 2, unit: str = "") -> str:
            num = _finite_float(v)
            return f"{num:.{d}f}{unit}" if num is not None else "Unavailable"

        wpx = latest_row.get("water_pixel_count") if latest_row else None
        wpx_str = f"{int(wpx):,} px" if wpx is not None and _finite_float(wpx) is not None else "Unavailable"

        st.markdown(
            f"""
<div class="aw-panel">
  <div class="aw-panel-title">Scene Telemetry &middot; {escape(water_body['lake_name'])}</div>
  <div class="aw-kv-row"><span class="aw-kv-k">Observation Date</span><span class="aw-kv-v">{escape(obs_date or 'Unavailable')}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Cloud / Water Px</span><span class="aw-kv-v">{_fmt(latest_row.get('cloud_cover') if latest_row else None, 1, '%')} &middot; {wpx_str}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">NDWI / NDCI / NDTI</span><span class="aw-kv-v">{_fmt(latest_row.get('NDWI_med') if latest_row else None, 3)} / {_fmt(latest_row.get('NDCI_med') if latest_row else None, 3)} / {_fmt(latest_row.get('NDTI_med') if latest_row else None, 3)}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Chl-a / TSS Est.</span><span class="aw-kv-v">{_fmt(latest_row.get('chla_est_ug_l') if latest_row else None, 1, ' &micro;g/L')} &middot; {_fmt(latest_row.get('tss_est_mg_l') if latest_row else None, 1, ' mg/L')}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Anomaly Z / Rule</span><span class="aw-kv-v">{_fmt(latest_row.get('anomaly_score') if latest_row else None, 3)} &middot; {escape(str((latest_row or {}).get('risk_rule_triggered') or 'N/A'))}</span></div>
</div>
""",
            unsafe_allow_html=True,
        )

        hs_hdr_col, hs_cnt_col = st.columns([0.65, 0.35], vertical_alignment="bottom")
        with hs_hdr_col:
            st.markdown('<div class="aw-panel-title" style="margin-bottom:2px;">Ranked Hotspots</div>', unsafe_allow_html=True)
        with hs_cnt_col:
            if active_hotspots is not None:
                st.caption(f"{len(active_hotspots)} cluster(s)")

        if hotspots_error:
            st.error(f"Hotspots API request failed: {hotspots_error}")
        elif active_hotspots is None:
            _render_missing_banner(
                "Hotspot dataset unavailable",
                ["data/processed/spatial_hotspots.json"],
            )
        elif not active_hotspots:
            st.markdown(
                '<div class="aw-notice aw-notice--ok">No spatial hotspot clusters match the active filters for this observation date.</div>',
                unsafe_allow_html=True,
            )
        else:
            sorted_hs = sorted(
                active_hotspots,
                key=lambda h: _finite_float(h.get("severity_score")) or 0.0,
                reverse=True,
            )
            show_all = bool(st.session_state.get("hs_show_all", False))
            visible_hs = sorted_hs if show_all else sorted_hs[:DEFAULT_HOTSPOTS_LIMIT]

            with st.container(height=320, border=True):
                for idx, hs in enumerate(visible_hs, start=1):
                    hid = str(hs.get("hotspot_id") or "")
                    sev = _finite_float(hs.get("severity_score")) or 0.0
                    pct = max(4, min(100, int(round(sev * 100))))
                    tier = _hotspot_tier(sev)
                    fg, bg = risk_colors(tier, theme_type)
                    sig = str(hs.get("dominant_signal") or "unknown").replace("_", " ")
                    lat_str = _fmt(hs.get("lat"), 4, "N")
                    lon_str = _fmt(hs.get("lon"), 4, "E")
                    px_cnt = int(_finite_float(hs.get("pixel_count")) or 0)
                    is_sel = hid == selected_hid
                    row_cls = "aw-hs-row aw-hs-row--active" if is_sel else "aw-hs-row"

                    r_info, r_btn = st.columns([0.76, 0.24], gap="small", vertical_alignment="center")
                    with r_info:
                        st.markdown(
                            f"""
<div class="{row_cls}" style="border-left-color:{fg};">
  <div class="aw-hs-top">
    <span class="aw-hs-name" title="{escape(hid)}">#{idx} &middot; {escape(hid)}</span>
    <span class="aw-hs-badge" style="color:{fg}; background:{bg};">{tier} {sev:.2f}</span>
  </div>
  <div class="aw-hs-meta" title="{lat_str}, {lon_str} · {px_cnt} px · {escape(sig)}">{lat_str}, {lon_str} &middot; {px_cnt}px &middot; {escape(sig)}</div>
  <div class="aw-hs-bar"><div class="aw-hs-bar-fill" style="width:{pct}%; background:{fg};"></div></div>
</div>
""",
                            unsafe_allow_html=True,
                        )
                    with r_btn:
                        if st.button(
                            "Pinned" if is_sel else "Pin",
                            key=f"inspect_hs_{lake_id}_{obs_date}_{hid}",
                            type="primary" if is_sel else "secondary",
                            width="stretch",
                            help=f"Highlight {hid} on the map",
                        ):
                            if is_sel:
                                st.session_state["selected_hotspot_id"] = None
                                st.session_state["last_map_popup_handled"] = None
                                st.session_state["map_pin_gen"] = int(st.session_state.get("map_pin_gen", 0)) + 1
                            else:
                                st.session_state["selected_hotspot_id"] = hid
                            st.rerun()

            if len(sorted_hs) > DEFAULT_HOTSPOTS_LIMIT:
                toggle_lbl = (
                    f"Show top {DEFAULT_HOTSPOTS_LIMIT}"
                    if show_all
                    else f"Show more ({len(sorted_hs) - DEFAULT_HOTSPOTS_LIMIT} hidden)"
                )
                if st.button(toggle_lbl, key=f"btn_hs_more_{lake_id}_{obs_date}", width="stretch"):
                    st.session_state["hs_show_all"] = not show_all
                    st.rerun()

            if selected_hid:
                sel_hs = next((h for h in sorted_hs if h.get("hotspot_id") == selected_hid), None)
                if sel_hs:
                    rule_txt = str((latest_row or {}).get("risk_rule_triggered") or "Unavailable")
                    expl_txt = (latest_row or {}).get("risk_explanation") or (
                        ((latest_row or {}).get("supporting_evidence") or ["No additional notes."])[0]
                    )
                    st.markdown(
                        f"""
<div class="aw-panel" style="border-left:4px solid var(--aw-accent); margin-top:8px;">
  <div class="aw-panel-title" style="font-size:13.5px;">Selected Hotspot &middot; {escape(str(sel_hs.get('hotspot_id')))}</div>
  <div class="aw-kv-row"><span class="aw-kv-k">Coordinates</span><span class="aw-kv-v">{_fmt(sel_hs.get('lat'), 5)} N, {_fmt(sel_hs.get('lon'), 5)} E</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Severity / Size</span><span class="aw-kv-v">{_fmt(sel_hs.get('severity_score'), 3)} ({int(_finite_float(sel_hs.get('pixel_count')) or 0)} px)</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Peak NDCI / NDTI</span><span class="aw-kv-v">{_fmt(sel_hs.get('peak_ndci'), 4)} / {_fmt(sel_hs.get('peak_ndti'), 4)}</span></div>
  <div class="aw-kv-row"><span class="aw-kv-k">Triggered Rule</span><span class="aw-kv-v">{escape(rule_txt)}</span></div>
  <div style="font-size:12px; color:var(--aw-text-sub); margin-top:6px;">{escape(str(expl_txt))}</div>
</div>
""",
                        unsafe_allow_html=True,
                    )
                    if st.button("Clear hotspot pin", key=f"clear_hs_{lake_id}", width="stretch"):
                        st.session_state["selected_hotspot_id"] = None
                        st.session_state["last_map_popup_handled"] = None
                        st.session_state["map_pin_gen"] = int(st.session_state.get("map_pin_gen", 0)) + 1
                        st.rerun()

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
    bundle: dict[str, Any],
    chla_thresh: float,
    tss_thresh: float,
    z_thresh: float,
    model_choice: str,
    risk_filter: str,
    theme_type: str,
) -> None:
    water_body = bundle["water_body"]
    filtered_rows = bundle["records"]
    table_rows = bundle["table_rows"]
    pal = get_palette(theme_type)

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
  <strong>Data Provenance &amp; Anomaly Rule Note ({escape(water_body['lake_name'])} · {escape(bundle['start_iso'])} to {escape(bundle['end_iso'])}):</strong>
  Chl-a and TSS charts show <b>{escape(proxy_label)}</b> estimates (not laboratory measurements);
  NDWI, NDCI, and NDTI charts show <b>observed Sentinel-2 L2A scene medians</b>.
  Red diamond markers denote scenes flagged by the <b>{escape(anom_label)}</b> detector.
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
            line_color=pal["series_chla"],
            band_rgba="rgba(16, 185, 129, 0.14)",
            threshold_val=chla_thresh,
            threshold_label=f"Chl-a Cutoff ({chla_thresh:.0f})",
        ),
        dict(
            col="tss_est_mg_l",
            title=f"TSS ({proxy_label})",
            y_title="TSS (mg/L)",
            line_color=pal["series_tss"],
            band_rgba="rgba(217, 119, 6, 0.14)",
            threshold_val=tss_thresh,
            threshold_label=f"TSS Cutoff ({tss_thresh:.0f})",
        ),
        dict(
            col="NDWI_med",
            title="NDWI (Observed Sentinel-2 Median)",
            y_title="NDWI",
            line_color=pal["series_ndwi"],
        ),
        dict(
            col="NDCI_med",
            title="NDCI (Observed Sentinel-2 Median)",
            y_title="NDCI",
            line_color=pal["series_ndci"],
        ),
        dict(
            col="NDTI_med",
            title="NDTI (Observed Sentinel-2 Median)",
            y_title="NDTI",
            line_color=pal["series_ndti"],
        ),
        dict(
            col="anomaly_score",
            title=f"Anomaly Score ({z_short})",
            y_title="Z-Score",
            line_color=pal["series_anom"],
            threshold_val=z_thresh,
            threshold_label=f"Anomaly Cutoff (Z={z_thresh:.1f})",
        ),
    ]

    grid = st.grid(2, min_column_width=360, gap="medium")
    for idx, spec in enumerate(chart_specs):
        with grid.cell():
            fig = build_trend_chart(df, theme_type=theme_type, **spec)
            st.plotly_chart(
                fig,
                width="stretch",
                config=PLOTLY_CONFIG,
                key=f"trend_{site_key}_{bundle['start_iso']}_{bundle['end_iso']}_{model_choice}_{theme_type}_{idx}_{z_thresh:.1f}",
                alt=f"{spec['title']} time-series chart for {water_body['lake_name']}",
            )

    st.markdown('<div class="aw-panel-title">Anomaly Event Log</div>', unsafe_allow_html=True)
    anom_rows = [r for r in table_rows if r.get("is_anomaly")]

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
            f'<div class="aw-notice aw-notice--ok">No spectral anomalies exceeded Z &gt; {z_thresh:.1f}'
            + (f" for risk tier <b>{escape(risk_filter)}</b>" if risk_filter != "All" else "")
            + " during this window.</div>",
            unsafe_allow_html=True,
        )
        all_exp = st.expander(
            "View observations in selected window",
            expanded=False,
            key="aw_all_obs_exp",
            on_change="rerun",
        )
        if all_exp.open:
            with all_exp:
                if not table_rows:
                    st.info("No observations match the selected risk filter.")
                else:
                    st.dataframe(
                        pd.DataFrame(_to_table_rows(list(reversed(table_rows)))),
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
    bundle: dict[str, Any],
    model_choice: str,
    z_thresh: float,
    chla_thresh: float,
    tss_thresh: float,
    theme_type: str,
) -> None:
    water_body = bundle["water_body"]
    filtered_rows = bundle["records"]
    latest_row = bundle["latest_row"]
    obs_date = bundle["obs_date"]
    active_hotspots = bundle["raw_hotspots"]
    is_live_scene = bundle["is_live_scene"]
    lake_id = str(water_body["lake_id"])

    if not latest_row or not obs_date:
        st.info("No observations available in the selected window for incident reporting.")
        return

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

    col_title, col_regen = st.columns([0.74, 0.26], vertical_alignment="bottom")
    with col_title:
        st.caption(
            f"Site: {water_body['lake_name']} · Window: {bundle['start_iso']} to {bundle['end_iso']} · "
            f"Latest Pass: {obs_date} · Engine: {model_choice}"
        )
    with col_regen:
        force_regen = st.button(
            "Regenerate Summary",
            key=f"regen_summary_{lake_id}_{obs_date}",
            icon=":material/refresh:",
            width="stretch",
        )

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
                    report = _post_report_compat(
                        api_url,
                        lake_id,
                        date=obs_date,
                        include_llm_summary=True,
                        model=model_choice,
                        anomaly_thresh=z_thresh,
                        chla_bloom=chla_thresh,
                        tss_high=tss_thresh,
                        regenerate=force_regen,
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
        fg, bg = risk_colors(report.get("risk_level"), theme_type)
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
    <span class="aw-pill">Source: {escape(summary_source)}</span>
  </div>
  <div style="font-size:11.5px; font-weight:600; color:var(--aw-text-muted); text-transform:uppercase;">Affected Locations</div>
  <p style="margin:3px 0 10px 0; font-size:13.5px;">{escape(str(report['affected_location']))}</p>
  <div style="font-size:11.5px; font-weight:600; color:var(--aw-text-muted); text-transform:uppercase;">Supporting Quantitative Observations</div>
  <ul style="margin:4px 0 10px 18px; padding:0; font-size:13.5px;">{obs_bullets}</ul>
  <div style="font-size:11.5px; font-weight:600; color:var(--aw-text-muted); text-transform:uppercase;">Recommended Field Inspection Action</div>
  <p style="margin:3px 0 0 0; font-size:13.5px; font-weight:600; color:var(--aw-accent);">{escape(str(report['recommended_action']))}</p>
</div>
""",
            unsafe_allow_html=True,
        )

    raw_exp = st.expander(
        "Raw Validated Assessment JSON Viewer",
        expanded=False,
        key=f"aw_raw_report_exp_{lake_id}_{obs_date}",
        on_change="rerun",
    )
    if raw_exp.open:
        with raw_exp:
            st.json(report)

    with st.container(border=True):
        st.markdown('<div class="aw-panel-title" style="margin-bottom:4px;">Export Screening Deliverables</div>', unsafe_allow_html=True)
        st.caption(f"Exports reflect {water_body['lake_name']} ({filtered_rows[0]['date']} to {obs_date}, {len(filtered_rows)} observations).")
        pdf_bytes = _cached_pdf_bytes(
            water_body=water_body,
            report=report,
            latest_row=latest_row,
            model_choice=model_choice,
        )
        csv_bytes = _cached_csv_bytes(filtered_rows)

        exp_c1, exp_c2 = st.columns(2, gap="medium")
        with exp_c1:
            st.download_button(
                label="Download Inspection Report (.pdf)",
                data=pdf_bytes,
                file_name=f"{lake_id}_{obs_date}_inspection_report.pdf",
                mime="application/pdf",
                icon=":material/picture_as_pdf:",
                width="stretch",
                key=f"dl_pdf_{lake_id}_{bundle['start_iso']}_{obs_date}_{model_choice}",
            )
        with exp_c2:
            st.download_button(
                label="Download Monitoring Dataset (.csv)",
                data=csv_bytes,
                file_name=f"{lake_id}_{filtered_rows[0]['date']}_to_{obs_date}_timeseries.csv",
                mime="text/csv",
                icon=":material/table_view:",
                width="stretch",
                key=f"dl_csv_{lake_id}_{bundle['start_iso']}_{obs_date}_{model_choice}",
            )


def _render_tab_model_evaluation(
    *,
    api_url: str,
    bundle: dict[str, Any],
    model_choice: str,
    z_thresh: float,
    chla_thresh: float,
    tss_thresh: float,
    theme_type: str,
) -> None:
    water_body = bundle["water_body"]
    filtered_rows = bundle["records"]
    pal = get_palette(theme_type)

    if filtered_rows and not any(r.get("cnn_int8_chla") is not None for r in filtered_rows):
        try:
            full_obs = _load_filtered_api_bundle(
                api_url,
                str(water_body["lake_id"]),
                model_choice,
                float(z_thresh),
                float(chla_thresh),
                float(tss_thresh),
                include_all_models=True,
            )
            s_iso, e_iso = bundle["start_iso"], bundle["end_iso"]
            by_dt = {r["date"]: r for r in (full_obs.get("records") or [])}
            filtered_rows = [
                {
                    **r,
                    "cnn_int8_chla": by_dt.get(r["date"], {}).get("cnn_int8_chla", r.get("cnn_int8_chla")),
                    "cnn_int8_tss": by_dt.get(r["date"], {}).get("cnn_int8_tss", r.get("cnn_int8_tss")),
                    "cnn_int8_anomaly_score": by_dt.get(r["date"], {}).get("cnn_int8_anomaly_score", r.get("cnn_int8_anomaly_score")),
                }
                if s_iso <= str(r.get("date") or "") <= e_iso
                else r
                for r in filtered_rows
            ]
        except BackendAPIError:
            pass

    # 1. Site & Date-Window Model Telemetry (wired directly to lake & date range)
    st.markdown(
        f'<div class="aw-panel-title">Active Site &amp; Window Model Telemetry &middot; '
        f'{escape(water_body["lake_name"])} ({escape(bundle["start_iso"])} to {escape(bundle["end_iso"])})</div>',
        unsafe_allow_html=True,
    )
    if filtered_rows:
        df_win = pd.DataFrame(filtered_rows)
        mean_chla = _mean_or_none([r.get("chla_est_ug_l") for r in filtered_rows])
        mean_tss = _mean_or_none([r.get("tss_est_mg_l") for r in filtered_rows])
        mean_z = _mean_or_none([r.get("anomaly_score") for r in filtered_rows])
        anom_rate = (bundle["anom_count"] / len(filtered_rows)) * 100.0 if filtered_rows else 0.0

        m1, m2, m3, m4 = st.columns(4, gap="small")
        m1.metric("Window Scenes", f"{len(filtered_rows)}", help="Valid cloud-cleared Sentinel-2 passes in the selected range.")
        m2.metric("Mean Chl-a / TSS", f"{mean_chla:.1f} / {mean_tss:.1f}" if mean_chla is not None and mean_tss is not None else "N/A", help="Active engine mean Chl-a (µg/L) and TSS (mg/L) across the selected window.")
        m3.metric("Mean Anomaly Z", f"{mean_z:.3f}" if mean_z is not None else "N/A", help="Mean anomaly score / residual Z-score in the selected window.")
        m4.metric("Window Anomaly Rate", f"{anom_rate:.1f}%", help=f"Percentage of scenes exceeding active Z cutoff ({bundle['anom_count']}/{len(filtered_rows)}).")

        cmp_col, tbl_col = st.columns([0.58, 0.42], gap="medium")
        with cmp_col:
            st.plotly_chart(
                build_site_model_comparison_chart(
                    df_win,
                    lake_name=water_body["lake_name"],
                    theme_type=theme_type,
                ),
                width="stretch",
                config=PLOTLY_CONFIG,
                key=f"eval_win_{water_body['lake_id']}_{bundle['start_iso']}_{bundle['end_iso']}_{theme_type}",
                alt=f"Model engine comparison on {water_body['lake_name']} for {bundle['start_iso']} to {bundle['end_iso']}",
            )
        with tbl_col:
            win_rows = []
            for label, c_col, t_col, z_col in (
                ("Baseline RF + MAD", "baseline_chla", "baseline_tss", "baseline_anomaly_score"),
                ("CNN-LSTM (ONNX FP32)", "cnn_chla", "cnn_tss", "cnn_anomaly_score"),
                ("CNN-LSTM (ONNX INT8)", "cnn_int8_chla", "cnn_int8_tss", "cnn_int8_anomaly_score"),
            ):
                mc = _mean_or_none([r.get(c_col) for r in filtered_rows])
                mt = _mean_or_none([r.get(t_col) for r in filtered_rows])
                mz = _mean_or_none([r.get(z_col) for r in filtered_rows])
                win_rows.append(
                    {
                        "Model Engine": label + (" (Active)" if model_choice.lower().startswith(label.split()[0].lower()) and (("int8" in label.lower()) == ("int8" in model_choice.lower())) else ""),
                        "Mean Chl-a": round(mc, 2) if mc is not None else None,
                        "Mean TSS": round(mt, 2) if mt is not None else None,
                        "Mean Z": round(mz, 3) if mz is not None else None,
                    }
                )
            st.dataframe(
                pd.DataFrame(win_rows),
                width="stretch",
                hide_index=True,
                alt=f"Window model summary for {water_body['lake_name']}",
            )
    else:
        st.info(f"No observations in {bundle['start_iso']} to {bundle['end_iso']} for {water_body['lake_name']}.")

    # 2. Global Benchmark & GLORIA Provenance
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
        return f"{format(num, fmt)}{suffix}" if num is not None else "Unavailable"

    st.markdown(
        """
<div class="aw-notice aw-notice--info" style="margin-top:8px;">
  <strong>Global Evaluation Provenance &amp; Ground-Truth Distinction:</strong>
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
  <div class="aw-card"><div class="aw-card-accent" style="background:{pal['series_chla']};"></div><div class="aw-card-label">Day 2 GLORIA Chl-a R&sup2; (log)</div><div class="aw-card-value">{r2_log_val}</div><div class="aw-card-desc">Actual lab matchups · test n={escape(str(n_test if n_test is not None else 'N/A'))}</div></div>
  <div class="aw-card"><div class="aw-card-accent" style="background:{pal['accent_primary']};"></div><div class="aw-card-label">Day 3 CNN-LSTM Chl-a R&sup2;</div><div class="aw-card-value">{cnn_r2_val}</div><div class="aw-card-desc">Sentinel-2 proxy test n=32 vs Persistence</div></div>
  <div class="aw-card"><div class="aw-card-accent" style="background:{pal['accent_violet']};"></div><div class="aw-card-label">Best Anomaly F1 (Semi-Synthetic)</div><div class="aw-card-value">{best_f1_val}</div><div class="aw-card-desc">Day 2 Rolling MAD (n=64; Recall {recall_txt})</div></div>
  <div class="aw-card"><div class="aw-card-accent" style="background:{pal['accent_teal']};"></div><div class="aw-card-label">ONNX FP32 Mean Latency</div><div class="aw-card-value">{lat_val}</div><div class="aw-card-desc">Selected format · Size {size_val}</div></div>
</div>
""",
            unsafe_allow_html=True,
        )

        eval_grid = st.grid(3, min_column_width=320, gap="medium")
        if persist_rows:
            with eval_grid.cell():
                st.plotly_chart(
                    build_regression_comparison_chart(persist_rows, theme_type=theme_type),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    alt="CNN-LSTM vs Persistence R-squared comparison",
                )
                st.caption("Global held-out test split (t=24..31 across all 4 sites). Chl-a and TSS targets are Day 2 RF proxies.")
        if anom_cmp.get("day2_rolling_mad") and anom_cmp.get("cnn_lstm_residual"):
            with eval_grid.cell():
                st.plotly_chart(
                    build_anomaly_benchmark_chart(anom_cmp["day2_rolling_mad"], anom_cmp["cnn_lstm_residual"], theme_type=theme_type),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    alt="Semi-synthetic anomaly detection benchmark comparison",
                )
                st.caption("Evaluated on 32 normal scenes + 32 simulated plumes (semi-synthetic benchmark, not lab ground truth).")
        if sizes and b1:
            with eval_grid.cell():
                st.plotly_chart(
                    build_latency_size_chart(sizes, b1, theme_type=theme_type),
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

        lim_exp = st.expander(
            "Dataset Provenance & Known Benchmark Limitations",
            expanded=False,
            key="aw_lim_exp",
            on_change="rerun",
        )
        if lim_exp.open:
            with lim_exp:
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
                build_gloria_scatter_chart(scatter_df, theme_type=theme_type),
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="GLORIA in-situ Chl-a vs TSS scatter plot",
            )

        sample_df: pd.DataFrame = gloria_data.get("sample_df", pd.DataFrame())
        if not sample_df.empty:
            gloria_exp = st.expander(
                "Inspect QC-Passed GLORIA Sample Table (Top 200 rows)",
                expanded=False,
                key="aw_gloria_sample_exp",
                on_change="rerun",
            )
            if gloria_exp.open:
                with gloria_exp:
                    st.dataframe(sample_df, width="stretch", hide_index=True, alt="GLORIA sample table")
    else:
        _render_missing_banner(
            "GLORIA calibration dataset missing on backend",
            ["data/processed/gloria_cleaned.csv", "data/raw/gloria/GLORIA_meta_and_lab.csv"],
        )


def main() -> None:
    st.set_page_config(
        page_title="AquaWatch Sentinel · Water Quality Monitoring",
        page_icon=":material/satellite_alt:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    theme_type = str(getattr(getattr(st.context, "theme", None), "type", None) or "light").lower()
    st.markdown(get_theme_css(theme_type), unsafe_allow_html=True)
    st.html(get_floating_nav_html(theme_type), unsafe_allow_javascript=True)

    api_url = get_api_base_url()

    spinner_msg = (
        "Connecting to local AquaWatch backend..."
        if is_local_backend_url(api_url)
        else "Connecting to AquaWatch backend. The cloud server may take up to 60 seconds to wake up..."
    )
    retry_token = int(st.session_state.get("backend_retry_token", 0))
    try:
        with st.spinner(spinner_msg):
            health = _cached_fetch_health(api_url, retry_token)
            registry, _ = fetch_water_bodies(api_url)
    except BackendAPIError as exc:
        st.error(f"Backend Connection Failed ({api_url}): {exc.detail}")
        if st.button("Retry Connection", key="btn_retry_backend_boot", icon=":material/refresh:"):
            _cached_fetch_health.clear()
            fetch_water_bodies.clear()
            st.session_state["backend_retry_token"] = retry_token + 1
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

    if st.session_state.get("sb_site_dropdown") not in registry:
        st.session_state["sb_site_dropdown"] = site_ids[0]

    date_incomplete_hint: str | None = None
    date_order_warning: str | None = None

    with st.sidebar:
        st.markdown(
            """
<div class="aw-sidebar-brand">
  <span class="aw-sidebar-badge">AquaWatch Observatory</span>
  <div class="aw-sidebar-title">AquaWatch Sentinel</div>
  <div class="aw-sidebar-sub">Spatio-Temporal Water Screening</div>
</div>
""",
            unsafe_allow_html=True,
        )

        # --- Section 1: Location ---
        st.markdown('<div class="aw-sidebar-section">Location</div>', unsafe_allow_html=True)
        search_query = (
            st.text_input(
                "Search water body",
                placeholder="Search lake, river, or city...",
                type="search",
                icon=":material/search:",
                key="sb_site_search",
                label_visibility="collapsed",
            )
            or ""
        ).strip()

        current_site = str(st.session_state.get("sb_site_dropdown") or site_ids[0])
        matched_ids, match_mode = search_sites(registry, search_query)
        if match_mode == "none":
            st.warning(f'No matching water body found for "{search_query}". Keeping current selection.')
            dropdown_options = [current_site]
        elif match_mode in ("exact_or_partial", "fuzzy"):
            if match_mode == "fuzzy":
                suggestions = ", ".join(registry[sid]["lake_name"] for sid in matched_ids[:3])
                st.caption(f"Closest match: {suggestions}")
                for sid in matched_ids[:2]:
                    if sid != current_site:
                        st.button(
                            f"Switch to {registry[sid]['lake_name']}",
                            key=f"suggest_{sid}",
                            width="stretch",
                            on_click=_select_site_cb,
                            args=(sid,),
                        )
            else:
                st.caption(f"Showing {len(matched_ids)} matching site(s)")
            dropdown_options = matched_ids if current_site in matched_ids else [current_site] + matched_ids
        else:
            dropdown_options = site_ids

        if st.session_state.get("sb_site_dropdown") not in dropdown_options:
            st.session_state["sb_site_dropdown"] = dropdown_options[0]

        chosen_site = str(
            st.selectbox(
                "Water body",
                options=dropdown_options,
                format_func=lambda sid: f"{registry[sid]['lake_name']} ({registry[sid]['city']})",
                key="sb_site_dropdown",
                help="Select a monitored lake or river stretch. Re-centres map and updates all panels.",
            )
        )

        live_store: dict[str, dict[str, Any]] = st.session_state.get("live_fetched_data") or {}
        avail_min, avail_max, model_options = _get_lake_archive_meta(
            api_url,
            chosen_site,
            live_store.get(chosen_site),
        )

        # Detect lake switch BEFORE rendering date_input so min_value/max_value & value never collide
        lake_changed = chosen_site != st.session_state.get("last_lake_id")
        if lake_changed:
            st.session_state["last_lake_id"] = chosen_site
            st.session_state["selected_hotspot_id"] = None
            st.session_state["last_map_popup_handled"] = None
            st.session_state["hs_show_all"] = False
            st.session_state["fetch_notice"] = None

            active_preset = str(st.session_state.get("date_preset") or "Full range")
            if active_preset in DATE_PRESETS:
                new_s, new_e = _compute_preset_range(active_preset, avail_min, avail_max)
            else:
                clamped = _clamp_date_tuple(st.session_state.get("date_range"), avail_min, avail_max)
                new_s, new_e = clamped if len(clamped) == 2 else (avail_min, avail_max)
            st.session_state["date_range"] = (new_s, new_e)
            st.session_state["active_start_date"] = new_s
            st.session_state["active_end_date"] = new_e
        else:
            st.session_state["date_range"] = _clamp_date_tuple(
                st.session_state.get("date_range"),
                avail_min,
                avail_max,
            )

        # --- Section 2: Date Range ---
        st.markdown('<div class="aw-sidebar-section">Date Range</div>', unsafe_allow_html=True)
        p_row1 = st.columns(2, gap="small")
        p_row2 = st.columns(2, gap="small")
        preset_cells = [
            (p_row1[0], "Last 7 days"),
            (p_row1[1], "Last 30 days"),
            (p_row2[0], "Last 90 days"),
            (p_row2[1], "Full range"),
        ]
        cur_preset = st.session_state.get("date_preset")
        for cell, p_name in preset_cells:
            with cell:
                st.button(
                    p_name,
                    key=f"preset_{p_name.lower().replace(' ', '_')}",
                    type="primary" if cur_preset == p_name else "secondary",
                    width="stretch",
                    on_click=_apply_date_preset_cb,
                    args=(p_name, avail_min, avail_max),
                )

        raw_date_val = st.date_input(
            "Observation window",
            min_value=avail_min,
            max_value=avail_max,
            key="date_range",
            format="YYYY-MM-DD",
            on_change=_on_date_range_change_cb,
            args=(avail_min, avail_max),
            help=f"Available Sentinel-2 archive for {registry[chosen_site]['lake_name']}: {avail_min.isoformat()} to {avail_max.isoformat()}.",
        )

        # Safely handle 0, 1, or 2 dates returned in range mode
        if isinstance(raw_date_val, date) and not isinstance(raw_date_val, datetime):
            date_incomplete_hint = f"Start selected ({raw_date_val.isoformat()}). Select an end date."
        elif isinstance(raw_date_val, (tuple, list)):
            if len(raw_date_val) == 2:
                d_s, d_e = raw_date_val[0], raw_date_val[1]
                if d_s > d_e:
                    date_order_warning = "Start date cannot be after end date. Retaining previous valid range."
                else:
                    if (
                        d_s != st.session_state.get("active_start_date")
                        or d_e != st.session_state.get("active_end_date")
                    ):
                        st.session_state["selected_hotspot_id"] = None
                    st.session_state["active_start_date"] = d_s
                    st.session_state["active_end_date"] = d_e
                    matched_preset = next(
                        (p for p in DATE_PRESETS if _compute_preset_range(p, avail_min, avail_max) == (d_s, d_e)),
                        "Custom",
                    )
                    st.session_state["date_preset"] = matched_preset
            elif len(raw_date_val) == 1:
                date_incomplete_hint = f"Start selected ({raw_date_val[0].isoformat()}). Select an end date."
            else:
                date_incomplete_hint = "Select a start and end date."

        if date_incomplete_hint:
            st.info(date_incomplete_hint, icon=":material/event:")
        if date_order_warning:
            st.warning(date_order_warning, icon=":material/warning:")

        # --- Section 3: Filters ---
        st.markdown('<div class="aw-sidebar-section">Filters</div>', unsafe_allow_html=True)
        if st.session_state.get("sb_model_select") not in model_options:
            st.session_state["sb_model_select"] = model_options[0]

        chosen_model = str(
            st.selectbox(
                "Model engine",
                options=model_options,
                key="sb_model_select",
                help="Select inference model: ONNX CNN-LSTM (spatio-temporal residual anomaly) or Day 2 Random Forest + MAD Z-Score.",
            )
        )

        risk_filter = str(
            st.segmented_control(
                "Risk tier filter",
                options=list(RISK_FILTER_OPTIONS),
                key="sb_risk_filter",
                required=True,
                width="stretch",
                help="Filter map hotspot markers and anomaly tables by deterministic severity tier.",
            )
            or "All"
        )

        with st.expander("Screening thresholds", expanded=False):
            chosen_z = float(
                st.slider(
                    "Anomaly Z-score cutoff",
                    1.5,
                    3.5,
                    step=0.1,
                    key="sb_z_slider",
                    help="Modified Z-score cutoff above which a satellite observation is flagged as an anomaly (default 2.0).",
                )
            )
            chosen_chla = float(
                st.slider(
                    "Chl-a reference (µg/L)",
                    10.0,
                    80.0,
                    step=2.5,
                    key="sb_chla_slider",
                    help="Chlorophyll-a algal bloom screening reference line on trend charts.",
                )
            )
            chosen_tss = float(
                st.slider(
                    "TSS reference (mg/L)",
                    15.0,
                    120.0,
                    step=5.0,
                    key="sb_tss_slider",
                    help="Total Suspended Solids turbidity reference line on trend charts.",
                )
            )

        st.markdown('<div class="aw-sidebar-section">Map Layer</div>', unsafe_allow_html=True)
        chosen_overlay = str(
            st.radio(
                "Map overlay",
                options=OVERLAY_OPTIONS,
                key="map_overlay",
                label_visibility="collapsed",
                help="NDWI: Normalized Difference Water Index; NDCI: Chlorophyll red-edge index; NDTI: Turbidity index.",
            )
        )

        st.button(
            "Reset filters",
            key="btn_reset_filters",
            icon=":material/restart_alt:",
            width="stretch",
            on_click=_reset_filters_cb,
            args=(avail_min, avail_max, model_options),
        )

        active_site = registry[chosen_site]
        st.markdown(
            f"""
<div class="aw-selected-site-card">
  <strong>Active: {escape(active_site['lake_name'])}</strong>
  <span>{escape(active_site['city'])} &middot; {escape(str(active_site.get('site_type', 'lake')).title())}</span><br/>
  <span style="color:#94A3B8;">Archive: {avail_min.isoformat()} &ndash; {avail_max.isoformat()}</span>
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="aw-sidebar-section">Live Satellite Sync</div>', unsafe_allow_html=True)
        fetch_clicked = st.button(
            "Fetch Latest Scene",
            key="btn_fetch_latest",
            icon=":material/satellite_alt:",
            width="stretch",
        )

    water_body = registry[chosen_site]
    active_start: date = st.session_state["active_start_date"]
    active_end: date = st.session_state["active_end_date"]
    # Keep active bounds clamped to selected lake archive
    if active_start < avail_min:
        active_start = avail_min
    if active_end > avail_max:
        active_end = avail_max
    if active_start > active_end:
        active_start, active_end = avail_min, avail_max

    if fetch_clicked:
        with st.status(
            f"Querying Planetary Computer & scoring latest Sentinel-2 L2A scene for {water_body['lake_name']} via backend...",
            expanded=True,
        ) as status_box:
            try:
                fetch_res = post_fetch_latest_scene(api_url, chosen_site)
                if fetch_res.get("updated"):
                    live_store = dict(st.session_state.get("live_fetched_data") or {})
                    live_store[chosen_site] = fetch_res
                    st.session_state["live_fetched_data"] = live_store
                    new_dt = _parse_iso((fetch_res.get("record") or {}).get("date"))
                    if new_dt and new_dt > active_end:
                        st.session_state["active_end_date"] = new_dt
                        st.session_state["date_range"] = (active_start, new_dt)
                    st.session_state["fetch_notice"] = ("ok", fetch_res["message"])
                    status_box.update(label="New Sentinel-2 L2A scene processed!", state="complete")
                    st.rerun()
                else:
                    st.session_state["fetch_notice"] = ("warn", fetch_res["message"])
                    status_box.update(label="Previous valid observation retained", state="complete")
            except BackendAPIError as exc:
                st.session_state["fetch_notice"] = ("error", f"Live scene refresh failed: {exc.detail}")
                status_box.update(label="Backend refresh failed", state="error")

    fetch_notice = st.session_state.get("fetch_notice")
    if fetch_notice:
        level, msg = fetch_notice
        if level == "ok":
            st.success(msg)
        elif level == "error":
            st.error(msg)
        else:
            st.info(msg)

    if chosen_model.startswith("Unavailable"):
        st.warning("No executable model artifacts were reported by backend. Displaying available telemetry only.")

    current_nav = str(st.session_state.get("main_nav") or "overview")
    need_all_models = current_nav == "eval" or ("int8" in chosen_model.lower())

    with st.spinner(f"Loading data for {water_body['lake_name']} ({active_start.isoformat()} to {active_end.isoformat()})..."):
        try:
            bundle = get_filtered_data(
                api_url,
                chosen_site,
                active_start,
                active_end,
                water_body=water_body,
                model_choice=chosen_model,
                z_thresh=chosen_z,
                chla_thresh=chosen_chla,
                tss_thresh=chosen_tss,
                risk_filter=risk_filter,
                live_entry=(st.session_state.get("live_fetched_data") or {}).get(chosen_site),
                include_all_models=need_all_models,
            )
        except BackendAPIError as exc:
            st.error(f"Failed to retrieve observations for {water_body['lake_name']} from backend: {exc.detail}")
            return

    filtered_rows = bundle["records"]
    latest_row = bundle["latest_row"]
    obs_date = bundle["obs_date"]
    active_hotspots = bundle["hotspots"]
    boundary = water_body.get("boundary")
    is_live_scene = bundle["is_live_scene"]

    has_sentinel = len(filtered_rows) > 0
    has_hotspots = active_hotspots is not None
    data_complete = has_sentinel and has_hotspots and boundary is not None
    if not filtered_rows:
        status_label = "No scenes in selected range"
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
            model_engine=chosen_model,
            cloud_cover=latest_row.get("cloud_cover") if latest_row else None,
            water_pixels=latest_row.get("water_pixel_count") if latest_row else None,
        ),
        unsafe_allow_html=True,
    )

    active_high_cnt = (
        sum(1 for h in active_hotspots if (_finite_float(h.get("severity_score")) or 0.0) >= 0.70)
        if active_hotspots is not None
        else 0
    )
    st.markdown(
        render_active_filters_strip(
            lake_name=water_body["lake_name"],
            start_date_str=active_start.strftime("%d %b %Y"),
            end_date_str=active_end.strftime("%d %b %Y"),
            scene_count=len(filtered_rows),
            hotspot_count=len(active_hotspots) if active_hotspots is not None else 0,
            high_risk_count=active_high_cnt,
            risk_filter=risk_filter,
            model_choice=chosen_model,
        ),
        unsafe_allow_html=True,
    )
    st.markdown(render_disclaimer(), unsafe_allow_html=True)

    chla_latest = latest_row.get("chla_est_ug_l") if latest_row else None
    tss_latest = latest_row.get("tss_est_mg_l") if latest_row else None
    chla_delta = _median_delta_pct([r.get("chla_est_ug_l") for r in filtered_rows], chla_latest)
    tss_delta = _median_delta_pct([r.get("tss_est_mg_l") for r in filtered_rows], tss_latest)
    anom_count = bundle["anom_count"] if filtered_rows else None

    low_m = chosen_model.lower()
    if low_m.startswith("baseline"):
        anom_note = f"Trailing MAD Z > {chosen_z:.1f}"
    elif "int8" in low_m:
        anom_note = f"CNN-LSTM INT8 residual Z > {chosen_z:.1f}"
    else:
        anom_note = f"CNN-LSTM FP32 residual Z > {chosen_z:.1f}"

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
            high_sev_hotspots=bundle["high_sev_hotspots"],
            total_hotspots=bundle["total_hotspots"],
            latest_date=obs_date,
            cloud_cover=latest_row.get("cloud_cover") if latest_row else None,
            avg_ndwi=_mean_or_none([r.get("NDWI_med") for r in filtered_rows]),
            avg_ndci=_mean_or_none([r.get("NDCI_med") for r in filtered_rows]),
            avg_ndti=_mean_or_none([r.get("NDTI_med") for r in filtered_rows]),
            valid_water_px=latest_row.get("water_pixel_count") if latest_row else None,
            mean_water_px=_mean_or_none([r.get("water_pixel_count") for r in filtered_rows]),
            avg_risk_score=bundle["avg_risk_score"],
            theme_type=theme_type,
        ),
        unsafe_allow_html=True,
    )

    if not filtered_rows:
        _render_empty_window_state(
            water_body,
            avail_min,
            avail_max,
            active_start.isoformat(),
            active_end.isoformat(),
        )
        return

    high_cnt = bundle["high_sev_hotspots"] or 0
    tot_cnt = bundle["total_hotspots"] or 0
    anom_cnt = bundle["anom_count"] or 0
    latest_lvl = str((latest_row or {}).get("risk_level") or "LOW")

    def _nav_label(opt: str) -> str:
        if opt == "overview":
            badge = f" · {high_cnt} High" if high_cnt > 0 else f" · {tot_cnt}"
            return f":material/map: 1. Overview & Hotspots ({badge.lstrip(' · ')})"
        if opt == "trends":
            return f":material/show_chart: 2. Trends & Anomalies ({anom_cnt})"
        if opt == "report":
            return f":material/assignment: 3. Incident Report & Exports ({latest_lvl})"
        return ":material/analytics: 4. Model Evaluation"

    active_nav = str(
        st.segmented_control(
            "Dashboard section",
            options=list(NAV_OPTIONS),
            format_func=_nav_label,
            key="main_nav",
            required=True,
            wrap=False,
            width="stretch",
            label_visibility="collapsed",
        )
        or "overview"
    )

    if active_nav == "overview":
        _render_tab_overview_map(
            api_url=api_url,
            bundle=bundle,
            boundary=boundary,
            overlay=chosen_overlay,
            risk_filter=risk_filter,
            theme_type=theme_type,
        )
    elif active_nav == "trends":
        _render_tab_trends_anomalies(
            bundle=bundle,
            chla_thresh=chosen_chla,
            tss_thresh=chosen_tss,
            z_thresh=chosen_z,
            model_choice=chosen_model,
            risk_filter=risk_filter,
            theme_type=theme_type,
        )
    elif active_nav == "report":
        _render_tab_incident_report(
            api_url=api_url,
            bundle=bundle,
            model_choice=chosen_model,
            z_thresh=chosen_z,
            chla_thresh=chosen_chla,
            tss_thresh=chosen_tss,
            theme_type=theme_type,
        )
    else:
        _render_tab_model_evaluation(
            api_url=api_url,
            bundle=bundle,
            model_choice=chosen_model,
            z_thresh=chosen_z,
            chla_thresh=chosen_chla,
            tss_thresh=chosen_tss,
            theme_type=theme_type,
        )


if __name__ == "__main__":
    main()
