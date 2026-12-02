"""Water Quality Monitoring dashboard (Streamlit + Folium + Plotly).

Implements the Cartographic Hydro-Observatory specification.
Run from the repo root:   streamlit run frontend/app.py
Standalone (no backend):  USE_MOCK=1 streamlit run frontend/app.py
"""
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from frontend import api_client as api
from frontend.components import charts
from frontend.components.kpi_cards import render_kpis
from frontend.components.map_view import build_map
from frontend.utils.theme import CSS, LEVEL_COLORS
from shared.llm_summary import SOURCE_LABELS
from shared.report_generator import DISCLAIMER, build_history_csv, build_pdf_report

st.set_page_config(
    page_title="Hydro-Observatory · Water Quality Monitor",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CSS, unsafe_allow_html=True)

DEFAULTS = {"tss_high": 100.0, "chla_bloom": 56.0, "anomaly_z": 2.0}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("active_params", None)
st.session_state.setdefault("flash_kpis", False)


def _reset_thresholds() -> None:
    for _key, _value in DEFAULTS.items():
        st.session_state[_key] = _value


# ------------------------------------------------------------------ sidebar
STATE_COLOR = {"green": "#2D6A4F", "amber": "#B4690E", "red": "#B83B28"}
with st.sidebar:
    st.markdown("### 🌊 Hydro-Observatory")
    health = api.check_health()
    st.markdown(
        f'<span class="wq-dot" style="background:{STATE_COLOR[health["state"]]}"></span>**{health["detail"]}**',
        unsafe_allow_html=True,
    )

    wb_resp, wb_err = None, None
    try:
        wb_resp = api.get_water_bodies()
    except api.ApiError as e:
        wb_err = str(e)
    if wb_err:
        st.warning(
            f"{wb_err}\n\nStart the backend (`uvicorn backend.main:app --port 8000`, or the dev stand-in "
            "`uvicorn dev_tools.mock_backend.main:app --port 8000`) or run with `USE_MOCK=1`."
        )
        if st.button("Retry Connection", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        st.stop()

    lakes = {b["id"]: b for b in wb_resp["water_bodies"]}
    lake_ids = list(lakes)

    st.markdown('<div class="wq-label">Water Body Selector</div>', unsafe_allow_html=True)
    sel_lake = st.selectbox(
        "Select Lake / River",
        lake_ids,
        format_func=lambda i: f'{lakes[i]["name"]} · {lakes[i]["city"]}',
        label_visibility="collapsed",
    )

    with st.form("analysis_form"):

        st.markdown('<div class="wq-label" style="margin-top:8px">Observation Window</div>', unsafe_allow_html=True)
        default_end = date.today()
        default_start = default_end - timedelta(days=540)
        date_range = st.date_input(
            "Date range",
            value=(default_start, default_end),
            label_visibility="collapsed",
        )

        st.markdown('<div class="wq-label" style="margin-top:8px">Model Engine</div>', unsafe_allow_html=True)
        model_engine = st.selectbox(
            "Model Engine",
            ["CNN-LSTM (ONNX INT8)", "CNN-LSTM (ONNX FP32)", "Baseline (RF / Ridge + Z-Score)"],
            label_visibility="collapsed",
        )

        with st.expander("Threshold Rules", expanded=False):
            z_val = st.slider(
                "Z-score cutoff",
                1.5, 3.5,
                step=0.1,
                key="anomaly_z",
                help="Default 2.0: flags observations exceeding rolling baseline Z-score.",
            )
            chla_val = st.slider(
                "Chl-a alert (µg/L)",
                10.0, 300.0,
                step=2.0,
                key="chla_bloom",
                help="Default 56 µg/L: Carlson TSI = 70 (hypereutrophic).",
            )
            tss_val = st.slider(
                "TSS alert (mg/L)",
                15.0, 400.0,
                step=5.0,
                key="tss_high",
                help="Default 100 mg/L: CPCB general discharge standard.",
            )

        submitted = st.form_submit_button("Run Analysis", type="primary", width="stretch")

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2 and date_range[0] < date_range[1]:
        d_start, d_end = date_range[0], date_range[1]
    else:
        d_start, d_end = default_start, default_end

    st.session_state["active_params"] = {
        "lake_id": sel_lake,
        "start_date": d_start.isoformat(),
        "end_date": d_end.isoformat(),
        "model_engine": model_engine,
        "tss_high": tss_val,
        "chla_bloom": chla_val,
        "anomaly_z": z_val,
    }
    st.session_state["flash_kpis"] = bool(submitted)

    st.button("Reset Thresholds", on_click=_reset_thresholds, width="stretch")

    st.divider()
    st.markdown('<div class="wq-label">Map Overlay Layer</div>', unsafe_allow_html=True)
    overlay_layer = st.radio(
        "Map Overlay Layer",
        ["Hotspot Risk", "NDWI Water Mask", "NDCI Chlorophyll-a", "NDTI Turbidity"],
        label_visibility="collapsed",
    )

    st.divider()
    active = st.session_state["active_params"]
    lake_id = active["lake_id"]
    THR = {
        "tss_high": active["tss_high"],
        "chla_bloom": active["chla_bloom"],
        "anomaly_z": active["anomaly_z"],
    }

    if st.button("🛰️ Fetch Live Scene", width="stretch"):
        with st.status("Querying Sentinel-2 → Applying SCL cloud mask → Running ONNX inference…", expanded=True) as status:
            try:
                res = api.trigger_refresh(lake_id)
                status.update(
                    label=f'{res.get("status", "Done").replace("_", " ").title()}: {res.get("message", "")} (latest scene {res.get("latest_scene_date", "n/a")})',
                    state="complete",
                )
            except api.ApiError as e:
                status.update(label=f"Fetch failed: {e}", state="error")

    st.caption(f'Data: {"mock" if api.USE_MOCK else "backend"} · Engine: {active["model_engine"]} · cache {api.CACHE_TTL_S}s')

# ------------------------------------------------------------------ data
try:
    analysis = api.get_analysis(lake_id, **THR)
    ts = api.get_timeseries(lake_id)
except api.ApiError as e:
    st.error(str(e))
    st.stop()

regen_key = (lake_id, tuple(THR.values()))
regen = st.session_state.get("regen", {})
shown = analysis | regen[regen_key] if regen_key in regen else analysis

# ------------------------------------------------------------------ persistent header & KPI strip
wb = lakes[lake_id]
st.title(f'{wb["name"]}')
st.caption(
    f'{wb["city"]} · Observation {analysis["observation_date"]} · '
    f'Source: {analysis.get("data_source")} · Engine: {active["model_engine"]}'
)
if analysis.get("data_source") == "mock":
    st.warning(
        "Mock data: calibrated to notebook statistics, not live Sentinel-2 observations. "
        "Copy `data/processed/sentinel_final_predictions.csv` into the repo to switch to real data."
    )
st.markdown(f'<div class="wq-disclaimer">⚠ {DISCLAIMER}</div>', unsafe_allow_html=True)

anomaly_total = sum(1 for o in ts["observations"] if o.get("is_anomaly"))
render_kpis(shown, anomaly_total, observations=ts["observations"], flash=st.session_state.get("flash_kpis", False))
st.session_state["flash_kpis"] = False

tab_over, tab_trend, tab_rep, tab_eval = st.tabs(
    ["1. Map & Hotspots", "2. Trends & Anomalies", "3. Incident Report & Exports", "4. Model Eval"]
)

# ------------------------------------------------------------------ tab 1: map & hotspots
with tab_over:
    c_map, c_side = st.columns([68, 32], gap="medium")
    with c_map:
        st.markdown(f"**Interactive Spatial Map · {overlay_layer}**")
        st_folium(
            build_map(shown),
            width=None,
            height=500,
            returned_objects=["last_object_clicked_popup"],
            key=f"map_{lake_id}_{overlay_layer}",
        )
        if not shown["hotspots"]:
            st.caption("No hotspots extracted for this pass.")
        elif shown.get("hotspot_source") == "mock":
            st.caption("Hotspot positions are mock placeholders until `spatial_hotspots.json` is provided by the ML pipeline.")

    with c_side:
        st.markdown("**Triggered Risk Rules**")
        rules = shown["risk"]["triggered_rules"]
        if rules:
            for r in rules:
                col = LEVEL_COLORS["HIGH" if r["severity"] == "HIGH" else "MEDIUM"]
                st.markdown(
                    f'<div class="wq-card" style="margin-bottom:8px;border-left:3px solid {col}">'
                    f'<b>{r["rule_id"]}</b><div class="wq-sub">{r["message"]}</div></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.success("No rules triggered: all indicators below watch thresholds.")

        s = shown["incident_summary"]
        st.markdown("**AI Incident Briefing**")
        src = s["generated_by"]
        bullets_html = "".join(f"<div class='wq-ai-bullet'>• {o}</div>" for o in s["supporting_observations"])
        st.markdown(
            f'<div class="wq-ai-card">'
            f'<span class="wq-provenance-tag">Source · {SOURCE_LABELS[src]}</span>'
            f'<div style="font-weight:600;margin:6px 0 4px">{s["event_type"]} '
            f'<span class="wq-pill" style="background:{LEVEL_COLORS[s["risk_level"]]}">{s["risk_level"]}</span></div>'
            f'{bullets_html}'
            f'<div style="margin-top:8px;font-size:0.84rem"><b>Action:</b> {s["recommended_action"]}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button("Regenerate Summary", key="regen_btn", width="stretch"):
            with st.spinner("Generating (Ollama → Cloud API → template)..."):
                try:
                    new = api.get_analysis(lake_id, **THR, regenerate=True)
                    st.session_state.setdefault("regen", {})[regen_key] = {
                        k: new[k] for k in ("incident_summary", "summary_source_label", "summary_trace")
                    }
                    st.rerun()
                except api.ApiError as e:
                    st.error(str(e))
        with st.expander("Fallback Trace"):
            for t in shown.get("summary_trace", []):
                st.write(f'`{t["tier"]}` → {t["status"]}' + (f' — {t.get("reason", "")}' if t.get("reason") else ""))

    st.markdown("**Ranked Hotspots**")
    if shown["hotspots"]:
        st.dataframe(
            pd.DataFrame(shown["hotspots"])[["rank", "lat", "lon", "severity", "ndti", "ndci", "signal", "pixel_count"]],
            hide_index=True,
            width="stretch",
        )

# ------------------------------------------------------------------ tab 2: trends & anomalies
with tab_trend:
    obs = ts["observations"]
    th = shown["risk"]["thresholds_used"]
    c1, c2 = st.columns(2)
    c1.plotly_chart(charts.param_chart(obs, "pred_chla", "Chlorophyll-a (proxy)", "µg/L", th["chla"]["watch"], th["chla"]["high"], "#4F772D"), width="stretch")
    c2.plotly_chart(charts.param_chart(obs, "pred_tss", "TSS (proxy)", "mg/L", th["tss"]["watch"], th["tss"]["high"], "#9C6644"), width="stretch")
    c3, c4 = st.columns(2)
    c3.plotly_chart(charts.indices_chart(obs), width="stretch")
    c4.plotly_chart(charts.anomaly_chart(obs, th["anomaly"]["watch"]), width="stretch")
    st.caption("First 4 observations per lake are warm-up rows without model predictions.")

    st.markdown("### Cross-Water-Body Comparison")
    rows = []
    for lid, b in lakes.items():
        try:
            a = api.get_analysis(lid, **THR)
        except api.ApiError as e:
            st.error(str(e))
            break
        rows.append({
            "id": lid,
            "Water body": b["name"],
            "City": b["city"],
            "Date": a["observation_date"],
            "Risk score": a["risk"]["score"],
            "Risk level": a["risk"]["level"],
            "Chl-a (µg/L)": a["observation"]["pred_chla"],
            "TSS (mg/L)": a["observation"]["pred_tss"],
            "Anomaly score": a["observation"]["anomaly_score"],
            "Hotspots": len(a["hotspots"]),
        })
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df.drop(columns="id"), hide_index=True, width="stretch")
        a1, a2, a3 = st.columns(3)
        a1.plotly_chart(charts.compare_bar(df, "Risk score", "Latest Risk Score", "0-100"), width="stretch")
        a2.plotly_chart(charts.compare_bar(df, "TSS (mg/L)", "Predicted TSS", "mg/L"), width="stretch")
        a3.plotly_chart(charts.compare_bar(df, "Chl-a (µg/L)", "Predicted Chlorophyll-a", "µg/L"), width="stretch")
        st.caption("Chl-a/TSS are zero-shot GLORIA-trained proxies, uncalibrated for these lakes; compare with caution.")

# ------------------------------------------------------------------ tab 3: incident report & exports
with tab_rep:
    st.subheader("Inspection Report & Exports")
    st.write(f'Self-explanatory inspection report for **{wb["name"]}** using the active threshold settings.')
    st.caption(
        "The PDF includes plain-language explanations of every screening feature: why it is used, why it is necessary, "
        "what its current value indicates, and which features are of concern."
    )
    c1, c2 = st.columns(2)
    pdf = build_pdf_report(shown)
    c1.download_button(
        "↓ Download Inspection PDF",
        pdf,
        file_name=f"inspection_{lake_id}_{analysis['observation_date']}.pdf",
        mime="application/pdf",
        width="stretch",
    )
    c2.download_button(
        "↓ Download Time-Series CSV",
        build_history_csv(lake_id, ts["observations"]),
        file_name=f"history_{lake_id}.csv",
        mime="text/csv",
        width="stretch",
    )
    with st.expander("Validated Incident Summary · Raw JSON"):
        st.json(shown["incident_summary"])
    st.subheader("Risk Engine Thresholds in Use")
    th = shown["risk"]["thresholds_used"]
    st.dataframe(
        pd.DataFrame([
            {
                "Metric": m,
                "Watch": th[m]["watch"],
                "High": th[m]["high"],
                "Weight": shown["risk"]["components"][m]["weight"],
                "Value": shown["risk"]["components"][m]["value"],
                "Sub-score": shown["risk"]["components"][m]["sub_score"],
            }
            for m in ("chla", "tss", "anomaly", "spectral")
        ]),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f'Level cut-offs: MEDIUM ≥ {th["level_cutoffs"]["medium"]:.0f}, HIGH ≥ {th["level_cutoffs"]["high"]:.0f}. '
        "Weights and watch/high levels are configurable screening heuristics in shared/risk_thresholds.json."
    )

# ------------------------------------------------------------------ tab 4: model evaluation & QA
with tab_eval:
    try:
        charts.evaluation_tab(api.get_metrics())
    except api.ApiError as e:
        st.warning(f"Model evaluation unavailable: {e}")

    st.caption("Day-1 verification of the water mask against OSM lake polygons (RGB, polygon, NDWI, SCL, masks, erosion, vegetation).")
    figs = {
        "bellandur": ("Bellandur", "S2C 2026-11-23 · PASS_ERODED"),
        "hussain_sagar": ("Hussain Sagar", "S2B 2026-05-12 · PASS_ERODED"),
        "yamuna_okhla": ("Yamuna Okhla", "S2B 2026-11-24 · PASS_ERODED"),
        "sukhna": ("Sukhna", "S2A 2026-11-11 · PASS_ERODED"),
    }
    sel = st.radio("Lake", list(figs), index=list(figs).index(lake_id), format_func=lambda i: figs[i][0], horizontal=True)
    p = charts.FIG_DIR / f"{sel}_verification.png"
    st.image(str(p), caption=f"{figs[sel][0]} · {figs[sel][1]}") if p.is_file() else st.info("Verification figure not found in docs/figures/.")
