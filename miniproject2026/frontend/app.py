"""Water Quality Monitoring dashboard (Streamlit + Folium + Plotly).

Run from the repo root:   streamlit run frontend/app.py
Standalone (no backend):  USE_MOCK=1 streamlit run frontend/app.py
"""
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # make `shared` and `frontend` importable when launched via `streamlit run frontend/app.py`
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

st.set_page_config(page_title="Water Quality Monitoring", page_icon="🌊", layout="wide", initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)

DEFAULTS = {"tss_high": 100.0, "chla_bloom": 56.0, "anomaly_z": 2.0}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

def _reset_thresholds() -> None:
    """Widget callbacks run before the next script pass, so keys are safe to update here."""
    for _key, _value in DEFAULTS.items():
        st.session_state[_key] = _value

# ------------------------------------------------------------------ sidebar
STATE_COLOR = {"green": "#2D6A4F", "amber": "#B4690E", "red": "#B83B28"}
with st.sidebar:
    st.markdown("### 🌊 Water Quality Monitor")
    health = api.check_health()
    st.markdown(f'<span class="wq-dot" style="background:{STATE_COLOR[health["state"]]}"></span>**{health["detail"]}**', unsafe_allow_html=True)

    wb_resp, wb_err = None, None
    try:
        wb_resp = api.get_water_bodies()
    except api.ApiError as e:
        wb_err = str(e)
    if wb_err:
        st.warning(f"{wb_err}\n\nStart the backend (`uvicorn backend.main:app --port 8000`, or the dev stand-in "
                   "`uvicorn dev_tools.mock_backend.main:app --port 8000`) or run with `USE_MOCK=1`.")
        if st.button("Retry connection"):
            st.cache_data.clear(); st.rerun()
        st.stop()

    lakes = {b["id"]: b for b in wb_resp["water_bodies"]}
    lake_id = st.selectbox("Water body", list(lakes), format_func=lambda i: f'{lakes[i]["name"]} · {lakes[i]["city"]}')

    st.divider()
    st.markdown("**Live risk thresholds**")
    st.caption("Sent to the backend risk engine; score and rules recalculate.")
    st.slider("TSS high threshold (mg/L)", 20.0, 400.0, step=5.0, key="tss_high",
              help="Default 100 mg/L: CPCB general discharge standard for suspended solids (Schedule VI).")
    st.slider("Chlorophyll-a bloom threshold (mg/m³)", 10.0, 300.0, step=2.0, key="chla_bloom",
              help="Default 56: Carlson TSI = 70 (hypereutrophic).")
    st.slider("Anomaly z-score threshold", 1.0, 6.0, step=0.5, key="anomaly_z", help="Default 2.0, as in the anomaly detector.")
    st.button("Reset thresholds", on_click=_reset_thresholds, width="stretch",
              help="Restore the default screening thresholds safely.")

    st.divider()
    if st.button("Check Latest Sentinel-2 Pass", width="stretch"):
        with st.spinner("Checking Planetary Computer via backend..."):
            try:
                res = api.trigger_refresh(lake_id)
                (st.success if res.get("status") == "updated" else st.info)(f'{res.get("status", "?").replace("_", " ").title()}: {res.get("message", "")} (latest scene {res.get("latest_scene_date", "n/a")})')
            except api.ApiError as e:
                st.error(str(e))
    st.caption(f'Data: {wb_resp.get("water_bodies") and ("mock" if api.USE_MOCK else "backend")} · cache {api.CACHE_TTL_S}s')

THR = dict(tss_high=st.session_state["tss_high"], chla_bloom=st.session_state["chla_bloom"], anomaly_z=st.session_state["anomaly_z"])

# ------------------------------------------------------------------ data
try:
    analysis = api.get_analysis(lake_id, **THR)
    ts = api.get_timeseries(lake_id)
except api.ApiError as e:
    st.error(str(e)); st.stop()

regen_key = (lake_id, tuple(THR.values()))
regen = st.session_state.get("regen", {})
shown = analysis | regen[regen_key] if regen_key in regen else analysis

wb = lakes[lake_id]
st.title(f'{wb["name"]}')
st.caption(f'{wb["city"]} · observation {analysis["observation_date"]} · data source: {analysis.get("data_source")}')
if analysis.get("data_source") == "mock":
    st.warning("Mock data: calibrated to Somya's notebook statistics, not real Sentinel-2 observations. "
               "Copy `data/processed/sentinel_final_predictions.csv` (and `spatial_hotspots.json`) into the repo to switch to real data.")
st.markdown(f'<div class="wq-disclaimer">⚠ {DISCLAIMER}</div>', unsafe_allow_html=True)

tab_over, tab_trend, tab_rep, tab_eval = st.tabs(
    ["1 · Map & Hotspots", "2 · Trends & Comparison", "3 · Incident Report", "4 · Model Evaluation & QA"])

# ------------------------------------------------------------------ overview
with tab_over:
    anomaly_total = sum(1 for o in ts["observations"] if o["is_anomaly"])
    render_kpis(shown, anomaly_total)
    st.write("")
    c_map, c_side = st.columns([3, 2], gap="medium")
    with c_map:
        st.markdown("**Hotspot map**")
        st_folium(build_map(shown), height=460, use_container_width=True, returned_objects=[], key=f"map_{lake_id}")
        if not shown["hotspots"]:
            st.caption("No hotspots extracted for this pass.")
        elif shown.get("hotspot_source") == "mock":
            st.caption("Hotspot positions are mock placeholders until `spatial_hotspots.json` is provided by the ML pipeline.")
    with c_side:
        lvl = shown["risk"]["level"]
        st.markdown("**Triggered risk rules**")
        rules = shown["risk"]["triggered_rules"]
        if rules:
            for r in rules:
                col = LEVEL_COLORS["HIGH" if r["severity"] == "HIGH" else "MEDIUM"]
                st.markdown(f'<div class="wq-card" style="margin-bottom:6px;border-left:3px solid {col}"><b>{r["rule_id"]}</b><div class="wq-sub">{r["message"]}</div></div>', unsafe_allow_html=True)
        else:
            st.success("No rules triggered: all indicators below watch thresholds.")

        s = shown["incident_summary"]
        st.markdown("**AI incident summary**")
        src = s["generated_by"]
        st.markdown(f'<div class="wq-card"><div class="wq-label">Source · {SOURCE_LABELS[src]}</div>'
                    f'<div style="font-weight:600;margin:4px 0">{s["event_type"]} <span class="wq-pill" style="background:{LEVEL_COLORS[s["risk_level"]]}">{s["risk_level"]}</span></div>'
                    + "".join(f"<div class='wq-sub'>• {o}</div>" for o in s["supporting_observations"])
                    + f'<div style="margin-top:8px">{s["recommended_action"]}</div></div>', unsafe_allow_html=True)
        if st.button("Regenerate summary", key="regen_btn"):
            with st.spinner("Generating (Ollama → Cloud API → template)..."):
                try:
                    new = api.get_analysis(lake_id, **THR, regenerate=True)
                    st.session_state.setdefault("regen", {})[regen_key] = {k: new[k] for k in ("incident_summary", "summary_source_label", "summary_trace")}
                    st.rerun()
                except api.ApiError as e:
                    st.error(str(e))
        with st.expander("Fallback trace"):
            for t in shown.get("summary_trace", []):
                st.write(f'`{t["tier"]}` → {t["status"]}' + (f' — {t.get("reason", "")}' if t.get("reason") else ""))
        st.caption("Risk level is fixed by the deterministic rule engine; the summary can only explain it.")
    st.markdown("**Priority hotspots**")
    if shown["hotspots"]:
        st.dataframe(pd.DataFrame(shown["hotspots"])[["rank", "lat", "lon", "severity", "ndti", "ndci", "signal", "pixel_count"]], hide_index=True, width="stretch")

# ------------------------------------------------------------------ trends
with tab_trend:
    obs = ts["observations"]
    th = shown["risk"]["thresholds_used"]
    c1, c2 = st.columns(2)
    c1.plotly_chart(charts.param_chart(obs, "pred_chla", "Chlorophyll-a (proxy)", "mg/m³", th["chla"]["watch"], th["chla"]["high"], "#4F772D"), width="stretch")
    c2.plotly_chart(charts.param_chart(obs, "pred_tss", "TSS (proxy)", "mg/L", th["tss"]["watch"], th["tss"]["high"], "#9C6644"), width="stretch")
    c3, c4 = st.columns(2)
    c3.plotly_chart(charts.indices_chart(obs), width="stretch")
    c4.plotly_chart(charts.anomaly_chart(obs, th["anomaly"]["watch"]), width="stretch")
    st.caption("First 4 observations per lake are warm-up rows without model predictions.")

# ------------------------------------------------------------------ cross-lake comparison (within Trends workspace)
with tab_trend:
    st.markdown("### Cross-water-body comparison")
    rows = []
    for lid, b in lakes.items():
        try:
            a = api.get_analysis(lid, **THR)
        except api.ApiError as e:
            st.error(str(e)); break
        rows.append({"id": lid, "Water body": b["name"], "City": b["city"], "Date": a["observation_date"], "Risk score": a["risk"]["score"],
                     "Risk level": a["risk"]["level"], "Chl-a (mg/m³)": a["observation"]["pred_chla"], "TSS (mg/L)": a["observation"]["pred_tss"],
                     "Anomaly score": a["observation"]["anomaly_score"], "Hotspots": len(a["hotspots"])})
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df.drop(columns="id"), hide_index=True, width="stretch")
        a1, a2, a3 = st.columns(3)
        a1.plotly_chart(charts.compare_bar(df, "Risk score", "Latest risk score", "0-100"), width="stretch")
        a2.plotly_chart(charts.compare_bar(df, "TSS (mg/L)", "Predicted TSS", "mg/L"), width="stretch")
        a3.plotly_chart(charts.compare_bar(df, "Chl-a (mg/m³)", "Predicted chlorophyll-a", "mg/m³"), width="stretch")
        st.caption("Chl-a/TSS are zero-shot GLORIA-trained proxies, uncalibrated for these lakes (GLORIA has no Indian stations); compare lakes with caution.")

# ------------------------------------------------------------------ evaluation
with tab_eval:
    try:
        charts.evaluation_tab(api.get_metrics())
    except api.ApiError as e:
        st.warning(f"Model evaluation unavailable: {e}")

# ------------------------------------------------------------------ satellite QA
with tab_eval:
    st.caption("Day-1 verification of the water mask against OSM lake polygons (9 panels each: RGB, polygon, NDWI, SCL, masks, erosion, vegetation).")
    figs = {"bellandur": ("Bellandur", "S2C 2026-11-23 · PASS_ERODED"), "hussain_sagar": ("Hussain Sagar", "S2B 2026-05-12 · PASS_ERODED"),
            "yamuna_okhla": ("Yamuna Okhla", "S2B 2026-11-24 · PASS_ERODED"), "sukhna": ("Sukhna", "S2A 2026-11-11 · PASS_ERODED")}
    sel = st.radio("Lake", list(figs), index=list(figs).index(lake_id), format_func=lambda i: figs[i][0], horizontal=True)
    p = charts.FIG_DIR / f"{sel}_verification.png"
    st.image(str(p), caption=f"{figs[sel][0]} · {figs[sel][1]}") if p.is_file() else st.info("Verification figure not found in docs/figures/.")

# ------------------------------------------------------------------ reports
with tab_rep:
    st.subheader("Inspection report")
    st.write(f'Report for **{wb["name"]}** using the current threshold settings.')
    st.caption("The PDF includes plain-language explanations of every screening feature, why it is used, how to read its value, how the rule score is calculated, and what should be verified in the field.")
    c1, c2 = st.columns(2)
    pdf = build_pdf_report(shown)
    c1.download_button("↓ Download inspection PDF", pdf, file_name=f"inspection_{lake_id}_{analysis['observation_date']}.pdf", mime="application/pdf", width="stretch")
    c2.download_button("↓ Download monitoring CSV", build_history_csv(lake_id, ts["observations"]), file_name=f"history_{lake_id}.csv", mime="text/csv", width="stretch")
    with st.expander("Validated incident summary · raw JSON"):
        st.json(shown["incident_summary"])
    st.subheader("Risk engine thresholds in use")
    th = shown["risk"]["thresholds_used"]
    st.dataframe(pd.DataFrame([{"Metric": m, "Watch": th[m]["watch"], "High": th[m]["high"], "Weight": shown["risk"]["components"][m]["weight"],
                                "Value": shown["risk"]["components"][m]["value"], "Sub-score": shown["risk"]["components"][m]["sub_score"]} for m in ("chla", "tss", "anomaly", "spectral")]),
                 hide_index=True, width="stretch")
    st.caption(f'Level cut-offs: MEDIUM ≥ {th["level_cutoffs"]["medium"]:.0f}, HIGH ≥ {th["level_cutoffs"]["high"]:.0f}. '
               "Weights and watch/high levels are configurable screening heuristics in shared/risk_thresholds.json; they are not universal regulatory limits. See the PDF for the calculation and interpretation guide.")
