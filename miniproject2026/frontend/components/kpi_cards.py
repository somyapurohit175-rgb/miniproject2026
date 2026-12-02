import streamlit as st
from frontend.utils.theme import LEVEL_COLORS


def _card(label: str, value: str, sub: str = "", color: str | None = None) -> str:
    style = f' style="color:{color}"' if color else ""
    return f'<div class="wq-card"><div class="wq-label">{label}</div><div class="wq-value"{style}>{value}</div><div class="wq-sub">{sub}</div></div>'


def _n(v, nd=1):
    return "n/a" if v is None else f"{float(v):,.{nd}f}"


def render_kpis(analysis: dict, anomaly_total: int):
    risk, obs = analysis["risk"], analysis["observation"]
    lvl = risk["level"]
    th = risk["thresholds_used"]
    cols = st.columns(4)
    cards = [
        _card("Risk score", f'{risk["score"]:.1f}<span style="font-size:1rem;color:#8b95a5"> / 100</span>',
              f'<span class="wq-pill" style="background:{LEVEL_COLORS[lvl]}">{lvl}</span>', LEVEL_COLORS[lvl]),
        _card("Chlorophyll-a (proxy)", _n(obs.get("pred_chla")), f'mg/m³ · bloom threshold {th["chla"]["high"]:.0f}'),
        _card("TSS (proxy)", _n(obs.get("pred_tss")), f'mg/L · high threshold {th["tss"]["high"]:.0f}'),
        _card("Anomaly flags", str(anomaly_total), f'{"Latest pass flagged" if obs.get("is_anomaly") else "Latest pass not flagged"} · last pass {analysis["observation_date"]}',
              LEVEL_COLORS["HIGH"] if obs.get("is_anomaly") else LEVEL_COLORS["LOW"]),
    ]
    for c, html in zip(cols, cards):
        c.markdown(html, unsafe_allow_html=True)
