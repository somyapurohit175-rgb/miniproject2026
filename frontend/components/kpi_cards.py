import statistics
import streamlit as st
from frontend.utils.theme import LEVEL_COLORS


def _card(label: str, value: str, sub: str = "", color: str | None = None, flash_lvl: str | None = None) -> str:
    style = f' style="color:{color}"' if color else ""
    flash_cls = f" wq-card-flash-{flash_lvl}" if flash_lvl else ""
    return (
        f'<div class="wq-card{flash_cls}">'
        f'<div class="wq-label">{label}</div>'
        f'<div class="wq-value"{style}>{value}</div>'
        f'<div class="wq-sub">{sub}</div>'
        f"</div>"
    )


def _n(v, nd: int = 1) -> str:
    return "n/a" if v is None else f"{float(v):,.{nd}f}"


def _pct_delta(val, series: list) -> str:
    clean = [float(x) for x in series if x is not None]
    if val is None or not clean:
        return "no baseline"
    med = statistics.median(clean)
    if med == 0:
        return "vs 0.0 med."
    pct = ((float(val) - med) / abs(med)) * 100.0
    sign = "+" if pct >= 0 else ""
    return f"{sign}{pct:.1f}% vs med."


def render_kpis(analysis: dict, anomaly_total: int, observations: list | None = None, flash: bool = False):
    risk, obs = analysis["risk"], analysis["observation"]
    lvl = risk["level"]
    th = risk["thresholds_used"]
    obs_list = observations or []

    chla_series = [o.get("pred_chla") for o in obs_list]
    tss_series = [o.get("pred_tss") for o in obs_list]
    chla_delta = _pct_delta(obs.get("pred_chla"), chla_series)
    tss_delta = _pct_delta(obs.get("pred_tss"), tss_series)

    flash_lvl = lvl if flash else None

    cards = [
        _card(
            "Risk Status",
            f'<span class="wq-pill" style="background:{LEVEL_COLORS[lvl]};vertical-align:middle;margin-right:8px">{lvl}</span>'
            f'{risk["score"]:.1f}<span style="font-size:0.95rem;color:#4D5E64"> / 100</span>',
            "Computed by rule engine",
            LEVEL_COLORS[lvl],
            flash_lvl=flash_lvl,
        ),
        _card(
            "Estimated Chlorophyll-a",
            f'{_n(obs.get("pred_chla"))} <span style="font-size:0.9rem;color:#4D5E64">µg/L</span>',
            f'{chla_delta} · alert {th["chla"]["high"]:.0f} µg/L',
            flash_lvl=flash_lvl,
        ),
        _card(
            "Estimated TSS",
            f'{_n(obs.get("pred_tss"))} <span style="font-size:0.9rem;color:#4D5E64">mg/L</span>',
            f'{tss_delta} · alert {th["tss"]["high"]:.0f} mg/L',
            flash_lvl=flash_lvl,
        ),
        _card(
            "Anomaly Flags",
            f"{anomaly_total} <span style='font-size:0.9rem;color:#4D5E64'>Anomalies</span>",
            f'{"Latest pass flagged" if obs.get("is_anomaly") else "Latest pass normal"} · Last: {analysis["observation_date"]}',
            LEVEL_COLORS["HIGH"] if obs.get("is_anomaly") else LEVEL_COLORS["LOW"],
            flash_lvl=flash_lvl,
        ),
    ]
    st.markdown(f'<div class="wq-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)
