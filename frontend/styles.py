"""AquaWatch Environmental Intelligence UI theme tokens, card grids, and layout components."""

from __future__ import annotations

from html import escape
import math
from pathlib import Path
from typing import Any

_STYLES_CSS_PATH = Path(__file__).resolve().parent / "styles.css"

LIGHT_PALETTE: dict[str, str] = {
    "primary": "#0E7490",
    "accent": "#0284C7",
    "bg_app": "#F1F5F9",
    "bg_card": "#FFFFFF",
    "bg_surface_alt": "#F8FAFC",
    "bg_sidebar": "#0F172A",
    "bg_sidebar_input": "#1E293B",
    "border_card": "#E2E8F0",
    "border_sidebar": "#334155",
    "ink_primary": "#0F172A",
    "ink_secondary": "#475569",
    "ink_muted": "#64748B",
    "accent_primary": "#0284C7",
    "accent_teal": "#0D9488",
    "accent_violet": "#7C3AED",
    "risk_low": "#059669",
    "risk_low_bg": "#ECFDF5",
    "risk_med": "#D97706",
    "risk_med_bg": "#FFFBEB",
    "risk_high": "#DC2626",
    "risk_high_bg": "#FEF2F2",
    "grid_line": "#E2E8F0",
    "series_chla": "#10B981",
    "series_tss": "#D97706",
    "series_ndwi": "#0284C7",
    "series_ndci": "#059669",
    "series_ndti": "#EA580C",
    "series_anom": "#7C3AED",
}

DARK_PALETTE: dict[str, str] = {
    "primary": "#0EA5E9",
    "accent": "#38BDF8",
    "bg_app": "#0B1120",
    "bg_card": "#111827",
    "bg_surface_alt": "#1E293B",
    "bg_sidebar": "#090E1A",
    "bg_sidebar_input": "#162033",
    "border_card": "#334155",
    "border_sidebar": "#1E293B",
    "ink_primary": "#F1F5F9",
    "ink_secondary": "#CBD5E1",
    "ink_muted": "#94A3B8",
    "accent_primary": "#38BDF8",
    "accent_teal": "#2DD4BF",
    "accent_violet": "#A78BFA",
    "risk_low": "#34D399",
    "risk_low_bg": "rgba(16, 185, 129, 0.18)",
    "risk_med": "#FBBF24",
    "risk_med_bg": "rgba(245, 158, 11, 0.18)",
    "risk_high": "#F87171",
    "risk_high_bg": "rgba(239, 68, 68, 0.18)",
    "grid_line": "#1E293B",
    "series_chla": "#34D399",
    "series_tss": "#FBBF24",
    "series_ndwi": "#38BDF8",
    "series_ndci": "#10B981",
    "series_ndti": "#FB923C",
    "series_anom": "#A78BFA",
}

# Backwards-compatible default alias for light-surface exporters (PDF, Folium)
PALETTE: dict[str, str] = LIGHT_PALETTE

MANDATORY_DISCLAIMER = (
    "Satellite-derived screening estimates for environmental monitoring and field prioritization. "
    "These results are not laboratory-confirmed measurements or proof of illegal dumping."
)


def get_palette(theme_type: str | None = "light") -> dict[str, str]:
    """Return cohesive Light or Dark semantic palette dictionary."""
    return DARK_PALETTE if (theme_type or "").lower() == "dark" else LIGHT_PALETTE


def risk_colors(level: str | None, theme_type: str | None = "light") -> tuple[str, str]:
    """Return `(fg_hex, bg_color)` for LOW / MEDIUM / HIGH / unavailable."""
    pal = get_palette(theme_type)
    lvl = (level or "").upper()
    if lvl == "HIGH":
        return pal["risk_high"], pal["risk_high_bg"]
    if lvl == "MEDIUM":
        return pal["risk_med"], pal["risk_med_bg"]
    if lvl == "LOW":
        return pal["risk_low"], pal["risk_low_bg"]
    return pal["ink_muted"], pal["bg_surface_alt"]


def load_styles_css() -> str:
    """Read shared CSS from `frontend/styles.css`."""
    try:
        return _STYLES_CSS_PATH.read_text(encoding="utf-8")
    except OSError:
        return ""


def get_theme_css(theme_type: str | None = "light") -> str:
    """Return the shared stylesheet wrapped in a single `<style>` block."""
    css_body = load_styles_css()
    if (theme_type or "").lower() == "dark":
        dark_override = (
            "\nhtml, body, [data-testid='stAppViewContainer'] "
            "{ background-color: #0B1120 !important; color: #F1F5F9 !important; }\n"
        )
    else:
        dark_override = ""
    return f"<style>\n{css_body}\n{dark_override}\n</style>"


def get_floating_nav_html(theme_type: str | None = "light") -> str:
    """Return idempotent JS that syncs theme attribute, sidebar state, and dynamic back-to-top button."""
    mode = "dark" if (theme_type or "").lower() == "dark" else "light"
    return f"""
<script>
(function() {{
    const THEME = "{mode}";
    document.documentElement.setAttribute("data-aw-theme", THEME);
    if (THEME === "dark") {{
        document.body.classList.add("aw-theme-dark");
    }} else {{
        document.body.classList.remove("aw-theme-dark");
    }}

    let btn = document.getElementById("aw-scroll-top-btn");
    if (!btn) {{
        btn = document.createElement("button");
        btn.id = "aw-scroll-top-btn";
        btn.type = "button";
        btn.setAttribute("aria-label", "Scroll back to top");
        btn.setAttribute("title", "Back to top");
        btn.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 15l-6-6-6 6"/></svg>';
        btn.addEventListener("click", function() {{
            const targets = [
                window,
                document.documentElement,
                document.querySelector('[data-testid="stMain"]'),
                document.querySelector('[data-testid="stAppViewContainer"]'),
                document.querySelector('section.main')
            ];
            targets.forEach(function(t) {{
                if (t && typeof t.scrollTo === "function") {{
                    try {{ t.scrollTo({{ top: 0, behavior: "smooth" }}); }} catch (e) {{ t.scrollTo(0, 0); }}
                }} else if (t && typeof t.scrollTop === "number") {{
                    t.scrollTop = 0;
                }}
            }});
        }});
        document.body.appendChild(btn);
    }}

    function syncSidebarAndScroll() {{
        const sb = document.querySelector('section[data-testid="stSidebar"]');
        const isOpen = sb ? sb.getAttribute("aria-expanded") !== "false" && sb.getBoundingClientRect().width > 40 : false;
        btn.setAttribute("data-sidebar", isOpen ? "open" : "closed");

        const mainEl = document.querySelector('[data-testid="stMain"]');
        const appEl = document.querySelector('[data-testid="stAppViewContainer"]');
        const scrollTop = Math.max(
            window.scrollY || 0,
            document.documentElement.scrollTop || 0,
            mainEl ? mainEl.scrollTop : 0,
            appEl ? appEl.scrollTop : 0
        );
        if (scrollTop > 220) {{
            btn.classList.add("is-visible");
        }} else {{
            btn.classList.remove("is-visible");
        }}
    }}

    if (!window.__awFloatingNavBound) {{
        window.__awFloatingNavBound = true;
        window.addEventListener("scroll", syncSidebarAndScroll, {{ passive: true }});
        document.addEventListener("scroll", syncSidebarAndScroll, {{ passive: true, capture: true }});
        window.addEventListener("resize", syncSidebarAndScroll, {{ passive: true }});
        const obs = new MutationObserver(syncSidebarAndScroll);
        obs.observe(document.body, {{ childList: true, subtree: true, attributes: true, attributeFilter: ["aria-expanded", "style", "class"] }});
    }}
    syncSidebarAndScroll();
}})();
</script>
"""


def render_top_header(
    *,
    lake_name: str,
    city: str,
    site_type: str = "lake",
    role: str = "",
    background_source: str = "SPEC.md §3",
    latest_date: str | None,
    data_status_text: str,
    data_complete: bool,
    model_engine: str = "",
    cloud_cover: float | None = None,
    water_pixels: int | None = None,
) -> str:
    pill_cls = "aw-pill aw-pill--ok" if data_complete else "aw-pill aw-pill--warn"
    obs_txt = escape(latest_date) if latest_date else "No pass in range"
    type_label = "River Stretch" if site_type == "river" else "Lake"
    bg_html = (
        f" &middot; Historical context ({escape(background_source)}): {escape(role)}"
        if role
        else ""
    )
    cc_txt = (
        f"{float(cloud_cover):.1f}%"
        if cloud_cover is not None and math.isfinite(float(cloud_cover))
        else "N/A"
    )
    wpx_txt = f"{int(water_pixels):,} px" if water_pixels is not None else "N/A"
    engine_pill = f'<span class="aw-pill">Engine: {escape(model_engine)}</span>' if model_engine else ""
    return f"""
<div class="aw-header-bar">
  <div>
    <div class="aw-header-eyebrow">AquaWatch Sentinel &middot; {escape(type_label)} Screening Monitor</div>
    <div class="aw-header-title">{escape(lake_name)}</div>
    <div class="aw-header-meta">{escape(city)}{bg_html}</div>
  </div>
  <div class="aw-header-pills">
    <span class="aw-pill">Latest Pass: {obs_txt}</span>
    <span class="aw-pill">Cloud: {escape(cc_txt)}</span>
    <span class="aw-pill">Water: {escape(wpx_txt)}</span>
    {engine_pill}
    <span class="{pill_cls}">{escape(data_status_text)}</span>
  </div>
</div>
"""


def render_active_filters_strip(
    *,
    lake_name: str,
    start_date_str: str,
    end_date_str: str,
    scene_count: int,
    hotspot_count: int,
    high_risk_count: int,
    risk_filter: str = "All",
    model_choice: str = "",
) -> str:
    """Render compact active-filter summary strip above the dashboard content."""
    hs_label = f"{hotspot_count} hotspot(s)"
    if high_risk_count > 0:
        hs_label += f" ({high_risk_count} HIGH)"
    risk_chip = (
        f'<span class="aw-filter-chip"><strong>Risk Filter</strong> {escape(risk_filter)}</span>'
        if risk_filter and risk_filter != "All"
        else ""
    )
    return f"""
<div class="aw-filter-strip" role="status" aria-label="Active dashboard filters">
  <div class="aw-filter-strip-items">
    <span class="aw-filter-chip"><strong>Lake</strong> {escape(lake_name)}</span>
    <span class="aw-filter-chip"><strong>Window</strong> {escape(start_date_str)} &ndash; {escape(end_date_str)}</span>
    <span class="aw-filter-chip"><strong>Passes</strong> {scene_count}</span>
    <span class="aw-filter-chip"><strong>Hotspots</strong> {escape(hs_label)}</span>
    {risk_chip}
  </div>
  <span class="aw-filter-chip"><strong>Model</strong> {escape(model_choice)}</span>
</div>
"""


def render_disclaimer() -> str:
    return (
        '<div class="aw-disclaimer">'
        '<strong>Scientific Screening Notice:</strong> '
        f'{escape(MANDATORY_DISCLAIMER)}'
        '</div>'
    )


def _card_html(
    *,
    label: str,
    value_html: str,
    unit: str,
    desc: str,
    accent: str,
    icon: str,
) -> str:
    unit_html = f'<span class="aw-card-unit">{escape(unit)}</span>' if unit else ""
    return f"""
<div class="aw-card">
  <div class="aw-card-accent" style="background:{accent};"></div>
  <div class="aw-card-top">
    <span class="aw-card-label">{escape(label)}</span>
    <span class="aw-card-icon">{icon}</span>
  </div>
  <div class="aw-card-value-row">
    {value_html}
    {unit_html}
  </div>
  <div class="aw-card-desc">{escape(desc)}</div>
</div>
"""


def render_12_kpi_cards(
    *,
    risk_level: str | None,
    risk_score: float | None,
    risk_rule: str | None,
    risk_explanation: str | None = None,
    anomaly_method_note: str | None = None,
    chla_latest: float | None,
    chla_delta: float | None,
    tss_latest: float | None,
    tss_delta: float | None,
    anomaly_count: int | None,
    total_passes: int,
    high_sev_hotspots: int | None,
    total_hotspots: int | None,
    latest_date: str | None,
    cloud_cover: float | None,
    avg_ndwi: float | None,
    avg_ndci: float | None,
    avg_ndti: float | None,
    valid_water_px: int | None,
    mean_water_px: float | None,
    avg_risk_score: float | None = None,
    theme_type: str | None = "light",
) -> str:
    """Render equal-height KPI cards across 3 balanced 4-column rows.

    Row 1 prioritizes: Total Hotspots, High-Risk Count, Avg Contamination Index, Last Satellite Pass Date.
    Row 2 covers Risk Level, Latest Risk Score, Chl-a, and TSS.
    Row 3 covers Anomaly Count, Spectral Indices (NDWI/NDCI/NDTI), and Valid Water Pixels.
    """
    pal = get_palette(theme_type)

    def _val_span(v: str, color: str | None = None) -> str:
        style = f' style="color:{color};"' if color else ""
        return f'<span class="aw-card-value"{style}>{escape(v)}</span>'

    def _finite(val: Any) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            f = float(val)
            return f if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    def _fmt_num(val: float | None, fmt: str = ".2f", fallback: str = "Unavailable") -> str:
        num = _finite(val)
        return format(num, fmt) if num is not None else fallback

    risk_score = _finite(risk_score)
    avg_risk_score = _finite(avg_risk_score)
    chla_latest = _finite(chla_latest)
    chla_delta = _finite(chla_delta)
    tss_latest = _finite(tss_latest)
    tss_delta = _finite(tss_delta)
    cloud_cover = _finite(cloud_cover)
    avg_ndwi = _finite(avg_ndwi)
    avg_ndci = _finite(avg_ndci)
    avg_ndti = _finite(avg_ndti)
    mean_water_px = _finite(mean_water_px)

    # Row 1 (Primary Top KPIs requested): Total Hotspots, High-Risk Count, Avg Contamination Index, Last Satellite Pass
    if total_hotspots is not None:
        tot_hs_val = str(total_hotspots)
        tot_hs_unit = "clusters"
        tot_hs_desc = f"Detected on {latest_date or 'latest pass'}"
    else:
        tot_hs_val = "Unavailable"
        tot_hs_unit = ""
        tot_hs_desc = "No spatial hotspot cluster data in window"

    if high_sev_hotspots is not None:
        hi_hs_val = str(high_sev_hotspots)
        hi_hs_unit = f"of {total_hotspots or 0}"
        hi_hs_desc = "High-risk spatial clusters (severity >= 0.70)"
    else:
        hi_hs_val = "Unavailable"
        hi_hs_unit = ""
        hi_hs_desc = "Requires spatial hotspot cluster data"

    contam_idx = avg_risk_score if avg_risk_score is not None else risk_score
    contam_val = _fmt_num(contam_idx, ".1f")
    contam_unit = "/ 100" if contam_idx is not None else ""
    contam_desc = (
        f"Window mean screening index across {total_passes} passes"
        if contam_idx is not None and total_passes > 0
        else "Requires observations in selected date window"
    )

    dt_val = latest_date or "No pass"
    cc_note = f" · Cloud {_fmt_num(cloud_cover, '.1f')}%" if cloud_cover is not None else ""
    dt_desc = f"{total_passes} valid scene(s) in range{cc_note}" if total_passes > 0 else "Adjust date range for scenes"

    row1 = "".join(
        [
            _card_html(
                label="Total Hotspots",
                value_html=_val_span(tot_hs_val, pal["accent_primary"] if total_hotspots is not None else pal["ink_muted"]),
                unit=tot_hs_unit,
                desc=tot_hs_desc,
                accent=pal["accent_primary"],
                icon="&#9678;",
            ),
            _card_html(
                label="High-Risk Count",
                value_html=_val_span(hi_hs_val, pal["risk_high"] if (high_sev_hotspots or 0) > 0 else pal["risk_low"]),
                unit=hi_hs_unit,
                desc=hi_hs_desc,
                accent=pal["risk_high"],
                icon="&#9888;",
            ),
            _card_html(
                label="Avg Contamination Index",
                value_html=_val_span(contam_val),
                unit=contam_unit,
                desc=contam_desc,
                accent=pal["primary"],
                icon="&#9679;",
            ),
            _card_html(
                label="Last Satellite Pass",
                value_html=_val_span(dt_val),
                unit="",
                desc=dt_desc,
                accent=pal["accent_teal"],
                icon="&#128197;",
            ),
        ]
    )

    # Row 2: Overall Risk Level, Latest Risk Score, Chl-a, TSS
    r_fg, r_bg = risk_colors(risk_level, theme_type)
    if risk_level:
        r_html = f'<span class="aw-risk-tag" style="color:{r_fg}; background:{r_bg};">{escape(risk_level)}</span>'
        r_desc = (
            f"Rule: {risk_rule or 'SPEC.md §5.3'} (proxy cutoff alone does not elevate LOW)"
            if risk_explanation
            else f"Rule: {risk_rule or 'SPEC.md §5.3'}"
        )
    else:
        r_html = _val_span("Unavailable", pal["ink_muted"])
        r_desc = "Requires processed anomaly & hotspot data"

    score_val = _fmt_num(risk_score, ".1f")
    score_unit = "/ 100" if risk_score is not None else ""
    score_desc = "Latest scene temporal + spatial corroboration" if risk_score is not None else "No active pass in window"

    chla_val = _fmt_num(chla_latest, ".2f")
    chla_unit = "µg/L" if chla_latest is not None else ""
    chla_desc = (
        f"{'+' if chla_delta >= 0 else ''}{chla_delta:.1f}% vs window median"
        if chla_delta is not None
        else ("Latest scene estimate" if chla_latest is not None else "No prediction in window")
    )

    tss_val = _fmt_num(tss_latest, ".2f")
    tss_unit = "mg/L" if tss_latest is not None else ""
    tss_desc = (
        f"{'+' if tss_delta >= 0 else ''}{tss_delta:.1f}% vs window median"
        if tss_delta is not None
        else ("Latest scene estimate" if tss_latest is not None else "No prediction in window")
    )

    row2 = "".join(
        [
            _card_html(label="Latest Risk Level", value_html=r_html, unit="", desc=r_desc, accent=r_fg, icon="&#9670;"),
            _card_html(label="Latest Risk Score", value_html=_val_span(score_val), unit=score_unit, desc=score_desc, accent=pal["accent_primary"], icon="&#9673;"),
            _card_html(label="Estimated Chl-a", value_html=_val_span(chla_val, pal["series_chla"] if chla_latest is not None else pal["ink_muted"]), unit=chla_unit, desc=chla_desc, accent=pal["series_chla"], icon="&#9673;"),
            _card_html(label="Estimated TSS", value_html=_val_span(tss_val, pal["series_tss"] if tss_latest is not None else pal["ink_muted"]), unit=tss_unit, desc=tss_desc, accent=pal["series_tss"], icon="&#9673;"),
        ]
    )

    # Row 3: Anomaly Count & Spectral Indices + Water Extent
    anom_val = str(anomaly_count) if anomaly_count is not None else "0"
    anom_unit = f"/ {total_passes} scenes" if total_passes > 0 else ""
    anom_desc = anomaly_method_note or "Exceeding active Z-score cutoff"

    ndwi_val = _fmt_num(avg_ndwi, ".3f")
    ndci_val = _fmt_num(avg_ndci, ".3f")
    ndti_val = _fmt_num(avg_ndti, ".3f")
    wpx_val = f"{valid_water_px:,}" if valid_water_px is not None else "Unavailable"
    wpx_unit = "px" if valid_water_px is not None else ""
    wpx_desc = f"Window mean: {mean_water_px:,.0f} px" if mean_water_px is not None else "Water pixel count unavailable"

    row3 = "".join(
        [
            _card_html(label="Flagged Anomalies", value_html=_val_span(anom_val, pal["series_anom"] if (anomaly_count or 0) > 0 else pal["ink_primary"]), unit=anom_unit, desc=anom_desc, accent=pal["series_anom"], icon="&#9889;"),
            _card_html(label="Avg NDWI (Water)", value_html=_val_span(ndwi_val, pal["series_ndwi"] if avg_ndwi is not None else pal["ink_muted"]), unit="index" if avg_ndwi is not None else "", desc="Water extent reflectance (window mean)", accent=pal["series_ndwi"], icon="&#8776;"),
            _card_html(label="Avg NDCI / NDTI", value_html=_val_span(f"{ndci_val} / {ndti_val}" if avg_ndci is not None else "Unavailable"), unit="", desc="Chlorophyll / Turbidity window means", accent=pal["series_ndci"], icon="&#8776;"),
            _card_html(label="Valid Water Pixels", value_html=_val_span(wpx_val), unit=wpx_unit, desc=wpx_desc, accent=pal["accent_teal"], icon="&#9638;"),
        ]
    )

    return f"""
<div class="aw-grid-heading">Key Screening Summary</div>
<div class="aw-kpi-grid">{row1}</div>
<div class="aw-grid-heading">Water-Quality &amp; Anomaly Status</div>
<div class="aw-kpi-grid">{row2}</div>
<div class="aw-grid-heading">Spectral Indices &amp; Water Extent</div>
<div class="aw-kpi-grid">{row3}</div>
"""
