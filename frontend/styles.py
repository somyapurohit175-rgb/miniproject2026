"""Fresh AquaWatch Environmental Intelligence UI theme, card grids, and layout components."""

from __future__ import annotations

from html import escape
import math
from typing import Any

PALETTE: dict[str, str] = {
    "bg_app": "#F4F7FA",
    "bg_card": "#FFFFFF",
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
    "series_chla": "#10B981",
    "series_tss": "#D97706",
    "series_ndwi": "#0284C7",
    "series_ndci": "#059669",
    "series_ndti": "#EA580C",
    "series_anom": "#7C3AED",
}

MANDATORY_DISCLAIMER = (
    "Satellite-derived screening estimates for environmental monitoring and field prioritization. "
    "These results are not laboratory-confirmed measurements or proof of illegal dumping."
)


def risk_colors(level: str | None) -> tuple[str, str]:
    """Return `(fg_hex, bg_hex)` for LOW / MEDIUM / HIGH / unavailable."""
    lvl = (level or "").upper()
    if lvl == "HIGH":
        return PALETTE["risk_high"], PALETTE["risk_high_bg"]
    if lvl == "MEDIUM":
        return PALETTE["risk_med"], PALETTE["risk_med_bg"]
    if lvl == "LOW":
        return PALETTE["risk_low"], PALETTE["risk_low_bg"]
    return PALETTE["ink_muted"], "#F1F5F9"


def get_theme_css() -> str:
    """Return modern AquaWatch stylesheet with deep navy sidebar and crisp white cards."""
    return """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700&display=swap');

:root {
    --aw-bg: #F4F7FA;
    --aw-card: #FFFFFF;
    --aw-sidebar: #0F172A;
    --aw-sidebar-input: #1E293B;
    --aw-border: #E2E8F0;
    --aw-ink: #0F172A;
    --aw-ink-sub: #475569;
    --aw-ink-muted: #64748B;
    --aw-accent: #0284C7;
    --aw-teal: #0D9488;
    --aw-font-display: 'Plus Jakarta Sans', 'Inter', sans-serif;
    --aw-font-sans: 'Inter', 'Segoe UI', sans-serif;
    --aw-font-mono: 'JetBrains Mono', ui-monospace, monospace;
}

html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--aw-bg) !important;
    color: var(--aw-ink) !important;
    font-family: var(--aw-font-sans) !important;
}

.main .block-container {
    padding: 1.25rem 1.65rem 2.2rem 1.65rem !important;
    max-width: 100% !important;
}

@media (max-width: 768px) {
    .main .block-container {
        padding: 1.1rem 0.9rem 1.8rem 0.9rem !important;
    }
}

/* Keep native Streamlit top bar clean & sidebar toggle clearly visible (click-only, no hover overlap) */
header[data-testid="stHeader"] {
    background: rgba(244, 247, 250, 0.92) !important;
    backdrop-filter: blur(6px);
    border-bottom: 1px solid #E2E8F0 !important;
}

[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] button,
button[data-testid="stExpandSidebarButton"] {
    opacity: 1 !important;
    visibility: visible !important;
}

[data-testid="stExpandSidebarButton"] button,
button[data-testid="stExpandSidebarButton"] {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1.5px solid #0284C7 !important;
    border-radius: 8px !important;
    min-width: 36px !important;
    min-height: 36px !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.12) !important;
}

[data-testid="stExpandSidebarButton"] button svg,
button[data-testid="stExpandSidebarButton"] svg {
    color: #0284C7 !important;
    fill: #0284C7 !important;
}

[data-testid="stExpandSidebarButton"] button:hover,
button[data-testid="stExpandSidebarButton"]:hover {
    background-color: #E0F2FE !important;
    border-color: #0369A1 !important;
}

/* Deep Oceanic Navy Sidebar (Native click-to-toggle; no hover-peek overlay) */
section[data-testid="stSidebar"] {
    background-color: var(--aw-sidebar) !important;
    border-right: 1px solid #1E293B !important;
}

@media (min-width: 769px) {
    section[data-testid="stSidebar"] {
        width: 320px !important;
        min-width: 320px !important;
        max-width: 320px !important;
    }
}

section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
section[data-testid="stSidebar"] button[data-testid="stSidebarCollapseButton"] {
    opacity: 1 !important;
    visibility: visible !important;
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid #475569 !important;
    border-radius: 8px !important;
    min-width: 34px !important;
    min-height: 34px !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button svg,
section[data-testid="stSidebar"] button[data-testid="stSidebarCollapseButton"] svg {
    color: #F8FAFC !important;
    fill: #F8FAFC !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover,
section[data-testid="stSidebar"] button[data-testid="stSidebarCollapseButton"]:hover {
    background-color: #334155 !important;
    border-color: #38BDF8 !important;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] [data-testid="stRadio"] label p,
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
    color: #F1F5F9 !important;
}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #CBD5E1 !important;
    font-size: 12px !important;
}

section[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg {
    color: #CBD5E1 !important;
    fill: #CBD5E1 !important;
}

section[data-testid="stSidebar"] [data-testid="stAlert"] p,
section[data-testid="stSidebar"] [data-testid="stAlert"] {
    color: #0F172A !important;
}

section[data-testid="stSidebar"] button:not([data-testid="stSidebarCollapseButton"]) {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid #38BDF8 !important;
    border-radius: 8px !important;
}

section[data-testid="stSidebar"] button:not([data-testid="stSidebarCollapseButton"]):hover {
    background-color: #0284C7 !important;
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] [data-testid="stForm"] {
    border: none !important;
    padding: 0 !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
section[data-testid="stSidebar"] div[data-baseweb="input"] > div,
section[data-testid="stSidebar"] div[data-baseweb="base-input"],
section[data-testid="stSidebar"] [data-testid="stDateInput"] input {
    background-color: var(--aw-sidebar-input) !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    color: #F8FAFC !important;
    transition: border-color 150ms ease, box-shadow 150ms ease !important;
}

section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] div[data-baseweb="select"] input,
section[data-testid="stSidebar"] div[data-baseweb="select"] span {
    color: #F8FAFC !important;
    -webkit-text-fill-color: #F8FAFC !important;
    caret-color: #38BDF8 !important;
}

section[data-testid="stSidebar"] input::placeholder,
section[data-testid="stSidebar"] textarea::placeholder {
    color: #94A3B8 !important;
    -webkit-text-fill-color: #94A3B8 !important;
    opacity: 1 !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] svg,
section[data-testid="stSidebar"] [data-testid="stTextInput"] svg {
    fill: #CBD5E1 !important;
    color: #CBD5E1 !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div:hover,
section[data-testid="stSidebar"] div[data-baseweb="input"] > div:hover,
section[data-testid="stSidebar"] div[data-baseweb="base-input"]:hover {
    border-color: #38BDF8 !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div:focus-within,
section[data-testid="stSidebar"] div[data-baseweb="input"] > div:focus-within,
section[data-testid="stSidebar"] div[data-baseweb="base-input"]:focus-within {
    border-color: #38BDF8 !important;
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.28) !important;
}

/* Dropdown & Date Calendar Popover Contrast (explicit light surface + dark high-contrast text) */
div[data-baseweb="popover"] > div,
div[data-baseweb="popover"] [role="listbox"],
div[data-baseweb="popover"] ul[data-baseweb="menu"],
div[data-baseweb="calendar"],
div[data-baseweb="datepicker"] {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
    box-shadow: 0 12px 28px rgba(15, 23, 42, 0.18) !important;
}

div[data-baseweb="calendar"] *,
div[data-baseweb="datepicker"] * {
    color: #0F172A !important;
}

div[data-baseweb="calendar"] button {
    background-color: transparent !important;
    color: #0F172A !important;
}

div[data-baseweb="calendar"] button svg,
div[data-baseweb="popover"] svg {
    color: #0F172A !important;
    fill: #0F172A !important;
}

div[data-baseweb="calendar"] [data-baseweb="calendar-header"] {
    background-color: #F8FAFC !important;
    border-bottom: 1px solid #E2E8F0 !important;
    color: #0F172A !important;
}

div[data-baseweb="calendar"] [role="columnheader"] {
    color: #475569 !important;
    font-weight: 700 !important;
}

div[data-baseweb="calendar"] [role="gridcell"] {
    color: #0F172A !important;
    font-weight: 500 !important;
}

div[data-baseweb="calendar"] [role="gridcell"]:hover {
    background-color: #E0F2FE !important;
    color: #0C4A6E !important;
    border-radius: 6px !important;
}

div[data-baseweb="calendar"] [aria-selected="true"],
div[data-baseweb="calendar"] [aria-selected="true"] * {
    background-color: #0284C7 !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    border-radius: 6px !important;
}

div[data-baseweb="calendar"] [aria-disabled="true"],
div[data-baseweb="calendar"] [aria-disabled="true"] *,
div[data-baseweb="calendar"] button:disabled,
div[data-baseweb="calendar"] button:disabled * {
    color: #94A3B8 !important;
    opacity: 1 !important;
}

div[data-baseweb="popover"] [role="option"] {
    color: #0F172A !important;
    background-color: #FFFFFF !important;
    font-size: 13px !important;
}

div[data-baseweb="popover"] [role="option"]:hover,
div[data-baseweb="popover"] [role="option"][aria-selected="true"] {
    background-color: #E0F2FE !important;
    color: #0C4A6E !important;
    font-weight: 600 !important;
}

/* Screening Thresholds Expander & Sliders */
section[data-testid="stSidebar"] [data-testid="stExpander"] {
    background-color: #162238 !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    margin: 8px 0 12px 0 !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] summary {
    color: #F8FAFC !important;
    padding: 0.45rem 0.7rem !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
    background-color: #1E293B !important;
    border-radius: 7px !important;
}

section[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
    fill: #CBD5E1 !important;
    color: #CBD5E1 !important;
}

section[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMin"],
section[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMax"] {
    color: #CBD5E1 !important;
    font-size: 11px !important;
}

section[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stThumbValue"] {
    color: #38BDF8 !important;
    font-family: var(--aw-font-mono) !important;
    font-weight: 600 !important;
}

/* Sidebar Collapse & Expand Controls handled by unified #aw-sidebar-toggle */

/* Run Analysis Submit Button */
section[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button,
section[data-testid="stSidebar"] button[kind="primaryFormSubmit"],
section[data-testid="stSidebar"] button[kind="secondaryFormSubmit"] {
    background: linear-gradient(135deg, #0284C7 0%, #0D9488 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(56, 189, 248, 0.45) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    min-height: 40px !important;
    padding: 0.55rem 1rem !important;
    box-shadow: 0 2px 8px rgba(2, 132, 199, 0.28) !important;
    transition: opacity 140ms ease, transform 90ms ease, box-shadow 140ms ease !important;
}

section[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button p,
section[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button span,
section[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button svg {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}

section[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button:hover {
    opacity: 0.94 !important;
    box-shadow: 0 4px 12px rgba(2, 132, 199, 0.36) !important;
}

section[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button:active {
    transform: scale(0.985) !important;
}

.aw-sidebar-brand {
    padding: 4px 0 14px 0;
    margin-bottom: 12px;
    border-bottom: 1px solid #1E293B;
}

.aw-selected-site-card {
    background: #162238;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 8px 10px;
    margin: 6px 0 8px 0;
    font-size: 12px;
    line-height: 1.4;
    color: #E2E8F0;
    word-break: break-word;
}

.aw-selected-site-card strong {
    color: #F8FAFC;
    display: block;
}

.aw-sidebar-badge {
    display: inline-block;
    font-family: var(--aw-font-mono);
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #38BDF8 !important;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.28);
    padding: 2px 8px;
    border-radius: 999px;
}

.aw-sidebar-title {
    font-family: var(--aw-font-display);
    font-size: 19px;
    font-weight: 700;
    color: #F8FAFC !important;
    margin: 8px 0 2px 0;
}

.aw-sidebar-sub {
    font-size: 12px;
    color: #94A3B8 !important;
}

.aw-sidebar-section {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #94A3B8 !important;
    margin: 12px 0 6px 0;
}

.aw-sidebar-note {
    background: #162238;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 9px 11px;
    font-size: 11.5px;
    line-height: 1.45;
    color: #CBD5E1 !important;
    margin-top: 10px;
}

/* Top Command Header */
.aw-header-bar {
    background: var(--aw-card);
    border: 1px solid var(--aw-border);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 12px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}

.aw-header-eyebrow {
    font-family: var(--aw-font-mono);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--aw-accent);
}

.aw-header-title {
    font-family: var(--aw-font-display);
    font-size: 24px;
    font-weight: 700;
    color: var(--aw-ink);
    margin: 2px 0 2px 0;
    line-height: 1.2;
}

.aw-header-meta {
    font-size: 13px;
    color: var(--aw-ink-sub);
}

.aw-header-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
}

.aw-pill {
    font-family: var(--aw-font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 12px;
    font-weight: 500;
    padding: 6px 11px;
    border-radius: 8px;
    border: 1px solid var(--aw-border);
    background: #F8FAFC;
    color: var(--aw-ink);
}

.aw-pill--ok {
    background: #ECFDF5;
    border-color: #A7F3D0;
    color: #065F46;
}

.aw-pill--warn {
    background: #FFFBEB;
    border-color: #FDE68A;
    color: #92400E;
}

/* Disclaimer Strip */
.aw-disclaimer {
    background: #F0F9FF;
    border: 1px solid #BAE6FD;
    border-left: 4px solid var(--aw-accent);
    border-radius: 8px;
    padding: 9px 14px;
    font-size: 12.5px;
    line-height: 1.45;
    color: #0C4A6E;
    margin-bottom: 16px;
}

/* Card Sections & 4-Column Responsive Grid */
.aw-grid-heading {
    font-family: var(--aw-font-display);
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--aw-ink-sub);
    margin: 8px 0 8px 0;
}

.aw-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
}

@media (max-width: 1100px) {
    .aw-kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 600px) {
    .aw-kpi-grid {
        grid-template-columns: minmax(0, 1fr);
    }
}

.aw-card {
    background: var(--aw-card);
    border: 1px solid var(--aw-border);
    border-radius: 10px;
    padding: 13px 15px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    transition: border-color 150ms ease, transform 150ms ease, box-shadow 150ms ease;
    position: relative;
    overflow: hidden;
}

.aw-card:hover {
    border-color: #CBD5E1;
    box-shadow: 0 4px 10px rgba(15, 23, 42, 0.06);
    transform: translateY(-1px);
}

.aw-card-accent {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
}

.aw-card-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
}

.aw-card-label {
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--aw-ink-sub);
}

.aw-card-icon {
    font-size: 13px;
    color: var(--aw-ink-muted);
}

.aw-card-value-row {
    display: flex;
    align-items: baseline;
    gap: 6px;
    flex-wrap: wrap;
}

.aw-card-value {
    font-family: var(--aw-font-mono);
    font-variant-numeric: tabular-nums;
    font-size: 22px;
    font-weight: 600;
    color: var(--aw-ink);
    line-height: 1.15;
}

.aw-card-unit {
    font-size: 12px;
    font-weight: 500;
    color: var(--aw-ink-muted);
}

.aw-card-desc {
    font-size: 12px;
    color: var(--aw-ink-muted);
    margin-top: 6px;
    line-height: 1.35;
    overflow-wrap: anywhere;
}

.aw-risk-tag {
    display: inline-block;
    font-family: var(--aw-font-mono);
    font-size: 13px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 6px;
}

/* Equal-Width Responsive Workspace Tabs */
[data-testid="stTabs"] [role="tablist"] {
    background: var(--aw-card) !important;
    border: 1px solid var(--aw-border) !important;
    border-radius: 10px !important;
    padding: 4px 6px !important;
    gap: 6px !important;
    margin-bottom: 14px !important;
    display: flex !important;
    flex-wrap: nowrap !important;
    width: 100% !important;
}

[data-testid="stTabs"] button[role="tab"] {
    flex: 1 1 0 !important;
    min-width: 0 !important;
    min-height: 44px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    font-family: var(--aw-font-sans) !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
    color: var(--aw-ink-sub) !important;
    padding: 8px 10px !important;
    border-radius: 7px !important;
    border-bottom: 2.5px solid transparent !important;
    transition: background-color 150ms ease, color 150ms ease, border-color 150ms ease !important;
}

[data-testid="stTabs"] button[role="tab"] p {
    margin: 0 !important;
    text-align: center !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}

[data-testid="stTabs"] button[role="tab"]:hover {
    background: #F8FAFC !important;
    color: var(--aw-ink) !important;
}

[data-testid="stTabs"] button[role="tab"]:focus-visible {
    outline: 2px solid var(--aw-accent) !important;
    outline-offset: -2px !important;
}

[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: var(--aw-accent) !important;
    background: #F0F9FF !important;
    border-bottom: 2.5px solid var(--aw-accent) !important;
}

[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    display: none !important;
}

@media (max-width: 900px) {
    [data-testid="stTabs"] [role="tablist"] {
        display: grid !important;
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
        gap: 6px !important;
    }
    [data-testid="stTabs"] button[role="tab"] {
        min-height: 42px !important;
        padding: 7px 8px !important;
    }
    [data-testid="stTabs"] button[role="tab"] p {
        white-space: normal !important;
        line-height: 1.25 !important;
    }
}

@media (max-width: 440px) {
    [data-testid="stTabs"] button[role="tab"] {
        font-size: 12.5px !important;
    }
}

/* Panels, Banners, Tables */
.aw-panel {
    background: var(--aw-card);
    border: 1px solid var(--aw-border);
    border-radius: 10px;
    padding: 15px 17px;
    margin-bottom: 12px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}

.aw-panel-title {
    font-family: var(--aw-font-display);
    font-size: 15.5px;
    font-weight: 700;
    color: var(--aw-ink);
    margin: 0 0 10px 0;
}

.aw-kv-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 6px 0;
    border-bottom: 1px solid #F1F5F9;
    font-size: 13px;
}

.aw-kv-row:last-child { border-bottom: none; }
.aw-kv-k { color: var(--aw-ink-sub); }
.aw-kv-v {
    font-family: var(--aw-font-mono);
    font-variant-numeric: tabular-nums;
    font-weight: 500;
    color: var(--aw-ink);
}

.aw-hotspot-card {
    background: #FFFFFF;
    border: 1px solid var(--aw-border);
    border-left-width: 4px;
    border-radius: 8px;
    padding: 10px 12px;
    margin-bottom: 8px;
}

.aw-notice {
    border-radius: 10px;
    padding: 12px 15px;
    margin-bottom: 12px;
    font-size: 13px;
    line-height: 1.45;
    border: 1px solid var(--aw-border);
}

.aw-notice--warn {
    background: #FFFBEB;
    border-color: #FDE68A;
    border-left: 4px solid #D97706;
    color: #78350F;
}

.aw-notice--info {
    background: #F0F9FF;
    border-color: #BAE6FD;
    border-left: 4px solid #0284C7;
    color: #0C4A6E;
}

.aw-notice--ok {
    background: #ECFDF5;
    border-color: #A7F3D0;
    border-left: 4px solid #059669;
    color: #065F46;
}

table.aw-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    background: #FFFFFF;
    border: 1px solid var(--aw-border);
    border-radius: 8px;
    overflow: hidden;
}

table.aw-table th {
    background: #F8FAFC;
    color: var(--aw-ink-sub);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 9px 11px;
    text-align: left;
    border-bottom: 1px solid var(--aw-border);
}

table.aw-table td {
    padding: 8px 11px;
    border-bottom: 1px solid #F1F5F9;
    color: var(--aw-ink);
}

table.aw-table td.num {
    font-family: var(--aw-font-mono);
    font-variant-numeric: tabular-nums;
    text-align: right;
}

[data-testid="stDataFrame"] td,
[data-testid="stDataFrame"] th {
    font-variant-numeric: tabular-nums !important;
}

@keyframes awKpiReveal {
    from {
        opacity: 0;
        transform: translateY(6px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.aw-card {
    animation: awKpiReveal 220ms cubic-bezier(0.22, 1, 0.36, 1) both;
}

.aw-ai-card {
    border-left: 4px solid #3D5A80 !important;
}

@media (prefers-reduced-motion: reduce) {
    .aw-card, section[data-testid="stSidebar"] * {
        transition: none !important;
        animation: none !important;
    }
    .aw-card:hover {
        transform: none !important;
    }
}
</style>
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
    obs_txt = escape(latest_date) if latest_date else "Data unavailable"
    type_label = "River Stretch" if site_type == "river" else "Lake"
    bg_html = (
        f" &middot; Historical background ({escape(background_source)}): {escape(role)}"
        if role
        else ""
    )
    cc_txt = f"{float(cloud_cover):.1f}%" if cloud_cover is not None and math.isfinite(float(cloud_cover)) else "N/A"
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
    <span class="aw-pill">Site: {escape(lake_name)}</span>
    <span class="aw-pill">Latest Pass: {obs_txt}</span>
    <span class="aw-pill">Cloud: {escape(cc_txt)}</span>
    <span class="aw-pill">Water: {escape(wpx_txt)}</span>
    {engine_pill}
    <span class="{pill_cls}">{escape(data_status_text)}</span>
  </div>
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
) -> str:
    """Render all 12 requested metrics across three balanced 4-column card sections."""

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

    def _fmt_num(val: float | None, fmt: str = ".2f", fallback: str = "Data unavailable") -> str:
        num = _finite(val)
        return format(num, fmt) if num is not None else fallback

    risk_score = _finite(risk_score)
    chla_latest = _finite(chla_latest)
    chla_delta = _finite(chla_delta)
    tss_latest = _finite(tss_latest)
    tss_delta = _finite(tss_delta)
    cloud_cover = _finite(cloud_cover)
    avg_ndwi = _finite(avg_ndwi)
    avg_ndci = _finite(avg_ndci)
    avg_ndti = _finite(avg_ndti)
    mean_water_px = _finite(mean_water_px)

    # 1. Risk Level
    r_fg, r_bg = risk_colors(risk_level)
    if risk_level:
        r_html = f'<span class="aw-risk-tag" style="color:{r_fg}; background:{r_bg};">{escape(risk_level)}</span>'
        if risk_explanation:
            r_desc = f"Computed by rule engine · {risk_rule or 'SPEC.md §5.3'} (proxy cutoff alone does not elevate LOW)"
        else:
            r_desc = f"Computed by rule engine · {risk_rule or 'SPEC.md §5.3'}"
    else:
        r_html = _val_span("Data unavailable", PALETTE["ink_muted"])
        r_desc = "Requires processed anomaly & hotspot data"

    # 2. Risk Score
    score_val = _fmt_num(risk_score, ".1f")
    score_unit = "/ 100" if risk_score is not None else ""
    score_desc = "Temporal + spatial corroboration score" if risk_score is not None else "Requires anomaly score & hotspot count"

    # 3. Chl-a
    chla_val = _fmt_num(chla_latest, ".2f")
    chla_unit = "µg/L" if chla_latest is not None else ""
    chla_desc = (
        f"{'+' if chla_delta >= 0 else ''}{chla_delta:.1f}% vs window median"
        if chla_delta is not None
        else ("Latest scene estimate" if chla_latest is not None else "Missing Sentinel prediction data")
    )

    # 4. TSS
    tss_val = _fmt_num(tss_latest, ".2f")
    tss_unit = "mg/L" if tss_latest is not None else ""
    tss_desc = (
        f"{'+' if tss_delta >= 0 else ''}{tss_delta:.1f}% vs window median"
        if tss_delta is not None
        else ("Latest scene estimate" if tss_latest is not None else "Missing Sentinel prediction data")
    )

    row1 = "".join(
        [
            _card_html(label="Overall Risk Level", value_html=r_html, unit="", desc=r_desc, accent=r_fg, icon="&#9670;"),
            _card_html(label="Risk Score", value_html=_val_span(score_val), unit=score_unit, desc=score_desc, accent=PALETTE["accent_primary"], icon="&#9679;"),
            _card_html(label="Estimated Chl-a", value_html=_val_span(chla_val, PALETTE["series_chla"] if chla_latest is not None else PALETTE["ink_muted"]), unit=chla_unit, desc=chla_desc, accent=PALETTE["series_chla"], icon="&#9673;"),
            _card_html(label="Estimated TSS", value_html=_val_span(tss_val, PALETTE["series_tss"] if tss_latest is not None else PALETTE["ink_muted"]), unit=tss_unit, desc=tss_desc, accent=PALETTE["series_tss"], icon="&#9673;"),
        ]
    )

    # 5. Total Anomaly Count
    anom_val = str(anomaly_count) if anomaly_count is not None else "Data unavailable"
    anom_unit = f"/ {total_passes} scenes" if anomaly_count is not None and total_passes > 0 else ""
    anom_desc = (
        anomaly_method_note or "Exceeding active Z-score cutoff"
        if anomaly_count is not None
        else "Missing anomaly time-series"
    )

    # 6. High-Severity Hotspot Count
    if high_sev_hotspots is not None:
        hs_val = str(high_sev_hotspots)
        hs_unit = f"HIGH (of {total_hotspots or 0})"
        hs_desc = "Spatial clusters with severity >= 0.70"
    else:
        hs_val = "Data unavailable"
        hs_unit = ""
        hs_desc = "Missing data/processed/spatial_hotspots.json"

    # 7. Latest Satellite Observation Date
    dt_val = latest_date or "Data unavailable"
    dt_desc = f"{total_passes} valid cloud-gated scenes in range" if total_passes > 0 else "No Sentinel-2 scenes loaded"

    # 8. Cloud Cover %
    cc_val = _fmt_num(cloud_cover, ".1f")
    cc_unit = "%" if cloud_cover is not None else ""
    cc_desc = "Tile cloud cover (latest pass)" if cloud_cover is not None else "Scene metadata unavailable"

    row2 = "".join(
        [
            _card_html(label="Total Anomaly Count", value_html=_val_span(anom_val, PALETTE["series_anom"] if anomaly_count is not None else PALETTE["ink_muted"]), unit=anom_unit, desc=anom_desc, accent=PALETTE["series_anom"], icon="&#9888;"),
            _card_html(label="High-Severity Hotspots", value_html=_val_span(hs_val, PALETTE["risk_high"] if (high_sev_hotspots or 0) > 0 else PALETTE["ink_primary"]), unit=hs_unit, desc=hs_desc, accent=PALETTE["risk_high"], icon="&#9678;"),
            _card_html(label="Latest Observation Date", value_html=_val_span(dt_val), unit="", desc=dt_desc, accent=PALETTE["accent_teal"], icon="&#128197;"),
            _card_html(label="Cloud Cover", value_html=_val_span(cc_val), unit=cc_unit, desc=cc_desc, accent="#64748B", icon="&#9729;"),
        ]
    )

    # 9-12: Spectral Indices & Water Extent
    ndwi_val = _fmt_num(avg_ndwi, ".3f")
    ndci_val = _fmt_num(avg_ndci, ".3f")
    ndti_val = _fmt_num(avg_ndti, ".3f")
    wpx_val = f"{valid_water_px:,}" if valid_water_px is not None else "Data unavailable"
    wpx_unit = "px" if valid_water_px is not None else ""
    wpx_desc = f"Mean across window: {mean_water_px:,.0f} px" if mean_water_px is not None else "Water pixel count unavailable"

    row3 = "".join(
        [
            _card_html(label="Average NDWI", value_html=_val_span(ndwi_val, PALETTE["series_ndwi"] if avg_ndwi is not None else PALETTE["ink_muted"]), unit="index" if avg_ndwi is not None else "", desc="Water extent reflectance (window mean)", accent=PALETTE["series_ndwi"], icon="&#8776;"),
            _card_html(label="Average NDCI", value_html=_val_span(ndci_val, PALETTE["series_ndci"] if avg_ndci is not None else PALETTE["ink_muted"]), unit="index" if avg_ndci is not None else "", desc="Chlorophyll red-edge proxy (window mean)", accent=PALETTE["series_ndci"], icon="&#8776;"),
            _card_html(label="Average NDTI", value_html=_val_span(ndti_val, PALETTE["series_ndti"] if avg_ndti is not None else PALETTE["ink_muted"]), unit="index" if avg_ndti is not None else "", desc="Turbidity red-green proxy (window mean)", accent=PALETTE["series_ndti"], icon="&#8776;"),
            _card_html(label="Valid Water Pixels", value_html=_val_span(wpx_val), unit=wpx_unit, desc=wpx_desc, accent=PALETTE["accent_teal"], icon="&#9638;"),
        ]
    )

    return f"""
<div class="aw-grid-heading">Risk &amp; Water-Quality Screening</div>
<div class="aw-kpi-grid">{row1}</div>
<div class="aw-grid-heading">Anomaly &amp; Scene Status</div>
<div class="aw-kpi-grid">{row2}</div>
<div class="aw-grid-heading">Spectral Indices &amp; Water Extent</div>
<div class="aw-kpi-grid">{row3}</div>
"""
