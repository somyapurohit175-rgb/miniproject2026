"""Hydro-Observatory daylight-first design tokens and restrained motion.

Implements the Cartographic Hydro-Observatory specification:
- Daylight-first Limestone Paper (#F6F5F0) & Basalt Slate (#1C2A30)
- Editorial serif (Fraunces) + instrument sans (IBM Plex Sans) + tabular mono (IBM Plex Mono)
- Damped ease-out micro-interactions with prefers-reduced-motion compliance
"""

LEVEL_COLORS = {"LOW": "#2D6A4F", "MEDIUM": "#B4690E", "HIGH": "#B83B28"}
LEVEL_TINTS = {"LOW": "#E6F2EC", "MEDIUM": "#FDF3E3", "HIGH": "#FBECE9"}
CARD_BG, BORDER, MUTED = "#FCFBF8", "#DCD9CE", "#4D5E64"
LAKE_COLORS = {"bellandur": "#B83B28", "hussain_sagar": "#2D6A4F", "yamuna_okhla": "#B4690E", "sukhna": "#2B7A9B"}

CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

:root {
  --bg-canvas: #F6F5F0;
  --bg-surface: #FCFBF8;
  --bg-sidebar: #ECEEEB;
  --border-hairline: #DCD9CE;
  --ink-primary: #1C2A30;
  --ink-secondary: #4D5E64;
  --brand-primary: #145369;
  --brand-water: #2B7A9B;
  --risk-low: #2D6A4F;
  --risk-medium: #B4690E;
  --risk-high: #B83B28;
  --metric-chla: #4F772D;
  --metric-tss: #9C6644;
  --ai-provenance: #3D5A80;
}

html, body, [class*="css"] {
  font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif;
  color: var(--ink-primary);
}

.stApp {
  background: var(--bg-canvas);
}

.block-container {
  padding: 1.35rem 1.5rem 2.2rem;
  max-width: 1680px;
}

h1, h2, h3 {
  font-family: 'Fraunces', Georgia, serif !important;
  color: var(--ink-primary);
  letter-spacing: -0.015em;
}
h1 { font-size: 1.85rem !important; font-weight: 600 !important; line-height: 1.2 !important; }
h2 { font-size: 1.25rem !important; font-weight: 600 !important; line-height: 1.3 !important; }
h3 { font-size: 1.08rem !important; font-weight: 600 !important; line-height: 1.3 !important; }

/* Sidebar */
[data-testid="stSidebar"] {
  background: var(--bg-sidebar);
  border-right: 1px solid var(--border-hairline);
}
[data-testid="stSidebar"] .block-container {
  padding-top: 1.2rem;
}

/* Tabular numerals for telemetry & coordinates */
[data-testid="stMetricValue"], .wq-value, .telemetry, code, pre {
  font-family: 'IBM Plex Mono', monospace;
  font-variant-numeric: tabular-nums;
}

/* KPI Cards with staggered rise-in */
.wq-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
  margin-bottom: 12px;
}
.wq-card {
  background: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 5px;
  padding: 14px 16px;
  height: 100%;
  animation: rise-in 220ms cubic-bezier(0.22, 1, 0.36, 1) both;
}
.wq-kpi-grid .wq-card:nth-child(1) { animation-delay: 0ms; }
.wq-kpi-grid .wq-card:nth-child(2) { animation-delay: 40ms; }
.wq-kpi-grid .wq-card:nth-child(3) { animation-delay: 80ms; }
.wq-kpi-grid .wq-card:nth-child(4) { animation-delay: 120ms; }

.wq-card-flash-LOW { animation: rise-in 220ms cubic-bezier(0.22, 1, 0.36, 1) both, flash-low 600ms ease-out; }
.wq-card-flash-MEDIUM { animation: rise-in 220ms cubic-bezier(0.22, 1, 0.36, 1) both, flash-medium 600ms ease-out; }
.wq-card-flash-HIGH { animation: rise-in 220ms cubic-bezier(0.22, 1, 0.36, 1) both, flash-high 600ms ease-out; }

.wq-label {
  color: var(--ink-secondary);
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-weight: 600;
}
.wq-value {
  font-size: 1.62rem;
  font-weight: 600;
  line-height: 1.15;
  margin-top: 4px;
  color: var(--ink-primary);
}
.wq-sub {
  color: var(--ink-secondary);
  font-size: 0.81rem;
  margin-top: 4px;
  line-height: 1.45;
}
.wq-pill {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 4px;
  font-size: 0.72rem;
  font-weight: 700;
  color: #FFFFFF;
  letter-spacing: 0.05em;
}
.wq-provenance-tag {
  display: inline-block;
  padding: 2px 7px;
  border-radius: 4px;
  font-size: 0.70rem;
  font-weight: 600;
  color: var(--ai-provenance);
  background: #EDF2F7;
  border: 1px solid #CBD5E1;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}

/* Mandatory Scientific Disclaimer Strip */
.wq-disclaimer {
  border: 1px solid var(--border-hairline);
  border-left: 3px solid var(--risk-medium);
  background: #FDF3E3;
  padding: 9px 13px;
  border-radius: 4px;
  color: #573D19;
  font-size: 0.83rem;
  margin: 8px 0 14px;
}

.wq-dot {
  display: inline-block;
  width: 9px;
  height: 9px;
  border-radius: 50%;
  margin-right: 7px;
}

/* AI Incident Summary Card with Mineral Indigo border draw & bullet stagger */
.wq-ai-card {
  background: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-left: 3px solid var(--ai-provenance);
  border-radius: 5px;
  padding: 14px 16px;
  animation: border-reveal 260ms cubic-bezier(0.22, 1, 0.36, 1) both;
}
.wq-ai-bullet {
  color: var(--ink-secondary);
  font-size: 0.83rem;
  line-height: 1.48;
  margin-top: 4px;
  animation: rise-in 180ms cubic-bezier(0.22, 1, 0.36, 1) both;
}
.wq-ai-bullet:nth-child(1) { animation-delay: 45ms; }
.wq-ai-bullet:nth-child(2) { animation-delay: 90ms; }
.wq-ai-bullet:nth-child(3) { animation-delay: 135ms; }

/* Workspace Tabs */
[data-testid="stTabs"] button[role="tab"] {
  font-weight: 600;
  color: var(--ink-secondary);
  border-bottom: 2px solid transparent;
  transition: color 180ms cubic-bezier(0.4, 0, 0.2, 1), border-color 180ms cubic-bezier(0.4, 0, 0.2, 1);
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  color: var(--brand-primary);
  border-bottom: 2px solid var(--brand-primary);
}
[data-testid="stTabs"] [role="tabpanel"] {
  animation: panel-settle 180ms cubic-bezier(0.4, 0, 0.2, 1) both;
}

/* Buttons & Form Submit */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  border-radius: 4px;
  border: 1px solid var(--brand-primary);
  transition: background 140ms ease-out, transform 90ms ease-out, border-color 140ms ease-out;
}
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button {
  background: var(--brand-primary);
  color: #FFFFFF;
}
.stButton > button:active, .stDownloadButton > button:active, [data-testid="stFormSubmitButton"] > button:active {
  transform: scale(0.985);
  background: #0E3D4E;
}

/* Sidebar Input Hover & Focus */
[data-testid="stTextInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stDateInput"] div[data-baseweb="input"] {
  transition: border-color 140ms ease-out, box-shadow 140ms ease-out;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within,
[data-testid="stDateInput"] div[data-baseweb="input"]:focus-within {
  border-color: var(--brand-primary) !important;
  box-shadow: 0 0 0 2px rgba(20, 83, 105, 0.22) !important;
}

/* Slider Thumb */
[data-testid="stSlider"] [role="slider"] {
  transition: transform 90ms ease-out;
}
[data-testid="stSlider"] [role="slider"]:active {
  transform: scale(1.12);
}

/* DataFrames & Charts */
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {
  background: var(--bg-surface);
  border: 1px solid var(--border-hairline);
  border-radius: 5px;
}

/* Skeleton Shimmer Loader */
.wq-skeleton {
  background: linear-gradient(90deg, #ECEEEB 25%, #F6F5F0 50%, #ECEEEB 75%);
  background-size: 200% 100%;
  animation: shimmer 1.6s linear infinite;
  border-radius: 5px;
  border: 1px solid var(--border-hairline);
}

hr { border-color: var(--border-hairline); }

@keyframes rise-in {
  from { opacity: 0; transform: translateY(6px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes panel-settle {
  from { opacity: 0; transform: translateY(4px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes border-reveal {
  from { opacity: 0; border-left-color: transparent; }
  to { opacity: 1; border-left-color: var(--ai-provenance); }
}
@keyframes flash-low {
  0% { background-color: #E6F2EC; }
  100% { background-color: var(--bg-surface); }
}
@keyframes flash-medium {
  0% { background-color: #FDF3E3; }
  100% { background-color: var(--bg-surface); }
}
@keyframes flash-high {
  0% { background-color: #FBECE9; }
  100% { background-color: var(--bg-surface); }
}
@keyframes shimmer {
  0% { background-position: 200% 0; }
  100% { background-position: -200% 0; }
}

@media (max-width: 1024px) {
  .wq-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 640px) {
  .wq-kpi-grid { grid-template-columns: 1fr; }
  .block-container { padding: 1rem 0.75rem 1.5rem; }
  h1 { font-size: 1.55rem !important; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
    scroll-behavior: auto !important;
  }
}
</style>
"""
