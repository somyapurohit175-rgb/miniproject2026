"""Hydro-Observatory daylight-first design tokens and restrained motion."""
LEVEL_COLORS = {"LOW": "#2D6A4F", "MEDIUM": "#B4690E", "HIGH": "#B83B28"}
CARD_BG, BORDER, MUTED = "#FCFBF8", "#DCD9CE", "#4D5E64"
LAKE_COLORS = {"bellandur": "#B83B28", "hussain_sagar": "#2D6A4F", "yamuna_okhla": "#B4690E", "sukhna": "#2B7A9B"}

CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
:root { --canvas:#F6F5F0; --surface:#FCFBF8; --sidebar:#ECEEEB; --rule:#DCD9CE; --ink:#1C2A30; --muted:#4D5E64; --teal:#145369; --water:#2B7A9B; --low:#2D6A4F; --medium:#B4690E; --high:#B83B28; }
html, body, [class*="css"] { font-family:'IBM Plex Sans',Segoe UI,sans-serif; color:var(--ink); }
.stApp { background:var(--canvas); }
.block-container { padding:1.35rem 1.5rem 2.2rem; max-width:1680px; }
h1,h2,h3 { font-family:'Fraunces',Georgia,serif !important; color:var(--ink); letter-spacing:-.015em; }
h1 { font-size:2rem !important; font-weight:600 !important; }
h2 { font-size:1.35rem !important; }
h3 { font-size:1.1rem !important; }
[data-testid="stSidebar"] { background:var(--sidebar); border-right:1px solid var(--rule); }
[data-testid="stSidebar"] .block-container { padding-top:1.2rem; }
[data-testid="stMetricValue"], .wq-value, .telemetry { font-family:'IBM Plex Mono',monospace; font-variant-numeric:tabular-nums; }
[data-testid="stMetric"] { background:var(--surface); border:1px solid var(--rule); border-radius:5px; padding:14px 16px; animation:rise-in 220ms cubic-bezier(.22,1,.36,1) both; }
[data-testid="stMetric"]:nth-child(2) { animation-delay:40ms; } [data-testid="stMetric"]:nth-child(3) { animation-delay:80ms; } [data-testid="stMetric"]:nth-child(4) { animation-delay:120ms; }
.wq-card { background:var(--surface); border:1px solid var(--rule); border-radius:5px; padding:13px 15px; height:100%; }
.wq-label { color:var(--muted); font-size:.72rem; text-transform:uppercase; letter-spacing:.07em; font-weight:600; }
.wq-value { font-size:1.65rem; font-weight:600; line-height:1.25; margin-top:3px; color:var(--ink); }
.wq-sub { color:var(--muted); font-size:.82rem; margin-top:3px; line-height:1.45; }
.wq-pill { display:inline-block; padding:2px 8px; border-radius:3px; font-size:.75rem; font-weight:700; color:white; letter-spacing:.04em; }
.wq-disclaimer { border:1px solid var(--rule); border-left:3px solid var(--medium); background:#FDF3E3; padding:10px 13px; border-radius:4px; color:#573D19; font-size:.84rem; margin:10px 0 16px; }
.wq-dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:7px; }
[data-testid="stTabs"] button[role="tab"] { font-weight:600; color:var(--muted); border-bottom:2px solid transparent; transition:color 180ms,border-color 180ms; }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color:var(--teal); border-bottom:2px solid var(--teal); }
.stButton>button, .stDownloadButton>button { border-radius:4px; border:1px solid var(--teal); transition:background 140ms ease-out,transform 90ms ease-out; }
.stButton>button[kind="primary"] { background:var(--teal); color:white; }
.stButton>button:active, .stDownloadButton>button:active { transform:scale(.985); background:#0E3D4E; }
[data-testid="stTextInput"] input:focus, [data-testid="stSelectbox"] div:focus-within { outline:2px solid #14536938; border-color:var(--teal); }
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"] { background:var(--surface); border:1px solid var(--rule); border-radius:5px; }
hr { border-color:var(--rule); }
@keyframes rise-in { from { opacity:0; transform:translateY(6px); } to { opacity:1; transform:translateY(0); } }
@media (max-width: 900px) { .block-container { padding:1rem .75rem 1.5rem; } h1 { font-size:1.65rem !important; } [data-testid="stHorizontalBlock"] { gap:.65rem; } }
@media (prefers-reduced-motion: reduce) { *,*::before,*::after { animation-duration:.01ms !important; animation-iteration-count:1 !important; transition-duration:.01ms !important; scroll-behavior:auto !important; } }
</style>
"""
