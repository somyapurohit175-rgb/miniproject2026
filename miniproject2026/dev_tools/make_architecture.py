"""Generates docs/figures/architecture.png (3-tier system architecture). Run: python dev_tools/make_architecture.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "architecture.png"
fig, ax = plt.subplots(figsize=(14, 9.2)); ax.set_xlim(0, 14); ax.set_ylim(0, 9.2); ax.axis("off")
C = {"t1": "#dbeafe", "t2": "#dcfce7", "t3": "#fef3c7", "edge": "#334155"}


def tier(y, h, color, title):
    ax.add_patch(FancyBboxPatch((0.3, y), 13.4, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=color, ec=C["edge"], lw=1.4))
    ax.text(0.55, y + h - 0.32, title, fontsize=12.5, fontweight="bold", color="#0f172a", va="center")


def box(x, y, w, h, text, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=C["edge"], lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.3, color="#0f172a", wrap=True)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.4, color=C["edge"]))


tier(6.55, 2.35, C["t1"], "Tier 1 - Data Ingestion & Preprocessing")
box(0.6, 7.0, 2.3, 1.1, "GLORIA lab dataset\n(Chl-a, TSS, Rrs)\nmapped to S2 bands")
box(3.2, 7.0, 2.6, 1.1, "Microsoft Planetary\nComputer\nSentinel-2 L2A (STAC)")
box(6.1, 7.0, 2.4, 1.1, "SCL cloud masking\n+ OSM lake polygons")
box(8.8, 7.0, 2.1, 1.1, "NDWI / NDCI /\nNDTI indices")
box(11.2, 7.0, 2.3, 1.1, "32x32 spatio-\ntemporal patches")
arrow(5.8, 7.55, 6.1, 7.55); arrow(8.5, 7.55, 8.8, 7.55); arrow(10.9, 7.55, 11.2, 7.55)

tier(3.35, 2.8, C["t2"], "Tier 2 - Modelling & Risk Assessment")
box(0.6, 3.65, 3.0, 1.2, "GLORIA baseline models\nRandomForest / Ridge / HGB\n(Chl-a, TSS)")
box(3.95, 3.65, 3.0, 1.2, "PyTorch CNN-LSTM\n(ONNX FP32 / INT8)\nspatio-temporal forecast")
box(7.3, 3.65, 2.6, 1.2, "Predictions +\nAnomaly score\n(Rolling MAD / residual)")
box(10.25, 3.65, 3.25, 1.2, "Deterministic Risk Engine\nscore 0-100, LOW/MED/HIGH\n+ triggered rules", fc="#bbf7d0")
arrow(3.6, 4.25, 3.95, 4.25); arrow(6.95, 4.25, 7.3, 4.25); arrow(9.9, 4.25, 10.25, 4.25)
box(6.2, 5.2, 7.3, 0.65, "Guardrailed 3-tier LLM summariser: Ollama -> Cloud API -> Template", fc="#fde68a")
arrow(11.9, 4.85, 11.9, 5.2)
ax.text(2.0, 3.5, "The LLM only explains results; a validator blocks any change of level or numbers.", fontsize=8.8, style="italic", color="#14532d")
# data flow between tiers
arrow(1.75, 7.0, 1.75, 4.85)
ax.plot([12.35, 12.35, 5.45], [7.0, 6.35, 6.35], color=C["edge"], lw=1.4); arrow(5.45, 6.35, 5.45, 4.85)

tier(0.3, 2.75, C["t3"], "Tier 3 - Serving & Dashboard")
box(0.6, 0.65, 3.4, 1.35, "FastAPI REST API\n/api/health, /water-bodies,\n/waterbodies/{id}/...,\n/metrics")
box(4.5, 0.65, 4.2, 1.35, "Streamlit + Folium + Plotly dashboard\nmaps, hotspots, KPI cards,\nlive threshold sliders, model evaluation")
box(9.2, 0.65, 4.3, 1.35, "Alerts and downloadable\nPDF inspection report / CSV history\n(with satellite-screening disclaimer)")
arrow(4.0, 1.32, 4.5, 1.32); arrow(8.7, 1.32, 9.2, 1.32)
ax.plot([11.9, 11.9, 2.3], [3.65, 2.45, 2.45], color=C["edge"], lw=1.4); arrow(2.3, 2.45, 2.3, 2.0)
ax.text(7.0, 9.0, "AI-Powered Satellite-Based Water Quality Monitoring and Anomaly Detection - System Architecture", ha="center", fontsize=13.5, fontweight="bold")
fig.savefig(OUT, dpi=170, bbox_inches="tight", facecolor="white")
print("saved", OUT)
