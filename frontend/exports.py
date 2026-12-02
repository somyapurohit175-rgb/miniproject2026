"""Working A4 PDF Inspection Report and UTF-8 CSV Monitoring Dataset exporters."""

from __future__ import annotations

import io
import math
import textwrap
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from frontend.styles import MANDATORY_DISCLAIMER, PALETTE, risk_colors

CSV_COLUMNS = [
    "date",
    "cloud_pct",
    "valid_water_pixels",
    "ndwi_mean",
    "ndci_mean",
    "ndti_mean",
    "chla_est_ug_l",
    "tss_est_mg_l",
    "anomaly_score",
    "is_anomaly",
    "risk_score",
    "risk_level",
    "risk_rule_triggered",
]


def build_filtered_csv_bytes(records: list[dict[str, Any]]) -> bytes:
    """Serialize all filtered observations into UTF-8 CSV."""
    rows = []
    for r in records:
        rows.append(
            {
                "date": r.get("date"),
                "cloud_pct": r.get("cloud_cover"),
                "valid_water_pixels": r.get("water_pixel_count"),
                "ndwi_mean": r.get("NDWI_med"),
                "ndci_mean": r.get("NDCI_med"),
                "ndti_mean": r.get("NDTI_med"),
                "chla_est_ug_l": r.get("chla_est_ug_l"),
                "tss_est_mg_l": r.get("tss_est_mg_l"),
                "anomaly_score": r.get("anomaly_score"),
                "is_anomaly": r.get("is_anomaly"),
                "risk_score": r.get("risk_score"),
                "risk_level": r.get("risk_level"),
                "risk_rule_triggered": r.get("risk_rule_triggered"),
            }
        )
    out_df = pd.DataFrame(rows, columns=CSV_COLUMNS).replace([np.inf, -np.inf], np.nan)
    return out_df.to_csv(index=False).encode("utf-8")


def _fmt(val: Any, decimals: int = 2, suffix: str = "") -> str:
    if val is None or isinstance(val, bool):
        return "Unavailable"
    try:
        num = float(val)
        if pd.isna(num) or not math.isfinite(num):
            return "Unavailable"
        return f"{num:.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return "Unavailable"


def build_inspection_pdf_bytes(
    *,
    water_body: dict[str, Any],
    report: dict[str, Any],
    latest_row: dict[str, Any],
    model_choice: str,
) -> bytes:
    """Generate a clean A4 inspection report PDF from local deterministic assessment data."""
    buf = io.BytesIO()
    lake_name = str(water_body.get("lake_name") or "Water Body")
    city = str(water_body.get("city") or "")
    obs_date = str(report.get("observation_date") or "Unavailable")
    risk_level = str(report.get("risk_level") or "LOW").upper()
    risk_score = report.get("risk_score")
    fg, bg = risk_colors(risk_level)

    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), facecolor="#FFFFFF")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax.text(0.06, 0.948, "AQUAWATCH SENTINEL · WATER QUALITY SCREENING REPORT", fontsize=9, fontweight="bold", color=PALETTE["accent_primary"])
        ax.text(0.06, 0.916, f"{lake_name} ({city})" if city else lake_name, fontsize=18, fontweight="bold", color=PALETTE["ink_primary"])
        ax.text(
            0.06,
            0.893,
            f"Observation Date: {obs_date}   |   Model: {model_choice}   |   "
            f"Coords: {_fmt(water_body.get('center_lat'), 4)} N, {_fmt(water_body.get('center_lon'), 4)} E",
            fontsize=8.5,
            color=PALETTE["ink_secondary"],
            family="monospace",
        )

        # Risk status bar
        ax.add_patch(plt.Rectangle((0.06, 0.83), 0.88, 0.048, facecolor=bg, edgecolor=fg, linewidth=1.2))
        ax.text(0.08, 0.854, f"RISK LEVEL: {risk_level}   |   SCORE: {_fmt(risk_score, 1)} / 100", fontsize=11, fontweight="bold", color=fg, va="center", family="monospace")
        ax.text(0.92, 0.854, f"Rule: {report.get('risk_rule_triggered', 'N/A')}", fontsize=8.5, color=PALETTE["ink_primary"], va="center", ha="right", family="monospace")

        y = 0.795
        ax.text(0.06, y, "1. LATEST SATELLITE TELEMETRY", fontsize=10, fontweight="bold", color=PALETTE["accent_primary"])
        y -= 0.023
        wpx = latest_row.get("water_pixel_count")
        wpx_txt = f"{int(wpx):,}" if wpx is not None and not pd.isna(wpx) else "Unavailable"
        telemetry = [
            f"Estimated Chl-a: {_fmt(latest_row.get('chla_est_ug_l'), 2, ' ug/L')}     |     Estimated TSS: {_fmt(latest_row.get('tss_est_mg_l'), 2, ' mg/L')}",
            f"Spectral Medians: NDWI {_fmt(latest_row.get('NDWI_med'), 4)}   |   NDCI {_fmt(latest_row.get('NDCI_med'), 4)}   |   NDTI {_fmt(latest_row.get('NDTI_med'), 4)}",
            f"Cloud Cover: {_fmt(latest_row.get('cloud_cover'), 1, '%')}   |   Water Pixels: {wpx_txt}   |   Anomaly Z: {_fmt(latest_row.get('anomaly_score'), 3)}",
        ]
        for line in telemetry:
            ax.text(0.06, y, line, fontsize=8.5, color=PALETTE["ink_primary"], family="monospace")
            y -= 0.021

        y -= 0.014
        ax.text(0.06, y, "2. DETERMINISTIC ASSESSMENT & INCIDENT SUMMARY", fontsize=10, fontweight="bold", color=PALETTE["accent_primary"])
        y -= 0.022
        raw_obs = report.get("supporting_observations") or []
        obs_str = " | ".join(raw_obs) if isinstance(raw_obs, list) else str(raw_obs or "None recorded.")
        rules_list = report.get("triggered_rules") or []
        rules_str = ", ".join(str(r) for r in rules_list) if rules_list else str(report.get("risk_rule_triggered") or "N/A")
        summary_src = str(report.get("summary_source") or "Deterministic Template")

        sections = [
            ("Event Category & Source", f"{report.get('event_type') or 'Unavailable'}  |  Summary Source: {summary_src}"),
            ("Triggered Rules", rules_str),
            ("Affected Location", str(report.get("affected_location") or "Unavailable")),
            ("Supporting Observations", obs_str),
            ("Recommended Field Action", str(report.get("recommended_action") or "Unavailable")),
        ]
        for lbl, body in sections:
            if y < 0.24:
                break
            ax.text(0.06, y, f"{lbl}:", fontsize=9, fontweight="bold", color=PALETTE["ink_primary"])
            y -= 0.016
            for line in textwrap.wrap(body, width=95)[:5]:
                if y < 0.20:
                    break
                ax.text(0.075, y, line, fontsize=8.4, color=PALETTE["ink_primary"])
                y -= 0.0155
            y -= 0.006

        hotspots = report.get("supporting_hotspots") or []
        y -= 0.008
        ax.text(0.06, y, f"3. RANKED SPATIAL HOTSPOTS ({len(hotspots)})", fontsize=10, fontweight="bold", color=PALETTE["accent_primary"])
        y -= 0.02
        if not hotspots:
            ax.text(0.075, y, "No spatial hotspots recorded for this observation date.", fontsize=8.5, color=PALETTE["ink_secondary"])
        else:
            ax.text(0.06, y, "Rank  Hotspot ID                     Lat        Lon        Px   Sev    Signal", fontsize=8, fontweight="bold", color=PALETTE["accent_primary"], family="monospace")
            y -= 0.017
            for idx, hs in enumerate(hotspots[:8], start=1):
                if y < 0.125:
                    break
                row_txt = (
                    f"#{idx:<3d}  {str(hs.get('hotspot_id', ''))[:28]:<28s}  "
                    f"{_fmt(hs.get('lat'), 5):>8s}  {_fmt(hs.get('lon'), 5):>8s}  "
                    f"{str(hs.get('pixel_count', 0)):>3s}  {_fmt(hs.get('severity_score'), 3):>5s}  "
                    f"{str(hs.get('dominant_signal', ''))}"
                )
                ax.text(0.06, y, row_txt, fontsize=8, color=PALETTE["ink_primary"], family="monospace")
                y -= 0.016

        ax.add_patch(plt.Rectangle((0.06, 0.045), 0.88, 0.055, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0))
        fy = 0.082
        for line in textwrap.wrap(f"SCIENTIFIC DISCLAIMER: {MANDATORY_DISCLAIMER}", width=96):
            ax.text(0.075, fy, line, fontsize=8, color=PALETTE["ink_secondary"])
            fy -= 0.016

        pdf.savefig(fig, facecolor="#FFFFFF")
        plt.close(fig)

    buf.seek(0)
    return buf.getvalue()
