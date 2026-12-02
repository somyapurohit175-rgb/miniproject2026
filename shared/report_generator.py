"""Human-readable PDF inspection report and complete monitoring CSV export.

All values remain explicitly labelled as satellite screening estimates. The explanatory
text describes scientific meaning and the configured rule-engine mathematics without
claiming laboratory confirmation or diagnosing a pollution source.
"""
from __future__ import annotations

import io
from datetime import datetime, timezone
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, KeepTogether

DISCLAIMER = ("Satellite-derived screening estimates for field prioritization only. This platform does not independently "
              "confirm illegal dumping or replace laboratory water-quality verification. All model-derived values require "
              "appropriate field sampling and laboratory confirmation before regulatory or health decisions.")
_PALETTE = {"ink": "#1C2A30", "muted": "#4D5E64", "teal": "#145369", "rule": "#DCD9CE", "surface": "#FCFBF8",
            "LOW": "#2D6A4F", "MEDIUM": "#B4690E", "HIGH": "#B83B28"}


def _fmt(v, nd=2, unit=""):
    try:
        if v is None or pd.isna(v):
            return "Not available"
        return f"{float(v):.{nd}f}{unit}"
    except (TypeError, ValueError):
        return "Not available"


def _para(text, style):
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)


def _table(data, widths, header=True):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    rules = [("FONTSIZE", (0, 0), (-1, -1), 8), ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(_PALETTE["ink"])),
             ("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), .35, colors.HexColor(_PALETTE["rule"])),
             ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
             ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]
    if header:
        rules += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#ECEEEB")),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(rules))
    return t


def _interpretations(obs: dict, risk: dict) -> list[tuple[str, str, str]]:
    """Return feature, purpose and plain-language interpretation rows."""
    rows = []
    ndwi, ndci, ndti = obs.get("ndwi_mean"), obs.get("ndci_mean"), obs.get("ndti_mean")
    chla, tss = obs.get("pred_chla"), obs.get("pred_tss")
    anomaly = obs.get("anomaly_score")
    rows.append(("NDWI — Normalized Difference Water Index", _fmt(ndwi, 3),
        "Used to help distinguish open water from surrounding land using the way surfaces reflect near-infrared and green light. "
        "A higher/positive value commonly supports a water-like signal; a lower or negative value can indicate land, vegetation, "
        "shadow, mixed shoreline pixels, or other non-water surfaces. The exact boundary depends on the sensor, season and site; "
        "this index is not a water-safety test."))
    rows.append(("NDCI — Normalized Difference Chlorophyll Index", _fmt(ndci, 3),
        "Used as a spectral clue related to chlorophyll-bearing algae in water. A relative increase can be consistent with more "
        "algal pigment, while a decrease can indicate a weaker signal. It is an optical index, not a direct laboratory "
        "chlorophyll measurement; suspended sediment, depth and illumination can affect it."))
    rows.append(("NDTI — Normalized Difference Turbidity Index", _fmt(ndti, 3),
        "Used to screen for changes in water reflectance associated with suspended material and reduced clarity. A higher or "
        "increasing value can be consistent with more turbid water; a lower value can indicate a weaker turbidity signal. "
        "It does not identify what the particles are or prove a discharge event."))
    rows.append(("Estimated chlorophyll-a (model proxy)", _fmt(chla, 2, " mg/m³ (numerically equal to µg/L)"),
        "The model estimates a chlorophyll-a-related concentration from satellite features. Higher estimates can be consistent "
        "with greater algal biomass and may warrant a closer look at bloom conditions. Lower estimates indicate a weaker modelled "
        "signal. This is a proxy prediction, not a bottle sample or a clinical/ecological diagnosis."))
    rows.append(("Estimated total suspended solids (TSS proxy)", _fmt(tss, 2, " mg/L"),
        "TSS represents small particles suspended in water, such as sediment and organic matter. The model's estimate is used "
        "to screen for possible changes in suspended material. Higher values can mean more particles and reduced clarity; lower "
        "values indicate a weaker estimated particle load. Confirm with laboratory gravimetric testing."))
    rows.append(("Anomaly score", _fmt(anomaly, 3),
        "Measures how unusual the observation is compared with the model's learned or configured baseline. Larger values mean "
        "the observation is farther from typical patterns; smaller values are more consistent with the baseline. An anomaly is "
        "a signal to investigate, not proof of pollution. The active Z-score threshold controls when it is flagged."))
    rows.append(("Deterministic risk score and level", f"{_fmt(risk.get('score'), 1)} / 100 · {risk.get('level', 'n/a')}",
        "This is a transparent rule-engine screening score, not a probability that contamination exists. For each component, "
        "the engine scales its value from 0 at the watch threshold to 1 at the high threshold, caps it at that range, and "
        "combines the scaled values using configured weights. The final score is shown from 0 to 100. LOW/MEDIUM/HIGH are "
        "assigned using the configured level cut-offs. A higher score means more configured indicators are elevated."))
    return rows


def build_pdf_report(analysis: dict) -> bytes:
    """Build a self-explanatory 2–4 page A4 report from an analysis payload."""
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("HydroTitle", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=19, leading=23,
                        textColor=colors.HexColor(_PALETTE["ink"]), alignment=TA_LEFT, spaceAfter=5)
    h2 = ParagraphStyle("HydroSection", parent=ss["Heading2"], fontSize=12, leading=15, spaceBefore=10, spaceAfter=5,
                        textColor=colors.HexColor(_PALETTE["teal"]), keepWithNext=True)
    body = ParagraphStyle("HydroBody", parent=ss["BodyText"], fontSize=8.5, leading=12, textColor=colors.HexColor(_PALETTE["ink"]), spaceAfter=3)
    small = ParagraphStyle("HydroSmall", parent=body, fontSize=7.5, leading=10, textColor=colors.HexColor(_PALETTE["muted"]))
    label = ParagraphStyle("HydroLabel", parent=body, fontName="Helvetica-Bold", fontSize=8.2, leading=11)

    obs, risk, summ = analysis["observation"], analysis["risk"], analysis["incident_summary"]
    level = str(risk.get("level", "LOW")).upper()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16*mm, rightMargin=16*mm, topMargin=13*mm, bottomMargin=14*mm,
                            title=f"Environmental Inspection Report - {analysis.get('name', 'Water body')}",
                            author="Hydro-Observatory Water Quality Monitoring")
    width = doc.width
    elements = [Paragraph("Environmental Inspection Report", h1),
                _para("Cartographic Hydro-Observatory · Satellite-based water-quality screening", small), Spacer(1, 7)]
    meta = [["Water body", str(analysis.get("name", "n/a"))],
            ["Location", f"{analysis.get('city', 'n/a')} · {analysis.get('center_lat', 0):.5f}, {analysis.get('center_lon', 0):.5f} (WGS-84)"],
            ["Observation date (UTC)", str(analysis.get("observation_date", "n/a"))],
            ["Report generated (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")],
            ["Data provenance", str(analysis.get("data_source", "n/a"))]]
    elements += [_table(meta, [43*mm, width-43*mm], header=False), Spacer(1, 5)]
    elements.append(_para(DISCLAIMER, small))

    elements.append(Paragraph("1. Screening outcome", h2))
    riskbox = Table([[level, f"{_fmt(risk.get('score'), 1)} / 100\nComputed by deterministic rule engine"]], colWidths=[32*mm, width-32*mm])
    riskbox.setStyle(TableStyle([("BACKGROUND", (0,0), (0,0), colors.HexColor(_PALETTE.get(level, _PALETTE["LOW"]))),
        ("TEXTCOLOR", (0,0), (0,0), colors.white), ("FONTNAME", (0,0), (-1,-1), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 10), ("ALIGN", (0,0), (0,0), "CENTER"),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"), ("BOX", (0,0), (-1,-1), .5, colors.HexColor(_PALETTE["rule"])),
        ("LEFTPADDING", (0,0), (-1,-1), 8), ("TOPPADDING", (0,0), (-1,-1), 8), ("BOTTOMPADDING", (0,0), (-1,-1), 8)]))
    elements += [riskbox, Spacer(1, 4), _para("How to read this: the score summarizes how strongly the configured indicators exceed their watch levels. It is not a percentage chance of contamination. The language model does not set or change the risk score.", small)]

    # Plain-language Features of Concern block
    concerns = []
    comps = risk.get("components", {})
    concern_labels = {
        "chla": ("Chlorophyll-a (Algal Bloom Indicator)", "mg/m³", "High values indicate dense algal growth, which can reduce dissolved oxygen and harm aquatic life."),
        "tss": ("Total Suspended Solids (Turbidity / Sediment)", "mg/L", "High values indicate muddy or particle-laden water from runoff, erosion, or potential discharge."),
        "anomaly": ("Statistical Anomaly Score", "Z-score", "Indicates this satellite pass differs sharply from the water body's normal historical baseline."),
        "spectral": ("Combined Spectral Shift (NDCI / NDTI)", "index", "Indicates unusual optical color/clarity changes across the water surface."),
    }
    for k, (cname, cunit, cwhy) in concern_labels.items():
        c = comps.get(k, {})
        sub = c.get("sub_score") or 0
        if sub > 0:
            status = "HIGH (above high alert)" if (c.get("value") or 0) >= (c.get("high") or 1e9) else "ELEVATED (above watch)"
            concerns.append([_para(cname, label), _para(f"{_fmt(c.get('value'), 2)} {cunit} ({status})", small), _para(cwhy, small)])
    elements.append(Paragraph("Features of Concern (Self-Explanatory Summary)", h2))
    if concerns:
        elements.append(_table([["Feature of Concern", "Current Status & Value", "What This Indicates"]] + concerns, [48*mm, 45*mm, width-93*mm]))
    else:
        elements.append(_para("No features of concern were flagged in this observation: all monitored water-quality indicators are currently below their watch thresholds.", body))

    elements.append(Paragraph("2. Latest observation and feature interpretation", h2))
    feature_rows = [["Feature", "Observed value", "Why it is used and what the value means"]]
    for name, value, explanation in _interpretations(obs, risk):
        feature_rows.append([_para(name, label), _para(value, small), _para(explanation, small)])
    elements.append(_table(feature_rows, [48*mm, 43*mm, width-91*mm]))
    elements.append(Spacer(1, 4))
    elements.append(_para(f"Scene quality context: {obs.get('water_pixel_count', 'n/a')} valid water pixels; cloud cover {_fmt(obs.get('cloud_cover'), 1, '%')}. Cloud masking and the number of valid water pixels affect how much of the scene contributes to the estimate.", small))

    elements.append(Paragraph("3. How the risk engine calculated the score", h2))
    components = risk.get("components", {})
    comp_rows = [["Component", "Value", "Watch → high threshold", "Weight", "Scaled sub-score"]]
    for key in ("chla", "tss", "anomaly", "spectral"):
        c = components.get(key, {})
        comp_rows.append([key.upper(), _fmt(c.get("value"), 3), f"{_fmt(c.get('watch'), 2)} → {_fmt(c.get('high'), 2)} {c.get('unit', '')}",
                          _fmt(c.get("weight"), 2), _fmt(c.get("sub_score"), 3)])
    elements.append(_table(comp_rows, [27*mm, 28*mm, 53*mm, 22*mm, width-130*mm]))
    elements.append(_para("A component below its watch threshold contributes zero. Between watch and high, its contribution rises proportionally. At or above high, it is capped at the maximum contribution. The weighted contributions are combined and converted to a 0–100 score. The level cut-offs are configuration values, not universal water-quality standards.", small))
    rules = risk.get("triggered_rules", [])
    elements.append(Paragraph("4. Triggered rules", h2))
    if rules:
        rdata = [["Rule", "Severity", "Explanation"]] + [[_para(r.get("rule_id", ""), small), r.get("severity", ""), _para(r.get("message", ""), small)] for r in rules]
        elements.append(_table(rdata, [35*mm, 25*mm, width-60*mm]))
    else:
        elements.append(_para("No rules triggered. In this observation, none of the monitored components reached its active watch threshold. This does not guarantee that the water body is free of contaminants.", body))

    elements.append(Paragraph("5. Priority inspection hotspots", h2))
    hotspots = analysis.get("hotspots", [])
    if hotspots:
        hdata = [["Rank", "Latitude", "Longitude", "Severity", "NDTI", "NDCI", "Signal"]]
        for h in hotspots[:15]:
            hdata.append([str(h.get("rank", "")), _fmt(h.get("lat"), 5), _fmt(h.get("lon"), 5), _fmt(h.get("severity"), 2),
                          _fmt(h.get("ndti"), 3), _fmt(h.get("ndci"), 3), _para(h.get("signal", ""), small)])
        elements.append(_table(hdata, [13*mm, 24*mm, 24*mm, 20*mm, 17*mm, 17*mm, width-115*mm]))
        elements.append(_para("Hotspot coordinates identify locations prioritized by the spatial screening pipeline. They are locations for follow-up sampling, not confirmed discharge points.", small))
    else:
        elements.append(_para("No spatial hotspots were extracted for this observation date. This can mean no hotspot met the extraction criteria or spatial output was unavailable.", body))

    elements.append(Paragraph("6. Incident briefing and recommended action", h2))
    source_map = {"ollama": "Local SLM (Ollama)", "cloud_api": "Cloud LLM API", "deterministic_template": "Deterministic rule template"}
    source = source_map.get(summ.get("generated_by"), str(summ.get("generated_by", "Not specified")))
    elements += [_para(f"Event category: {summ.get('event_type', 'n/a')}", body),
                 _para(f"Affected location: {summ.get('affected_location', 'n/a')} · Risk: {summ.get('risk_level', level)} · Summary source: {source}", small)]
    for item in summ.get("supporting_observations", []):
        elements.append(_para("• " + item, body))
    elements.append(_para("Recommended field action: " + summ.get("recommended_action", "Prioritize field inspection and collect representative samples."), body))
    elements.append(_para("The summary is explanatory text generated from pipeline outputs. It does not independently verify a finding or alter the deterministic risk calculation.", small))

    elements.append(Paragraph("7. Important limitations and next steps", h2))
    elements.append(_para("Use this report to prioritize where and when to inspect. Review scene date, cloud cover, valid water pixels, baseline context and hotspot coordinates. For any operational decision, collect representative water samples and use accredited laboratory methods for chlorophyll-a, suspended solids and other relevant contaminants. A satellite index or model estimate cannot identify a pollutant's chemical composition, establish its source, or prove illegal dumping.", body))
    elements.append(_para(DISCLAIMER, small))
    doc.build(elements)
    return buf.getvalue()


def build_history_csv(lake_id: str, observations: list[dict], risk_by_date: dict | None = None) -> bytes:
    """Export every observation row with provenance and interpretation guidance."""
    df = pd.DataFrame(observations).copy()
    df.insert(0, "water_body_id", lake_id)
    if risk_by_date:
        df["risk_level"] = df["date"].map(lambda d: risk_by_date.get(d, {}).get("level"))
        df["risk_score"] = df["date"].map(lambda d: risk_by_date.get(d, {}).get("score"))
    df["data_status"] = "satellite-derived screening estimate; not laboratory-confirmed"
    df["interpretation_note"] = ("Higher NDCI may indicate a stronger chlorophyll-related signal; higher NDTI may indicate more turbid reflectance; "
                                  "anomaly flags indicate deviation from baseline, not proof of pollution.")
    return df.to_csv(index=False).encode("utf-8-sig")
