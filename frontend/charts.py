"""Plotly visualization builders for Trends & Anomalies, Model Evaluation, and GLORIA."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from frontend.styles import get_palette

PLOTLY_CONFIG: dict[str, Any] = {
    "displaylogo": False,
    "displayModeBar": "hover",
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "png", "filename": "aquawatch_chart", "scale": 2},
}


def _safe_num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _rolling_baseline(series: pd.Series, window: int = 5) -> tuple[pd.Series, pd.Series, pd.Series]:
    numeric = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    med = numeric.rolling(window=window, min_periods=2).median()
    mad = (numeric - med).abs().rolling(window=window, min_periods=2).median()
    spread = mad.fillna(0.0) * 1.4826 * 1.5
    return med, (med - spread).clip(lower=0.0), med + spread


def _style_chart(
    fig: go.Figure,
    *,
    title: str,
    y_title: str,
    height: int = 350,
    bottom_margin: int = 80,
    legend_y: float = -0.24,
    theme_type: str | None = "light",
) -> go.Figure:
    pal = get_palette(theme_type)
    is_dark = (theme_type or "").lower() == "dark"
    legend_bg = "rgba(17, 24, 39, 0.90)" if is_dark else "rgba(255, 255, 255, 0.92)"
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Plus Jakarta Sans, Inter, sans-serif", size=14, color=pal["ink_primary"]),
            x=0.0,
            xanchor="left",
            y=0.96,
            yanchor="top",
        ),
        height=height,
        paper_bgcolor=pal["bg_card"],
        plot_bgcolor=pal["bg_card"],
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=pal["ink_primary"]),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=pal["bg_surface_alt"],
            bordercolor=pal["border_card"],
            font=dict(family="JetBrains Mono, monospace", size=11.5, color=pal["ink_primary"]),
        ),
        margin=dict(l=56, r=20, t=52, b=bottom_margin),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="center",
            x=0.5,
            bgcolor=legend_bg,
            font=dict(size=11, color=pal["ink_secondary"]),
            tracegroupgap=8,
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=pal["grid_line"],
        linecolor=pal["border_card"],
        tickfont=dict(color=pal["ink_secondary"]),
        showspikes=True,
        spikemode="across",
        spikethickness=1,
        spikecolor=pal["ink_muted"],
        spikedash="dash",
        automargin=True,
    )
    fig.update_yaxes(
        title_text=y_title,
        title_font=dict(color=pal["ink_secondary"]),
        tickfont=dict(color=pal["ink_secondary"]),
        showgrid=True,
        gridcolor=pal["grid_line"],
        linecolor=pal["border_card"],
        zeroline=False,
        automargin=True,
    )
    return fig


def _add_empty_annotation(fig: go.Figure, message: str, theme_type: str | None = "light") -> None:
    pal = get_palette(theme_type)
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=12.5, color=pal["ink_muted"]),
    )


def build_trend_chart(
    df: pd.DataFrame,
    *,
    col: str,
    title: str,
    y_title: str,
    line_color: str,
    band_rgba: str | None = None,
    threshold_val: float | None = None,
    threshold_label: str | None = None,
    theme_type: str | None = "light",
) -> go.Figure:
    """Build an interactive single-metric historical trend chart with clean layout and bottom legend."""
    pal = get_palette(theme_type)
    fig = go.Figure()
    if df is None or df.empty or "date" not in df.columns:
        _add_empty_annotation(fig, f"No valid {y_title} observations available", theme_type=theme_type)
        return _style_chart(fig, title=title, y_title=y_title, height=370, theme_type=theme_type)

    work = df.copy()
    try:
        work["_parsed_date"] = pd.to_datetime(work["date"], format="mixed", errors="coerce")
    except (TypeError, ValueError):
        work["_parsed_date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work[work["_parsed_date"].notna()].sort_values("_parsed_date")
    if work.empty:
        _add_empty_annotation(fig, f"No valid dated {y_title} observations available", theme_type=theme_type)
        return _style_chart(fig, title=title, y_title=y_title, height=370, theme_type=theme_type)

    dates = work["_parsed_date"].dt.strftime("%Y-%m-%d").tolist()
    vals = (
        pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if col in work.columns
        else pd.Series(np.nan, index=work.index, dtype="float64")
    )
    is_anom = (
        work["is_anomaly"].fillna(False).astype(bool)
        if "is_anomaly" in work.columns
        else pd.Series(False, index=work.index, dtype="bool")
    )

    if vals.notna().sum() == 0:
        _add_empty_annotation(fig, f"No valid {y_title} measurements in selected window", theme_type=theme_type)
        return _style_chart(fig, title=title, y_title=y_title, height=370, theme_type=theme_type)

    if band_rgba is not None and vals.notna().sum() >= 3:
        _, lower, upper = _rolling_baseline(vals)
        valid = upper.notna() & lower.notna()
        if valid.any():
            b_dates = [d for d, ok in zip(dates, valid) if ok]
            b_up = [float(v) for v, ok in zip(upper, valid) if ok]
            b_lo = [float(v) for v, ok in zip(lower, valid) if ok]
            fig.add_trace(
                go.Scatter(
                    x=b_dates + b_dates[::-1],
                    y=b_up + b_lo[::-1],
                    fill="toself",
                    fillcolor=band_rgba,
                    line=dict(color="rgba(0,0,0,0)"),
                    hoverinfo="skip",
                    name="Rolling Median +/-1.5 MAD",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=[float(v) if pd.notna(v) else None for v in vals],
            mode="lines",
            name=y_title,
            line=dict(color=line_color, width=2.2),
            connectgaps=False,
            hovertemplate="%{y:.3f}<extra>" + y_title + "</extra>",
        )
    )

    normal_mask = vals.notna() & (~is_anom)
    anom_mask = vals.notna() & is_anom

    if normal_mask.any():
        fig.add_trace(
            go.Scatter(
                x=[d for d, m in zip(dates, normal_mask) if m],
                y=[float(v) for v, m in zip(vals, normal_mask) if m],
                mode="markers",
                name="Normal",
                marker=dict(symbol="circle", size=6, color=line_color, line=dict(width=1, color=pal["bg_card"])),
                hoverinfo="skip",
            )
        )

    if anom_mask.any():
        fig.add_trace(
            go.Scatter(
                x=[d for d, m in zip(dates, anom_mask) if m],
                y=[float(v) for v, m in zip(vals, anom_mask) if m],
                mode="markers",
                name="Flagged Anomaly",
                marker=dict(symbol="diamond", size=9.5, color=pal["risk_high"], line=dict(width=1.2, color=pal["bg_card"])),
                hovertemplate="ANOMALY: %{y:.3f}<extra>Flagged</extra>",
            )
        )

    thresh_num = _safe_num(threshold_val)
    if thresh_num is not None and dates:
        x_span = [dates[0], dates[-1]] if len(dates) >= 2 else [dates[0], dates[0]]
        fig.add_trace(
            go.Scatter(
                x=x_span,
                y=[thresh_num, thresh_num],
                mode="lines",
                name=threshold_label or f"Cutoff ({thresh_num:.1f})",
                line=dict(color=pal["risk_high"], width=1.6, dash="dash"),
                hoverinfo="skip",
            )
        )

    _style_chart(fig, title=title, y_title=y_title, height=370, bottom_margin=96, legend_y=-0.36, theme_type=theme_type)
    fig.update_xaxes(
        type="date",
        tickformat="%b %Y",
        nticks=6,
        tickangle=0,
        rangeslider=dict(
            visible=True,
            thickness=0.06,
            bgcolor=pal["bg_surface_alt"],
            bordercolor=pal["border_card"],
            borderwidth=1,
        ),
    )
    return fig


def build_site_model_comparison_chart(
    df: pd.DataFrame,
    *,
    lake_name: str,
    theme_type: str | None = "light",
) -> go.Figure:
    """Compare Baseline RF, CNN-LSTM FP32, and CNN-LSTM INT8 Chl-a predictions on the active lake & window."""
    pal = get_palette(theme_type)
    fig = go.Figure()
    if df is None or df.empty or "date" not in df.columns:
        _add_empty_annotation(fig, "No observations in selected window", theme_type=theme_type)
        return _style_chart(fig, title=f"Model Engine Comparison · {lake_name}", y_title="Chl-a (µg/L)", height=345, theme_type=theme_type)

    work = df.sort_values("date")
    dates = work["date"].tolist()
    series_defs = [
        ("baseline_chla", "Baseline RF", pal["accent_teal"], "dot"),
        ("cnn_chla", "CNN-LSTM FP32", pal["accent_primary"], "solid"),
        ("cnn_int8_chla", "CNN-LSTM INT8", pal["accent_violet"], "dash"),
    ]
    for col, label, color, dash in series_defs:
        if col in work.columns:
            vals = pd.to_numeric(work[col], errors="coerce")
            if vals.notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=dates,
                        y=[float(v) if pd.notna(v) else None for v in vals],
                        mode="lines+markers",
                        name=label,
                        line=dict(color=color, width=2.0, dash=dash),
                        marker=dict(size=5),
                    )
                )
    if not fig.data:
        _add_empty_annotation(fig, "No model outputs available for selected window", theme_type=theme_type)
    return _style_chart(
        fig,
        title=f"Window Model Agreement · {lake_name}",
        y_title="Chl-a Proxy (µg/L)",
        height=345,
        bottom_margin=82,
        legend_y=-0.24,
        theme_type=theme_type,
    )


def build_regression_comparison_chart(
    persist_rows: list[dict[str, Any]],
    *,
    theme_type: str | None = "light",
) -> go.Figure:
    """Bar chart comparing CNN-LSTM vs Persistence Baseline R² on global held-out test set."""
    pal = get_palette(theme_type)
    targets = [str(r.get("Target") or "Target") for r in persist_rows]
    cnn_r2 = [_safe_num(r.get("CNN_LSTM_R2")) for r in persist_rows]
    per_r2 = [_safe_num(r.get("Persist_R2")) for r in persist_rows]

    fig = go.Figure(
        data=[
            go.Bar(name="CNN-LSTM (ONNX FP32)", x=targets, y=cnn_r2, marker_color=pal["accent_primary"]),
            go.Bar(name="Persistence Baseline", x=targets, y=per_r2, marker_color=pal["ink_muted"]),
        ]
    )
    fig.update_layout(barmode="group")
    return _style_chart(
        fig,
        title="Test R² vs Persistence (n=32)",
        y_title="R² (higher is better)",
        height=345,
        bottom_margin=82,
        legend_y=-0.24,
        theme_type=theme_type,
    )


def build_anomaly_benchmark_chart(
    mad_metrics: dict[str, Any],
    cnn_metrics: dict[str, Any],
    *,
    theme_type: str | None = "light",
) -> go.Figure:
    """Bar chart comparing Precision, Recall, F1, and ROC-AUC on semi-synthetic benchmark."""
    pal = get_palette(theme_type)
    names = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    mad_vals = [_safe_num(mad_metrics.get(k)) for k in ("Precision", "Recall", "F1", "ROC-AUC")]
    cnn_vals = [_safe_num(cnn_metrics.get(k)) for k in ("Precision", "Recall", "F1", "ROC-AUC")]

    fig = go.Figure(
        data=[
            go.Bar(name="Day 2 Rolling MAD", x=names, y=mad_vals, marker_color=pal["accent_teal"]),
            go.Bar(name="CNN-LSTM Residual", x=names, y=cnn_vals, marker_color=pal["series_anom"]),
        ]
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.05])
    return _style_chart(
        fig,
        title="Semi-Synthetic Plume Benchmark (n=64)",
        y_title="Score (0–1)",
        height=345,
        bottom_margin=82,
        legend_y=-0.24,
        theme_type=theme_type,
    )


def build_latency_size_chart(
    sizes: dict[str, Any],
    batch1: dict[str, Any],
    *,
    theme_type: str | None = "light",
) -> go.Figure:
    """Compare PyTorch FP32 vs ONNX FP32 vs ONNX INT8 CPU latency."""
    pal = get_palette(theme_type)
    labels = ["PyTorch FP32", "ONNX FP32", "ONNX INT8"]
    keys = ["pytorch_fp32", "onnx_fp32", "onnx_int8"]
    means = [_safe_num((batch1.get(k) or {}).get("mean_ms")) for k in keys]
    p95s = [_safe_num((batch1.get(k) or {}).get("p95_ms")) for k in keys]

    fig = go.Figure(
        data=[
            go.Bar(name="Mean (ms)", x=labels, y=means, marker_color=pal["accent_primary"]),
            go.Bar(name="P95 (ms)", x=labels, y=p95s, marker_color=pal["series_tss"]),
        ]
    )
    fig.update_layout(barmode="group")
    return _style_chart(
        fig,
        title="CPU Latency Comparison (Batch=1)",
        y_title="Milliseconds (lower is faster)",
        height=345,
        bottom_margin=82,
        legend_y=-0.24,
        theme_type=theme_type,
    )


def build_gloria_scatter_chart(
    gloria_df: pd.DataFrame,
    *,
    theme_type: str | None = "light",
) -> go.Figure:
    """Plot real QC-passed GLORIA Chl-a vs TSS relationship (log-log) when available."""
    pal = get_palette(theme_type)
    fig = go.Figure()
    if gloria_df is None or gloria_df.empty or not {"Chla_effective", "TSS"}.issubset(gloria_df.columns):
        _add_empty_annotation(fig, "GLORIA Chl-a and TSS columns unavailable", theme_type=theme_type)
        return _style_chart(fig, title="GLORIA Chl-a vs TSS", y_title="TSS (mg/L)", height=350, theme_type=theme_type)

    work = gloria_df.copy()
    work["Chla_effective"] = pd.to_numeric(work["Chla_effective"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    work["TSS"] = pd.to_numeric(work["TSS"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if "Site_name" not in work.columns:
        work["Site_name"] = "Unknown site"
    if "Country" not in work.columns:
        work["Country"] = ""

    sub = work[["Chla_effective", "TSS", "Site_name", "Country"]].dropna(subset=["Chla_effective", "TSS"])
    sub = sub[(sub["Chla_effective"] > 0) & (sub["TSS"] > 0)]
    if sub.empty:
        _add_empty_annotation(fig, "No positive finite Chl-a / TSS matchups in GLORIA", theme_type=theme_type)
        return _style_chart(fig, title="GLORIA Chl-a vs TSS", y_title="TSS (mg/L)", height=350, theme_type=theme_type)

    if len(sub) > 1500:
        sub = sub.sample(n=1500, random_state=42)

    hover_labels = sub["Site_name"].fillna("Unknown").astype(str) + " (" + sub["Country"].fillna("").astype(str) + ")"
    fig.add_trace(
        go.Scatter(
            x=sub["Chla_effective"],
            y=sub["TSS"],
            mode="markers",
            name="QC-Passed Matchups",
            text=hover_labels,
            marker=dict(size=6, color=pal["accent_teal"], opacity=0.58),
            hovertemplate="%{text}<br>Chl-a: %{x:.2f} µg/L<br>TSS: %{y:.2f} mg/L<extra>GLORIA</extra>",
        )
    )
    _style_chart(
        fig,
        title=f"GLORIA In-Situ Chl-a vs TSS (n={len(sub):,} shown)",
        y_title="TSS (mg/L, log scale)",
        height=360,
        bottom_margin=82,
        legend_y=-0.22,
        theme_type=theme_type,
    )
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(type="log", title_text="Chl-a (µg/L, log scale)")
    fig.update_yaxes(type="log")
    return fig
