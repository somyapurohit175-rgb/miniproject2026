"""Plotly charts using the Hydro-Observatory daylight palette and model evaluation."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from frontend.utils.theme import LAKE_COLORS, LEVEL_COLORS

FIG_DIR = Path(__file__).resolve().parents[2] / "docs" / "figures"
_LAYOUT = dict(template="plotly_white", paper_bgcolor="#FCFBF8", plot_bgcolor="#FCFBF8",
               margin=dict(l=10, r=10, t=40, b=10), height=300, legend=dict(orientation="h", y=-0.2),
               font=dict(size=12, color="#1C2A30"), xaxis=dict(gridcolor="#ECEEEB"), yaxis=dict(gridcolor="#ECEEEB"))


def _df(obs):
    d = pd.DataFrame(obs)
    d["date"] = pd.to_datetime(d["date"])
    return d


def param_chart(obs, col, title, unit, watch=None, high=None, color="#2B7A9B"):
    d = _df(obs)
    fig = go.Figure(go.Scatter(x=d["date"], y=d[col], mode="lines+markers", line=dict(color=color, width=2), marker=dict(size=5), name=title))
    flagged = d[d["is_anomaly"] & d[col].notna()]
    if len(flagged):
        fig.add_trace(go.Scatter(x=flagged["date"], y=flagged[col], mode="markers", name="anomaly flagged",
                                 marker=dict(color=LEVEL_COLORS["HIGH"], size=10, symbol="diamond")))
    if watch is not None:
        fig.add_hline(y=watch, line_dash="dot", line_color=LEVEL_COLORS["MEDIUM"], annotation_text="watch")
    if high is not None:
        fig.add_hline(y=high, line_dash="dash", line_color=LEVEL_COLORS["HIGH"], annotation_text="high")
    fig.update_layout(title=f"{title} ({unit})", **_LAYOUT)
    return fig


def indices_chart(obs):
    d = _df(obs)
    fig = go.Figure()
    for col, name, c in (("ndwi_mean", "NDWI", "#2B7A9B"), ("ndci_mean", "NDCI", "#4F772D"), ("ndti_mean", "NDTI", "#B4690E")):
        fig.add_trace(go.Scatter(x=d["date"], y=d[col], name=name, mode="lines+markers", line=dict(color=c, width=2), marker=dict(size=4)))
    fig.update_layout(title="Spectral indices (lake median)", **_LAYOUT)
    return fig


def anomaly_chart(obs, z):
    d = _df(obs)
    fig = go.Figure(go.Bar(x=d["date"], y=d["anomaly_score"], marker_color=[LEVEL_COLORS["HIGH"] if a else "#DCD9CE" for a in d["is_anomaly"]], name="anomaly score"))
    fig.add_hline(y=z, line_dash="dash", line_color=LEVEL_COLORS["MEDIUM"], annotation_text=f"threshold {z:g}")
    fig.update_layout(title="Anomaly score", **_LAYOUT)
    return fig


def compare_bar(df, col, title, unit):
    fig = go.Figure(go.Bar(x=df["Water body"], y=df[col], marker_color=[LAKE_COLORS.get(i, "#2B7A9B") for i in df["id"]], text=df[col].round(1), textposition="outside"))
    fig.update_layout(title=f"{title} ({unit})", **{**_LAYOUT, "height": 280})
    return fig


# ------------------------------------------------------------------ model evaluation
def _fmt_sci(v):
    return "n/a" if v is None else (f"{v:.3g}" if abs(v) >= 1e6 else f"{v:.4f}")


def evaluation_tab(metrics: dict):
    if not metrics or metrics.get("status") == "pending":
        st.info("Model evaluation pending: metrics_comparison.json has not been merged yet. No placeholder results are shown.")
        return
    src = metrics.get("source", "")
    if src == "notebook_outputs":
        st.warning("Showing numbers transcribed from Somya's executed notebook outputs. Drop `models/metrics_comparison.json` into `models/` to use the official file.")
    else:
        st.caption(f"Source: {src}")
    if metrics.get("scientific_note"):
        st.caption(metrics["scientific_note"])

    st.subheader("Table 1 - Water-quality regression performance")
    reg = pd.DataFrame(metrics.get("regression", []))
    if len(reg):
        t = reg.rename(columns={"target": "Target", "model": "Model", "test_set": "Test set", "r2": "R²", "mae": "MAE", "rmse": "RMSE", "r2_log": "R² (log)"})
        for c in ("R²", "MAE", "RMSE", "R² (log)"):
            t[c] = t[c].map(lambda v: _fmt_sci(None if pd.isna(v) else v))
        st.dataframe(t[["Target", "Model", "Test set", "R²", "MAE", "RMSE", "R² (log)"]], hide_index=True, width="stretch")
    else:
        st.info("Pending.")

    st.subheader("Table 2 - Anomaly-detection performance")
    an = pd.DataFrame(metrics.get("anomaly", []))
    if len(an):
        st.dataframe(an.rename(columns={"detector": "Detector", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"})
                       [["Detector", "Precision", "Recall", "F1", "ROC-AUC"]], hide_index=True, width="stretch")
        if metrics.get("anomaly_note"):
            st.caption(metrics["anomaly_note"])
        fig = go.Figure()
        for m_, c in (("precision", "#2B7A9B"), ("recall", "#4F772D"), ("f1", "#B4690E")):
            fig.add_trace(go.Bar(x=an["detector"], y=an[m_], name=m_.capitalize(), marker_color=c))
        fig.update_layout(barmode="group", title="Anomaly detection: Rolling MAD vs CNN-LSTM", **_LAYOUT)
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Pending.")

    st.subheader("ONNX optimisation comparison")
    opt = pd.DataFrame(metrics.get("optimization", []))
    if len(opt):
        batch = st.radio("Batch size", sorted(opt["batch"].unique()), horizontal=True)
        o = opt[opt["batch"] == batch]
        c1, c2 = st.columns(2)
        fig1 = go.Figure(go.Bar(x=o["model"], y=o["mean_ms"], marker_color=["#8b95a5", "#2B7A9B", "#B4690E"], text=o["mean_ms"].round(2), textposition="outside"))
        fig1.update_layout(title=f"CPU inference latency, mean ms ({batch})", **_LAYOUT)
        fig2 = go.Figure(go.Bar(x=o["model"], y=o["size_mb"], marker_color=["#8b95a5", "#2B7A9B", "#B4690E"], text=o["size_mb"].round(4), textposition="outside"))
        fig2.update_layout(title="Model size (MB)", **_LAYOUT)
        c1.plotly_chart(fig1, width="stretch"); c2.plotly_chart(fig2, width="stretch")
        st.dataframe(o.rename(columns={"model": "Model", "size_mb": "Size (MB)", "mean_ms": "Mean (ms)", "median_ms": "Median (ms)", "p95_ms": "P95 (ms)", "max_diff": "Max output deviation"})
                     .drop(columns=["batch"]), hide_index=True, width="stretch")
    else:
        st.info("Pending.")
    for lim in metrics.get("limitations", []) or []:
        st.caption("• " + str(lim))

    st.subheader("Training & parity figures")
    figs = [("cnn_lstm_loss_curve.png", "CNN-LSTM training / validation loss"), ("baseline_vs_cnn_lstm.png", "Baseline vs CNN-LSTM"),
            ("cnn_lstm_actual_vs_predicted.png", "CNN-LSTM actual vs predicted"), ("cnn_lstm_anomaly_comparison.png", "Anomaly comparison"),
            ("onnx_parity.png", "ONNX parity"), ("anomaly_benchmark_evaluation.png", "Synthetic benchmark ROC")]
    found = [(f, c) for f, c in figs if (FIG_DIR / f).is_file()]
    if not found:
        st.caption("Training/parity figures not found in docs/figures/ yet (copy them from Somya's branch).")
    for f, c in found:
        st.image(str(FIG_DIR / f), caption=c)
