"""Day-1 mock data for the four lakes + loaders for the real artifacts when they exist.

Mock series are calibrated to the *real* summary statistics printed in Somya's notebooks
(lake-wise predicted Chla/TSS medians, spectral medians, date ranges, observation counts,
latest-pass hotspot counts, final anomaly counts). They are labelled data_source="mock"
everywhere in the UI. Real files take over automatically when present:
  data/processed/sentinel_final_predictions.csv   (Day 3 final predictions)
  data/processed/spatial_hotspots.json            (or latest_hotspots.json)
  models/metrics_comparison.json                  (Day 3 metrics)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR, MODELS_DIR = ROOT / "data" / "processed", ROOT / "models"
REF_METRICS = ROOT / "data" / "reference" / "notebook_output_metrics.json"

WATER_BODIES = {
    "bellandur": {"id": "bellandur", "name": "Bellandur Lake", "city": "Bengaluru", "center_lat": 12.9342, "center_lon": 77.6628,
                  "bbox": [77.645, 12.920, 77.685, 12.946], "role": "High pollution / foam & turbidity spikes"},
    "hussain_sagar": {"id": "hussain_sagar", "name": "Hussain Sagar", "city": "Hyderabad", "center_lat": 17.4248, "center_lon": 78.4733,
                      "bbox": [78.455, 17.408, 78.492, 17.442], "role": "Urban eutrophication / seasonal Chl-a"},
    "yamuna_okhla": {"id": "yamuna_okhla", "name": "Yamuna River (Okhla Stretch)", "city": "Delhi / Noida", "center_lat": 28.5585,
                     "center_lon": 77.3076, "bbox": [77.292, 28.545, 77.322, 28.575], "role": "Industrial / sewage discharge anomalies"},
    "sukhna": {"id": "sukhna", "name": "Sukhna Lake", "city": "Chandigarh", "center_lat": 30.7421, "center_lon": 76.8188,
               "bbox": [76.803, 30.733, 76.835, 30.752], "role": "Cleaner baseline / control reference"},
}
LAKE_IDS = list(WATER_BODIES)
DISCLAIMER = ("Satellite-derived screening estimates (Sentinel-2 L2A + zero-shot GLORIA-trained proxy models). "
              "Not laboratory-confirmed measurements.")

# calibration from notebook 03 / 03b / 04 outputs
_CAL = {
    "bellandur": dict(start="2024-06-01", end="2026-11-23", chla_med=98.9, chla_sd=0.65, tss_med=35.8, tss_sd=1.0, ndci=0.136, px=(30, 233), n_anom=11, n_hot=3),
    "hussain_sagar": dict(start="2024-06-16", end="2026-11-18", chla_med=270.3, chla_sd=0.45, tss_med=53.7, tss_sd=0.6, ndci=0.268, px=(814, 931), n_anom=1, n_hot=0),
    "yamuna_okhla": dict(start="2024-06-02", end="2026-11-24", chla_med=62.8, chla_sd=0.55, tss_med=37.4, tss_sd=1.1, ndci=0.073, px=(400, 900), n_anom=2, n_hot=1),
    "sukhna": dict(start="2024-06-02", end="2026-11-24", chla_med=96.0, chla_sd=0.6, tss_med=48.2, tss_sd=0.8, ndci=0.149, px=(500, 900), n_anom=1, n_hot=0),
}
COLUMNS = ["water_body_id", "date", "cloud_cover", "water_pixel_count", "ndwi_mean", "ndci_mean", "ndti_mean",
           "pred_chla", "pred_tss", "anomaly_score", "is_anomaly"]


def _mock_timeseries(lake: str) -> pd.DataFrame:
    c = _CAL[lake]
    rng = np.random.default_rng(sum(map(ord, lake)))
    dates = pd.to_datetime(np.linspace(pd.Timestamp(c["start"]).value, pd.Timestamp(c["end"]).value, 32)).normalize()
    n = 32
    season = np.sin(np.linspace(0, 2 * np.pi * 2.4, n))
    chla = c["chla_med"] * np.exp(rng.normal(0, c["chla_sd"], n) * 0.6 + 0.25 * season)
    tss = c["tss_med"] * np.exp(rng.normal(0, c["tss_sd"], n) * 0.6)
    ndci = c["ndci"] + 0.06 * season + rng.normal(0, 0.03, n)
    ndti = -0.10 + rng.normal(0, 0.05, n)
    ndwi = 0.30 + 0.15 * rng.normal(size=n)
    score = np.abs(rng.normal(0, 0.9, n))
    anom_idx = rng.choice(np.arange(8, n - 1), size=c["n_anom"], replace=False)
    score[anom_idx] = rng.uniform(2.4, 6.5, size=len(anom_idx))
    score[-1] = score[-1] if c["n_anom"] else min(score[-1], 1.2)
    px = rng.integers(c["px"][0], c["px"][1], n)
    df = pd.DataFrame({"water_body_id": lake, "date": dates.strftime("%Y-%m-%d"), "cloud_cover": np.abs(rng.normal(3, 5, n)).round(4),
                       "water_pixel_count": px, "ndwi_mean": ndwi.round(4), "ndci_mean": ndci.round(4), "ndti_mean": ndti.round(4),
                       "pred_chla": chla.round(2), "pred_tss": tss.round(2), "anomaly_score": score.round(3)})
    df["is_anomaly"] = df["anomaly_score"] > 2.0
    df.loc[:3, ["pred_chla", "pred_tss", "anomaly_score"]] = np.nan   # warm-up rows, like the real CSV
    df.loc[:3, "is_anomaly"] = False
    return df[COLUMNS]


_cache: dict = {}


def real_files_present() -> dict:
    return {"final_predictions": (DATA_DIR / "sentinel_final_predictions.csv").is_file(),
            "hotspots": (DATA_DIR / "spatial_hotspots.json").is_file() or (DATA_DIR / "latest_hotspots.json").is_file(),
            "metrics": (MODELS_DIR / "metrics_comparison.json").is_file()}


def load_timeseries_df() -> tuple[pd.DataFrame, str]:
    if "ts" in _cache:
        return _cache["ts"]
    p = DATA_DIR / "sentinel_final_predictions.csv"
    if p.is_file():
        df = pd.read_csv(p)
        miss = [c for c in COLUMNS if c not in df.columns]
        if not miss:
            out = (df[COLUMNS].sort_values(["water_body_id", "date"]).reset_index(drop=True), "real_csv")
            _cache["ts"] = out
            return out
    df = pd.concat([_mock_timeseries(l) for l in LAKE_IDS], ignore_index=True)
    _cache["ts"] = (df, "mock")
    return _cache["ts"]


def _mock_hotspots(lake: str, date: str, n: int) -> list[dict]:
    wb = WATER_BODIES[lake]
    rng = np.random.default_rng(sum(map(ord, lake + date)))
    w, s, e, nn = wb["bbox"]
    out = []
    for i in range(n):
        lon = wb["center_lon"] + rng.uniform(-0.3, 0.3) * (e - w)
        lat = wb["center_lat"] + rng.uniform(-0.3, 0.3) * (nn - s)
        sig = ["algal_bloom_proxy", "turbidity_sediment_proxy", "combined"][int(rng.integers(0, 3))]
        out.append({"hotspot_id": f"{lake}_{date}_h{i + 1:02d}", "lat": round(float(lat), 6), "lon": round(float(lon), 6),
                    "pixel_count": int(rng.integers(3, 40)), "peak_ndci": round(float(rng.uniform(0.2, 0.6)), 5),
                    "peak_ndti": round(float(rng.uniform(-0.1, 0.25)), 5), "dominant_signal": sig,
                    "severity_score": round(float(max(0.35, 0.9 - 0.2 * i + rng.normal(0, 0.04))), 4)})
    return out


def hotspots_for(lake: str, date: str) -> tuple[list[dict], str]:
    for name in ("spatial_hotspots.json", "latest_hotspots.json"):
        p = DATA_DIR / name
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                lk = data.get(lake, data)
                if isinstance(lk, dict):
                    hs = lk.get(date) or (lk[sorted(lk)[-1]] if lk and all(isinstance(v, list) for v in lk.values()) else [])
                elif isinstance(lk, list):
                    hs = lk
                else:
                    hs = []
                return list(hs)[:3], "real_json"
            except Exception:
                pass
    return _mock_hotspots(lake, date, _CAL[lake]["n_hot"]), "mock"


def load_reference_metrics() -> dict:
    return json.loads(REF_METRICS.read_text(encoding="utf-8"))
