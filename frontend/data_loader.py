"""Local data-loading, artifact discovery, and preprocessing layer (no FastAPI dependency)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

DEFAULT_ROOT_DIR = Path(__file__).resolve().parent.parent

# Canonical fallback registry matching SPEC.md Section 2
_SPEC_FALLBACK_LAKES: dict[str, dict[str, Any]] = {
    "bellandur": {
        "lake_id": "bellandur",
        "lake_name": "Bellandur Lake",
        "city": "Bengaluru",
        "center_lat": 12.9342,
        "center_lon": 77.6628,
        "bbox": [77.645, 12.920, 77.685, 12.946],
        "role": "High pollution / foam & turbidity spikes",
    },
    "hussain_sagar": {
        "lake_id": "hussain_sagar",
        "lake_name": "Hussain Sagar",
        "city": "Hyderabad",
        "center_lat": 17.4248,
        "center_lon": 78.4733,
        "bbox": [78.455, 17.408, 78.492, 17.442],
        "role": "Urban eutrophication / seasonal Chl-a",
    },
    "yamuna_okhla": {
        "lake_id": "yamuna_okhla",
        "lake_name": "Yamuna River (Okhla Stretch)",
        "city": "Delhi / Noida",
        "center_lat": 28.5585,
        "center_lon": 77.3076,
        "bbox": [77.292, 28.545, 77.322, 28.575],
        "role": "Industrial / sewage discharge anomalies",
    },
    "sukhna": {
        "lake_id": "sukhna",
        "lake_name": "Sukhna Lake",
        "city": "Chandigarh",
        "center_lat": 30.7421,
        "center_lon": 76.8188,
        "bbox": [76.803, 30.733, 76.835, 30.752],
        "role": "Cleaner baseline / control reference",
    },
}


@dataclass(frozen=True)
class ArtifactStatus:
    name: str
    rel_path: str
    exists: bool
    detail: str


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        if pd.isna(val):
            return None
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> int | None:
    f = _safe_float(val)
    if f is None:
        return None
    return int(round(f))


def _safe_bool(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "y"):
            return True
        if low in ("false", "0", "no", "n", ""):
            return False
        return None
    try:
        if pd.isna(val):
            return None
        f = float(val)
        if not math.isfinite(f):
            return None
        return bool(int(f))
    except (TypeError, ValueError):
        return None


def _safe_str(val: Any) -> str | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        if pd.isna(val):
            return None
    except TypeError:
        pass
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "null", "na", "n/a"):
        return None
    return s


def _col_lookup(columns: Any) -> dict[str, str]:
    """Map normalized lowercase column names to actual DataFrame column names."""
    lookup: dict[str, str] = {}
    for col in columns:
        norm = re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")
        lookup.setdefault(str(col).strip().lower(), str(col))
        if norm:
            lookup.setdefault(norm, str(col))
    return lookup


def _resolve_col(df: pd.DataFrame, aliases: tuple[str, ...]) -> str | None:
    """Return the first matching actual column name for a sequence of alias names."""
    if df is None or df.empty:
        return None
    lookup = _col_lookup(df.columns)
    for alias in aliases:
        key = alias.strip().lower()
        if key in lookup:
            return lookup[key]
        norm = re.sub(r"[^a-z0-9]+", "_", key).strip("_")
        if norm in lookup:
            return lookup[norm]
    return None


def _row_alias(row: Any, aliases: tuple[str, ...]) -> Any:
    """Fetch a value from a dict/Series row using case-insensitive aliases."""
    if not isinstance(row, (dict, pd.Series)) or len(row) == 0:
        return None
    keys = row.index if isinstance(row, pd.Series) else row.keys()
    lookup = _col_lookup(keys)
    for alias in aliases:
        key = alias.strip().lower()
        if key in lookup:
            return row[lookup[key]]
        norm = re.sub(r"[^a-z0-9]+", "_", key).strip("_")
        if norm in lookup:
            return row[lookup[norm]]
    return None


def _first_existing_path(root: Path, candidates: list[str]) -> Path | None:
    for rel in candidates:
        p = root / rel
        if p.is_file():
            return p
    return None


def _load_csv_with_error(
    path: Path,
    *,
    usecols: list[str] | None = None,
) -> tuple[pd.DataFrame | None, str | None]:
    if not path.is_file():
        return None, None
    try:
        if usecols is not None:
            header = pd.read_csv(path, nrows=0).columns.tolist()
            hdr_lookup = _col_lookup(header)
            matched: list[str] = []
            for target in usecols:
                actual = hdr_lookup.get(target.lower()) or hdr_lookup.get(
                    re.sub(r"[^a-z0-9]+", "_", target.lower()).strip("_")
                )
                if actual and actual not in matched:
                    matched.append(actual)
            if not matched:
                return pd.DataFrame(), None
            df = pd.read_csv(path, usecols=matched, low_memory=False)
        else:
            df = pd.read_csv(path, low_memory=False)
        return df, None
    except Exception as exc:
        return None, f"Failed to read CSV `{path.name}`: {exc}"


def _load_json_with_error(path: Path) -> tuple[Any | None, str | None]:
    if not path.is_file():
        return None, None
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception as exc:
        return None, f"Failed to parse JSON `{path.name}`: {exc}"


def _valid_lat_lon(lat: Any, lon: Any) -> tuple[float, float] | None:
    lat_f = _safe_float(lat)
    lon_f = _safe_float(lon)
    if lat_f is None or lon_f is None:
        return None
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        return None
    return lat_f, lon_f


def _validate_coord_pair(pair: Any) -> bool:
    if not isinstance(pair, (list, tuple)) or len(pair) < 2:
        return False
    lon_f = _safe_float(pair[0])
    lat_f = _safe_float(pair[1])
    if lon_f is None or lat_f is None:
        return False
    return -180.0 <= lon_f <= 180.0 and -90.0 <= lat_f <= 90.0


def _validate_geojson_geometry(geom: Any) -> bool:
    if not isinstance(geom, dict):
        return False
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if gtype == "Polygon":
        return (
            isinstance(coords, list)
            and len(coords) > 0
            and all(
                isinstance(ring, list) and len(ring) >= 3 and all(_validate_coord_pair(pt) for pt in ring)
                for ring in coords
            )
        )
    if gtype == "MultiPolygon":
        return (
            isinstance(coords, list)
            and len(coords) > 0
            and all(
                isinstance(poly, list)
                and len(poly) > 0
                and all(
                    isinstance(ring, list) and len(ring) >= 3 and all(_validate_coord_pair(pt) for pt in ring)
                    for ring in poly
                )
                for poly in coords
            )
        )
    if gtype == "GeometryCollection":
        geoms = geom.get("geometries") or []
        return bool(geoms) and any(_validate_geojson_geometry(g) for g in geoms)
    return False


@st.cache_data(ttl=600, show_spinner=False)
def load_lake_registry(root_dir_str: str) -> dict[str, dict[str, Any]]:
    """Parse target water bodies from SPEC.md with verified fallback coordinates."""
    root = Path(root_dir_str)
    spec_path = root / "SPEC.md"
    registry = {k: dict(v) for k, v in _SPEC_FALLBACK_LAKES.items()}

    if spec_path.is_file():
        try:
            text = spec_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return registry
        row_re = re.compile(
            r"^\|\s*`(?P<id>[a-z_]+)`\s*\|\s*(?P<name>[^|]+?)\s*\|\s*(?P<city>[^|]+?)\s*\|\s*"
            r"(?P<lat>-?\d+\.\d+)\s*\|\s*(?P<lon>-?\d+\.\d+)\s*\|\s*`\[(?P<bbox>[^\]]+)\]`",
            re.MULTILINE,
        )
        for m in row_re.finditer(text):
            lid = m.group("id").strip()
            try:
                bbox_vals = [float(x.strip()) for x in m.group("bbox").split(",")]
                lat_val = float(m.group("lat"))
                lon_val = float(m.group("lon"))
            except ValueError:
                continue
            if (
                len(bbox_vals) == 4
                and _valid_lat_lon(lat_val, lon_val) is not None
                and bbox_vals[0] < bbox_vals[2]
                and bbox_vals[1] < bbox_vals[3]
            ):
                base = registry.get(lid, {})
                registry[lid] = {
                    **base,
                    "lake_id": lid,
                    "lake_name": m.group("name").strip(),
                    "city": m.group("city").strip(),
                    "center_lat": lat_val,
                    "center_lon": lon_val,
                    "bbox": bbox_vals,
                }
    return registry


@st.cache_data(ttl=300, show_spinner=False)
def scan_artifact_inventory(root_dir_str: str) -> dict[str, dict[str, Any]]:
    """Inspect all expected processed, raw, boundary, patch, and model files on disk."""
    root = Path(root_dir_str)
    checks: list[tuple[str, list[str]]] = [
        ("sentinel_anomalies", ["data/processed/sentinel_anomalies.csv", "data/sentinel_anomalies.csv"]),
        ("sentinel_final_predictions", ["data/processed/sentinel_final_predictions.csv", "data/sentinel_final_predictions.csv"]),
        ("sentinel_timeseries", ["data/processed/sentinel_timeseries.csv", "data/sentinel_timeseries.csv"]),
        ("spatial_hotspots", ["data/processed/spatial_hotspots.json", "data/spatial_hotspots.json", "data/hotspots/spatial_hotspots.json"]),
        ("gloria_cleaned", ["data/processed/gloria_cleaned.csv", "data/gloria_cleaned.csv"]),
        ("anomaly_benchmark", ["data/processed/anomaly_benchmark.csv", "data/anomaly_benchmark.csv"]),
        ("gloria_raw_meta", ["data/raw/gloria/GLORIA_meta_and_lab.csv"]),
        ("gloria_raw_qc", ["data/raw/gloria/GLORIA_qc_flags.csv"]),
        ("gloria_raw_rrs", ["data/raw/gloria/GLORIA_Rrs.csv"]),
        ("metrics_comparison", ["models/metrics_comparison.json"]),
        ("baseline_metrics", ["models/baseline_metrics.json"]),
        ("cnn_lstm_metrics", ["models/cnn_lstm_metrics.json"]),
        ("onnx_benchmark", ["models/onnx_benchmark_results.json"]),
        ("cnn_lstm_fp32_onnx", ["models/cnn_lstm_fp32.onnx"]),
        ("cnn_lstm_int8_onnx", ["models/cnn_lstm_int8.onnx"]),
        ("baseline_chla_pkl", ["models/baseline_chla.pkl"]),
        ("baseline_tss_pkl", ["models/baseline_tss.pkl"]),
    ]
    inventory: dict[str, dict[str, Any]] = {}
    for key, candidates in checks:
        found = _first_existing_path(root, candidates)
        exists = found is not None
        size_kb = round(found.stat().st_size / 1024.0, 1) if found else 0.0
        rel_display = found.relative_to(root).as_posix() if found else candidates[0]
        inventory[key] = {
            "name": key,
            "rel_path": rel_display,
            "exists": exists,
            "size_kb": size_kb,
        }

    for lid in _SPEC_FALLBACK_LAKES:
        b_candidates = [
            f"data/processed/lake_boundaries/{lid}.geojson",
            f"data/processed/boundaries/{lid}.geojson",
            f"data/lake_boundaries/{lid}.geojson",
            f"data/boundaries/{lid}.geojson",
            f"data/geojson/{lid}.geojson",
        ]
        b_found = _first_existing_path(root, b_candidates)
        inventory[f"boundary_{lid}"] = {
            "name": f"boundary_{lid}",
            "rel_path": b_found.relative_to(root).as_posix() if b_found else b_candidates[0],
            "exists": b_found is not None,
            "size_kb": round(b_found.stat().st_size / 1024.0, 1) if b_found else 0.0,
        }

        p_candidates = [
            f"data/processed/sentinel_patches/{lid}.npz",
            f"data/sentinel_patches/{lid}.npz",
        ]
        p_found = _first_existing_path(root, p_candidates)
        inventory[f"patch_{lid}"] = {
            "name": f"patch_{lid}",
            "rel_path": p_found.relative_to(root).as_posix() if p_found else p_candidates[0],
            "exists": p_found is not None,
            "size_kb": round(p_found.stat().st_size / 1024.0, 1) if p_found else 0.0,
        }
    return inventory


@st.cache_data(ttl=300, show_spinner=False)
def load_boundary_geometry(root_dir_str: str, lake_id: str) -> dict[str, Any] | None:
    """Load validated GeoJSON FeatureCollection or geometry for a lake from local folders."""
    root = Path(root_dir_str)
    candidates = [
        f"data/processed/lake_boundaries/{lake_id}.geojson",
        f"data/processed/lake_boundaries/{lake_id}.json",
        f"data/processed/boundaries/{lake_id}.geojson",
        f"data/lake_boundaries/{lake_id}.geojson",
        f"data/boundaries/{lake_id}.geojson",
        f"data/geojson/{lake_id}.geojson",
    ]
    path = _first_existing_path(root, candidates)
    if path is None:
        return None

    raw, err = _load_json_with_error(path)
    if err or not isinstance(raw, dict):
        return None

    if raw.get("type") == "FeatureCollection":
        valid_features = []
        for feat in raw.get("features") or []:
            if isinstance(feat, dict) and _validate_geojson_geometry(feat.get("geometry")):
                valid_features.append(feat)
        if not valid_features:
            return None
        return {"type": "FeatureCollection", "features": valid_features}

    if raw.get("type") == "Feature":
        geom = raw.get("geometry")
        return geom if _validate_geojson_geometry(geom) else None

    if _validate_geojson_geometry(raw):
        return raw
    return None


def _normalize_hotspot_item(item: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    if item.get("type") == "Feature" and isinstance(item.get("geometry"), dict):
        coords = item["geometry"].get("coordinates") or []
        props = dict(item.get("properties") or {})
        if len(coords) >= 2:
            props.setdefault("lon", coords[0])
            props.setdefault("lat", coords[1])
        item = props

    lat_val = _row_alias(item, ("lat", "latitude", "y"))
    lon_val = _row_alias(item, ("lon", "lng", "longitude", "x"))
    coords_ok = _valid_lat_lon(lat_val, lon_val)
    if coords_ok is None:
        return None

    sev = _safe_float(_row_alias(item, ("severity_score", "severity", "score")))
    px = _safe_int(_row_alias(item, ("pixel_count", "pixels", "px_count", "cluster_size")))
    return {
        **item,
        "lat": coords_ok[0],
        "lon": coords_ok[1],
        "severity_score": max(0.0, min(1.0, sev)) if sev is not None else 0.0,
        "pixel_count": px if px is not None and px >= 0 else 0,
        "peak_ndci": _safe_float(_row_alias(item, ("peak_ndci", "max_ndci", "ndci_peak"))),
        "peak_ndti": _safe_float(_row_alias(item, ("peak_ndti", "max_ndti", "ndti_peak"))),
        "dominant_signal": _safe_str(_row_alias(item, ("dominant_signal", "signal", "driver"))) or "unknown",
        "hotspot_id": _safe_str(_row_alias(item, ("hotspot_id", "id", "cluster_id"))) or "hotspot",
    }


@st.cache_data(ttl=300, show_spinner=False)
def load_lake_hotspots(root_dir_str: str, lake_id: str) -> dict[str, list[dict[str, Any]]] | None:
    """Load `{date: [hotspot, ...]}` mapping from `spatial_hotspots.json` with schema & coord validation."""
    root = Path(root_dir_str)
    path = _first_existing_path(
        root,
        [
            "data/processed/spatial_hotspots.json",
            "data/spatial_hotspots.json",
            "data/hotspots/spatial_hotspots.json",
        ],
    )
    if path is None:
        return None
    raw, err = _load_json_with_error(path)
    if err or raw is None:
        return None

    out: dict[str, list[dict[str, Any]]] = {}
    if isinstance(raw, dict):
        lake_data = raw.get(lake_id)
        if lake_data is None:
            for k, v in raw.items():
                if str(k).strip().lower() == lake_id.lower():
                    lake_data = v
                    break
        if lake_data is None and raw.get("type") == "FeatureCollection":
            raw = raw.get("features") or []
        elif isinstance(lake_data, dict):
            for dt, items in lake_data.items():
                dt_str = str(dt)[:10]
                if isinstance(items, dict) and "hotspots" in items:
                    items = items.get("hotspots")
                norm_items = [
                    n for n in (_normalize_hotspot_item(h) for h in (items or [])) if n is not None
                ]
                out[dt_str] = norm_items
            return out
        elif isinstance(lake_data, list):
            for h in lake_data:
                norm = _normalize_hotspot_item(h)
                if norm is None:
                    continue
                dt_str = _safe_str(_row_alias(h, ("date", "observation_date"))) or "latest"
                out.setdefault(dt_str[:10], []).append(norm)
            return out
        else:
            return {}

    if isinstance(raw, list):
        for h in raw:
            if not isinstance(h, dict):
                continue
            props = h.get("properties") if h.get("type") == "Feature" else h
            lid = _safe_str(_row_alias(props or {}, ("lake_id", "water_body_id", "site_id")))
            if lid and lid.lower() != lake_id.lower():
                continue
            norm = _normalize_hotspot_item(h)
            if norm is None:
                continue
            dt_str = _safe_str(_row_alias(props or {}, ("date", "observation_date"))) or "latest"
            out.setdefault(dt_str[:10], []).append(norm)
        return out

    return {}


def _filter_lake_date_df(df: pd.DataFrame | None, lake_id: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    lake_col = _resolve_col(df, ("lake_id", "water_body_id", "waterbody_id", "site_id", "id"))
    date_col = _resolve_col(df, ("date", "observation_date", "obs_date", "datetime", "timestamp", "scene_date"))
    if lake_col is None or date_col is None:
        return pd.DataFrame()

    mask = df[lake_col].astype(str).str.strip().str.lower() == lake_id.lower()
    sub = df[mask].copy()
    if sub.empty:
        return pd.DataFrame()

    try:
        parsed = pd.to_datetime(sub[date_col], format="mixed", errors="coerce")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(sub[date_col], errors="coerce")
    sub = sub[parsed.notna()].copy()
    if sub.empty:
        return pd.DataFrame()
    sub["_norm_date"] = parsed[parsed.notna()].dt.strftime("%Y-%m-%d")
    sub = sub.sort_values("_norm_date").drop_duplicates(subset=["_norm_date"], keep="last")
    return sub


@st.cache_data(ttl=300, show_spinner=False)
def load_lake_timeseries(root_dir_str: str, lake_id: str) -> dict[str, Any]:
    """Load and normalize local Sentinel-2 anomaly, prediction, and summary CSVs for a lake."""
    root = Path(root_dir_str)
    errors: list[str] = []

    anom_path = _first_existing_path(root, ["data/processed/sentinel_anomalies.csv", "data/sentinel_anomalies.csv"])
    pred_path = _first_existing_path(root, ["data/processed/sentinel_final_predictions.csv", "data/sentinel_final_predictions.csv"])
    ts_path = _first_existing_path(root, ["data/processed/sentinel_timeseries.csv", "data/sentinel_timeseries.csv"])

    anom_df, err_a = _load_csv_with_error(anom_path) if anom_path else (None, None)
    pred_df, err_p = _load_csv_with_error(pred_path) if pred_path else (None, None)
    ts_df, err_t = _load_csv_with_error(ts_path) if ts_path else (None, None)
    for err in (err_a, err_p, err_t):
        if err:
            errors.append(err)

    anom_sub = _filter_lake_date_df(anom_df, lake_id)
    pred_sub = _filter_lake_date_df(pred_df, lake_id)
    ts_sub = _filter_lake_date_df(ts_df, lake_id)

    if anom_sub.empty and pred_sub.empty and ts_sub.empty:
        return {
            "has_data": False,
            "records": [],
            "errors": errors,
            "sources": {
                "sentinel_anomalies": anom_df is not None,
                "sentinel_final_predictions": pred_df is not None,
                "sentinel_timeseries": ts_df is not None,
            },
        }

    anom_by_date = {str(r["_norm_date"]): r for _, r in anom_sub.iterrows()} if not anom_sub.empty else {}
    pred_by_date = {str(r["_norm_date"]): r for _, r in pred_sub.iterrows()} if not pred_sub.empty else {}
    ts_by_date = {str(r["_norm_date"]): r for _, r in ts_sub.iterrows()} if not ts_sub.empty else {}

    def _pick_float(sources: list[Any], aliases: tuple[str, ...]) -> float | None:
        for src in sources:
            val = _safe_float(_row_alias(src, aliases))
            if val is not None:
                return val
        return None

    def _pick_int(sources: list[Any], aliases: tuple[str, ...]) -> int | None:
        for src in sources:
            val = _safe_int(_row_alias(src, aliases))
            if val is not None:
                return val
        return None

    def _pick_bool(sources: list[Any], aliases: tuple[str, ...]) -> bool | None:
        for src in sources:
            val = _safe_bool(_row_alias(src, aliases))
            if val is not None:
                return val
        return None

    def _pick_str(sources: list[Any], aliases: tuple[str, ...]) -> str | None:
        for src in sources:
            val = _safe_str(_row_alias(src, aliases))
            if val is not None:
                return val
        return None

    all_dates = sorted(set(anom_by_date) | set(pred_by_date) | set(ts_by_date))
    records: list[dict[str, Any]] = []
    for dt in all_dates:
        a = anom_by_date.get(dt, {})
        p = pred_by_date.get(dt, {})
        t = ts_by_date.get(dt, {})

        records.append(
            {
                "date": dt,
                "scene_id": _pick_str([a, t, p], ("scene_id", "granule_id", "item_id")),
                "cloud_cover": _pick_float([p, a, t], ("cloud_cover", "tile_cloud_pct", "cloud_pct", "cloud_cover_pct", "local_cloud_pct")),
                "local_cloud_pct": _pick_float([a, t, p], ("local_cloud_pct", "cloud_pct")),
                "water_pixel_count": _pick_int([p, a, t], ("water_pixel_count", "selected_water_px", "valid_water_pixels", "water_px")),
                "open_water_pct": _pick_float([a, t, p], ("open_water_pct", "water_pct")),
                "veg_cover_pct": _pick_float([a, t, p], ("veg_cover_pct", "vegetation_pct")),
                "NDWI_med": _pick_float([a, p, t], ("NDWI_med", "ndwi_mean", "ndwi_median", "ndwi")),
                "NDCI_med": _pick_float([a, p, t], ("NDCI_med", "ndci_mean", "ndci_median", "ndci")),
                "NDTI_med": _pick_float([a, p, t], ("NDTI_med", "ndti_mean", "ndti_median", "ndti")),
                "NDCI_p90": _pick_float([a, t, p], ("NDCI_p90", "ndci_90")),
                "NDTI_p90": _pick_float([a, t, p], ("NDTI_p90", "ndti_90")),
                "baseline_chla": _pick_float([a, t], ("pred_chla_proxy", "baseline_chla", "chla_proxy", "chla")),
                "baseline_tss": _pick_float([a, t], ("pred_tss_proxy", "baseline_tss", "tss_proxy", "tss")),
                "baseline_anomaly_score": _pick_float([a, t], ("baseline_anomaly_score", "mad_z_score", "z_score")),
                "baseline_is_anomaly": _pick_bool([a], ("is_anomaly", "anomaly_flag")),
                "cnn_chla": _pick_float([p], ("pred_chla", "cnn_chla", "chla_pred", "chla")),
                "cnn_tss": _pick_float([p], ("pred_tss", "cnn_tss", "tss_pred", "tss")),
                "cnn_anomaly_score": _pick_float([p], ("anomaly_score", "cnn_anomaly_score", "residual_score")),
                "cnn_is_anomaly": _pick_bool([p], ("is_anomaly", "anomaly_flag")),
                "anomaly_drivers": _pick_str([a, p], ("anomaly_drivers", "drivers")),
                "sufficient_history": _pick_bool([a, p], ("sufficient_history",)),
            }
        )

    return {
        "has_data": len(records) > 0,
        "records": records,
        "errors": errors,
        "sources": {
            "sentinel_anomalies": not anom_sub.empty,
            "sentinel_final_predictions": not pred_sub.empty,
            "sentinel_timeseries": not ts_sub.empty,
        },
    }


@st.cache_data(ttl=300, show_spinner=False)
def load_spatial_patch_layer(
    root_dir_str: str,
    lake_id: str,
    observation_date: str,
    layer_name: str,
) -> dict[str, Any] | None:
    """Load real 64x64 spectral grid from `sentinel_patches/{lake_id}.npz`."""
    root = Path(root_dir_str)
    npz_path = _first_existing_path(
        root,
        [
            f"data/processed/sentinel_patches/{lake_id}.npz",
            f"data/sentinel_patches/{lake_id}.npz",
        ],
    )
    if npz_path is None:
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            patches = archive["patches"]
            dates = [str(d)[:10] for d in archive["dates"]]
            channels = [str(c) for c in archive["channel_names"]]
            bounds = [float(b) for b in archive["bounds"]]
    except Exception:
        return None

    if len(bounds) != 4 or not all(math.isfinite(b) for b in bounds):
        return None
    if observation_date not in dates:
        return None

    t_idx = dates.index(observation_date)
    frame = patches[t_idx]
    ch_map = {name: i for i, name in enumerate(channels)}
    if "water_mask" not in ch_map:
        return None
    water_mask = frame[ch_map["water_mask"]] > 0.5

    if layer_name == "NDWI":
        nir_key = "B8A" if "B8A" in ch_map else ("B08" if "B08" in ch_map else None)
        if "B03" not in ch_map or nir_key is None:
            return None
        b03 = frame[ch_map["B03"]].astype(np.float32)
        nir = frame[ch_map[nir_key]].astype(np.float32)
        denom = b03 + nir
        with np.errstate(divide="ignore", invalid="ignore"):
            grid = np.where(np.abs(denom) > 1e-6, (b03 - nir) / denom, np.nan)
        vmin, vmax = -0.2, 0.6
    elif layer_name == "NDCI":
        if "NDCI" in ch_map:
            grid = frame[ch_map["NDCI"]].astype(np.float32)
        elif "B05" in ch_map and "B04" in ch_map:
            b05 = frame[ch_map["B05"]].astype(np.float32)
            b04 = frame[ch_map["B04"]].astype(np.float32)
            denom = b05 + b04
            with np.errstate(divide="ignore", invalid="ignore"):
                grid = np.where(np.abs(denom) > 1e-6, (b05 - b04) / denom, np.nan)
        else:
            return None
        vmin, vmax = -0.2, 0.5
    elif layer_name == "NDTI":
        if "NDTI" in ch_map:
            grid = frame[ch_map["NDTI"]].astype(np.float32)
        elif "B04" in ch_map and "B03" in ch_map:
            b04 = frame[ch_map["B04"]].astype(np.float32)
            b03 = frame[ch_map["B03"]].astype(np.float32)
            denom = b04 + b03
            with np.errstate(divide="ignore", invalid="ignore"):
                grid = np.where(np.abs(denom) > 1e-6, (b04 - b03) / denom, np.nan)
        else:
            return None
        vmin, vmax = -0.3, 0.4
    else:
        return None

    return {
        "grid": grid,
        "water_mask": water_mask,
        "bounds": bounds,
        "vmin": vmin,
        "vmax": vmax,
        "date": observation_date,
    }


@st.cache_data(ttl=300, show_spinner=False)
def load_model_evaluation_artifacts(root_dir_str: str) -> dict[str, Any]:
    """Load available evaluation JSONs from `models/` safely without inventing missing values."""
    root = Path(root_dir_str)
    models_dir = root / "models"
    errors: list[str] = []

    def _get_json(name: str) -> dict[str, Any] | None:
        raw, err = _load_json_with_error(models_dir / name)
        if err:
            errors.append(err)
            return None
        return raw if isinstance(raw, dict) else None

    bench_path = _first_existing_path(root, ["data/processed/anomaly_benchmark.csv", "data/anomaly_benchmark.csv"])
    bench_df, err_b = _load_csv_with_error(bench_path) if bench_path else (None, None)
    if err_b:
        errors.append(err_b)

    return {
        "metrics_comparison": _get_json("metrics_comparison.json"),
        "baseline_metrics": _get_json("baseline_metrics.json"),
        "cnn_lstm_metrics": _get_json("cnn_lstm_metrics.json"),
        "onnx_benchmark": _get_json("onnx_benchmark_results.json"),
        "residual_stats": _get_json("cnn_lstm_residual_stats.json"),
        "anomaly_benchmark_df": bench_df,
        "errors": errors,
    }


def _normalize_gloria_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize GLORIA column names and sanitize numeric/inf values."""
    rename_map: dict[str, str] = {}
    canonical_aliases: dict[str, tuple[str, ...]] = {
        "GLORIA_ID": ("GLORIA_ID", "gloria_id", "id"),
        "Site_name": ("Site_name", "site_name", "site", "water_body", "lake_name"),
        "Country": ("Country", "country"),
        "Latitude": ("Latitude", "latitude", "lat"),
        "Longitude": ("Longitude", "longitude", "lon", "lng"),
        "Date_Time_UTC": ("Date_Time_UTC", "date_time_utc", "datetime", "date", "observation_date"),
        "Water_body_type": ("Water_body_type", "water_body_type", "water_type"),
        "Chla": ("Chla", "chla", "chl_a", "chlorophyll_a"),
        "Chla_plus_phaeo": ("Chla_plus_phaeo", "chla_plus_phaeo"),
        "Chla_effective": ("Chla_effective", "chla_effective"),
        "TSS": ("TSS", "tss", "spm"),
        "Turbidity": ("Turbidity", "turbidity"),
        "Secchi_depth": ("Secchi_depth", "secchi_depth", "secchi"),
        "NDWI": ("NDWI", "ndwi"),
        "NDCI": ("NDCI", "ndci"),
        "NDTI": ("NDTI", "ndti"),
    }
    for canonical, aliases in canonical_aliases.items():
        actual = _resolve_col(df, aliases)
        if actual and actual != canonical and canonical not in df.columns:
            rename_map[actual] = canonical
    out = df.rename(columns=rename_map).copy()

    numeric_cols = (
        "Chla",
        "Chla_plus_phaeo",
        "Chla_effective",
        "TSS",
        "Turbidity",
        "Secchi_depth",
        "Latitude",
        "Longitude",
        "NDWI",
        "NDCI",
        "NDTI",
    )
    for col in numeric_cols:
        if col in out.columns:
            series = pd.to_numeric(out[col], errors="coerce")
            series = series.replace([np.inf, -np.inf], np.nan)
            out[col] = series

    if "Chla_effective" not in out.columns:
        if "Chla" in out.columns and "Chla_plus_phaeo" in out.columns:
            out["Chla_effective"] = out["Chla"].fillna(out["Chla_plus_phaeo"])
        elif "Chla" in out.columns:
            out["Chla_effective"] = out["Chla"]
        elif "Chla_plus_phaeo" in out.columns:
            out["Chla_effective"] = out["Chla_plus_phaeo"]

    return out


def _safe_normalized_diff(band_a: pd.Series, band_b: pd.Series) -> pd.Series:
    """Compute bounded (A - B)/(A + B) only where both reflectances are finite and non-negative."""
    a = pd.to_numeric(band_a, errors="coerce")
    b = pd.to_numeric(band_b, errors="coerce")
    denom = a + b
    valid = np.isfinite(a) & np.isfinite(b) & (a >= 0.0) & (b >= 0.0) & (denom > 1e-6)
    result = pd.Series(np.nan, index=a.index, dtype="float64")
    result.loc[valid] = (a.loc[valid] - b.loc[valid]) / denom.loc[valid]
    return result


@st.cache_data(ttl=600, show_spinner=False)
def load_gloria_dataset(root_dir_str: str) -> dict[str, Any]:
    """Load cleaned GLORIA dataset or assemble QC-filtered GLORIA matchups from `data/raw/gloria/`."""
    root = Path(root_dir_str)
    errors: list[str] = []

    cleaned_path = _first_existing_path(root, ["data/processed/gloria_cleaned.csv", "data/gloria_cleaned.csv"])
    if cleaned_path is not None:
        df, err = _load_csv_with_error(cleaned_path)
        if err:
            errors.append(err)
        elif df is not None and not df.empty:
            norm_df = _normalize_gloria_dataframe(df)
            return {
                "available": True,
                "source": cleaned_path.relative_to(root).as_posix(),
                "total_rows": len(norm_df),
                "df": norm_df,
                "errors": errors,
            }

    raw_dir = root / "data" / "raw" / "gloria"
    meta_path = raw_dir / "GLORIA_meta_and_lab.csv"
    qc_path = raw_dir / "GLORIA_qc_flags.csv"
    rrs_path = raw_dir / "GLORIA_Rrs.csv"
    if not (meta_path.is_file() and qc_path.is_file()):
        return {"available": False, "source": None, "total_rows": 0, "df": None, "errors": errors}

    meta_cols = [
        "GLORIA_ID",
        "Site_name",
        "Country",
        "Latitude",
        "Longitude",
        "Date_Time_UTC",
        "Water_body_type",
        "Chla",
        "Chla_plus_phaeo",
        "TSS",
        "Turbidity",
        "Secchi_depth",
    ]
    meta_df, err_m = _load_csv_with_error(meta_path, usecols=meta_cols)
    qc_df, err_q = _load_csv_with_error(qc_path, usecols=["GLORIA_ID", "Flagged", "Suspect"])
    for err in (err_m, err_q):
        if err:
            errors.append(err)
    if meta_df is None or qc_df is None or meta_df.empty or qc_df.empty:
        return {"available": False, "source": None, "total_rows": 0, "df": None, "errors": errors}

    merged = meta_df.merge(qc_df, on="GLORIA_ID", how="inner")
    merged = merged[merged["GLORIA_ID"].notna()].copy()
    merged = merged[pd.to_numeric(merged["Flagged"], errors="coerce") == 0].copy()

    if rrs_path.is_file():
        band_cols = ["GLORIA_ID", "Rrs_490", "Rrs_560", "Rrs_665", "Rrs_705", "Rrs_842"]
        rrs_df, err_r = _load_csv_with_error(rrs_path, usecols=band_cols)
        if err_r:
            errors.append(err_r)
        elif rrs_df is not None and not rrs_df.empty:
            merged = merged.merge(rrs_df, on="GLORIA_ID", how="left")
            for wl, bname in [(490, "B02"), (560, "B03"), (665, "B04"), (705, "B05"), (842, "B08")]:
                col = f"Rrs_{wl}"
                if col in merged.columns:
                    merged[bname] = np.pi * pd.to_numeric(merged[col], errors="coerce")
            if {"B03", "B04", "B05", "B08"}.issubset(merged.columns):
                merged["NDWI"] = _safe_normalized_diff(merged["B03"], merged["B08"])
                merged["NDCI"] = _safe_normalized_diff(merged["B05"], merged["B04"])
                merged["NDTI"] = _safe_normalized_diff(merged["B04"], merged["B03"])

    norm_df = _normalize_gloria_dataframe(merged)
    return {
        "available": not norm_df.empty,
        "source": "data/raw/gloria/ (QC-filtered in-memory: Flagged == 0)",
        "total_rows": len(norm_df),
        "df": norm_df,
        "errors": errors,
    }
