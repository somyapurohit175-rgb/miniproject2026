"""DataLoader for processed satellite CSVs, GeoJSON boundaries, hotspots, and metrics.

Reads actual persisted repository files relative to repository root (`ROOT_DIR`)
and maintains an in-memory incident summary cache keyed by
`(water_body_id, observation_date, risk_level)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
SCIENTIFIC_DISCLAIMER = (
    "All values are satellite-derived screening estimates, not laboratory-confirmed measurements."
)
RIVER_PIPELINE_LIMITATION = (
    "River-stretch geometry note: narrow channels experience mixed shoreline/bank pixels at 10-20 m Sentinel-2 resolution, "
    "and downstream flow advection means consecutive multi-day passes do not sample the exact same water parcel."
)


@dataclass(frozen=True)
class WaterBodyMeta:
    lake_id: str
    lake_name: str
    city: str
    center_lat: float
    center_lon: float
    bbox: list[float]
    geometry_type: str
    site_type: str = "lake"
    role: str = ""
    pipeline_limitation: str | None = None


WATER_BODY_REGISTRY: dict[str, WaterBodyMeta] = {
    "bellandur": WaterBodyMeta(
        lake_id="bellandur",
        lake_name="Bellandur Lake",
        city="Bengaluru",
        center_lat=12.9342,
        center_lon=77.6628,
        bbox=[77.645, 12.920, 77.685, 12.946],
        geometry_type="MultiPolygon",
        site_type="lake",
        role="High pollution / foam & turbidity spikes",
    ),
    "hussain_sagar": WaterBodyMeta(
        lake_id="hussain_sagar",
        lake_name="Hussain Sagar",
        city="Hyderabad",
        center_lat=17.4248,
        center_lon=78.4733,
        bbox=[78.455, 17.408, 78.492, 17.442],
        geometry_type="Polygon",
        site_type="lake",
        role="Urban eutrophication / seasonal Chl-a",
    ),
    "yamuna_okhla": WaterBodyMeta(
        lake_id="yamuna_okhla",
        lake_name="Yamuna River (Okhla Stretch)",
        city="Delhi / Noida",
        center_lat=28.5585,
        center_lon=77.3076,
        bbox=[77.292, 28.545, 77.322, 28.575],
        geometry_type="Polygon",
        site_type="river",
        role="Industrial / sewage discharge anomalies",
        pipeline_limitation=RIVER_PIPELINE_LIMITATION,
    ),
    "sukhna": WaterBodyMeta(
        lake_id="sukhna",
        lake_name="Sukhna Lake",
        city="Chandigarh",
        center_lat=30.7421,
        center_lon=76.8188,
        bbox=[76.803, 30.733, 76.835, 30.752],
        geometry_type="Polygon",
        site_type="lake",
        role="Cleaner baseline / control reference",
    ),
}

OFFICIAL_LAKE_IDS: tuple[str, ...] = tuple(WATER_BODY_REGISTRY.keys())


class UnknownWaterBodyError(KeyError):
    """Raised when a requested water_body_id / lake_id is not in the official 4-lake registry."""


class ObservationDateNotFoundError(KeyError):
    """Raised when a valid formatted date is absent for a lake."""


def _clean_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        if pd.isna(val):
            return None
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _clean_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        if pd.isna(val):
            return None
        return int(val)
    except (TypeError, ValueError):
        return None


def _clean_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes")
    try:
        if pd.isna(val):
            return False
    except TypeError:
        pass
    return bool(val)


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
    except TypeError:
        pass
    s = str(val).strip()
    return s if s else None


class DataLoader:
    """Loads and serves verified project datasets and boundaries."""

    _GLORIA_USECOLS = frozenset(
        {
            "GLORIA_ID",
            "Site_name",
            "Country",
            "Date_Time_UTC",
            "Chla",
            "Chla_effective",
            "TSS",
            "Turbidity",
            "NDCI",
            "NDTI",
            "NDWI_B8A",
            "NDWI_B8",
        }
    )

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else ROOT_DIR
        self.processed_dir = self.root_dir / "data" / "processed"
        self.models_dir = self.root_dir / "models"

        self.anomalies_df: pd.DataFrame | None = None
        self.predictions_df: pd.DataFrame | None = None
        self.hotspots: dict[str, dict[str, list[dict[str, Any]]]] | None = None
        self.boundaries: dict[str, dict[str, Any]] = {}
        self.metrics_comparison: dict[str, Any] | None = None
        self.baseline_metrics: dict[str, Any] | None = None
        self.cnn_lstm_metrics: dict[str, Any] | None = None
        self.onnx_benchmark: dict[str, Any] | None = None
        self.patches: dict[str, dict[str, Any]] = {}
        self.gloria_df: pd.DataFrame | None = None

        self.load_errors: dict[str, str] = {}
        self.summary_cache: dict[tuple[Any, ...], Any] = {}
        self.onnx_int8_cache: dict[str, dict[str, dict[str, Any]]] = {}

        self._lock = threading.RLock()
        self._int8_locks: dict[str, threading.Lock] = {
            lid: threading.Lock() for lid in OFFICIAL_LAKE_IDS
        }
        self._anomaly_obs_cache: dict[str, list[dict[str, Any]]] = {}
        self._final_pred_cache: dict[str, list[dict[str, Any]]] = {}
        self._patch_layer_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._observations_cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        self._gloria_summary_cache: dict[str, Any] | None = None
        self._water_bodies_response_cache: Any | None = None
        self._artifact_inventory_cache: list[dict[str, Any]] | None = None
        self._status_cache: dict[str, Any] | None = None
        self._water_bodies_loaded: int = 0

    def load_all(self) -> None:
        """Load all required CSV, JSON, NPZ, and GeoJSON artifacts into memory."""
        with self._lock:
            self.load_errors.clear()
            self.onnx_int8_cache.clear()
            self.summary_cache.clear()
            self._anomaly_obs_cache.clear()
            self._final_pred_cache.clear()
            self._patch_layer_cache.clear()
            self._observations_cache.clear()
            self._gloria_summary_cache = None
            self._water_bodies_response_cache = None
            self._artifact_inventory_cache = None
            self._status_cache = None
            self._water_bodies_loaded = 0

            self._load_anomalies_csv()
            self._load_predictions_csv()
            self._load_hotspots_json()
            self._load_boundaries()
            self._load_metrics_json()
            self._load_optional_evaluation_jsons()
            self._load_patches()
            self._load_gloria_csv()
            self._precompute_record_caches()

    def _load_anomalies_csv(self) -> None:
        path = self.processed_dir / "sentinel_anomalies.csv"
        try:
            if not path.is_file():
                raise FileNotFoundError(f"Missing dataset: {path}")
            df = pd.read_csv(path)
            required = {
                "lake_id",
                "date",
                "NDWI_med",
                "NDCI_med",
                "NDTI_med",
                "pred_chla_proxy",
                "pred_tss_proxy",
                "baseline_anomaly_score",
                "is_anomaly",
                "open_water_pct",
                "veg_cover_pct",
            }
            missing = required - set(df.columns)
            if missing:
                raise ValueError(f"sentinel_anomalies.csv missing columns: {sorted(missing)}")
            df["date"] = df["date"].astype(str)
            self.anomalies_df = df.sort_values(["lake_id", "date"]).reset_index(drop=True)
        except Exception as exc:
            self.anomalies_df = None
            self.load_errors["sentinel_anomalies"] = str(exc)

    def _load_predictions_csv(self) -> None:
        path = self.processed_dir / "sentinel_final_predictions.csv"
        try:
            if not path.is_file():
                raise FileNotFoundError(f"Missing dataset: {path}")
            df = pd.read_csv(path)
            required = {
                "water_body_id",
                "date",
                "cloud_cover",
                "water_pixel_count",
                "ndwi_mean",
                "ndci_mean",
                "ndti_mean",
                "pred_chla",
                "pred_tss",
                "anomaly_score",
                "is_anomaly",
            }
            missing = required - set(df.columns)
            if missing:
                raise ValueError(f"sentinel_final_predictions.csv missing columns: {sorted(missing)}")
            df["date"] = df["date"].astype(str)
            self.predictions_df = df.sort_values(["water_body_id", "date"]).reset_index(drop=True)
        except Exception as exc:
            self.predictions_df = None
            self.load_errors["sentinel_final_predictions"] = str(exc)

    def _load_hotspots_json(self) -> None:
        path = self.processed_dir / "spatial_hotspots.json"
        try:
            if not path.is_file():
                raise FileNotFoundError(f"Missing hotspots JSON: {path}")
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("spatial_hotspots.json must be a JSON object keyed by lake_id.")
            self.hotspots = data
        except Exception as exc:
            self.hotspots = None
            self.load_errors["spatial_hotspots"] = str(exc)

    def _load_boundaries(self) -> None:
        self.boundaries = {}
        bdir = self.processed_dir / "lake_boundaries"
        for lake_id in OFFICIAL_LAKE_IDS:
            path = bdir / f"{lake_id}.geojson"
            try:
                if not path.is_file():
                    raise FileNotFoundError(f"Missing boundary GeoJSON: {path}")
                gj = json.loads(path.read_text(encoding="utf-8"))
                geom = gj["features"][0]["geometry"]
                if not isinstance(geom, dict) or "type" not in geom or "coordinates" not in geom:
                    raise ValueError(f"Invalid GeoJSON geometry in {path.name}")
                self.boundaries[lake_id] = geom
            except Exception as exc:
                self.load_errors[f"boundary_{lake_id}"] = str(exc)

    def _load_metrics_json(self) -> None:
        path = self.models_dir / "metrics_comparison.json"
        try:
            if not path.is_file():
                raise FileNotFoundError(f"Missing metrics JSON: {path}")
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("metrics_comparison.json must be a JSON object.")
            self.metrics_comparison = data
        except Exception as exc:
            self.metrics_comparison = None
            self.load_errors["metrics_comparison"] = str(exc)

    def _load_optional_evaluation_jsons(self) -> None:
        for attr, filename in (
            ("baseline_metrics", "baseline_metrics.json"),
            ("cnn_lstm_metrics", "cnn_lstm_metrics.json"),
            ("onnx_benchmark", "onnx_benchmark_results.json"),
        ):
            path = self.models_dir / filename
            if not path.is_file():
                setattr(self, attr, None)
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                setattr(self, attr, data if isinstance(data, dict) else None)
            except Exception:
                setattr(self, attr, None)

    def _load_patches(self) -> None:
        self.patches = {}
        pdir = self.processed_dir / "sentinel_patches"
        for lake_id in OFFICIAL_LAKE_IDS:
            path = pdir / f"{lake_id}.npz"
            if not path.is_file():
                continue
            try:
                with np.load(path, allow_pickle=False) as archive:
                    self.patches[lake_id] = {
                        "patches": archive["patches"].astype(np.float32),
                        "dates": [str(d)[:10] for d in archive["dates"]],
                        "channel_names": [str(c) for c in archive["channel_names"]],
                        "bounds": [float(b) for b in archive["bounds"]],
                    }
            except Exception as exc:
                self.load_errors[f"patch_{lake_id}"] = str(exc)

    def _load_gloria_csv(self) -> None:
        path = self.processed_dir / "gloria_cleaned.csv"
        if not path.is_file():
            self.gloria_df = None
            return
        try:
            df = pd.read_csv(
                path,
                usecols=lambda c: c in self._GLORIA_USECOLS,
                low_memory=False,
            )
            for col in ("Chla", "TSS", "Turbidity", "NDCI", "NDTI", "NDWI_B8A", "NDWI_B8"):
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if "Chla_effective" not in df.columns and "Chla" in df.columns:
                df["Chla_effective"] = df["Chla"]
            if "NDWI" not in df.columns:
                if "NDWI_B8A" in df.columns:
                    df["NDWI"] = df["NDWI_B8A"]
                elif "NDWI_B8" in df.columns:
                    df["NDWI"] = df["NDWI_B8"]
            self.gloria_df = df
        except Exception as exc:
            self.gloria_df = None
            self.load_errors["gloria_cleaned"] = str(exc)

    @staticmethod
    def _parse_anomaly_rows(sub: pd.DataFrame) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for row in sub.to_dict("records"):
            records.append(
                {
                    "date": str(row["date"]),
                    "scene_id": _clean_str(row.get("scene_id")),
                    "NDWI_med": _clean_float(row.get("NDWI_med")),
                    "NDCI_med": _clean_float(row.get("NDCI_med")),
                    "NDTI_med": _clean_float(row.get("NDTI_med")),
                    "NDCI_p90": _clean_float(row.get("NDCI_p90")),
                    "NDTI_p90": _clean_float(row.get("NDTI_p90")),
                    "pred_chla_proxy": _clean_float(row.get("pred_chla_proxy")),
                    "pred_tss_proxy": _clean_float(row.get("pred_tss_proxy")),
                    "baseline_anomaly_score": _clean_float(row.get("baseline_anomaly_score")),
                    "is_anomaly": _clean_bool(row.get("is_anomaly")),
                    "open_water_pct": _clean_float(row.get("open_water_pct")),
                    "veg_cover_pct": _clean_float(row.get("veg_cover_pct")),
                    "anomaly_drivers": _clean_str(row.get("anomaly_drivers")),
                    "sufficient_history": _clean_bool(row.get("sufficient_history")),
                    "tile_cloud_pct": _clean_float(row.get("tile_cloud_pct")),
                    "local_cloud_pct": _clean_float(row.get("local_cloud_pct")),
                    "selected_water_px": _clean_int(row.get("selected_water_px")),
                }
            )
        return records

    @staticmethod
    def _parse_prediction_rows(sub: pd.DataFrame) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for row in sub.to_dict("records"):
            records.append(
                {
                    "water_body_id": str(row["water_body_id"]),
                    "date": str(row["date"]),
                    "cloud_cover": _clean_float(row.get("cloud_cover")),
                    "water_pixel_count": _clean_int(row.get("water_pixel_count")),
                    "ndwi_mean": _clean_float(row.get("ndwi_mean")),
                    "ndci_mean": _clean_float(row.get("ndci_mean")),
                    "ndti_mean": _clean_float(row.get("ndti_mean")),
                    "pred_chla": _clean_float(row.get("pred_chla")),
                    "pred_tss": _clean_float(row.get("pred_tss")),
                    "anomaly_score": _clean_float(row.get("anomaly_score")),
                    "is_anomaly": _clean_bool(row.get("is_anomaly")),
                }
            )
        return records

    def _precompute_record_caches(self) -> None:
        if self.anomalies_df is not None:
            for lid, grp in self.anomalies_df.groupby("lake_id", sort=False):
                self._anomaly_obs_cache[str(lid)] = self._parse_anomaly_rows(grp.sort_values("date"))
        if self.predictions_df is not None:
            for lid, grp in self.predictions_df.groupby("water_body_id", sort=False):
                self._final_pred_cache[str(lid)] = self._parse_prediction_rows(grp.sort_values("date"))

        loaded_cnt = 0
        for lid in OFFICIAL_LAKE_IDS:
            if (
                lid in self.boundaries
                and bool(self._anomaly_obs_cache.get(lid))
                and bool(self._final_pred_cache.get(lid))
            ):
                loaded_cnt += 1
        self._water_bodies_loaded = loaded_cnt
        self._status_cache = {
            "ready": self.is_ready(),
            "datasets": {
                "sentinel_anomalies": {
                    "loaded": self.anomalies_df is not None,
                    "rows": int(len(self.anomalies_df)) if self.anomalies_df is not None else 0,
                    "error": self.load_errors.get("sentinel_anomalies"),
                },
                "sentinel_final_predictions": {
                    "loaded": self.predictions_df is not None,
                    "rows": int(len(self.predictions_df)) if self.predictions_df is not None else 0,
                    "error": self.load_errors.get("sentinel_final_predictions"),
                },
                "spatial_hotspots": {
                    "loaded": self.hotspots is not None,
                    "lakes": len(self.hotspots) if self.hotspots is not None else 0,
                    "error": self.load_errors.get("spatial_hotspots"),
                },
                "lake_boundaries": {
                    "loaded": len(self.boundaries) == len(OFFICIAL_LAKE_IDS),
                    "count": len(self.boundaries),
                    "errors": {
                        k: v for k, v in self.load_errors.items() if k.startswith("boundary_")
                    },
                },
                "metrics_comparison": {
                    "loaded": self.metrics_comparison is not None,
                    "error": self.load_errors.get("metrics_comparison"),
                },
            },
        }

    def get_water_bodies_loaded_count(self) -> int:
        if self._status_cache is not None:
            return self._water_bodies_loaded
        cnt = 0
        for meta in self.get_all_water_bodies():
            has_boundary = meta.lake_id in self.boundaries
            has_anom = (
                self.anomalies_df is not None
                and not self.anomalies_df[self.anomalies_df["lake_id"] == meta.lake_id].empty
            )
            has_pred = (
                self.predictions_df is not None
                and not self.predictions_df[self.predictions_df["water_body_id"] == meta.lake_id].empty
            )
            if has_boundary and has_anom and has_pred:
                cnt += 1
        return cnt

    def is_ready(self) -> bool:
        return (
            self.anomalies_df is not None
            and self.predictions_df is not None
            and self.hotspots is not None
            and len(self.boundaries) == len(OFFICIAL_LAKE_IDS)
            and self.metrics_comparison is not None
        )

    def get_status(self) -> dict[str, Any]:
        if self._status_cache is not None:
            return self._status_cache
        return {
            "ready": self.is_ready(),
            "datasets": {
                "sentinel_anomalies": {
                    "loaded": self.anomalies_df is not None,
                    "rows": int(len(self.anomalies_df)) if self.anomalies_df is not None else 0,
                    "error": self.load_errors.get("sentinel_anomalies"),
                },
                "sentinel_final_predictions": {
                    "loaded": self.predictions_df is not None,
                    "rows": int(len(self.predictions_df)) if self.predictions_df is not None else 0,
                    "error": self.load_errors.get("sentinel_final_predictions"),
                },
                "spatial_hotspots": {
                    "loaded": self.hotspots is not None,
                    "lakes": len(self.hotspots) if self.hotspots is not None else 0,
                    "error": self.load_errors.get("spatial_hotspots"),
                },
                "lake_boundaries": {
                    "loaded": len(self.boundaries) == len(OFFICIAL_LAKE_IDS),
                    "count": len(self.boundaries),
                    "errors": {
                        k: v for k, v in self.load_errors.items() if k.startswith("boundary_")
                    },
                },
                "metrics_comparison": {
                    "loaded": self.metrics_comparison is not None,
                    "error": self.load_errors.get("metrics_comparison"),
                },
            },
        }

    @staticmethod
    def validate_water_body_id(water_body_id: str) -> WaterBodyMeta:
        if water_body_id not in WATER_BODY_REGISTRY:
            raise UnknownWaterBodyError(
                f"Unknown lake_id '{water_body_id}'. Valid lake_ids: {list(OFFICIAL_LAKE_IDS)}."
            )
        return WATER_BODY_REGISTRY[water_body_id]

    def get_all_water_bodies(self) -> list[WaterBodyMeta]:
        return [WATER_BODY_REGISTRY[lid] for lid in OFFICIAL_LAKE_IDS]

    def get_boundary(self, water_body_id: str) -> dict[str, Any]:
        self.validate_water_body_id(water_body_id)
        if water_body_id not in self.boundaries:
            raise FileNotFoundError(
                f"Boundary GeoJSON unavailable for '{water_body_id}': "
                f"{self.load_errors.get(f'boundary_{water_body_id}', 'not loaded')}"
            )
        return self.boundaries[water_body_id]

    def get_anomaly_observations(self, water_body_id: str) -> list[dict[str, Any]]:
        """Return chronological observations from `sentinel_anomalies.csv`."""
        self.validate_water_body_id(water_body_id)
        if self.anomalies_df is None:
            raise FileNotFoundError(
                f"sentinel_anomalies.csv unavailable: {self.load_errors.get('sentinel_anomalies')}"
            )
        cached = self._anomaly_obs_cache.get(water_body_id)
        if cached is not None:
            return [dict(r) for r in cached]
        sub = self.anomalies_df[self.anomalies_df["lake_id"] == water_body_id].sort_values("date")
        records = self._parse_anomaly_rows(sub)
        with self._lock:
            self._anomaly_obs_cache[water_body_id] = records
        return [dict(r) for r in records]

    def get_final_predictions(self, water_body_id: str) -> list[dict[str, Any]]:
        """Return chronological observations from `sentinel_final_predictions.csv`."""
        self.validate_water_body_id(water_body_id)
        if self.predictions_df is None:
            raise FileNotFoundError(
                "sentinel_final_predictions.csv unavailable: "
                f"{self.load_errors.get('sentinel_final_predictions')}"
            )
        cached = self._final_pred_cache.get(water_body_id)
        if cached is not None:
            return [dict(r) for r in cached]
        sub = self.predictions_df[
            self.predictions_df["water_body_id"] == water_body_id
        ].sort_values("date")
        records = self._parse_prediction_rows(sub)
        with self._lock:
            self._final_pred_cache[water_body_id] = records
        return [dict(r) for r in records]

    def get_latest_observation(
        self,
        water_body_id: str,
        *,
        date: str | None = None,
    ) -> dict[str, Any]:
        """Return the latest (or requested date) combined observation record for a lake."""
        records = self.get_anomaly_observations(water_body_id)
        if not records:
            raise ObservationDateNotFoundError(f"No observations available for '{water_body_id}'.")

        if date is None:
            anom_obs = records[-1]
        else:
            matches = [r for r in records if r["date"] == date]
            if not matches:
                raise ObservationDateNotFoundError(
                    f"Observation date '{date}' not found for '{water_body_id}'."
                )
            anom_obs = matches[-1]

        pred_obs: dict[str, Any] = {}
        if self.predictions_df is not None:
            preds = self.get_final_predictions(water_body_id)
            pred_matches = [p for p in preds if p["date"] == anom_obs["date"]]
            if pred_matches:
                pred_obs = pred_matches[-1]

        return {
            **anom_obs,
            "cnn_lstm_pred_chla": pred_obs.get("pred_chla"),
            "cnn_lstm_pred_tss": pred_obs.get("pred_tss"),
            "cnn_lstm_anomaly_score": pred_obs.get("anomaly_score"),
            "cnn_lstm_is_anomaly": pred_obs.get("is_anomaly"),
            "cloud_cover": pred_obs.get("cloud_cover", anom_obs.get("tile_cloud_pct")),
            "water_pixel_count": pred_obs.get(
                "water_pixel_count", anom_obs.get("selected_water_px")
            ),
        }

    def get_hotspots(
        self,
        water_body_id: str,
        *,
        date: str | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Return `(observation_date, hotspots_list)` from `spatial_hotspots.json`."""
        self.validate_water_body_id(water_body_id)
        if self.hotspots is None:
            raise FileNotFoundError(
                f"spatial_hotspots.json unavailable: {self.load_errors.get('spatial_hotspots')}"
            )
        lake_hotspots = self.hotspots.get(water_body_id)
        if not isinstance(lake_hotspots, dict) or not lake_hotspots:
            raise ObservationDateNotFoundError(f"No hotspot entries for '{water_body_id}'.")

        if date is None:
            selected_date = sorted(lake_hotspots.keys())[-1]
        else:
            if date not in lake_hotspots:
                raise ObservationDateNotFoundError(
                    f"Hotspot data for date '{date}' not found for '{water_body_id}'."
                )
            selected_date = date

        clusters = lake_hotspots.get(selected_date)
        if not isinstance(clusters, list):
            raise ValueError(f"Malformed hotspot list for '{water_body_id}' on '{selected_date}'.")
        return selected_date, [dict(item) for item in clusters]

    def get_metrics(self) -> dict[str, Any]:
        if self.metrics_comparison is None:
            raise FileNotFoundError(
                f"metrics_comparison.json unavailable: {self.load_errors.get('metrics_comparison')}"
            )
        return dict(self.metrics_comparison)

    def get_cached_summary(
        self,
        water_body_id: str,
        observation_date: str,
        risk_level: str,
        extra_key: tuple[Any, ...] = (),
    ) -> Any | None:
        with self._lock:
            return self.summary_cache.get((water_body_id, observation_date, risk_level, *extra_key))

    def set_cached_summary(
        self,
        water_body_id: str,
        observation_date: str,
        risk_level: str,
        summary: Any,
        extra_key: tuple[Any, ...] = (),
    ) -> None:
        with self._lock:
            if len(self.summary_cache) >= 256:
                self.summary_cache.pop(next(iter(self.summary_cache)))
            self.summary_cache[(water_body_id, observation_date, risk_level, *extra_key)] = summary

    def get_patch_archive(self, water_body_id: str) -> dict[str, Any] | None:
        self.validate_water_body_id(water_body_id)
        return self.patches.get(water_body_id)

    def get_patch_layer(
        self,
        water_body_id: str,
        observation_date: str | None,
        layer: str,
    ) -> dict[str, Any]:
        """Extract a 64x64 spectral grid for `NDWI`, `NDCI`, or `NDTI` from loaded NPZ patches."""
        self.validate_water_body_id(water_body_id)
        archive = self.patches.get(water_body_id)
        if archive is None:
            raise FileNotFoundError(
                f"Patch archive unavailable for '{water_body_id}'."
            )
        dates: list[str] = archive["dates"]
        if not dates:
            raise ObservationDateNotFoundError(f"No patch dates available for '{water_body_id}'.")
        if observation_date is None:
            target_date = dates[-1]
        elif observation_date not in dates:
            raise ObservationDateNotFoundError(
                f"Patch date '{observation_date}' not found for '{water_body_id}'."
            )
        else:
            target_date = observation_date

        layer_key = layer.strip().upper()
        if layer_key not in ("NDWI", "NDCI", "NDTI"):
            raise ValueError(f"Unsupported spectral layer '{layer}'. Expected NDWI, NDCI, or NDTI.")

        cache_key = (water_body_id, target_date, layer_key)
        cached = self._patch_layer_cache.get(cache_key)
        if cached is not None:
            return cached

        t_idx = dates.index(target_date)
        frame = archive["patches"][t_idx]
        channels: list[str] = archive["channel_names"]
        bounds: list[float] = archive["bounds"]
        ch_map = {name: i for i, name in enumerate(channels)}
        if "water_mask" not in ch_map:
            raise ValueError("Patch archive missing 'water_mask' channel.")
        water_mask = frame[ch_map["water_mask"]] > 0.5

        if layer_key == "NDWI":
            nir_key = "B8A" if "B8A" in ch_map else ("B08" if "B08" in ch_map else None)
            if "B03" not in ch_map or nir_key is None:
                raise ValueError("Patch archive missing B03 or NIR channel for NDWI.")
            b03 = frame[ch_map["B03"]].astype(np.float32)
            nir = frame[ch_map[nir_key]].astype(np.float32)
            denom = b03 + nir
            with np.errstate(divide="ignore", invalid="ignore"):
                grid = np.where(np.abs(denom) > 1e-6, (b03 - nir) / denom, np.nan)
            vmin, vmax = -0.2, 0.6
        elif layer_key == "NDCI":
            if "NDCI" in ch_map:
                grid = frame[ch_map["NDCI"]].astype(np.float32)
            elif "B05" in ch_map and "B04" in ch_map:
                b05 = frame[ch_map["B05"]].astype(np.float32)
                b04 = frame[ch_map["B04"]].astype(np.float32)
                denom = b05 + b04
                with np.errstate(divide="ignore", invalid="ignore"):
                    grid = np.where(np.abs(denom) > 1e-6, (b05 - b04) / denom, np.nan)
            else:
                raise ValueError("Patch archive missing NDCI channels.")
            vmin, vmax = -0.2, 0.5
        else:
            if "NDTI" in ch_map:
                grid = frame[ch_map["NDTI"]].astype(np.float32)
            elif "B04" in ch_map and "B03" in ch_map:
                b04 = frame[ch_map["B04"]].astype(np.float32)
                b03 = frame[ch_map["B03"]].astype(np.float32)
                denom = b04 + b03
                with np.errstate(divide="ignore", invalid="ignore"):
                    grid = np.where(np.abs(denom) > 1e-6, (b04 - b03) / denom, np.nan)
            else:
                raise ValueError("Patch archive missing NDTI channels.")
            vmin, vmax = -0.3, 0.4

        grid_list = np.where(np.isfinite(grid), grid.astype(object), None).tolist()
        mask_list = water_mask.tolist()
        payload = {
            "lake_id": water_body_id,
            "date": target_date,
            "layer": layer_key,
            "bounds": bounds,
            "vmin": vmin,
            "vmax": vmax,
            "grid": grid_list,
            "water_mask": mask_list,
        }
        with self._lock:
            self._patch_layer_cache[cache_key] = payload
        return payload

    def get_gloria_summary(self) -> dict[str, Any]:
        """Return GLORIA summary statistics and clean sample records."""
        if self._gloria_summary_cache is not None:
            return self._gloria_summary_cache

        total_scenes = int(len(self.anomalies_df)) if self.anomalies_df is not None else 0
        total_sites = (
            int(self.anomalies_df["lake_id"].nunique())
            if self.anomalies_df is not None and "lake_id" in self.anomalies_df.columns
            else len(OFFICIAL_LAKE_IDS)
        )
        if self.gloria_df is None or self.gloria_df.empty:
            return {
                "available": False,
                "source": None,
                "total_rows": 0,
                "valid_chla_count": 0,
                "valid_tss_count": 0,
                "total_sentinel_scenes": total_scenes,
                "total_sites": total_sites,
                "scatter_rows": [],
                "sample_rows": [],
            }

        df = self.gloria_df
        valid_chla = int(df["Chla_effective"].notna().sum()) if "Chla_effective" in df.columns else 0
        valid_tss = int(df["TSS"].notna().sum()) if "TSS" in df.columns else 0

        scatter_rows: list[dict[str, Any]] = []
        if {"Chla_effective", "TSS"}.issubset(df.columns):
            sub = df.dropna(subset=["Chla_effective", "TSS"])
            sub = sub[(sub["Chla_effective"] > 0) & (sub["TSS"] > 0)]
            if len(sub) > 1500:
                sub = sub.sample(n=1500, random_state=42)
            cols = [c for c in ("Chla_effective", "TSS", "Site_name", "Country") if c in sub.columns]
            for r in sub[cols].to_dict("records"):
                scatter_rows.append(
                    {
                        "Chla_effective": _clean_float(r.get("Chla_effective")),
                        "TSS": _clean_float(r.get("TSS")),
                        "Site_name": _clean_str(r.get("Site_name")) or "Unknown site",
                        "Country": _clean_str(r.get("Country")) or "",
                    }
                )

        preview_cols = [
            c
            for c in (
                "GLORIA_ID",
                "Site_name",
                "Country",
                "Date_Time_UTC",
                "Chla_effective",
                "TSS",
                "Turbidity",
                "NDWI",
                "NDCI",
                "NDTI",
            )
            if c in df.columns
        ]
        sample_rows: list[dict[str, Any]] = []
        for r in df[preview_cols].head(200).to_dict("records"):
            rec: dict[str, Any] = {}
            for col in preview_cols:
                val = r.get(col)
                if col in ("GLORIA_ID", "Site_name", "Country", "Date_Time_UTC"):
                    rec[col] = _clean_str(val)
                else:
                    rec[col] = _clean_float(val)
            sample_rows.append(rec)

        summary = {
            "available": True,
            "source": "data/processed/gloria_cleaned.csv",
            "total_rows": int(len(df)),
            "valid_chla_count": valid_chla,
            "valid_tss_count": valid_tss,
            "total_sentinel_scenes": total_scenes,
            "total_sites": total_sites,
            "scatter_rows": scatter_rows,
            "sample_rows": sample_rows,
        }
        with self._lock:
            self._gloria_summary_cache = summary
        return summary

    def get_artifact_inventory(self) -> list[dict[str, Any]]:
        """Inspect persisted processed data, boundaries, patches, and model artifacts on disk."""
        if self._artifact_inventory_cache is not None:
            return self._artifact_inventory_cache
        checks: list[tuple[str, str]] = [
            ("sentinel_anomalies", "data/processed/sentinel_anomalies.csv"),
            ("sentinel_final_predictions", "data/processed/sentinel_final_predictions.csv"),
            ("sentinel_timeseries", "data/processed/sentinel_timeseries.csv"),
            ("spatial_hotspots", "data/processed/spatial_hotspots.json"),
            ("gloria_cleaned", "data/processed/gloria_cleaned.csv"),
            ("anomaly_benchmark", "data/processed/anomaly_benchmark.csv"),
            ("gloria_raw_meta", "data/raw/gloria/GLORIA_meta_and_lab.csv"),
            ("gloria_raw_qc", "data/raw/gloria/GLORIA_qc_flags.csv"),
            ("gloria_raw_rrs", "data/raw/gloria/GLORIA_Rrs.csv"),
            ("metrics_comparison", "models/metrics_comparison.json"),
            ("baseline_metrics", "models/baseline_metrics.json"),
            ("cnn_lstm_metrics", "models/cnn_lstm_metrics.json"),
            ("onnx_benchmark", "models/onnx_benchmark_results.json"),
            ("cnn_lstm_fp32_onnx", "models/cnn_lstm_fp32.onnx"),
            ("cnn_lstm_int8_onnx", "models/cnn_lstm_int8.onnx"),
            ("baseline_chla_pkl", "models/baseline_chla.pkl"),
            ("baseline_tss_pkl", "models/baseline_tss.pkl"),
        ]
        for lid in OFFICIAL_LAKE_IDS:
            checks.append((f"boundary_{lid}", f"data/processed/lake_boundaries/{lid}.geojson"))
            checks.append((f"patch_{lid}", f"data/processed/sentinel_patches/{lid}.npz"))

        items: list[dict[str, Any]] = []
        for name, rel in checks:
            p = self.root_dir / rel
            exists = p.is_file()
            items.append(
                {
                    "name": name,
                    "rel_path": rel,
                    "exists": exists,
                    "size_kb": round(p.stat().st_size / 1024.0, 1) if exists else 0.0,
                }
            )
        with self._lock:
            self._artifact_inventory_cache = items
        return items
