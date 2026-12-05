"""On-demand Sentinel-2 L2A fetch, polygon-clipped processing, and model inference service."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date as dt_date, datetime, timedelta
import math
import time
from typing import Any, Callable

from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from scipy import ndimage

from backend.services.inference import ModelInferenceService

STAC_API_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
REQUIRED_ASSETS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "SCL")
SPECTRAL_BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A")
PATCH_CHANNELS = ["B02", "B03", "B04", "B05", "B06", "B8A", "NDCI", "NDTI", "water_mask"]
CLOUD_SHADOW_SCL = (3, 8, 9, 10)
INVALID_SCL = (0, 1, 2, 3, 8, 9, 10, 11)
ANOMALY_INDICATORS = (
    "NDCI_med",
    "NDTI_med",
    "NDCI_p90",
    "NDTI_p90",
    "pred_chla_proxy",
    "pred_tss_proxy",
)


def _safe_norm_diff(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    denom = b1 + b2
    valid = (
        np.isfinite(b1)
        & np.isfinite(b2)
        & (b1 > 0)
        & (b2 > 0)
        & np.isfinite(denom)
        & (denom > 1e-6)
    )
    out = np.full(b1.shape, np.nan, dtype=np.float32)
    out[valid] = (b1[valid] - b2[valid]) / denom[valid]
    return out


def _boundary_polygons_mpl(boundary: dict[str, Any] | None) -> list[tuple[MplPath, list[MplPath]]]:
    if not isinstance(boundary, dict):
        return []
    geoms: list[dict[str, Any]] = []
    if boundary.get("type") == "FeatureCollection":
        for feat in boundary.get("features") or []:
            if isinstance(feat, dict) and isinstance(feat.get("geometry"), dict):
                geoms.append(feat["geometry"])
    elif boundary.get("type") == "Feature" and isinstance(boundary.get("geometry"), dict):
        geoms.append(boundary["geometry"])
    else:
        geoms.append(boundary)

    polys: list[tuple[MplPath, list[MplPath]]] = []
    for geom in geoms:
        gtype = geom.get("type")
        coords = geom.get("coordinates") or []
        if gtype == "Polygon" and coords:
            polys.append((MplPath(coords[0]), [MplPath(h) for h in coords[1:]]))
        elif gtype == "MultiPolygon":
            for poly in coords:
                if poly:
                    polys.append((MplPath(poly[0]), [MplPath(h) for h in poly[1:]]))
    return polys


def _point_in_polygons(lon: float, lat: float, polys: list[tuple[MplPath, list[MplPath]]]) -> bool:
    if not polys:
        return True
    for ext, holes in polys:
        if ext.contains_point((lon, lat)) and not any(h.contains_point((lon, lat)) for h in holes):
            return True
    return False


def _extract_primary_geojson_geom(boundary: dict[str, Any] | None, bbox: list[float]) -> dict[str, Any]:
    if isinstance(boundary, dict):
        if boundary.get("type") == "FeatureCollection" and boundary.get("features"):
            geom = boundary["features"][0].get("geometry")
            if isinstance(geom, dict):
                return geom
        elif boundary.get("type") == "Feature" and isinstance(boundary.get("geometry"), dict):
            return boundary["geometry"]
        elif boundary.get("type") in ("Polygon", "MultiPolygon"):
            return boundary
    w, s, e, n = [float(x) for x in bbox]
    return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


def _compute_trailing_mad_anomaly(
    new_obs: dict[str, Any],
    existing_records: list[dict[str, Any]],
) -> tuple[float | None, bool, str]:
    """Compute trailing 5-point positive robust MAD Z-score matching `ml/03b_anomaly_hotspots.ipynb`."""
    hist_df = pd.DataFrame(
        [
            {
                "NDCI_med": r.get("NDCI_med"),
                "NDTI_med": r.get("NDTI_med"),
                "NDCI_p90": r.get("NDCI_p90"),
                "NDTI_p90": r.get("NDTI_p90"),
                "pred_chla_proxy": r.get("pred_chla_proxy", r.get("baseline_chla")),
                "pred_tss_proxy": r.get("pred_tss_proxy", r.get("baseline_tss")),
            }
            for r in existing_records
        ]
    )
    if hist_df.empty:
        return None, False, "insufficient_history"

    z_pos: dict[str, float] = {}
    hist_counts: list[int] = []
    tail_df = hist_df.tail(5)

    for col in ANOMALY_INDICATORS:
        ref_vals = pd.to_numeric(hist_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        mad_ref = float(np.median(np.abs(ref_vals - np.median(ref_vals)))) if len(ref_vals) > 0 else 0.0
        if col == "pred_chla_proxy":
            base_floor = 10.0
        elif col == "pred_tss_proxy":
            base_floor = 15.0
        else:
            base_floor = 0.02
        eps = max(base_floor, 0.25 * mad_ref)

        x_t = new_obs.get(col)
        trail_vals = pd.to_numeric(tail_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        hist_counts.append(len(trail_vals))
        if x_t is None or not math.isfinite(float(x_t)) or len(trail_vals) < 3:
            continue
        med_t = float(np.median(trail_vals))
        mad_t = float(np.median(np.abs(trail_vals - med_t)))
        denom = max(mad_t, eps)
        z_raw = 0.6745 * (float(x_t) - med_t) / denom
        z_pos[col] = max(0.0, float(z_raw))

    if not hist_counts or min(hist_counts) < 3 or not z_pos:
        return None, False, "insufficient_history"

    max_z = float(max(z_pos.values()))
    drivers = ", ".join(
        f"{k}({v:.2f})"
        for k, v in sorted(z_pos.items(), key=lambda kv: kv[1], reverse=True)
        if v > 2.0
    )
    if not drivers:
        top_k, top_v = max(z_pos.items(), key=lambda kv: kv[1])
        drivers = f"{top_k}({top_v:.2f})" if top_v > 0.0 else "none"
    return max_z, max_z > 2.0, drivers


def _extract_spatial_hotspots_from_patch(
    *,
    lake_id: str,
    obs_date: str,
    patch_frame: np.ndarray,
    hist_patches: np.ndarray | None,
    bounds: list[float],
    boundary: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Extract connected >= 3 water-pixel hotspot clusters inside verified polygon."""
    ndci = patch_frame[6].astype(np.float32)
    ndti = patch_frame[7].astype(np.float32)
    wmask = patch_frame[8] > 0.5
    if int(wmask.sum()) < 3:
        return []

    if hist_patches is not None and len(hist_patches) >= 3:
        ref_slice = hist_patches[-min(10, len(hist_patches)) :]
        ref_mask = ref_slice[:, 8] > 0.5
        ref_ndci = np.where(ref_mask, ref_slice[:, 6], np.nan)
        ref_ndti = np.where(ref_mask, ref_slice[:, 7], np.nan)
        global_ndci = float(np.nanmedian(ref_ndci))
        global_ndti = float(np.nanmedian(ref_ndti))
        base_ndci = np.full((64, 64), global_ndci, dtype=np.float32)
        base_ndti = np.full((64, 64), global_ndti, dtype=np.float32)
        has_hist = ref_mask.any(axis=0)
        if has_hist.any():
            base_ndci[has_hist] = np.nanmedian(ref_ndci[:, has_hist], axis=0)
            base_ndti[has_hist] = np.nanmedian(ref_ndti[:, has_hist], axis=0)
    else:
        base_ndci = np.full_like(ndci, float(np.nanmedian(ndci[wmask])))
        base_ndti = np.full_like(ndti, float(np.nanmedian(ndti[wmask])))

    d_ndci = np.where(wmask, ndci - base_ndci, 0.0)
    d_ndti = np.where(wmask, ndti - base_ndti, 0.0)
    exc = wmask & ((d_ndci > 0.08) | (d_ndti > 0.06))
    labeled, n_comp = ndimage.label(exc)
    if n_comp == 0:
        return []

    polys = _boundary_polygons_mpl(boundary)
    min_lon, min_lat, max_lon, max_lat = [float(b) for b in bounds]
    clusters: list[dict[str, Any]] = []

    for cid in range(1, n_comp + 1):
        rs, cs = np.where(labeled == cid)
        if len(rs) < 3:
            continue
        r_mean = float(np.mean(rs))
        c_mean = float(np.mean(cs))
        lon = min_lon + (c_mean + 0.5) * ((max_lon - min_lon) / 64.0)
        lat = max_lat - (r_mean + 0.5) * ((max_lat - min_lat) / 64.0)
        if polys and not _point_in_polygons(lon, lat, polys):
            continue

        peak_ndci = float(np.nanmax(ndci[rs, cs]))
        peak_ndti = float(np.nanmax(ndti[rs, cs]))
        max_dn = float(np.nanmax(d_ndci[rs, cs]))
        max_dt = float(np.nanmax(d_ndti[rs, cs]))
        if max_dn > 0.08 and max_dt > 0.06:
            dom_sig = "combined"
        elif max_dn >= max_dt:
            dom_sig = "algal_bloom_proxy"
        else:
            dom_sig = "turbidity_sediment_proxy"

        sev = float(
            np.clip(
                0.45 * min(max(max_dn / 0.30, max_dt / 0.25), 1.0)
                + 0.35 * min(len(rs) / 25.0, 1.0)
                + 0.20 * min(max(peak_ndci, 0.0) / 0.60, 1.0),
                0.0,
                1.0,
            )
        )
        clusters.append(
            {
                "hotspot_id": f"{lake_id}_{obs_date}_h{len(clusters) + 1:02d}",
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "pixel_count": int(len(rs)),
                "peak_ndci": round(peak_ndci, 5),
                "peak_ndti": round(peak_ndti, 5),
                "dominant_signal": dom_sig,
                "severity_score": round(sev, 4),
            }
        )

    clusters.sort(key=lambda h: h["severity_score"], reverse=True)
    for idx, c in enumerate(clusters, start=1):
        c["hotspot_id"] = f"{lake_id}_{obs_date}_h{idx:02d}"
    return clusters


def fetch_and_process_latest_scene(
    *,
    lake_id: str,
    lake_name: str,
    bbox: list[float],
    boundary: dict[str, Any] | None,
    existing_records: list[dict[str, Any]],
    patch_archive: dict[str, Any] | None,
    inference_service: ModelInferenceService | None,
    max_tile_cloud_pct: float = 30.0,
    max_local_cloud_pct: float = 15.0,
    stac_timeout_seconds: int = 12,
    max_wall_seconds: float = 35.0,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Query Planetary Computer, download & screen bands, run RF + ONNX inference.

    Never modifies processed CSV/NPZ/JSON files on disk; returns an in-memory update
    payload only when band processing and inference succeed completely.
    """
    latest_local_date = (
        max(r["date"] for r in existing_records) if existing_records else "2024-06-01"
    )

    def _step(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    try:
        start_dt = datetime.strptime(latest_local_date[:10], "%Y-%m-%d").date() + timedelta(days=1)
    except ValueError:
        start_dt = dt_date(2024, 6, 1)
    today_dt = dt_date.today()
    if start_dt > today_dt:
        return {
            "updated": False,
            "status": "no_new_data",
            "latest_local_date": latest_local_date,
            "message": f"Local archive for {lake_name} is already current through {latest_local_date}.",
        }

    try:
        import planetary_computer
        import pystac_client
        from pystac_client.stac_api_io import StacApiIO
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.features import rasterize
        from rasterio.transform import from_bounds as transform_from_bounds
        from rasterio.warp import reproject, transform_bounds, transform_geom
        from rasterio.windows import Window, from_bounds
    except Exception as exc:
        return {
            "updated": False,
            "status": "error",
            "latest_local_date": latest_local_date,
            "message": f"Required satellite processing dependencies unavailable: {exc}. Retaining cached observation ({latest_local_date}).",
        }

    _step("Querying Microsoft Planetary Computer Sentinel-2 L2A catalog...")
    try:
        stac_io = StacApiIO(timeout=stac_timeout_seconds)
        catalog = pystac_client.Client.open(
            STAC_API_URL,
            modifier=planetary_computer.sign_inplace,
            stac_io=stac_io,
        )
        search = catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime=f"{start_dt.isoformat()}/{today_dt.isoformat()}",
            max_items=12,
        )
        items = list(search.items())
    except Exception as exc:
        return {
            "updated": False,
            "status": "unavailable",
            "latest_local_date": latest_local_date,
            "message": (
                f"Microsoft Planetary Computer STAC query failed or timed out ({exc}). "
                f"Retaining previous valid observation from {latest_local_date}."
            ),
        }

    if not items:
        return {
            "updated": False,
            "status": "no_new_data",
            "latest_local_date": latest_local_date,
            "message": f"No newer Sentinel-2 L2A scenes found for {lake_name} after {latest_local_date}.",
        }

    items.sort(key=lambda it: it.datetime.isoformat() if it.datetime else "", reverse=True)
    newest_item = items[0]
    newest_date = newest_item.datetime.date().isoformat() if newest_item.datetime else "Unknown"
    newest_cloud = newest_item.properties.get("eo:cloud_cover")

    clear_candidates = [
        it
        for it in items
        if it.properties.get("eo:cloud_cover") is not None
        and float(it.properties["eo:cloud_cover"]) <= float(max_tile_cloud_pct)
        and all(asset in it.assets for asset in REQUIRED_ASSETS)
    ]

    if not clear_candidates:
        cc_txt = f"{float(newest_cloud):.1f}%" if newest_cloud is not None else "unknown"
        return {
            "updated": False,
            "status": "too_cloudy",
            "latest_local_date": latest_local_date,
            "obscured_date": newest_date,
            "obscured_cloud_pct": float(newest_cloud) if newest_cloud is not None else None,
            "message": (
                f"Newest Sentinel-2 pass on {newest_date} had {cc_txt} tile cloud cover "
                f"(exceeds {max_tile_cloud_pct:.0f}% threshold). Retaining valid observation from {latest_local_date}."
            ),
        }

    primary_geom = _extract_primary_geojson_geom(boundary, bbox)
    hist_patches = patch_archive.get("patches") if patch_archive else None
    target_bounds = list(patch_archive.get("bounds") or bbox) if patch_archive else list(bbox)

    deadline = time.monotonic() + max(5.0, float(max_wall_seconds))
    rejected_reasons: list[str] = []
    gdal_env_opts = {
        "GDAL_HTTP_TIMEOUT": "12",
        "GDAL_HTTP_CONNECTTIMEOUT": "6",
        "GDAL_HTTP_MAX_RETRY": "1",
        "GDAL_HTTP_RETRY_DELAY": "1",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    }

    for cand in clear_candidates[:5]:
        if time.monotonic() >= deadline:
            rejected_reasons.append("time budget exceeded while reading remote Sentinel-2 bands")
            break
        cand_date = cand.datetime.date().isoformat() if cand.datetime else ""
        tile_cloud = float(cand.properties.get("eo:cloud_cover", 0.0))
        _step(f"Screening SCL cloud mask for {cand_date} (tile cloud {tile_cloud:.1f}%)...")

        try:
            with rasterio.Env(**gdal_env_opts):
                with rasterio.open(cand.assets["B03"].href) as ref_src:
                    proj_bb = transform_bounds("EPSG:4326", ref_src.crs, *target_bounds)
                    raw_win = from_bounds(*proj_bb, transform=ref_src.transform)
                    col_s, row_s = int(np.floor(raw_win.col_off)), int(np.floor(raw_win.row_off))
                    col_e = int(np.ceil(raw_win.col_off + raw_win.width))
                    row_e = int(np.ceil(raw_win.row_off + raw_win.height))
                    aligned_win = Window(col_s, row_s, max(1, col_e - col_s), max(1, row_e - row_s))
                    ref_transform = ref_src.window_transform(aligned_win)
                    ref_crs = ref_src.crs
                    target_shape = (int(aligned_win.height), int(aligned_win.width))
                    b03_raw = ref_src.read(1, window=aligned_win, boundless=True, fill_value=0)
                    b03 = np.where(b03_raw > 0, b03_raw.astype(np.float32) / 10000.0, np.nan)

                proj_geom = transform_geom("EPSG:4326", ref_crs, primary_geom)
                in_poly = rasterize(
                    [(proj_geom, 1)],
                    out_shape=target_shape,
                    transform=ref_transform,
                    fill=0,
                    dtype=np.uint8,
                ).astype(bool)

                if int(in_poly.sum()) == 0:
                    rejected_reasons.append(f"{cand_date}: lake polygon outside tile")
                    continue

                scl = np.zeros(target_shape, dtype=np.uint8)
                with rasterio.open(cand.assets["SCL"].href) as scl_src:
                    reproject(
                        source=rasterio.band(scl_src, 1),
                        destination=scl,
                        src_transform=scl_src.transform,
                        src_crs=scl_src.crs,
                        dst_transform=ref_transform,
                        dst_crs=ref_crs,
                        resampling=Resampling.nearest,
                    )

                scl_lake = scl[in_poly]
                non_nodata = scl_lake != 0
                non_nodata_pct = float(np.mean(non_nodata) * 100.0)
                local_cloud_pct = (
                    float(np.mean(np.isin(scl_lake[non_nodata], CLOUD_SHADOW_SCL)) * 100.0)
                    if np.any(non_nodata)
                    else 100.0
                )
                if non_nodata_pct <= 95.0 or local_cloud_pct >= float(max_local_cloud_pct):
                    rejected_reasons.append(
                        f"{cand_date}: local cloud {local_cloud_pct:.1f}% / coverage {non_nodata_pct:.1f}%"
                    )
                    continue

                _step(f"Extracting Sentinel-2 bands & building 64x64 patch for {cand_date}...")
                band_stack: dict[str, np.ndarray] = {"B03": b03}
                other_bands = [b for b in SPECTRAL_BANDS if b != "B03"]

                def _fetch_band(bname: str) -> tuple[str, np.ndarray]:
                    dst_raw = np.zeros(target_shape, dtype=np.float32)
                    with rasterio.open(cand.assets[bname].href) as bsrc:
                        reproject(
                            source=rasterio.band(bsrc, 1),
                            destination=dst_raw,
                            src_transform=bsrc.transform,
                            src_crs=bsrc.crs,
                            dst_transform=ref_transform,
                            dst_crs=ref_crs,
                            resampling=Resampling.bilinear,
                            src_nodata=0,
                            dst_nodata=0,
                        )
                    return bname, np.where(dst_raw > 0, dst_raw / 10000.0, np.nan).astype(np.float32)

                with ThreadPoolExecutor(max_workers=4) as pool:
                    for bname, arr in pool.map(_fetch_band, other_bands):
                        band_stack[bname] = arr

            ndwi = _safe_norm_diff(band_stack["B03"], band_stack["B08"])
            ndci = _safe_norm_diff(band_stack["B05"], band_stack["B04"])
            ndti = _safe_norm_diff(band_stack["B04"], band_stack["B03"])
            valid_px = (~np.isin(scl, INVALID_SCL)) & np.isfinite(band_stack["B03"]) & np.isfinite(band_stack["B08"])
            base_water = in_poly & valid_px & ((scl == 6) | (ndwi > 0.05))
            eroded = ndimage.binary_erosion(base_water)
            water_mask = eroded if int(eroded.sum()) >= 100 else base_water
            selected_water_px = int(water_mask.sum())
            if selected_water_px < 100:
                rejected_reasons.append(f"{cand_date}: only {selected_water_px} valid water px (<100)")
                continue

            valid_lake_px = int((in_poly & valid_px).sum())
            open_water_pct = float(np.sum(in_poly & valid_px & (scl == 6)) / max(valid_lake_px, 1) * 100.0)
            veg_cover_pct = float(np.sum(in_poly & valid_px & (scl == 4)) / max(valid_lake_px, 1) * 100.0)

            def _stat(arr: np.ndarray, q: float | None = None) -> float | None:
                vals = arr[water_mask]
                vals = vals[np.isfinite(vals)]
                if len(vals) == 0:
                    return None
                return float(np.median(vals)) if q is None else float(np.percentile(vals, q))

            meds = {b: _stat(band_stack[b]) for b in SPECTRAL_BANDS}
            ndwi_med = _stat(ndwi)
            ndci_med, ndci_p90 = _stat(ndci), _stat(ndci, 90)
            ndti_med, ndti_p90 = _stat(ndti), _stat(ndti, 90)

            dst_tf = transform_from_bounds(*target_bounds, 64, 64)
            patch_channels: list[np.ndarray] = []
            for cname in ("B02", "B03", "B04", "B05", "B06", "B8A"):
                dst_arr = np.full((64, 64), np.nan, dtype=np.float32)
                reproject(
                    source=band_stack[cname],
                    destination=dst_arr,
                    src_transform=ref_transform,
                    src_crs=ref_crs,
                    dst_transform=dst_tf,
                    dst_crs="EPSG:4326",
                    resampling=Resampling.bilinear,
                    src_nodata=np.nan,
                    dst_nodata=np.nan,
                )
                patch_channels.append(np.nan_to_num(dst_arr, nan=0.0).astype(np.float32))

            p_ndci = _safe_norm_diff(patch_channels[3], patch_channels[2])
            p_ndti = _safe_norm_diff(patch_channels[2], patch_channels[1])
            p_wmask = np.zeros((64, 64), dtype=np.float32)
            reproject(
                source=water_mask.astype(np.uint8),
                destination=p_wmask,
                src_transform=ref_transform,
                src_crs=ref_crs,
                dst_transform=dst_tf,
                dst_crs="EPSG:4326",
                resampling=Resampling.nearest,
            )
            p_wmask = (p_wmask > 0.5).astype(np.float32)
            patch_64 = np.stack(
                [
                    *patch_channels,
                    np.nan_to_num(p_ndci, nan=0.0).astype(np.float32),
                    np.nan_to_num(p_ndti, nan=0.0).astype(np.float32),
                    p_wmask,
                ],
                axis=0,
            ).astype(np.float32)

            baseline_chla: float | None = None
            baseline_tss: float | None = None
            if (
                inference_service is not None
                and inference_service.chla_bundle is not None
                and inference_service.tss_bundle is not None
            ):
                feat_row = {
                    "B02": meds["B02"],
                    "B03": meds["B03"],
                    "B04": meds["B04"],
                    "B05": meds["B05"],
                    "B06": meds["B06"],
                    "B07": meds["B07"],
                    "NDCI": ndci_med,
                    "NDTI": ndti_med,
                }
                q_preds = inference_service.predict_quality(feat_row)
                baseline_chla = float(q_preds["pred_chla_proxy"])
                baseline_tss = float(q_preds["pred_tss_proxy"])

            base_anom_z, base_is_anom, drivers = _compute_trailing_mad_anomaly(
                {
                    "NDCI_med": ndci_med,
                    "NDTI_med": ndti_med,
                    "NDCI_p90": ndci_p90,
                    "NDTI_p90": ndti_p90,
                    "pred_chla_proxy": baseline_chla,
                    "pred_tss_proxy": baseline_tss,
                },
                existing_records,
            )

            hotspots = _extract_spatial_hotspots_from_patch(
                lake_id=lake_id,
                obs_date=cand_date,
                patch_frame=patch_64,
                hist_patches=hist_patches,
                bounds=target_bounds,
                boundary=boundary,
            )

            cnn_fp32_out: dict[str, Any] = {}
            cnn_int8_out: dict[str, Any] = {}
            if (
                inference_service is not None
                and hist_patches is not None
                and len(hist_patches) >= 4
                and None not in (ndwi_med, ndci_med, ndti_med, baseline_chla, baseline_tss)
            ):
                seq = hist_patches[-4:]
                actual = [
                    float(ndwi_med),  # type: ignore[arg-type]
                    float(ndci_med),  # type: ignore[arg-type]
                    float(ndti_med),  # type: ignore[arg-type]
                    float(baseline_chla),  # type: ignore[arg-type]
                    float(baseline_tss),  # type: ignore[arg-type]
                ]
                if "fp32" in inference_service.onnx_sessions:
                    cnn_fp32_out = inference_service.score_sequence_anomaly(seq, actual, variant="fp32")
                if "int8" in inference_service.onnx_sessions:
                    cnn_int8_out = inference_service.score_sequence_anomaly(seq, actual, variant="int8")

            new_record = {
                "date": cand_date,
                "scene_id": cand.id,
                "cloud_cover": tile_cloud,
                "local_cloud_pct": local_cloud_pct,
                "water_pixel_count": selected_water_px,
                "open_water_pct": open_water_pct,
                "veg_cover_pct": veg_cover_pct,
                "NDWI_med": ndwi_med,
                "NDCI_med": ndci_med,
                "NDTI_med": ndti_med,
                "NDCI_p90": ndci_p90,
                "NDTI_p90": ndti_p90,
                "baseline_chla": baseline_chla,
                "baseline_tss": baseline_tss,
                "baseline_anomaly_score": base_anom_z,
                "baseline_is_anomaly": base_is_anom,
                "cnn_chla": (cnn_fp32_out.get("predicted_raw") or {}).get("Chla"),
                "cnn_tss": (cnn_fp32_out.get("predicted_raw") or {}).get("TSS"),
                "cnn_anomaly_score": cnn_fp32_out.get("anomaly_score"),
                "cnn_is_anomaly": cnn_fp32_out.get("is_anomaly"),
                "cnn_int8_chla": (cnn_int8_out.get("predicted_raw") or {}).get("Chla"),
                "cnn_int8_tss": (cnn_int8_out.get("predicted_raw") or {}).get("TSS"),
                "cnn_int8_anomaly_score": cnn_int8_out.get("anomaly_score"),
                "cnn_int8_is_anomaly": cnn_int8_out.get("is_anomaly"),
                "anomaly_drivers": drivers,
                "sufficient_history": base_anom_z is not None,
            }

            return {
                "updated": True,
                "status": "updated",
                "latest_local_date": cand_date,
                "record": new_record,
                "hotspots": hotspots,
                "patch_frame": patch_64.tolist(),
                "patch_bounds": target_bounds,
                "patch_channels": list(PATCH_CHANNELS),
                "message": (
                    f"Processed new Sentinel-2 L2A scene {cand.id} ({cand_date}, tile cloud {tile_cloud:.1f}%, "
                    f"local cloud {local_cloud_pct:.1f}%, {selected_water_px:,} water pixels)."
                ),
            }
        except Exception as exc:
            rejected_reasons.append(f"{cand_date}: processing failed ({exc})")
            continue

    reason_summary = "; ".join(rejected_reasons) if rejected_reasons else "no scenes passed quality gating"
    return {
        "updated": False,
        "status": "too_cloudy",
        "latest_local_date": latest_local_date,
        "obscured_date": newest_date,
        "obscured_cloud_pct": float(newest_cloud) if newest_cloud is not None else None,
        "message": (
            f"Candidate newer scenes did not pass polygon-level cloud/water quality gating ({reason_summary}). "
            f"Retaining previous valid observation from {latest_local_date}."
        ),
    }
