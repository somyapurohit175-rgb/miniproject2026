"""Interactive Folium geographical map with verified boundaries, true NPZ rasters, and hotspots."""

from __future__ import annotations

import base64
from html import escape
import io
import math
from typing import Any

import branca.element as element
import folium
import matplotlib
import numpy as np
from PIL import Image

from frontend.styles import PALETTE

OVERLAY_OPTIONS = [
    "Hotspot Risk",
    "NDWI",
    "NDCI",
    "NDTI",
]


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _valid_coords(lat: Any, lon: Any) -> tuple[float, float] | None:
    lat_f = _finite_float(lat)
    lon_f = _finite_float(lon)
    if lat_f is None or lon_f is None:
        return None
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        return None
    return lat_f, lon_f


def _severity_style(severity: float) -> tuple[str, str, str]:
    """Return `(tier_label, letter_code, hex_color)`."""
    if severity >= 0.70:
        return "HIGH", "H", PALETTE["risk_high"]
    if severity >= 0.40:
        return "MEDIUM", "M", PALETTE["risk_med"]
    return "LOW", "L", PALETTE["risk_low"]


def _rgba_data_url_from_patch(patch_layer: dict[str, Any], layer_name: str) -> str:
    """Convert a real 64x64 float32 water-masked spectral grid into a base64 PNG data URL."""
    grid = np.asarray(patch_layer["grid"], dtype=np.float32)
    mask = np.asarray(patch_layer["water_mask"], dtype=bool)
    vmin = float(patch_layer["vmin"])
    vmax = float(patch_layer["vmax"])

    norm = np.clip((np.nan_to_num(grid, nan=vmin) - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    cmap_name = {"NDWI": "Blues", "NDCI": "YlGn", "NDTI": "YlOrBr"}.get(layer_name, "viridis")
    cmap = matplotlib.colormaps[cmap_name]
    rgba = (cmap(norm) * 255.0).astype(np.uint8)
    rgba[..., 3] = np.where(mask & np.isfinite(grid), 185, 0)

    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _build_popup_html(
    hotspot: dict[str, Any],
    *,
    latest_row: dict[str, Any] | None,
) -> str:
    row = latest_row or {}
    sev = _finite_float(hotspot.get("severity_score")) or 0.0
    tier, code, hex_color = _severity_style(sev)

    def _fmt(v: Any, digits: int = 3, unit: str = "") -> str:
        num = _finite_float(v)
        return f"{num:.{digits}f}{unit}" if num is not None else "Unavailable"

    signal = str(hotspot.get("dominant_signal") or "unknown").replace("_", " ")
    hid = str(hotspot.get("hotspot_id") or "hotspot")
    px = int(_finite_float(hotspot.get("pixel_count")) or 0)

    return f"""
<div style="font-family:'Inter','Segoe UI',sans-serif; color:#0F172A; width:100%; max-width:270px; font-size:12px; line-height:1.4;">
  <div style="display:flex; justify-content:space-between; align-items:center; gap:6px; border-bottom:1px solid #E2E8F0; padding-bottom:5px; margin-bottom:6px;">
    <span style="font-family:'JetBrains Mono',monospace; font-weight:600; font-size:11.5px; word-break:break-word;">{escape(hid)}</span>
    <span style="background:{hex_color}; color:#FFFFFF; font-size:10px; font-weight:600; padding:2px 6px; border-radius:6px; white-space:nowrap;">{code} &middot; {tier}</span>
  </div>
  <table style="width:100%; border-collapse:collapse; font-size:11.5px;">
    <tr><td style="color:#475569; padding:2px 4px 2px 0;">Coordinates</td><td style="text-align:right; font-family:'JetBrains Mono',monospace;">{_fmt(hotspot.get('lat'), 5)}, {_fmt(hotspot.get('lon'), 5)}</td></tr>
    <tr><td style="color:#475569; padding:2px 4px 2px 0;">Signal / Cluster</td><td style="text-align:right;">{escape(signal)} ({px} px)</td></tr>
    <tr><td style="color:#475569; padding:2px 4px 2px 0;">Severity Score</td><td style="text-align:right; font-family:'JetBrains Mono',monospace;">{_fmt(sev, 3)}</td></tr>
    <tr><td style="color:#475569; padding:2px 4px 2px 0;">Peak NDCI / NDTI</td><td style="text-align:right; font-family:'JetBrains Mono',monospace;">{_fmt(hotspot.get('peak_ndci'), 4)} / {_fmt(hotspot.get('peak_ndti'), 4)}</td></tr>
    <tr><td style="color:#475569; padding:2px 4px 2px 0;">Scene NDWI/CI/TI</td><td style="text-align:right; font-family:'JetBrains Mono',monospace;">{_fmt(row.get('NDWI_med'), 3)} / {_fmt(row.get('NDCI_med'), 3)} / {_fmt(row.get('NDTI_med'), 3)}</td></tr>
    <tr><td style="color:#475569; padding:2px 4px 2px 0;">Est. Chl-a / TSS</td><td style="text-align:right; font-family:'JetBrains Mono',monospace;">{_fmt(row.get('chla_est_ug_l'), 1, ' &micro;g/L')} &middot; {_fmt(row.get('tss_est_mg_l'), 1, ' mg/L')}</td></tr>
    <tr><td style="color:#475569; padding:2px 4px 2px 0;">Triggered Rule</td><td style="text-align:right; font-family:'JetBrains Mono',monospace; word-break:break-word;">{escape(str(row.get('risk_rule_triggered') or 'Unavailable'))}</td></tr>
  </table>
</div>
"""


def _geojson_payload(boundary: dict[str, Any], lake_name: str) -> dict[str, Any]:
    if boundary.get("type") == "FeatureCollection":
        return boundary
    if boundary.get("type") == "Feature":
        return boundary
    return {"type": "Feature", "properties": {"name": lake_name}, "geometry": boundary}


def build_water_body_map(
    *,
    water_body: dict[str, Any],
    boundary: dict[str, Any] | None,
    hotspots: list[dict[str, Any]] | None,
    latest_row: dict[str, Any] | None,
    overlay: str,
    patch_layer: dict[str, Any] | None,
) -> tuple[folium.Map | None, str | None]:
    """Build interactive Folium map and return `(map_obj, spectral_layer_notice)`."""
    center = _valid_coords(water_body.get("center_lat"), water_body.get("center_lon"))
    bbox = water_body.get("bbox")
    has_bbox = (
        isinstance(bbox, (list, tuple))
        and len(bbox) == 4
        and _valid_coords(bbox[1], bbox[0]) is not None
        and _valid_coords(bbox[3], bbox[2]) is not None
        and float(bbox[0]) < float(bbox[2])
        and float(bbox[1]) < float(bbox[3])
    )
    if center is None:
        return None, "Water body center coordinates are missing or invalid; map cannot be rendered."

    center_lat, center_lon = center
    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=14,
        tiles=None,
        control_scale=True,
    )

    # Anti-clipping CSS for Leaflet tooltips, popups, and attribution inside iframe
    popup_css = """
<style>
  .leaflet-popup-content-wrapper {
    border-radius: 10px !important;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.16) !important;
  }
  .leaflet-popup-content {
    margin: 10px 12px !important;
    max-height: 260px !important;
    overflow-y: auto !important;
    width: auto !important;
  }
  .leaflet-tooltip {
    max-width: 240px !important;
    white-space: normal !important;
    word-wrap: break-word !important;
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
    font-size: 11.5px !important;
  }
</style>
"""
    fmap.get_root().header.add_child(element.Element(popup_css))

    # Public, keyless tile layers with proper attribution
    folium.TileLayer(
        tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
        name="OpenStreetMap (Street)",
        overlay=False,
        control=True,
        show=True,
        max_zoom=19,
    ).add_to(fmap)

    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics",
        name="Esri World Imagery",
        overlay=False,
        control=True,
        show=False,
        max_zoom=19,
    ).add_to(fmap)

    folium.TileLayer(
        tiles="https://tile.opentopomap.org/{z}/{x}/{y}.png",
        attr='Map data: &copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors, SRTM | Map style: &copy; <a href="https://opentopomap.org">OpenTopoMap</a>',
        name="OpenTopoMap",
        overlay=False,
        control=True,
        show=False,
        max_zoom=17,
    ).add_to(fmap)

    if has_bbox:
        sw = [float(bbox[1]), float(bbox[0])]
        ne = [float(bbox[3]), float(bbox[2])]
        fmap.fit_bounds([sw, ne], padding=(18, 18))

    # Render verified GeoJSON boundary if present, else SPEC.md bounding box
    if boundary:
        folium.GeoJson(
            _geojson_payload(boundary, str(water_body.get("lake_name") or "Water Body")),
            name="Verified Lake Boundary (GeoJSON)",
            style_function=lambda _f: {
                "color": PALETTE["accent_primary"],
                "weight": 2.2,
                "opacity": 0.9,
                "fillColor": "#BAE6FD",
                "fillOpacity": 0.14,
            },
            tooltip=folium.Tooltip(f"{water_body['lake_name']} (Verified GeoJSON Boundary)", sticky=True),
        ).add_to(fmap)
    elif has_bbox:
        sw = [float(bbox[1]), float(bbox[0])]
        ne = [float(bbox[3]), float(bbox[2])]
        folium.Rectangle(
            bounds=[sw, ne],
            name="SPEC.md Study Extent",
            color="#64748B",
            weight=1.5,
            dash_array="6 4",
            fill=True,
            fill_color="#94A3B8",
            fill_opacity=0.08,
            tooltip=folium.Tooltip(
                f"{water_body['lake_name']} SPEC.md Bounding Box (GeoJSON polygon missing)",
                sticky=True,
            ),
        ).add_to(fmap)

    # Render spectral raster ONLY if true 64x64 patch grid exists
    spectral_notice: str | None = None
    if overlay in ("NDWI", "NDCI", "NDTI"):
        if patch_layer is not None:
            p_bounds = patch_layer.get("bounds") or []
            if (
                len(p_bounds) == 4
                and _valid_coords(p_bounds[1], p_bounds[0]) is not None
                and _valid_coords(p_bounds[3], p_bounds[2]) is not None
            ):
                data_url = _rgba_data_url_from_patch(patch_layer, overlay)
                folium.raster_layers.ImageOverlay(
                    image=data_url,
                    bounds=[[float(p_bounds[1]), float(p_bounds[0])], [float(p_bounds[3]), float(p_bounds[2])]],
                    opacity=0.82,
                    name=f"{overlay} 64x64 Spectral Raster ({patch_layer['date']})",
                    interactive=False,
                    cross_origin=False,
                ).add_to(fmap)
        else:
            spectral_notice = (
                f"{overlay} spatial raster overlay cannot be displayed because "
                f"data/processed/sentinel_patches/{water_body['lake_id']}.npz is unavailable."
            )

    # Render actual hotspot markers only when validated coordinates exist
    for hs in hotspots or []:
        coords = _valid_coords(hs.get("lat"), hs.get("lon"))
        if coords is None:
            continue
        lat_f, lon_f = coords
        sev = _finite_float(hs.get("severity_score")) or 0.0
        tier, code, hex_color = _severity_style(sev)
        radius = 6.0 + max(0.0, min(1.0, sev)) * 10.0
        popup_html = _build_popup_html(hs, latest_row=latest_row)
        folium.CircleMarker(
            location=[lat_f, lon_f],
            radius=radius,
            color="#FFFFFF",
            weight=2.0,
            opacity=0.95,
            fill=True,
            fill_color=hex_color,
            fill_opacity=0.88,
            tooltip=folium.Tooltip(
                f"[{code} · {tier}] {hs.get('hotspot_id', 'hotspot')} · sev {sev:.2f}",
                sticky=True,
                direction="auto",
            ),
            popup=folium.Popup(popup_html, max_width=290, min_width=220),
        ).add_to(fmap)

    folium.LayerControl(position="topright", collapsed=True).add_to(fmap)

    legend_html = f"""
<div style="
  position: fixed; bottom: 26px; left: 12px; z-index: 450; pointer-events: none;
  background: rgba(255,255,255,0.94); border: 1px solid #E2E8F0;
  border-radius: 8px; padding: 7px 10px; font-family:'Inter','Segoe UI',sans-serif;
  font-size: 11px; color: #0F172A; box-shadow: 0 2px 6px rgba(15,23,42,0.08);
">
  <div style="font-weight:700; color:#0284C7; margin-bottom:3px;">{escape(overlay)} Layer</div>
  <div style="display:flex; gap:9px; align-items:center; flex-wrap:wrap;">
    <span><b style="color:#059669;">&#9679; L</b> Low (&lt;0.40)</span>
    <span><b style="color:#D97706;">&#9679; M</b> Med (0.40–0.69)</span>
    <span><b style="color:#DC2626;">&#9679; H</b> High (&ge;0.70)</span>
  </div>
</div>
"""
    fmap.get_root().html.add_child(element.Element(legend_html))
    return fmap, spectral_notice
