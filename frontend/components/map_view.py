"""Folium map with satellite, light/dark basemaps, hotspot heatmap and selectable markers."""
import folium
from folium.plugins import HeatMap

SIGNAL_COLORS = {"algal_bloom_proxy": "green", "turbidity_sediment_proxy": "orange", "combined": "red"}
CARTO_LIGHT = "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png"
CARTO_DARK = "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def build_map(analysis: dict) -> folium.Map:
    w, s, e, n = analysis["bbox"]
    m = folium.Map(location=[analysis["center_lat"], analysis["center_lon"]], zoom_start=13, tiles=None, control_scale=True)
    folium.TileLayer(ESRI, name="Satellite imagery (Esri World Imagery)", attr="Esri, Maxar, Earthstar Geographics", overlay=True, control=True, show=True).add_to(m)
    folium.TileLayer(CARTO_LIGHT, name="Light cartographic map (CartoDB Positron)", attr="&copy; OpenStreetMap contributors &copy; CARTO", subdomains="abcd", overlay=False, control=True, show=False).add_to(m)
    folium.TileLayer(CARTO_DARK, name="Dark map (optional low-light basemap)", attr="&copy; OpenStreetMap contributors &copy; CARTO", subdomains="abcd", overlay=False, control=True, show=False).add_to(m)
    folium.Rectangle(bounds=[[s, w], [n, e]], color="#2B7A9B", weight=2, fill=False, dash_array="6",
                     tooltip=f"{analysis['name']} bounding box").add_to(m)
    hs = analysis.get("hotspots", [])
    heat = folium.FeatureGroup(name="Hotspot heatmap", show=True)
    if hs:
        HeatMap([[h["lat"], h["lon"], float(h.get("severity") or 0.5)] for h in hs], radius=35, blur=28, min_opacity=0.35).add_to(heat)
    heat.add_to(m)
    mk = folium.FeatureGroup(name="Hotspot markers", show=True)
    for h in hs:
        f = lambda v, nd=3: "n/a" if v is None else f"{float(v):.{nd}f}"
        html = (f"<b>{h['label']}</b><br>Severity: {f(h.get('severity'), 2)}<br>NDTI: {f(h.get('ndti'))}<br>NDCI: {f(h.get('ndci'))}"
                f"<br>Lat/Lon: {h['lat']:.5f}, {h['lon']:.5f}<br><small>{h.get('signal') or ''}</small>")
        folium.Marker([h["lat"], h["lon"]], popup=folium.Popup(html, max_width=260), tooltip=f"{h['label']} (severity {f(h.get('severity'), 2)})",
                      icon=folium.Icon(color=SIGNAL_COLORS.get(h.get("signal"), "red"), icon="exclamation-sign")).add_to(mk)
    mk.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m
